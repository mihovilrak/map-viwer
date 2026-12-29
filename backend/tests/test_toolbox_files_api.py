"""Tools for files and web addresses through the API, as the dialog uses them."""

from __future__ import annotations

import json
import threading
import time
import zipfile
from collections.abc import Iterator
from io import BytesIO
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mapviewer import catalogue, library, tools
from psycopg_pool import ConnectionPool
from web_server import Answer, WebServer, serve

from app.services.toolbox import runner
from conftest import SAMPLE_DIR, TESTDATA_DIR

library.load()

POINTS = SAMPLE_DIR / "points_wgs84.geojson"
NEW = {"mode": "new"}
IDS = [
    entry.id
    for entry in catalogue()
    if entry.group in ("Import", "Export") and entry.id in tools
]


@pytest.mark.parametrize("tool_id", IDS)
def test_tools_fit_the_catalogue(tool_id: str) -> None:
    [entry] = [e for e in catalogue() if e.id == tool_id]
    tool = tools[tool_id]
    inputs = tuple(p.type + ("+" if p.many else "") for p in tool.inputs)
    assert (tool.name, inputs) == (entry.name, entry.inputs)
    assert tool.outputs[0].type == entry.output
    assert tool.help
    assert "url" not in inputs  # the dialog has no control for this kind of input


def test_all_important_tools_are_there() -> None:
    wanted = {e.id for e in catalogue() if e.group in ("Import", "Export")}
    first = {e.id for e in catalogue() if e.id in wanted and e.stage == 1}
    assert first <= set(IDS)


@pytest.fixture
def client(pg_client: TestClient, pg_pool: ConnectionPool) -> Iterator[TestClient]:
    """Client with all tools; checks that no table is left behind."""
    yield pg_client
    tool_runner = getattr(pg_client.app.state, "tool_runner", None)  # ty: ignore[missing-attribute]
    if tool_runner is not None:
        tool_runner.shutdown()
        assert tool_runner.store.leftover_tables() == {}


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[WebServer]:
    """A server that the tools may reach."""
    with serve() as server:
        monkeypatch.setattr(runner, "web_rules", lambda _settings: server.rules())
        yield server


def _run(client: TestClient, tool: str, **body: Any) -> dict[str, Any]:
    resp = client.post(f"/api/tools/{tool}/run", json=body)
    assert resp.status_code == 202, resp.text
    return _wait(client, resp.json())


def _wait(client: TestClient, run: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 60
    while run["status"] in ("pending", "processing"):
        assert time.monotonic() < deadline, run
        time.sleep(0.05)
        run = client.get(f"/api/tools/runs/{run['id']}").json()
    return run


def _upload(client: TestClient, name: str, data: bytes) -> dict[str, str]:
    resp = client.post("/api/tools/uploads", files={"file": (name, data)})
    assert resp.status_code == 201, resp.text
    return {"upload": resp.json()["upload_id"]}


@pytest.mark.integration
def test_import_and_export(client: TestClient) -> None:
    file = _upload(client, "towns.geojson", POINTS.read_bytes())
    run = _run(client, "list_layers_in_file", inputs={"file": file}, output=_auto())
    assert run["status"] == "completed", run["error"]
    assert run["reports"][0]["tables"][0]["rows"][0][0] == "towns.geojson"

    run = _run(
        client,
        "import_vector_file",
        inputs={"file": file},
        params={"fields": "name"},
        output=NEW,
    )
    assert run["status"] == "completed", run["error"]
    [layer] = run["layers"]
    assert (layer["name"], layer["srid"]) == ("towns", 4326)
    assert client.get(f"/tiles/vector/{layer['id']}/0/0/0.pbf").status_code == 200
    source = {"layer": layer["id"], "fids": [1]}

    run = _run(
        client,
        "export_to_geopackage",
        inputs={"layers": [source, {"layer": layer["id"]}]},
        params={"crs": 3765},
        output={"mode": "export"},
    )
    assert run["status"] == "completed", run["error"]
    [file] = run["files"]
    assert file["name"] == "layers.gpkg"
    data = client.get(f"/api/tools/runs/{run['id']}/files/{file['name']}").content
    file = _upload(client, "layers.gpkg", data)
    run = _run(
        client,
        "import_vector_file",
        inputs={"file": file},
        params={"layer_name": "towns"},
        output=NEW,
    )
    assert run["layers"][0]["srid"] == 3765
    rows = client.post(f"/api/layers/{run['layers'][0]['id']}/rows", json={}).json()
    assert [row["values"] for row in rows["rows"]] == [["Zagreb"]]


def _auto() -> dict[str, str]:
    return {"mode": "auto"}


@pytest.mark.integration
def test_other_kinds_of_data(client: TestClient) -> None:
    file = _upload(client, "a.csv", b"kod;x;y\n001;16;45\n")
    run = _run(client, "import_table", inputs={"file": file}, output=NEW)
    [table] = run["layers"]
    assert (table["name"], table["provider"]) == ("a", "table")
    run = _run(
        client,
        "export_to_csv",
        inputs={"rows": {"layer": table["id"]}},
        params={"encoding": "UTF-8"},
        output={"mode": "export"},
    )
    url = f"/api/tools/runs/{run['id']}/files/{run['files'][0]['name']}"
    assert client.get(url).text == "fid,kod,x,y\n1,001,16,45\n"
    run = _run(client, "import_csv_with_coordinates", inputs={"file": file}, output=NEW)
    assert run["layers"][0]["geom_type"] == "MultiPoint"

    file = _upload(client, "a.tif", (TESTDATA_DIR / "sample.tif").read_bytes())
    run = _run(client, "import_raster_file", inputs={"file": file}, output=NEW)
    assert run["layers"][0]["provider"] == "cog", run["error"]


@pytest.mark.integration
def test_limits_of_uploads_count_for_tools(
    client: TestClient, pg_settings: Any
) -> None:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.geojson", POINTS.read_bytes())
        archive.writestr("b.txt", b"")
    pg_settings.max_zip_members = 1
    file = _upload(client, "a.zip", buffer.getvalue())
    run = _run(client, "import_vector_file", inputs={"file": file}, output=NEW)
    assert run["status"] == "failed"
    assert "more than 1 files" in run["error"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("tool", "url"),
    [
        ("import_from_url", "http://169.254.169.254/latest/meta-data/"),
        ("import_from_url", "http://localhost:5432/a.geojson"),
        ("import_from_wfs", "http://10.0.0.1/wfs"),
        ("import_from_ogc_api", "http://does-not-exist.invalid/"),
    ],
)
def test_refused_addresses(client: TestClient, tool: str, url: str) -> None:
    run = _run(client, tool, params={"url": url}, output=NEW)
    assert run["status"] == "failed"
    assert "cannot be used: there is no such public web server" in run["error"]
    assert run["layers"] == []


@pytest.mark.integration
def test_import_from_the_web(client: TestClient, site: WebServer) -> None:
    site.routes["/towns.geojson"] = Answer(POINTS.read_bytes())
    run = _run(
        client,
        "import_from_url",
        params={"url": site.url("/towns.geojson?key=secret")},
        output=NEW,
    )
    assert run["status"] == "completed", run["error"]
    assert run["layers"][0]["name"] == "towns"
    assert "secret" not in json.dumps(run)


@pytest.mark.integration
def test_cancel_a_download(client: TestClient, site: WebServer) -> None:
    reached = threading.Event()

    def wait(handler: Any) -> None:
        reached.set()
        for _ in range(400):
            handler.wfile.write(b"x")
            time.sleep(0.05)

    site.routes["/a.geojson"] = Answer(send=wait)
    body = {"params": {"url": site.url("/a.geojson")}, "output": NEW}
    run = client.post("/api/tools/import_from_url/run", json=body).json()
    assert reached.wait(20)
    begin = time.monotonic()
    client.post(f"/api/tools/runs/{run['id']}/cancel")
    run = _wait(client, run)
    assert (run["status"], run["error"]) == ("cancelled", None)
    assert time.monotonic() - begin < 5
