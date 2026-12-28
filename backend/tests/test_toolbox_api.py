"""Tools API with test tools, without a database."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mapviewer import (
    CatalogueEntry,
    File,
    Param,
    Pipeline,
    Port,
    Raster,
    Registry,
    Report,
    ReportTable,
    RunContext,
    Selection,
    Table,
    ToolError,
    Vector,
)
from mapviewer.postgis import Workspace
from psycopg import errors as pg_errors

from app.api import deps
from app.db.database import InMemoryLayerRepository
from app.db.models import LayerMetadata
from app.services.toolbox.listing import Toolbox
from app.services.toolbox.runner import ToolRunner
from app.services.toolbox.runs import INTERRUPTED

MakeLayer = Callable[..., LayerMetadata]


class Tools:
    """Test tools, and events to control the slow one."""

    def __init__(self) -> None:
        self.registry = Registry()
        self.started = threading.Event()
        self.release = threading.Event()
        self.entries: list[CatalogueEntry] = []
        self._add_tools()

    def entry(self, id_: str, delivery: str) -> None:
        self.entries.append(
            CatalogueEntry(
                id=id_,
                name=id_.title(),
                category="Test",
                group="Tools",
                engine="python",
                functions=("",),
                inputs=(),
                output="any",
                delivery=tuple(delivery.split("|")),
                stage=1,
                description="A test",
            )
        )

    def _add_tools(self) -> None:
        tool = self.registry.tool
        layer = Port("layer", "vector")
        report = Port("result", "report")

        @tool(
            "summary",
            "Summary",
            inputs=[
                Port("rows", "table"),
                Port("others", "vector", many=True, optional=True),
            ],
            outputs=[report],
            params=[Param("size", "number", 1, minimum=0)],
        )
        def summary(
            context: RunContext, rows: Table, others: list[Vector] | None, size: float
        ) -> Report:
            """Describe the input."""
            assert isinstance(Workspace.of(context), Workspace)
            context.log(f"Size {size}", "warning")
            context.progress(0.5)
            if size == 13:
                raise ToolError("Bad luck")
            if size == 14:
                raise RuntimeError("/secret/path")
            if size == 15:
                raise pg_errors.UndefinedTable
            values = {
                "name": rows.name,
                "fids": rows.fids,
                "others": len(others or []),
                "vector": isinstance(rows, Vector),
                "nan": float("nan"),
            }
            return Report(values, [ReportTable("T", ["a", "b"], [[1, "ž"]])])

        self.entry("summary", "report|export")

        @tool("slow", "Slow", outputs=[report])
        def slow(context: RunContext) -> Report:
            self.started.set()
            while not self.release.wait(0.01):
                context.check_cancelled()
            return Report({"ok": True})

        self.entry("slow", "report")

        @tool("stubborn", "Stubborn", outputs=[report])
        def stubborn(context: RunContext) -> Report:
            self.started.set()
            self.release.wait(30)
            return Report()

        self.entry("stubborn", "report")

        @tool("pick", "Pick", inputs=[layer], outputs=[Port("result", "selection")])
        def pick(context: RunContext, layer: Vector) -> Selection:
            return Selection(layer.layer_id, [3, 1])

        self.entry("pick", "selection")

        @tool("shapes", "Shapes", inputs=[layer], outputs=[Port("result", "vector")])
        def shapes(context: RunContext, layer: Vector) -> Vector:
            raise ToolError("Not used")

        self.entry("shapes", "new|in_place|export")

        @tool(
            "fields",
            "Fields",
            inputs=[Port("rows", "table")],
            outputs=[Port("result", "table", follows="rows")],
        )
        def fields(context: RunContext, rows: Table) -> Table:
            return rows

        self.entry("fields", "new|export")

        @tool(
            "unpack",
            "Unpack",
            inputs=[Port("source", "file")],
            outputs=[Port("result", "file", many=True)],
        )
        def unpack(context: RunContext, source: File) -> list[File]:
            path = Workspace.of(context).new_file(".txt")
            path.write_text("new")
            return [source, File(path, "../a b.txt")]

        self.entry("unpack", "export")

        @tool("pixels", "Pixels", inputs=[Port("raster", "raster")], outputs=[report])
        def pixels(context: RunContext, raster: Raster) -> Report:
            return Report({"path": raster.path.name})

        self.entry("pixels", "report")

        @tool("hidden", "Hidden", outputs=[report])
        def hidden(context: RunContext) -> Report:
            return Report()

        self.entry("planned", "new")


@pytest.fixture
def tools(client: TestClient) -> Iterator[Tools]:
    made = Tools()
    toolbox = Toolbox(made.registry, made.entries)
    client.app.dependency_overrides[deps.get_toolbox] = lambda: toolbox  # ty: ignore[missing-attribute]
    yield made
    made.release.set()
    runner = getattr(client.app.state, "tool_runner", None)  # ty: ignore[missing-attribute]
    if runner is not None:
        runner.shutdown()


@pytest.fixture
def layers(repo: InMemoryLayerRepository, make_layer: MakeLayer) -> None:
    repo.add(make_layer(id="v", name="Roads"))
    repo.add(make_layer(id="v2", name="Rivers"))
    repo.add(
        make_layer(id="t", name="People", provider="table", geom_type=None, srid=None)
    )
    repo.add(make_layer(id="r", name="Heights", provider="cog", table_name=None))


def _wait(client: TestClient, run: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 10
    while run["status"] in ("pending", "processing"):
        assert time.monotonic() < deadline, run
        time.sleep(0.01)
        run = client.get(f"/api/tools/runs/{run['id']}").json()
    return run


def _run(client: TestClient, tool: str, **body: Any) -> dict[str, Any]:
    body.setdefault("output", {"mode": "auto"})
    resp = client.post(f"/api/tools/{tool}/run", json=body)
    assert resp.status_code == 202, resp.text
    return _wait(client, resp.json())


def _upload(client: TestClient, name: str, data: bytes = b"x") -> dict[str, Any]:
    resp = client.post("/api/tools/uploads", files={"file": (name, data)})
    assert resp.status_code == 201, resp.text
    return resp.json()


# --- list and description


def test_list(client: TestClient, tools: Tools) -> None:
    listed = client.get("/api/tools").json()
    assert [t["id"] for t in listed] == [e.id for e in tools.entries]
    assert {t["id"]: t["available"] for t in listed}["summary"]
    assert listed[-1] == {
        "id": "planned",
        "name": "Planned",
        "category": "Test",
        "group": "Tools",
        "description": "A test",
        "stage": 1,
        "available": False,
    }


def test_describe(client: TestClient, tools: Tools) -> None:
    tool = client.get("/api/tools/summary").json()
    assert tool["help"] == "Describe the input."
    assert tool["delivery"] == ["report", "export"]
    assert tool["functions"] == []
    assert [f["id"] for f in tool["formats"]] == ["json", "csv"]
    assert tool["inputs"][1]["many"] is True
    assert tool["params"][0]["default"] == 1
    formats = client.get("/api/tools/shapes").json()["formats"]
    assert {f["id"] for f in formats} == {
        *("gpkg", "geojson", "shp", "kml", "fgb", "csv", "dxf")
    }
    formats = client.get("/api/tools/fields").json()["formats"]
    assert {"gpkg", "xlsx"} <= {f["id"] for f in formats}
    assert client.get("/api/tools/unpack").json()["formats"] == []


@pytest.mark.parametrize("tool", ["planned", "hidden", "nothing", "uploads"])
def test_unavailable_tools(client: TestClient, tools: Tools, tool: str) -> None:
    assert client.get(f"/api/tools/{tool}").status_code == 404
    body: dict[str, Any] = {"output": {"mode": "auto"}}
    assert client.post(f"/api/tools/{tool}/run", json=body).status_code == 404


def test_library_is_listed(client: TestClient) -> None:
    listed = {t["id"]: t for t in client.get("/api/tools").json()}
    assert len(listed) > 1000
    assert listed["buffer"]["available"]
    assert client.get("/api/tools/buffer").json()["engine"] == "postgis"


# --- running


@pytest.mark.usefixtures("layers")
def test_report(client: TestClient, tools: Tools) -> None:
    run = _run(
        client,
        "summary",
        inputs={
            "rows": {"layer": "v", "fids": [5, 5, 2]},
            "others": [{"layer": "v"}, {"layer": "v2"}],
        },
        params={"size": 2},
    )
    assert run["status"] == "completed", run["error"]
    assert run["progress"] == 1
    assert run["tool"] == "summary"
    assert run["name"] == "Summary"
    [report] = run["reports"]
    assert report["values"] == {
        "name": "Roads",
        "fids": [5, 2],
        "others": 2,
        "vector": True,
        "nan": None,
    }
    assert report["tables"] == [
        {"title": "T", "columns": ["a", "b"], "rows": [[1, "ž"]]}
    ]
    assert [(e["level"], e["message"]) for e in run["log"]][1] == (
        "warning",
        "Size 2.0",
    )


@pytest.mark.usefixtures("layers")
@pytest.mark.parametrize("format_", ["json", "csv"])
def test_report_as_file(client: TestClient, tools: Tools, format_: str) -> None:
    run = _run(
        client,
        "summary",
        inputs={"rows": {"layer": "t"}},
        output={"mode": "export", "format": format_},
    )
    assert run["status"] == "completed", run["error"]
    [file] = run["files"]
    assert file["name"] == f"Summary.{format_}"
    resp = client.get(f"/api/tools/runs/{run['id']}/files/{file['name']}")
    assert resp.status_code == 200
    assert resp.headers["content-disposition"].startswith("attachment")
    assert len(resp.content) == file["size"]
    if format_ == "json":
        assert json.loads(resp.content)["values"]["name"] == "People"
    else:
        assert resp.content.decode("utf-8-sig").splitlines()[-2:] == ["a,b", "1,ž"]
    assert client.get(f"/api/tools/runs/{run['id']}/files/x").status_code == 404
    path = "..%2F..%2F" + run["id"] + ".json"
    assert client.get(f"/api/tools/runs/{run['id']}/files/{path}").status_code == 404


@pytest.mark.usefixtures("layers")
@pytest.mark.parametrize(
    ("size", "message"),
    [
        (13, "Bad luck"),
        (14, "Internal error"),
        (15, "The data of a layer does not exist any more"),
    ],
)
def test_failure(client: TestClient, tools: Tools, size: int, message: str) -> None:
    run = _run(
        client, "summary", inputs={"rows": {"layer": "v"}}, params={"size": size}
    )
    assert (run["status"], run["error"]) == ("failed", message)
    assert run["log"][-1]["level"] == "error"
    assert "secret" not in json.dumps(run)


@pytest.mark.usefixtures("layers")
def test_selection(client: TestClient, tools: Tools) -> None:
    run = _run(client, "pick", inputs={"layer": {"layer": "v"}})
    assert run["selections"] == [{"layer_id": "v", "fids": [3, 1]}]


def test_files(client: TestClient, tools: Tools) -> None:
    upload = _upload(client, "data.xyz", b"old")
    assert upload["type"] == "file"
    source = {"source": {"upload": upload["upload_id"]}}
    for _ in range(2):  # the upload is still there after the first run
        run = _run(client, "unpack", inputs=source, output={"mode": "export"})
        assert [f["name"] for f in run["files"]] == ["data.xyz", "a b.txt"]
        url = f"/api/tools/runs/{run['id']}/files/data.xyz"
        assert client.get(url).content == b"old"


def test_upload_that_is_not_a_raster(client: TestClient, tools: Tools) -> None:
    upload = _upload(client, "dem.tif", b"<VRTDataset></VRTDataset>")
    run = _run(client, "pixels", inputs={"raster": {"upload": upload["upload_id"]}})
    assert run["status"] == "failed"
    assert run["error"] == "The raster cannot be read"


def test_upload_too_large(client: TestClient, tools: Tools, settings: Any) -> None:
    settings.max_upload_size_bytes = 3
    resp = client.post("/api/tools/uploads", files={"file": ("a.csv", b"1234")})
    assert resp.status_code == 413


@pytest.mark.usefixtures("layers")
def test_batch(client: TestClient, tools: Tools) -> None:
    body: dict[str, Any] = {
        "items": [
            {"inputs": {"rows": {"layer": "v"}}},
            {"inputs": {"rows": {"layer": "t"}}, "params": {"size": 13}},
            {"inputs": {"rows": {"layer": "v2"}}},
        ],
        "output": {"mode": "auto"},
    }
    resp = client.post("/api/tools/summary/batch", json=body)
    assert resp.status_code == 202, resp.text
    run = _wait(client, resp.json())
    assert run["status"] == "completed"
    assert run["items"] == [
        {"index": 0, "status": "completed", "error": None},
        {"index": 1, "status": "failed", "error": "Bad luck"},
        {"index": 2, "status": "completed", "error": None},
    ]
    assert [r["name"] for r in run["reports"]] == ["Summary Roads", "Summary Rivers"]
    assert {e["source"] for e in run["log"]} == {"", "1", "2", "3"}

    body["items"] = body["items"][1:2]
    run = _wait(client, client.post("/api/tools/summary/batch", json=body).json())
    assert (run["status"], run["error"]) == ("failed", "All items failed")


# --- cancel and shutdown


def _start_slow(client: TestClient, tool: str = "slow") -> dict[str, Any]:
    body: dict[str, Any] = {"output": {"mode": "auto"}}
    resp = client.post(f"/api/tools/{tool}/run", json=body)
    assert resp.status_code == 202, resp.text
    return resp.json()


def test_cancel_while_running(client: TestClient, tools: Tools) -> None:
    run = _start_slow(client)
    assert tools.started.wait(5)
    url = f"/api/tools/runs/{run['id']}"
    assert client.get(url).json()["status"] == "processing"
    assert client.post(f"{url}/cancel").status_code == 202
    run = _wait(client, run)
    assert (run["status"], run["error"]) == ("cancelled", None)
    # Cancelling again changes nothing.
    assert client.post(f"{url}/cancel").json()["status"] == "cancelled"


def test_cancel_while_waiting(client: TestClient, tools: Tools, settings: Any) -> None:
    settings.max_concurrent_runs = 1
    first, second, third = (_start_slow(client) for _ in range(3))
    assert tools.started.wait(5)
    resp = client.post(f"/api/tools/runs/{second['id']}/cancel")
    assert resp.json()["status"] == "cancelled"
    assert client.get(f"/api/tools/runs/{third['id']}").json()["status"] == "pending"
    tools.release.set()
    assert _wait(client, first)["status"] == "completed"
    assert _wait(client, third)["status"] == "completed"


def test_unknown_run(client: TestClient, tools: Tools) -> None:
    for run_id in ("x", "0" * 32):
        assert client.get(f"/api/tools/runs/{run_id}").status_code == 404
        assert client.post(f"/api/tools/runs/{run_id}/cancel").status_code == 404
        assert client.get(f"/api/tools/runs/{run_id}/files/a").status_code == 404


def test_shutdown(client: TestClient, tools: Tools, settings: Any) -> None:
    settings.max_concurrent_runs = 1
    running, waiting = _start_slow(client, "stubborn"), _start_slow(client)
    assert tools.started.wait(5)
    runner: ToolRunner = client.app.state.tool_runner  # ty: ignore[missing-attribute]
    begin = time.monotonic()
    runner.shutdown(timeout=0.1)
    assert time.monotonic() - begin < 5
    run = client.get(f"/api/tools/runs/{waiting['id']}").json()
    assert (run["status"], run["error"]) == ("failed", INTERRUPTED)
    resp = client.post("/api/tools/slow/run", json={"output": {"mode": "auto"}})
    assert resp.status_code == 503
    tools.release.set()
    _wait(client, running)


# --- checks before the start

AUTO = {"mode": "auto"}


@pytest.mark.usefixtures("layers")
@pytest.mark.parametrize(
    ("tool", "body", "message"),
    [
        ("summary", {"output": AUTO}, "rows: an input is needed"),
        ("summary", {"inputs": {"x": {"layer": "v"}}, "output": AUTO}, "Unknown input"),
        (
            "summary",
            {"inputs": {"rows": {"layer": "gone"}}, "output": AUTO},
            "does not exist",
        ),
        (
            "summary",
            {"inputs": {"rows": {"upload": "0" * 32}}, "output": AUTO},
            "does not exist any more",
        ),
        (
            "summary",
            {"inputs": {"rows": {"layer": "r"}}, "output": AUTO},
            "needs a table or vector layer, which Heights is not",
        ),
        (
            "summary",
            {"inputs": {"rows": [{"layer": "v"}, {"layer": "v2"}]}, "output": AUTO},
            "only one input",
        ),
        (
            "summary",
            {"inputs": {"rows": {"layer": "v", "fids": []}}, "output": AUTO},
            "no features are selected",
        ),
        (
            "summary",
            {
                "inputs": {"rows": {"layer": "v"}},
                "params": {"size": -1},
                "output": AUTO,
            },
            "size: must be at least 0",
        ),
        (
            "summary",
            {"inputs": {"rows": {"layer": "v"}}, "params": {"y": 1}, "output": AUTO},
            "Unknown parameter",
        ),
        (
            "summary",
            {"inputs": {"rows": {"layer": "v"}}, "output": {"mode": "new"}},
            "cannot be saved",
        ),
        (
            "summary",
            {
                "inputs": {"rows": {"layer": "v"}},
                "output": {"mode": "export", "format": "shp"},
            },
            "json, csv",
        ),
        (
            "shapes",
            {"inputs": {"layer": {"layer": "t"}}, "output": {"mode": "new"}},
            "needs a vector layer",
        ),
        (
            "shapes",
            {"inputs": {"layer": {"layer": "v"}}, "output": AUTO},
            "Choose what to do",
        ),
        (
            "shapes",
            {
                "inputs": {"layer": {"layer": "v"}},
                "output": {"mode": "new", "name": "a/b"},
            },
            "Layer name",
        ),
        (
            "shapes",
            {
                "inputs": {"layer": {"layer": "v", "fids": [1]}},
                "output": {"mode": "in_place"},
            },
            "selected features only",
        ),
        (
            "fields",
            {"inputs": {"rows": {"layer": "v"}}, "output": {"mode": "in_place"}},
            "cannot change the layer itself",
        ),
        (
            "fields",
            {
                "inputs": {"rows": {"layer": "t"}},
                "output": {"mode": "export", "format": "gpkg"},
            },
            "csv, xlsx",
        ),
        (
            "unpack",
            {"inputs": {"source": {"layer": "v"}}, "output": {"mode": "export"}},
            "needs a file",
        ),
    ],
)
def test_bad_requests(
    client: TestClient, tools: Tools, tool: str, body: dict[str, Any], message: str
) -> None:
    resp = client.post(f"/api/tools/{tool}/run", json=body)
    assert resp.status_code == 400, resp.text
    assert message in resp.json()["detail"]


@pytest.mark.usefixtures("layers")
def test_uploads_that_do_not_fit(client: TestClient, tools: Tools) -> None:
    source = {"upload": _upload(client, "people.csv")["upload_id"]}
    for tool, output, message in (
        ("shapes", {"mode": "new"}, "needs a vector layer, which people.csv is not"),
        ("pixels", AUTO, "needs a raster layer"),
    ):
        name = "raster" if tool == "pixels" else "layer"
        resp = client.post(
            f"/api/tools/{tool}/run", json={"inputs": {name: source}, "output": output}
        )
        assert resp.status_code == 400
        assert message in resp.json()["detail"]
    source = {"upload": _upload(client, "roads.geojson")["upload_id"]}
    for tool, output, message in (
        ("shapes", {"mode": "in_place"}, "Only a stored layer"),
        ("pick", AUTO, "only be selected in a stored layer"),
    ):
        resp = client.post(
            f"/api/tools/{tool}/run",
            json={"inputs": {"layer": source}, "output": output},
        )
        assert resp.status_code == 400
        assert message in resp.json()["detail"]


@pytest.mark.usefixtures("layers")
def test_bad_batches(client: TestClient, tools: Tools) -> None:
    url = "/api/tools/shapes/batch"
    item = {"inputs": {"layer": {"layer": "v"}}}
    resp = client.post(
        url, json={"items": [item, item], "output": {"mode": "in_place"}}
    )
    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("Item 2: A layer can only be changed by")
    resp = client.post(url, json={"items": [item, {}], "output": {"mode": "new"}})
    assert resp.json()["detail"] == "Item 2: layer: an input is needed"
    resp = client.post(url, json={"items": [], "output": {"mode": "new"}})
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"output": {"mode": "delete"}},
        {"output": AUTO, "inputs": {"rows": {"layer": "v", "path": "/etc/passwd"}}},
        {"output": AUTO, "inputs": {"rows": {"url": "http://localhost"}}},
    ],
)
def test_wrong_structure(
    client: TestClient, tools: Tools, body: dict[str, Any]
) -> None:
    assert client.post("/api/tools/summary/run", json=body).status_code == 422


# --- pipelines


def _pipeline(tools: Tools) -> dict[str, Any]:
    pipeline = Pipeline("Model", registry=tools.registry)
    rows = pipeline.add_input(Port("rows", "vector"))
    size = pipeline.add_param(Param("size", "number", 1))
    summary = pipeline.add("summary", rows=rows, size=size)
    picked = pipeline.add("pick", layer=rows)
    pipeline.set_output("numbers", summary)
    pipeline.set_output("found", picked)
    return pipeline.to_dict()


@pytest.mark.usefixtures("layers")
def test_pipeline(client: TestClient, tools: Tools) -> None:
    body: dict[str, Any] = {"pipeline": _pipeline(tools)}
    assert client.post("/api/pipelines/check", json=body).json() == {"problems": []}
    body |= {"inputs": {"rows": {"layer": "v"}}, "params": {"size": 3}, "output": AUTO}
    resp = client.post("/api/pipelines/run", json=body)
    assert resp.status_code == 202, resp.text
    run = _wait(client, resp.json())
    assert run["status"] == "completed", run["error"]
    assert (run["tool"], run["name"]) == ("pipeline", "Model")
    assert len(run["reports"]) == len(run["selections"]) == 1

    body["params"] = {"size": 14}
    run = _wait(client, client.post("/api/pipelines/run", json=body).json())
    assert run["error"] == "summary: Internal error"
    assert "secret" not in json.dumps(run)


@pytest.mark.usefixtures("layers")
def test_bad_pipelines(client: TestClient, tools: Tools) -> None:
    good = _pipeline(tools)
    unknown = json.loads(json.dumps(good).replace('"summary"', '"nothing"'))
    unhashable = {**good, "steps": [{"id": "a", "tool": ["x"]}]}
    many = {**good, "steps": [{"id": str(i), "tool": "slow"} for i in range(201)]}
    for data, message in (
        ({}, "missing"),
        (unknown, "unknown tool"),
        (unhashable, "Not a pipeline"),
        (many, "more than 200 steps"),
    ):
        body = {"pipeline": data}
        problems = client.post("/api/pipelines/check", json=body).json()["problems"]
        assert any(message in p for p in problems), problems
        resp = client.post("/api/pipelines/run", json={**body, "output": AUTO})
        assert resp.status_code == 400
    wrong_limit = json.loads(json.dumps(good))
    wrong_limit["params"][0]["minimum"] = "a"
    request: dict[str, Any] = {
        "pipeline": wrong_limit,
        "inputs": {"rows": {"layer": "v"}},
        "output": AUTO,
    }
    assert client.post("/api/pipelines/run", json=request).status_code == 400


# --- housekeeping


def test_leftover_tables_are_dropped(
    client: TestClient, tools: Tools, settings: Any
) -> None:
    class Pool:
        """Records statements; pretends that the first table is a layer."""

        def __init__(self) -> None:
            self.statements: list[str] = []

        def connection(self) -> Any:
            return self

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None: ...

        def execute(self, query: Any, params: Any = None) -> Any:
            if params is None:
                self.statements.append(query.as_string(None))
            row = (1,) if params == ("vec_a",) else None
            return type("Cursor", (), {"fetchone": lambda _self: row})()

    runner = ToolRunner(settings)
    record = runner.store.create("a", "A")
    record.journal.write_text("vec_a\nvec_b\n")
    record.finish("completed")
    runner.store.close(record)
    pool: Any = Pool()
    runner.housekeeping(pool)
    assert pool.statements == ['DROP TABLE IF EXISTS "layer_data"."vec_b"']
    assert not record.journal.exists()


def test_no_room_for_temporary_files(
    client: TestClient, tools: Tools, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _full(*_args: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(ToolRunner, "_workspace", _full)
    run = _run(client, "slow")
    assert (run["status"], run["error"]) == ("failed", "Internal error")


def test_queue_is_limited(
    client: TestClient, tools: Tools, monkeypatch: pytest.MonkeyPatch, settings: Any
) -> None:
    monkeypatch.setattr("app.services.toolbox.runner.MAX_WAITING", 1)
    settings.max_concurrent_runs = 1
    _start_slow(client)
    assert tools.started.wait(5)
    _start_slow(client)
    resp = client.post("/api/tools/slow/run", json={"output": AUTO})
    assert resp.status_code == 503


def test_sanitised_upload_names(client: TestClient, tools: Tools) -> None:
    upload = _upload(client, "../../.info.json", b"{}")
    assert upload["filename"] == "info.json"
