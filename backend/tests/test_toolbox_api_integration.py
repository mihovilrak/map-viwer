"""Tools API against a real PostGIS and GDAL: inputs, results and plain tables."""

from __future__ import annotations

import dataclasses
import io
import json
import subprocess
import threading
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from mapviewer import (
    CatalogueEntry,
    Param,
    Pipeline,
    Port,
    Raster,
    Registry,
    RunContext,
    Table,
    Vector,
    catalogue,
    library,
    tools,
)
from mapviewer.postgis import Workspace
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.api import deps
from app.services.toolbox.listing import Toolbox
from conftest import SAMPLE_DIR, TESTDATA_DIR

pytestmark = pytest.mark.integration
library.load()

POINTS = SAMPLE_DIR / "points_wgs84.geojson"
POLYGONS = SAMPLE_DIR / "polygons_3857.geojson"
RASTER = TESTDATA_DIR / "sample.tif"
CSV = "Name;code;Size;when;x;y\nŽupanja;00123;1.5;2026-01-02;1;2\nIlok;7;2;;3;4\n"
NEW = {"mode": "new"}


class Gate:
    """Lets a test do something while a tool is running."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        self.release = threading.Event()


def _entry(id_: str, delivery: str) -> CatalogueEntry:
    return CatalogueEntry(
        id=id_,
        name=id_,
        category="Test",
        group="Test",
        engine="postgis",
        functions=(),
        inputs=(),
        output="any",
        delivery=tuple(delivery.split("|")),
        stage=1,
        description="Test",
    )


def _test_tools(gate: Gate) -> Toolbox:
    registry = Registry()
    registry.add(tools["buffer"])
    registry.add(tools["centroids"])
    layer = Port("layer", "vector")

    @registry.tool("gated", "Gated", inputs=[layer], outputs=[Port("result", "vector")])
    def gated(context: RunContext, layer: Vector) -> Vector:
        ws = Workspace.of(context)
        result = ws.create_vector(
            sql.SQL("SELECT * FROM {} AS t").format(ws.relation(layer)),
            srid=layer.srid,
            name=layer.name,
        )
        gate.reached.set()
        assert gate.release.wait(20)
        return result

    @registry.tool("sleep", "Sleep", outputs=[Port("result", "table")])
    def sleep(context: RunContext) -> Table:
        gate.reached.set()
        return Workspace.of(context).create_table(
            sql.SQL("SELECT 1 AS a, pg_sleep(60) IS NULL AS b")
        )

    @registry.tool(
        "keep_rows",
        "Keep rows",
        inputs=[Port("rows", "table")],
        outputs=[Port("result", "table", follows="rows")],
        params=[Param("condition", "expression")],
    )
    def keep_rows(context: RunContext, rows: Table, condition: str) -> Table:
        ws = Workspace.of(context)
        found = ws.condition(rows, condition)
        attributes, _ = ws.attributes(rows, "t")
        return ws.create_like(
            rows,
            sql.SQL("SELECT t.fid {} {} FROM {} AS t WHERE {}").format(
                ws.geometry(rows, "t"), attributes, ws.relation(rows), found.sql
            ),
            found.params,
            name=f"{rows.name} rows",
        )

    @registry.tool("same", "Same", inputs=[layer], outputs=[Port("result", "vector")])
    def same(context: RunContext, layer: Vector) -> Vector:
        return layer

    @registry.tool(
        "add_one",
        "Add one",
        inputs=[Port("raster", "raster")],
        outputs=[Port("result", "raster")],
        params=[Param("type", "choice", "float32", choices=("uint8", "float32"))],
    )
    def add_one(context: RunContext, raster: Raster, type: str) -> Raster:
        path = Workspace.of(context).new_file(".tif")
        with rasterio.open(raster.path) as src:
            profile = {**src.profile, "driver": "GTiff", "dtype": type}
            values = src.read() + 1
        if type == "uint8":
            values = values.clip(0, 255)
            profile["nodata"] = None
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(values.astype(type))
        return Raster(path, f"{raster.name} plus one")

    registry.add(dataclasses.replace(tools["centroids"], id="to_points"))
    entries = [e for e in catalogue() if e.id in ("buffer", "centroids")]
    entries += [
        _entry("to_points", "new|in_place"),
        _entry("gated", "new|in_place"),
        _entry("sleep", "new"),
        _entry("keep_rows", "new|in_place|export"),
        _entry("same", "new|in_place|export"),
        _entry("add_one", "new|in_place|export"),
    ]
    return Toolbox(registry, entries)


@pytest.fixture
def gate() -> Gate:
    return Gate()


@pytest.fixture
def client(
    pg_client: TestClient, pg_pool: ConnectionPool, gate: Gate
) -> Iterator[TestClient]:
    """Client with the test tools; checks that no table is left behind."""
    toolbox = _test_tools(gate)
    pg_client.app.dependency_overrides[deps.get_toolbox] = lambda: toolbox  # ty: ignore[missing-attribute]
    before = _orphans(pg_pool)
    yield pg_client
    gate.release.set()
    runner = getattr(pg_client.app.state, "tool_runner", None)  # ty: ignore[missing-attribute]
    if runner is not None:
        runner.shutdown()
        assert runner.store.leftover_tables() == {}
    assert _orphans(pg_pool) == before


def _orphans(pool: ConnectionPool) -> set[str]:
    """Return the tables in ``layer_data`` that belong to no layer."""
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'layer_data'"
            " AND tablename NOT IN"
            " (SELECT table_name FROM layers WHERE table_name IS NOT NULL)"
        ).fetchall()
    return {row[0] for row in rows}


def _add_layer(
    client: TestClient, source: Path | tuple[str, bytes], name: str
) -> dict[str, Any]:
    if isinstance(source, Path):
        source = (source.name, source.read_bytes())
    resp = client.post(
        "/api/layers/upload", files={"file": source}, data={"layer_name": name}
    )
    assert resp.status_code == 202, resp.text
    job = client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "completed", job["error"]
    return job["layer"]


@pytest.fixture
def points(client: TestClient) -> dict[str, Any]:
    return _add_layer(client, POINTS, "Towns")


@pytest.fixture
def polygons(client: TestClient) -> dict[str, Any]:
    return _add_layer(client, POLYGONS, "Parks")


@pytest.fixture
def people(client: TestClient) -> dict[str, Any]:
    return _add_layer(client, ("people.csv", CSV.encode("cp1250")), "People")


def _wait(client: TestClient, resp: Any) -> dict[str, Any]:
    assert resp.status_code == 202, resp.text
    run = resp.json()
    deadline = time.monotonic() + 60
    while run["status"] in ("pending", "processing"):
        assert time.monotonic() < deadline, run
        time.sleep(0.05)
        run = client.get(f"/api/tools/runs/{run['id']}").json()
    return run


def _run(client: TestClient, tool: str, **body: Any) -> dict[str, Any]:
    run = _wait(client, client.post(f"/api/tools/{tool}/run", json=body))
    assert run["status"] == "completed", run["error"]
    return run


def _rows(client: TestClient, layer: dict[str, Any], **body: Any) -> dict[str, Any]:
    resp = client.post(f"/api/layers/{layer['id']}/rows", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _upload(client: TestClient, name: str, data: bytes) -> dict[str, str]:
    resp = client.post("/api/tools/uploads", files={"file": (name, data)})
    assert resp.status_code == 201, resp.text
    return {"upload": resp.json()["upload_id"]}


def _add_point(client: TestClient, layer: dict[str, Any]) -> int:
    """Add a feature with the geometry editor and return its id."""
    geometry = {"type": "Point", "coordinates": [1779065.5, 5748213.5]}
    resp = client.post(
        f"/api/layers/{layer['id']}/features/save",
        json={"added": [{"id": -1, "geometry": geometry, "values": {"name": "New"}}]},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["saved"][0]["fid"]


# --- results


def test_new_layer(client: TestClient, points: dict[str, Any]) -> None:
    body: dict[str, Any] = {"inputs": {"layer": {"layer": points["id"]}}, "output": NEW}
    run = _run(client, "centroids", **body)
    [layer] = run["layers"]
    assert layer == client.get(f"/api/layers/{layer['id']}").json()
    assert layer["name"] == "Towns centroids"
    assert (layer["provider"], layer["geom_type"]) == ("postgis", "MultiPoint")
    assert (layer["srid"], layer["source"]) == (4326, "Made with Centroids")
    assert layer["bbox"] == pytest.approx(points["bbox"])
    assert _rows(client, layer)["rows"] == _rows(client, points)["rows"]
    assert client.get(f"/tiles/vector/{layer['id']}/0/0/0.pbf").status_code == 200
    assert _add_point(client, layer) == points_count(client, points) + 1

    [second] = _run(client, "centroids", **body)["layers"]
    assert second["name"] == "Towns centroids (2)"
    body["output"] = {"mode": "new", "name": "Middle"}
    [third] = _run(client, "centroids", **body)["layers"]
    assert third["name"] == "Middle"


def points_count(client: TestClient, layer: dict[str, Any]) -> int:
    return _rows(client, layer)["total"]


def test_selected_features(client: TestClient, points: dict[str, Any]) -> None:
    source = {"layer": points["id"], "fids": [2, 3]}
    for tool in ("centroids", "same"):
        run = _run(client, tool, inputs={"layer": source}, output=NEW)
        rows = _rows(client, run["layers"][0])["rows"]
        assert rows == _rows(client, points)["rows"][1:3]
    assert points_count(client, points) > 3


def test_in_place(client: TestClient, polygons: dict[str, Any]) -> None:
    before = _rows(client, polygons)
    run = _run(
        client,
        "to_points",
        inputs={"layer": {"layer": polygons["id"]}},
        output={"mode": "in_place"},
    )
    [layer] = run["layers"]
    assert layer["id"] == polygons["id"]
    assert layer["name"] == "Parks"
    assert layer["geom_type"] == "MultiPoint"
    assert layer["data_version"] == polygons["data_version"] + 1
    assert layer == client.get(f"/api/layers/{layer['id']}").json()
    assert layer["bbox"] != polygons["bbox"]
    assert _rows(client, layer) == before

    # The new table works like the old one: ids count on, and it can be edited.
    fid = _add_point(client, layer)
    assert fid == max(row["fid"] for row in before["rows"]) + 1
    assert client.get(f"/tiles/vector/{layer['id']}/0/0/0.pbf").status_code == 200
    body: dict[str, Any] = {"field": "size", "expression": "$id", "new_type": "integer"}
    resp = client.post(f"/api/layers/{layer['id']}/calculate", json=body)
    assert resp.json()["updated"] == before["total"] + 1


def test_in_place_with_the_same_table(
    client: TestClient, points: dict[str, Any]
) -> None:
    before = _rows(client, points)
    run = _run(
        client,
        "same",
        inputs={"layer": {"layer": points["id"]}},
        output={"mode": "in_place"},
    )
    assert _rows(client, run["layers"][0]) == before


def test_in_place_conflict(
    client: TestClient, points: dict[str, Any], gate: Gate
) -> None:
    resp = client.post(
        "/api/tools/gated/run",
        json={
            "inputs": {"layer": {"layer": points["id"]}},
            "output": {"mode": "in_place"},
        },
    )
    assert gate.reached.wait(20)
    cell = {"fid": 1, "field": "name", "value": "Changed"}
    assert client.post(f"/api/layers/{points['id']}/cell", json=cell).status_code == 200
    gate.release.set()
    run = _wait(client, resp)
    assert run["status"] == "failed"
    assert "changed while the tool was running" in run["error"]
    assert run["layers"] == []
    layer = client.get(f"/api/layers/{points['id']}").json()
    assert layer["data_version"] == points["data_version"] + 1
    assert _rows(client, layer)["rows"][0]["values"][0] == "Changed"


def test_layer_deleted_during_the_run(
    client: TestClient, points: dict[str, Any], gate: Gate
) -> None:
    resp = client.post(
        "/api/tools/gated/run",
        json={
            "inputs": {"layer": {"layer": points["id"]}},
            "output": {"mode": "in_place"},
        },
    )
    assert gate.reached.wait(20)
    assert client.delete(f"/api/layers/{points['id']}").status_code == 204
    gate.release.set()
    run = _wait(client, resp)
    assert (run["status"], run["error"]) == (
        "failed",
        "The layer was deleted while the tool was running",
    )


# --- files


def _features(path: Path) -> list[dict[str, Any]]:
    """Read a file with GDAL, in its own coordinate system."""
    source = f"/vsizip/{path}" if path.suffix == ".zip" else str(path)
    out = subprocess.run(
        ["ogr2ogr", "-f", "GeoJSON", "-preserve_fid", "/vsistdout/", source],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)["features"]


def _download(client: TestClient, run: dict[str, Any], folder: Path) -> Path:
    [file] = run["files"]
    resp = client.get(f"/api/tools/runs/{run['id']}/files/{file['name']}")
    assert resp.status_code == 200
    assert len(resp.content) == file["size"]
    path = folder / file["name"]
    path.write_bytes(resp.content)
    return path


@pytest.mark.parametrize("format_", ["gpkg", "geojson", "shp", "kml", "fgb"])
def test_export_vector(
    client: TestClient, polygons: dict[str, Any], tmp_path: Path, format_: str
) -> None:
    output = {"mode": "export", "format": format_}
    inputs = {"layer": {"layer": polygons["id"]}}
    run = _run(client, "same", inputs=inputs, output=output)
    assert run["layers"] == []
    path = _download(client, run, tmp_path)
    if format_ == "shp":
        assert path.name == "Parks.zip"
        with zipfile.ZipFile(path) as archive:
            assert {Path(n).suffix for n in archive.namelist()} == {
                *(".shp", ".shx", ".dbf", ".prj", ".cpg")
            }
    else:
        assert path.name == f"Parks.{format_}"
    features = _features(path)
    assert len(features) == 8
    names = {name.lower() for name in features[0]["properties"]}
    # Shapefiles have room for ten characters.
    assert {"name", "area_km2"} <= names
    assert any(name.startswith("establishe") for name in names)
    [first] = [f for f in features if "Plitvice Lakes" in f["properties"].values()]
    point = first["geometry"]["coordinates"]
    while isinstance(point[0], list):
        point = point[0]
    if format_ in ("geojson", "kml"):
        assert point[:2] == pytest.approx([15.69, 44.9], abs=0.2)
    else:
        assert point[:2] == pytest.approx([1746150, 5606155], abs=20_000)
    if format_ in ("gpkg", "geojson"):
        fids = [row["fid"] for row in _rows(client, polygons)["rows"]]
        assert sorted(f["id"] for f in features) == fids


def test_export_dxf(
    client: TestClient, polygons: dict[str, Any], tmp_path: Path
) -> None:
    run = _run(
        client,
        "same",
        inputs={"layer": {"layer": polygons["id"]}},
        output={"mode": "export", "format": "dxf"},
    )
    assert len(_features(_download(client, run, tmp_path))) >= 8


def test_export_csv(client: TestClient, points: dict[str, Any], tmp_path: Path) -> None:
    run = _run(
        client,
        "centroids",
        inputs={"layer": {"layer": points["id"], "fids": [1]}},
        output={"mode": "export", "format": "csv"},
    )
    text = _download(client, run, tmp_path).read_text(encoding="utf-8-sig")
    assert text.splitlines() == [
        "fid,name,county,population,capital",
        "1,Zagreb,City of Zagreb,767131,true",
    ]


def test_mixed_geometries_are_no_shapefile(client: TestClient) -> None:
    collection = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {}, "geometry": geometry}
            for geometry in (
                {"type": "Point", "coordinates": [15, 45]},
                {"type": "LineString", "coordinates": [[15, 45], [16, 45]]},
            )
        ],
    }
    source = _upload(client, "mixed.geojson", json.dumps(collection).encode())
    resp = client.post(
        "/api/tools/centroids/run",
        json={"inputs": {"layer": source}, "output": NEW},
    )
    assert _wait(client, resp)["layers"][0]["geom_type"] == "MultiPoint"
    resp = client.post(
        "/api/tools/same/run",
        json={
            "inputs": {"layer": source},
            "output": {"mode": "export", "format": "shp"},
        },
    )
    run = _wait(client, resp)
    assert run["status"] == "failed"
    assert "only one kind of geometry" in run["error"]


# --- uploads, pipelines and batches


def test_upload_as_input(client: TestClient) -> None:
    source = _upload(client, "towns.geojson", POINTS.read_bytes())
    run = _run(client, "centroids", inputs={"layer": source}, output=NEW)
    assert run["layers"][0]["name"] == "towns centroids"
    assert len(client.get("/api/layers").json()) == 1
    zipped = _upload(
        client, "airports.zip", (TESTDATA_DIR / "sample_shapefile.zip").read_bytes()
    )
    run = _run(client, "same", inputs={"layer": zipped}, output=NEW)
    assert run["layers"][0]["name"] == "airports"


def test_virtual_datasets_are_refused(client: TestClient, tmp_path: Path) -> None:
    """A file must not make GDAL read other files of the server."""
    secret = tmp_path / "secret.geojson"
    secret.write_bytes(POINTS.read_bytes())
    vrt = (
        f'<OGRVRTDataSource><OGRVRTLayer name="secret"><SrcDataSource>{secret}'
        "</SrcDataSource><SrcLayer>secret</SrcLayer></OGRVRTLayer></OGRVRTDataSource>"
    )
    source = _upload(client, "innocent.geojson", vrt.encode())
    resp = client.post(
        "/api/tools/same/run", json={"inputs": {"layer": source}, "output": NEW}
    )
    assert _wait(client, resp)["status"] == "failed"


def test_pipeline(client: TestClient, points: dict[str, Any]) -> None:
    pipeline = Pipeline("Rings")
    layer = pipeline.add_input(Port("towns", "vector"))
    near = pipeline.add("buffer", id="near", layer=layer, distance=1000)
    far = pipeline.add("buffer", id="far", layer=near, distance=500)
    middle = pipeline.add("centroids", layer=far)
    pipeline.set_output("far", far)
    pipeline.set_output("middle", middle)
    resp = client.post(
        "/api/pipelines/run",
        json={
            "pipeline": pipeline.to_dict(),
            "inputs": {"towns": {"layer": points["id"]}},
            "output": {"mode": "new", "name": "Result"},
        },
    )
    run = _wait(client, resp)
    assert run["status"] == "completed", run["error"]
    layers = {layer["name"]: layer for layer in run["layers"]}
    assert layers.keys() == {"Result far", "Result middle"}
    assert layers["Result far"]["geom_type"] == "MultiPolygon"
    assert {"near", "far", "centroids"} <= {e["source"] for e in run["log"]}


def test_batch_with_a_broken_file(client: TestClient, points: dict[str, Any]) -> None:
    broken = _upload(client, "broken.geojson", b"{not json")
    body: dict[str, Any] = {
        "items": [
            {"inputs": {"layer": {"layer": points["id"]}}},
            {"inputs": {"layer": broken}},
            {"inputs": {"layer": _upload(client, "b.geojson", POINTS.read_bytes())}},
        ],
        "output": {"mode": "new", "name": "Middle"},
    }
    run = _wait(client, client.post("/api/tools/centroids/batch", json=body))
    assert run["status"] == "completed"
    assert [i["status"] for i in run["items"]] == ["completed", "failed", "completed"]
    assert "ogrinfo failed" in run["items"][1]["error"]
    assert [layer["name"] for layer in run["layers"]] == ["Middle Towns", "Middle b"]


def test_cancel_a_query(client: TestClient, gate: Gate) -> None:
    resp = client.post("/api/tools/sleep/run", json={"output": NEW})
    assert gate.reached.wait(20)
    begin = time.monotonic()
    assert client.post(f"/api/tools/runs/{resp.json()['id']}/cancel").status_code == 202
    run = _wait(client, resp)
    assert (run["status"], run["error"]) == ("cancelled", None)
    assert time.monotonic() - begin < 20


# --- rasters


@pytest.fixture
def heights(client: TestClient) -> dict[str, Any]:
    return _add_layer(client, RASTER, "Heights")


def _cog(client: TestClient, layer: dict[str, Any]) -> Path:
    settings = client.app.state.tool_runner._settings  # ty: ignore[missing-attribute]
    [path] = settings.raster_cache_dir.glob(f"{layer['id']}*.tif")
    return path


def test_raster_results(client: TestClient, heights: dict[str, Any]) -> None:
    inputs = {"raster": {"layer": heights["id"]}}
    [layer] = _run(client, "add_one", inputs=inputs, output=NEW)["layers"]
    assert (layer["provider"], layer["srid"]) == ("cog", heights["srid"])
    assert layer["name"] == "Heights plus one"
    old, new = _cog(client, heights), _cog(client, layer)
    with rasterio.open(old) as a, rasterio.open(new) as b:
        before = a.read()
        np.testing.assert_array_equal(b.read(), before + 1)

    run = _run(client, "add_one", inputs=inputs, output={"mode": "in_place"})
    [changed] = run["layers"]
    assert changed["id"] == heights["id"]
    assert changed["data_version"] == heights["data_version"] + 1
    path = _cog(client, heights)  # the old file is gone
    assert path != old
    with rasterio.open(path) as src:
        np.testing.assert_array_equal(src.read(), before + 1)
    assert client.get(f"/tiles/raster/{heights['id']}/0/0/0.png").status_code == 200


@pytest.mark.parametrize("type_", ["uint8", "float32"])
@pytest.mark.parametrize("format_", ["tif", "png"])
def test_export_raster(client: TestClient, format_: str, type_: str) -> None:
    source = _upload(client, "dem.tif", RASTER.read_bytes())
    run = _run(
        client,
        "add_one",
        inputs={"raster": source},
        params={"type": type_},
        output={"mode": "export", "format": format_},
    )
    [file] = run["files"]
    assert file["name"] == f"dem plus one.{format_}"
    resp = client.get(f"/api/tools/runs/{run['id']}/files/{file['name']}")
    with rasterio.open(io.BytesIO(resp.content)) as src:
        assert src.driver == ("GTiff" if format_ == "tif" else "PNG")
        assert src.dtypes[0] == ("uint8" if format_ == "png" else type_)


# --- plain tables


def test_csv_upload(
    client: TestClient, people: dict[str, Any], pg_pool: ConnectionPool
) -> None:
    assert people["provider"] == "table"
    assert [people[k] for k in ("geom_type", "srid", "bbox")] == [None, None, None]
    assert people["source"] == "people.csv"
    page = _rows(client, people)
    assert [(f["name"], f["kind"]) for f in page["fields"]] == [
        ("Name", "text"),
        ("code", "text"),
        ("Size", "number"),
        ("when", "date"),
        ("x", "number"),
        ("y", "number"),
    ]
    assert page["rows"] == [
        {"fid": 1, "values": ["Županja", "00123", 1.5, "2026-01-02", 1, 2]},
        {"fid": 2, "values": ["Ilok", "7", 2, None, 3, 4]},
    ]
    url = f"/api/layers/{people['id']}"
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    with pg_pool.connection() as conn:
        row = conn.execute(
            "SELECT to_regclass(%s)", (f"layer_data.vec_{people['id']}",)
        ).fetchone()
    assert row == (None,)


def test_attributes_of_tables(client: TestClient, people: dict[str, Any]) -> None:
    url = f"/api/layers/{people['id']}"
    body: dict[str, Any] = {"field": "d", "expression": "x * 2", "new_type": "integer"}
    resp = client.post(f"{url}/calculate", json=body)
    assert resp.status_code == 200, resp.text
    assert resp.json()["layer"]["data_version"] == people["data_version"] + 1
    cell = {"fid": 1, "field": "Name", "value": "A"}
    assert client.post(f"{url}/cell", json=cell).json()["value"] == "A"
    selected = client.post(f"{url}/select", json={"expression": "d = 6"}).json()
    assert selected == {"fids": [2]}
    assert client.post(f"{url}/export", json={}).status_code == 200

    for path, body in (
        ("/select", {"expression": "$area > 1"}),
        ("/rows", {"filter": "$x > 1"}),
        ("/calculate", {"field": "d", "expression": "$length"}),
        ("/calculate", {"field": "d", "expression": "$y", "preview": True}),
    ):
        resp = client.post(url + path, json=body)
        assert resp.status_code == 400
        assert "no geometry" in resp.json()["detail"]
    for path, body in (
        ("/selection/bbox", {"fids": [1]}),
        ("/features/query", {"fids": [1]}),
        ("/features/save", {}),
    ):
        assert client.post(url + path, json=body).status_code == 400
    assert client.get(f"/tiles/vector/{people['id']}/0/0/0.pbf").status_code == 404
    assert client.get(f"/tiles/raster/{people['id']}/0/0/0.png").status_code == 404


@pytest.mark.parametrize(
    ("suffix", "driver"),
    [(".xlsx", "XLSX"), (".ods", "ODS"), (".dbf", "ESRI Shapefile")],
)
def test_other_table_files(
    client: TestClient, tmp_path: Path, suffix: str, driver: str
) -> None:
    csv = tmp_path / "in.csv"
    csv.write_text("NAME,CODE,SIZE\nŽupanja,00123,1.5\nIlok,00007,2.25\n", "utf-8")
    path = tmp_path / f"people{suffix}"
    subprocess.run(
        [
            *("ogr2ogr", "-f", driver, str(path), str(csv)),
            *("-lco", "ENCODING=UTF-8"),
            *("-oo", "AUTODETECT_TYPE=YES", "-sql"),
            'SELECT NAME, CAST(CODE AS character(5)) AS CODE, SIZE FROM "in"',
        ],
        check=True,
    )
    layer = _add_layer(client, path, "People")
    assert layer["provider"] == "table"
    page = _rows(client, layer)
    assert [(f["name"], f["kind"]) for f in page["fields"]] == [
        ("NAME", "text"),
        ("CODE", "text"),
        ("SIZE", "number"),
    ]
    assert page["rows"][1]["values"][0::2] == ["Ilok", 2.25]


def test_broken_tables(client: TestClient) -> None:
    for name, data, message in (
        ("a.csv", b"a,b\n1,2,3\n", "more values"),
        ("a.xlsx", b"x", "zip archive"),
        ("a.csv", b"", "empty"),
    ):
        resp = client.post("/api/layers/upload", files={"file": (name, data)})
        job = client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
        assert job["status"] == "failed"
        assert message in job["error"]


def test_tools_on_tables(
    client: TestClient, people: dict[str, Any], tmp_path: Path
) -> None:
    body: dict[str, Any] = {
        "inputs": {"rows": {"layer": people["id"]}},
        "params": {"condition": "x > 1"},
    }
    [layer] = _run(client, "keep_rows", **body, output=NEW)["layers"]
    assert layer["provider"] == "table"
    assert layer["name"] == "People rows"
    assert [r["fid"] for r in _rows(client, layer)["rows"]] == [2]

    run = _run(client, "keep_rows", **body, output={"mode": "export", "format": "xlsx"})
    [feature] = _features(_download(client, run, tmp_path))
    values = {k: v for k, v in feature["properties"].items() if v is not None}
    assert values == {"fid": 2, "Name": "Ilok", "code": "7", "Size": 2, "x": 3, "y": 4}

    [layer] = _run(client, "keep_rows", **body, output={"mode": "in_place"})["layers"]
    assert (layer["id"], layer["provider"]) == (people["id"], "table")
    assert _rows(client, layer)["total"] == 1

    body["params"] = {"condition": "$area > 1"}
    resp = client.post("/api/tools/keep_rows/run", json={**body, "output": NEW})
    assert "no geometry" in _wait(client, resp)["error"]


def test_attribute_tools_keep_geometries(
    client: TestClient, points: dict[str, Any], tmp_path: Path
) -> None:
    body: dict[str, Any] = {
        "inputs": {"rows": {"layer": points["id"]}},
        "params": {"condition": "name = 'Split'"},
    }
    [layer] = _run(client, "keep_rows", **body, output=NEW)["layers"]
    assert (layer["provider"], layer["geom_type"]) == ("postgis", "MultiPoint")
    run = _run(
        client, "keep_rows", **body, output={"mode": "export", "format": "geojson"}
    )
    assert len(_features(_download(client, run, tmp_path))) == 1


def test_table_upload_as_input(client: TestClient) -> None:
    source = _upload(client, "people.csv", CSV.encode())
    run = _run(
        client,
        "keep_rows",
        inputs={"rows": source},
        params={"condition": "code = '00123'"},
        output=NEW,
    )
    assert _rows(client, run["layers"][0])["rows"][0]["values"][0] == "Županja"
