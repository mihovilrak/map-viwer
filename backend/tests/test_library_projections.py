"""Integration: tools that convert, correct and find coordinate systems.

Coordinates come from the worked examples of EPSG Guidance Note 7-2 where possible.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any, LiteralString

import numpy as np
import pyproj
import pytest
from fastapi.testclient import TestClient
from mapviewer import Report, RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library import _systems as systems
from mapviewer.library import projections
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import SAMPLE_DIR, approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
MakeTable = Callable[[LiteralString], Table]
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"

# Zagreb in HTRS96 / Croatia TM (EPSG:3765) and in degrees
ZAGREB = "POLYGON((455000 5070000, 460000 5070000, 460000 5075000, 455000 5070000))"
ZAGREB_BOX = "POLYGON((15.8 45.7, 16.2 45.7, 16.2 45.9, 15.8 45.9, 15.8 45.7))"

EXAMPLES = [
    # Transverse Mercator: British National Grid, from degrees in the same datum
    (4277, 27700, (0.5, 50.5), (577274.99, 69740.50), 0.01),
    # Lambert Azimuthal Equal Area: Europe
    (4258, 3035, (5, 50), (3962799.45, 2999718.85), 0.01),
    # Popular Visualisation Pseudo-Mercator
    (4326, 3857, (-100.3333333333, 24.3817869444), (-11169055.58, 2800000.00), 0.02),
    # UTM: the central meridian has a false easting of 500 km
    (4326, 32633, (15, 0), (500000, 0), 0.001),
    # Krovak: the first coordinate is the easting, though EPSG names southing first
    (4156, 5514, (16.8497719444, 50.2090116667), (-568991.0, -1050538.6), 0.1),
]


@pytest.fixture
def make_table(workspace: Workspace) -> MakeTable:
    """Create a table from what can follow ``FROM``."""

    def _make(source: LiteralString) -> Table:
        return workspace.create_table(
            sql.SQL("SELECT * FROM {}").format(sql.SQL(source)), name="table"
        )

    return _make


def messages(context: RunContext, level: str | None = None) -> str:
    return "\n".join(e.message for e in context.entries if level in (None, e.level))


def with_empty(ws: Workspace, layer: Vector) -> Vector:
    """Add a row without a geometry."""
    with ws.connection() as conn:
        conn.execute(
            sql.SQL("INSERT INTO {} (name, value) VALUES ('none', 9)").format(
                ws.relation(layer)
            )
        )
    return layer


# --- reproject vector


@pytest.mark.parametrize(("source", "target", "start", "end", "near"), EXAMPLES)
def test_known_coordinates(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    source: int,
    target: int,
    start: tuple[float, float],
    end: tuple[float, float],
    near: float,
) -> None:
    layer = make_vector(f"POINT({start[0]} {start[1]})", srid=source)
    result = tools.reproject_vector(layer, crs=target, context=context)
    assert result.srid == target
    [found] = read_rows(workspace, result, XY)
    assert found == pytest.approx(end, abs=near)
    back = tools.reproject_vector(result, crs=f"EPSG:{source}", context=context)
    [found] = read_rows(workspace, back, XY)
    assert found == pytest.approx(start, abs=1e-6)


def test_reproject_keeps_rows_heights_and_attributes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT ZM (15 45 120 7)", "POINT ZM (16 45 5 8)", srid=4326)
    layer = with_empty(workspace, layer)
    result = tools.reproject_vector(layer, crs=32633, context=context)
    assert result.geom_type == "MultiPoint"
    assert result.name == "layer EPSG 32633"
    columns = (
        "fid, name, value, ST_Z(ST_GeometryN(geom, 1)), ST_M(ST_GeometryN(geom, 1))"
    )
    assert read_rows(workspace, result, columns) == [
        (1, "f1", 1.0, 120.0, 7.0),
        (2, "f2", 2.0, 5.0, 8.0),
        (3, "none", 9.0, None, None),
    ]
    assert "warning" not in {e.level for e in context.entries}


def test_reproject_selected_features(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(15 45)", "POINT(16 45)", srid=4326)
    chosen = Vector(layer.table, layer.name, None, (2,), 4326, layer.geom_type)
    result = tools.reproject_vector(chosen, crs=32633, context=context)
    assert read_rows(workspace, result, "fid, name") == [(2, "f2")]


def test_reproject_empty_layers(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT EMPTY", srid=4326)
    assert read_rows(workspace, layer, "fid") == []
    result = tools.reproject_vector(layer, crs=3765, context=context)
    assert (result.srid, read_rows(workspace, result, "fid")) == (3765, [])
    layer = with_empty(workspace, layer)
    for tool in (tools.reproject_vector, tools.assign_vector_projection):
        result = tool(layer, crs=3765, context=context)
        assert (result.srid, read_rows(workspace, result, "name")) == (
            3765,
            [("none",)],
        )


def test_reproject_to_the_same_system(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.reproject_vector(make_vector(ZAGREB), crs=3765, context=context)
    assert read_rows(workspace, result, "ST_Area(geom)") == [(12_500_000.0,)]
    assert "already" in messages(context)


@pytest.mark.parametrize(
    ("wkt", "source", "target"),
    [
        ("POINT(105 0)", 4326, 32633),  # the projection has no such point
        ("POINT(10 -90)", 4326, 3413),  # the opposite pole
        ("LINESTRING(0 50, 0 -90)", 4326, 2154),
    ],
)
def test_reproject_out_of_reach(
    make_vector: MakeVector, context: RunContext, wkt: str, source: int, target: int
) -> None:
    layer = make_vector(wkt, "POINT(3 60)", srid=source)
    with pytest.raises(ToolError, match="can not be shown in EPSG"):
        tools.reproject_vector(layer, crs=target, context=context)


def test_results_that_belong_to_another_place(
    make_vector: MakeVector, context: RunContext
) -> None:
    # Cassini-Soldner gives finite numbers for the pole that do not convert back.
    source, target = systems.WGS84, pyproj.CRS.from_epsg(4390)
    x, _ = systems.move(source, target, np.array([103.0, 0.0]), np.array([2.0, -90.0]))
    assert np.isnan(x).tolist() == [False, True]
    layer = make_vector("POINT(0 -90)", srid=4326)
    with pytest.raises(ToolError, match="can not be shown"):
        tools.reproject_vector(layer, crs=4390, context=context)


def test_reproject_warns_outside_of_the_area(
    make_vector: MakeVector, context: RunContext
) -> None:
    tools.reproject_vector(
        make_vector("POINT(2 48)", srid=4326), crs=3765, context=context
    )
    assert "outside of the area that EPSG:3765 is made for" in messages(
        context, "warning"
    )


def test_reproject_tells_the_accuracy(
    make_vector: MakeVector, context: RunContext
) -> None:
    tools.reproject_vector(
        make_vector("POINT(13 48)", srid=4326), crs=31255, context=context
    )
    assert "Accuracy of the change of datum: about" in messages(context)


@pytest.mark.parametrize("crs", [999999, "nonsense", "EPSG:0", 4978])
def test_unusable_systems(
    make_vector: MakeVector, context: RunContext, crs: int | str
) -> None:
    layer = make_vector(ZAGREB)
    for tool in (tools.reproject_vector, tools.assign_vector_projection):
        with pytest.raises(ToolError, match=r"not known|not a system for maps"):
            tool(layer, crs=crs, context=context)


# --- assign vector projection


def test_assign(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = with_empty(workspace, make_vector(ZAGREB, srid=32633))
    result = tools.assign_vector_projection(layer, crs=3765, context=context)
    assert result.srid == 3765
    same = "fid, name, ST_AsText(geom)"
    assert read_rows(workspace, result, same) == read_rows(workspace, layer, same)
    rows = read_rows(
        workspace,
        result,
        "ST_SRID(geom), round(ST_X(ST_Transform(ST_Centroid(geom), 4326))::numeric, 1)",
    )
    assert [(srid, x and float(x)) for srid, x in rows] == [(3765, 16.0), (None, None)]
    assert "The layer is now at longitude 15.92 to 15.99" in messages(context)


@pytest.mark.parametrize("crs", [4326, 4258])
def test_assign_degrees_to_metres(
    make_vector: MakeVector, context: RunContext, crs: int
) -> None:
    with pytest.raises(ToolError, match="can not have"):
        tools.assign_vector_projection(make_vector(ZAGREB), crs=crs, context=context)


def test_assign_finds_one_bad_feature(
    make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(15 45)", "POINT(16 95)", srid=3765)
    with pytest.raises(ToolError, match="can not have"):
        tools.assign_vector_projection(layer, crs=4326, context=context)


def test_assign_to_an_empty_place(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector("POINT(15.97 45.81)", srid=4326)
    tools.assign_vector_projection(layer, crs=3765, context=context)
    assert "outside of the area" in messages(context, "warning")


# --- find projection


def first_rows(report: Report, count: int = 1, table: int = 0) -> list[list[Any]]:
    return report.tables[table].rows[:count]


@pytest.mark.parametrize(
    "place",
    [
        {"reference": ZAGREB_BOX},
        {"longitude": 15.95, "latitude": 45.79},
        {"extent": (1_760_000, 5_730_000, 1_800_000, 5_760_000)},
        {"reference": ZAGREB_BOX, "longitude": 15.95, "latitude": 45.79},
    ],
)
def test_find_projection(
    make_vector: MakeVector, context: RunContext, place: dict[str, Any]
) -> None:
    layer = make_vector(ZAGREB, srid=32633)
    if "reference" in place:
        place = {**place, "reference": make_vector(place["reference"], srid=4326)}
    report = tools.find_projection(layer, **place, context=context)
    assert report.values["Best system"] == "EPSG:3765 (HTRS96 / Croatia TM)"
    assert report.values["System now"] == "EPSG:32633 (WGS 84 / UTM zone 33N)"
    assert 80 < report.values["Distance with that, in km"] < 130
    [row] = first_rows(report)
    assert row[0] == "EPSG:3765"
    assert row[6:8] == pytest.approx([15.9534, 45.7911], abs=1e-3)
    [chart] = report.charts
    assert all(len(values) == len(chart.x) for values in chart.series.values())


def test_find_the_datum_from_an_exact_point(
    make_vector: MakeVector, context: RunContext
) -> None:
    # The same grid on ED50 is about 100 m away from the one on WGS 84.
    ed50 = pyproj.Transformer.from_crs(23032, 4326, always_xy=True)
    lon, lat = ed50.transform(600_000, 5_200_000)
    report = tools.find_projection(
        make_vector("POINT(600000 5200000)", srid=3765),
        longitude=lon,
        latitude=lat,
        within=1,
        limit=200,
        context=context,
    )
    distances = {row[0]: row[3] for row in report.tables[0].rows}
    assert first_rows(report)[0][0] == "EPSG:23032"
    assert distances["EPSG:23032"] == pytest.approx(0, abs=0.005)
    assert 0.05 < distances["EPSG:32632"] < 0.3


def test_find_degrees(make_vector: MakeVector, context: RunContext) -> None:
    place = {"longitude": 15.9, "latitude": 45.8, "context": context}
    layer = make_vector("POINT(15.97 45.81)", srid=3765)
    report = tools.find_projection(layer, **place)
    assert report.values["Best system"] == "EPSG:4326 (WGS 84)"
    assert "X and Y" not in report.values
    layer = make_vector("POINT(45.81 15.97)", srid=3765)
    report = tools.find_projection(layer, **place)
    assert report.values["Best system"] == "EPSG:4326 (WGS 84)"
    assert report.values["X and Y"] == "Swapped in the layer"
    assert "swapped" in messages(context, "warning")


def test_find_across_the_date_line(
    make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(2000000 3900000)", srid=4326 + 3857 - 4326)
    report = tools.find_projection(
        layer, longitude=-179.9, latitude=-17.5, within=200, context=context
    )
    assert "EPSG:3460" in [row[0] for row in report.tables[0].rows]


def test_find_in_a_large_place(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector("POINT(500000 5000000)", srid=3765)
    with pytest.raises(ToolError, match="too large to tell them apart"):
        tools.find_projection(layer, extent=(-1e30, -1e30, 1e30, 1e30), context=context)
    lists = [
        tools.find_projection(
            layer, longitude=16, latitude=45, within=700, limit=limit, context=context
        )
        .tables[0]
        .rows
        for limit in (2, 100)
    ]
    assert len(lists[0]) == 2 < len(lists[1])
    assert lists[1][:2] == lists[0]


def test_find_nothing(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector("POINT(1 90000000)", srid=3765)
    report = tools.find_projection(
        layer, longitude=16, latitude=45, within=1, context=context
    )
    assert report.values["Best system"] is None
    assert (report.tables[0].rows, report.charts) == ([], [])
    assert "No system" in messages(context, "warning")


def test_find_needs_a_place(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector(ZAGREB)
    with pytest.raises(ToolError, match="Say where"):
        tools.find_projection(layer, context=context)
    with pytest.raises(ToolError, match="both"):
        tools.find_projection(layer, longitude=5, context=context)
    with pytest.raises(ToolError, match="no features"):
        tools.find_projection(
            make_vector("POINT EMPTY"), longitude=5, latitude=5, context=context
        )


# --- best local projection


@pytest.mark.parametrize(
    ("wkt", "national", "utm"),
    [
        (ZAGREB_BOX, 3765, 32633),
        ("MULTIPOINT(4 51.5, 6 53)", 28992, 32631),
        ("MULTIPOINT(178 -17, -179 -18)", 3460, 32760),
        ("MULTIPOINT(-10 35, 30 70)", 3035, None),
    ],
)
def test_best_local_projection(
    make_vector: MakeVector,
    context: RunContext,
    wkt: str,
    national: int,
    utm: int | None,
) -> None:
    report = tools.best_local_projection(make_vector(wkt, srid=4326), context=context)
    assert report.values["Best system of a country or region"].startswith(
        f"EPSG:{national} "
    )
    if utm is None:
        assert "UTM zone" not in report.values
        assert report.tables[1].rows == []
    else:
        assert report.values["UTM zone"].startswith(f"EPSG:{utm} ")
        assert first_rows(report, table=1)[0][0] == f"EPSG:{utm}"


def test_length_of_the_list(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector("POINT(16 45.8)", srid=4326)
    few, many = (
        tools.best_local_projection(layer, limit=limit, context=context).tables[0].rows
        for limit in (3, 100)
    )
    assert len(few) == 3
    assert 3 < len(many) <= 100
    assert many[:3] == few


def test_errors_of_a_projection(make_vector: MakeVector, context: RunContext) -> None:
    # On the central meridian of a UTM zone, the scale is 0.9996.
    layer = make_vector("POINT(500000 5000000)", srid=32633)
    report = tools.best_local_projection(layer, context=context)
    assert report.values["Error of lengths now, in cm per km"] == pytest.approx(40)
    assert report.values["Error of areas now, in %"] == pytest.approx(0.08, abs=1e-3)
    assert first_rows(report, table=1)[0][3:] == pytest.approx([40, 0.08], abs=1e-3)
    # Web Mercator is stretched by 1 / cos(latitude), at 60 degrees about twice.
    layer = make_vector("POINT(1669792 8399738)", srid=3857)
    report = tools.best_local_projection(layer, context=context)
    assert report.values["Error of lengths now, in cm per km"] == pytest.approx(
        100_000, rel=0.02
    )
    assert "EPSG:3857" not in [row[0] for row in report.tables[0].rows]


def test_best_projection_of_an_empty_layer(
    make_vector: MakeVector, context: RunContext
) -> None:
    with pytest.raises(ToolError, match="no features"):
        tools.best_local_projection(make_vector("POINT EMPTY"), context=context)


# --- coordinate tables


@pytest.mark.parametrize(("source", "target", "start", "end", "near"), EXAMPLES)
def test_table_with_known_coordinates(
    workspace: Workspace,
    make_table: MakeTable,
    context: RunContext,
    source: int,
    target: int,
    start: tuple[float, float],
    end: tuple[float, float],
    near: float,
) -> None:
    rows = make_table("(VALUES (1, 0::float8, 0::float8)) AS t(fid, x, y)")
    with workspace.connection() as conn:
        conn.execute(
            sql.SQL("UPDATE {} SET x = {}, y = {}").format(
                workspace.relation(rows), sql.Literal(start[0]), sql.Literal(start[1])
            )
        )
    result = tools.transform_coordinate_table(
        rows,
        x_field="x",
        y_field="y",
        from_crs=source,
        to_crs=target,
        context=context,
    )
    [found] = read_rows(workspace, result, "new_x, new_y")
    assert found == pytest.approx(end, abs=near)


def test_table_with_problems(
    workspace: Workspace,
    make_table: MakeTable,
    context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(projections, "_ROWS", 2)  # several parts
    rows = make_table(
        "(VALUES (3, '15,0', '0'), (5, '16', NULL), (6, 'x', '1'), (8, '15', '95'),"
        " (9, 'NaN', '1'), (12, ' 15 ', '0')) AS t(fid, \"lon %%\", lat)"
    )
    result = tools.transform_coordinate_table(
        rows,
        x_field="lon %",
        y_field="lat",
        to_crs=32633,
        new_x_field="east",
        new_y_field="north 100%",
        context=context,
    )
    assert type(result) is Table
    assert read_rows(workspace, result, 'fid, "lon %", east, "north 100%"') == approx(
        [
            (3, "15,0", 500_000, 0),
            (5, "16", None, None),
            (6, "x", None, None),
            (8, "15", None, None),
            (9, "NaN", None, None),
            (12, " 15 ", 500_000, 0),
        ]
    )
    warnings = messages(context, "warning")
    assert "1 rows have coordinates that do not fit" in warnings
    assert "3 rows have no numbers" in warnings


def test_table_of_a_layer_keeps_geometries(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = with_empty(workspace, make_vector("POINT(1 2)"))
    result = tools.transform_coordinate_table(
        layer, x_field="value", y_field="value", to_crs=3857, context=context
    )
    assert isinstance(result, Vector)
    assert read_rows(
        workspace, result, "name, ST_AsText(ST_GeometryN(geom, 1)), new_x"
    ) == approx([("f1", "POINT(1 2)", 111319.4908), ("none", None, 1001875.4171)])


def test_table_refuses_wrong_settings(
    make_table: MakeTable, context: RunContext
) -> None:
    rows = make_table("(VALUES (1, 459000, 5074000)) AS t(fid, x, y)")
    settings: dict[str, Any] = {"x_field": "x", "y_field": "y", "context": context}
    with pytest.raises(ToolError, match="No row has coordinates that fit"):
        tools.transform_coordinate_table(rows, to_crs=4258, **settings)
    with pytest.raises(ToolError, match="already exists"):
        tools.transform_coordinate_table(rows, to_crs=3765, new_x_field="y", **settings)
    with pytest.raises(ToolError, match="already exists"):
        tools.transform_coordinate_table(
            rows, to_crs=3765, new_x_field="a", new_y_field="a", **settings
        )
    with pytest.raises(ToolError, match="Unknown coordinate system"):
        tools.transform_coordinate_table(rows, to_crs="EPSG:999999", **settings)


# --- through the API


@pytest.fixture
def client(pg_client: TestClient) -> Iterator[TestClient]:
    yield pg_client
    runner = getattr(pg_client.app.state, "tool_runner", None)  # ty: ignore[missing-attribute]
    if runner is not None:
        runner.shutdown()


def add_layer(client: TestClient, name: str) -> dict[str, Any]:
    [path] = SAMPLE_DIR.rglob(name)
    resp = client.post(
        "/api/layers/upload",
        files={"file": (path.name, path.read_bytes())},
        data={"layer_name": "Test"},
    )
    job = client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "completed", job["error"]
    return job["layer"]


def run_tool(client: TestClient, tool: str, **body: Any) -> dict[str, Any]:
    resp = client.post(f"/api/tools/{tool}/run", json=body)
    assert resp.status_code == 202, resp.text
    run = resp.json()
    deadline = time.monotonic() + 60
    while run["status"] in ("pending", "processing"):
        assert time.monotonic() < deadline, run
        time.sleep(0.05)
        run = client.get(f"/api/tools/runs/{run['id']}").json()
    assert run["status"] == "completed", run["error"]
    return run


@pytest.mark.parametrize(
    ("file", "port", "kind"),
    [("points_wgs84.geojson", "layer", "vector"), ("sample.tif", "raster", "raster")],
)
def test_layers_get_the_new_system(
    client: TestClient, file: str, port: str, kind: str
) -> None:
    source = add_layer(client, file)
    inputs = {port: {"layer": source["id"]}}
    [new] = run_tool(
        client,
        f"reproject_{kind}",
        inputs=inputs,
        params={"crs": 3035},
        output={"mode": "new"},
    )["layers"]
    assert new["srid"] == 3035
    # The extents are in the system of the map, so both are at the same place.
    size = max(source["bbox"][2] - source["bbox"][0], 1000)
    assert new["bbox"] == pytest.approx(source["bbox"], abs=0.2 * size)

    [changed] = run_tool(
        client,
        f"assign_{kind}_projection",
        inputs={port: {"layer": new["id"]}},
        params={"crs": 3034},
        output={"mode": "in_place"},
    )["layers"]
    assert (changed["id"], changed["srid"]) == (new["id"], 3034)
    assert changed["bbox"] != pytest.approx(new["bbox"], abs=1000)
