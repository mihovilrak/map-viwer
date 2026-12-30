"""Integration: triangle grids and the sheets of maps with several pages."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]

BOX = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"


def field(width: float, height: float, x: float = 0, y: float = 0) -> str:
    return (
        f"POLYGON(({x} {y},{x + width} {y},{x + width} {y + height},"
        f"{x} {y + height},{x} {y}))"
    )


# --- triangles


def test_triangle_grid(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The triangles have equal sides, and fill the area without overlaps."""
    layer = make_vector(field(100, 70, 5, 5))
    result = tools.triangle_grid(layer, side=20, context=context)
    rows = read_rows(
        workspace,
        result,
        'ST_Area(geom), ST_Perimeter(geom), points_up, "column", "row",'
        " ST_YMin(geom), ST_Y(ST_Centroid(geom))",
    )
    height = 20 * math.sqrt(3) / 2
    assert len(rows) > 40
    for area, around, up, column, row, low, middle in rows:
        assert (area, around) == pytest.approx((10 * height, 60))
        assert up == ((column + row) % 2 == 0)
        assert low == pytest.approx(row * height)
        assert middle - low == pytest.approx(height / 3 if up else 2 * height / 3)
    query = sql.SQL(
        "SELECT ST_Area(ST_Union(g.geom)), sum(ST_Area(g.geom)),"
        " bool_and(ST_Intersects(g.geom, l.geom)), ST_Covers(ST_Union(g.geom), l.geom)"
        " FROM {} AS g, {} AS l GROUP BY l.geom"
    ).format(workspace.relation(result), workspace.relation(layer))
    with workspace.connection() as conn:
        [(union, whole, touching, covered)] = conn.execute(query).fetchall()
    assert union == pytest.approx(whole)
    assert (touching, covered) == (True, True)


def test_triangle_grids_fit_together(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Grids of two areas have the same cells where they overlap."""
    cells = [
        set(
            read_rows(
                workspace,
                tools.triangle_grid(make_vector(shape), side=7, context=context),
                'ST_AsText(ST_Normalize(geom)), "column", "row"',
            )
        )
        for shape in (field(50, 50, -20, -20), field(40, 40, 0, 0))
    ]
    assert cells[0] & cells[1]
    places = [{row[1:] for row in part} for part in cells]
    assert len(cells[0] & cells[1]) == len(places[0] & places[1])


def test_triangles_at_features_and_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(500 300)")
    few = tools.triangle_grid(layer, side=30, only_at_features=True, context=context)
    assert len(read_rows(workspace, few, "fid")) == 2
    degrees = tools.triangle_grid(
        make_vector("LINESTRING(16 45,16.01 45.01)", srid=4326),
        side=300,
        context=context,
    )
    assert degrees.srid == 4326
    sizes = read_rows(workspace, degrees, "ST_Area(geom::geography)")
    wanted = 300**2 * math.sqrt(3) / 4
    assert all(size == pytest.approx(wanted, rel=2e-3) for (size,) in sizes)


# --- sheets

SHEET = {"scale": 1000, "width": 100, "height": 50}  # 100 by 50 m


def test_map_sheet_index(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """An area of 170 by 40 m needs two sheets; it lies in their middle."""
    layer = make_vector(field(170, 40), name="town")
    result = tools.map_sheet_index(layer, overlap=0, **SHEET, context=context)
    columns = f'sheet, "column", "row", north, east, south, west, {BOX}'
    assert read_rows(workspace, result, columns) == approx(
        [
            ("1", 1, 1, None, "2", None, None, -15, -5, 85, 45),
            ("2", 2, 1, None, None, None, "1", 85, -5, 185, 45),
        ]
    )
    # 10 % less for each: 100 + 90 = 190 m are still enough for 170
    result = tools.map_sheet_index(layer, overlap=10, **SHEET, context=context)
    assert read_rows(workspace, result, BOX) == approx(
        [(-10, -5, 90, 45), (80, -5, 180, 45)]
    )
    # 50 % for each: 100 + 2 * 50 = 200 m
    result = tools.map_sheet_index(layer, overlap=50, **SHEET, context=context)
    assert len(read_rows(workspace, result, "fid")) == 3
    half = tools.map_sheet_index(
        layer, overlap=0, scale=2000, width=100, height=50, context=context
    )
    assert read_rows(workspace, half, BOX) == approx([(-15, -30, 185, 70)])


def test_names_of_sheets(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(field(300, 100))
    columns = "sheet, north, east, south, west"
    result = tools.map_sheet_index(layer, overlap=0, **SHEET, context=context)
    assert read_rows(workspace, result, columns)[4] == ("5", "2", "6", None, "4")
    named = tools.map_sheet_index(
        layer, overlap=0, numbering="A1, B1, C1", **SHEET, context=context
    )
    rows = read_rows(workspace, named, columns)
    assert [row[0] for row in rows] == ["A1", "B1", "C1", "A2", "B2", "C2"]
    assert rows[4] == ("B2", "B1", "C2", None, "A2")
    many = tools.map_sheet_index(
        make_vector("LINESTRING(0 0,703 0)"),
        scale=1000,
        width=1,
        height=1,
        overlap=0,
        numbering="A1, B1, C1",
        context=context,
    )
    names = [name for (name,) in read_rows(workspace, many, "sheet")]
    assert [names[i] for i in (25, 26, 51, 52, 701, 702)] == [
        *("Z1", "AA1", "AZ1", "BA1", "ZZ1", "AAA1")
    ]


def test_sheets_at_features(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Sheets without features have no number, and are nobody's neighbour."""
    layer = make_vector("POINT(0 0)", "POINT(300 0)")
    result = tools.map_sheet_index(
        layer, overlap=0, only_at_features=True, **SHEET, context=context
    )
    assert read_rows(workspace, result, 'sheet, "column", east, west') == [
        ("1", 1, None, None),
        ("2", 3, None, None),
    ]


def test_sheets_of_an_extent(workspace: Workspace, context: RunContext) -> None:
    """Without a layer, the result is in the UTM zone of the extent."""
    extent = (1_780_000.0, 5_620_000.0, 1_781_000.0, 5_620_500.0)
    result = tools.map_sheet_index(
        None, extent=extent, scale=2000, height=200, context=context
    )
    assert result.srid == 32633
    # About 700 by 350 m on the ground, with sheets of 540 by 400 m.
    assert read_rows(workspace, result, "ST_Area(geom)") == approx([(540 * 400,)] * 2)
    with pytest.raises(ToolError, match="Choose a layer or an extent"):
        tools.map_sheet_index(None, context=context)
    with pytest.raises(ToolError, match="Choose a layer to keep only"):
        tools.map_sheet_index(
            None, extent=extent, only_at_features=True, context=context
        )


# --- strips


def test_strip_of_a_straight_line(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """190 m: two sheets of 100 m with 10 m on both."""
    layer = make_vector("LINESTRING(0 0,0 190)", name="road")
    result = tools.strip_map_index(layer, overlap=10, **SHEET, context=context)
    columns = f'name, sheet, start, "end", angle, outside, {BOX}'
    # The line runs north; a quarter turn clockwise makes it run to the right.
    assert read_rows(workspace, result, columns) == approx(
        [
            ("f1", 1, 0, 100, 270, 0, -25, 0, 25, 100),
            ("f1", 2, 90, 190, 270, 0, -25, 90, 25, 190),
        ]
    )
    # The last sheet is as large as the others, with the piece in its middle.
    short = make_vector("LINESTRING(200 5,150 5)")
    result = tools.strip_map_index(short, **SHEET, context=context)
    columns = f"angle, {BOX}"
    assert read_rows(workspace, result, columns) == approx([(180, 125, -20, 225, 30)])


def test_strip_of_a_bent_line(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING(0 0,60 0,60 60,120 60,120 0,190 0)",
        "MULTILINESTRING((0 500,50 500),(300 500,300 550))",
    )
    result = tools.strip_map_index(layer, overlap=0, **SHEET, context=context)
    columns = 'name, sheet, start, "end", outside, ST_Area(geom)'
    rows = read_rows(workspace, result, columns)
    assert [row[:4] for row in rows] == approx(
        [
            *(("f1", 1, 0, 100), ("f1", 2, 100, 200), ("f1", 3, 200, 300)),
            *(("f1", 4, 300, 310), ("f2", 1, 0, 50), ("f2", 2, 50, 100)),
        ]
    )
    assert all(row[5] == pytest.approx(5000) for row in rows)
    # The first piece needs a height of less than 50 m, the sheets of 5 m do not fit.
    assert rows[0][4] == 0
    low = tools.strip_map_index(
        layer, overlap=0, scale=1000, width=100, height=5, context=context
    )
    assert sum(cut for (cut,) in read_rows(workspace, low, "outside")) > 100
    assert "a part of the line is outside" in context.entries[-1].message


@pytest.mark.parametrize("srid", [4326, 3857])
def test_strips_in_other_systems(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, srid: int
) -> None:
    flat = make_vector("LINESTRING(500000 5000000,500400 5000300)")
    layer = workspace.create_vector(
        sql.SQL("SELECT ST_Transform(geom, {}) AS geom FROM {}").format(
            sql.Literal(srid), workspace.relation(flat)
        ),
        srid=srid,
    )
    result = tools.strip_map_index(layer, overlap=0, **SHEET, context=context)
    area = "ST_Area(ST_Transform(geom, 4326)::geography)"
    rows = read_rows(workspace, result, f"angle, {area}")
    assert len(rows) == 5
    for angle, size in rows:
        # 400 m east and 300 m north; the grids are turned a little.
        assert angle == pytest.approx(360 - math.degrees(math.atan2(300, 400)), abs=2)
        assert size == pytest.approx(5000, rel=2e-3)


def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector(field(1000, 1000))
    calls: list[tuple[str, dict[str, Any], str]] = [
        ("triangle_grid", {"side": 0.5}, "at most"),
        ("triangle_grid", {"side": 0}, "at least"),
        ("map_sheet_index", {"scale": 1, "width": 1, "height": 1}, "at most"),
        ("map_sheet_index", {"overlap": 100}, "at most 90"),
        ("strip_map_index", {}, "not a line layer"),
    ]
    for tool, settings, message in calls:
        with pytest.raises(ToolError, match=message):
            tools[tool](layer, context=context, **settings)
    long = make_vector("LINESTRING(0 0,90000 0)")
    with pytest.raises(ToolError, match="at most"):
        tools.strip_map_index(
            long, scale=1, width=1, height=1, overlap=90, context=context
        )
