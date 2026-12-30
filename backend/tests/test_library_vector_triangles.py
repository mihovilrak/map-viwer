"""Integration: hulls with an alpha value, and triangles that keep lines."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.vector_triangles import Mesh, connected, triangles_between
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]

RING = (
    "ARRAY(SELECT ARRAY[ST_X(p.geom), ST_Y(p.geom)] FROM ST_DumpPoints(geom) AS p"
    " ORDER BY p.path)"
)


def dots(places: Any) -> str:
    return "MULTIPOINT(" + ",".join(f"({x} {y})" for x, y in places) + ")"


# --- alpha shapes

GRID = [(x, y) for x in range(0, 50, 10) for y in range(0, 50, 10)]
HOLLOW = [p for p in GRID if p != (20, 20)]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("places", "radius", "expected"),
    [
        # A cell of 10 m has a circle of 7.07 m, so all of them are in the hull.
        (GRID, 7.08, "POLYGON((0 0,40 0,40 40,0 40,0 0))"),
        (GRID, 7.0, None),
        # Without the middle point there is a hole with the size of two triangles more:
        # its corners are 10 m from the middle.
        (
            HOLLOW,
            7.08,
            "POLYGON((0 0,40 0,40 40,0 40,0 0),(10 20,20 10,30 20,20 30,10 20))",
        ),
        (HOLLOW, 10.01, "POLYGON((0 0,40 0,40 40,0 40,0 0))"),
        # two squares far from each other, and a point that is in neither
        (
            [
                *((0, 0), (10, 0), (10, 10), (0, 10)),
                *((100, 0), (110, 0), (110, 10), (100, 10), (55, 90)),
            ],
            8,
            "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0)),((100 0,110 0,110 10,100 10,"
            "100 0)))",
        ),
    ],
)
def test_alpha_shape(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    places: list[tuple[int, int]],
    radius: float,
    expected: str | None,
) -> None:
    layer = make_vector(*(f"POINT({x} {y})" for x, y in places))
    result = tools.alpha_shape(layer, radius=radius, context=context)
    if expected is None:
        assert read_rows(workspace, result, "fid") == []
        return
    same = f"ST_Equals(geom, ST_GeomFromText('{expected}', 3765))"
    columns = f'{same}, "count", radius, ST_AsText(geom)'
    [row] = read_rows(workspace, result, columns)
    assert row[:3] == (True, len(places), radius), row[3]


@pytest.mark.integration
def test_alpha_shape_has_the_right_triangles(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A place is in the hull if its triangle has a small enough circle."""
    rng = np.random.default_rng(6)
    layer = make_vector(dots(rng.uniform(0, 100, (60, 2)).round(3)))
    result = tools.alpha_shape(layer, radius=9, context=context)
    query = sql.SQL(
        "WITH t AS (SELECT d.geom, ST_Area(d.geom) AS area FROM {} AS a CROSS JOIN"
        " LATERAL ST_Dump(ST_DelaunayTriangles(a.geom)) AS d),"
        " c AS (SELECT t.geom, ST_Distance(p.a, p.b) * ST_Distance(p.b, p.c)"
        " * ST_Distance(p.c, p.a) / (4 * t.area) AS radius FROM t CROSS JOIN LATERAL"
        " (SELECT ST_PointN(e.r, 1) AS a, ST_PointN(e.r, 2) AS b, ST_PointN(e.r, 3)"
        " AS c FROM (SELECT ST_ExteriorRing(t.geom) AS r) AS e) AS p)"
        " SELECT c.radius <= 9, ST_Contains(h.geom, ST_Centroid(c.geom))"
        " FROM c CROSS JOIN {} AS h"
    ).format(workspace.relation(layer), workspace.relation(result))
    with workspace.connection() as conn:
        rows = conn.execute(query).fetchall()
    assert {small for small, _ in rows} == {True, False}
    assert all(small == inside for small, inside in rows)


@pytest.mark.integration
def test_optimal_alpha_shape(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The radius is the smallest one that is good: a little less is not enough."""
    rng = np.random.default_rng(9)
    points = make_vector(dots(rng.uniform(0, 100, (40, 2)).round(3)))

    def good(hull: Vector) -> bool:
        query = sql.SQL(
            "SELECT ST_NumGeometries(h.geom), bool_and(ST_Covers(h.geom, d.geom))"
            " FROM {} AS h, {} AS p CROSS JOIN LATERAL ST_Dump(p.geom) AS d"
            " GROUP BY h.geom"
        ).format(workspace.relation(hull), workspace.relation(points))
        with workspace.connection() as conn:
            return conn.execute(query).fetchall() == [(1, True)]

    best = tools.optimal_alpha_shape(points, context=context)
    [(radius,)] = read_rows(workspace, best, "radius")
    assert good(best)
    assert not good(
        tools.alpha_shape(points, radius=radius * (1 - 1e-6), context=context)
    )
    same = tools.alpha_shape(points, radius=radius * (1 + 1e-6), context=context)
    area = "ST_Area(geom)"
    assert read_rows(workspace, same, area) == approx(read_rows(workspace, best, area))


@pytest.mark.integration
def test_optimal_alpha_shape_of_a_square(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.optimal_alpha_shape(
        make_vector("POLYGON((0 0,6 0,6 8,0 8,0 0))"), context=context
    )
    assert read_rows(workspace, result, 'radius, ST_Area(geom), "count"') == approx(
        [(5, 48, 1)]
    )


@pytest.mark.integration
@pytest.mark.parametrize("tool", ["alpha_shape", "optimal_alpha_shape"])
def test_hulls_of_groups(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tool: str
) -> None:
    """Every group has its own hull; two points or a line have none."""
    layer = make_vector(
        dots([(0, 0), (9, 0), (0, 9), (0, 0)]),
        dots([(100, 0), (109, 0), (100, 9)]),
        "POINT(5 5)",
        dots([(0, 0), (1, 1), (2, 2), (3, 3)]),
        dots([(7, 7), (8, 7)]),
    )
    grouped = tools.field_calculator(
        layer,
        field_name="count",
        type="text",
        expression="case when \"value\" < 3 then 'a' when \"value\" = 4 then 'c'"
        " when \"value\" = 5 then 'd' else 'b' end",
        context=context,
    )
    result = tools[tool](grouped, field="count", context=context)
    [row] = read_rows(workspace, result, '"count", count_2')
    assert row == ("a", 2)
    assert "3 hulls are missing" in context.entries[-1].message


@pytest.mark.integration
def test_alpha_is_metres(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A square of 100 m in degrees needs a radius of 70.7 m."""
    flat = make_vector(
        dots([(500000, 5e6), (500100, 5e6), (500100, 5000100), (500000, 5000100)])
    )
    layer = workspace.create_vector(
        sql.SQL("SELECT ST_Transform(geom, 4326) AS geom FROM {}").format(
            workspace.relation(flat)
        ),
        srid=4326,
    )
    best = tools.optimal_alpha_shape(layer, context=context)
    [(radius, area)] = read_rows(workspace, best, "radius, ST_Area(geom::geography)")
    assert (radius, area) == pytest.approx((70.71, 10_000), rel=1e-3)
    small = tools.alpha_shape(layer, radius=70, context=context)
    assert read_rows(workspace, small, "fid") == []


# --- triangles that keep lines


def crosses(p: Any, q: Any, r: Any, s: Any) -> bool:
    """Whether two segments cross in their inside."""

    def side(a: Any, b: Any, c: Any) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    return (
        side(p, q, r) * side(p, q, s) < -1e-9 and side(r, s, p) * side(r, s, q) < -1e-9
    )


@pytest.mark.parametrize("seed", range(20))
def test_connected_points(seed: int, context: RunContext) -> None:
    """The lines are there, the hull is filled, and nothing could be more regular."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 100, (45, 2))
    if seed % 3 == 0:  # many points on common lines and circles
        points = np.unique(rng.integers(0, 9, (45, 2)).astype(float), axis=0)
    lines: list[tuple[int, int]] = []
    for a, b in rng.integers(0, len(points), (40, 2)).tolist():
        if a != b and not any(
            crosses(points[a], points[b], points[c], points[d]) for c, d in lines
        ):
            lines.append((a, b))
    found = connected(context, points, np.array(lines))

    ring = [points[list(t)] for t in found]
    areas = [
        ((q - p)[0] * (r - p)[1] - (q - p)[1] * (r - p)[0]) / 2 for p, q, r in ring
    ]
    plain = [points[list(t)] for t in triangles_between(points).tolist()]
    whole = sum(
        ((q - p)[0] * (r - p)[1] - (q - p)[1] * (r - p)[0]) / 2 for p, q, r in plain
    )
    assert min(areas) > 0
    assert sum(areas) == pytest.approx(whole)
    assert len(found) == len(plain)

    third = {(t[i], t[(i + 1) % 3]): t[(i + 2) % 3] for t in found for i in range(3)}
    edges = set(third)

    def on_the_way(a: int, b: int) -> list[int]:
        step = points[b] - points[a]
        away = points - points[a]
        along = away @ step / (step @ step)
        off = np.abs(away[:, 0] * step[1] - away[:, 1] * step[0])
        chosen = np.flatnonzero((off < 1e-9) & (abs(along - 0.5) < 0.5 + 1e-9))
        return chosen[np.argsort(along[chosen])].tolist()

    kept = set()
    for a, b in lines:
        way = on_the_way(a, b)
        assert {a, b} <= set(way)
        kept |= {(min(e), max(e)) for e in itertools.pairwise(way)}
    assert all((a, b) in edges or (b, a) in edges for a, b in kept)

    # Delaunay: the circle of a triangle has no corner of a neighbour, except behind
    # a line that has to be kept.
    for (a, b), c in third.items():
        d = third.get((b, a))
        if d is None or (min(a, b), max(a, b)) in kept:
            continue
        matrix = [
            [*(points[i] - points[d]), ((points[i] - points[d]) ** 2).sum()]
            for i in (a, b, c)
        ]
        assert np.linalg.det(np.array(matrix)) <= 1e-6 * np.abs(matrix).max() ** 2


def test_mesh_refuses_what_it_cannot_do() -> None:
    points = np.array([[0, 0], [9, 0], [0, 9], [50, 50]], float)
    with pytest.raises(ToolError, match="too close"):
        Mesh(points, np.array([[0, 1, 2]]))


@pytest.mark.integration
def test_constrained_triangulation(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Without the line, the short diagonal would be used."""
    corners = ["POINT(0 0)", "POINT(50 -10)", "POINT(100 0)", "POINT(50 10)"]
    plain = tools.constrained_triangulation(make_vector(*corners), context=context)
    short = "ST_Contains(ST_Boundary(geom), 'SRID=3765;LINESTRING(50 -10,50 10)')"
    long = "ST_Contains(ST_Boundary(geom), 'SRID=3765;LINESTRING(0 0,100 0)')"
    assert read_rows(workspace, plain, f"{short}, {long}") == [(True, False)] * 2
    kept = tools.constrained_triangulation(
        make_vector(*corners, "LINESTRING(0 0,100 0)"), context=context
    )
    columns = f"{short}, {long}, ST_Area(geom)"
    assert read_rows(workspace, kept, columns) == approx([(False, True, 500)] * 2)


@pytest.mark.integration
def test_lines_that_cross_and_heights(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Two lines cross in the middle of a polygon, at a height between their ends."""
    layer = make_vector(
        "POLYGON Z ((0 0 1,10 0 1,10 10 1,0 10 1,0 0 1))",
        "LINESTRING Z (0 0 1,10 10 5)",
        "LINESTRING Z (0 10 1,10 0 5)",
    )
    result = tools.constrained_triangulation(layer, context=context)
    middle = "ST_Force2D(geom) && 'SRID=3765;POINT(5 5)'::geometry"
    rows = read_rows(workspace, result, f"ST_Area(geom), {middle}, ST_NDims(geom)")
    assert rows == [(25, True, 3)] * 4
    heights = "ARRAY(SELECT DISTINCT ST_AsText(p.geom) FROM ST_DumpPoints(geom) AS p)"
    found = {
        text for (texts,) in read_rows(workspace, result, heights) for text in texts
    }
    assert len(found) == 5
    assert "POINT Z (5 5 3)" in found
    # The corners where two features have other heights keep one of them.
    assert "POINT Z (0 0 1)" in found


@pytest.mark.integration
def test_triangles_like_those_of_postgis(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Inside of a polygon it is what PostGIS makes of the polygon alone."""
    ring = "0 0,40 3,44 31,29 17,21 44,13 11,-9 37"
    layer = make_vector(f"POLYGON(({ring},0 0))")
    result = tools.constrained_triangulation(layer, context=context)
    query = sql.SQL(
        "SELECT ST_AsText(ST_Normalize(ST_GeometryN(r.geom, 1))) FROM {} AS r"
        " CROSS JOIN {} AS o WHERE ST_Covers(o.geom, r.geom) ORDER BY 1"
    ).format(workspace.relation(result), workspace.relation(layer))
    other = sql.SQL(
        "SELECT ST_AsText(ST_Normalize(d.geom)) FROM {} AS o CROSS JOIN LATERAL"
        " ST_Dump(ST_TriangulatePolygon(ST_GeometryN(o.geom, 1))) AS d ORDER BY 1"
    ).format(workspace.relation(layer))
    with workspace.connection() as conn:
        ours, theirs = (conn.execute(q).fetchall() for q in (query, other))
    assert len(ours) == 5
    assert ours == theirs


@pytest.mark.integration
def test_triangles_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Regular on the ground: at 60 degrees north, a degree east is half as long."""
    layer = make_vector(
        *("POINT(16 60)", "POINT(16.016 60)", "POINT(16.016 60.01)", "POINT(16 60.01)"),
        srid=4326,
    )
    result = tools.constrained_triangulation(layer, context=context)
    areas = read_rows(workspace, result, "ST_Area(geom::geography)")
    assert len(areas) == 2
    metres = math.radians(0.016) * 6378137 * math.cos(math.radians(60))
    assert sum(area for (area,) in areas) == pytest.approx(metres * 1114, rel=5e-3)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shapes", "message"),
    [
        (["POINT(0 0)", "POINT(1 1)"], "At least three"),
        (["LINESTRING(0 0,1 1,5 5)", "POINT(9 9)"], "on one line"),
        (["POINT(1 1)", "POINT(1 1)", "POINT(1 1)"], "At least three"),
    ],
)
def test_wrong_use(
    make_vector: MakeVector, context: RunContext, shapes: list[str], message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.constrained_triangulation(make_vector(*shapes), context=context)
