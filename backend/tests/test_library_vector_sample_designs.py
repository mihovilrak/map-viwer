"""Integration: samples by class, with spacing, evenly spread and on transects."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.vector_sample_designs import shares, sobol_places, with_spacing
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy.spatial import KDTree

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]

XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"


def box(x: float, y: float, width: float, height: float) -> str:
    right, top = x + width, y + height
    return f"POLYGON(({x} {y},{right} {y},{right} {top},{x} {top},{x} {y}))"


FRAME = "POLYGON((0 0,100 0,100 100,0 100,0 0),(10 10,90 10,90 90,10 90,10 10))"


def all_inside(workspace: Workspace, points: Vector, layer: Vector) -> bool:
    """Whether each point is in the polygon whose name it has."""
    query = sql.SQL(
        "SELECT bool_and(ST_Covers(a.geom, p.geom)) FROM {} AS p JOIN {} AS a"
        " ON a.name = p.name"
    ).format(workspace.relation(points), workspace.relation(layer))
    with workspace.connection() as conn:
        row = conn.execute(query).fetchone()
    return row == (True,)


# --- by class


@pytest.mark.parametrize(
    ("sizes", "total", "least", "expected"),
    [
        ([1, 1, 2], 100, 0, [25, 25, 50]),
        # 3.33 each: the first ones get the rest
        ([1, 1, 1], 10, 0, [4, 3, 3]),
        # 0.5, 2.5 and 7: the largest remainders, then the first
        ([5, 25, 70], 10, 0, [1, 2, 7]),
        ([1, 999], 10, 2, [2, 8]),
        ([1, 1], 3, 5, [5, 5]),
        ([7], 0, 0, [0]),
    ],
)
def test_shares(
    sizes: list[float], total: int, least: int, expected: list[int]
) -> None:
    assert shares(sizes, total, least) == expected


@pytest.mark.integration
def test_points_by_class(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Forest has 3000 of 4000 square metres; its polygons overlap by 1000."""
    layer = make_vector(
        box(0, 0, 100, 20), box(50, 0, 100, 20), box(0, 100, 100, 10), "POINT(0 0)"
    )
    classes = tools.field_calculator(
        layer,
        field_name="use",
        type="text",
        expression="case when \"value\" < 3 then 'forest' end",
        context=context,
    )

    def counts(**settings: Any) -> dict[str | None, int]:
        result = tools.stratified_random_points(
            classes, class_field="use", seed=5, context=context, **settings
        )
        rows = read_rows(workspace, result, f"use, number, {XY}")
        found: dict[str | None, int] = {}
        for use, number, x, y in rows:
            found[use] = found.get(use, 0) + 1
            assert number == found[use]
            assert (0 <= x <= 150 and y <= 20) if use else (100 <= y <= 110)
        return found

    assert counts(count=40) == {"forest": 30, None: 10}
    assert counts(count=40, divide="equally") == {"forest": 20, None: 20}
    assert counts(count=2, minimum=5) == {"forest": 5, None: 5}
    assert "needs 10 points" in "".join(e.message for e in context.entries)
    # An area that two polygons cover does not get more points.
    many = tools.stratified_random_points(
        classes, class_field="use", count=4000, seed=5, context=context
    )
    places = np.array(
        [row[1:] for row in read_rows(workspace, many, f"use, {XY}") if row[0]]
    )
    shared = ((places[:, 0] > 50) & (places[:, 0] < 100)).mean()
    assert shared == pytest.approx(1 / 3, abs=0.04)


@pytest.mark.integration
def test_class_field_named_like_the_new_one(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = tools.rename_fields(
        make_vector(box(0, 0, 10, 10)), names='"value" = number', context=context
    )
    result = tools.stratified_random_points(
        layer, class_field="number", count=2, context=context
    )
    assert read_rows(workspace, result, "number, number_2") == [(1, 1), (1, 2)]


# --- with spacing


def test_places_with_spacing() -> None:
    places = np.array([[0, 0], [5, 0], [9.9, 0], [10, 0], [0, 10], [7, 7.2], [0, 0]])
    assert with_spacing(places, 10, None) == [0, 3, 4]
    assert with_spacing(places, 10, 2) == [0, 3]
    # (7, 7.2) is 7.76 m from (9.9, 0) and 7.54 m from (0, 10)
    assert with_spacing(places, 7.5, None) == [0, 2, 4, 5]
    assert with_spacing(places, 7.6, None) == [0, 2, 4]


@pytest.mark.integration
@pytest.mark.parametrize("shape", [box(0, 0, 200, 100), FRAME])
def test_random_points_with_minimum_spacing(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, shape: str
) -> None:
    """No two points are too close, and no large place stays empty."""
    layer = make_vector(shape, box(200, 0, 50, 100))
    result = tools.random_points_with_minimum_spacing(
        layer, spacing=8, seed=3, context=context
    )
    assert all_inside(workspace, result, layer)
    places = np.array(read_rows(workspace, result, XY))
    distances, _ = KDTree(places).query(places, k=2)
    assert distances[:, 1].min() >= 8
    if shape != FRAME:
        assert len(places) / (25_000 / 64) == pytest.approx(0.7, abs=0.08)
        tests = np.random.default_rng(1).uniform((8, 8), (242, 92), (2000, 2))
        empty, _ = KDTree(places).query(tests)
        assert (empty < 8 * 1.3).mean() > 0.99


@pytest.mark.integration
def test_number_of_points_with_spacing(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(box(0, 0, 100, 100))
    settings: dict[str, Any] = {"seed": 4, "context": context}
    some = tools.random_points_with_minimum_spacing(
        layer, spacing=5, count=20, **settings
    )
    places = np.array(read_rows(workspace, some, XY))
    assert len(places) == 20
    # They are spread over the whole area, and do not fill one side of it.
    assert np.ptp(places, axis=0).min() > 50
    same = tools.random_points_with_minimum_spacing(
        layer, spacing=5, count=20, **settings
    )
    assert read_rows(workspace, same, XY) == read_rows(workspace, some, XY)
    one = tools.random_points_with_minimum_spacing(
        layer, spacing=500, count=20, **settings
    )
    assert len(read_rows(workspace, one, "fid")) == 1
    assert context.entries[-1].message == "There is only room for 1 points"
    with pytest.raises(ToolError, match=r"room for about 7,\d+,\d+ points"):
        tools.random_points_with_minimum_spacing(layer, spacing=0.0316, **settings)


# --- evenly spread


def ring(*places: tuple[float, float]) -> np.ndarray:
    return np.array([*places, places[0]], float)


def test_sobol_places_are_even() -> None:
    """Of 64 places, one is in each cell of 8 by 8, which random ones never do."""
    square = [ring((0, 0), (80, 0), (80, 80), (0, 80))]
    for seed in range(5):
        places = sobol_places(square, 64, seed)
        cells = {(int(x // 10), int(y // 10)) for x, y in places}
        assert len(cells) == 64
        # more places start with the same ones
        assert sobol_places(square, 128, seed)[:64] == pytest.approx(places)
    assert not np.allclose(sobol_places(square, 64, 1), sobol_places(square, 64, 2))


def test_sobol_places_of_a_thin_polygon() -> None:
    needle = [ring((0, 0), (1000, 1000), (1000, 1000.0001))]
    assert len(sobol_places(needle, 10, 1)) < 10


@pytest.mark.integration
def test_sobol_points(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        FRAME,
        f"MULTIPOLYGON(({box(200, 0, 10, 10)[8:-1]}),({box(300, 0, 30, 10)[8:-1]}))",
    )
    result = tools.sobol_points(layer, count=100, seed=9, context=context)
    assert all_inside(workspace, result, layer)
    rows = read_rows(workspace, result, f"name, number, {XY}")
    assert [row[:2] for row in rows] == [
        (name, i) for name in ("f1", "f2") for i in range(1, 101)
    ]
    # Every part and side gets its share of the points.
    places = np.array([row[2:] for row in rows])
    assert (places[100:, 0] > 250).sum() == pytest.approx(75, abs=8)
    assert (places[:100, 1] < 10).sum() == pytest.approx(100 / 3.6, abs=8)


# --- on transects


@pytest.mark.integration
def test_transects(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(box(0, 0, 1000, 1000), box(5000, 0, 1000, 1000))
    result = tools.transect_sampling_points(
        layer, transects=3, length=40, spacing=10, bearing=90, seed=2, context=context
    )
    rows = read_rows(workspace, result, f"name, transect, distance, bearing, {XY}")
    assert len(rows) == 30
    lines: dict[Any, list[tuple[float, float, float]]] = {}
    for name, transect, distance, bearing, x, y in rows:
        assert bearing == 90
        lines.setdefault((name, transect), []).append((distance, x, y))
    assert len(lines) == 6
    for places in lines.values():
        assert [place[0] for place in places] == [0, 10, 20, 30, 40]
        _, x, y = places[0]
        assert places == approx([(d, x + d, y) for d in (0, 10, 20, 30, 40)])

    turned = tools.transect_sampling_points(
        layer, transects=3, length=40, spacing=10, seed=2, context=context
    )
    found = read_rows(workspace, turned, f"bearing, distance, {XY}")
    assert len({row[0] for row in found}) == 6
    (angle, _, x1, y1), (_, _, x2, y2) = found[:2]
    assert (x2 - x1, y2 - y1) == pytest.approx(
        (10 * math.sin(math.radians(angle)), 10 * math.cos(math.radians(angle)))
    )


@pytest.mark.integration
def test_transects_stay_in_their_polygon(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(FRAME)
    result = tools.transect_sampling_points(
        layer, transects=50, length=150, spacing=5, seed=2, context=context
    )
    assert all_inside(workspace, result, layer)
    # 31 points on each line, of which many are in the hole or outside.
    assert 50 < len(read_rows(workspace, result, "fid")) < 1000


@pytest.mark.integration
def test_designs_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(box(16, 45, 0.01, 0.01), srid=4326)
    spaced = tools.random_points_with_minimum_spacing(
        layer, spacing=100, seed=1, context=context
    )
    assert all_inside(workspace, spaced, layer)
    pairs = sql.SQL(
        "SELECT min(ST_Distance(a.geom::geography, b.geom::geography)), count(*)"
        " FROM {t} AS a JOIN {t} AS b ON a.fid < b.fid"
    ).format(t=workspace.relation(spaced))
    with workspace.connection() as conn:
        [(least, count)] = conn.execute(pairs).fetchall()
    assert least == pytest.approx(100, abs=3)
    assert least > 99.9
    # 788 by 1112 m
    points = (1 + math.sqrt(1 + 8 * count)) / 2
    assert points == pytest.approx(0.7 * 788 * 1112 / 100**2, rel=0.2)
    walked = tools.transect_sampling_points(
        layer, transects=2, length=100, spacing=100, seed=1, context=context
    )
    assert all_inside(workspace, walked, layer)


@pytest.mark.integration
def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    line, square = make_vector("LINESTRING(0 0,9 9)"), make_vector(box(0, 0, 9, 9))
    calls: list[tuple[Vector, str, dict[str, Any], str]] = [
        (line, "sobol_points", {}, "expected polygons"),
        (line, "transect_sampling_points", {}, "expected polygons"),
        (line, "stratified_random_points", {"class_field": "name"}, "expected poly"),
        (line, "random_points_with_minimum_spacing", {"spacing": 1}, "expected poly"),
        (square, "stratified_random_points", {"class_field": "x"}, "no field"),
        (square, "transect_sampling_points", {"length": 1, "spacing": 2}, "greater"),
        (
            square,
            "transect_sampling_points",
            {"transects": 100_000, "spacing": 1},
            "at most",
        ),
    ]
    for layer, tool, settings, message in calls:
        with pytest.raises(ToolError, match=message):
            tools[tool](layer, context=context, **settings)
