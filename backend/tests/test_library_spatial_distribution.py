"""Integration: centres, spread and directions, checked by hand and with SciPy."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from image_files import log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.spatial_distribution import geometric_median
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy.optimize import minimize

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
X, Y = 500_000, 5_000_000
CENTRE = f"ST_X(ST_Centroid(geom)) - {X}, ST_Y(ST_Centroid(geom)) - {Y}"


@pytest.fixture
def make(workspace: Workspace) -> Callable[..., Vector]:
    """Create a layer with a weight ``w`` and a group ``g``."""

    def _make(
        shapes: Sequence[Any],
        weights: Sequence[float | None] | None = None,
        groups: Sequence[str | None] | None = None,
        srid: int = 3765,
    ) -> Vector:
        rows = sql.SQL(", ").join(
            sql.SQL("({}, {}::text, {}::double precision, {}::text)").format(
                *map(sql.Literal, (i, shape, weight, group))
            )
            for i, (shape, weight, group) in enumerate(
                zip(
                    [s if isinstance(s, str | None) else point(*s) for s in shapes],
                    weights or [1] * len(shapes),
                    groups or ["a"] * len(shapes),
                    strict=True,
                ),
                1,
            )
        )
        return workspace.create_vector(
            sql.SQL(
                "SELECT i AS fid, ST_GeomFromText(s, {}) AS geom, w, g"
                " FROM (VALUES {}) AS v(i, s, w, g)"
            ).format(sql.Literal(srid), rows),
            srid=srid,
            name="layer",
            keep_empty=True,
        )

    return _make


def point(x: float, y: float) -> str:
    return f"POINT({X + x!r} {Y + y!r})"


def line(*places: tuple[float, float]) -> str:
    return f"LINESTRING({','.join(f'{X + x!r} {Y + y!r}' for x, y in places)})"


def scattered(count: int = 40, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(count, 2)) * (300, 80)).round(2)


# --- centres


@pytest.mark.parametrize("seed", range(5))
def test_median_like_an_optimizer(seed: int) -> None:
    rng = np.random.default_rng(seed)
    xy = rng.exponential(100, (15, 2)) + 5e6
    weights = rng.uniform(0, 3, 15)

    def total(at: np.ndarray) -> float:
        return float(weights @ np.linalg.norm(xy - 5e6 - at, axis=1))

    found = geometric_median(xy, weights) - 5e6
    best = minimize(
        total, xy.mean(axis=0) - 5e6, method="Nelder-Mead", options={"xatol": 1e-7}
    )
    assert total(found) <= best.fun * (1 + 1e-9)


def test_median_at_a_point() -> None:
    """The middle one of a cross, a heavy one, and the corner of 120 degrees."""
    cross = np.array([(0, 0), (9, 0), (-1, 0), (0, 5), (0, -50)], float)
    ones = np.ones(5)
    np.testing.assert_allclose(geometric_median(cross, ones), (0, 0), atol=1e-9)
    corners = np.array([(0, 0), (10, 0), (0, 10)], float)
    heavy = geometric_median(corners, np.array([1, 3.0, 1]))
    np.testing.assert_allclose(heavy, (10, 0), atol=1e-9)
    same = geometric_median(np.array([(4, 5), (4, 5)], float), np.ones(2))
    np.testing.assert_allclose(same, (4, 5))
    # In a triangle with equal sides, it is the middle.
    even = np.array([(0, 0), (2, 0), (1, math.sqrt(3))])
    np.testing.assert_allclose(
        geometric_median(even, np.ones(3)), (1, 1 / math.sqrt(3)), atol=1e-6
    )


def test_median_centre(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    layer = make(
        [(0, 0), (10, 0), (0, 10), (10, 10), (500, 0), (502, 0), (504, 0), None],
        [1, 1, 1, 1, 0, 2, 1, 5],
        ["b", "b", "b", "b", "a", "a", "a", "a"],
    )
    result = tools.median_centre(
        layer, weight_field="w", group_field="g", context=context
    )
    rows = read_rows(workspace, result, f"g, count, mean_distance, {CENTRE}")
    assert rows == approx([("a", 3, 2 / 3, 502, 0), ("b", 4, 5 * math.sqrt(2), 5, 5)])
    assert "1 features without a geometry" in log(context)
    result = tools.median_centre(layer, context=context)
    # Four features against three far away: it stays with them.
    [(count, x)] = read_rows(workspace, result, f"count, ST_X(ST_Centroid(geom)) - {X}")
    assert count == 7
    assert 5 < x < 20


def test_central_feature(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    xy = scattered()
    weights = np.random.default_rng(8).uniform(0, 5, len(xy)).round(2)
    layer = make([tuple(p) for p in xy.tolist()], weights.tolist())
    away = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    for field, own in ((None, np.ones(len(xy))), ("w", weights)):
        totals = away @ own
        best = int(totals.argmin())
        result = tools.central_feature(layer, weight_field=field, context=context)
        mean = totals[best] / (own.sum() - own[best])
        assert read_rows(workspace, result, "fid, w, mean_distance") == approx(
            [(best + 1, weights[best], mean)]
        )


def test_central_feature_of_groups(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    square = f"POLYGON(({X} {Y},{X + 4} {Y},{X + 4} {Y + 4},{X} {Y + 4},{X} {Y}))"
    layer = make(
        [square, (9, 2), (-3, 2), (100, 0), (200, 0)], None, ["a", "a", "a", "b", None]
    )
    result = tools.central_feature(layer, group_field="g", context=context)
    rows = read_rows(workspace, result, "fid, g, mean_distance, ST_NPoints(geom)")
    # Of two equal ones, the first; a feature alone has no others.
    assert rows == [(1, "a", 6, 5), (4, "b", 0, 1), (5, None, 0, 1)]


# --- spread


def test_standard_distance(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    # 5 m away from the centre on all four sides; with weights, the centre moves.
    layer = make([(5, 0), (-5, 0), (0, 5), (0, -5)], [3, 1, 0, 0])
    result = tools.standard_distance(layer, context=context)
    columns = f"count, standard_distance, {CENTRE}, ST_Area(geom)"
    whole = 64 * math.sin(math.tau / 128)  # a circle with 128 corners
    assert read_rows(workspace, result, columns) == approx([(4, 5, 0, 0, whole * 25)])
    result = tools.standard_distance(layer, weight_field="w", size=2, context=context)
    # The centre is at 2.5: 0.75 * 2.5² + 0.25 * 7.5² = 18.75.
    root = math.sqrt(18.75)
    assert read_rows(workspace, result, columns) == approx(
        [(4, root, 2.5, 0, whole * 4 * 18.75)]
    )


def test_ellipse(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    """Points on both axes of an ellipse that is turned by 30 degrees."""
    turn = math.radians(30)  # clockwise from north
    long = np.array([math.sin(turn), math.cos(turn)])
    short = np.array([math.cos(turn), -math.sin(turn)])
    xy = np.array([40 * long, -40 * long, 10 * short, -10 * short])
    layer = make([tuple(p) for p in xy.tolist()])
    result = tools.standard_deviational_ellipse(layer, context=context)
    columns = "count, long_deviation, short_deviation, bearing, ST_Area(geom)"
    root = math.sqrt(2)
    area = 64 * math.sin(math.tau / 128) * 40 / root * 10 / root
    [row] = read_rows(workspace, result, columns)
    assert row[:3] == approx([(4, 40 / root, 10 / root)])[0]
    # North on the map is true north in the middle of the zone, 16.5 degrees east.
    assert row[3] == pytest.approx(30, abs=0.01)
    assert row[4] == pytest.approx(area)
    result = tools.standard_deviational_ellipse(layer, size=3, context=context)
    assert read_rows(workspace, result, columns)[0][4] == pytest.approx(9 * area)


def test_ellipse_like_the_covariance(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    xy = scattered(200) @ np.array([(0.8, 0.6), (-0.6, 0.8)])
    layer = make([tuple(p) for p in xy.tolist()])
    values = np.linalg.eigvalsh(np.cov(xy.T, bias=True))
    result = tools.standard_deviational_ellipse(layer, context=context)
    columns = "long_deviation, short_deviation, bearing"
    [(long, short, bearing)] = read_rows(workspace, result, columns)
    assert (short, long) == approx([tuple(np.sqrt(values).tolist())])[0]
    # The long axis was turned from the east to 0.8, 0.6.
    assert bearing == pytest.approx(math.degrees(math.atan2(0.8, 0.6)), abs=3)
    inside = tools.select_by_location(layer, result, context=context)
    assert len(inside.fids) / 200 == pytest.approx(0.39, abs=0.08)


def test_spread_in_groups_and_without(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    layer = make(
        [(0, 0), (6, 0), (9, 9), (9, 9), (0, 0), (4, 0), (0, 3)],
        None,
        ["line", "line", "same", "same", "all", "all", "all"],
    )
    result = tools.standard_distance(layer, group_field="g", context=context)
    assert read_rows(workspace, result, "g, standard_distance") == approx(
        [("all", math.sqrt(50 / 9)), ("line", 3)]
    )
    result = tools.standard_deviational_ellipse(layer, group_field="g", context=context)
    assert read_rows(workspace, result, "g") == [("all",)]
    assert "2 groups were left out" in log(context)
    same = dataclasses.replace(layer, fids=(3, 4))
    with pytest.raises(ToolError, match="at one place"):
        tools.standard_distance(same, context=context)
    with pytest.raises(ToolError, match="not all on one line"):
        tools.standard_deviational_ellipse(
            dataclasses.replace(layer, fids=(1, 2)), context=context
        )


TOOLS = (
    "median_centre",
    "central_feature",
    "standard_distance",
    "standard_deviational_ellipse",
)


@pytest.mark.parametrize("tool", TOOLS)
def test_wrong_weights(
    make: Callable[..., Vector], context: RunContext, tool: str
) -> None:
    layer = make([(0, 0), (1, 0), (0, 1)], [1, -1, 1])
    with pytest.raises(ToolError, match="values below 0"):
        tools[tool](layer, weight_field="w", context=context)
    layer = make([(0, 0), (1, 0), (0, 1)], [0, 0, 0])
    with pytest.raises(ToolError, match="are 0"):
        tools[tool](layer, weight_field="w", context=context)
    layer = make([(0, 0), None], [None, 3])
    with pytest.raises(ToolError, match="no features with a number"):
        tools[tool](layer, weight_field="w", context=context)


@pytest.mark.parametrize("tool", TOOLS)
def test_places_in_degrees(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace, tool: str
) -> None:
    layer = make([tuple(p) for p in scattered().tolist()])
    degrees = tools.reproject_vector(layer, crs=4326, context=context)
    one, other = (tools[tool](data, context=context) for data in (layer, degrees))
    a, b = (
        read_rows(workspace, data, "ST_AsText(ST_Transform(ST_Centroid(geom), 3765))")
        for data in (one, other)
    )
    found = [[float(v) for v in text[6:-1].split()] for ((text,),) in (a, b)]
    np.testing.assert_allclose(found[0], found[1], atol=0.5)


# --- directions


def test_mean_direction(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    """To the north-east and the south-east: the mean is the east."""
    layer = make([line((0, 0), (10, 10)), line((0, 0), (5, 20), (30, -30))])
    result = tools.linear_directional_mean(layer, context=context)
    columns = "count, bearing, mean_length, circular_variance"
    [row] = read_rows(workspace, result, columns)
    lengths = (math.hypot(10, 10), math.hypot(30, 30))
    root = math.sqrt(2)
    assert row == (
        2,
        pytest.approx(90, abs=0.01),
        pytest.approx(sum(lengths) / 2),
        pytest.approx(1 - 1 / root),
    )
    [(x1, y1, x2, y2)] = read_rows(
        workspace,
        result,
        "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)",
    )
    # In the middle between 5, 5 and 15, -15.
    half = sum(lengths) / 4
    assert (x1 - X, x2 - X) == (pytest.approx(10 - half), pytest.approx(10 + half))
    assert y1 - Y == pytest.approx(-5) == y2 - Y
    result = tools.linear_directional_mean(
        layer, weight_by_length=True, context=context
    )
    # 1 to the north-east and 3 to the south-east.
    [(bearing, variance)] = read_rows(workspace, result, "bearing, circular_variance")
    assert bearing == pytest.approx(90 + math.degrees(math.atan(0.5)), abs=0.01)
    assert variance == pytest.approx(1 - math.hypot(4, 2) / 4 / root)


def test_lines_that_go_both_ways(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    layer = make(
        [line((0, 0), (9, 9)), line((9, 9), (0, 0)), line((4, 4), (4, 4.0001))]
    )
    pair = dataclasses.replace(layer, fids=(1, 2))
    with pytest.raises(ToolError, match="no average direction"):
        tools.linear_directional_mean(pair, context=context)
    assert "cancel each other out" in log(context)
    result = tools.linear_directional_mean(pair, both_ways=True, context=context)
    rows = read_rows(workspace, result, "bearing, circular_variance")
    assert rows == [(pytest.approx(45, abs=0.01), pytest.approx(0, abs=1e-9))]


def test_mean_direction_of_groups(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    ring = line((0, 0), (5, 0), (5, 5), (0, 0))
    layer = make(
        [line((0, 0), (0, 7)), line((3, 0), (-4, 0)), ring, None],
        None,
        ["n", "w", "r", "n"],
    )
    result = tools.linear_directional_mean(layer, group_field="g", context=context)
    rows = read_rows(workspace, result, "g, bearing, mean_length")
    assert [row[0] for row in rows] == ["n", "w"]
    assert min(rows[0][1], 360 - rows[0][1]) < 0.01
    assert rows[1][1:] == (pytest.approx(270, abs=0.01), 7)


def test_histogram(make: Callable[..., Vector], context: RunContext) -> None:
    layer = make(
        [
            line((0, 0), (0, 30), (10, 30), (10, 0)),  # north, east, south
            line((0, 0), (0, 5)),
            line((0, 0), (-7, 7)),
        ]
    )

    def table(**settings: Any) -> dict[float, tuple[float, float]]:
        report = tools.directional_histogram(layer, context=context, **settings)
        rows = report.tables[0].rows
        assert sum(row[2] for row in rows) == pytest.approx(100)
        assert report.charts[0].series.popitem()[1] == [row[1] for row in rows]
        return {row[0]: row[1] for row in rows if row[1]}

    west = math.hypot(7, 7)
    assert table(classes=8) == {
        0: pytest.approx(35),
        90: pytest.approx(10),
        180: pytest.approx(30),
        315: pytest.approx(west),
    }
    assert table(classes=4, both_ways=True, count_by="number") == {0: 3, 90: 1, 135: 1}
    assert table(classes=8, directions_of="whole lines", count_by="number") == {
        0: 1,
        90: 1,
        315: 1,
    }
    report = tools.directional_histogram(layer, classes=8, context=context)
    assert report.values["Most common direction (degrees)"] == 0
    assert report.values["Lines or segments"] == 5
    share = 100 * 35 / (75 + west)
    assert report.values["Share of the most common direction (%)"] == pytest.approx(
        share
    )


def test_directions_need_lines(
    make: Callable[..., Vector], context: RunContext
) -> None:
    for tool in ("directional_histogram", "linear_directional_mean"):
        with pytest.raises(ToolError, match="not a line layer"):
            tools[tool](make([(0, 0)]), context=context)


def test_true_north(make: Callable[..., Vector], context: RunContext) -> None:
    """At the edge of a UTM zone, up on the map is not north."""
    layer = make(["LINESTRING(18 60, 18 60.01)"], srid=4326)
    utm = tools.reproject_vector(layer, crs=32633, context=context)
    for data in (layer, utm):
        report = tools.directional_histogram(data, classes=360, context=context)
        assert report.values["Most common direction (degrees)"] == 0
