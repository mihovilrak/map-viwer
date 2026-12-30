"""Integration: patterns, checked with every possible order of the values."""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from image_files import log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import _neighbours as nb
from mapviewer.library import spatial_patterns as sp
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy import stats
from test_library_spatial_autocorrelation import cell

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

Make = Callable[..., Vector]


@pytest.fixture
def make(workspace: Workspace) -> Make:
    """Create a layer with the fields ``v`` and ``u`` (numbers) and ``c`` (text)."""

    def _make(
        shapes: list[Any],
        v: list[Any] | None = None,
        u: list[Any] | None = None,
        c: list[Any] | None = None,
        srid: int = 3765,
    ) -> Vector:
        count = len(shapes)
        rows = sql.SQL(", ").join(
            sql.SQL(
                "({}, {}::text, {}::double precision, {}::double precision, {}::text)"
            ).format(*map(sql.Literal, row))
            for row in zip(
                range(1, count + 1),
                [
                    s if isinstance(s, str | None) else f"POINT({s[0]!r} {s[1]!r})"
                    for s in shapes
                ],
                v or [1.0] * count,
                u or [1.0] * count,
                [k and k.replace("%", "%%") for k in c or ["a"] * count],
                strict=True,
            )
        )
        return workspace.create_vector(
            sql.SQL(
                "SELECT i AS fid, ST_GeomFromText(s, {}) AS geom, v, u, c"
                " FROM (VALUES {}) AS x(i, s, v, u, c)"
            ).format(sql.Literal(srid), rows),
            srid=srid,
            name="layer",
            keep_empty=True,
        )

    return _make


def network(values: list[float]) -> nb.Neighbours:
    """Return neighbours of six features; some only in one direction, one alone."""
    pairs = [(0, 1), (1, 0), (1, 2), (2, 0), (2, 3), (3, 2), (4, 1), (4, 3), (4, 0)]
    first, second = np.array(sorted(pairs)).T
    counts = np.bincount(first, minlength=6).astype(float)
    return nb.Neighbours(
        [1, 2, 3, 4, 5, 6], np.array(values, float), first, second, counts
    )


def in_every_order(
    values: list[float], function: Callable[[nb.Neighbours], float]
) -> Any:
    """Return mean and variance of a result for all orders of the values."""
    results = [function(network(list(v))) for v in itertools.permutations(values)]
    return np.mean(results), np.var(results)


def grid(size: int) -> list[tuple[float, float]]:
    return [(10.0 * i, 10.0 * j) for j in range(size) for i in range(size)]


# --- the variances


VALUES = [1.0, 2.5, 4, 0.5, 9, 3]


def test_geary_in_every_order() -> None:
    mean, variance = in_every_order(
        VALUES, lambda found: sp.geary(found, "randomisation")[0]
    )
    assert mean == pytest.approx(1)
    assert sp.geary(network(VALUES), "randomisation")[1] == pytest.approx(variance)


def test_geary_for_normal_values() -> None:
    """The variance for values from a normal distribution, by drawing many."""
    random = np.random.default_rng(1)
    drawn = [
        sp.geary(network(row.tolist()), "normality")[0]
        for row in random.normal(size=(20_000, 6))
    ]
    variance = sp.geary(network(VALUES), "normality")[1]
    assert np.var(drawn) == pytest.approx(variance, rel=0.03)


def test_general_g_in_every_order() -> None:
    mean, variance = in_every_order(VALUES, lambda found: sp.general_g(found)[0])
    _, expected, spread = sp.general_g(network(VALUES))
    assert expected == pytest.approx(mean)
    assert spread == pytest.approx(variance)


@pytest.mark.parametrize("own", [1, 2, 3, 4, 5])
def test_joins_in_every_order(own: int) -> None:
    def joins(found: nb.Neighbours) -> float:
        return float((found.values[found.first] * found.values[found.second]).sum()) / 2

    values = [1.0] * own + [0.0] * (6 - own)
    mean, variance = in_every_order(values, joins)
    found = network(values)
    sums = sp.weight_sums(found, np.ones(len(found.first)))
    assert sums[0] * own * (own - 1) / 30 / 2 == pytest.approx(mean)
    assert sp.join_variance(6, own, sums) == pytest.approx(variance, abs=1e-12)


# --- one field


def test_geary_and_g_by_hand(make: Make, context: RunContext) -> None:
    """Six points in a row with neighbours on both sides within 10 m."""
    values = [1, 2, 4, 4, 7, 9]
    layer = make([(10 * i, 0) for i in range(6)], values)
    settings: dict[str, Any] = {
        "field": "v",
        "neighbourhood": "within distance",
        "distance": 10,
        "context": context,
    }
    x = np.array(values, float)
    near = np.abs(np.subtract.outer(range(6), range(6))) == 1
    weights = near / near.sum(axis=1)[:, None]
    apart = np.subtract.outer(x, x) ** 2
    index = 5 * (weights * apart).sum() / (2 * 6 * ((x - x.mean()) ** 2).sum())
    found = tools.global_gearys_c(layer, **settings).values
    assert found["Geary's C"] == pytest.approx(index)
    assert found["Z"] == pytest.approx((index - 1) / math.sqrt(found["Variance"]))
    assert found["P-value"] == pytest.approx(2 * stats.norm.sf(abs(found["Z"])))
    assert found["Neighbourhood"] == "within 10 m"
    normal = tools.global_gearys_c(layer, assumption="normality", **settings).values
    assert normal["Geary's C"] == found["Geary's C"]
    assert normal["Variance"] != found["Variance"]

    products = np.outer(x, x)
    g = products[near].sum() / (products.sum() - (x**2).sum())
    found = tools.getis_ord_general_g(layer, **settings).values
    assert found["General G"] == pytest.approx(g)
    assert found["Expected G"] == pytest.approx(10 / 30)


def test_patterns_of_clusters_and_a_chessboard(make: Make, context: RunContext) -> None:
    places = grid(8)
    halves = [float(x > 35) for x, _ in places]
    chess = [float((x + y) // 10 % 2) for x, y in places]
    high = [50.0 if x > 50 and y > 50 else 1.0 for x, y in places]
    settings: dict[str, Any] = {
        "field": "v",
        "neighbourhood": "within distance",
        "distance": 10,
        "context": context,
    }

    def pattern(tool: str, values: list[float]) -> str:
        report = tools[tool](make(places, values), **settings)
        return report.values["Pattern (5% level)"]

    assert pattern("global_gearys_c", halves) == "Near features are similar"
    assert pattern("global_gearys_c", chess) == "Near features are different"
    assert pattern("getis_ord_general_g", high) == "High values are close together"
    assert pattern("getis_ord_general_g", chess).startswith("Low values are close")
    noise = np.random.default_rng(5).normal(10, 1, 64).tolist()
    assert pattern("global_gearys_c", noise) == "No significant pattern"
    assert pattern("getis_ord_general_g", noise) == "No significant pattern"


def test_g_does_not_take_values_below_0(make: Make, context: RunContext) -> None:
    layer = make(grid(3), [-1.0, *range(8)])
    with pytest.raises(ToolError, match="values below 0"):
        tools.getis_ord_general_g(layer, field="v", neighbours=2, context=context)
    layer = make(grid(3), [0.0] * 8 + [4.0])
    with pytest.raises(ToolError, match="two features need a value above 0"):
        tools.getis_ord_general_g(layer, field="v", neighbours=2, context=context)


def test_growing_distances(make: Make, context: RunContext) -> None:
    """Blobs of high values that are 30 m wide."""
    places = grid(12)
    values = [
        math.cos(x / 30 * math.pi) + math.cos(y / 30 * math.pi) for x, y in places
    ]
    layer = make(places, values)
    report = tools.incremental_autocorrelation(
        layer, field="v", first_distance=10, step=10, distances=5, context=context
    )
    rows = report.tables[0].rows
    assert [row[0] for row in rows] == [10, 20, 30, 40, 50]
    for row in rows:
        single = tools.global_morans_i(
            layer,
            field="v",
            neighbourhood="within distance",
            distance=row[0],
            context=context,
        ).values
        names = ("Moran's I", "Expected I", "Z", "P-value", "Neighbours on average")
        assert row[1:] == [single[name] for name in names]
    scores = [row[3] for row in rows]
    best = rows[int(np.argmax(scores))][0]
    assert report.values["Distance with the highest z-score (m)"] == best
    assert report.values["Highest z-score"] == max(scores)
    assert report.charts[0].series == {"Z": scores}
    assert report.values["First peak (m)"] == (best if 10 < best < 50 else "none")


def test_growing_distances_chosen_by_themselves(
    make: Make, context: RunContext
) -> None:
    layer = make([*grid(4), (75, 0)], [float(i % 5) for i in range(17)])
    report = tools.incremental_autocorrelation(
        layer, field="v", distances=3, context=context
    )
    # The last point is 45 m from the others, which are 10 m apart.
    step = (16 * 10 + 45) / 17
    assert [row[0] for row in report.tables[0].rows] == pytest.approx(
        [45.0045, 45.0045 + step, 45.0045 + 2 * step][: len(report.tables[0].rows)]
    )
    with pytest.raises(ToolError, match="No distance gives a result"):
        tools.incremental_autocorrelation(
            layer, field="v", first_distance=1, step=1, distances=3, context=context
        )
    assert "1 m: No feature has neighbours" in log(context)
    with pytest.raises(ToolError, match="are the same"):
        tools.incremental_autocorrelation(layer, field="u", context=context)
    with pytest.raises(ToolError, match="At least 4 features"):
        tools.incremental_autocorrelation(
            dataclasses.replace(layer, fids=(1, 2)), field="v", context=context
        )


# --- two fields


def test_bivariate_by_hand(make: Make, context: RunContext) -> None:
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(2, 6)).round(3)
    layer = make(
        [*((10 * i, 0) for i in range(6)), (900, 0)],
        [*x.tolist(), 5.0],
        [*y.tolist(), None],
    )
    near = np.abs(np.subtract.outer(range(6), range(6))) == 1
    weights = near / near.sum(axis=1)[:, None]

    def index(first: np.ndarray, second: np.ndarray) -> float:
        a, b = ((v - v.mean()) / v.std() for v in (first, second))
        return float(a @ weights @ b) / 6

    found = tools.bivariate_morans_i(
        layer,
        field="v",
        other_field="u",
        neighbourhood="within distance",
        distance=10,
        permutations=5000,
        seed=1,
        context=context,
    ).values
    assert found["Bivariate Moran's I"] == pytest.approx(index(x, y))
    assert found["Features used"] == 6
    # The shuffled values are a sample of all orders.
    every = np.array([index(x, np.array(v)) for v in itertools.permutations(y)])
    assert found["Mean of the shuffled values"] == pytest.approx(every.mean(), abs=0.02)
    assert found["Standard deviation of the shuffled values"] == pytest.approx(
        every.std(), rel=0.05
    )
    away = np.abs(every - every.mean()) >= abs(index(x, y) - every.mean()) - 1e-9
    assert found["P-value"] == pytest.approx(away.mean(), abs=0.03)


def test_bivariate_patterns_and_seed(make: Make, context: RunContext) -> None:
    places = grid(7)
    v = [x + 0.1 * y for x, y in places]
    layer = make(places, v, [-w for w in v])
    settings: dict[str, Any] = {"field": "v", "other_field": "u", "neighbours": 4}
    one, two = (
        tools.bivariate_morans_i(layer, seed=4, context=context, **settings).values
        for _ in range(2)
    )
    assert one == two
    assert one["Pattern (5% level)"] == 'High "v" is next to low "u"'
    assert one["P-value"] == 1 / 1000
    few = tools.bivariate_morans_i(
        layer, seed=4, permutations=99, context=context, **settings
    ).values
    assert few["P-value"] == 1 / 100
    same = {**settings, "other_field": "v"}
    report = tools.bivariate_morans_i(layer, context=context, **same)
    assert report.values["Pattern (5% level)"] == 'High "v" is next to high "v"'
    with pytest.raises(ToolError, match='"u" are the same'):
        tools.bivariate_morans_i(make(places, v), context=context, **settings)


# --- categories


def test_joins_by_hand(make: Make, context: RunContext) -> None:
    layer = make([(10 * i, 0) for i in range(7)], c=[*"aabbba", None])
    settings: dict[str, Any] = {
        "category_field": "c",
        "neighbourhood": "within distance",
        "distance": 10,
        "context": context,
    }
    report = tools.join_count_statistics(layer, **settings)
    rows = report.tables[0].rows
    # Five joins: aa, ab, bb, bb, ba. Two features of 6 are both in a with 3/6 * 2/5.
    assert [row[:4] for row in rows] == [
        ["a", 3, 1, pytest.approx(1)],
        ["b", 3, 2, pytest.approx(1)],
    ]
    z = rows[1][4]
    assert rows[1][5] == pytest.approx(2 * stats.norm.sf(abs(z)))
    assert z > 0 == rows[0][4]
    assert report.values["Joins"] == 5
    assert report.values["Joins between categories"] == 2
    assert report.values["Expected between categories"] == pytest.approx(3)
    with pytest.raises(ToolError, match="are the same"):
        tools.join_count_statistics(make([*grid(2), (90, 0)]), **settings)


def test_joins_of_clusters(make: Make, context: RunContext) -> None:
    places = grid(8)
    kinds = [
        "left" if x < 35 else ("odd %s" if (x + y) // 10 % 2 else "Čž 'q'")
        for x, y in places
    ]
    kinds[0] = "single"
    report = tools.join_count_statistics(
        make(places, c=kinds),
        category_field="c",
        neighbourhood="within distance",
        distance=10,
        context=context,
    )
    patterns = {row[0]: row[-1] for row in report.tables[0].rows}
    assert patterns == {
        "left": "clustered",
        "odd %s": "scattered",
        "Čž 'q'": "scattered",
        "single": "too few features",
    }


def test_entropy(make: Make, context: RunContext, workspace: Workspace) -> None:
    layer = make([(10 * i, 0) for i in range(6)], c=["a", "a", "b", "c", None, "c"])
    settings: dict[str, Any] = {
        "category_field": "c",
        "neighbourhood": "within distance",
        "distance": 10,
        "context": context,
    }

    def entropy(*shares: float) -> float:
        return -sum(s * math.log(s) for s in shares)

    columns = "entropy, relative_entropy, categories"
    rows = read_rows(workspace, tools.local_entropy(layer, **settings), columns)
    whole = math.log(3)
    two, three = entropy(1 / 3, 2 / 3), entropy(1 / 3, 1 / 3, 1 / 3)
    half = entropy(0.5, 0.5)
    assert rows == approx(
        [
            (0, 0, 1),
            (two, two / whole, 2),
            (three, 1, 3),
            (half, half / whole, 2),
            (None, None, None),
            (0, 0, 1),
        ]
    )
    result = tools.local_entropy(layer, include_itself=False, **settings)
    rows = read_rows(workspace, result, columns)
    assert rows == approx(
        [
            (0, 0, 1),
            (half, half / whole, 2),
            (half, half / whole, 2),
            (0, 0, 1),
            *[(None, None, None)] * 2,
        ]
    )


def test_too_many_categories(make: Make, context: RunContext) -> None:
    layer = make(grid(11), c=[f"k{i}" for i in range(121)])
    for tool in ("local_entropy", "join_count_statistics"):
        with pytest.raises(ToolError, match="more than 100 different values"):
            tools[tool](layer, category_field="c", context=context)


# --- neighbours


def test_weights(make: Make, context: RunContext, workspace: Workspace) -> None:
    layer = make([(0, 0), (30, 40), (30, 0), (500, 0), None, (30, 0)])
    columns = "feature_id, neighbour_id, weight, distance"

    def rows(**settings: Any) -> list[tuple[Any, ...]]:
        result = tools.spatial_weights_table(
            layer,
            neighbourhood="within distance",
            distance=45,
            context=context,
            **settings,
        )
        return read_rows(workspace, result, columns)

    assert rows() == approx(
        [
            *[(1, 3, 0.5, 30), (1, 6, 0.5, 30)],
            *[(2, 3, 0.5, 40), (2, 6, 0.5, 40)],
            *[(3, 1, 1 / 3, 30), (3, 2, 1 / 3, 40), (3, 6, 1 / 3, 0)],
            *[(6, 1, 1 / 3, 30), (6, 2, 1 / 3, 40), (6, 3, 1 / 3, 0)],
        ]
    )
    assert {row[2] for row in rows(weights="1 for each")} == {1}
    inverse = {row[:2]: row[2] for row in rows(weights="inverse distance")}
    assert inverse[1, 3] == pytest.approx(1 / 30)
    assert inverse[2, 3] == pytest.approx(1 / 40)
    assert inverse[3, 6] == pytest.approx(1 / 30)  # at the same place
    same = make([(1, 1)] * 4)
    with pytest.raises(ToolError, match="at the same place"):
        tools.spatial_weights_table(same, weights="inverse distance", context=context)


def test_weights_of_polygons(
    make: Make, context: RunContext, workspace: Workspace
) -> None:
    layer = make([cell(0, 0), cell(1, 0), cell(2, 1), cell(5, 5)])
    found = {}
    for kind in ("touching", "shared border"):
        result = tools.spatial_weights_table(layer, neighbourhood=kind, context=context)
        found[kind] = read_rows(workspace, result, "feature_id, neighbour_id, weight")
    assert found["shared border"] == [(1, 2, 1), (2, 1, 1)]
    assert found["touching"] == [(1, 2, 1), (2, 1, 0.5), (2, 3, 0.5), (3, 2, 1)]
    # Every feature may be a neighbour of all others.
    result = tools.spatial_weights_table(layer, context=context)
    assert len(read_rows(workspace, result, "fid")) == 12


def test_lag(make: Make, context: RunContext, workspace: Workspace) -> None:
    layer = make([(0, 0), (10, 0), (20, 0), (30, 0), (90, 0)], [5, 7, None, 1, 4])
    settings: dict[str, Any] = {"field": "v", "context": context}
    near: dict[str, Any] = {"neighbourhood": "within distance", "distance": 25}
    result = tools.spatial_lag(layer, **near, **settings)
    columns = "v, spatial_lag, neighbours"
    assert read_rows(workspace, result, columns) == [
        (5, 7, 1),
        (7, 3, 2),
        (None, None, None),
        (1, 7, 1),
        (4, None, 0),
    ]
    result = tools.spatial_lag(layer, neighbours=2, statistic="sum", **settings)
    assert [row[1] for row in read_rows(workspace, result, columns)] == [
        8,
        6,
        None,
        12,
        8,
    ]


# --- places


def test_quadrats_by_hand(make: Make, context: RunContext) -> None:
    """Four squares with 1, 0, 0 and 5 features."""
    layer = make([(0, 0), (20, 20), (19, 19), (19, 20), (20, 19), (18, 18)])
    found = tools.quadrat_count_test(layer, size=10, context=context)
    chi = (0.5**2 + 1.5**2 * 2 + 3.5**2) / 1.5
    assert found.values["Chi-square"] == pytest.approx(chi)
    assert found.values["Variance divided by mean"] == pytest.approx(chi / 3)
    p = 2 * min(stats.chi2.sf(chi, 3), stats.chi2.cdf(chi, 3))
    assert found.values["P-value"] == pytest.approx(p)
    assert found.tables[0].rows == [[0, 2], [1, 1], [5, 1]]
    assert found.values["Pattern (5% level)"] == "Clustered"
    usual = tools.quadrat_count_test(layer, context=context).values
    # 400 m² for 6 features: squares of 133 m², so 2 by 2.
    assert usual["Squares"] == 4


def test_quadrats_of_other_patterns(make: Make, context: RunContext) -> None:
    even = tools.quadrat_count_test(make(grid(10)), size=18, context=context)
    assert even.values["Pattern (5% level)"] == "Spread evenly"
    places = np.random.default_rng(3).uniform(0, 1000, (200, 2)).tolist()
    layer = make([tuple(p) for p in places])
    random = tools.quadrat_count_test(layer, size=200, context=context)
    assert (
        random.values["Pattern (5% level)"] == "Not significantly different from random"
    )
    assert random.values["Squares"] == 25
    tools.quadrat_count_test(layer, size=20, context=context)
    assert "less than one feature for each square" in log(context)
    for size, message in ((5000, "only one"), (0.5, "too many")):
        with pytest.raises(ToolError, match=message):
            tools.quadrat_count_test(layer, size=size, context=context)


def test_k_by_hand() -> None:
    """Three points in a square of 100 m, with the weights for the edges."""
    xy = np.array([(0, 0), (30, 40), (100, 100)], float)
    box = np.array([100.0, 100.0])
    k = sp.ripley_k(xy, box, np.array([49.9, 50, 92, 92.2]))
    one = 1 / (70 * 60)
    two = 1 / (30 * 40)
    factor = 2 * 100**4 / 6
    np.testing.assert_allclose(k, factor * np.array([0, one, one, one + two]))


def test_k_of_random_points_is_a_circle() -> None:
    """On average, K is the area of a circle, also near the edges."""
    random = np.random.default_rng(4)
    box = np.array([300.0, 100.0])
    steps = np.array([5.0, 20, 50])
    found = np.mean(
        [sp.ripley_k(random.uniform(0, box, (100, 2)), box, steps) for _ in range(300)],
        axis=0,
    )
    np.testing.assert_allclose(found, math.pi * steps**2, rtol=0.02)


def test_k_of_patterns(make: Make, context: RunContext) -> None:
    random = np.random.default_rng(6)
    middles = random.uniform(100, 900, (12, 2))
    blobs = (middles[:, None] + random.normal(0, 10, (12, 10, 2))).reshape(-1, 2)
    settings: dict[str, Any] = {"seed": 5, "maximum_distance": 100, "context": context}
    report = tools.ripleys_k_function(
        make([tuple(p) for p in blobs.tolist()]), **settings
    )
    rows = report.tables[0].rows
    assert rows[1][-1] == "clustered"
    assert rows[1][0] == 20
    assert rows[1][2] == pytest.approx(math.sqrt(rows[1][1] / math.pi))
    assert report.charts[0].series["Random pattern"] == [row[0] for row in rows]
    again = tools.ripleys_k_function(
        make([tuple(p) for p in blobs.tolist()]), **settings
    )
    assert again == report
    even = tools.ripleys_k_function(
        make(grid(12)), maximum_distance=9, distances=1, simulations=19, context=context
    )
    [[distance, k, _, low, _, pattern]] = even.tables[0].rows
    assert (distance, k, pattern) == (9, 0, "spread evenly")
    assert low > 0
    assert even.values["Spread evenly at (m)"] == "9"
    assert even.values["Clustered at (m)"] == "none of the distances"


def test_wrong_places(make: Make, context: RunContext) -> None:
    line = make([(0, 0), (1, 0), (5, 0)])
    for tool in ("ripleys_k_function", "quadrat_count_test"):
        with pytest.raises(ToolError, match="on one line"):
            tools[tool](line, context=context)
        with pytest.raises(ToolError, match="At least t"):
            tools[tool](make([(0, 0), None]), context=context)
    with pytest.raises(ToolError, match="half of the shorter side"):
        tools.ripleys_k_function(make(grid(4)), maximum_distance=16, context=context)
