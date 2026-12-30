"""Integration: regressions, trends and components, checked with other calculations."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from image_files import cells, log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import spatial_regression as sr
from mapviewer.library._raster import open_raster
from mapviewer.postgis import Workspace
from scipy import stats
from sklearn.decomposition import PCA
from test_library_feature_groups import points, with_values

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
NUMBER = "double precision"


@pytest.fixture
def make(make_vector: MakeVector, workspace: Workspace) -> Callable[..., Vector]:
    """Create points with fields."""

    def _make(places: Any, srid: int = 3765, **fields: Any) -> Vector:
        layer = make_vector(*points(places), srid=srid)
        for name, values in fields.items():
            with_values(workspace, layer, NUMBER, np.asarray(values).tolist(), name)
        return layer

    return _make


def row_of(count: int) -> list[tuple[int, int]]:
    return [(i, 0) for i in range(count)]


# --- least squares


def test_one_field_like_scipy(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(1000, 1100, 20)
    y = 3 + 0.2 * x + rng.normal(size=20)
    layer = make(row_of(20), y=y, x=x)
    found = tools.ordinary_least_squares(layer, field="y", fields="x", context=context)
    values, rows = found["report"].values, found["report"].tables[0].rows
    line: Any = stats.linregress(x, y)
    assert values["R²"] == pytest.approx(line.rvalue**2)
    assert values["P-value of the model"] == pytest.approx(line.pvalue)
    assert rows[0][:3] == [
        "intercept",
        pytest.approx(line.intercept, rel=1e-6),
        pytest.approx(line.intercept_stderr, rel=1e-6),
    ]
    assert rows[1][1:5] == [
        pytest.approx(line.slope),
        pytest.approx(line.stderr),
        pytest.approx(line.slope / line.stderr),
        pytest.approx(line.pvalue),
    ]
    assert rows[1][5] == pytest.approx(1)
    predicted = line.intercept + line.slope * x
    stored = read_rows(workspace, found["result"], "predicted, residual")
    np.testing.assert_allclose(stored, np.column_stack([predicted, y - predicted]))


def test_several_fields_by_hand(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    """The normal equations, written out with matrices."""
    rng = np.random.default_rng(2)
    a, c = rng.normal(5, 2, (2, 30))
    b = a * 0.8 + rng.normal(size=30)
    y = 10 - 2 * a + 0.5 * b + rng.normal(size=30)
    layer = make(row_of(30), y=y, a=a, b=b, c=c)
    found = tools.ordinary_least_squares(
        layer, field="y", fields="a, b, c", context=context
    )
    x = np.column_stack([np.ones(30), a, b, c])
    inverse = np.linalg.inv(x.T @ x)
    slopes = inverse @ x.T @ y
    residual = y - x @ slopes
    left = residual @ residual
    errors = np.sqrt(np.diag(inverse) * left / 26)
    rows = found["report"].tables[0].rows
    np.testing.assert_allclose([r[1] for r in rows], slopes)
    np.testing.assert_allclose([r[2] for r in rows], errors)
    p = 2 * stats.t.sf(np.abs(slopes / errors), 26)
    np.testing.assert_allclose([r[4] for r in rows], p, rtol=1e-6)
    # Explain "a" by the others for its variance inflation.
    others = np.column_stack([np.ones(30), b, c])
    rest = a - others @ np.linalg.lstsq(others, a)[0]
    assert rows[1][5] == pytest.approx(((a - a.mean()) ** 2).sum() / (rest @ rest))
    whole = ((y - y.mean()) ** 2).sum()
    values = found["report"].values
    assert values["Adjusted R²"] == pytest.approx(1 - left / 26 / (whole / 29))
    f = (whole - left) / 3 / (left / 26)
    assert values["F"] == pytest.approx(f)
    assert values["P-value of the model"] == pytest.approx(stats.f.sf(f, 3, 26))
    # AIC with 5 numbers: four coefficients and the variance; then its correction.
    aic = 30 * math.log(math.tau * left / 30) + 30 + 2 * 5
    assert values["AICc"] == pytest.approx(aic + 2 * 5 * 6 / (30 - 5 - 1))
    leverage = np.diag(x @ inverse @ x.T)
    standard = residual / np.sqrt(left / 26 * (1 - leverage))
    stored = read_rows(workspace, found["result"], "standard_residual")
    np.testing.assert_allclose([r[0] for r in stored], standard)


def test_fields_that_are_chosen(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    layer = make(row_of(5), y=[1, 3, 5, 7, 11], x=[0, 1, 2, 3, None])
    found = tools.ordinary_least_squares(
        layer, field="y", fields="x, y", context=context
    )
    rows = found["report"].tables[0].rows
    # A perfect line has no probabilities.
    assert rows == [
        ["intercept", pytest.approx(1), pytest.approx(0, abs=1e-9), None, None, None],
        ["x", pytest.approx(2), pytest.approx(0, abs=1e-9), None, None, 1],
    ]
    assert found["report"].values["R²"] == pytest.approx(1)
    assert found["report"].values["AICc"] is None
    columns = "predicted, residual, standard_residual"
    stored = read_rows(workspace, found["result"], columns)
    assert stored[4] == (None, None, None)
    assert stored[3] == (pytest.approx(7), pytest.approx(0, abs=1e-9), None)
    assert "1 rows with empty fields" in log(context)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"field": "y", "fields": "x, twice"}, '"x", "twice". Leave out one'),
        ({"field": "y", "fields": "same"}, 'All values of "same" are the same'),
        ({"field": "same", "fields": "x"}, 'All values of "same" are the same'),
        ({"field": "y", "fields": "y"}, "at least one other field"),
        ({"field": "y", "fields": "few"}, "3 rows are too few for 1 fields|too few"),
        ({"field": "name", "fields": "x"}, "does not hold plain numbers"),
        ({"field": "y", "fields": "name"}, "does not hold numbers"),
        ({"field": "none", "fields": "x"}, "No row has a value|no field"),
    ],
)
def test_wrong_fields(
    make: Callable[..., Vector],
    context: RunContext,
    settings: dict[str, Any],
    message: str,
) -> None:
    layer = make(
        row_of(6),
        y=[1, 4, 2, 5, 3, 9],
        x=[1, 2, 3, 4, 5, 7],
        twice=[3, 5, 7, 9, 11, 15],
        same=[0.1] * 6,
        few=[1, 2, None, None, None, None],
        none=[None] * 6,
    )
    for tool in ("ordinary_least_squares", "geographically_weighted_regression"):
        with pytest.raises(ToolError, match=message):
            tools[tool](layer, context=context, **settings)


# --- local regression


def slow_gwr(
    xy: np.ndarray, x: np.ndarray, y: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve each place on its own with weighted rows."""
    slopes, predicted, trace = [], [], 0.0
    a = np.column_stack([np.ones(len(x)), x])
    for i in range(len(xy)):
        away = np.linalg.norm(xy - xy[i], axis=1)
        reach = sorted(away)[count - 1]
        root = np.where(away < reach, 1 - (away / reach) ** 2, 0)
        solver = np.linalg.pinv(a * root[:, None]) * root
        slopes.append(solver @ y)
        predicted.append(a[i] @ slopes[-1])
        trace += float((a[i] @ solver)[i])
    return np.array(slopes), np.array(predicted), trace


@pytest.fixture
def places() -> tuple[np.ndarray, ...]:
    """The effect of a field grows from the west to the east."""
    rng = np.random.default_rng(7)
    xy = rng.uniform(0, 1000, (60, 2)).round(2)
    x = rng.normal(0, 10, 60)
    y = 20 + xy[:, 0] / 500 * x + rng.normal(size=60)
    return xy, x, y


def test_local_regression(
    make: Callable[..., Vector],
    context: RunContext,
    workspace: Workspace,
    places: tuple[np.ndarray, ...],
) -> None:
    xy, x, y = places
    layer = make(xy, y=y, x=x)
    found = tools.geographically_weighted_regression(
        layer, field="y", fields="x", neighbours=20, context=context
    )
    slopes, predicted, trace = slow_gwr(xy, x[:, None], y, 20)
    columns = "coef_intercept, coef_x, predicted, residual, local_r2"
    rows = np.array(read_rows(workspace, found["result"], columns), float)
    np.testing.assert_allclose(rows[:, :2], slopes, rtol=1e-6)
    np.testing.assert_allclose(rows[:, 2], predicted)
    np.testing.assert_allclose(rows[:, 3], y - predicted, atol=1e-6)
    assert (rows[:, 4] <= 1).all()
    values = found["report"].values
    assert values["Effective number of parameters"] == pytest.approx(trace)
    left = ((y - predicted) ** 2).sum()
    n = 60
    expected = n * math.log(math.tau * left / n) + n * (n + trace) / (n - 2 - trace)
    assert values["AICc"] == pytest.approx(expected)
    assert values["AICc"] < values["AICc of ordinary least squares"] - 3
    # The real effect is 0 in the west and 2 in the east.
    np.testing.assert_allclose(slopes[:, 1], xy[:, 0] / 500, atol=0.5)
    [_, listed] = found["report"].tables[0].rows
    np.testing.assert_allclose(
        listed[1:6], np.percentile(slopes[:, 1], [0, 25, 50, 75, 100])
    )
    line: Any = stats.linregress(x, y)
    assert listed[6] == pytest.approx(line.slope)


def test_best_number_of_neighbours(
    make: Callable[..., Vector], context: RunContext, places: tuple[np.ndarray, ...]
) -> None:
    xy, x, y = places
    layer = make(xy, y=y, x=x)
    settings: dict[str, Any] = {"field": "y", "fields": "x", "context": context}
    values = tools.geographically_weighted_regression(layer, **settings)[
        "report"
    ].values

    def score(count: int) -> float:
        _, predicted, trace = slow_gwr(xy, x[:, None], y, count)
        return sr.aicc(y - predicted, trace) or math.inf

    best = min(score(count) for count in range(6, 61))
    # The search does not try all numbers, but comes close.
    assert values["AICc"] <= best + 3
    assert values["AICc"] == pytest.approx(score(values["Neighbours"]))
    assert "neighbours have the lowest AICc" in log(context)


def test_local_regression_of_the_same_relation_everywhere(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 100, (30, 2))
    x = rng.normal(size=30)
    layer = make(xy, y=5 - 3 * x, x=x)
    found = tools.geographically_weighted_regression(
        layer, field="y", neighbours=99, fields="x", context=context
    )
    columns = "coef_intercept, coef_x, local_r2"
    rows = read_rows(workspace, found["result"], columns)
    assert rows == approx([(5, -3, 1)] * 30)
    assert "All 30 features are used" in log(context)


def test_local_regression_needs_variation(
    make: Callable[..., Vector], context: RunContext
) -> None:
    x = [0] * 10 + [1, 2, 3, 4, 5, 6]
    layer = make(row_of(16), y=np.arange(16.0) ** 2, x=x)
    with pytest.raises(ToolError, match="do not vary enough"):
        tools.geographically_weighted_regression(
            layer, field="y", fields="x", neighbours=5, context=context
        )
    few = make(row_of(4), y=[1, 2, 4, 3], x=[1, 2, 3, 5])
    with pytest.raises(ToolError, match="At least 5 features"):
        tools.geographically_weighted_regression(
            few, field="y", fields="x", context=context
        )


# --- trends


@pytest.mark.parametrize("order", [1, 2, 3, 5])
def test_trend_goes_through_a_polynomial(
    make: Callable[..., Vector], context: RunContext, order: int
) -> None:
    def surface(x: Any, y: Any) -> Any:
        x, y = (x - 500_050) / 50, (y - 5_000_050) / 50
        value = 7 + 2 * x - y
        for power in range(2, order + 1):
            value = value + x**power - 0.5 * x * y ** (power - 1)
        return value

    rng = np.random.default_rng(order)
    xy = rng.uniform((500_000, 5_000_000), (500_100, 5_000_100), (40, 2))
    layer = make(xy, z=surface(*xy.T))
    result = tools.trend_surface(
        layer, field="z", order=order, cell_size=5, margin=20, context=context
    )
    with open_raster(result) as reader:
        grid = reader.grid
    xs, ys = grid.centres(np.arange(grid.height), np.arange(grid.width))
    np.testing.assert_allclose(
        cells(result), surface(xs[None], ys[:, None]), rtol=1e-5, atol=1e-5
    )
    west, south, east, north = grid.bounds
    assert west <= 499_985 < 500_115 <= east
    assert south <= 4_999_985 < 5_000_115 <= north
    assert "R² = 1.0000" in log(context)


def test_trend_of_scattered_values(
    make: Callable[..., Vector], context: RunContext
) -> None:
    """A plane has the smallest squared differences."""
    rng = np.random.default_rng(4)
    xy = rng.uniform(0, 100, (30, 2))
    z = xy @ (2, -1) + rng.normal(0, 30, 30)
    result = tools.trend_surface(make(xy, z=z), field="z", context=context)
    a = np.column_stack([np.ones(30), xy])
    plane = np.linalg.lstsq(a, z)[0]
    with open_raster(result) as reader:
        found = reader.at(1, xy[:, 0], xy[:, 1], smooth=False)
        centres = [
            np.floor(xy[:, 0] / 10) * 10 + 5,
            np.floor(xy[:, 1] / 10) * 10 + 5,
        ]
    np.testing.assert_allclose(found, plane[0] + np.array(centres).T @ plane[1:])


def test_trend_needs_points(make: Callable[..., Vector], context: RunContext) -> None:
    rng = np.random.default_rng(4)
    layer = make(rng.uniform(0, 100, (6, 2)), z=range(6))
    with pytest.raises(
        ToolError, match="6 points are too few; the order 2 needs at least 7"
    ):
        tools.trend_surface(layer, field="z", order=2, context=context)
    with pytest.raises(ToolError, match="on one line"):
        tools.trend_surface(make(row_of(9), z=range(9)), field="z", context=context)
    # All values the same: a level surface.
    level = tools.trend_surface(
        make(rng.uniform(0, 100, (6, 2)), z=[4.5] * 6), field="z", context=context
    )
    np.testing.assert_allclose(cells(level), 4.5)


# --- components


@pytest.mark.parametrize("same_spread", [True, False])
def test_components_like_another_library(
    make: Callable[..., Vector],
    context: RunContext,
    workspace: Workspace,
    same_spread: bool,
) -> None:
    rng = np.random.default_rng(6)
    x = rng.normal(size=(50, 3)) @ rng.normal(size=(3, 4)) * (1, 1, 1, 50) + 1000
    x = x + rng.normal(size=(50, 4)) / 5
    layer = make(row_of(50), a=x[:, 0], b=x[:, 1], c=x[:, 2], d=x[:, 3])
    found = tools.principal_components_of_fields(
        layer,
        fields="a, b, c, d",
        components=3,
        same_spread=same_spread,
        context=context,
    )
    z = (x - x.mean(axis=0)) / (x.std(axis=0) if same_spread else 1)
    model = PCA().fit(z)
    [shares, weights] = found["report"].tables
    np.testing.assert_allclose(
        [row[2] for row in shares.rows],
        100 * model.explained_variance_ratio_,
        atol=1e-6,
    )
    # There, the variance is that of a sample.
    np.testing.assert_allclose(
        [row[1] for row in shares.rows], model.explained_variance_ * 49 / 50, atol=1e-6
    )
    own = np.array([row[1:] for row in weights.rows]).T
    signs = np.sign((own * model.components_[:3]).sum(axis=1))
    np.testing.assert_allclose(own, model.components_[:3] * signs[:, None], atol=1e-6)
    assert (own[np.arange(3), np.abs(own).argmax(axis=1)] > 0).all()
    stored = read_rows(
        workspace, found["result"], "component_1, component_2, component_3"
    )
    np.testing.assert_allclose(stored, model.transform(z)[:, :3] * signs, atol=1e-6)


def test_components_by_hand(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    """Two fields that go opposite ways are one component."""
    layer = make(row_of(5), up=[1, 2, 3, None, 6], down=[30, 20, 10, 0, -20])
    found = tools.principal_components_of_fields(
        layer, fields="up, down", components=9, context=context
    )
    assert "Only 2 components are possible" in log(context)
    [shares, weights] = found["report"].tables
    assert [row[2] for row in shares.rows] == pytest.approx([100, 0])
    half = math.sqrt(0.5)
    assert abs(weights.rows[0][1]) == pytest.approx(half)
    assert weights.rows[0][1] == pytest.approx(-weights.rows[1][1])
    rows = read_rows(workspace, found["result"], "component_1, component_2")
    assert rows[3] == (None, None)
    spread = np.std([1, 2, 3, 6])
    assert abs(rows[0][0]) == pytest.approx(2 * 2 / spread * half)
    assert all(
        row[1] == pytest.approx(0, abs=1e-9) for row in rows if row[1] is not None
    )
    with pytest.raises(ToolError, match="two fields"):
        tools.principal_components_of_fields(layer, fields="up", context=context)
    with pytest.raises(ToolError, match="are the same"):
        tools.principal_components_of_fields(
            make(row_of(3), a=[1, 2, 3], b=[5, 5, 5]), fields="a, b", context=context
        )
    with pytest.raises(ToolError, match="At least three rows"):
        tools.principal_components_of_fields(
            make(row_of(2), a=[1, 2], b=[5, 6]), fields="a, b", context=context
        )
