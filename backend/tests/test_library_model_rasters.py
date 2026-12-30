"""Integration: training pixels, predictions for rasters and image classification."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
import rasterio.warp
from learning_data import cells, make_raster, messages, read, table_of, train
from mapviewer import File, RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library import model_predictions as p
from mapviewer.library import model_samples
from mapviewer.library._classes import class_layout, colour
from mapviewer.postgis import Workspace
from psycopg import sql

pytestmark = pytest.mark.integration
library.load()

NAN = math.nan
X, Y = 500_000, 5_000_000


def shape(kind: str, *corners: tuple[float, float]) -> str:
    """Return WKT; the corners are counted from the north-west, in cells of 10 m."""
    listed = ", ".join(f"{X + 10 * x} {Y - 10 * y}" for x, y in corners)
    return f"{kind}({f'({listed})' if kind == 'POLYGON' else listed})"


def box(x: float, y: float, width: float, height: float) -> str:
    return shape(
        "POLYGON",
        (x, y),
        (x + width, y),
        (x + width, y + height),
        (x, y + height),
        (x, y),
    )


@pytest.fixture
def layer(workspace: Workspace) -> Callable[..., Vector]:
    """Create a layer from pairs of WKT and class."""

    def _make(
        *rows: tuple[str | None, Any], srid: int = 32633, field: str = "kind"
    ) -> Vector:
        text = any(isinstance(value, str) for _, value in rows)
        listed = sql.SQL(", ").join(
            sql.SQL("({}, {}::{})").format(
                sql.Literal(wkt),
                sql.Literal(value),
                sql.SQL("text" if text else "float8"),
            )
            for wkt, value in rows
        )
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_GeomFromText(w, {}) AS geom, k AS {} FROM (VALUES {})"
                " AS s(w, k)"
            ).format(sql.Literal(srid), sql.Identifier(field), listed),
            srid=srid,
            name="areas",
            keep_empty=True,
        )

    return _make


# --- training pixels


def test_training_pixels(
    tmp_path: Path, layer: Any, workspace: Workspace, context: RunContext
) -> None:
    values = np.arange(16).reshape(4, 4)
    raster = make_raster(tmp_path, [values, values * 10], "int16", nodata=5)
    areas = layer(
        (box(0, 0, 2, 2), "forest"),  # cells 0 1 4 5
        (shape("POINT", (3.5, 3.5)), "water"),  # cell 15
        (shape("POINT", (0.5, 0.5)), "city"),  # cell 0 again; the higher id wins
        (box(0, 2, 1, 1), None),
        (None, "nothing"),
        (box(9, 9, 1, 1), "outside"),
    )
    result = tools.extract_training_pixels(
        [raster], areas, label_field="kind", seed=1, context=context
    )
    assert read(workspace, result, "kind", "feature_id", "band_1", "band_2") == [
        ("city", 3, 0, 0),
        ("forest", 1, 1, 10),
        ("forest", 1, 4, 40),
        ("forest", 1, None, 50),  # no data in the first band only
        ("water", 2, 15, 150),
    ]
    assert not isinstance(result, Vector)


def test_names_and_order_of_bands(
    tmp_path: Path, layer: Any, workspace: Workspace, context: RunContext
) -> None:
    """Bands are named by their description, or counted through all rasters."""
    one = make_raster(tmp_path, [[[1.0]], [[2.0]]], names=["red", ""])
    two = make_raster(tmp_path, [[[3.0]], [[4.0]], [[5.0]]], names=["", "red", "fid"])
    result = tools.extract_training_pixels(
        [one, two],
        layer((box(0, 0, 1, 1), 7.5), field="red"),
        label_field="red",
        context=context,
    )
    names = [c.name for c in workspace.columns(result)]
    assert names[1:] == ["feature_id", "red", "band_2", "band_3", "red_2", "fid_2"]
    # The class must not take the name of a band.
    assert names[0] == "red_3"
    assert read(workspace, result, *names) == [(7.5, 1, 1, 2, 3, 4, 5)]


@pytest.mark.parametrize(("touching", "count"), [(False, 1), (True, 9)])
def test_cells_at_the_border(
    touching: bool,
    count: int,
    tmp_path: Path,
    layer: Any,
    workspace: Workspace,
    context: RunContext,
) -> None:
    raster = make_raster(tmp_path, np.ones((5, 5)))
    result = tools.extract_training_pixels(
        [raster],
        layer((box(0.8, 0.8, 1.4, 1.4), 1.0)),
        label_field="kind",
        touching=touching,
        context=context,
    )
    assert len(read(workspace, result, "kind")) == count


def test_most_cells_of_a_class(
    tmp_path: Path,
    layer: Any,
    workspace: Workspace,
    context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chosen at random from the whole area, also if it takes several blocks."""
    raster = make_raster(tmp_path, np.arange(400).reshape(20, 20))
    areas = layer((box(0, 0, 20, 10), "a"), (box(0, 10, 3, 1), "b"))

    def chosen(**settings: Any) -> list[tuple[str, float]]:
        result = tools.extract_training_pixels(
            [raster], areas, label_field="kind", context=context, **settings
        )
        return read(workspace, result, "kind", "band_1")

    whole = chosen()
    assert whole == [("a", v) for v in range(200)] + [("b", v) for v in (200, 201, 202)]
    monkeypatch.setattr(model_samples, "_BLOCK", 7)
    assert chosen() == whole
    some = chosen(most_per_class=20, seed=4)
    assert [k for k, _ in some] == ["a"] * 20 + ["b"] * 3
    numbers = [v for k, v in some if k == "a"]
    assert numbers == sorted(set(numbers))
    assert 60 < np.mean(numbers) < 140
    assert some == chosen(most_per_class=20, seed=4)
    assert some != chosen(most_per_class=20, seed=5)
    assert "23 of 203 cells are used" in messages(context)


def test_training_pixels_in_other_systems(
    tmp_path: Path, layer: Any, workspace: Workspace, context: RunContext
) -> None:
    """The layer is in degrees, and the second raster has larger cells."""
    fine = make_raster(tmp_path, np.arange(16).reshape(4, 4))
    coarse = make_raster(tmp_path, [[1, 2], [3, 4]], size=20)
    xs, ys = rasterio.warp.transform("EPSG:32633", "EPSG:4326", [X + 25.0], [Y - 5.0])
    lon, lat = xs[0], ys[0]
    point = layer((f"POINT({lon} {lat})", "a"), srid=4326)
    result = tools.extract_training_pixels(
        [fine, coarse], point, label_field="kind", context=context
    )
    assert read(workspace, result, "band_1", "band_2") == [(2, 2)]
    assert "has another grid" in messages(context)


def test_no_training_pixels(tmp_path: Path, layer: Any, context: RunContext) -> None:
    raster = make_raster(tmp_path, np.full((2, 2), NAN))
    for areas, match in (
        (layer((box(0, 0, 2, 2), "a")), "No cell with data"),
        (layer((box(5, 5, 2, 2), "a")), "No cell with data"),
        (layer((box(0, 0, 2, 2), None)), "No feature has a shape"),
        (layer((None, "a")), "No feature has a shape"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.extract_training_pixels(
                [raster], areas, label_field="kind", context=context
            )
    with pytest.raises(ToolError, match="no field"):
        tools.extract_training_pixels(
            [raster], layer((None, "a")), label_field="x", context=context
        )


# --- predictions


@pytest.fixture
def double(workspace: Workspace, context: RunContext) -> File:
    """A model for 2 x red - green."""
    red, green = np.random.default_rng(1).uniform(0, 100, (2, 40))
    table = table_of(workspace, green=green, red=red, y=2 * red - green)
    return train(
        "train_ridge_or_lasso_regression",
        table,
        context,
        target_field="y",
        strength=1e-6,
        test_share=0,
    )


def grid_values() -> tuple[np.ndarray, np.ndarray]:
    row, column = np.mgrid[0:30, 0:23]
    return row * 3.0, column * 4.0


def test_predict_numbers(
    double: File, tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    red, green = grid_values()
    red[0, 0], green[1, 1], red[2, 2] = NAN, NAN, 4e35
    raster = make_raster(tmp_path, [red, green], names=["red", "green"])
    wanted = 2 * red - green
    wanted[2, 2] = NAN
    result = tools.predict_to_raster([raster], double, context=context)
    np.testing.assert_allclose(cells(result), wanted, atol=1e-3)
    with rasterio.open(result.path) as file:
        assert file.descriptions == ("y",)
    # Block by block it is the same.
    monkeypatch.setattr(p, "BLOCK", 8)
    monkeypatch.setattr(m, "CHUNK", 5)
    np.testing.assert_array_equal(
        cells(tools.predict_to_raster([raster], double, context=context)),
        cells(result),
    )
    # Two rasters with one band each, in another order.
    parts = [
        make_raster(tmp_path, green, names=["green"]),
        make_raster(tmp_path, red, names=["red"]),
    ]
    np.testing.assert_array_equal(
        cells(tools.predict_to_raster(parts, double, context=context)), cells(result)
    )


def test_bands_that_do_not_fit(
    double: File, tmp_path: Path, context: RunContext
) -> None:
    red, green = grid_values()
    plain = make_raster(tmp_path, [green, red])
    with pytest.raises(
        ToolError, match=r"needs the bands green, red, but .* band_1, band_2"
    ):
        tools.predict_to_raster([plain], double, context=context)
    result = tools.predict_to_raster([plain], double, match_by="order", context=context)
    np.testing.assert_allclose(cells(result), 2 * red - green, atol=1e-3)
    one = make_raster(tmp_path, red)
    with pytest.raises(ToolError, match="needs 2 bands, but there are 1"):
        tools.predict_to_raster([one], double, match_by="order", context=context)


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16", "float64"])
def test_types_of_input(
    dtype: str, double: File, tmp_path: Path, context: RunContext
) -> None:
    red, green = grid_values()
    red[3, 3] = 200
    raster = make_raster(
        tmp_path, [red, green], dtype, nodata=200, names=["red", "green"]
    )
    wanted = 2 * red - green
    wanted[3, 3] = NAN
    np.testing.assert_allclose(
        cells(tools.predict_to_raster([raster], double, context=context)),
        wanted,
        atol=1e-3,
    )


@pytest.mark.parametrize("size", [(1, 1), (1, 9), (9, 1)])
@pytest.mark.parametrize("srid", [4326, 32633])
def test_small_rasters(
    size: tuple[int, int], srid: int, double: File, tmp_path: Path, context: RunContext
) -> None:
    raster = make_raster(
        tmp_path,
        [np.full(size, 3), np.full(size, 1)],
        names=["red", "green"],
        srid=srid,
        corner=(16, 45) if srid == 4326 else (X, Y),
        size=0.001 if srid == 4326 else 10,
    )
    result = tools.predict_to_raster([raster], double, context=context)
    np.testing.assert_allclose(cells(result), np.full(size, 5), atol=1e-4)


def test_empty_raster(double: File, tmp_path: Path, context: RunContext) -> None:
    raster = make_raster(tmp_path, np.full((2, 3, 3), NAN), names=["red", "green"])
    result = tools.predict_to_raster([raster], double, context=context)
    assert np.isnan(cells(result)).all()
    assert "the result is empty" in messages(context)


@pytest.fixture
def landcover(workspace: Workspace) -> Callable[..., Table]:
    """Samples whose class follows from the band: below 10, below 20, or above."""

    def _make(classes: list[Any]) -> Table:
        values = np.arange(30)
        return table_of(workspace, band_1=values, y=[classes[v // 10] for v in values])

    return _make


@pytest.mark.parametrize(
    ("classes", "numbers", "dtype", "nodata"),
    [
        (["voda", "šuma", "grad"], [2, 3, 1], "uint8", 0),
        ([11, 22, 255], [11, 22, 255], "uint8", 0),
        ([0, 1, 2], [0, 1, 2], "uint8", 255),
        ([0, 1, 255], [0, 1, 255], "uint16", 65535),
        ([211, 311, 512], [211, 311, 512], "uint16", 0),
        ([-1, 0, 1], [-1, 0, 1], "int16", -32768),
        ([0.5, 1.5, 2.5], [1, 2, 3], "uint8", 0),
        ([True, False, True], [2, 1, 2], "uint8", 0),
    ],
)
def test_predict_classes(
    classes: list[Any],
    numbers: list[int],
    dtype: str,
    nodata: int,
    landcover: Any,
    tmp_path: Path,
    context: RunContext,
) -> None:
    model = train("train_decision_tree", landcover(classes), context, class_field="y")
    raster = make_raster(tmp_path, [[5, 15, 25], [NAN, 0, 99]])
    result = tools.predict_to_raster([raster], model, context=context)
    a, b, c = numbers
    np.testing.assert_array_equal(cells(result), [[a, b, c], [NAN, a, c]])
    with rasterio.open(result.path) as file:
        assert (file.dtypes[0], file.nodata) == (dtype, nodata)
        if dtype != "int16":
            colours = file.colormap(1)
            assert len({colours[n] for n in set(numbers)}) == len(set(numbers))
    if classes[0] == "voda":
        assert "1 = grad, 2 = voda, 3 = šuma" in messages(context)


def test_layout_of_classes() -> None:
    assert class_layout(["a"] * 300).layout.dtype == "uint16"
    assert class_layout(["a", "b"], [1, 10**12]).values.tolist() == [1, 2]
    assert class_layout(["a", "b"], [-5, 100_000]).layout.dtype == "int32"
    stored = class_layout(["a", "b"], [7, 9])
    np.testing.assert_array_equal(stored.cells(np.array([1, 0, NAN])), [9, 7, NAN])
    colours = {colour(i) for i in range(100)}
    assert len(colours) == 100


def test_categories_and_yes_no_in_bands(
    workspace: Workspace, tmp_path: Path, context: RunContext
) -> None:
    soil, wet = np.array([3, 7, 12] * 6), np.array([True, False] * 9)
    table = table_of(
        workspace, soil=soil, wet=wet, y=np.where((soil == 7) & wet, "x", "o")
    )
    model = train(
        "train_decision_tree",
        table,
        context,
        class_field="y",
        category_fields="soil",
        test_share=0,
    )
    raster = make_raster(
        tmp_path, [[[7, 7, 3, 5]], [[1, 0, 1, 1]]], "uint8", names=["soil", "wet"]
    )
    # 5 is a soil that was not in the samples.
    np.testing.assert_array_equal(
        cells(tools.predict_to_raster([raster], model, context=context)),
        [[2, 1, 1, NAN]],
    )
    odd = make_raster(tmp_path, [[[7.0]], [[0.5]]], names=["soil", "wet"])
    assert np.isnan(cells(tools.predict_to_raster([odd], model, context=context))).all()


def test_models_that_rasters_cannot_use(
    workspace: Workspace, tmp_path: Path, context: RunContext
) -> None:
    raster = make_raster(tmp_path, [[1.0]], names=["f"])
    table = table_of(workspace, f=["clay", "sand"] * 5, y=["a", "b"] * 5)
    category = train("train_decision_tree", table, context, class_field="y")
    texts = train(
        "train_text_classifier", table, context, class_field="y", text_field="f"
    )
    for model, match in (
        (category, r"categories clay, sand .* only have numbers"),
        (texts, r'needs texts in "f"'),
    ):
        with pytest.raises(ToolError, match=match):
            tools.predict_to_raster([raster], model, context=context)
    with pytest.raises(ToolError, match="cannot be used with rasters"):
        tools.area_where_the_model_applies([raster], texts, context=context)


def test_filled_gaps_in_rasters(
    workspace: Workspace, tmp_path: Path, context: RunContext
) -> None:
    """The middle of the samples of b is 1, so a gap there counts as 1."""
    table = table_of(
        workspace, a=[0.0, 1, 0, 1, 0], b=[1.0, 1, 1, 5, 9], y=[1.0, 2, 1, 6, 9]
    )
    model = train(
        "train_ridge_or_lasso_regression",
        table,
        context,
        target_field="y",
        strength=1e-6,
        missing="fill in",
        test_share=0,
    )
    raster = make_raster(tmp_path, [[[1, 1, NAN]], [[4, NAN, NAN]]], names=["a", "b"])
    np.testing.assert_allclose(
        cells(tools.predict_to_raster([raster], model, context=context)),
        [[5, 2, NAN]],
        atol=1e-3,
    )


def test_more_bands_of_a_regression(
    workspace: Workspace, tmp_path: Path, context: RunContext
) -> None:
    table = table_of(workspace, x=np.linspace(0, 6, 25), y=np.linspace(0, 12, 25))
    raster = make_raster(tmp_path, [[3.0, 1.0, NAN]], names=["x"])
    model = train("train_quantile_regression", table, context, target_field="y")
    result = tools.predict_to_raster([raster], model, context=context)
    with rasterio.open(result.path) as file:
        assert file.descriptions == ("y", "low", "high")
    np.testing.assert_allclose(
        cells(result), np.tile([[6, 2, NAN]], (3, 1, 1)), atol=1e-3
    )
    model = train("train_gaussian_process", table, context, target_field="y")
    found = cells(tools.predict_to_raster([raster], model, context=context))
    np.testing.assert_allclose(found[0, 0, :2], [6, 2], atol=0.05)
    assert (found[1, 0, :2] < 0.1).all()


# --- uncertainty


def test_doubt() -> None:
    shares = np.array([[1, 0, 0], [0.5, 0.5, 0], [1 / 3] * 3, [0.6, 0.3, 0.1]])
    np.testing.assert_allclose(
        p.doubt(shares, "chance of being wrong"), [0, 0.5, 2 / 3, 0.4]
    )
    np.testing.assert_allclose(p.doubt(shares, "small lead"), [0, 1, 1, 0.7])
    entropy = p.doubt(shares, "entropy")
    np.testing.assert_allclose(
        entropy,
        [
            0,
            math.log(2) / math.log(3),
            1,
            -sum(v * math.log(v) for v in (0.6, 0.3, 0.1)) / math.log(3),
        ],
    )


def test_uncertainty_of_classes(
    landcover: Any, tmp_path: Path, workspace: Workspace, context: RunContext
) -> None:
    table = landcover(["a", "b", "c"])
    model = train("train_naive_bayes_classifier", table, context, class_field="y")
    raster = make_raster(tmp_path, [[4.5, 9.5, NAN]])
    rows = table_of(workspace, "new", band_1=[4.5, 9.5])
    shares = np.array(
        read(
            workspace,
            tools.predict_class_probabilities(rows, model, context=context),
            "p_a",
            "p_b",
            "p_c",
        )
    )
    for measure in ("chance of being wrong", "small lead", "entropy"):
        found = cells(
            tools.prediction_uncertainty_raster(
                [raster], model, measure=measure, context=context
            )
        )
        np.testing.assert_allclose(found, [[*p.doubt(shares, measure), NAN]], atol=1e-6)
        assert found[0, 1] > found[0, 0]
    vectors = train("train_support_vector_classifier", table, context, class_field="y")
    with pytest.raises(ToolError, match="no probabilities"):
        tools.prediction_uncertainty_raster([raster], vectors, context=context)


def test_uncertainty_of_numbers(
    workspace: Workspace, tmp_path: Path, context: RunContext
) -> None:
    x = np.linspace(0, 10, 60)
    y = x + np.random.default_rng(1).normal(size=60)
    table = table_of(workspace, x=x, y=y)
    raster = make_raster(tmp_path, [[2.0, 5.0, 8.0]], names=["x"])

    def found(tool: str) -> np.ndarray:
        model = train(tool, table, context, target_field="y")
        nonlocal estimator
        estimator = m.load(context, model)[1]
        return cells(
            tools.prediction_uncertainty_raster([raster], model, context=context)
        )[0]

    estimator: Any = None
    points = np.array([[2.0], [5.0], [8.0]])
    forest = found("train_random_forest_regression")
    single = [tree.predict(points) for tree in estimator[-1].estimators_]
    np.testing.assert_allclose(forest, np.std(single, axis=0), rtol=1e-5)
    process = found("train_gaussian_process")
    np.testing.assert_allclose(process, 1, atol=0.35)
    wide = found("train_quantile_regression")
    np.testing.assert_allclose(wide, 2 * 1.645, atol=1)
    with pytest.raises(ToolError, match="does not know how unsure"):
        found("train_ridge_or_lasso_regression")


# --- where the model applies


def test_mean_distance() -> None:
    points = np.array([[0, 0], [3, 4], [0, 0]], float)
    assert p.mean_distance(points) == pytest.approx(10 / 3)
    many = np.random.default_rng(1).normal(size=(450, 3))
    distances = np.linalg.norm(many[:, None] - many[None], axis=2)
    assert p.mean_distance(many) == pytest.approx(distances.sum() / (450 * 449))


def test_area_where_the_model_applies(
    workspace: Workspace, tmp_path: Path, context: RunContext
) -> None:
    """Samples at 0, 1 ... 10: the next one is 1 away, and the mean distance is 4."""
    table = table_of(workspace, x=range(11), y=[0.0, 1] * 5 + [0])
    model = train("train_ridge_or_lasso_regression", table, context, target_field="y")
    raster = make_raster(tmp_path, [[0, 5.5, 11, 11.2, 14, NAN]], names=["x"])
    found = tools.area_where_the_model_applies(
        [raster], model, result="dissimilarity", context=context
    )
    np.testing.assert_allclose(cells(found), [[0, 0.125, 0.25, 0.3, 1, NAN]], atol=1e-6)
    assert "dissimilarity of 0.25" in messages(context)
    found = tools.area_where_the_model_applies([raster], model, context=context)
    np.testing.assert_array_equal(cells(found), [[1, 1, 1, 0, 0, NAN]])


def test_an_outlier_does_not_widen_the_area(
    workspace: Workspace, tmp_path: Path, context: RunContext
) -> None:
    table = table_of(workspace, x=[*range(20), 100], y=[0.0, 1] * 10 + [0])
    model = train("train_ridge_or_lasso_regression", table, context, target_field="y")
    raster = make_raster(tmp_path, [[20, 21, 60, 100]], names=["x"])
    found = tools.area_where_the_model_applies([raster], model, context=context)
    np.testing.assert_array_equal(cells(found), [[1, 0, 0, 1]])


def test_samples_that_cannot_be_compared(
    workspace: Workspace, tmp_path: Path, context: RunContext
) -> None:
    raster = make_raster(tmp_path, [[1.0]], names=["x"])
    for x, match in (([1, 2], "too few samples"), ([3] * 5, "are the same")):
        table = table_of(workspace, x=x, y=[float(i) for i in range(len(x))])
        model = train(
            "train_ridge_or_lasso_regression", table, context, target_field="y"
        )
        with pytest.raises(ToolError, match=match):
            tools.area_where_the_model_applies([raster], model, context=context)


def test_from_pixels_to_a_map(
    tmp_path: Path, layer: Any, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All steps in a row, as a user takes them, with several block sizes."""
    random = np.random.default_rng(1)
    truth = np.zeros((40, 50), int)
    truth[:, 25:] = 1
    truth[30:] = 2
    image = np.stack(
        [
            np.array(level)[truth] + random.normal(0, 1, truth.shape)
            for level in ([10, 50, 90], [80, 20, 50])
        ]
    )
    raster = make_raster(tmp_path, image, names=["B4", "B8"])
    areas = layer(
        (box(2, 2, 10, 10), "crops"),
        (box(30, 2, 10, 10), "forest"),
        (box(5, 32, 20, 5), "water"),
    )
    table = tools.extract_training_pixels(
        [raster], areas, label_field="kind", seed=1, context=context
    )
    model = train("train_random_forest_classifier", table, context, class_field="kind")
    assert m.read(model).names == ["B4", "B8"]
    result = cells(tools.predict_to_raster([raster], model, context=context))
    np.testing.assert_array_equal(result, truth + 1)
    again = dataclasses.replace(raster, name="again")
    monkeypatch.setattr(p, "BLOCK", 16)
    np.testing.assert_array_equal(
        cells(tools.predict_to_raster([again], model, context=context)), result
    )


def test_band_names_are_the_same_everywhere(tmp_path: Path) -> None:
    from mapviewer.library._raster import open_all

    raster = make_raster(tmp_path, np.zeros((3, 2, 2)), names=["a", "a", " "])
    with open_all([raster, raster], RunContext()) as readers:
        assert s.band_names(readers) == ["a", "a_2", "band_3", "a_3", "a_4", "band_6"]
