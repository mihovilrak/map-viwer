"""Integration: classes and numbers for images, learned from areas."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from learning_data import cells, make_raster, messages, read
from mapviewer import RunContext, ToolError, Vector, catalogue, library, tools
from mapviewer.library import _models as m
from mapviewer.library import model_predictions
from mapviewer.library import supervised_classification as sc
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy.spatial.distance import cdist

pytestmark = pytest.mark.integration
library.load()

NAN = math.nan
X, Y = 500_000, 5_000_000
BY_DISTANCE = (
    "minimum_distance_classification",
    "mahalanobis_classification",
    "spectral_angle_mapper",
)
WITH_MODELS = {
    "support_vector_classification": {},
    "k_nearest_classification": {},
    "neural_network_classification": {"layers": "10", "iterations": 300},
}
TOOLS = [
    *BY_DISTANCE,
    *WITH_MODELS,
    "training_signatures",
    "object_based_classification",
    "regression_from_samples",
]


def box(x: float, y: float, width: float, height: float) -> str:
    """Return WKT; the numbers are counted from the north-west, in cells of 10 m."""
    a, b, c, d = X + 10 * x, Y - 10 * y, X + 10 * (x + width), Y - 10 * (y + height)
    return f"POLYGON(({a} {b}, {c} {b}, {c} {d}, {a} {d}, {a} {b}))"


@pytest.fixture
def layer(workspace: Workspace) -> Callable[..., Vector]:
    """Create a layer from pairs of WKT and class or number."""

    def _make(*rows: tuple[str | None, Any]) -> Vector:
        values = [value for _, value in rows if value is not None]
        kind = "text" if any(isinstance(v, str) for v in values) else "bigint"
        kind = "float8" if any(isinstance(v, float) for v in values) else kind
        listed = sql.SQL(", ").join(
            sql.SQL("({}, {}::{})").format(
                sql.Literal(wkt),
                sql.Literal(value),
                sql.SQL(kind),  # ty: ignore[invalid-argument-type]
            )
            for wkt, value in rows
        )
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_GeomFromText(w, 32633) AS geom, k AS kind FROM"
                " (VALUES {}) AS s(w, k)"
            ).format(listed),
            srid=32633,
            name="areas",
            keep_empty=True,
        )

    return _make


def three_colours() -> tuple[np.ndarray, np.ndarray]:
    """An image with three colours, and which one each cell has."""
    truth = np.zeros((25, 33), int)
    truth[:, 12:] = 1
    truth[18:] = 2
    levels = np.array([[50, 10, 90], [2000, 8000, 5000]])
    noise = np.random.default_rng(1).normal(size=(2, *truth.shape))
    return levels[:, truth] + noise * np.array([1, 100])[:, None, None], truth


def clear_areas(layer: Any, names: tuple[Any, Any, Any] = ("a", "b", "c")) -> Vector:
    return layer(
        (box(0, 0, 10, 10), names[0]),
        (box(14, 0, 10, 10), names[1]),
        (box(3, 20, 20, 4), names[2]),
    )


@pytest.mark.parametrize("tool", TOOLS)
def test_tools_fit_the_catalogue(tool: str) -> None:
    [entry] = [e for e in catalogue() if e.id == tool]
    inputs = tuple(p.type + ("+" if p.many else "") for p in tools[tool].inputs)
    assert (tools[tool].name, inputs) == (entry.name, entry.inputs)
    assert tools[tool].outputs[0].type == entry.output


# --- signatures


def test_signatures(
    layer: Any, tmp_path: Path, workspace: Workspace, context: RunContext
) -> None:
    values = np.array([[[1.0, 3, 10], [5, 7, 10]], [[2, 2, 8], [2, 6, NAN]]])
    image = make_raster(tmp_path, values, "float64", names=["red"])
    areas = layer((box(0, 0, 2, 2), "wood"), (box(2, 0, 1, 2), "field"))
    result = tools.training_signatures(
        [image], areas, class_field="kind", context=context
    )
    rows = read(
        workspace,
        result["result"],
        *("class", "band", "cells", "average", "standard_deviation"),
        *("lowest", "highest"),
    )
    assert rows == [
        ("field", "red", 1, 10, None, 10, 10),
        ("field", "band_2", 1, 8, None, 8, 8),
        ("wood", "red", 4, 4, pytest.approx(math.sqrt(20 / 3)), 1, 7),
        ("wood", "band_2", 4, 3, 2, 2, 6),
    ]
    assert result["separability"].tables[0].rows == [["field", "wood", None]]
    assert "too few cells" in messages(context)


def test_separability_by_hand() -> None:
    """One band: the distance follows from averages and variances."""
    one, other = np.array([[-1.0], [1], [0]]), np.array([[3.0], [5], [4]])
    # The same variance of 1, and 4 between the averages.
    assert sc.separability(one, other) == pytest.approx(2 * (1 - math.exp(-2)))
    wide = other * 3 - 8
    spread = 16 / 8 / 5 + 0.5 * math.log(5 / 3)
    assert sc.separability(one, wide) == pytest.approx(2 * (1 - math.exp(-spread)))
    assert sc.separability(one, one) == pytest.approx(0)
    random = np.random.default_rng(1).normal(size=(50, 2))
    # The unit of a band does not matter.
    assert sc.separability(random[:25], random[25:]) == pytest.approx(
        sc.separability(random[:25] * [1, 1e6], random[25:] * [1, 1e6])
    )
    for bad in (one[:1], np.zeros((5, 1))):
        assert sc.separability(bad, other) is None
    assert (
        sc.separability(np.repeat(one, 2, axis=1), np.repeat(other, 2, axis=1)) is None
    )


def test_the_hardest_pair(layer: Any, tmp_path: Path, context: RunContext) -> None:
    random = np.random.default_rng(1)
    values = random.normal(0, 1, (3, 40)) + np.array([[0], [2], [50]])
    image = make_raster(tmp_path, values)
    areas = layer(*((box(0, i, 40, 1), i + 5) for i in range(3)))
    result = tools.training_signatures(
        [image], areas, class_field="kind", context=context
    )
    report = result["separability"]
    assert report.values == {"Classes": 3, "Hardest pair": "5 and 6"}
    distances = [row[2] for row in report.tables[0].rows]
    assert distances == sorted(distances)
    assert distances[-1] == 2


# --- by distance


def test_minimum_distance(
    layer: Any, tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    random = np.random.default_rng(1)
    image = random.normal(size=(3, 20, 30)) * np.array([1, 10, 100])[:, None, None]
    image[1, 5, 5] = NAN
    raster = make_raster(tmp_path, image, "float64")
    areas = layer(
        (box(0, 0, 4, 4), "x"), (box(10, 5, 5, 5), "y"), (box(20, 1, 9, 2), "z")
    )
    x = np.moveaxis(image, 0, 2).reshape(-1, 3)
    parts = [image[:, 0:4, 0:4], image[:, 5:10, 10:15], image[:, 1:3, 20:29]]
    known = [p.reshape(3, -1).T for p in parts]
    monkeypatch.setattr(model_predictions, "BLOCK", 7)
    for same_spread, limit in ((False, None), (True, None), (False, 90.0), (True, 1.0)):
        scale = np.concatenate(known).std(axis=0) if same_spread else np.ones(3)
        found = cdist(x / scale, np.array([k.mean(axis=0) for k in known]) / scale)
        wanted = found.argmin(axis=1) + 1.0
        if limit is not None:
            wanted[found.min(axis=1) > limit] = NAN
        wanted[np.isnan(x).any(axis=1)] = NAN
        result = tools.minimum_distance_classification(
            [raster],
            areas,
            class_field="kind",
            same_spread=same_spread,
            most_distance=limit,
            context=context,
        )
        np.testing.assert_array_equal(cells(result), wanted.reshape(20, 30))


@pytest.mark.parametrize("spread", ["of all classes", "of each class"])
@pytest.mark.parametrize("leave_out", [0, 0.2])
def test_mahalanobis(
    spread: str, leave_out: float, layer: Any, tmp_path: Path, context: RunContext
) -> None:
    random = np.random.default_rng(1)
    image = random.normal(size=(2, 12, 40))
    image[1] = image[1] * 3 + image[0]
    image[0, :, 20:] = image[0, :, 20:] * 4 + 2
    raster = make_raster(tmp_path, image, "float64")
    areas = layer((box(0, 0, 10, 12), 7), (box(30, 0, 10, 10), 3))
    x = np.moveaxis(image, 0, 2).reshape(-1, 2)
    known = [image[:, :10, 30:].reshape(2, -1).T, image[:, :, :10].reshape(2, -1).T]
    covariances = [np.cov(k.T) for k in known]
    if spread == "of all classes":
        weights = [len(k) - 1 for k in known]
        covariances = [np.average(covariances, axis=0, weights=weights)] * 2
    found = np.column_stack(
        [
            cdist(x, k.mean(axis=0)[None], "mahalanobis", VI=np.linalg.inv(c))[:, 0]
            for k, c in zip(known, covariances, strict=True)
        ]
    )
    wanted = np.array([3.0, 7])[found.argmin(axis=1)]
    if leave_out:
        wanted[found.min(axis=1) ** 2 > -2 * math.log(leave_out)] = NAN
        assert np.isnan(wanted).any()
    result = tools.mahalanobis_classification(
        [raster],
        areas,
        class_field="kind",
        spread=spread,
        leave_out=leave_out,
        context=context,
    )
    np.testing.assert_array_equal(cells(result), wanted.reshape(12, 40))


def test_angles(layer: Any, tmp_path: Path, context: RunContext) -> None:
    """The classes are at 10 and at 80 degrees, whatever the brightness is."""
    degrees = np.array([[10, 80, 44, 46, 20, 61, 10, 0]], float)
    light = np.array([[100, 100, 3, 0.5, 9000, 20, 1, 0]])
    angle = np.radians(degrees)
    image = make_raster(tmp_path, np.stack([np.cos(angle), np.sin(angle)]) * light)
    areas = layer((box(0, 0, 1, 1), "low"), (box(1, 0, 1, 1), "steep"))
    result = tools.spectral_angle_mapper(
        [image], areas, class_field="kind", context=context
    )
    np.testing.assert_array_equal(cells(result), [[1, 2, 1, 2, 1, 2, 1, NAN]])
    result = tools.spectral_angle_mapper(
        [image], areas, class_field="kind", most_degrees=15, context=context
    )
    np.testing.assert_array_equal(cells(result), [[1, 2, NAN, NAN, 1, NAN, 1, NAN]])


@pytest.mark.parametrize("tool", BY_DISTANCE)
def test_clear_colours_by_distance(
    tool: str, layer: Any, tmp_path: Path, context: RunContext
) -> None:
    image, truth = three_colours()
    split = [make_raster(tmp_path, band) for band in image]
    result = tools[tool](
        split, clear_areas(layer, (311, 211, 512)), class_field="kind", context=context
    )
    if tool == "spectral_angle_mapper":
        # The first and last class differ by less than their noise.
        assert np.mean(cells(result) == np.array([311, 211, 512])[truth]) > 0.7
    else:
        np.testing.assert_array_equal(cells(result), np.array([311, 211, 512])[truth])


def test_areas_that_do_not_suit(
    layer: Any, tmp_path: Path, context: RunContext
) -> None:
    image, _ = three_colours()
    raster = make_raster(tmp_path, image)
    same = make_raster(tmp_path, [image[0], image[0]])
    dark = make_raster(tmp_path, image * 0)
    single = make_raster(tmp_path, image[0])
    good, few = (
        clear_areas(layer),
        layer((box(0, 0, 1, 1), "a"), (box(3, 0, 2, 1), "b")),
    )
    alone = layer((box(0, 0, 5, 5), "a"))
    each = {"spread": "of each class"}
    for tool, source, areas, settings, match in (
        ("mahalanobis_classification", raster, few, {}, "too few cells in the areas"),
        ("mahalanobis_classification", raster, few, each, 'areas of "a"'),
        ("mahalanobis_classification", same, good, {}, "exactly the same"),
        ("mahalanobis_classification", dark, good, {}, "does not vary"),
        ("spectral_angle_mapper", single, good, {}, "At least two bands"),
        ("spectral_angle_mapper", dark, good, {}, "are 0 in all bands"),
        ("minimum_distance_classification", raster, alone, {}, 'there is only "a"'),
        ("training_signatures", raster, alone, {}, 'there is only "a"'),
    ):
        with pytest.raises(ToolError, match=match):
            tools[tool](
                [source], areas, class_field="kind", context=context, **settings
            )


# --- with models


@pytest.mark.parametrize("tool", WITH_MODELS)
def test_clear_colours_with_models(
    tool: str, layer: Any, tmp_path: Path, context: RunContext
) -> None:
    image, truth = three_colours()
    image[1, 2, 2] = NAN
    raster = make_raster(tmp_path, image, names=["red", "nir"])
    found = tools[tool](
        [raster],
        clear_areas(layer),
        class_field="kind",
        most_per_class=50,
        seed=1,
        context=context,
        **WITH_MODELS[tool],
    )
    wanted = truth + 1.0
    wanted[2, 2] = NAN
    np.testing.assert_array_equal(cells(found["result"]), wanted)
    model = m.read(found["model"])
    assert model.names == ["red", "nir"]
    assert np.bincount(model.y).tolist() == [50] * 3
    assert model.quality["Accuracy"] == 1
    again = tools.predict_to_raster([raster], found["model"], context=context)
    np.testing.assert_array_equal(cells(again), wanted)


def test_too_many_cells_for_a_model(
    layer: Any, tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    kind = m.KINDS["support_vector_classifier"]
    monkeypatch.setitem(m.KINDS, kind.id, dataclasses.replace(kind, max_rows=100))
    image, _ = three_colours()
    with pytest.raises(ToolError, match="at most 100"):
        tools.support_vector_classification(
            [make_raster(tmp_path, image)],
            clear_areas(layer),
            class_field="kind",
            context=context,
        )


# --- numbers


def test_regression(
    layer: Any, tmp_path: Path, workspace: Workspace, context: RunContext
) -> None:
    """The number is 3 x the band, measured at 60 points."""
    random = np.random.default_rng(1)
    band = random.uniform(0, 10, (20, 30))
    band[7, 7] = NAN
    raster = make_raster(tmp_path, [band, random.normal(size=(20, 30))])
    places = [(int(r), int(c)) for r, c in random.integers(0, 20, (60, 2))]
    samples = layer(
        *(
            (f"POINT({X + 10 * c + 5} {Y - 10 * r - 5})", float(3 * band[r, c]))
            for r, c in places
        ),
        (f"POINT({X + 75} {Y - 75})", 1.0),
        (box(0, 0, 1, 1), None),
    )
    found = tools.regression_from_samples(
        [raster], samples, value_field="kind", trees=60, seed=1, context=context
    )
    result = cells(found["result"])
    assert np.isnan(result[7, 7])
    good = ~np.isnan(result)
    assert np.abs(result[good] - 3 * band[good]).mean() < 1.5
    model = m.read(found["model"])
    assert (model.target, len(model.y)) == ("kind", len(set(places)))
    np.testing.assert_allclose(model.y, 3 * model.x[:, 0], rtol=1e-5)
    again = tools.predict_to_raster([raster], found["model"], context=context)
    np.testing.assert_array_equal(cells(again), result)
    # Never beyond what was measured.
    assert result[good].max() <= model.y.max() + 1e-4


def test_regression_wrong_use(layer: Any, tmp_path: Path, context: RunContext) -> None:
    raster = make_raster(tmp_path, np.ones((3, 3)))
    for samples, match in (
        (layer((box(0, 0, 2, 2), "text")), "does not hold numbers"),
        (layer((box(0, 0, 1, 1), 1.5)), "At least two cells"),
        (layer((box(9, 9, 1, 1), 1.5)), "No cell with data"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.regression_from_samples(
                [raster], samples, value_field="kind", context=context
            )


# --- segments


def fields_and_roofs() -> tuple[np.ndarray, np.ndarray]:
    """Rough roofs on smooth fields, with the same average colour in one band."""
    random = np.random.default_rng(1)
    truth = np.zeros((90, 120), int)
    truth[10:40, 15:45] = truth[50:80, 15:45] = truth[10:40, 75:105] = 1
    noise = random.normal(0, 1, (2, 90, 120))
    image = np.stack([100 + noise[0], 60 + 90 * truth + noise[1] * (2 + 4 * truth)])
    return image, truth


@pytest.mark.parametrize("join", [True, False])
def test_segments(
    join: bool, layer: Any, tmp_path: Path, workspace: Workspace, context: RunContext
) -> None:
    image, truth = fields_and_roofs()
    image[:, :5, :5] = NAN
    raster = make_raster(tmp_path, image)
    areas = layer((box(15, 10, 30, 30), "roof"), (box(48, 0, 24, 90), "field"))
    result = tools.object_based_classification(
        raster,
        areas,
        class_field="kind",
        size=6,
        bands="2",
        join=join,
        seed=1,
        context=context,
    )
    assert isinstance(result, Vector)
    names = ["class", "cells", "area", *([] if join else ["probability"])]
    rows = read(workspace, result, *names)
    assert sum(row[1] for row in rows) == truth.size - 25
    for row in rows:
        assert row[2] == pytest.approx(row[1] * 100)
        assert join or 0.5 < row[3] <= 1
    burnt = tools.burn_features_into_raster(
        make_raster(tmp_path, np.zeros((90, 120))),
        workspace.create_vector(
            sql.SQL(
                "SELECT geom, CASE class WHEN 'roof' THEN 2 ELSE 1 END AS code FROM {}"
            ).format(workspace.relation(result)),
            srid=32633,
        ),
        field="code",
        context=context,
    )
    found = cells(burnt)
    assert (found[:5, :5] == 0).all()
    found[:5, :5] = 1
    assert np.mean(found - 1 == truth) > 0.97
    if join:
        assert {row[0] for row in rows if row[1] > 500} == {"roof", "field"}
        assert len(rows) < 12
    else:
        assert len(rows) > 50


def test_bands_of_segments(
    layer: Any, tmp_path: Path, workspace: Workspace, context: RunContext
) -> None:
    """Without the band that shows them, the roofs are not found."""
    image, truth = fields_and_roofs()
    raster = make_raster(tmp_path, image)
    areas = layer((box(15, 10, 30, 30), "roof"), (box(48, 0, 24, 90), "field"))
    shares = {}
    for bands in ("1", "2"):
        result = tools.object_based_classification(
            raster,
            areas,
            class_field="kind",
            size=10,
            smoothness=30,
            bands=bands,
            seed=1,
            context=context,
        )
        rows = read(workspace, result, "class", "cells")
        shares[bands] = sum(n for name, n in rows if name == "roof") / truth.size
    assert shares["2"] == pytest.approx(truth.mean(), abs=0.03)
    assert abs(shares["1"] - truth.mean()) > 0.05


def test_segments_of_known_classes() -> None:
    """Half of a segment is enough, and less is not."""
    labels = np.array([[1, 1, 2, 2, 3, 3, 0]])
    truth = np.array([[1, 0, 2, 2, 1, 2, 1]])
    assert sc._class_of_segments(labels, 3, truth, 2).tolist() == [0, 1, 0]
    truth = np.array([[0, 0, 0, 0, 1, 0, 1]])
    assert sc._class_of_segments(labels, 3, truth, 2).tolist() == [-1, -1, 0]


def test_segments_described_by_hand() -> None:
    labels = np.array([[1, 1, 2, 0]])
    mean, spread = sc._describe(labels, 2, np.array([[1.0, 3, 7, NAN]]))
    assert mean.tolist() == [2, 7]
    assert spread.tolist() == [pytest.approx(1), 0]


def test_segments_wrong_use(layer: Any, tmp_path: Path, context: RunContext) -> None:
    image, _ = fields_and_roofs()
    raster = make_raster(tmp_path, image)
    small = layer((box(15, 10, 1, 1), "roof"), (box(48, 0, 24, 90), "field"))
    good = layer((box(15, 10, 30, 30), "roof"), (box(48, 0, 24, 90), "field"))
    empty = make_raster(tmp_path, np.full((30, 30), NAN))
    for source, areas, match in (
        (raster, small, "at least two classes are needed"),
        (empty, good, "no cells with data|no data"),
        (raster, layer((box(0, 0, 9, 9), None)), "is empty in all rows"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.object_based_classification(
                source, areas, class_field="kind", size=10, context=context
            )
