"""Integration: classes, components and changes from the bands of images."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from learning_data import cells, make_raster, messages, read
from mapviewer import Raster, RunContext, ToolError, Vector, catalogue, library, tools
from mapviewer.library import _models as m
from mapviewer.library import image_classification as ic
from mapviewer.library import model_predictions
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy.stats import multivariate_normal

pytestmark = pytest.mark.integration
library.load()

NAN = math.nan
X, Y = 500_000, 5_000_000


def box(x: float, y: float, width: float, height: float) -> str:
    """Return WKT; the numbers are counted from the north-west, in cells of 10 m."""
    a, b, c, d = X + 10 * x, Y - 10 * y, X + 10 * (x + width), Y - 10 * (y + height)
    return f"POLYGON(({a} {b}, {c} {b}, {c} {d}, {a} {d}, {a} {b}))"


@pytest.fixture
def layer(workspace: Workspace) -> Callable[..., Vector]:
    """Create a layer from pairs of WKT and class."""

    def _make(*rows: tuple[str | None, Any]) -> Vector:
        text = any(isinstance(value, str) for _, value in rows)
        kind = sql.SQL("text" if text else "bigint")
        listed = sql.SQL(", ").join(
            sql.SQL("({}, {}::{})").format(sql.Literal(wkt), sql.Literal(value), kind)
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


ENTRIES = [
    e
    for e in catalogue()
    if e.id
    in (
        "principal_components",
        "unsupervised_classification",
        "maximum_likelihood_classification",
        "random_forest_classification",
        "change_detection_difference",
    )
]


def test_tools_fit_the_catalogue() -> None:
    assert len(ENTRIES) == 5
    for entry in ENTRIES:
        tool = tools[entry.id]
        inputs = tuple(p.type + ("+" if p.many else "") for p in tool.inputs)
        assert (tool.name, inputs) == (entry.name, entry.inputs)
        assert tool.outputs[0].type == entry.output == "raster"
        assert all(p.help for p in (*tool.inputs, *tool.params))


# --- principal components


def test_components_by_hand(tmp_path: Path, context: RunContext) -> None:
    """Two bands on a line with a slope of 3/4 have a single component."""
    along = np.array([[-10.0, -5, 0], [5, 10, NAN]])
    raster = make_raster(tmp_path, [100 + 0.8 * along, 50 + 0.6 * along])
    result = tools.principal_components(raster, components=5, context=context)
    found = cells(result)
    np.testing.assert_allclose(found[0], along, atol=1e-4)
    np.testing.assert_allclose(found[1][~np.isnan(along)], 0, atol=1e-4)
    text = messages(context)
    assert "Component 1: 100.00% of the variation; 0.8 x band_1, 0.6 x band_2" in text
    assert "only 2 bands" in text
    with rasterio.open(result.path) as file:
        assert file.descriptions == ("component 1", "component 2")


@pytest.mark.parametrize("same_spread", [False, True])
def test_components_compared_with_numpy(
    same_spread: bool,
    tmp_path: Path,
    context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    random = np.random.default_rng(1)
    image = np.einsum(
        "ij,jkl->ikl", random.normal(size=(4, 4)), random.normal(size=(4, 23, 31))
    )
    image *= np.array([1, 10, 100, 0.1])[:, None, None]
    image += np.array([5000, 0, 10, 1])[:, None, None]
    image[2, 4, 5] = NAN
    raster = make_raster(tmp_path, image, "float64")
    monkeypatch.setattr(ic.Stack, "size", 10)
    found = cells(
        tools.principal_components(
            raster, components=4, same_spread=same_spread, context=context
        )
    )
    good = ~np.isnan(image).any(axis=0)
    assert np.isnan(found[:, ~good]).all()
    x = image[:, good].T
    x = (x - x.mean(axis=0)) / (x.std(axis=0) if same_spread else 1)
    _, sizes, axes = np.linalg.svd(x, full_matrices=False)
    for i in range(4):
        axis = axes[i] * np.sign(axes[i][np.abs(axes[i]).argmax()])
        np.testing.assert_allclose(found[i][good], x @ axis, atol=1e-3)
        assert found[i][good].std() == pytest.approx(
            sizes[i] / math.sqrt(len(x)), rel=1e-4
        )


def test_components_of_odd_images(tmp_path: Path, context: RunContext) -> None:
    flat = make_raster(tmp_path, [np.full((3, 3), 0.1), np.arange(9).reshape(3, 3)])
    for same_spread in (False, True):
        found = cells(
            tools.principal_components(
                flat, components=2, same_spread=same_spread, context=context
            )
        )
        assert np.isfinite(found).all()
        np.testing.assert_allclose(found[1], 0, atol=1e-6)
        assert found[0][0, 0] < 0 < found[0][2, 2]
    whole = make_raster(
        tmp_path, [[[0, 255], [1, 9]], [[7, 7], [0, 255]]], "uint8", nodata=7
    )
    np.testing.assert_allclose(
        cells(tools.principal_components(whole, components=1, context=context)),
        [[NAN, NAN], [np.hypot(8, 255) / -2, np.hypot(8, 255) / 2]],
        rtol=1e-6,
    )
    for values, match in (
        (np.full((2, 2, 2), 5), "All cells are the same"),
        (np.full((2, 2, 2), NAN), "no cells with data"),
        ([[[1, NAN]], [[2, 3]]], "At least two cells"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.principal_components(make_raster(tmp_path, values), context=context)


# --- classes without examples


def three_colours() -> tuple[np.ndarray, np.ndarray]:
    """An image with three colours, and which one each cell has."""
    truth = np.zeros((25, 33), int)
    truth[:, 12:] = 1
    truth[18:] = 2
    levels = np.array([[50, 10, 90], [2000, 8000, 5000]])
    random = np.random.default_rng(1)
    noise = random.normal(size=(2, *truth.shape)) * np.array([1, 100])[:, None, None]
    return levels[:, truth] + noise, truth


@pytest.mark.parametrize(
    ("tool", "count"),
    [("unsupervised_classification", "classes"), ("cluster_large_rasters", "clusters")],
)
@pytest.mark.parametrize("same_spread", [True, False])
def test_colours_are_found(
    tool: str, count: str, same_spread: bool, tmp_path: Path, context: RunContext
) -> None:
    image, truth = three_colours()
    image[0, 3, 3] = NAN
    raster = make_raster(tmp_path, image)
    settings: dict[str, Any] = {count: 3, "seed": 1, "same_spread": same_spread}
    result = tools[tool](raster, context=context, **settings)
    # From low to high in the first band: 10, 50 and 90.
    wanted = np.array([2.0, 1, 3])[truth]
    wanted[3, 3] = NAN
    np.testing.assert_array_equal(cells(result), wanted)
    text = messages(context)
    assert "Class 1: band_1 10" in text or "Class 1: band_1 9.9" in text
    with rasterio.open(result.path) as file:
        assert (file.dtypes[0], file.nodata) == ("uint8", 0)
        assert len({file.colormap(1)[i] for i in (1, 2, 3)}) == 3


@pytest.mark.parametrize(
    "tool", ["unsupervised_classification", "cluster_large_rasters"]
)
def test_bands_with_large_numbers(
    tool: str, tmp_path: Path, context: RunContext
) -> None:
    """The second band is noise with large numbers; without scaling it decides."""
    random = np.random.default_rng(1)
    truth = random.integers(0, 2, (30, 30))
    raster = make_raster(
        tmp_path,
        [truth + random.normal(0, 0.01, (30, 30)), random.normal(0, 1000, (30, 30))],
    )
    name = "classes" if tool.startswith("uns") else "clusters"
    shares = []
    for same_spread in (True, False):
        found = cells(
            tools[tool](
                raster, same_spread=same_spread, seed=1, context=context, **{name: 2}
            )
        )
        shares.append(abs(np.mean(found == truth + 1) - 0.5))
    assert shares[0] > 0.45 > 0.1 > shares[1]


@pytest.mark.parametrize(
    "tool", ["unsupervised_classification", "cluster_large_rasters"]
)
def test_classes_of_odd_images(
    tool: str, tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    raster = make_raster(tmp_path, [[1, 1, 7, 9, 0]], "uint8", nodata=0)
    name = "classes" if tool.startswith("uns") else "clusters"
    found = tools[tool](raster, context=context, **{name: 3})
    np.testing.assert_array_equal(cells(found), [[1, 1, 2, 3, NAN]])
    with pytest.raises(ToolError, match="only 3 different cells"):
        tools[tool](raster, context=context, **{name: 4})
    empty = make_raster(tmp_path, [[NAN]])
    with pytest.raises(ToolError, match="no cells with data"):
        tools[tool](empty, context=context)
    # From a random part of the cells, and in blocks.
    image, truth = three_colours()
    monkeypatch.setattr(ic, "_SAMPLE", 60)
    monkeypatch.setattr(ic.Stack, "size", 10)
    found = tools[tool](
        make_raster(tmp_path, image), seed=3, context=context, **{name: 3}
    )
    np.testing.assert_array_equal(cells(found), np.array([2, 1, 3])[truth])


def test_all_cells_move_the_centres(tmp_path: Path, context: RunContext) -> None:
    """The centres come close to the average of their cells, and move in each pass."""
    random = np.random.default_rng(1)
    values = np.concatenate([random.normal(0, 1, 50_000), random.normal(3, 1, 50_000)])
    raster = make_raster(tmp_path, random.permutation(values).reshape(250, 400))
    found = []
    for passes in (1, 6):
        tools.cluster_large_rasters(
            raster,
            clusters=2,
            passes=passes,
            same_spread=False,
            seed=1,
            context=context,
        )
        lines = [x for x in messages(context).splitlines() if x.startswith("Class ")]
        found.append([float(line.split()[-1]) for line in lines[-2:]])
    middle = np.mean(found[1])
    low, high = values[values < middle], values[values >= middle]
    assert found[1] == pytest.approx([low.mean(), high.mean()], abs=0.05)
    assert found[0] != found[1]


def test_a_random_part_of_the_cells(
    tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mapviewer.library._raster import open_raster

    values = np.arange(2000.0).reshape(40, 50)
    raster = make_raster(tmp_path, values)
    with open_raster(raster) as reader:
        stack = ic.Stack(reader, context)
        assert stack.sample(5000, 1).ravel().tolist() == list(range(2000))
        for size in (1024, 7):
            monkeypatch.setattr(ic.Stack, "size", size)
            some = stack.sample(300, 1).ravel()
            assert len(set(some.tolist())) == 300
            assert 900 < some.mean() < 1100


# --- maximum likelihood


def gaussian_image(seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Two classes with the same average in one band, but another spread."""
    random = np.random.default_rng(seed)
    truth = np.zeros((20, 40), int)
    truth[:, 20:] = 1
    first = random.multivariate_normal([10, 20], [[4, 3], [3, 4]], truth.shape)
    second = random.multivariate_normal([13, 17], [[1, 0], [0, 9]], truth.shape)
    image = np.where(truth[..., None] == 0, first, second)
    return np.moveaxis(image, 2, 0), truth


@pytest.mark.parametrize("sizes", ["equal", "as in the areas"])
@pytest.mark.parametrize("leave_out", [0, 0.1])
def test_maximum_likelihood(
    sizes: str, leave_out: float, layer: Any, tmp_path: Path, context: RunContext
) -> None:
    """Compared with the densities of SciPy."""
    image, _ = gaussian_image()
    raster = make_raster(tmp_path, image, "float64")
    areas = layer((box(0, 0, 18, 18), "wood"), (box(22, 0, 5, 10), "field"))
    result = tools.maximum_likelihood_classification(
        [raster],
        areas,
        class_field="kind",
        class_sizes=sizes,
        leave_out=leave_out,
        context=context,
    )
    parts = [image[:, 0:10, 22:27].reshape(2, -1), image[:, 0:18, 0:18].reshape(2, -1)]
    x = np.moveaxis(image, 0, 2)
    densities = []
    for part in parts:
        share = 1 if sizes == "equal" else part.shape[1]
        normal = multivariate_normal(part.mean(axis=1), np.cov(part))
        densities.append(share * normal.pdf(x))
    wanted = np.argmax(densities, axis=0) + 1.0
    if leave_out:
        for number, part in enumerate(parts, 1):
            away = x - part.mean(axis=1)
            squares = np.einsum(
                "ijk,kl,ijl->ij", away, np.linalg.inv(np.cov(part)), away
            )
            # With two bands, the limit is -2 ln(0.1).
            wanted[(wanted == number) & (squares > -2 * math.log(leave_out))] = NAN
        assert np.isnan(wanted).any()
    np.testing.assert_array_equal(cells(result), wanted)
    assert "1 = field, 2 = wood" in messages(context)


def test_class_numbers_and_gaps(
    layer: Any, tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    image, truth = three_colours()
    image[0, 0, 0] = NAN
    split = [make_raster(tmp_path, band) for band in image]
    areas = layer(
        (box(0, 0, 10, 10), 311),
        (box(14, 0, 10, 10), 211),
        (box(3, 20, 20, 4), 512),
        (box(0, 0, 1, 1), None),
    )
    wanted = np.array([311.0, 211, 512])[truth]
    wanted[0, 0] = NAN
    monkeypatch.setattr(model_predictions, "BLOCK", 16)
    result = tools.maximum_likelihood_classification(
        split, areas, class_field="kind", context=context
    )
    np.testing.assert_array_equal(cells(result), wanted)
    assert "1 cells without data in some bands" in messages(context)


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16"])
def test_types_of_images(
    dtype: str, layer: Any, tmp_path: Path, context: RunContext
) -> None:
    """Values at the end of the type cause no overflow."""
    top = np.iinfo(dtype).max
    random = np.random.default_rng(1)
    image = np.stack([random.integers(0, 10, (10, 20)) for _ in range(2)])
    image[:, :, 10:] = top - image[:, :, 10:]
    raster = make_raster(tmp_path, image, dtype)
    areas = layer((box(0, 0, 8, 8), "a"), (box(12, 0, 8, 8), "b"))
    truth = np.repeat([[1] * 10 + [2] * 10], 10, axis=0)
    result = tools.maximum_likelihood_classification(
        [raster], areas, class_field="kind", context=context
    )
    np.testing.assert_array_equal(cells(result), truth)
    found = tools.random_forest_classification(
        [raster], areas, class_field="kind", trees=5, seed=1, context=context
    )
    np.testing.assert_array_equal(cells(found["result"]), truth)


def test_areas_that_do_not_suit(
    layer: Any, tmp_path: Path, context: RunContext
) -> None:
    image, _ = three_colours()
    raster = make_raster(tmp_path, image)
    same = make_raster(tmp_path, [image[0], image[0]])
    flat = make_raster(tmp_path, [image[0], np.ones(image[0].shape)])
    good = (box(0, 0, 9, 9), "a")

    def run(raster: Raster, *areas: Any) -> None:
        tools.maximum_likelihood_classification(
            [raster], layer(*areas), class_field="kind", context=context
        )

    for source, areas, match in (
        (raster, [good, (box(14, 0, 2, 1), "b")], '"b" has only 2 cells, but'),
        (raster, [good], 'there is only "a"'),
        (raster, [good, (box(99, 0, 5, 5), "b")], 'there is only "a"'),
        (raster, [good, (None, "b")], 'there is only "a"'),
        (raster, [(box(99, 0, 5, 5), "b")], "No cell with data"),
        (same, [good, (box(14, 0, 9, 9), "b")], "exactly the same"),
        (flat, [good, (box(14, 0, 9, 9), "b")], "does not vary"),
    ):
        with pytest.raises(ToolError, match=match):
            run(source, *areas)
    with pytest.raises(ToolError, match="no field"):
        tools.maximum_likelihood_classification(
            [raster], layer(good), class_field="x", context=context
        )


# --- random forest


def test_random_forest(
    layer: Any, tmp_path: Path, workspace: Workspace, context: RunContext
) -> None:
    """The same result as with the three separate tools."""
    image, truth = three_colours()
    image[1, 2, 2] = NAN
    raster = make_raster(tmp_path, image, names=["red", "nir"])
    areas = layer(
        (box(0, 0, 10, 10), "x"), (box(14, 0, 10, 10), "y"), (box(3, 20, 20, 4), "z")
    )
    found = tools.random_forest_classification(
        [raster], areas, class_field="kind", trees=10, seed=1, context=context
    )
    wanted = truth + 1.0
    wanted[2, 2] = NAN
    np.testing.assert_array_equal(cells(found["result"]), wanted)
    model = m.read(found["model"])
    assert model.names == ["red", "nir"]
    assert model.recipe.settings["trees"] == 10
    assert model.quality["Accuracy"] == 1
    again = tools.predict_to_raster([raster], found["model"], context=context)
    np.testing.assert_array_equal(cells(again), wanted)
    few = tools.random_forest_classification(
        [raster],
        areas,
        class_field="kind",
        trees=5,
        most_per_class=7,
        seed=1,
        context=context,
    )
    assert np.bincount(m.read(few["model"]).y).tolist() == [7, 7, 7]
    with pytest.raises(ToolError, match='there is only "x"'):
        tools.random_forest_classification(
            [raster], layer((box(0, 0, 5, 5), "x")), class_field="kind", context=context
        )


# --- change


def test_change_by_an_amount(tmp_path: Path, context: RunContext) -> None:
    before = make_raster(tmp_path, [[10, 10, 10, 10, 10, 0]], "uint8", nodata=0)
    after = make_raster(tmp_path, [[12, 13, 7, 6, 255, 9]], "uint8")
    settings = {"limit_by": "amount", "limit": 3}
    result = tools.change_detection_difference(
        before, after, context=context, **settings
    )
    # A difference of exactly 3 is no change.
    np.testing.assert_array_equal(cells(result), [[2, 2, 2, 1, 3, NAN]])
    text = messages(context)
    assert "1 = decrease, 2 = no change, 3 = increase" in text
    assert "decrease: 1 cells, no change: 3 cells, increase: 1 cells" in text
    result = tools.change_detection_difference(
        before, after, result="difference", context=context, **settings
    )
    np.testing.assert_array_equal(cells(result), [[0, 0, 0, -4, 245, NAN]])


def test_change_by_deviations(tmp_path: Path, context: RunContext) -> None:
    """The later image is 100 brighter; only two cells really changed."""
    random = np.random.default_rng(1)
    first = random.normal(0, 50, (2, 40, 60))
    difference = 100 + random.normal(0, 1, (40, 60))
    difference[5, 5], difference[6, 6] = 130, 70
    second = first.copy()
    second[1] += difference
    before = make_raster(tmp_path, first, "float64")
    after = make_raster(tmp_path, second, "float64")
    result = cells(
        tools.change_detection_difference(
            before, after, band=2, limit=8, context=context
        )
    )
    assert (result[5, 5], result[6, 6]) == (3, 1)
    assert (result == 2).sum() == 40 * 60 - 2
    limit = 0.5
    result = cells(
        tools.change_detection_difference(
            before, after, band=2, limit=limit, context=context
        )
    )
    away = (difference - difference.mean()) / difference.std()
    np.testing.assert_array_equal(
        result, 2 + (away > limit).astype(int) - (away < -limit)
    )
    # Nothing changed at all in the first band.
    same = tools.change_detection_difference(before, after, context=context)
    np.testing.assert_array_equal(cells(same), 2)


def test_change_with_other_cells(tmp_path: Path, context: RunContext) -> None:
    before = make_raster(tmp_path, np.zeros((4, 4)))
    after = make_raster(tmp_path, [[1, 2]], size=20)
    found = {}
    for resampling in ("nearest", "bilinear"):
        found[resampling] = cells(
            tools.change_detection_difference(
                before,
                after,
                limit_by="amount",
                limit=0,
                result="difference",
                resampling=resampling,
                context=context,
            )
        )
    np.testing.assert_array_equal(found["nearest"][0], [1, 1, 2, 2])
    assert np.isnan(found["nearest"][2:]).all()
    assert 1 < found["bilinear"][0, 1] < 2
    outside = make_raster(tmp_path, np.zeros((4, 4)), corner=(X + 5000, Y))
    with pytest.raises(ToolError, match="no cells with data in common"):
        tools.change_detection_difference(before, outside, context=context)
    with pytest.raises(ToolError, match="there is no band 2"):
        tools.change_detection_difference(before, after, band=2, context=context)


# --- anomalies


def test_anomalies_on_the_sea(
    tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both boats have ordinary values in each band, but not together."""
    random = np.random.default_rng(1)
    waves = random.normal(0, 1, (50, 70))
    image = np.stack([100 + 10 * waves, 5 + waves + random.normal(0, 0.1, (50, 70))])
    image[:, 10, 20] = 115, 3.5
    image[:, 40, 60] = 85, 6.5
    image[0, 0, 0] = NAN
    raster = make_raster(tmp_path, image, "float64")
    monkeypatch.setattr(ic.Stack, "size", 16)
    result = cells(
        tools.detect_raster_anomalies(raster, chance=1e-6, seed=1, context=context)
    )
    assert np.argwhere(result == 1).tolist() == [[10, 20], [40, 60]]
    assert np.isnan(result[0, 0])
    assert "2 cells are unusual" in messages(context)
    distance = cells(
        tools.detect_raster_anomalies(
            raster, result="distance", seed=1, context=context
        )
    )
    good = ~np.isnan(distance)
    ordinary = good & (result == 0)
    x = image[:, ordinary].T
    away = image[:, good].T - x.mean(axis=0)
    wanted = np.sqrt(np.einsum("ij,jk,ik->i", away, np.linalg.inv(np.cov(x.T)), away))
    np.testing.assert_allclose(distance[good], wanted, rtol=0.1, atol=0.05)
    # About a tenth of ordinary cells are beyond the limit for a tenth.
    marked = cells(
        tools.detect_raster_anomalies(raster, chance=0.1, seed=1, context=context)
    )
    assert np.nanmean(marked) == pytest.approx(0.1, abs=0.03)


def test_backgrounds_that_cannot_be_described(
    tmp_path: Path, context: RunContext
) -> None:
    values = np.random.default_rng(1).normal(size=(10, 10))
    for image, match in (
        ([values, np.ones((10, 10))], "the same everywhere"),
        ([values, values * 2], "exactly the same"),
        (np.where(np.arange(100).reshape(10, 10) < 95, 0.0, values), "most cells are"),
        (np.ones((2, 1, 3)), "3 cells with data are too few"),
        (np.full((2, 2, 2), NAN), "no cells with data"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.detect_raster_anomalies(make_raster(tmp_path, image), context=context)


# --- similar places


def test_similar_places(
    layer: Any, tmp_path: Path, workspace: Workspace, context: RunContext
) -> None:
    """Squares of 4 by 4 cells: two are like the first one, one is like the second."""
    random = np.random.default_rng(1)
    image = random.normal(0, 0.1, (12, 18))
    image[0:4, 0:4] += 50  # the first example
    image[8:12, 12:16] += 50
    image[4:8, 8:12] += 49
    image[0:4, 8:12] += np.tile([-20, 20], (4, 2))  # rough: the second example
    image[8:12, 0:4] += np.tile([[-20], [20]], (2, 4))
    raster = make_raster(tmp_path, image, "float64")
    examples = layer((box(0, 0, 4, 4), "bright"), (box(8.2, 0.2, 3.6, 3.6), "rough"))
    result = tools.find_similar_places(
        raster, examples, size=4, most=3, context=context
    )
    assert isinstance(result, Vector)
    with workspace.connection() as conn:
        rows = conn.execute(
            sql.SQL(
                "SELECT rank, distance, example, (ST_XMin(geom) - 500000) / 40,"
                " (5000000 - ST_YMax(geom)) / 40, ST_Area(geom) FROM {} ORDER BY rank"
            ).format(workspace.relation(result))
        ).fetchall()
    assert [row[0] for row in rows] == [1, 2, 3]
    places = {(round(x), round(y)): fid for _, _, fid, x, y, _ in rows}
    assert places == {(3, 2): 1, (2, 1): 1, (0, 2): 2}
    assert [row[1] for row in rows] == sorted(row[1] for row in rows)
    assert {row[5] for row in rows} == {1600}
    both = tools.find_similar_places(
        raster, examples, size=4, most=5, skip_examples=False, context=context
    )
    distances = read(workspace, both, "distance")
    assert len(distances) == 5
    assert distances[0] == pytest.approx(0, abs=1e-6)
    whole = tools.find_similar_places(
        raster, examples, size=4, skip_examples=False, context=context
    )
    # 3 rows of 5 squares; the last column is only 2 cells wide.
    assert len(read(workspace, whole, "rank")) == 15


def test_similar_places_with_gaps_and_blocks(
    layer: Any,
    tmp_path: Path,
    workspace: Workspace,
    context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.random.default_rng(1).normal(size=(2, 20, 20))
    image[0, 0:4, 0:3] = NAN  # 4 of 16 cells are left
    image[1, 4:8, 0:2] = NAN  # half of them are left
    raster = make_raster(tmp_path, image, "float64")
    examples = layer(
        (box(10.4, 10.4, 0.2, 0.2), "tiny"), (box(50, 50, 5, 5), "outside")
    )

    def found() -> list[Any]:
        result = tools.find_similar_places(raster, examples, size=4, context=context)
        return read(workspace, result, "rank", "distance", "example")

    whole = found()
    # 25 squares without the one with the example, and the one with too many gaps.
    assert len(whole) == 23
    assert {row[2] for row in whole} == {1}
    assert "1 examples have no cells" in messages(context)
    monkeypatch.setattr(ic.Stack, "size", 8)
    for one, other in zip(whole, found(), strict=True):
        assert one == pytest.approx(other)


def test_no_similar_places(layer: Any, tmp_path: Path, context: RunContext) -> None:
    raster = make_raster(tmp_path, np.zeros((4, 4)))
    for examples, match in (
        (layer((None, "a")), "no areas to look for"),
        (layer((box(50, 50, 1, 1), "a")), "No example lies on cells"),
        (layer((box(0, 0, 4, 4), "a")), "no square with data to compare"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.find_similar_places(raster, examples, context=context)
    empty = make_raster(tmp_path, np.full((4, 4), NAN))
    with pytest.raises(ToolError, match="No example lies"):
        tools.find_similar_places(empty, layer((box(0, 0, 1, 1), "a")), context=context)
