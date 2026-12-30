"""Integration: components, tasseled cap, unmixing and changes between two dates."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from learning_data import cells, make_raster, messages
from mapviewer import RunContext, ToolError, Vector, catalogue, library, tools
from mapviewer.library import image_transforms as it
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy.linalg import eigh
from scipy.optimize import minimize, nnls

pytestmark = pytest.mark.integration
library.load()

NAN = math.nan
X, Y = 500_000, 5_000_000
TOOLS = (
    *("minimum_noise_fraction", "independent_components", "tasseled_cap"),
    *("spectral_unmixing", "change_vector_analysis", "change_detection_pca"),
)


@pytest.fixture
def layer(workspace: Workspace) -> Callable[..., Vector]:
    """Create points with a material on cells, given as row and column."""

    def _make(*places: tuple[int, int, str]) -> Vector:
        listed = sql.SQL(", ").join(
            sql.SQL("({}, {}, {})").format(
                sql.Literal(X + 10 * column + 5),
                sql.Literal(Y - 10 * row - 5),
                sql.Literal(name),
            )
            for row, column, name in places
        )
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_SetSRID(ST_MakePoint(x, y), 32633) AS geom, k AS kind FROM"
                " (VALUES {}) AS s(x, y, k)"
            ).format(listed),
            srid=32633,
            name="areas",
        )

    return _make


@pytest.fixture
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(it, "block_size", lambda _count: 7)
    monkeypatch.setattr(it.Stack, "size", 7)


@pytest.mark.parametrize("tool", TOOLS)
def test_tools_fit_the_catalogue(tool: str) -> None:
    [entry] = [e for e in catalogue() if e.id == tool]
    inputs = tuple(p.type + ("+" if p.many else "") for p in tools[tool].inputs)
    assert (tools[tool].name, inputs) == (entry.name, entry.inputs)


# --- components


def noisy_bands() -> np.ndarray:
    """Two smooth pictures, mixed into four bands with different noise."""
    row, column = np.mgrid[0:40, 0:50]
    pictures = np.stack([np.sin(row / 9), np.cos(column / 7)])
    mixed = np.tensordot([[5, 1], [2, 4], [1, -3], [4, 4]], pictures, axes=1)
    noise = np.random.default_rng(1).normal(size=mixed.shape)
    return mixed + noise * np.array([0.1, 3, 0.5, 1])[:, None, None] + 100


def test_noise_fraction(
    tmp_path: Path, context: RunContext, small_blocks: None
) -> None:
    """Compared with SciPy's solution of the generalized eigenvalue problem."""
    image = noisy_bands()
    image[2, 11, 13] = NAN
    raster = make_raster(tmp_path, image, "float64")
    found = cells(tools.minimum_noise_fraction(raster, components=4, context=context))
    good = ~np.isnan(image).any(axis=0)
    assert np.isnan(found[:, ~good]).all()
    masked = np.where(good, image, NAN)
    pairs = np.concatenate(
        [
            np.diff(masked, axis=2).reshape(4, -1),
            np.diff(masked, axis=1).reshape(4, -1),
        ],
        axis=1,
    )
    pairs = pairs[:, ~np.isnan(pairs).any(axis=0)]
    noise = pairs @ pairs.T / pairs.shape[1] / 2
    x = image[:, good]
    ratios, axes = eigh(np.cov(x, bias=True), noise)
    x = x - x.mean(axis=1, keepdims=True)
    for i, (ratio, axis) in enumerate(zip(ratios[::-1], axes.T[::-1], strict=True)):
        wanted = axis @ x
        values = found[i][good]
        sign = np.sign(values @ wanted)
        np.testing.assert_allclose(values, sign * wanted, atol=1e-3)
        assert values.var() == pytest.approx(ratio, rel=1e-4)
        assert f"Component {i + 1}: {ratio:.4g} times the noise" in messages(context)


def test_the_first_components_are_the_pictures(
    tmp_path: Path, context: RunContext
) -> None:
    raster = make_raster(tmp_path, noisy_bands(), "float64")
    first = cells(tools.minimum_noise_fraction(raster, components=2, context=context))
    row, column = np.mgrid[0:40, 0:50]
    pictures = np.stack(
        [np.sin(row / 9).ravel(), np.cos(column / 7).ravel(), row.ravel() * 0 + 1]
    )
    for band in first:
        weights = np.linalg.lstsq(pictures.T, band.ravel(), rcond=None)[0]
        rest = band.ravel() - weights @ pictures
        assert rest.var() < 0.05 * band.var()


def test_images_without_noise(tmp_path: Path, context: RunContext) -> None:
    noise = noisy_bands()
    for image, match in (
        ([noise[0], np.ones((40, 50))], "noise cannot be estimated"),
        ([noise[0], noise[0] * 2], "noise cannot be estimated"),
        (np.full((2, 3, 3), NAN), "no cells with data"),
        (np.ones((2, 1, 1)), "no neighbouring cells"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.minimum_noise_fraction(
                make_raster(tmp_path, image, "float64"), context=context
            )


def test_independent_signals(
    tmp_path: Path, context: RunContext, small_blocks: None
) -> None:
    """A rare bright spot and an even spread, mixed into three bands."""
    random = np.random.default_rng(1)
    even = random.uniform(-1, 1, (40, 60))
    rare = random.exponential(1, (40, 60)) * (random.random((40, 60)) < 0.05)
    other = random.uniform(-1, 1, (40, 60)) ** 3
    signals = np.stack([rare, other, even])
    mixture = np.array([[3, 1, 1], [10, -20, 5], [0.1, 0.1, -0.3]])
    image = np.tensordot(mixture, signals, axes=1) + 7
    image[0, 0, 0] = NAN
    raster = make_raster(tmp_path, image, "float64")
    found = cells(tools.independent_components(raster, seed=1, context=context))
    good = ~np.isnan(image).any(axis=0)
    assert np.isnan(found[:, 0, 0]).all()
    for band, signal in zip(found, signals, strict=True):
        assert abs(np.corrcoef(band[good], np.asarray(signal)[good])[0, 1]) > 0.98
        assert band[good].std() == pytest.approx(1, abs=0.02)
        assert band[good].mean() == pytest.approx(0, abs=0.02)
    fewer = cells(
        tools.independent_components(raster, components=2, seed=1, context=context)
    )
    assert fewer.shape[0] == 2


def test_signals_that_cannot_be_separated(tmp_path: Path, context: RunContext) -> None:
    noise = noisy_bands()
    for image, match in (
        ([noise[0], np.ones((40, 50))], "the same everywhere"),
        ([noise[0], noise[0] * 2], "do not hold so many"),
        ([[[1.0]], [[2.0]]], "the same everywhere"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.independent_components(
                make_raster(tmp_path, image, "float64"), context=context
            )


# --- tasseled cap


@pytest.mark.parametrize("satellite", it.TASSELED_CAP)
def test_weights_are_at_right_angles(satellite: str) -> None:
    """The published axes are a rotation, which finds any typing error."""
    weights = np.array(it.TASSELED_CAP[satellite][1])
    np.testing.assert_allclose(weights @ weights.T, np.eye(3), atol=2e-4)


@pytest.mark.parametrize("satellite", it.TASSELED_CAP)
def test_tasseled_cap(satellite: str, tmp_path: Path, context: RunContext) -> None:
    """Each band alone gives its weights; bands can be in any order."""
    weights = np.array(it.TASSELED_CAP[satellite][1])
    image = np.zeros((6, 1, 8))
    image[range(6), 0, range(6)] = 10_000
    image[:, 0, 6] = 5000
    image[2, 0, 7] = NAN
    raster = make_raster(tmp_path, image[::-1])
    result = tools.tasseled_cap(
        raster,
        satellite=satellite,
        blue=6,
        green=5,
        red=4,
        near_infrared=3,
        shortwave_infrared=2,
        second_shortwave_infrared=1,
        scale=10_000,
        context=context,
    )
    found = cells(result)[:, 0]
    np.testing.assert_allclose(found[:, :6], weights, atol=1e-6)
    np.testing.assert_allclose(found[:, 6], weights.sum(axis=1) / 2, atol=1e-6)
    assert np.isnan(found[:, 7]).all()
    with rasterio.open(result.path) as file:
        assert file.descriptions == ("brightness", "greenness", "wetness")
    with pytest.raises(ToolError, match="a different band"):
        tools.tasseled_cap(
            raster,
            blue=1,
            green=2,
            red=3,
            near_infrared=4,
            shortwave_infrared=5,
            second_shortwave_infrared=5,
            context=context,
        )


# --- unmixing


@pytest.mark.parametrize("full", [True, False])
def test_shares_are_the_best_ones(full: bool) -> None:
    """Compared with SciPy, on cells that are far from any mixture too."""
    random = np.random.default_rng(1)
    spectra = random.uniform(0, 100, (4, 6))
    values = random.uniform(-20, 150, (40, 6))
    found = it.unmixer(spectra, full)(values)
    for cell, line in zip(values, found, strict=True):
        shares = line[:4]
        assert (shares >= 0).all()
        if full:
            assert shares.sum() == pytest.approx(1)
            wanted = minimize(
                lambda a, c=cell: ((c - a @ spectra) ** 2).sum() / 1e4,
                np.full(4, 0.25),
                bounds=[(0, 1)] * 4,
                constraints={"type": "eq", "fun": lambda a: a.sum() - 1},
                tol=1e-12,
            ).x
            np.testing.assert_allclose(shares, wanted, atol=2e-3)
        else:
            np.testing.assert_allclose(shares, nnls(spectra.T, cell)[0], atol=1e-8)
        error = math.sqrt(((cell - shares @ spectra) ** 2).mean())
        assert line[4] == pytest.approx(error)


def test_unmixing_an_image(
    layer: Any, tmp_path: Path, context: RunContext, small_blocks: None
) -> None:
    grass, roof, water = np.array([[10.0, 80], [60, 50], [5, 5]])
    image = np.array(
        [
            [grass, roof, water],
            [(grass + roof) / 2, 0.2 * grass + 0.3 * roof + 0.5 * water, [NAN, 1]],
        ]
    )
    split = [make_raster(tmp_path, image[..., i], "float64") for i in (0, 1)]
    areas = layer((0, 0, "grass"), (0, 1, "roof"), (0, 2, "water"))
    result = tools.spectral_unmixing(
        split, areas, material_field="kind", context=context
    )
    with rasterio.open(result.path) as file:
        assert file.descriptions == ("grass", "roof", "water", "error")
    found = np.moveaxis(cells(result), 0, 2)
    wanted = [
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        [[0.5, 0.5, 0, 0], [0.2, 0.3, 0.5, 0], [NAN] * 4],
    ]
    np.testing.assert_allclose(found, wanted, atol=1e-6)
    # Without water, a dark cell is explained by small shares.
    two = layer((0, 0, "grass"), (0, 1, "roof"))
    dark = make_raster(tmp_path, np.stack([[10, 60, 6, 0], [80, 50, 5, 0]])[:, None])
    result = tools.spectral_unmixing(
        [dark], two, material_field="kind", full=False, context=context
    )
    found = np.moveaxis(cells(result), 0, 2)[0]
    np.testing.assert_allclose(
        found, [[1, 0, 0], [0, 1, 0], [0, 0.1, 0], [0, 0, 0]], atol=1e-6
    )


def test_materials_that_cannot_be_told_apart(
    layer: Any, tmp_path: Path, context: RunContext
) -> None:
    values = np.arange(20.0)[None, None]
    line = make_raster(tmp_path, values)
    plane = make_raster(tmp_path, np.stack([values[0], values[0] * 2 + 1]))
    names = "abcdefghi"
    for image, count, settings, match in (
        (line, 3, {}, "3 materials cannot be told apart with 1 bands"),
        (line, 2, {"full": False}, "2 materials cannot be told apart"),
        (plane, 3, {}, "almost the same colour"),
        (plane, 1, {}, 'there is only "a"'),
        (plane, 9, {}, "at most 8 materials"),
    ):
        areas = layer(*((0, 2 * i, names[i]) for i in range(count)))
        with pytest.raises(ToolError, match=match):
            tools.spectral_unmixing(
                [image], areas, material_field="kind", context=context, **settings
            )


# --- change


def test_change_vectors_by_hand(tmp_path: Path, context: RunContext) -> None:
    steps = np.array([[3, 0, -5, 0, -3, 0, NAN, 1], [4, 2, 0, -7, -4, 0, 1, -1]], float)
    first = np.array([[10.0] * 8, [20.0] * 8])
    before = make_raster(tmp_path, first[:, None])
    after = make_raster(tmp_path, (first + steps)[:, None])
    result = tools.change_vector_analysis(before, after, context=context)
    with rasterio.open(result.path) as file:
        assert file.descriptions == ("magnitude", "direction")
    found = cells(result)[:, 0]
    root = math.sqrt(2)
    np.testing.assert_allclose(found[0], [5, 2, 5, 7, 5, 0, NAN, root], rtol=1e-6)
    turn = math.degrees(math.atan2(4, 3))
    np.testing.assert_allclose(
        found[1], [turn, 90, 180, 270, 180 + turn, NAN, NAN, 315], rtol=1e-6
    )
    found = cells(
        tools.change_vector_analysis(before, after, least=5, context=context)
    )[:, 0]
    assert (
        np.isnan(found[1]).tolist() == [False, True, False, False, False] + [True] * 3
    )
    np.testing.assert_allclose(found[0, 1], 2)


def test_bands_of_change_vectors(tmp_path: Path, context: RunContext) -> None:
    before = make_raster(tmp_path, np.zeros((3, 1, 1)))
    after = make_raster(tmp_path, [[[1.0]], [[2.0]], [[2.0]]])
    for bands, magnitude, direction in (
        ("", 3, math.degrees(math.atan2(2, 1))),
        ("3, 1", math.sqrt(5), math.degrees(math.atan2(1, 2))),
    ):
        found = cells(
            tools.change_vector_analysis(before, after, bands=bands, context=context)
        )
        np.testing.assert_allclose(found[:, 0, 0], [magnitude, direction], rtol=1e-6)
    two = make_raster(tmp_path, np.zeros((2, 1, 1)))
    for other, bands, match in (
        (after, "1", "At least two bands"),
        (two, "", "has 2 bands, in0 has 3"),
        (two, "1, 3", "there is no band 3"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.change_vector_analysis(before, other, bands=bands, context=context)


def test_change_on_other_cells(tmp_path: Path, context: RunContext) -> None:
    before = make_raster(tmp_path, np.zeros((2, 2, 4)))
    after = make_raster(tmp_path, [[[1.0, 3]], [[0, 0]]], size=20)
    found = {
        way: cells(
            tools.change_vector_analysis(before, after, resampling=way, context=context)
        )[0]
        for way in ("nearest", "bilinear")
    }
    np.testing.assert_array_equal(found["nearest"], [[1, 1, 3, 3]] * 2)
    assert 1 < found["bilinear"][0, 1] < 2


def test_change_from_components(
    tmp_path: Path, context: RunContext, small_blocks: None
) -> None:
    """The later image is half as bright plus 40; only two cells changed."""
    random = np.random.default_rng(1)
    first = random.uniform(0, 100, (2, 40, 60))
    second = first / 2 + 40 + random.normal(0, 0.5, first.shape)
    second[1, 5, 5] += 30
    second[1, 6, 6] -= 30
    first[1, 0, 0] = NAN
    before = make_raster(tmp_path, first, "float64")
    after = make_raster(tmp_path, second, "float64")
    found = cells(
        tools.change_detection_pca(
            before, after, bands="2", result="classes", limit=10, context=context
        )
    )
    assert np.argwhere(found == 3).tolist() == [[5, 5]]
    assert np.argwhere(found == 1).tolist() == [[6, 6]]
    assert np.isnan(found[0, 0])
    assert (found == 2).sum() == 40 * 60 - 3
    amounts = cells(tools.change_detection_pca(before, after, context=context))
    assert amounts.shape == (2, 40, 60)
    good = ~np.isnan(first[1])
    pair = np.stack([first[1][good], second[1][good]])
    scaled = (pair - pair.mean(axis=1, keepdims=True)) / pair.std(axis=1, keepdims=True)
    # The second principal component of both images, as NumPy finds it.
    axes = np.linalg.svd(scaled, full_matrices=False)[0].T
    wanted = (axes[1] * np.sign(axes[1][1])) @ scaled
    wanted /= wanted.std()
    np.testing.assert_allclose(amounts[1][good], wanted, atol=1e-4)
    assert "Band 1: the correlation of both images is 0.99" in messages(context)


def test_images_that_did_not_change_or_do_not_fit(
    tmp_path: Path, context: RunContext
) -> None:
    values = np.random.default_rng(1).uniform(0, 9, (10, 10))
    before = make_raster(tmp_path, values)
    same = make_raster(tmp_path, values * 3 + 1)
    found = tools.change_detection_pca(before, same, context=context)
    np.testing.assert_array_equal(cells(found), 0)
    assert "did not change at all" in messages(context)
    opposite = make_raster(tmp_path, -values)
    tools.change_detection_pca(before, opposite, context=context)
    assert "is not alike in both images" in messages(context)
    flat = make_raster(tmp_path, np.ones((10, 10)))
    far = make_raster(tmp_path, values, corner=(X + 90_000, Y))
    for other, match in (
        (flat, "the same everywhere in one"),
        (far, "no cells with data in common"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.change_detection_pca(before, other, context=context)
