"""Rules that every image tool with a raster as result has to follow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import NAN, Maker, bands, file_context, noise
from mapviewer import Raster, RunContext, ToolError, catalogue, library, tools
from mapviewer.library import _images

library.load()

AMOUNTS: list[tuple[str, dict[str, Any]]] = [
    ("contrast_stretch", {}),
    ("histogram_equalization", {}),
    ("adaptive_histogram_equalization", {"tiles": 3}),
    ("gamma_correction", {}),
    ("brightness_and_contrast", {"brightness": 30, "contrast": 2}),
    ("sharpen", {}),
    ("unsharp_mask", {"sigma": 1}),
    ("invert_image", {}),
    ("white_balance", {}),
    ("decorrelation_stretch", {}),
    ("colour_space_conversion", {}),
    ("colour_space_conversion", {"conversion": "RGB to Lab"}),
    ("colour_space_conversion", {"conversion": "RGB to greyscale"}),
    ("posterize", {}),
    ("box_blur", {}),
    ("gaussian_blur", {"sigma": 0.8}),
    ("median_blur", {"radius": 2}),
    ("median_blur", {"radius": 3}),
    ("bilateral_filter", {"radius": 2}),
    ("non_local_means", {"patch": 1, "search": 2}),
    ("wiener_filter", {}),
    ("lee_speckle_filter", {"radius": 1}),
    ("frost_speckle_filter", {}),
    ("mean_shift_filter", {"radius": 1}),
    ("remove_stripes", {"width": 2}),
    ("remove_stripes", {"direction": "columns"}),
    ("inpaint_gaps", {}),
    ("haze_removal", {"radius": 1}),
    ("morphological_gradient", {}),
    ("top_hat", {"radius": 2}),
    ("black_hat", {"radius": 2, "shape": "circle"}),
    ("canny_edges", {}),
    ("sobel_gradient", {}),
    ("sobel_gradient", {"output": "to the north"}),
    ("scharr_gradient", {"output": "to the east"}),
    ("laplacian", {}),
    ("laplacian", {"smoothing": 1, "neighbours": "8"}),
    ("difference_of_gaussians", {}),
    ("texture_co_occurrence", {"radius": 1}),
    ("texture_co_occurrence", {"measure": "entropy", "levels": 5}),
    ("texture_co_occurrence", {"measure": "correlation", "direction": "north-east"}),
    ("local_binary_pattern", {}),
    ("local_binary_pattern", {"kind": "codes", "radius": 2}),
    ("gabor_filter", {"wavelength": 3}),
    ("fourier_spectrum", {}),
    ("low_pass_filter", {}),
    ("high_pass_filter", {"limit": "medium"}),
    ("k_means_colours", {}),
    ("k_means_colours", {"output": "colours", "same_weight": True}),
]
"""Tools for brightness, that refuse classes, with settings for small images."""

MASKS: list[tuple[str, dict[str, Any]]] = [
    ("erode", {}),
    ("dilate", {"radius": 3, "shape": "circle"}),
    ("open", {"radius": 2}),
    ("close", {"radius": 1, "shape": "cross"}),
    ("fill_mask_holes", {}),
    ("remove_small_objects", {}),
    ("skeletonize", {}),
    ("connected_components", {}),
    ("watershed_segmentation", {}),
]
"""Tools that also work on masks and classes."""

OBJECTS = {"connected_components", "watershed_segmentation"}
"""Tools whose result is empty where the mask is 0."""

FILLING = {"inpaint_gaps", "fill_mask_holes", "fourier_spectrum"}
"""Tools that may put values into empty cells."""

SHAPES = {"skeletonize"}
"""Tools that draw something new inside of an even area."""

ALL = AMOUNTS + MASKS


def _ids(cases: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [f"{id_}{''.join(f'-{v}' for v in p.values())}" for id_, p in cases]


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def attempt(
    id_: str, raster: Raster, params: dict[str, Any], run: RunContext
) -> Raster | str:
    """Run a tool; return the message if it refuses."""
    try:
        return tools[id_](raster, **params, context=run)
    except ToolError as exc:
        return str(exc)


def picture(dtype: str = "uint8", height: int = 23, width: int = 31) -> np.ndarray:
    """Return three bands with shapes, noise and a block of 0."""
    rows, columns = np.mgrid[:height, :width]
    disc = (rows - 9) ** 2 + (columns - 12) ** 2 < 30
    image = noise(3, height, width, high=60) + 40.0 + 120 * disc
    image[:, height * 3 // 4 :, : width // 4] = 0
    return image.astype(dtype)


@pytest.mark.parametrize(("id_", "params"), ALL, ids=_ids(ALL))
def test_empty_cells_have_no_influence(
    make: Maker, run: RunContext, id_: str, params: dict[str, Any]
) -> None:
    image = picture("float32")
    gaps = np.zeros(image.shape[1:], bool)
    gaps[8:11, 10:14] = gaps[0, 0] = gaps[-3:, 5] = gaps[:, -1] = True
    results = []
    for number in (-9999.0, 1e6):
        raster = make(np.where(gaps, number, image), nodata=number)
        results.append(bands(tools[id_](raster, **params, context=run)))
    with_nan = make(np.where(gaps, NAN, image))
    results.append(bands(tools[id_](with_nan, **params, context=run)))
    np.testing.assert_allclose(results[0], results[1], rtol=1e-5)
    np.testing.assert_allclose(results[0], results[2], rtol=1e-5)
    if id_ not in OBJECTS:
        assert np.isfinite(results[0][:, ~gaps]).all()
    if id_ not in FILLING:
        assert np.isnan(results[0][:, gaps]).all()


@pytest.mark.parametrize(("id_", "params"), ALL, ids=_ids(ALL))
def test_blocks_make_no_difference(
    make: Maker,
    run: RunContext,
    monkeypatch: pytest.MonkeyPatch,
    id_: str,
    params: dict[str, Any],
) -> None:
    raster = make(picture(), "uint8")
    whole = bands(tools[id_](raster, **params, context=run))
    monkeypatch.setattr(_images, "BLOCK", 10)
    np.testing.assert_allclose(
        bands(tools[id_](raster, **params, context=run)), whole, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(("id_", "params"), ALL, ids=_ids(ALL))
def test_position_names_and_alpha_are_kept(
    make: Maker, run: RunContext, id_: str, params: dict[str, Any]
) -> None:
    image = picture()
    alpha = np.full(image.shape[1:], 255)
    alpha[2:4, 2:4] = 0
    raster = make(
        [*image, alpha], "uint8", alpha=True, srid=4326, corner=(15, 45), size=0.001
    )
    result = tools[id_](raster, **params, context=run)
    with rasterio.open(raster.path) as old, rasterio.open(result.path) as new:
        assert new.crs == old.crs
        assert new.transform == old.transform
        assert new.shape == old.shape
    cells = bands(result)
    if id_ not in FILLING:
        assert np.isnan(cells[:, 2:4, 2:4]).all()
    if id_ not in OBJECTS:
        assert np.isfinite(cells[:, alpha > 0]).all()
    assert result.name.startswith(raster.name)


@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 9), (9, 1), (2, 2)], ids=lambda s: f"{s[0]}x{s[1]}"
)
@pytest.mark.parametrize(("id_", "params"), ALL, ids=_ids(ALL))
def test_tiny_images(
    make: Maker,
    run: RunContext,
    id_: str,
    params: dict[str, Any],
    shape: tuple[int, int],
) -> None:
    raster = make(noise(3, *shape) + 1, "uint16")
    result = attempt(id_, raster, params, run)
    if isinstance(result, str):
        assert len(result) > 10
    else:
        assert np.isfinite(bands(result)).all()
        assert bands(result).shape[1:] == shape


@pytest.mark.parametrize("dtype", ["uint8", "int16", "float64"])
@pytest.mark.parametrize(("id_", "params"), ALL, ids=_ids(ALL))
def test_constant_images(
    make: Maker, run: RunContext, id_: str, params: dict[str, Any], dtype: str
) -> None:
    raster = make(np.full((3, 12, 14), 80), dtype)
    result = attempt(id_, raster, params, run)
    if isinstance(result, str):
        assert "same value" in result
    elif id_ not in SHAPES:
        # Nothing changes in the image, so nothing may appear in the result.
        assert np.ptp(bands(result), axis=(1, 2)).max() < 1e-9


@pytest.mark.parametrize(("id_", "params"), ALL, ids=_ids(ALL))
def test_images_without_data(
    make: Maker, run: RunContext, id_: str, params: dict[str, Any]
) -> None:
    raster = make(np.full((3, 6, 7), NAN))
    result = attempt(id_, raster, params, run)
    if isinstance(result, str):
        assert "data" in result
    else:
        assert np.isnan(bands(result)).all()


@pytest.mark.parametrize(("id_", "params"), ALL, ids=_ids(ALL))
@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16", "float32"])
def test_extreme_values_never_wrap_around(
    make: Maker, run: RunContext, id_: str, params: dict[str, Any], dtype: str
) -> None:
    """The result of a small type equals the exact one, cut to what it can hold."""
    lowest, highest = (0, 255) if dtype == "float32" else _limits(dtype)
    image = np.where(picture() > 90, highest, 0)
    raster = make(image, dtype)
    result = tools[id_](raster, **params, context=run)
    with rasterio.open(result.path) as file:
        kept = file.dtypes[0] == dtype != "float32"
    cells = bands(result)
    assert np.isfinite(cells).all() or id_ in OBJECTS
    if kept:
        exact = bands(tools[id_](make(image, "float64"), **params, context=run))
        np.testing.assert_allclose(cells, np.rint(exact.clip(lowest, highest)), atol=1)


def _limits(dtype: str) -> tuple[int, int]:
    return int(np.iinfo(dtype).min), int(np.iinfo(dtype).max)


@pytest.mark.parametrize(("id_", "params"), AMOUNTS, ids=_ids(AMOUNTS))
def test_classes_are_refused(
    make: Maker, run: RunContext, id_: str, params: dict[str, Any]
) -> None:
    colours = {1: (255, 0, 0, 255), 2: (0, 255, 0, 255)}
    raster = make([[1, 2]], "uint8", colours=colours)
    with pytest.raises(ToolError, match="holds classes"):
        tools[id_](raster, **params, context=run)


ONE_BAND = [
    case for case in ALL if any(p.name == "band" for p in tools[case[0]].params)
]


@pytest.mark.parametrize(("id_", "params"), ONE_BAND, ids=_ids(ONE_BAND))
def test_the_chosen_band_is_used(
    make: Maker, run: RunContext, id_: str, params: dict[str, Any]
) -> None:
    image = picture()
    alone = tools[id_](make(image[1], "uint8"), **params, context=run)
    chosen = tools[id_](make(image, "uint8"), band=2, **params, context=run)
    np.testing.assert_array_equal(bands(chosen), bands(alone))
    first = tools[id_](make(image, "uint8"), **params, context=run)
    if id_ not in ("fill_mask_holes", "remove_small_objects", *OBJECTS, *SHAPES):
        assert not np.array_equal(bands(first), bands(alone), equal_nan=True)
    with pytest.raises(ToolError, match="no band 4"):
        tools[id_](make(image, "uint8"), band=4, **params, context=run)


def test_scale_factors_are_applied(make: Maker, run: RunContext) -> None:
    """The stored numbers mean other values; the result has the real ones."""
    raster = make([[100, 200, 300]], "int16", scale=0.01)
    np.testing.assert_allclose(
        bands(tools.invert_image(raster, context=run)), [[[3, 2, 1]]]
    )


@pytest.mark.parametrize(
    "entry",
    [e for e in catalogue() if e.category == "Image processing" and e.id in tools],
    ids=lambda e: e.id,
)
def test_tools_fit_the_catalogue(entry: Any) -> None:
    tool = tools[entry.id]
    inputs = tuple(p.type + ("+" if p.many else "") for p in tool.inputs)
    assert (tool.name, inputs) == (entry.name, entry.inputs)
    assert tool.outputs[0].type == entry.output
    assert len(tool.help) > 60
    assert all(param.help for param in tool.params)


def test_cancelled_runs_stop(make: Maker, run: RunContext) -> None:
    raster = make(picture(), "uint8")
    run.cancel()
    with pytest.raises(ToolError, match="Cancelled"):
        tools.sharpen(raster, context=run)
