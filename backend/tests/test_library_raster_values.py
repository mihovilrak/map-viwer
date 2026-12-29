"""Raster tools compared with calculations that are written out again here."""

from __future__ import annotations

import colorsys
import contextlib
import itertools
import math
import subprocess
import zipfile
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rasterio
from mapviewer import File, RunContext, ToolError, Vector, library, tools
from mapviewer.library import _raster
from mapviewer.postgis import Workspace
from rasterio.warp import transform
from scipy import ndimage
from test_library_rasters import Maker, cells, plane, same

from conftest import approx, read_rows, requires_gdal

library.load()
NAN = math.nan
X, Y = 500_000, 5_000_000
MakeVector = Callable[..., Vector]

REDUCE: dict[str, Any] = {
    "mean": np.mean,
    "sum": np.sum,
    "minimum": np.min,
    "maximum": np.max,
    "median": np.median,
    "standard deviation": np.std,
    "range": np.ptp,
    "count": len,
}


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    folder = tmp_path / "run"
    folder.mkdir()
    return RunContext(resources={"workspace": Workspace(cast(Any, None), folder)})


def numbers(*shape: int, seed: int = 1, gaps: float = 0.2) -> np.ndarray:
    """Return random numbers with some gaps."""
    rng = np.random.default_rng(seed)
    values = rng.normal(50, 20, shape).round(2)
    values[rng.random(shape) < gaps] = NAN
    return values


def reduced(values: np.ndarray, statistic: str) -> float:
    """Return a statistic of the values that are not empty."""
    kept = values[~np.isnan(values)]
    if statistic == "count":
        return len(kept)
    return REDUCE[statistic](kept) if len(kept) else NAN


def box(x: float, y: float, width: float, height: float) -> str:
    """Return a rectangle, counted from the upper left corner of the raster."""
    west, north = X + x, Y - y
    east, south = west + width, north - height
    return (
        f"POLYGON(({west} {north}, {east} {north}, {east} {south}, {west} {south},"
        f" {west} {north}))"
    )


# --- several rasters, several cells


@pytest.mark.parametrize("statistic", list(REDUCE))
@pytest.mark.parametrize("skip_empty", [True, False])
def test_cell_statistics(
    make: Maker, run: RunContext, statistic: str, skip_empty: bool
) -> None:
    stack = numbers(3, 6, 7)
    stack[:, 0, 0] = NAN
    expected = np.empty((6, 7))
    for place in np.ndindex(6, 7):
        values = stack[(slice(None), *place)]
        whole = skip_empty or not np.isnan(values).any()
        expected[place] = reduced(values, statistic) if whole else NAN
    result = tools.cell_statistics(
        [make(values, "float64") for values in stack],
        statistic=statistic,
        skip_empty=skip_empty,
        context=run,
    )
    same(result, expected, rtol=1e-9)


@pytest.mark.parametrize("statistic", [k for k in REDUCE if k != "range"])
@pytest.mark.parametrize("factor", [2, 3, 5])
def test_aggregate_cells(
    make: Maker, run: RunContext, statistic: str, factor: int
) -> None:
    """The last cells of a row and column can cover less than the others."""
    values = numbers(7, 11)
    rows, columns = math.ceil(7 / factor), math.ceil(11 / factor)
    expected = np.empty((rows, columns))
    for row, column in np.ndindex(rows, columns):
        part = values[row * factor :, column * factor :][:factor, :factor]
        # Squares without data are empty, also if cells are counted.
        empty = np.isnan(part).all()
        expected[row, column] = NAN if empty else reduced(part, statistic)
    result = tools.aggregate_cells(
        make(values, "float64"), factor=factor, statistic=statistic, context=run
    )
    same(result, expected, rtol=1e-6)


@pytest.mark.parametrize("method", ["average", "mode", "bilinear"])
def test_resample_to_larger_cells(make: Maker, run: RunContext, method: str) -> None:
    values = np.array([[1, 1, 4, 6], [1, 5, 6, 6]])
    raster = make(values, "float64")
    result = cells(
        tools.resample_raster(raster, cell_size=20, method=method, context=run)
    )
    assert result.shape == (1, 2)
    if method == "mode":
        assert result.tolist() == [[1, 6]]
    if method == "average":
        assert result.tolist() == [[2, 5.5]]
    assert values.min() <= result.min() <= result.max() <= values.max()


@pytest.mark.parametrize("method", ["bilinear", "cubic", "cubic_spline", "lanczos"])
def test_resample_keeps_a_plane(make: Maker, run: RunContext, method: str) -> None:
    """Between the centres of the cells, a plane stays a plane."""
    raster = plane(make, 2, 3)
    result = cells(
        tools.resample_raster(raster, cell_size=5, method=method, context=run)
    )
    row, column = np.indices(result.shape)
    expected = 100 + 2 * (column / 2 - 0.25) + 3 * (row / 2 - 0.25)
    inner = (slice(8, -8), slice(8, -8))
    np.testing.assert_allclose(result[inner], expected[inner], atol=0.11)


@pytest.mark.parametrize(
    ("resampling", "expected"),
    [("nearest", [1, 2]), ("bilinear", [1.4, 2]), ("average", [1.4, 2])],
)
def test_stack_bands_with_another_grid(
    make: Maker, run: RunContext, resampling: str, expected: list[float]
) -> None:
    first = make([[7, 8]] * 3, "float64")
    other = make([[1, 2]] * 3, "float64", corner=(X - 4, Y))
    result = tools.stack_bands([first, other], resampling=resampling, context=run)
    same(result, [[7, 8]] * 3)
    same(result, [expected] * 3, band=2, atol=1e-6)


@pytest.mark.parametrize(
    ("resampling", "expected"),
    [
        # The cells from 20 on: 0.6 of a cell and 0.4 of the next one.
        ("bilinear", [14, 24]),
        ("average", [14, 24]),
        ("nearest", [10, 20]),
        # Between four values on a line; there are only three for the first cell.
        ("cubic", [None, 24]),
    ],
)
def test_merge_with_another_grid(
    make: Maker, run: RunContext, resampling: str, expected: list[float | None]
) -> None:
    left = make([[5, 5]] * 5, "float64")
    right = make([[10, 20, 30, 40]] * 5, "float64", corner=(X + 16, Y))
    result = cells(
        tools.merge_rasters([left, right], resampling=resampling, context=run)
    )
    assert result[2, :2] == pytest.approx([5, 5], abs=1e-6)
    for value, wanted in zip(result[2, 2:4], expected, strict=True):
        if wanted is not None:
            assert value == pytest.approx(wanted, abs=1e-6)


# --- values and types


@pytest.mark.parametrize(
    ("type_", "dtype", "low", "high"),
    [
        ("whole numbers, 8 bit (0 to 255)", "uint8", 0, 255),
        ("whole numbers, 16 bit (0 to 65535)", "uint16", 0, 65535),
        ("whole numbers, 16 bit with sign", "int16", -32768, 32767),
        ("whole numbers, 32 bit", "int32", -(2**31), 2**31 - 1),
        ("decimal numbers, 32 bit", "float32", None, None),
        ("decimal numbers, 64 bit", "float64", None, None),
    ],
)
@pytest.mark.parametrize("too_large", ["nearest value that fits", "nodata"])
def test_change_data_type(
    make: Maker,
    run: RunContext,
    type_: str,
    dtype: str,
    low: int | None,
    high: int | None,
    too_large: str,
) -> None:
    values = np.array([[-40_000, -1.4, 0, 1.6, 300, 70_000, 3e9, NAN]])
    result = tools.change_data_type(
        make(values, "float64"), type=type_, too_large=too_large, context=run
    )
    with rasterio.open(result.path) as file:
        assert file.dtypes[0] == dtype
    if low is None or high is None:
        same(result, values, rtol=1e-6)
        return
    whole = np.rint(values)
    expected = np.clip(whole, low, high)
    if too_large == "nodata":
        expected = np.where((whole < low) | (whole > high), NAN, whole)
    same(result, expected)


@pytest.mark.parametrize(
    ("type_", "dtype"),
    [
        ("whole numbers, 16 bit (0 to 65535)", "uint16"),
        ("whole numbers, 16 bit with sign", "int16"),
        ("whole numbers, 32 bit", "int32"),
        ("decimal numbers, 64 bit", "float64"),
    ],
)
def test_rescale_with_limits(
    make: Maker, run: RunContext, type_: str, dtype: str
) -> None:
    raster = make([[0, 10, 15, 30, 99, NAN]])
    result = tools.rescale_raster(
        raster,
        old_minimum=10,
        old_maximum=30,
        new_minimum=100,
        new_maximum=300,
        type=type_,
        context=run,
    )
    # Values outside of the limits get the nearest limit.
    same(result, [[100, 100, 150, 300, 300, NAN]])
    with rasterio.open(result.path) as file:
        assert file.dtypes[0] == dtype


def test_fill_and_smooth(make: Maker, run: RunContext) -> None:
    values = np.tile([1.0, 1, NAN, NAN, NAN, 9, 9], (7, 1))
    raster = make(values)
    rough = cells(tools.fill_nodata(raster, context=run))
    smooth = cells(tools.fill_nodata(raster, smoothing=3, context=run))
    known = ~np.isnan(values)
    np.testing.assert_allclose(rough[known], values[known])
    np.testing.assert_allclose(smooth[known], values[known])
    assert rough[3, 3] == pytest.approx(5, abs=0.5)  # as near to both sides
    steps = [np.abs(np.diff(v[3, 1:6])).max() for v in (rough, smooth)]
    assert steps[1] <= steps[0]


def test_diagonal_patches(make: Maker, run: RunContext) -> None:
    raster = make([[2, 1, 1, 1], [1, 2, 1, 1], [1, 1, 1, 1]], "uint8")
    result = tools.remove_small_patches(raster, size=2, context=run)
    same(result, np.ones((3, 4)))
    result = tools.remove_small_patches(raster, size=2, diagonal=True, context=run)
    same(result, cells(raster))


def test_reclassify_and_compare_every_way(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2, 3, NAN]])
    for comparison, expected in {
        "greater than": [0, 0, 1],
        "greater than or equal to": [0, 1, 1],
        "less than": [1, 0, 0],
        "less than or equal to": [1, 1, 0],
        "equal to": [0, 1, 0],
        "not equal to": [1, 0, 1],
    }.items():
        result = tools.compare_with_value(
            raster, value=2, comparison=comparison, context=run
        )
        same(result, [[*expected, NAN]])


def test_weighted_overlay_rounds_halves_up(make: Maker, run: RunContext) -> None:
    rasters = [make([[1, 2, 9, NAN]]), make([[2, 5, 9, 1]])]
    result = tools.weighted_overlay(rasters, weights="50, 50", context=run)
    same(result, [[2, 4, 9, NAN]])
    result = tools.weighted_overlay(
        rasters, weights="25, 75", round_result=False, context=run
    )
    same(result, [[1.75, 4.25, 9, NAN]])
    for weights in ("50, 40", "100", "50, 25, 25", "150, -50"):
        with pytest.raises(ToolError):
            tools.weighted_overlay(rasters, weights=weights, context=run)


def test_slices(make: Maker, run: RunContext) -> None:
    values = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 100, NAN]])
    result = tools.equal_interval_slice(make(values), classes=4, context=run)
    same(result, [[1] * 9 + [4, NAN]])
    result = cells(tools.quantile_slice(make(values), classes=5, context=run))
    assert np.bincount(result[0, :10].astype(int)).tolist() == [0, 2, 2, 2, 2, 2]
    assert (np.diff(result[0, :10]) >= 0).all()


def test_otsu_splits_two_groups(make: Maker, run: RunContext) -> None:
    """The variance within both groups is as small as possible."""
    rng = np.random.default_rng(2)
    values = np.concatenate([rng.normal(20, 4, 300), rng.normal(60, 9, 100)])
    raster = make(values.reshape(20, 20))
    result = cells(tools.threshold_otsu(raster, context=run)).ravel().astype(bool)
    within = [
        values[values <= t].var() * (values <= t).sum()
        + values[values > t].var() * (values > t).sum()
        for t in np.sort(values)[1:-1]
    ]
    best = np.sort(values)[1:-1][int(np.argmin(within))]
    # Otsu works on a histogram, so a few values near the limit can differ.
    assert np.count_nonzero(result != (values > best)) <= 4


# --- windows


@pytest.mark.parametrize("shape", ["square", "circle"])
@pytest.mark.parametrize("radius", [1, 2, 4])
def test_focal_tools(make: Maker, run: RunContext, shape: str, radius: int) -> None:
    values = numbers(9, 12, gaps=0.15)
    raster = make(values, "float64")
    functions = {
        "focal_mean": np.mean,
        "focal_median": np.median,
        "focal_minimum": np.min,
        "focal_maximum": np.max,
    }
    for name, function in functions.items():
        expected = np.full(values.shape, NAN)
        for row, column in np.argwhere(~np.isnan(values)):
            around = [
                values[r, c]
                for r in range(max(0, row - radius), min(9, row + radius + 1))
                for c in range(max(0, column - radius), min(12, column + radius + 1))
                if shape == "square" or math.hypot(r - row, c - column) <= radius
            ]
            around = [value for value in around if not math.isnan(value)]
            expected[row, column] = function(around)
        result = tools[name](raster, radius=radius, shape=shape, context=run)
        same(result, expected, rtol=1e-6)


def test_gaussian_smoothing(make: Maker, run: RunContext) -> None:
    values = numbers(30, 30, gaps=0)
    result = cells(tools.gaussian_smoothing(make(values), sigma=1.5, context=run))
    expected = ndimage.gaussian_filter(values, 1.5, truncate=6)
    inner = (slice(9, -9), slice(9, -9))
    np.testing.assert_allclose(result[inner], expected[inner], rtol=1e-3)


@pytest.mark.parametrize("diagonal", [True, False])
def test_group_regions(make: Maker, run: RunContext, diagonal: bool) -> None:
    values = np.random.default_rng(5).integers(0, 3, (15, 18))
    result = cells(
        tools.group_regions(make(values, "uint8"), diagonal=diagonal, context=run)
    )
    around = np.ones((3, 3)) if diagonal else None
    count = 0
    for value in (1, 2):
        expected, found = ndimage.label(values == value, around)
        count += found
        # The same groups, whatever their numbers are.
        pairs = set(zip(expected.ravel(), result.ravel(), strict=True))
        pairs = {(a, b) for a, b in pairs if a}
        assert len(pairs) == found
        assert len({b for _, b in pairs}) == found
    assert np.nanmax(result) == count
    assert np.isnan(result[values == 0]).all()


# --- distances


def test_proximity_and_cells(make: Maker, run: RunContext) -> None:
    values = np.zeros((12, 17))
    values[[2, 9, 9], [3, 3, 14]] = 1
    result = tools.proximity(make(values), context=run)
    same(result, ndimage.distance_transform_edt(values == 0) * 10, rtol=1e-6)


# --- terrain


@requires_gdal
def test_hillshade_formula(make: Maker, run: RunContext) -> None:
    """The cosine of the angle between the sun and the slope."""
    raster = plane(make, 4, 3)  # falls to the north-west
    for direction, altitude, factor in itertools.product(
        (0, 315, 100), (0, 20, 60, 90), (1, 2)
    ):
        result = tools.hillshade(
            raster,
            direction=direction,
            altitude=altitude,
            height_factor=factor,
            context=run,
        )
        # The normal of the plane; y is to the north.
        normal = np.array([-0.4 * factor, 0.3 * factor, 1])
        normal /= np.linalg.norm(normal)
        turn, up = math.radians(direction), math.radians(altitude)
        sun = [
            math.sin(turn) * math.cos(up),
            math.cos(turn) * math.cos(up),
            math.sin(up),
        ]
        expected = 1 + 254 * max(0, float(normal @ sun))
        assert cells(result)[10, 10] == pytest.approx(expected, abs=1.1)


@requires_gdal
def test_light_from_several_sides(make: Maker, run: RunContext) -> None:
    """On flat ground, only the height of the light counts."""
    flat = plane(make, 0, 0)
    for altitude in (0, 30, 90):
        result = tools.multidirectional_hillshade(flat, altitude=altitude, context=run)
        expected = 1 + 254 * math.sin(math.radians(altitude))
        assert cells(result)[10, 10] == pytest.approx(expected, abs=1.1)
    # Twice the slope is the same as twice the height factor.
    steep = tools.multidirectional_hillshade(plane(make, 2, 1), context=run)
    factor = tools.multidirectional_hillshade(
        plane(make, 1, 0.5), height_factor=2, context=run
    )
    gentle = tools.multidirectional_hillshade(plane(make, 1, 0.5), context=run)
    same(factor, cells(steep))
    assert cells(gentle)[10, 10] != cells(steep)[10, 10]


@requires_gdal
@pytest.mark.parametrize(
    ("east", "south", "aspect"),
    [(1, 0, 270), (-1, 0, 90), (0, 1, 0), (0, -1, 180), (1, 1, 315), (-1, 1, 45)],
)
def test_aspect_is_downhill(
    make: Maker, run: RunContext, east: float, south: float, aspect: float
) -> None:
    result = tools.aspect(plane(make, east, south), context=run)
    middle = cells(result)[10, 10]
    assert (middle - aspect + 180) % 360 - 180 == pytest.approx(0, abs=0.01)


@requires_gdal
def test_slope_methods(make: Maker, run: RunContext) -> None:
    """Horn weighs the rows 1, 2, 1; Zevenbergen and Thorne use the middle one."""
    values = numbers(5, 5, gaps=0)
    a, b, c, d, _, f, g, h, i = values[1:4, 1:4].ravel()
    horn = math.hypot(
        ((c + 2 * f + i) - (a + 2 * d + g)) / 80,
        ((g + 2 * h + i) - (a + 2 * b + c)) / 80,
    )
    other = math.hypot((f - d) / 20, (h - b) / 20)
    for method, expected in (("Horn", horn), ("ZevenbergenThorne", other)):
        result = tools.slope(
            make(values, "float64"), unit="percent", method=method, context=run
        )
        assert cells(result)[2, 2] == pytest.approx(expected * 100, rel=1e-4)


@requires_gdal
def test_roughness_and_position(make: Maker, run: RunContext) -> None:
    values = numbers(5, 5, gaps=0)
    near = values[1:4, 1:4]
    raster = make(values, "float64")
    rest = np.delete(near.ravel(), 4)
    middle = near[1, 1]
    expected = {
        "roughness": np.ptp(near),
        "topographic_position_index": middle - rest.mean(),
        "terrain_ruggedness_index": math.sqrt(((rest - middle) ** 2).sum()),
    }
    for name, value in expected.items():
        result = cells(tools[name](raster, context=run))
        assert result[2, 2] == pytest.approx(value, rel=1e-4), name


@requires_gdal
def test_colour_steps_and_ramps(make: Maker, run: RunContext) -> None:
    raster = make([[0, 40, 60, 100]])
    result = tools.colour_relief(
        raster, colours="0=#000000; 50=#00ff00; 100=#ffffff", steps=True, context=run
    )
    with rasterio.open(result.path) as file:
        found = {tuple(c) for c in file.read()[:3, 0].T.tolist()}
    assert found <= {(0, 0, 0), (0, 255, 0), (255, 255, 255)}
    result = tools.colour_relief(raster, ramp="grey", context=run)
    with rasterio.open(result.path) as file:
        red, green, blue = file.read()[:3, 0].astype(int)
    assert red.tolist() == green.tolist() == blue.tolist()
    assert np.ptp(red) > 150
    assert (np.diff(red) > 0).all() or (np.diff(red) < 0).all()
    result = tools.colour_relief(raster, ramp="blue to red", context=run)
    with rasterio.open(result.path) as file:
        red, _, blue = file.read()[:3, 0].astype(int)
    assert red[0] < blue[0]
    assert red[-1] > blue[-1]


def test_canopy_below_the_ground(make: Maker, run: RunContext) -> None:
    top, ground = make([[12, 9, NAN]]), make([[10, 10, 10]])
    result = tools.canopy_height_model(top, ground, negative_to_zero=False, context=run)
    same(result, [[2, -1, NAN]])


# --- water


def test_fill_sinks_with_a_rise(make: Maker, run: RunContext) -> None:
    """Every cell gets the lowest edge on the best way out, and a little more."""
    rng = np.random.default_rng(3)
    heights = rng.integers(0, 50, (12, 14)).astype(float)
    expected = np.full(heights.shape, np.inf)
    border = np.ones(heights.shape, bool)
    border[1:-1, 1:-1] = False
    expected[border] = heights[border]
    changed = True
    while changed:
        lowest = ndimage.minimum_filter(expected, size=3, mode="nearest")
        new = np.minimum(expected, np.maximum(heights, lowest))
        changed = (new != expected).any()
        expected = new
    raster = make(heights, "float64")
    same(tools.fill_sinks(raster, context=run), expected)
    risen = cells(tools.fill_sinks(raster, rise=0.001, context=run))
    assert (risen >= expected).all()
    assert (risen - expected).max() < 0.1
    # Now every cell inside has a lower neighbour.
    lowest = ndimage.minimum_filter(risen, size=3, mode="nearest")
    assert (lowest < risen)[1:-1, 1:-1].all()


def test_flow_direction_is_the_steepest(make: Maker, run: RunContext) -> None:
    rng = np.random.default_rng(8)
    row, column = np.indices((15, 15))
    heights = 5.0 * row + 3.0 * column + rng.random((15, 15))
    result = cells(tools.flow_direction_d8(make(heights, "float64"), context=run))
    codes = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1)}
    codes |= {16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
    for r, c in itertools.product(range(1, 14), repeat=2):
        steepest = max(
            codes,
            key=lambda k: (
                (heights[r, c] - heights[r + codes[k][0], c + codes[k][1]])
                / math.hypot(*codes[k])
            ),
        )
        assert result[r, c] == steepest


def test_strahler_order(make: Maker, run: RunContext) -> None:
    """Two streams of the same order make the next one, others do not."""
    # 1 flows to the east, 4 to the south, 16 to the west.
    direction = make([[1, 4, 16], [1, 4, 16], [1, 4, NAN], [NAN, 0, NAN]], "float32")
    streams = make([[1, 1, 1], [1, 1, 0], [0, 1, 0], [0, 1, 0]], "uint8")
    result = cells(tools.stream_order_strahler(streams, direction, context=run))
    assert result[0].tolist() == [1, 2, 1]
    assert result[1:, 1].tolist() == [2, 2, 2]  # one more of order 1 joins


# --- satellite images


def test_soil_factor_and_limit(make: Maker, run: RunContext) -> None:
    image = make([[[0.1]], [[0.5]]], "float64")
    for factor in (0, 0.25, 1):
        result = tools.savi(
            image, red=1, near_infrared=2, soil_factor=factor, context=run
        )
        same(result, [[0.4 / (0.6 + factor) * (1 + factor)]], rtol=1e-6)
    image = make([[-1, 0.5, 2]])
    result = tools.digital_numbers_to_reflectance(
        image, gain=1, limit=True, context=run
    )
    same(result, [[0, 0.5, 1]])


def test_cloud_mask_values_and_water(make: Maker, run: RunContext) -> None:
    image = make([[1, 2, 3, 4]], "uint8")
    quality = make([[[7, 7, 7, 7]], [[4, 6, 5, 11]]], "uint8")
    options: dict[str, Any] = {"quality_band": 2, "context": run}
    result = tools.cloud_mask_from_quality_band(
        image, quality, kind="other: list of values", numbers="5, 4", **options
    )
    same(result, [[NAN, 2, NAN, 4]])
    result = tools.cloud_mask_from_quality_band(
        image, quality, hide_water=True, hide_snow=True, **options
    )
    same(result, [[1, NAN, 3, NAN]])


def test_band_composite_takes_the_bands_in_order(make: Maker, run: RunContext) -> None:
    ramp = np.arange(4.0)
    image = make([[ramp], [ramp[::-1]], [np.full(4, 7.0)]])
    result = tools.band_composite([image], red=2, green=1, blue=3, cut=0, context=run)
    with rasterio.open(result.path) as file:
        red, green, *_ = file.read()[:, 0].tolist()
    assert (red, green) == ([255, 170, 85, 0], [0, 85, 170, 255])


def test_pansharpening_weights(make: Maker, run: RunContext) -> None:
    colours = make([[[60]], [[120]], [[180]]], "float64", size=20)
    grey = make([[100, 100], [50, 200]], "float64")
    result = tools.pansharpening(colours, grey, weights="0, 1, 3", context=run)
    # The mean with these weights is (120 + 3 * 180) / 4 = 165.
    same(result, np.array([[100, 100], [50, 200]]) * 60 / 165, rtol=1e-6)
    with pytest.raises(ToolError):
        tools.pansharpening(colours, grey, weights="1, 1", context=run)


# --- zones and other layers


@pytest.mark.integration
class TestWithLayers:
    def test_zones_that_touch_cells(
        self,
        workspace: Workspace,
        context: RunContext,
        make: Maker,
        make_vector: MakeVector,
    ) -> None:
        raster = make([[1, 2, 4], [8, 16, 32]], "float64")
        # Holds the centre of the first cell only, and touches four.
        zone = make_vector(box(2, 2, 10, 10), srid=32633)
        for touched, total in ((False, 1), (True, 27)):
            options: dict[str, Any] = {"all_touched": touched, "context": context}
            result = tools.zonal_statistics(zone, raster, statistics="sum", **options)
            assert read_rows(workspace, result, "sum") == [(total,)]
            table = tools.zonal_statistics_as_table(
                zone, raster, statistics="sum", **options
            )
            assert read_rows(workspace, table, "sum") == [(total,)]
            result = tools.zonal_majority(zone, raster, field="most", **options)
            share = 25 if touched else 100
            assert read_rows(workspace, result, "most, most_percent") == [(1, share)]

    @pytest.mark.parametrize(
        ("unit", "expected"),
        [
            ("cells", (2, 1)),
            ("square metres", (200, 100)),
            ("percent", (66.667, 33.333)),
        ],
    )
    def test_units_of_the_histogram(
        self,
        workspace: Workspace,
        context: RunContext,
        make: Maker,
        make_vector: MakeVector,
        unit: str,
        expected: tuple[float, float],
    ) -> None:
        raster = make([[1, 1, 2]], "uint8")
        zone = make_vector(box(0, 0, 30, 10), srid=32633)
        result = tools.zonal_histogram(
            zone, raster, unit=unit, prefix="k", context=context
        )
        [row] = read_rows(workspace, result, "k1, k2")
        assert [float(v) for v in row] == pytest.approx(expected, abs=0.01)

    @pytest.mark.parametrize(
        ("statistic", "function"),
        [
            *((name, REDUCE[name]) for name in ("mean", "sum", "median", "range")),
            ("standard_deviation", np.std),
        ],
    )
    def test_statistics_of_zones(
        self,
        workspace: Workspace,
        context: RunContext,
        make: Maker,
        make_vector: MakeVector,
        statistic: str,
        function: Any,
    ) -> None:
        values = numbers(20, 30)
        zones = make_vector(box(0, 0, 100, 100), box(50, 30, 170, 90), srid=32633)
        parts = [values[:10, :10], values[3:12, 5:22]]
        known = [part[~np.isnan(part)] for part in parts]
        result = tools.zonal_statistics(
            zones, make(values, "float64"), statistics=statistic, context=context
        )
        rows = read_rows(workspace, result, f"{statistic}, area")
        assert rows == approx([(function(part), len(part) * 100) for part in known])

    def test_change_in_hectares(
        self, workspace: Workspace, context: RunContext, make: Maker
    ) -> None:
        before = make([[1, 1, 2, 2]], "uint8", size=100)
        after = make([[1, 3, 3, 3]], "uint8", size=100)
        table = tools.change_matrix(before, after, unit="hectares", context=context)
        rows = read_rows(workspace, table, "from_class, to_1, to_3, total")
        assert rows == [(1, 1, 1, 2), (2, 0, 2, 2)]

    @pytest.mark.parametrize("diagonal", [True, False])
    @pytest.mark.parametrize("skip_zero", [True, False])
    def test_areas_of_patches(
        self,
        workspace: Workspace,
        context: RunContext,
        make: Maker,
        diagonal: bool,
        skip_zero: bool,
    ) -> None:
        values = np.random.default_rng(8).integers(0, 3, (12, 14))
        table = tools.patch_area(
            make(values, "uint8", size=5),
            diagonal=diagonal,
            skip_zero=skip_zero,
            context=context,
        )
        expected = []
        for value in (1, 2) if skip_zero else (0, 1, 2):
            found, count = ndimage.label(
                values == value, np.ones((3, 3)) if diagonal else None
            )
            sizes = [int((found == i).sum()) for i in range(1, count + 1)]
            expected += [(value, size, 25 * size) for size in sizes]
        rows = read_rows(workspace, table, "value, cells, area")
        # In UTM, areas are up to 0.08 % too small or large.
        assert sorted(rows) == [
            (value, count, pytest.approx(area, rel=0.002))
            for value, count, area in sorted(expected)
        ]

    @pytest.mark.parametrize("size", [5, 20])
    def test_distance_to_points(
        self,
        workspace: Workspace,
        context: RunContext,
        make_vector: MakeVector,
        size: float,
    ) -> None:
        spots = [(3, 4), (190, 60), (120, 170)]
        layer = make_vector(*(f"POINT({x} {y})" for x, y in spots), srid=32633)
        distance = tools.euclidean_distance(layer, cell_size=size, context=context)
        nearest = tools.euclidean_allocation(layer, cell_size=size, context=context)
        with rasterio.open(distance.path) as source:
            assert source.res == (size, size)
            place = source.transform
        found, owner = cells(distance), cells(nearest)
        assert found.shape == owner.shape
        row, column = np.indices(found.shape)
        x, y = place @ (column + 0.5, row + 0.5)
        away = np.array([np.hypot(x - a, y - b) for a, b in spots])
        # The middle of the cell of a point is up to half a diagonal beside it.
        np.testing.assert_allclose(found, away.min(axis=0), atol=size * 0.71)
        two, one = np.sort(away, axis=0)[1], away.min(axis=0)
        sure = two - one > 1.5 * size
        assert (owner == away.argmin(axis=0) + 1)[sure].all()
        assert sure.mean() > 0.5

    def test_burn_and_clip_touched_cells(
        self, context: RunContext, make: Maker, make_vector: MakeVector
    ) -> None:
        raster = make(np.zeros((3, 3)), "uint8")
        shape = make_vector(box(2, 2, 10, 10), srid=32633)
        for touched, count in ((False, 1), (True, 4)):
            options: dict[str, Any] = {"all_touched": touched, "context": context}
            result = tools.burn_features_into_raster(raster, shape, value=5, **options)
            assert cells(result).sum() == 5 * count
            result = tools.clip_raster_by_mask_layer(
                raster, shape, crop=False, **options
            )
            assert cells(result).shape == (3, 3)
            assert np.count_nonzero(~np.isnan(cells(result))) == count
            result = tools.rasterize_vector(shape, cell_size=4, **options)
            assert np.nansum(cells(result)) in ((6, 9) if touched else (4, 6, 9))

    def test_flood_over_a_corner(
        self,
        workspace: Workspace,
        context: RunContext,
        make: Maker,
        make_vector: MakeVector,
    ) -> None:
        heights = make([[1, 9], [9, 2]])
        source = make_vector(f"POINT({X + 5} {Y - 5})", srid=32633)
        for diagonal, area, volume in ((False, 100, 200), (True, 200, 300)):
            result = tools.flood_extent_by_water_level(
                heights, source, level=3, diagonal=diagonal, context=context
            )
            assert read_rows(workspace, result, "area, volume") == [(area, volume)]

    def test_highest_cost_and_start(
        self,
        workspace: Workspace,
        context: RunContext,
        make: Maker,
        make_vector: MakeVector,
    ) -> None:
        cost = make([[1, 2, 3, 4]])
        points = make_vector(
            f"POINT({X + 5} {Y - 5})",
            f"POINT({X + 35} {Y - 5})",
            f"POINT({X + 15} {Y - 5})",
            srid=32633,
        )
        first = make_vector(f"POINT({X + 5} {Y - 5})", srid=32633)
        # Half of each cell on both sides of a step.
        result = tools.cost_distance(first, cost, context=context)
        same(result, [[0, 15, 40, 75]])
        result = tools.cost_distance(first, cost, maximum_cost=40, context=context)
        same(result, [[0, 15, 40, NAN]])
        result = tools.least_cost_path(points, cost, start=2, context=context)
        rows = read_rows(workspace, result, "from_point, to_point, cost")
        assert sorted(rows) == [(2, 1, 75), (2, 3, 60)]

    def test_heights_of_the_observer(
        self, context: RunContext, make: Maker, make_vector: MakeVector
    ) -> None:
        """A wall of 10 m, 50 m away, hides what is behind it."""
        heights = np.zeros((3, 40))
        heights[:, 6] = 10
        raster = make(heights)
        eye = make_vector(f"POINT({X + 15} {Y - 15})", srid=32633)

        def seen(**options: float) -> np.ndarray:
            result = tools.viewshed(eye, raster, context=context, **options)
            return cells(result)[1].astype(bool)

        low = seen(observer_height=2)
        assert low[:7].all()
        assert not low[7:].any()
        # From 20 m, the line over the wall reaches the ground 50 m behind it.
        high = seen(observer_height=20)
        assert not high[7:11].any()
        assert high[13:].all()
        # With 2 m, the line rises 8 m in 50 m: a target of 30 m is seen up to 125 m
        # behind the wall.
        tall = seen(observer_height=2, target_height=30)
        assert tall[7:18].all()
        assert not tall[21:].any()

    def test_line_of_sight_over_a_wall(
        self,
        workspace: Workspace,
        context: RunContext,
        make: Maker,
        make_vector: MakeVector,
    ) -> None:
        heights = np.zeros((3, 40))
        heights[:, 6] = 10
        raster = make(heights)
        sight = make_vector(
            f"LINESTRING({X + 15} {Y - 15}, {X + 385} {Y - 15})", srid=32633
        )

        def target(**options: float) -> bool:
            result = tools.line_of_sight(sight, raster, context=context, **options)
            return read_rows(workspace, result, "target_visible")[0][0]

        assert not target(observer_height=2)
        assert target(observer_height=20)
        # The line rises 8 m in 50 m, to 61.2 m at the end. The wall is as thin as a
        # cell, so it only has its full height in the middle.
        assert not target(observer_height=2, target_height=61)
        assert target(observer_height=2, target_height=61.4)

    def test_curvature_of_the_earth(
        self,
        workspace: Workspace,
        context: RunContext,
        make: Maker,
        make_vector: MakeVector,
    ) -> None:
        """Over 20 km the earth falls away by 27 m, with refraction."""
        raster = make(np.zeros((3, 200)), size=100)
        sight = make_vector(
            f"LINESTRING({X + 50} {Y - 150}, {X + 19_950} {Y - 150})", srid=32633
        )
        for curvature in (True, False):
            result = tools.line_of_sight(
                sight, raster, observer_height=5, curvature=curvature, context=context
            )
            rows = read_rows(workspace, result, "target_visible")
            assert rows[0][0] is not curvature


# --- interpolation


@pytest.mark.integration
class TestInterpolationValues:
    PLACES = ((5, 5, 1), (95, 15, 2), (35, 85, 3), (75, 55, 4), (15, 65, 5))
    """East, south and value."""

    @pytest.fixture
    def points(self, make_vector: MakeVector) -> Vector:
        return make_vector(
            *(f"POINT({X + x} {Y - y})" for x, y, _ in self.PLACES), srid=32633
        )

    def distances(self, result: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return the distance from each cell to each point, and the values."""
        with _raster.open_raster(result) as reader:
            grid = reader.grid
        row, column = np.indices((grid.height, grid.width))
        xs, ys = grid.centres(row, column)
        places = np.array(self.PLACES, float)
        away = np.hypot(
            xs[..., None] - X - places[:, 0], ys[..., None] - Y + places[:, 1]
        )
        return away, places[:, 2]

    @pytest.mark.parametrize("power", [1, 2, 3.5])
    def test_inverse_distance(
        self, context: RunContext, points: Vector, power: float
    ) -> None:
        result = tools.inverse_distance_weighting(
            points, field="value", cell_size=7, power=power, context=context
        )
        away, values = self.distances(result)
        weights = 1 / away**power
        same(result, (weights @ values) / weights.sum(axis=-1), rtol=1e-3)

    def test_margin(self, context: RunContext, points: Vector) -> None:
        for tool in (
            tools.inverse_distance_weighting,
            tools.nearest_neighbour_interpolation,
        ):
            sizes = []
            for margin in (0, 30):
                result = tool(
                    points, field="value", cell_size=10, margin=margin, context=context
                )
                sizes.append(cells(result).shape)
            assert np.subtract(*sizes[::-1]).tolist() == [6, 6]

    @pytest.mark.parametrize(
        ("radius", "most", "fewest"), [(60, 12, 1), (60, 2, 1), (45, 12, 3)]
    )
    def test_search_radius(
        self, context: RunContext, points: Vector, radius: float, most: int, fewest: int
    ) -> None:
        result = tools.idw_with_search_radius(
            points,
            field="value",
            cell_size=7,
            radius=radius,
            maximum_points=most,
            minimum_points=fewest,
            power=2,
            context=context,
        )
        away, values = self.distances(result)
        expected = np.full(away.shape[:2], NAN)
        for place in np.ndindex(expected.shape):
            near = [i for i in np.argsort(away[place]) if away[place][i] <= radius]
            near = near[:most]
            if len(near) >= fewest:
                weights = 1 / away[place][near] ** 2
                expected[place] = weights @ values[near] / weights.sum()
        same(result, expected, rtol=1e-3)

    def test_nearest(self, context: RunContext, points: Vector) -> None:
        result = tools.nearest_neighbour_interpolation(
            points, field="value", cell_size=7, context=context
        )
        away, values = self.distances(result)
        same(result, values[away.argmin(axis=-1)])

    def test_kernel_formula(self, context: RunContext, points: Vector) -> None:
        """Each point adds 3 / (pi r²) (1 - d² / r²)² per square metre."""
        result = tools.kernel_density_heatmap(
            points, radius=50, cell_size=7, weight_field="value", context=context
        )
        away, _ = self.distances(result)
        shares = np.maximum(0, 1 - (away / 50) ** 2) ** 2 * 3 / (math.pi * 50**2)
        same(result, shares @ np.arange(1, 6) * 1e6, rtol=1e-4, atol=1e-6)


# --- files


@contextlib.contextmanager
def opened(file: File) -> Generator[rasterio.DatasetReader]:
    """Open an exported raster, also in a zip file with others next to it."""
    path = str(file.path)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        [name] = [n for n in names if not n.endswith(BESIDE)]
        path = f"/vsizip/{path}/{name}"
    with rasterio.open(path) as source:
        yield source


def needs_driver(format_: str) -> None:
    """Skip a test if this installation of GDAL cannot write a format."""
    if format_ == "JPEG 2000":
        formats = subprocess.run(
            ["gdal_translate", "--formats"], capture_output=True, text=True, check=True
        )
        if "JP2OpenJPEG" not in formats.stdout:
            pytest.skip("GDAL without JPEG 2000")


BESIDE = (".xml", ".wld", ".prj", ".pgw", ".jgw")


@requires_gdal
@pytest.mark.parametrize(
    ("format_", "type_"),
    [
        *((name, "float32") for name in ("GeoTIFF", "Esri ASCII grid")),
        ("Erdas Imagine (.img)", "float32"),
        ("JPEG 2000", "int16"),
        ("PNG", "uint16"),
        ("GeoPackage", "uint8"),
    ],
)
def test_formats_keep_values_and_place(
    make: Maker, run: RunContext, format_: str, type_: str
) -> None:
    needs_driver(format_)
    values = np.arange(300).reshape(15, 20) % 251 + 1
    raster = make(values, type_)
    file = tools.convert_raster_format(raster, format=format_, quality=100, context=run)
    with opened(file) as source, rasterio.open(raster.path) as original:
        assert source.bounds == pytest.approx(original.bounds)
        found = source.read(1)
    if format_ == "GeoPackage":  # stored in tiles of a fixed size
        found = found[:15, :20]
    np.testing.assert_allclose(found, values, atol=2 if format_ == "JPEG 2000" else 0)


@requires_gdal
@pytest.mark.parametrize("format_", ["JPEG", "WebP", "JPEG 2000"])
def test_quality_of_pictures(make: Maker, run: RunContext, format_: str) -> None:
    """A lower quality makes a smaller file that differs more."""
    needs_driver(format_)
    noise = np.random.default_rng(1).integers(0, 80, (3, 128, 128))
    values = noise + np.arange(128)
    raster = make(values, "uint8")
    sizes, errors = [], []
    for quality in (5, 50, 100):
        file = tools.convert_raster_format(
            raster, format=format_, quality=quality, context=run
        )
        with opened(file) as source:
            errors.append(np.abs(source.read([1, 2, 3]) - values.astype(float)).mean())
        sizes.append(file.path.stat().st_size)
    assert sizes[0] < sizes[1] < sizes[2]
    assert errors[0] > errors[1] > errors[2]


@requires_gdal
def test_quality_of_compressed_rasters(make: Maker, run: RunContext) -> None:
    values = np.random.default_rng(1).integers(0, 80, (256, 256)) + np.arange(256) // 2
    raster = make(values, "uint8")
    results = [
        tools.compress_raster(raster, method="JPEG", quality=quality, context=run)
        for quality in (5, 95)
    ]
    low, high = (np.abs(cells(r) - values).mean() for r in results)
    assert low > high
    assert results[0].path.stat().st_size < results[1].path.stat().st_size


def smaller(values: np.ndarray, method: str) -> np.ndarray | None:
    """Return each square of 2 by 2 cells as one, if there is one right answer."""
    rows, columns = values.shape
    squares = values.reshape(rows // 2, 2, columns // 2, 2).swapaxes(1, 2)
    squares = squares.reshape(rows // 2, columns // 2, 4)
    if method == "average":
        return squares.mean(axis=2)
    if method == "mode":
        return np.median(squares, axis=2)
    return None


@requires_gdal
@pytest.mark.parametrize(
    "method", ["average", "nearest", "bilinear", "cubic", "gauss", "mode"]
)
def test_smaller_copies(make: Maker, run: RunContext, method: str) -> None:
    """Three cells of each square have one value, and the fourth is 100 more."""
    rng = np.random.default_rng(3)
    values = np.kron(rng.integers(0, 9, (300, 300)), np.ones((2, 2)))
    values[::2, 1::2] += 100
    raster = make(values)
    results = [tools.build_overviews(raster, method=method, context=run).path]
    if method != "gauss":
        results.append(
            tools.create_cloud_optimized_geotiff(
                raster, overviews=method, context=run
            ).path
        )
    for path in results:
        with rasterio.open(path) as source:
            assert source.overviews(1) == [2]
            np.testing.assert_array_equal(source.read(1), values)
        with rasterio.open(path, overview_level=0) as source:
            small = source.read(1)
        assert small.shape == (300, 300)
        expected = smaller(values, method)
        if expected is not None:
            np.testing.assert_allclose(small, expected, atol=1e-4)
        elif method == "nearest":
            assert np.isin(small, values).all()
        else:
            # A mix of the cells, in the same place.
            assert not np.isin(small, values).all()
            average = np.asarray(smaller(values, "average"))
            assert np.corrcoef(small.ravel(), average.ravel())[0, 1] > 0.5


@requires_gdal
@pytest.mark.parametrize("compression", ["DEFLATE", "ZSTD", "LZW", "NONE"])
def test_compression_of_cloud_optimized(
    make: Maker, run: RunContext, compression: str
) -> None:
    values = np.arange(400).reshape(20, 20)
    file = tools.create_cloud_optimized_geotiff(
        make(values), compression=compression, context=run
    )
    with rasterio.open(file.path) as source:
        found = source.compression
        assert (found.value.upper() if found else "NONE") == compression
        np.testing.assert_array_equal(source.read(1), values)
        assert source.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"


# --- grids that do not match


@pytest.mark.parametrize("resampling", ["nearest", "bilinear", "cubic", "average"])
def test_tools_read_other_grids_alike(
    make: Maker, run: RunContext, resampling: str
) -> None:
    """The second raster has smaller cells, which begin at another place."""
    rng = np.random.default_rng(9)
    one = rng.uniform(1, 9, (6, 8)).round(1)
    first = make(one, "float64")
    second = make(
        rng.uniform(1, 9, (18, 24)).round(1), "float64", size=4, corner=(X, Y)
    )
    options: dict[str, Any] = {"resampling": resampling, "context": run}
    _, moved = tools.align_rasters([first, second], **options)
    two = cells(moved)
    assert two.shape == one.shape
    if resampling == "nearest":
        assert np.isin(two[~np.isnan(two)], cells(second)).all()
    pair = [first, second]
    formula = tools.raster_calculator(pair, formula="A + 2 * B", **options)
    same(formula, one + 2 * two, atol=1e-5)
    chosen = tools.conditional_raster(
        pair, condition="B > A", if_true="B", if_false="A", **options
    )
    same(chosen, np.where(np.isnan(two), NAN, np.fmax(one, two)), atol=1e-5)
    same(tools.raster_difference(first, second, **options), one - two, atol=1e-5)
    weighted = tools.weighted_sum(pair, weights="1, 0.5", **options)
    same(weighted, one + two / 2, atol=1e-5)
    middle = np.nanmedian(np.stack([one, two]), axis=0)
    same(tools.median_composite(pair, **options), middle, atol=1e-5)
    mean = np.nanmean(np.stack([one, two]), axis=0)
    same(tools.cell_statistics(pair, statistic="mean", **options), mean, atol=1e-5)


@requires_gdal
@pytest.mark.parametrize(
    ("method", "tolerance"),
    [
        ("nearest", 3.6),
        *((name, 0.15) for name in ("bilinear", "cubic", "cubic_spline", "lanczos")),
        ("average", 1.5),
        ("mode", 7.1),  # of as many equal ones, any
    ],
)
def test_reprojected_plane(
    make: Maker, run: RunContext, method: str, tolerance: float
) -> None:
    """Each cell has the height that the plane has at its place in the old system."""
    rows, columns = np.indices((60, 60))
    values = 100 + 3 * columns + 4 * rows
    raster = make(values, "float64")
    result = tools.reproject_raster(raster, crs=3765, method=method, context=run)
    with rasterio.open(result.path) as source:
        found = source.read(1, masked=True)
        row, column = np.indices(found.shape)
        x, y = source.transform @ (column + 0.5, row + 0.5)
        west, north = transform(source.crs, "EPSG:32633", x.ravel(), y.ravel())
    column = (np.array(west) - X).reshape(found.shape) / 10 - 0.5
    row = (Y - np.array(north)).reshape(found.shape) / 10 - 0.5
    inner = (row > 5) & (row < 54) & (column > 5) & (column < 54)
    assert not found.mask[inner].any()
    expected = 100 + 3 * column + 4 * row
    np.testing.assert_allclose(found[inner], expected[inner], atol=tolerance)
    if method in ("nearest", "mode"):
        assert np.isin(found.compressed(), values).all()


# --- colours


def test_colours_there_and_back(make: Maker, run: RunContext) -> None:
    rng = np.random.default_rng(10)
    image = rng.integers(0, 256, (3, 9, 11))
    image[:, 0, 0], image[:, 0, 1] = (0, 0, 0), (255, 255, 255)
    raster = make(image, "uint8")
    hsv = tools.colour_space_conversion(raster, context=run)
    found = np.stack([cells(hsv, band) for band in (1, 2, 3)])
    for row, column in np.ndindex(9, 11):
        red, green, blue = (image[:, row, column] / 255).tolist()
        hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
        assert found[1:, row, column] == pytest.approx((saturation, value), abs=1e-4)
        turn = (found[0, row, column] - hue * 360 + 180) % 360 - 180
        assert turn == pytest.approx(0, abs=0.01)
    lab = tools.colour_space_conversion(raster, conversion="RGB to Lab", context=run)
    assert cells(lab)[0, :2] == pytest.approx([0, 100], abs=0.05)
    for other, conversion in ((hsv, "HSV to RGB"), (lab, "Lab to RGB")):
        back = tools.colour_space_conversion(other, conversion=conversion, context=run)
        for band in (1, 2, 3):
            np.testing.assert_allclose(cells(back, band), image[band - 1], atol=1)
