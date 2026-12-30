"""Erosion, runoff and flood depth, checked by hand with the published formulas."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from image_files import NAN, Maker, bands, cells, file_context, log, same
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library.hydrology_indices import ls_factor, runoff

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


# --- water and slope


def test_stream_power(make: Maker, run: RunContext) -> None:
    water, slope = make([[1, 50, 20, NAN]]), make([[45, 10, 0, 10]])
    result = tools.stream_power_index(water, slope, context=run)
    # 50 cells of 100 m² for 10 m of width are 500 m.
    power = 500 * math.tan(math.radians(10))
    same(result, [[10, power, 0, NAN]], rtol=1e-6)
    result = tools.stream_power_index(water, slope, logarithm=True, context=run)
    same(result, [[math.log(11), math.log(power + 1), 0, NAN]], rtol=1e-6)
    square = tools.stream_power_index(
        make([[100, 5000, 2000, NAN]]),
        slope,
        accumulation_unit="square metres",
        context=run,
    )
    same(square, [[10, power, 0, NAN]], rtol=1e-6)


def test_sediment_transport(make: Maker, run: RunContext) -> None:
    water, slope = make([[2.213, 100, 100]]), make([[5.14, 20, 0]])
    result = cells(tools.sediment_transport_index(water, slope, context=run))[0]
    # 2.213 cells are 22.13 m²/m, and 5.14 degrees are 9 percent.
    assert result[0] == pytest.approx(1.4, rel=1e-3)
    sine = math.sin(math.radians(20))
    assert result[1] == pytest.approx(
        1.4 * (1000 / 22.13) ** 0.4 * (sine / 0.0896) ** 1.3
    )
    assert result[2] == 0
    changed = tools.sediment_transport_index(
        water, slope, area_exponent=0.6, slope_exponent=1, context=run
    )
    assert cells(changed)[0, 1] == pytest.approx(
        1.6 * (1000 / 22.13) ** 0.6 * sine / 0.0896
    )
    square = tools.sediment_transport_index(
        make([[221.3, 1e4, 1e4]]),
        slope,
        accumulation_unit="square metres",
        context=run,
    )
    np.testing.assert_allclose(cells(square)[0], result, rtol=1e-6)


@pytest.mark.parametrize("tool", ["stream_power_index", "sediment_transport_index"])
def test_accumulation_in_degrees(make: Maker, run: RunContext, tool: str) -> None:
    water = make([[1, 2]], srid=4326, corner=(15, 45), size=0.001)
    with pytest.raises(ToolError, match="system in metres"):
        tools[tool](water, water, context=run)
    with pytest.raises(ToolError, match="system in metres"):
        tools.slope_length_factor(water, water, context=run)


# --- slope length factor


def test_the_unit_plot_has_the_factor_1() -> None:
    """A slope of 22.13 m and 9 percent, as one long cell."""
    [factor] = ls_factor(
        np.array([22.13**2]), np.array([0.09]), np.array([0.0]), 22.13, None
    )
    # 16.8 sin(5.14°) - 0.5 = 1.006
    assert factor == pytest.approx(1, abs=0.01)


def test_length_is_the_integral_of_the_slope() -> None:
    """The cells of an even slope have the mean factor of the whole slope.

    For a slope of length x, the factor for the length is (x / 22.13)^m. Cells one below
    the other have parts of it, whose mean has to be the same.
    """
    size, count = 10.0, 12
    drained = np.arange(1, count + 1) * size**2
    slope = 0.2
    factors = ls_factor(drained, np.full(count, slope), np.zeros(count), size, None)
    sine = math.sin(math.atan(slope))
    beta = (sine / 0.0896) / (3 * sine**0.8 + 0.56)
    m = beta / (1 + beta)
    whole = (count * size / 22.13) ** m * (16.8 * sine - 0.5)
    assert factors.mean() == pytest.approx(whole)
    # With a limit of 50 m, all cells further down are like the fifth.
    short = ls_factor(drained, np.full(count, slope), np.zeros(count), size, 50)
    np.testing.assert_allclose(short[:5], factors[:5])
    np.testing.assert_allclose(short[5:], factors[4])


def test_slope_length_factor(make: Maker, run: RunContext) -> None:
    """A plane that falls to the south-east, with a gentle one next to it."""
    row, column = np.indices((5, 5)) * 10.0
    heights = make(100 - 0.1 * row - 0.1 * column, "float64")
    water = make(np.full((5, 5), 30))
    steep = math.hypot(0.1, 0.1)
    sine = steep / math.sqrt(1 + steep**2)
    beta = (sine / 0.0896) / (3 * sine**0.8 + 0.56)
    m = beta / (1 + beta)
    # The contour line goes diagonally through a cell: 1.41 times its width.
    length = (3000 ** (m + 1) - 2900 ** (m + 1)) / (
        10 ** (m + 2) * math.sqrt(2) ** m * 22.13**m
    )
    expected = length * (16.8 * sine - 0.5)
    result = tools.slope_length_factor(heights, water, context=run)
    same(result, np.full((5, 5), expected), rtol=1e-6)
    square = tools.slope_length_factor(
        heights,
        make(np.full((5, 5), 3000)),
        accumulation_unit="square metres",
        context=run,
    )
    same(square, cells(result), rtol=1e-6)
    limited = tools.slope_length_factor(heights, water, maximum_length=10, context=run)
    alone = tools.slope_length_factor(heights, make(np.ones((5, 5))), context=run)
    same(limited, cells(alone), rtol=1e-6)


def test_slope_factor_of_gentle_and_level_ground(make: Maker, run: RunContext) -> None:
    heights = make(np.zeros((3, 3)))
    level = tools.slope_length_factor(heights, make(np.full((3, 3), 5)), context=run)
    same(level, np.full((3, 3), 0.03), rtol=1e-6)  # the length does not matter
    [gentle] = ls_factor(np.array([484.0]), np.array([0.05]), np.array([0.0]), 22, None)
    sine = 0.05 / math.sqrt(1 + 0.05**2)
    assert gentle == pytest.approx(10.8 * sine + 0.03, rel=0.01)


def test_slope_length_with_gaps(make: Maker, run: RunContext) -> None:
    water = make([[1, 2, NAN], [1, 1, 1]])
    heights = make([[5, NAN, 3], [5, 4, 3]])
    result = cells(tools.slope_length_factor(heights, water, context=run))
    assert np.isnan(result).tolist() == [[False, True, True], [False] * 3]


# --- soil loss


def test_soil_loss(make: Maker, run: RunContext) -> None:
    ls = make([[1, 2, NAN]])
    result = tools.soil_loss_rusle(
        ls, rainfall_value=600, soil_value=0.03, cover_value=0.2, context=run
    )
    same(result, [[3.6, 7.2, NAN]], rtol=1e-6)
    assert "P factor: 1 everywhere" in log(run)
    result = tools.soil_loss_rusle(
        ls,
        rainfall=make([[600, 700, 800]]),
        soil=make([[0.03, 0.04, 0.03]]),
        cover=make([[1, 0, 1]]),
        practice=make([[0.5, 1, 1]]),
        # Not used, because there are rasters.
        rainfall_value=9,
        soil_value=9,
        cover_value=9,
        practice_value=9,
        context=run,
    )
    same(result, [[9, 0, NAN]], rtol=1e-6)
    result = tools.soil_loss_rusle(
        ls, soil=make([[3, NAN, 1]]), practice_value=0.5, context=run
    )
    same(result, [[1.5, NAN, NAN]])
    with pytest.raises(ToolError, match="C factor cannot be below 0"):
        tools.soil_loss_rusle(ls, cover=make([[1, -1, 1]]), context=run)


# --- runoff


def test_runoff_by_hand(make: Maker, run: RunContext) -> None:
    """The classic example: 100 mm of rain on ground with the number 80.

    S = 25400 / 80 - 254 = 63.5 mm; (100 - 12.7)² / (100 + 50.8) = 50.54 mm.
    """
    numbers = make([[80, 100, 0, 30, NAN]])
    result = tools.runoff_curve_number(numbers, rain_value=100, context=run)
    store = 25400 / 30 - 254  # 592.7 mm: 0.2 S is more than the rain
    assert 0.2 * store > 100
    same(result, [[87.3**2 / 150.8, 100, 0, 0, NAN]], rtol=1e-6)
    modern = tools.runoff_curve_number(
        numbers, rain_value=100, first_loss=0.05, context=run
    )
    first = 100 - 0.05 * 63.5
    assert cells(modern)[0, 0] == pytest.approx(first**2 / (first + 63.5))
    assert cells(modern)[0, 3] == pytest.approx(
        (100 - 0.05 * store) ** 2 / (100 + 0.95 * store)
    )


def test_wet_and_dry_soil(make: Maker, run: RunContext) -> None:
    numbers = make([[80]])
    # 4.2 * 80 / (10 - 4.64) = 62.69 and 23 * 80 / (10 + 10.4) = 90.2
    for moisture, changed in (("dry", 336 / 5.36), ("wet", 1840 / 20.4)):
        result = tools.runoff_curve_number(numbers, moisture=moisture, context=run)
        store = 25400 / changed - 254
        expected = (50 - 0.2 * store) ** 2 / (50 + 0.8 * store)
        same(result, [[expected]], rtol=1e-6)
    np.testing.assert_allclose(
        runoff(np.array([100.0, 0.0]), 40, "dry", 0.2), [40, 0], atol=1e-6
    )


def test_rain_as_a_raster(make: Maker, run: RunContext) -> None:
    numbers = make([[100, 100, 0, 80, 80]])
    rain = make([[10, NAN, 5, 0, 12.7]])
    result = tools.runoff_curve_number(numbers, rain, rain_value=99, context=run)
    same(result, [[10, NAN, 0, 0, 0]], atol=1e-6)
    with pytest.raises(ToolError, match="no curve numbers"):
        tools.runoff_curve_number(make([[101]]), context=run)
    with pytest.raises(ToolError, match="rain below 0"):
        tools.runoff_curve_number(make([[50]]), make([[-1]]), context=run)


# --- flood


def test_flood_depth(make: Maker, run: RunContext) -> None:
    ground = make([[1, 5, 7, NAN], [2, 6.5, 8, 0]])
    result = tools.flood_depth(ground, level=6, context=run)
    same(result, [[5, 1, NAN, NAN], [4, NAN, NAN, 6]])
    result = tools.flood_depth(ground, level=6, dry_cells="0", context=run)
    same(result, [[5, 1, 0, NAN], [4, 0, 0, 6]])
    water = make([[2, 5, 9, 9], [2, 7, NAN, 1]])
    result = tools.flood_depth(ground, water, level=100, context=run)
    same(result, [[1, NAN, 2, NAN], [NAN, 0.5, NAN, 1]])
    with pytest.raises(ToolError, match="Give the level"):
        tools.flood_depth(ground, context=run)


def test_flood_depth_with_a_coarse_water_surface(make: Maker, run: RunContext) -> None:
    """The surface falls to the east; it is interpolated between large cells."""
    water = make([[10, 8, 6, 4]] * 4, "float64", size=40)
    ground = make(np.zeros((16, 16)))
    result = bands(tools.flood_depth(ground, water, context=run))[0]
    # 0.05 m for each metre; the middle of the first water cell is at 20 m.
    np.testing.assert_allclose(
        result[8, 2:14], [10 - 0.05 * (10 * c + 5 - 20) for c in range(2, 14)]
    )


def test_flood_depth_of_large_numbers(make: Maker, run: RunContext) -> None:
    ground = make([[4_000_000_000, 4_000_000_003]], "uint32")
    result = tools.flood_depth(ground, level=1e9, dry_cells="0", context=run)
    same(result, [[0, 0]])
    with pytest.raises(ToolError, match="no band 2"):
        tools.flood_depth(ground, level=1, band=2, context=run)
