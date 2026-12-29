"""Calculations of the raster tools, against small examples and brute force."""

from __future__ import annotations

import math
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import ToolError
from mapviewer.library import _raster_math as rm

NAN = math.nan


def silent(_fraction: float) -> None:
    """Ignore the progress."""


@pytest.fixture
def cells() -> rm.Cells:
    rng = np.random.default_rng(5)
    values = rng.integers(0, 30, (23, 17)).astype(np.float32)
    values[rng.random(values.shape) < 0.2] = np.nan
    return values


def brute_focal(
    values: rm.Cells, radius: int, shape: str, statistic: Callable[[list[float]], Any]
) -> rm.Cells:
    result = np.full(values.shape, np.nan)
    for (r, c), centre in np.ndenumerate(values):
        found = [
            values[y, x]
            for y in range(max(0, r - radius), min(values.shape[0], r + radius + 1))
            for x in range(max(0, c - radius), min(values.shape[1], c + radius + 1))
            if (shape == "square" or (y - r) ** 2 + (x - c) ** 2 <= radius**2)
            and not math.isnan(values[y, x])
        ]
        if not math.isnan(centre):
            result[r, c] = statistic(found)
    return result


@pytest.mark.parametrize("shape", ["square", "circle"])
@pytest.mark.parametrize("radius", [1, 2, 3, 25])
def test_focal_filters(cells: rm.Cells, shape: str, radius: int) -> None:
    halves = rm.footprint(radius, shape)
    for result, statistic in (
        (rm.focal_mean(cells, halves), np.mean),
        (rm.focal_extreme(cells, halves, False), np.min),
        (rm.focal_extreme(cells, halves, True), np.max),
        (rm.focal_median(cells, halves), np.median),
    ):
        expected = brute_focal(cells, radius, shape, statistic)
        np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_gaussian() -> None:
    level = np.full((30, 40), 7.0)
    level[3, 4] = np.nan
    result = rm.gaussian(level, 2.5)
    assert np.isnan(result[3, 4])
    np.testing.assert_allclose(result[~np.isnan(result)], 7.0)
    spike = np.zeros((41, 41))
    spike[20, 20] = 1
    smooth = rm.gaussian(spike, 2)
    assert smooth.sum() == pytest.approx(1)
    assert smooth[20, 22] / smooth[20, 20] == pytest.approx(math.exp(-0.5))


def test_reclassify() -> None:
    ranges = rm.parse_ranges("10:20=2; 0:10=1\n30:=nodata")
    values = np.array([-1.0, 0, 9.99, 10, 19.9, 20, 30, NAN])
    np.testing.assert_array_equal(
        rm.reclassify(values, ranges, keep=False), [NAN, 1, 1, 2, 2, NAN, NAN, NAN]
    )
    np.testing.assert_array_equal(
        rm.reclassify(values, ranges, keep=True), [-1, 1, 1, 2, 2, 20, NAN, NAN]
    )


@pytest.mark.parametrize(
    "text", ["", "1=2", "5:1=3", "0:10=1; 5:20=2", "0:1=x", "a:1=1"]
)
def test_wrong_ranges(text: str) -> None:
    with pytest.raises(ToolError):
        rm.parse_ranges(text)


def test_replace() -> None:
    replacements = rm.parse_replacements("1=10, 3=nodata; -2=0")
    values = np.array([1.0, 2, 3, -2, NAN, 99])
    np.testing.assert_array_equal(
        rm.replace(values, replacements), [10, 2, NAN, 0, NAN, 99]
    )
    with pytest.raises(ToolError, match="twice"):
        rm.parse_replacements("1=2; 1=3")


def test_slices() -> None:
    values = np.array([0.0, 4.9, 5, 10, NAN])
    np.testing.assert_array_equal(rm.slice_by(values, [5]), [1, 1, 2, 2, NAN])


def test_otsu() -> None:
    counts = np.array([5, 9, 5, 0, 0, 0, 4, 8, 4])
    assert rm.otsu(counts, np.arange(9.0)) == 3  # the middle of the gap
    with pytest.raises(ToolError):
        rm.otsu(np.array([0, 5, 0]), np.arange(3.0))


def test_to_type() -> None:
    values, outside = rm.to_type(np.array([-5.0, 1.5, 2.6, 300]), "uint8")
    assert values.tolist() == [0, 2, 3, 255]
    assert outside.tolist() == [True, False, False, True]
    values, outside = rm.to_type(np.array([-5, 70000], np.int32), "uint16")
    assert values.tolist() == [0, 65535]
    assert outside.all()
    values, outside = rm.to_type(np.array([1e39, 1.0]), "float32")
    assert np.isfinite(values).all()
    assert outside.tolist() == [True, False]
    values, outside = rm.to_type(np.array([1e19, -1e19]), "int64")
    assert values.tolist() == [2**63 - 1, -(2**63)]


def test_fits() -> None:
    assert rm.fits(255, "uint8")
    assert not rm.fits(256, "uint8")
    assert not rm.fits(0.5, "int32")
    assert rm.fits(NAN, "float32")
    assert not rm.fits(NAN, "int16")


@pytest.mark.parametrize("statistic", rm.CELL_STATISTICS)
def test_statistics_across_rasters(statistic: str) -> None:
    stack = np.array([[1.0, NAN, NAN], [2, 4, NAN], [6, 8, NAN]])[:, None, :]
    result = rm.statistic_of(stack, statistic)[0]
    expected = {
        "mean": [3, 6, NAN],
        "minimum": [1, 4, NAN],
        "maximum": [6, 8, NAN],
        "sum": [9, 12, NAN],
        "median": [2, 6, NAN],
        "standard deviation": [math.sqrt(14 / 3), 2, NAN],
        "range": [5, 4, NAN],
        "count": [3, 2, 0],
    }[statistic]
    np.testing.assert_allclose(result, expected)


def test_aggregate() -> None:
    values = np.array([[1.0, 1, 5], [3, NAN, 5], [7, 9, NAN]])
    np.testing.assert_allclose(rm.aggregate(values, 2, "mean"), [[5 / 3, 5], [8, NAN]])
    np.testing.assert_allclose(
        rm.aggregate(values, 2, "most common"), [[1, 5], [7, NAN]]
    )
    np.testing.assert_allclose(rm.aggregate(values, 2, "count"), [[3, 2], [2, NAN]])


def test_totals_in_parts(cells: rm.Cells) -> None:
    totals = rm.Totals(distinct=True)
    for part in (cells[:3], cells[3:4], cells[4:]):
        totals.add(part)
    data = cells[~np.isnan(cells)].astype(float)
    values, counts = np.unique(data, return_counts=True)
    expected = {
        "count": data.size,
        "sum": data.sum(),
        "mean": data.mean(),
        "minimum": data.min(),
        "maximum": data.max(),
        "range": np.ptp(data),
        "standard_deviation": data.std(),
        "variance": data.var(),
        "median": np.median(data),
        "majority": values[counts.argmax()],
        "minority": values[counts.argmin()],
        "variety": len(values),
    }
    for name in rm.ZONE_STATISTICS:
        assert totals.get(name) == pytest.approx(expected[name]), name
    assert totals.quantile(0.9) == pytest.approx(np.quantile(data, 0.9))
    empty = rm.Totals(distinct=True)
    empty.add(np.array([NAN]))
    assert (empty.get("count"), empty.get("variety")) == (0, 0)
    assert empty.get("median") is None


@pytest.mark.parametrize("share", [0.0, 0.002, 0.05, 0.6])
def test_distance_transform(share: float) -> None:
    rng = np.random.default_rng(3)
    targets = rng.random((41, 57)) < share
    distance, nearest = rm.distance_transform(targets, 2.0, 3.0, silent)
    if not targets.any():
        assert np.isinf(distance).all()
        assert (nearest == -1).all()
        return
    rows, columns = np.nonzero(targets)
    y, x = np.indices(targets.shape)
    every = np.hypot((y[..., None] - rows) * 2.0, (x[..., None] - columns) * 3.0)
    np.testing.assert_allclose(distance, every.min(axis=-1), rtol=1e-6)
    near_y, near_x = np.divmod(nearest, targets.shape[1])
    assert targets[near_y, near_x].all()
    np.testing.assert_allclose(
        np.hypot((y - near_y) * 2.0, (x - near_x) * 3.0), distance, rtol=1e-6
    )


@pytest.mark.parametrize("diagonal", [False, True])
def test_label_regions(diagonal: bool) -> None:
    rng = np.random.default_rng(8)
    values = rng.integers(0, 3, (40, 31))
    valid = rng.random(values.shape) < 0.9
    labels, count = rm.label_regions(values, valid, diagonal)
    # Compare with a flood fill from each cell not yet seen.
    expected = np.zeros(values.shape, int)
    number = 0
    for start in np.ndindex(values.shape):
        if expected[start] or not valid[start]:
            continue
        number += 1
        expected[start] = number
        todo = [start]
        while todo:
            r, c = todo.pop()
            for down, right in rm.NEIGHBOURS:
                if not diagonal and down and right:
                    continue
                y, x = r + down, c + right
                if (
                    0 <= y < values.shape[0]
                    and 0 <= x < values.shape[1]
                    and valid[y, x]
                    and not expected[y, x]
                    and values[y, x] == values[start]
                ):
                    expected[y, x] = number
                    todo.append((y, x))
    assert count == number
    np.testing.assert_array_equal(labels, expected)
    assert rm.label_regions(values, np.zeros(values.shape, bool), diagonal)[1] == 0


def test_label_a_spiral() -> None:
    spiral = np.array(
        [
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 1],
            [1, 1, 1, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
    )
    labels, count = rm.label_regions(spiral, np.ones(spiral.shape, bool), False)
    assert count == 2
    np.testing.assert_array_equal(labels == 1, spiral == 1)


def test_sample() -> None:
    values = np.array([[0.0, 10], [20, 30]])
    rows = np.array([0.5, 1.0, 0.0, 2.0, 2.1, NAN])
    columns = np.array([0.5, 1.0, 0.0, 2.0, 0.5, 1])
    np.testing.assert_allclose(
        rm.sample(values, rows, columns, smooth=True), [0, 15, 0, 30, NAN, NAN]
    )
    np.testing.assert_allclose(
        rm.sample(values, rows, columns, smooth=False), [0, 30, 0, 30, NAN, NAN]
    )
    values[0, 1] = NAN
    middle = rm.sample(values, np.array([1.0]), np.array([1.0]), smooth=True)
    assert middle[0] == pytest.approx(50 / 3)


def test_visible() -> None:
    distance = np.array([0.0, 10, 20, 30, 40])
    heights = np.array([0.0, 0, 5, 0, 20])
    seen = rm.visible(distance, heights, eye=1.7, target=0, curved=False)
    assert seen.tolist() == [True, True, True, False, True]
    flat = np.zeros(101)
    far = np.linspace(0, 50_000, 101)
    assert rm.visible(far, flat, 1.7, 0, curved=False).all()
    horizon = far[rm.visible(far, flat, 1.7, 0, curved=True)].max()
    assert horizon == pytest.approx(5_000, abs=500)  # sqrt(2 R h / 0.87)


def test_zone_area_of_the_earth() -> None:
    area = rm.zone_area(
        np.array([-90.0]), np.array([90.0]), 360, 6378137.0, 1 / 298.257223563
    )
    assert area[0] == pytest.approx(5.10065621724e14, rel=1e-10)
    sphere = rm.zone_area(np.array([0.0]), np.array([90.0]), 360, 1.0, 0.0)
    assert sphere[0] == pytest.approx(2 * math.pi)


def test_kernels_keep_the_number_of_points() -> None:
    grid = np.zeros((100, 120))
    rm.add_kernels(
        grid,
        np.array([50.2, 40.7]),
        np.array([60.1, 30.0]),
        np.array([1.0, 2.0]),
        radius=60,
        size=3,
        tick=silent,
    )
    assert grid.sum() * 9 == pytest.approx(3, rel=0.002)
    assert grid.max() == pytest.approx(2 * 3 / (math.pi * 3600), rel=0.01)


def test_windows_cover_everything() -> None:
    seen = np.zeros((5, 7), int)
    for top, bottom, left, right in rm.windows(5, 7, 3):
        seen[top:bottom, left:right] += 1
    assert (seen == 1).all()


@pytest.mark.parametrize(
    ("minimum", "maximum", "interval", "base", "expected"),
    [
        (0, 19, 10, 0, [0, 10, 20]),
        (0, 20, 10, 0, [0, 10, 20, 30]),  # the maximum is a limit
        (-25, -5, 10, 0, [-30, -20, -10, 0]),
        (5, 5, 10, 0, [0, 10]),
        (3, 12, 5, 2.5, [2.5, 7.5, 12.5]),
    ],
)
def test_contour_levels(
    minimum: float,
    maximum: float,
    interval: float,
    base: float,
    expected: list[float],
) -> None:
    assert rm.contour_levels(minimum, maximum, interval, base) == expected


def test_contour_levels_hold_every_value() -> None:
    random = np.random.default_rng(1)
    for _ in range(5000):
        ends = random.normal(0, 1000, 2).round(int(random.integers(4)))
        low, high = float(ends.min()), float(ends.max())
        interval = float(random.choice([0.1, 0.3, 1, 2.5, 7, 100]))
        levels = rm.contour_levels(low, high, interval, float(random.normal()))
        assert levels[0] <= low < levels[1]
        assert levels[-2] <= high < levels[-1]


def test_large_circles_need_little_memory() -> None:
    """There was an array for each width of the circle: gigabytes for real rasters."""
    cells = np.random.default_rng(1).random((300, 300))
    halves = rm.footprint(100, "circle")
    for function in (
        lambda: rm.window_sum(cells, halves),
        lambda: rm.focal_extreme(cells, halves, highest=True),
    ):
        tracemalloc.start()
        function()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak < 12 * cells.nbytes


@pytest.mark.parametrize("base", [0, 7, -1e15, 1e17, 1e308, -1e308])
def test_contour_levels_with_a_base_far_away(base: float) -> None:
    """Counting from there never reached the heights."""
    levels = rm.contour_levels(12, 38, 10, base)
    assert levels[0] <= 12 < levels[1]
    assert levels[-2] <= 38 < levels[-1]
    assert np.diff(levels) == pytest.approx(10)
    assert (levels[0] - math.fmod(base, 10)) % 10 == pytest.approx(0)


def test_infinite_numbers_do_not_fit() -> None:
    values, outside = rm.to_type(np.array([1.5, math.inf], "float32"), "float32")
    assert (values[0], outside.tolist()) == (1.5, [False, True])
    values, outside = rm.to_type(np.array([1.5, 1e300]), "float32")
    assert (values[0], outside.tolist()) == (1.5, [False, True])
