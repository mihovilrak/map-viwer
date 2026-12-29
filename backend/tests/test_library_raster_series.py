"""Comparisons across rasters, and series over time."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, bands, cells, dtype_of, file_context, log, same
from mapviewer import Raster, RunContext, ToolError, library, tools
from mapviewer.library import _stacks, raster_series
from scipy import stats

library.load()

Stack = Callable[..., list[Raster]]


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


@pytest.fixture
def stack(make: Maker) -> Stack:
    """Write one raster for each row; the numbers in it are the cells."""

    def _stack(*rows: list[float], dtype: str = "float32", **options: Any) -> Any:
        return [make([row], dtype, **options) for row in rows]

    return _stack


def random_stack(count: int = 7, *, whole: bool = False) -> np.ndarray:
    """Return layers with noise, gaps, and a cell that is always empty."""
    rng = np.random.default_rng(5)
    values = rng.normal(5, 3, (count, 6, 9)).astype(np.float32)
    if whole:
        values = np.rint(values)
    values[rng.random(values.shape) < 0.25] = NAN
    values[:, 0, 0] = NAN
    values[1:, 0, 1] = NAN  # only one value
    values[:, 0, 2] = 4  # always the same
    return values


# --- values across rasters


class TestPercentile:
    @pytest.mark.parametrize("percentile", [0, 12.5, 50, 90, 100])
    def test_like_numpy(self, make: Maker, run: RunContext, percentile: float) -> None:
        values = random_stack()
        rasters = [make(layer) for layer in values]
        result = tools.cell_percentile(rasters, percentile=percentile, context=run)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.nanpercentile(values.astype(float), percentile, axis=0)
        same(result, expected, rtol=1e-6)

    def test_by_hand(self, stack: Stack, run: RunContext) -> None:
        rasters = stack([10, 1], [20, NAN], [40, 3])
        same(tools.cell_percentile(rasters, percentile=75, context=run), [[30, 2.5]])
        strict = tools.cell_percentile(
            rasters, percentile=75, skip_empty=False, context=run
        )
        same(strict, [[30, NAN]])

    def test_bands_of_one_raster(self, make: Maker, run: RunContext) -> None:
        raster = make([[[1]], [[2]], [[9]]], "uint8")
        same(tools.cell_percentile(raster, percentile=50, context=run), [[2]])
        # Of several rasters, one band each is used.
        result = tools.cell_percentile(
            [raster, raster], percentile=50, band=3, context=run
        )
        same(result, [[9]])

    def test_one_band_is_no_series(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="At least 2 rasters"):
            tools.cell_percentile(make([[1]]), context=run)

    @pytest.mark.parametrize("percentile", [-1, 101])
    def test_limits(self, stack: Stack, run: RunContext, percentile: float) -> None:
        with pytest.raises(ToolError, match="percentile: must be"):
            tools.cell_percentile(stack([1], [2]), percentile=percentile, context=run)


class TestMajority:
    rows = ([1, 1, 3, 9, 9], [1, 2, 3, 9, 7], [2, 3, 9, 9, 9])

    @pytest.mark.parametrize(
        ("tie", "expected"),
        [
            ("lowest value", [1, 1, 3, NAN, 7]),
            ("highest value", [1, 3, 3, NAN, 7]),
            ("nodata", [1, NAN, 3, NAN, 7]),
        ],
    )
    def test_ties(self, stack: Stack, run: RunContext, tie: str, expected: Any) -> None:
        rasters = stack(*self.rows, dtype="uint8", nodata=9)
        result = tools.cell_majority(rasters, tie=tie, context=run)
        same(result, [expected])
        assert dtype_of(result) == "uint8"

    def test_empty_counts(self, stack: Stack, run: RunContext) -> None:
        rasters = stack(*self.rows, dtype="uint8", nodata=9)
        result = tools.cell_majority(rasters, skip_empty=False, context=run)
        same(result, [[1, 1, NAN, NAN, NAN]])

    def test_colours_and_types(self, make: Maker, run: RunContext) -> None:
        colours = {1: (255, 0, 0, 255), 2: (0, 255, 0, 255)}
        first = make([[1, 2]], "uint8", colours=colours)
        result = tools.cell_majority(
            [first, make([[1, 2]], "uint8"), make([[2, 2]], "uint8")], context=run
        )
        with _stacks.open_raster(result) as reader:
            assert reader.colormap is not None
            assert reader.colormap[1] == (255, 0, 0, 255)
        wide = tools.cell_majority([first, make([[70_000, 2]], "int32")], context=run)
        same(wide, [[1, 2]])

    def test_every_value_in_use(self, make: Maker, run: RunContext) -> None:
        """No number is left to mark empty cells, so the type grows."""
        raster = make([list(range(256))], "uint8")
        short = make([list(range(256))], "uint8", corner=(500_010, 5_000_000))
        result = tools.cell_majority([raster, raster, short], context=run)
        same(result, [np.arange(256)])


def test_variety(stack: Stack, run: RunContext) -> None:
    rasters = stack([1, 1, 9, 9], [1, 2, 5, 9], [1, 3, 5, 9], dtype="int16", nodata=9)
    same(tools.cell_variety(rasters, context=run), [[1, 3, 1, NAN]])
    result = tools.cell_variety(rasters, skip_empty=False, context=run)
    same(result, [[1, 3, NAN, NAN]])


class TestPosition:
    rows = ([5, 7, NAN, NAN], [8, 7, 2, NAN], [1, 3, 2, NAN])

    @pytest.mark.parametrize(
        ("id_", "tie", "expected"),
        [
            ("highest_position", "first", [2, 1, 2, NAN]),
            ("highest_position", "last", [2, 2, 3, NAN]),
            ("lowest_position", "first", [3, 3, 2, NAN]),
            ("lowest_position", "last", [3, 3, 3, NAN]),
        ],
    )
    def test_ties(
        self, stack: Stack, run: RunContext, id_: str, tie: str, expected: Any
    ) -> None:
        rasters = stack(*self.rows)
        same(tools[id_](rasters, tie=tie, context=run), [expected])
        strict = tools[id_](rasters, tie=tie, skip_empty=False, context=run)
        same(strict, [[*expected[:2], NAN, NAN]])
        assert f"2: {rasters[1].name}" in log(run)

    def test_lowest_number_of_a_type(self, stack: Stack, run: RunContext) -> None:
        rasters = stack([-128, 0], [-127, -128], dtype="int8")
        same(tools.lowest_position(rasters, context=run), [[1, 2]])
        same(tools.highest_position(rasters, context=run), [[2, 1]])

    def test_infinite_values_are_empty(self, stack: Stack, run: RunContext) -> None:
        rasters = stack([-np.inf, 1], [-1e30, np.inf])
        same(tools.highest_position(rasters, context=run), [[2, 1]])

    def test_other_grid(self, make: Maker, run: RunContext) -> None:
        fine = make([[2, 2, 2, 2]])
        coarse = make([[1, 5]], size=20)
        rasters = [fine, coarse]
        nearest = tools.highest_position(rasters, resampling="nearest", context=run)
        same(nearest, [[1, 1, 2, 2]])
        # Interpolated: 1, 2, 4, 5.
        smooth = tools.highest_position(rasters, tie="last", context=run)
        same(smooth, [[1, 2, 2, 2]])


class TestCounts:
    rows = ([1.5, 0.1, 7, NAN], [2.5, 0.1, NAN, NAN], [3.5, 0.2, NAN, NAN])

    @pytest.mark.parametrize(
        ("id_", "options", "expected"),
        [
            ("count_of_values_above", {"value": 2.5}, [1, 0, 1, NAN]),
            ("count_of_values_above", {"value": 2.5, "or_equal": True}, [2, 0, 1, NAN]),
            ("count_of_values_above", {"value": 0.1}, [3, 1, 1, NAN]),
            ("count_of_values_below", {"value": 2.5}, [1, 3, 0, NAN]),
            ("count_of_values_below", {"value": 2.5, "or_equal": True}, [2, 3, 0, NAN]),
            ("count_of_values_equal", {"value": 0.1}, [0, 2, 0, NAN]),
            ("count_of_values_equal", {"value": 0.1, "tolerance": 0.1}, [0, 3, 0, NAN]),
            ("count_of_values_equal", {"value": 2.5, "tolerance": 1}, [3, 0, 0, NAN]),
        ],
    )
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_values(
        self,
        stack: Stack,
        run: RunContext,
        id_: str,
        options: dict[str, Any],
        expected: list[float],
        dtype: str,
    ) -> None:
        rasters = stack(*self.rows, dtype=dtype)
        same(tools[id_](rasters, **options, context=run), [expected])
        share = tools[id_](rasters, **options, unit="percent", context=run)
        valid = np.array([3, 3, 1, 1])
        same(share, [100 * np.array(expected) / valid], rtol=1e-6)

    @pytest.mark.parametrize(
        ("id_", "expected"),
        [
            ("count_of_values_above", [1, 0, NAN]),
            ("count_of_values_below", [0, 1, NAN]),
            ("count_of_values_equal", [1, 1, NAN]),
        ],
    )
    def test_limits_from_a_raster(
        self, stack: Stack, make: Maker, run: RunContext, id_: str, expected: Any
    ) -> None:
        rasters = stack([5, 6, 7], [6, 7, 8], dtype="uint8")
        limits = make([[5, 7, 0]], "int16", nodata=0)
        result = tools[id_](rasters, limits, value=1000, context=run)
        same(result, [expected])

    def test_one_raster(self, make: Maker, run: RunContext) -> None:
        result = tools.count_of_values_above(make([[1, -1]]), context=run)
        same(result, [[1, 0]])


class TestPercentRank:
    @pytest.mark.parametrize(
        ("equal", "kind"),
        [
            ("count half", "mean"),
            ("count as lower", "weak"),
            ("do not count", "strict"),
        ],
    )
    def test_like_scipy(
        self, make: Maker, run: RunContext, equal: str, kind: Any
    ) -> None:
        values = random_stack(whole=True)
        raster = make(values[2])
        result = cells(
            tools.cell_percent_rank(
                raster, [make(v) for v in values], equal_values=equal, context=run
            )
        )
        for row, column in np.ndindex(result.shape):
            series = values[:, row, column]
            series = series[~np.isnan(series)]
            wanted = NAN
            if not np.isnan(values[2, row, column]):
                wanted = stats.percentileofscore(series, values[2, row, column], kind)
            np.testing.assert_allclose(result[row, column], wanted, rtol=1e-6)

    def test_series_without_data(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 1]])
        series = make([[[NAN, 0]], [[NAN, 2]], [[NAN, 3]]])
        result = tools.cell_percent_rank(raster, series, context=run)
        same(result, [[NAN, 100 / 3]], rtol=1e-6)


# --- time


class TestTimes:
    def test_numbers_and_dates(self) -> None:
        times, unit = _stacks.parse_times("2018; 2020.5", 2)
        assert (times.tolist(), unit) == ([2018, 2020.5], "unit of time")
        times, unit = _stacks.parse_times("2023-01-01, 2024-01-01", 2)
        assert times[1] - times[0] == pytest.approx(365 / 365.2425)
        assert unit == "year"
        assert _stacks.parse_times(" ", 3)[0].tolist() == [1, 2, 3]
        assert _stacks.parse_times("-3, -1", 2)[0].tolist() == [-3, -1]

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("1, 2", "2 were entered for 3"),
            ("1, 2, x", "not a number"),
            ("2024-13-01, 2024-01-01, 2025-01-01", "not a date"),
            ("2024, 2024-01-01, 2025-01-01", "not a date"),
            ("1, nan, 3", "not a number"),
        ],
    )
    def test_wrong_times(self, text: str, message: str) -> None:
        with pytest.raises(ToolError, match=message):
            _stacks.parse_times(text, 3)


class TestTrend:
    def test_like_linregress(self, make: Maker, run: RunContext) -> None:
        values = random_stack(8)
        times = np.array([2010, 2011, 2013, 2014.5, 2015, 2019, 2020, 2021])
        result = bands(
            tools.pixel_trend_over_time(
                [make(layer, "float64") for layer in values],
                times=", ".join(map(str, times)),
                context=run,
            )
        )
        assert result.shape[0] == 4
        for row, column in np.ndindex(values.shape[1:]):
            series = values[:, row, column].astype(float)
            valid = ~np.isnan(series)
            wanted = [NAN] * 4
            if valid.sum() >= 3:
                fit = stats.linregress(times[valid] - 2010, series[valid])
                wanted = [fit.slope, fit.intercept, fit.rvalue**2, fit.pvalue]
                if np.ptp(series[valid]) == 0:
                    wanted = [0, 4, 0, 1]
            np.testing.assert_allclose(
                result[:, row, column], wanted, rtol=1e-9, atol=1e-12
            )

    def test_like_theilslopes(self, make: Maker, run: RunContext) -> None:
        values = random_stack(8)
        times = np.array([3, 1, 4, 1.5, 5, 9, 2, 6])
        result = bands(
            tools.pixel_trend_over_time(
                make(values, "float64"),
                times=", ".join(map(str, times)),
                method="Theil-Sen",
                least_values=2,
                context=run,
            )
        )
        assert result.shape[0] == 2
        for row, column in np.ndindex(values.shape[1:]):
            series = values[:, row, column].astype(float)
            valid = ~np.isnan(series)
            wanted = [NAN] * 2
            if valid.sum() >= 2:
                fit = stats.theilslopes(series[valid], times[valid] - 1, method="joint")
                wanted = [fit.slope, fit.intercept]
            np.testing.assert_allclose(
                result[:, row, column], wanted, rtol=1e-9, atol=1e-12
            )

    def test_an_outlier_does_not_change_theil_sen(
        self, stack: Stack, run: RunContext
    ) -> None:
        rasters = stack([1], [2], [300], [4], [5])
        result = tools.pixel_trend_over_time(rasters, method="Theil-Sen", context=run)
        np.testing.assert_allclose(bands(result)[:, 0, 0], [1, 1])

    def test_dates_give_changes_per_year(self, stack: Stack, run: RunContext) -> None:
        rasters = stack([0], [365], [365 + 366], dtype="float64")
        result = tools.pixel_trend_over_time(
            rasters, times="2023-01-01, 2024-01-01, 2025-01-01", context=run
        )
        slope, start, squared, chance = bands(result)[:, 0, 0]
        assert slope == pytest.approx(365.2425)
        assert start == pytest.approx(0, abs=1e-9)
        assert (squared, chance) == pytest.approx((1, 0), abs=1e-6)
        assert "per year" in log(run)

    def test_two_values(self, stack: Stack, run: RunContext) -> None:
        rasters = stack([1, 1], [3, NAN], [NAN, NAN])
        strict = tools.pixel_trend_over_time(rasters, context=run)
        assert np.isnan(bands(strict)).all()
        result = tools.pixel_trend_over_time(rasters, least_values=2, context=run)
        same(result, [[2, NAN]])
        # A line always goes through two points: that says nothing about chance.
        same(result, [[NAN, NAN]], band=4)

    @pytest.mark.parametrize("method", ["least squares", "Theil-Sen"])
    def test_repeated_times(self, stack: Stack, run: RunContext, method: str) -> None:
        rasters = stack([1, 1], [2, 2], [5, NAN])
        result = tools.pixel_trend_over_time(
            rasters, times="1, 1, 3", method=method, least_values=2, context=run
        )
        # The second cell only has values from one moment.
        same(result, [[1.75, NAN]])
        with pytest.raises(ToolError, match="two different times"):
            tools.pixel_trend_over_time(rasters, times="2,2,2", context=run)

    def test_large_numbers_that_hardly_change(
        self, stack: Stack, run: RunContext
    ) -> None:
        rasters = stack([1e9], [1e9 + 1], [1e9 + 2], dtype="float64")
        result = tools.pixel_trend_over_time(rasters, context=run)
        np.testing.assert_allclose(bands(result)[:, 0, 0], [1, 1e9, 1, 0], atol=1e-9)

    def test_wrong_settings(self, stack: Stack, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="least_values is 4"):
            tools.pixel_trend_over_time(
                stack([1], [2], [3]), least_values=4, context=run
            )
        with pytest.raises(ToolError, match="up to 100"):
            tools.pixel_trend_over_time(
                make(np.ones((101, 1, 1))), method="Theil-Sen", context=run
            )


class TestCorrelation:
    @pytest.mark.parametrize("method", ["Pearson", "Spearman"])
    def test_like_scipy(self, make: Maker, run: RunContext, method: str) -> None:
        first = random_stack(8, whole=method == "Spearman")
        rng = np.random.default_rng(8)
        second = np.nan_to_num(first) * 0.5 + rng.normal(0, 2, first.shape)
        second = np.rint(second) if method == "Spearman" else second
        second[:, 1, 1] = -first[:, 1, 1]
        second[2] = NAN
        result = cells(
            tools.pixel_correlation(
                make(first, "float64"),
                [make(layer, "float64") for layer in second],
                method=method,
                context=run,
            )
        )
        function = stats.pearsonr if method == "Pearson" else stats.spearmanr
        for row, column in np.ndindex(result.shape):
            a, b = first[:, row, column].astype(float), second[:, row, column]
            valid = ~np.isnan(a) & ~np.isnan(b)
            wanted = NAN
            if valid.sum() >= 3 and np.ptp(a[valid]) > 0:
                wanted = function(a[valid], b[valid]).statistic
            np.testing.assert_allclose(result[row, column], wanted, atol=1e-6)
        assert result[1, 1] == pytest.approx(-1)

    def test_monotone_but_not_straight(self, stack: Stack, run: RunContext) -> None:
        first, second = stack([1], [2], [3], [4]), stack([1], [10], [100], [1000])
        spearman = tools.pixel_correlation(
            first, second, method="Spearman", context=run
        )
        same(spearman, [[1]])
        pearson = tools.pixel_correlation(first, second, context=run)
        # By hand: 1.5 * 999 + 0.5 * 90 = 1543.5 over the roots of 5 and 724807.
        assert cells(pearson)[0, 0] == pytest.approx(
            1543.5 / np.sqrt(5 * (1010101 - 1111**2 / 4)), rel=1e-6
        )

    def test_few_pairs_and_no_change(self, stack: Stack, run: RunContext) -> None:
        first = stack([1, 1], [2, 1], [NAN, 1])
        second = stack([5, 1], [3, 2], [4, 3])
        same(tools.pixel_correlation(first, second, context=run), [[NAN, NAN]])
        two = tools.pixel_correlation(first, second, least_pairs=2, context=run)
        same(two, [[-1, NAN]])

    def test_huge_numbers(self, stack: Stack, run: RunContext) -> None:
        first = stack([1e150], [2e150], [3e150], dtype="float64")
        same(tools.pixel_correlation(first, first, context=run), [[1]])

    def test_wrong_series(self, stack: Stack, run: RunContext) -> None:
        three, two = stack([1], [2], [3]), stack([1], [2])
        with pytest.raises(ToolError, match="different lengths: 3 and 2"):
            tools.pixel_correlation(three, two, context=run)
        with pytest.raises(ToolError, match="only 2 pairs"):
            tools.pixel_correlation(two, two, context=run)


class TestGaps:
    series = np.array([NAN, 10, NAN, NAN, 40, 50, NAN])

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({}, [NAN, 10, 20, 30, 40, 50, NAN]),
            ({"extend": True}, [10, 10, 20, 30, 40, 50, 50]),
            ({"method": "previous"}, [NAN, 10, 10, 10, 40, 50, NAN]),
            ({"method": "nearest"}, [NAN, 10, 10, 40, 40, 50, NAN]),
            ({"longest_gap": 2}, [NAN, 10, NAN, NAN, 40, 50, NAN]),
            ({"longest_gap": 3}, [NAN, 10, 20, 30, 40, 50, NAN]),
            (
                {"longest_gap": 1, "extend": True},
                [10, 10, NAN, NAN, 40, 50, 50],
            ),
            (
                {"times": "0, 1, 2, 6, 11, 12, 13"},
                [NAN, 10, 13, 25, 40, 50, NAN],
            ),
            (
                {"times": "0, 1, 5, 6, 11, 12, 13", "method": "nearest"},
                # At 6 both are 5 away: the earlier one is taken.
                [NAN, 10, 10, 10, 40, 50, NAN],
            ),
        ],
    )
    def test_methods(
        self, stack: Stack, run: RunContext, options: dict[str, Any], expected: Any
    ) -> None:
        rasters = stack(*([value, 1, NAN] for value in self.series))
        results = tools.fill_gaps_in_time_series(rasters, **options, context=run)
        assert len(results) == 7
        for result, raster, value in zip(results, rasters, expected, strict=True):
            same(result, [[value, 1, NAN]], rtol=1e-6)
            assert result.name == f"{raster.name} without gaps"
        filled = np.isfinite(expected).sum() - np.isfinite(self.series).sum()
        assert f"{filled} cells were filled" in log(run)

    def test_order_of_the_times_does_not_matter(
        self, stack: Stack, run: RunContext
    ) -> None:
        rasters = stack([30], [NAN], [10])
        results = tools.fill_gaps_in_time_series(
            rasters, times="2024-01-03, 2024-01-02, 2024-01-01", context=run
        )
        assert [cells(r)[0, 0] for r in results] == [30, 20, 10]

    def test_bands_stay_together(self, make: Maker, run: RunContext) -> None:
        raster = make(
            [[[1, 9]], [[9, 9]], [[3, 7]]], "uint8", nodata=9, names=("a", "b", "c")
        )
        [result] = tools.fill_gaps_in_time_series(raster, context=run)
        np.testing.assert_allclose(bands(result), [[[1, NAN]], [[2, NAN]], [[3, 7]]])
        with _stacks.open_raster(result) as reader:
            assert reader.descriptions == ["a", "b", "c"]

    def test_times_have_to_differ(self, stack: Stack, run: RunContext) -> None:
        with pytest.raises(ToolError, match="a time of its own"):
            tools.fill_gaps_in_time_series(stack([1], [2]), times="1, 1", context=run)


def test_ranks() -> None:
    values = np.array([3, 1, 3, NAN, 2], float)[:, None, None]
    ranks = raster_series._ranks(values)[:, 0, 0]
    np.testing.assert_array_equal(ranks, [3.5, 1, 3.5, NAN, 2])
