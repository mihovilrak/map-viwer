"""Raster analysis: comparisons across many rasters, and series over time."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable

import numpy as np
from scipy import special

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    NAN,
    RESAMPLING,
    Layout,
    keep_layout,
    named,
    open_all,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window, most_common
from mapviewer.library._stacks import (
    RESULT,
    SERIES_BAND,
    SKIP_EMPTY,
    TIMES,
    Series,
    block_size,
    open_series,
    parse_times,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTERS = Port("rasters", "raster", many=True, help="The first one sets the cells")
DATES = Port(
    "rasters",
    "raster",
    many=True,
    help="One raster for each time, or one raster with a band for each; the first one"
    " sets the cells",
)
NEAREST = Param(
    "resampling",
    "choice",
    "nearest",
    choices=RESAMPLING.choices,
    help=RESAMPLING.help,
)
COUNTS = Layout("int32", -1)
_POSITIONS = Layout("int32", 0)


def _write(
    context: RunContext,
    series: Series,
    layout: Layout,
    part: Callable[[Window], Cells],
    name: str,
    *,
    values: int | None = None,
) -> Raster:
    """Write a result with the cells of a series.

    Args:
        context: The run.
        series: The input.
        layout: How the result is stored.
        part: Returns the cells of a window.
        name: Name of the result.
        values: How many numbers are held for each cell; found out if not given.
    """
    return write(
        Workspace.of(context),
        context,
        series.grid,
        layout,
        part,
        name=name,
        size=block_size(values or 3 * len(series)),
    )


# --- values across rasters


def quantile_of(stack: Cells, share: float) -> Cells:
    """Return a quantile along the first axis, without the empty cells."""
    data = np.sort(stack, axis=0)  # empty cells come last
    count = np.count_nonzero(~np.isnan(data), axis=0)
    position = share * np.maximum(count - 1, 0)
    lower = np.floor(position).astype(np.int64)
    upper = np.minimum(lower + 1, np.maximum(count - 1, 0))
    first = np.take_along_axis(data, lower[None], axis=0)[0].astype(np.float64)
    second = np.take_along_axis(data, upper[None], axis=0)[0].astype(np.float64)
    return first + (second - first) * (position - lower)


@tools.tool(
    "cell_percentile",
    "Cell percentile",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[
        Param(
            "percentile",
            "number",
            90,
            minimum=0,
            maximum=100,
            help="Percent of the values that are lower: 50 gives the median",
        ),
        SERIES_BAND,
        SKIP_EMPTY,
        RESAMPLING,
    ],
)
def cell_percentile(
    context: RunContext,
    rasters: list[Raster],
    percentile: float,
    band: int,
    skip_empty: bool,
    resampling: str,
) -> Raster:
    """Calculate a percentile for each cell across several rasters.

    High and low percentiles are like maximum and minimum, but single wrong values, such
    as clouds, do not count. Between two values, the result is interpolated.
    """
    with open_series(rasters, band, context, resampling) as series:

        def part(window: Window) -> Cells:
            stack = series.read(window)
            result = quantile_of(stack, percentile / 100)
            if not skip_empty:
                result[np.isnan(stack).any(axis=0)] = np.nan
            return result

        name = f"Percentile {percentile:g} of rasters"
        return _write(context, series, Layout(series.dtype), part, name)


@tools.tool(
    "cell_majority",
    "Cell majority",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[
        Param(
            "tie",
            "choice",
            "lowest value",
            choices=("lowest value", "highest value", "nodata"),
            help="Result if several values are equally common",
        ),
        SERIES_BAND,
        SKIP_EMPTY,
    ],
)
def cell_majority(
    context: RunContext, rasters: list[Raster], tie: str, band: int, skip_empty: bool
) -> Raster:
    """Find the most common value of each cell across several rasters.

    Made for classes, for example the land cover that most of several maps agree on. If
    the cells of the rasters differ, the nearest cell is used.
    """
    with open_series(rasters, band, context) as series:
        readers = list({id(reader): reader for reader, _ in series.layers}.values())
        if any(reader.scaled for reader in readers):
            layout = Layout(series.dtype)
        else:
            layout = keep_layout(readers, context, gaps=True, descriptions=[""])
            first = readers[0]
            if layout.dtype == first.dtype and not layout.alpha:
                layout = dataclasses.replace(layout, colormap=first.colormap)

        def part(window: Window) -> Cells:
            stack = series.read(window)
            lowest = most_common(stack)
            result = lowest
            if tie != "lowest value":
                highest = -most_common(-stack)
                result = highest
                if tie == "nodata":
                    result = np.where(lowest == highest, lowest, np.nan)
            if not skip_empty:
                result = np.where(np.isnan(stack).any(axis=0), np.nan, result)
            return result

        return _write(context, series, layout, part, "Majority of rasters")


@tools.tool(
    "cell_variety",
    "Cell variety",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[SERIES_BAND, SKIP_EMPTY],
)
def cell_variety(
    context: RunContext, rasters: list[Raster], band: int, skip_empty: bool
) -> Raster:
    """Count the different values of each cell across several rasters.

    The result is 1 where all rasters are equal. Made for classes: decimal numbers are
    nearly always different. If the cells of the rasters differ, the nearest cell is
    used.
    """
    with open_series(rasters, band, context) as series:

        def part(window: Window) -> Cells:
            data = np.sort(series.read(window), axis=0)
            count = (~np.isnan(data[0])).astype(np.float64)
            count += np.count_nonzero(data[1:] > data[:-1], axis=0)
            empty = np.isnan(data[0] if skip_empty else data[-1])
            return np.where(empty, np.nan, count)

        return _write(context, series, COUNTS, part, "Variety of rasters")


TIE_POSITION = Param(
    "tie",
    "choice",
    "first",
    choices=("first", "last"),
    help="Which raster to take if several have the same value",
)


def _position(
    context: RunContext,
    rasters: list[Raster],
    band: int,
    skip_empty: bool,
    tie: str,
    resampling: str,
    highest: bool,
) -> Raster:
    with open_series(rasters, band, context, resampling) as series:
        for number, name in enumerate(series.names, 1):
            context.log(f"{number}: {name}")

        def part(window: Window) -> Cells:
            stack = series.read(window)
            if not highest:
                stack = -stack
            empty = np.isnan(stack)
            if tie == "last":
                stack, empty = stack[::-1], empty[::-1]
            place = np.argmax(np.where(empty, -np.inf, stack), axis=0) + 1.0
            if tie == "last":
                place = len(series) + 1 - place
            none = empty.all(axis=0) if skip_empty else empty.any(axis=0)
            return np.where(none, np.nan, place)

        word = "highest" if highest else "lowest"
        return _write(context, series, _POSITIONS, part, f"Raster with the {word}")


@tools.tool(
    "highest_position",
    "Highest position",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[TIE_POSITION, SERIES_BAND, SKIP_EMPTY, RESAMPLING],
)
def highest_position(
    context: RunContext,
    rasters: list[Raster],
    tie: str,
    band: int,
    skip_empty: bool,
    resampling: str,
) -> Raster:
    """Find out which raster has the highest value at each cell.

    The result is the number of the raster in the list, from 1; the log has the names.
    With a raster for each month, for example, it shows the month with the most rain.
    """
    return _position(context, rasters, band, skip_empty, tie, resampling, True)


@tools.tool(
    "lowest_position",
    "Lowest position",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[TIE_POSITION, SERIES_BAND, SKIP_EMPTY, RESAMPLING],
)
def lowest_position(
    context: RunContext,
    rasters: list[Raster],
    tie: str,
    band: int,
    skip_empty: bool,
    resampling: str,
) -> Raster:
    """Find out which raster has the lowest value at each cell.

    The result is the number of the raster in the list, from 1; the log has the names.
    With the cost of several options, for example, it shows the cheapest one.
    """
    return _position(context, rasters, band, skip_empty, tie, resampling, False)


# --- how often something happens


LIMITS = Port(
    "limits",
    "raster",
    optional=True,
    help="Raster with a limit for each cell, instead of one value for all; its first"
    " band is used",
)
VALUE = Param("value", "number", 0, help="Value to compare with")
UNIT = Param(
    "unit",
    "choice",
    "rasters",
    choices=("rasters", "percent"),
    help="Percent is the share of the rasters with data at a cell",
)
OR_EQUAL = Param(
    "or_equal", "boolean", False, help="Also count values that are equal to the limit"
)


def _count(
    context: RunContext,
    rasters: list[Raster],
    limits: Raster | None,
    band: int,
    value: float,
    unit: str,
    resampling: str,
    compare: Callable[[Cells, Cells], Cells],
    name: str,
) -> Raster:
    with open_series(rasters, band, context, resampling, least=1) as series:
        extra = [] if limits is None else [limits]
        with open_all(extra, context, resampling, series.grid) as others:
            exact = np.dtype(series.dtype).type

            def part(window: Window) -> Cells:
                stack = series.read(window)
                # 0.1 is another number in 32 bit.
                with np.errstate(over="ignore"):
                    limit = np.full(stack.shape[1:], np.float64(value).astype(exact))
                for reader in others:
                    limit = reader.read(reader.bands[0], window).astype(exact)
                valid = np.count_nonzero(~np.isnan(stack), axis=0)
                empty = (valid == 0) | np.isnan(limit)
                with np.errstate(invalid="ignore"):
                    count = np.count_nonzero(compare(stack, limit), axis=0)
                result = np.where(empty, np.nan, count)
                if unit == "percent":
                    result = 100 * result / np.maximum(valid, 1)
                return result

            layout = COUNTS if unit == "rasters" else Layout("float32")
            return _write(context, series, layout, part, name)


@tools.tool(
    "count_of_values_equal",
    "Count of values equal",
    inputs=[RASTERS, LIMITS],
    outputs=[RESULT],
    params=[
        VALUE,
        Param(
            "tolerance",
            "number",
            0,
            minimum=0,
            help="Largest difference that still counts as equal",
        ),
        UNIT,
        SERIES_BAND,
        NEAREST,
    ],
)
def count_of_values_equal(
    context: RunContext,
    rasters: list[Raster],
    limits: Raster | None,
    value: float,
    tolerance: float,
    unit: str,
    band: int,
    resampling: str,
) -> Raster:
    """Count in how many rasters each cell has a certain value.

    For example, how often a cell was classified as forest. Rasters without data at a
    cell do not count. Cells where no raster has data, or where the raster with the
    limits is empty, stay empty.
    """

    def equal(stack: Cells, limit: Cells) -> Cells:
        if not tolerance:
            return stack == limit
        # The difference itself is rounded: 0.3 - 0.2 must not be more than 0.1.
        info = np.finfo(stack.dtype)
        error = 4 * info.eps * np.maximum(np.abs(stack), np.abs(limit))
        return np.abs(stack - limit) - error <= min(tolerance, float(info.max))

    return _count(
        context, rasters, limits, band, value, unit, resampling, equal, "Times equal"
    )


@tools.tool(
    "count_of_values_above",
    "Count of values above",
    inputs=[RASTERS, LIMITS],
    outputs=[RESULT],
    params=[VALUE, OR_EQUAL, UNIT, SERIES_BAND, NEAREST],
)
def count_of_values_above(
    context: RunContext,
    rasters: list[Raster],
    limits: Raster | None,
    value: float,
    or_equal: bool,
    unit: str,
    band: int,
    resampling: str,
) -> Raster:
    """Count in how many rasters each cell is above a limit.

    For example, on how many days a temperature was exceeded. Rasters without data at a
    cell do not count. Cells where no raster has data, or where the raster with the
    limits is empty, stay empty.
    """
    compare = np.greater_equal if or_equal else np.greater
    return _count(
        context, rasters, limits, band, value, unit, resampling, compare, "Times above"
    )


@tools.tool(
    "count_of_values_below",
    "Count of values below",
    inputs=[RASTERS, LIMITS],
    outputs=[RESULT],
    params=[VALUE, OR_EQUAL, UNIT, SERIES_BAND, NEAREST],
)
def count_of_values_below(
    context: RunContext,
    rasters: list[Raster],
    limits: Raster | None,
    value: float,
    or_equal: bool,
    unit: str,
    band: int,
    resampling: str,
) -> Raster:
    """Count in how many rasters each cell is below a limit.

    For example, in how many months there was too little rain. Rasters without data at a
    cell do not count. Cells where no raster has data, or where the raster with the
    limits is empty, stay empty.
    """
    compare = np.less_equal if or_equal else np.less
    return _count(
        context, rasters, limits, band, value, unit, resampling, compare, "Times below"
    )


@tools.tool(
    "cell_percent_rank",
    "Cell percent rank",
    inputs=[
        Port("raster", "raster", help="Raster to compare; sets the cells"),
        Port(
            "rasters",
            "raster",
            many=True,
            help="Rasters to compare it with, or one raster with several bands",
        ),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        dataclasses.replace(SERIES_BAND, name="rasters_band"),
        Param(
            "equal_values",
            "choice",
            "count half",
            choices=("count half", "count as lower", "do not count"),
            help="How to treat values of the series that are the same",
        ),
        RESAMPLING,
    ],
)
def cell_percent_rank(
    context: RunContext,
    raster: Raster,
    rasters: list[Raster],
    band: int,
    rasters_band: int,
    equal_values: str,
    resampling: str,
) -> Raster:
    """Show how high the values of a raster are among those of a series, in percent.

    The result is the share of the rasters in the series with a lower value at the same
    cell: 0 means that all are higher, 100 that all are lower. For example, compare the
    vegetation of this year with that of the last 20 years. Rasters of the series
    without data at a cell do not count.
    """
    with (
        open_raster(raster) as reader,
        open_series(
            rasters, rasters_band, context, resampling, reader.grid, least=1
        ) as series,
    ):
        reader.check_band(band)
        weight = {"count half": 0.5, "count as lower": 1.0, "do not count": 0.0}
        dtype = np.result_type(series.dtype, reader.float_type)

        def part(window: Window) -> Cells:
            values = reader.read(band, window).astype(dtype)
            stack = series.read(window).astype(dtype)
            valid = np.count_nonzero(~np.isnan(stack), axis=0)
            lower = np.count_nonzero(stack < values, axis=0)
            same = np.count_nonzero(stack == values, axis=0)
            rank = (lower + weight[equal_values] * same) / np.maximum(valid, 1)
            return np.where((valid == 0) | np.isnan(values), np.nan, 100 * rank)

        name = named(raster, "percent rank")
        return _write(context, series, Layout("float32"), part, name)


# --- changes over time


def fit_lines(stack: Cells, times: Cells, least: int) -> tuple[Cells, ...]:
    """Fit a straight line through the values of each cell (least squares).

    Args:
        stack: Values of 64 bit by layer, row and column; NaN where empty.
        times: Time of each layer.
        least: Cells with fewer values get no line.

    Returns:
        The slope, the value of the line at the first time, the share of the variance
        that it explains (r²), and the probability of such a slope by chance (p) by a
        two-sided t-test.
    """
    t = (times - times.min())[:, None, None]
    valid = ~np.isnan(stack)
    count = np.count_nonzero(valid, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_t = np.where(valid, t, 0).sum(axis=0) / count
        # Differences to the first value found keep more digits.
        base = np.nanmin(np.where(count > 0, stack, 0), axis=0)
        mean_y = np.where(valid, stack - base, 0).sum(axis=0) / count
        dt = np.where(valid, t - mean_t, 0)
        dy = np.where(valid, stack - base - mean_y, 0)
        tt, ty, yy = (dt * dt).sum(axis=0), (dt * dy).sum(axis=0), (dy * dy).sum(axis=0)
        flat = np.fmax.reduce(stack, axis=0) == np.fmin.reduce(stack, axis=0)
        slope = np.where(flat, 0, ty / tt)
        start = base + mean_y - slope * mean_t
        squared = np.where(flat, 0, (ty * ty / (tt * yy)).clip(0, 1))
        freedom = count - 2
        score = np.sqrt(squared * freedom / (1 - squared))
        chance = np.where(freedom > 0, 2 * special.stdtr(freedom, -score), np.nan)
    # All values can be at the same time, if times are repeated.
    none = (count < least) | ~(tt > 0)
    return tuple(
        np.where(none, np.nan, values) for values in (slope, start, squared, chance)
    )


def fit_medians(stack: Cells, times: Cells, least: int) -> tuple[Cells, ...]:
    """Fit a line that single wrong values do not change (Theil-Sen).

    Returns:
        The slope, which is the median of the slopes between all pairs of values, and
        the value of the line at the first time.
    """
    t = times - times.min()
    pairs = [
        (a, b) for a, b in itertools.combinations(range(len(t)), 2) if t[a] != t[b]
    ]
    if not pairs:
        raise ToolError("times: at least two different times are needed")
    first, second = np.array(pairs).T
    slopes = (stack[second] - stack[first]) / (t[second] - t[first])[:, None, None]
    slope = quantile_of(slopes, 0.5)
    valid = ~np.isnan(stack)
    start = quantile_of(stack - slope * t[:, None, None], 0.5)
    none = np.count_nonzero(valid, axis=0) < least
    return tuple(np.where(none, np.nan, values) for values in (slope, start))


@tools.tool(
    "pixel_trend_over_time",
    "Pixel trend over time",
    inputs=[DATES],
    outputs=[RESULT],
    params=[
        TIMES,
        Param(
            "method",
            "choice",
            "least squares",
            choices=("least squares", "Theil-Sen"),
            help="Theil-Sen takes the median of all slopes, so that single wrong values"
            " do not matter; for up to 100 rasters",
        ),
        Param(
            "least_values",
            "integer",
            3,
            minimum=2,
            help="Cells with data in fewer rasters stay empty",
        ),
        SERIES_BAND,
        RESAMPLING,
    ],
)
def pixel_trend_over_time(
    context: RunContext,
    rasters: list[Raster],
    times: str,
    method: str,
    least_values: int,
    band: int,
    resampling: str,
) -> Raster:
    """Fit a straight line through the values of each cell over time.

    The first band is the slope: the change per year for dates, otherwise per unit of
    the times you enter. The second band is the value of the line at the first time.

    With least squares there are two more bands: r_squared, the share of the variation
    that the line explains (1 is a perfect line), and p_value, the probability of such a
    slope if there was no trend (below 0.05 is usually called significant). It is empty
    for two values.
    """
    with open_series(rasters, band, context, resampling) as series:
        moments, unit = parse_times(times, len(series))
        if np.ptp(moments) == 0:
            raise ToolError("times: at least two different times are needed")
        if least_values > len(series):
            raise ToolError(
                f"least_values is {least_values}, but there are only {len(series)}"
                " rasters"
            )
        context.log(f"The slope is the change per {unit}")
        median = method == "Theil-Sen"
        if median and len(series) > 100:
            raise ToolError("Theil-Sen works with up to 100 rasters")
        count = len(series)
        names = ["slope", "start"] + ([] if median else ["r_squared", "p_value"])
        fit = fit_medians if median else fit_lines

        def part(window: Window) -> Cells:
            stack = series.read(window).astype(np.float64)
            return np.stack(fit(stack, moments, least_values))

        return _write(
            context,
            series,
            Layout(series.dtype, NAN, descriptions=names),
            part,
            "Trend",
            values=3 * count * (count - 1) // 2 if median else 8 * count,
        )


def _ranks(stack: Cells) -> Cells:
    """Number the values of each cell by size; equal ones get their mean number."""
    result = np.full(stack.shape, np.nan)
    for index, layer in enumerate(stack):
        lower = np.count_nonzero(stack < layer, axis=0)
        same = np.count_nonzero(stack == layer, axis=0)
        result[index] = np.where(np.isnan(layer), np.nan, lower + (same + 1) / 2)
    return result


def correlate(first: Cells, second: Cells, least: int) -> Cells:
    """Return Pearson's correlation of two series for each cell.

    Args:
        first: Values of 64 bit by layer, row and column; NaN where empty.
        second: As many values.
        least: Cells with fewer pairs stay empty, and those that never change.
    """
    valid = ~(np.isnan(first) | np.isnan(second))
    count = np.count_nonzero(valid, axis=0)
    moved = []
    changes = count >= least
    for stack in (first, second):
        values = np.where(valid, stack, np.nan)
        lowest = np.fmin.reduce(values, axis=0)
        changes &= np.fmax.reduce(values, axis=0) > lowest
        values = np.where(valid, stack - lowest, 0)
        mean = values.sum(axis=0) / np.maximum(count, 1)
        moved.append(np.where(valid, values - mean, 0))
    a, b = moved
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (a * b).sum(axis=0)
        # Two roots, because the product of large numbers could overflow.
        result /= np.sqrt((a * a).sum(axis=0)) * np.sqrt((b * b).sum(axis=0))
    return np.where(changes, result.clip(-1, 1), np.nan)


@tools.tool(
    "pixel_correlation",
    "Pixel correlation",
    inputs=[
        Port(
            "rasters",
            "raster",
            many=True,
            help="First series: several rasters, or one with several bands",
        ),
        Port(
            "others",
            "raster",
            many=True,
            help="Second series, with as many rasters or bands in the same order",
        ),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "method",
            "choice",
            "Pearson",
            choices=("Pearson", "Spearman"),
            help="Pearson measures how well a straight line fits, Spearman only whether"
            " both rise and fall together",
        ),
        Param(
            "least_pairs",
            "integer",
            3,
            minimum=2,
            help="Cells with fewer pairs of values stay empty",
        ),
        SERIES_BAND,
        dataclasses.replace(SERIES_BAND, name="others_band"),
        RESAMPLING,
    ],
)
def pixel_correlation(
    context: RunContext,
    rasters: list[Raster],
    others: list[Raster],
    method: str,
    least_pairs: int,
    band: int,
    others_band: int,
    resampling: str,
) -> Raster:
    """Show how two series are related at each cell, for example rain and vegetation.

    The result is 1 if both always rise and fall together, -1 if one rises when the
    other falls, and near 0 if they are not related. The first raster of one series is
    compared with the first of the other, and so on; pairs without data are left out.
    Cells where one of the series never changes are empty.
    """
    with (
        open_series(rasters, band, context, resampling) as series,
        open_series(
            others, others_band, context, resampling, series.grid
        ) as second_series,
    ):
        if len(series) != len(second_series):
            raise ToolError(
                f"The series have different lengths: {len(series)} and"
                f" {len(second_series)}"
            )
        if least_pairs > len(series):
            raise ToolError(
                f"least_pairs is {least_pairs}, but there are only {len(series)} pairs"
            )

        def part(window: Window) -> Cells:
            first = series.read(window).astype(np.float64)
            second = second_series.read(window).astype(np.float64)
            if method == "Spearman":
                missing = np.isnan(first) | np.isnan(second)
                first = _ranks(np.where(missing, np.nan, first))
                second = _ranks(np.where(missing, np.nan, second))
            return correlate(first, second, least_pairs)

        return _write(
            context,
            series,
            Layout("float32"),
            part,
            "Correlation",
            values=8 * len(series),
        )


def fill_series(
    stack: Cells, times: Cells, method: str, longest: float | None, ends: bool
) -> Cells:
    """Fill the empty cells of a series from the same cell at other times.

    Args:
        stack: Values by layer, row and column, in the order of the times.
        times: Time of each layer, increasing.
        method: ``linear``, ``previous`` or ``nearest``.
        longest: Longest time between the values on both sides, or to the only one.
        ends: Fill the time before the first and after the last value with it.
    """
    count = len(times)
    valid = ~np.isnan(stack)
    index = np.arange(count)[:, None, None]
    before = np.maximum.accumulate(np.where(valid, index, -1), axis=0)
    after = np.minimum.accumulate(np.where(valid, index, count)[::-1], axis=0)[::-1]
    has_before, has_after = before >= 0, after < count
    before, after = before.clip(0), after.clip(None, count - 1)
    low = np.take_along_axis(stack, before, axis=0)
    high = np.take_along_axis(stack, after, axis=0)
    now = times[:, None, None]
    since, until = now - times[before], times[after] - now
    both = has_before & has_after
    if method == "linear":
        share = since / np.where(since + until > 0, since + until, 1)
        inner = low + (high - low) * share
    elif method == "previous":
        inner = low
    else:
        inner = np.where(since <= until, low, high)
    result = np.where(both, inner, np.nan)
    length = np.where(both, since + until, np.where(has_before, since, until))
    if ends:
        result = np.where(has_before & ~has_after, low, result)
        result = np.where(has_after & ~has_before, high, result)
    if longest is not None:
        result = np.where(length > longest, np.nan, result)
    return np.where(valid, stack, result)


@tools.tool(
    "fill_gaps_in_time_series",
    "Fill gaps in time series",
    inputs=[DATES],
    outputs=[Port("result", "raster", many=True)],
    params=[
        TIMES,
        Param(
            "method",
            "choice",
            "linear",
            choices=("linear", "previous", "nearest"),
            help="Linear: on the line between the values before and after. Previous:"
            " the last value stays. Nearest: the value that is nearer in time",
        ),
        Param(
            "longest_gap",
            "number",
            None,
            minimum=0,
            help="Leave longer gaps empty: time between the values on both sides, in"
            " years for dates; empty for no limit",
        ),
        Param(
            "extend",
            "boolean",
            False,
            help="Also fill the time before the first and after the last value, with"
            " that value",
        ),
        SERIES_BAND,
        RESAMPLING,
    ],
)
def fill_gaps_in_time_series(
    context: RunContext,
    rasters: list[Raster],
    times: str,
    method: str,
    longest_gap: float | None,
    extend: bool,
    band: int,
    resampling: str,
) -> list[Raster]:
    """Fill empty cells with values from the same place at other times.

    For example, fill the clouds in a series of satellite images. Cells with data do not
    change, and cells that are always empty stay empty. You get a raster for each input
    with the chosen band as decimal numbers, or one raster with all bands if you gave
    one with several.
    """
    with open_series(rasters, band, context, resampling) as series:
        moments, _ = parse_times(times, len(series))
        order = np.argsort(moments, kind="stable")
        ordered = moments[order]
        if (np.diff(ordered) == 0).any():
            raise ToolError("times: each raster needs a time of its own")
        back = np.argsort(order)
        filled = 0

        def part(window: Window) -> Cells:
            nonlocal filled
            stack = series.read(window)
            result = fill_series(stack[order], ordered, method, longest_gap, extend)
            result = result[back]
            filled += int(np.count_nonzero(np.isnan(stack) & ~np.isnan(result)))
            return result

        single = len({id(reader) for reader, _ in series.layers}) == 1
        name = named(rasters[0], "without gaps") if single else "Series"
        layout = Layout(series.dtype, NAN, descriptions=series.names)
        together = _write(context, series, layout, part, name, values=10 * len(series))
        context.log(f"{filled:,} cells were filled")
    if single:
        return [together]
    ws = Workspace.of(context)
    results = []
    with open_raster(together) as reader:
        for number, raster in enumerate(rasters, 1):

            def one(window: Window, number: int = number) -> Cells:
                return reader.read(number, window)

            results.append(
                write(
                    ws,
                    context,
                    reader.grid,
                    Layout(layout.dtype),
                    one,
                    name=named(raster, "without gaps"),
                    size=block_size(2),
                )
            )
    return results
