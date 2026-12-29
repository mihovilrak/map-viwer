"""Raster analysis: more statistics in a moving window."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Sequence

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import change_filter, trim
from mapviewer.library._raster import (
    BAND,
    Layout,
    Reader,
    keep_layout,
    named,
    open_raster,
    write,
)
from mapviewer.library._raster_math import (
    Cells,
    Window,
    focal_extreme,
    focal_mean,
    footprint,
    most_common,
    parse_number,
    window_sum,
)
from mapviewer.library._stacks import RASTER, RESULT, block_size, warn_of_classes
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

SHAPE = Param(
    "shape",
    "choice",
    "square",
    choices=("square", "circle"),
    help="Shape of the window",
)
_FEW = 64
"""Most different values in a block that are counted one after the other."""


def _radius(maximum: int) -> Param:
    return Param(
        "radius",
        "integer",
        1,
        minimum=1,
        maximum=maximum,
        help="Cells on each side of the centre: 1 gives a window of 3 by 3 cells",
    )


def _filter(
    context: RunContext,
    raster: Raster,
    band: int,
    reach: int,
    name: str,
    function: Callable[[Cells], Cells],
    layout: Callable[[Reader], Layout] | None = None,
    *,
    classes: bool = False,
) -> Raster:
    """Apply a function to blocks with some cells more on each side.

    Args:
        context: The run.
        raster: The input.
        band: Number of the band.
        reach: How far the window goes, in cells.
        name: What was done, for the name of the result.
        function: Gets and returns cells; NaN is empty, also outside of the raster.
        layout: How to store the result; decimal numbers of 64 bit if not given.
        classes: Whether the tool is made for classes.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        if not classes:
            warn_of_classes(reader, context)
        chosen = Layout("float64") if layout is None else layout(reader)

        def part(window: Window) -> Cells:
            return trim(function(reader.read(band, window, pad=reach)), reach)

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            chosen,
            part,
            name=named(raster, name),
            size=block_size(4),
        )


def _decimals(reader: Reader) -> Layout:
    return Layout(str(reader.float_type))


# --- sums


@tools.tool(
    "focal_sum",
    "Focal sum",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, _radius(100), SHAPE],
)
def focal_sum(
    context: RunContext, raster: Raster, band: int, radius: int, shape: str
) -> Raster:
    """Add up the cells in the window around each cell.

    For example, the number of people within 5 cells. Empty cells count as nothing and
    stay empty. At the edge of the raster, the window has fewer cells.
    """
    halves = footprint(radius, shape)

    def total(cells: Cells) -> Cells:
        empty = np.isnan(cells)
        return np.where(empty, np.nan, window_sum(np.where(empty, 0, cells), halves))

    return _filter(context, raster, band, radius, "sum", total)


def focal_deviation(cells: Cells, halves: Sequence[int]) -> Cells:
    """Return the standard deviation of the cells with data in a moving window."""
    valid = ~np.isnan(cells)
    if not valid.any():
        return cells
    # Squares of numbers near 0 are more exact.
    moved = cells.astype(np.float64)
    moved = moved - np.rint(np.mean(moved[valid]))
    mean = focal_mean(moved, halves)
    variance = focal_mean(moved * moved, halves) - mean * mean
    low = focal_extreme(cells, halves, highest=False)
    high = focal_extreme(cells, halves, highest=True)
    # Even areas have to be exactly 0, not a rounding error.
    return np.where(low == high, 0, np.sqrt(np.maximum(variance, 0)))


@tools.tool(
    "focal_standard_deviation",
    "Focal standard deviation",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, _radius(100), SHAPE],
)
def focal_standard_deviation(
    context: RunContext, raster: Raster, band: int, radius: int, shape: str
) -> Raster:
    """Show how much the values vary in the window around each cell.

    The result is high at edges and in rough areas, and 0 where all values are equal. It
    is the standard deviation of all cells in the window, not of a sample. Empty cells
    do not count and stay empty.
    """
    halves = footprint(radius, shape)
    return _filter(
        context,
        raster,
        band,
        radius,
        "variation",
        lambda cells: focal_deviation(cells, halves),
        _decimals,
    )


# --- classes


def sorted_windows(
    cells: Cells, halves: Sequence[int], function: Callable[[Cells], Cells]
) -> Cells:
    """Apply a function to the sorted cells of each window.

    Args:
        cells: The cells; empty ones stay empty.
        halves: The window, from :func:`_raster_math.footprint`.
        function: Gets the cells by position in the window, row and column, sorted
            along the first axis with the empty ones last.
    """
    height, width = cells.shape
    radius = len(halves) // 2
    side = 2 * radius + 1
    padded = np.pad(cells, radius, constant_values=np.nan)
    view = np.lib.stride_tricks.sliding_window_view(padded, (side, side))
    offsets = np.arange(-radius, radius + 1)
    inside = np.abs(offsets)[None, :] <= np.asarray(halves)[:, None]
    result = np.full(cells.shape, np.nan)
    rows = max(1, 16_000_000 // (side * side * width))
    for first in range(0, height, rows):
        part = view[first : first + rows][:, :, inside]
        part.sort(axis=-1)
        result[first : first + rows] = function(np.moveaxis(part, -1, 0))
    return np.where(np.isnan(cells), np.nan, result)


def focal_counts(
    cells: Cells, halves: Sequence[int], values: Cells
) -> tuple[Cells, Cells]:
    """Count values in a moving window, one value after the other.

    Returns:
        The most common value, the lowest of a tie; and the number of different ones.
    """
    best = np.full(cells.shape, np.nan)
    most = np.zeros(cells.shape)
    different = np.zeros(cells.shape)
    for value in values.tolist():
        count = np.rint(window_sum(cells == value, halves))
        more = count > most
        best[more] = value
        most[more] = count[more]
        different += count > 0
    empty = np.isnan(cells)
    return np.where(empty, np.nan, best), np.where(empty, np.nan, different)


def _different(part: Cells) -> Cells:
    count = (~np.isnan(part[0])).astype(np.float64)
    return count + np.count_nonzero(part[1:] > part[:-1], axis=0)


def _few_values(cells: Cells) -> Cells | None:
    """Return the different values, or ``None`` if there are many."""
    values = np.unique(cells[~np.isnan(cells)])
    return values if len(values) <= _FEW else None


@tools.tool(
    "focal_majority",
    "Focal majority",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, _radius(10), SHAPE],
)
def focal_majority(
    context: RunContext, raster: Raster, band: int, radius: int, shape: str
) -> Raster:
    """Replace each cell by the most common value in the window around it.

    Made for classes: single cells and narrow parts of another class disappear, and
    borders become smoother. If several values are equally common, the lowest is taken.
    Empty cells do not count and stay empty.
    """
    halves = footprint(radius, shape)

    def majority(cells: Cells) -> Cells:
        values = _few_values(cells)
        if values is None:
            return sorted_windows(cells, halves, most_common)
        return focal_counts(cells, halves, values)[0]

    def layout(reader: Reader) -> Layout:
        name = reader.descriptions[reader.bands.index(band)]
        if reader.scaled:
            return _decimals(reader)
        kept = keep_layout([reader], context, gaps=False, descriptions=[name])
        return kept if band == 1 else dataclasses.replace(kept, colormap=None)

    return _filter(
        context, raster, band, radius, "majority", majority, layout, classes=True
    )


@tools.tool(
    "focal_variety",
    "Focal variety",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, _radius(10), SHAPE],
)
def focal_variety(
    context: RunContext, raster: Raster, band: int, radius: int, shape: str
) -> Raster:
    """Count the different values in the window around each cell.

    Made for classes, for example to find places with many kinds of land cover near each
    other. Empty cells do not count and stay empty.
    """
    halves = footprint(radius, shape)

    def variety(cells: Cells) -> Cells:
        values = _few_values(cells)
        if values is None:
            return sorted_windows(cells, halves, _different)
        return focal_counts(cells, halves, values)[1]

    return _filter(
        context,
        raster,
        band,
        radius,
        "variety",
        variety,
        lambda reader: Layout("int32", -1),
        classes=True,
    )


# --- order


def _counts(part: Cells) -> Cells:
    return np.count_nonzero(~np.isnan(part), axis=0)


@tools.tool(
    "focal_percentile",
    "Focal percentile",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        _radius(10),
        SHAPE,
        Param(
            "percentile",
            "number",
            90,
            minimum=0,
            maximum=100,
            help="Percent of the values in the window that are lower",
        ),
    ],
)
def focal_percentile(
    context: RunContext,
    raster: Raster,
    band: int,
    radius: int,
    shape: str,
    percentile: float,
) -> Raster:
    """Replace each cell by a percentile of the window around it.

    High percentiles are like the maximum, but single wrong cells do not count. Between
    two values the result is interpolated. Empty cells do not count and stay empty.
    Large windows are slow.
    """
    halves = footprint(radius, shape)

    def pick(part: Cells) -> Cells:
        position = percentile / 100 * np.maximum(_counts(part) - 1, 0)
        lower = np.floor(position).astype(np.int64)
        upper = np.ceil(position).astype(np.int64)
        low = np.take_along_axis(part, lower[None], axis=0)[0].astype(np.float64)
        high = np.take_along_axis(part, upper[None], axis=0)[0].astype(np.float64)
        return low + (high - low) * (position - lower)

    return _filter(
        context,
        raster,
        band,
        radius,
        f"percentile {percentile:g}",
        lambda cells: sorted_windows(cells, halves, pick),
        _decimals,
    )


@tools.tool(
    "rank_filter",
    "Rank filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        _radius(10),
        SHAPE,
        Param(
            "rank",
            "integer",
            2,
            minimum=1,
            help="Which value to take: 1 is the first, 2 the second",
        ),
        Param(
            "order",
            "choice",
            "from the lowest",
            choices=("from the lowest", "from the highest"),
            help="Where to start counting",
        ),
    ],
)
def rank_filter(
    context: RunContext,
    raster: Raster,
    band: int,
    radius: int,
    shape: str,
    rank: int,
    order: str,
) -> Raster:
    """Replace each cell by, for example, the second lowest value around it.

    Equal values are counted one by one. If the window has fewer cells with data than
    the rank, which can happen next to empty cells and at the edge of the raster, the
    last one is taken. Empty cells do not count and stay empty.
    """
    halves = footprint(radius, shape)
    size = sum(2 * half + 1 for half in halves)
    if rank > size:
        raise ToolError(f"rank: the window has only {size} cells")

    def pick(part: Cells) -> Cells:
        count = _counts(part)
        place = np.minimum(rank, count) - 1
        if order == "from the highest":
            place = np.maximum(count - rank, 0)
        return np.take_along_axis(part, np.maximum(place, 0)[None], axis=0)[0]

    return _filter(
        context,
        raster,
        band,
        radius,
        f"rank {rank} {order}",
        lambda cells: sorted_windows(cells, halves, pick),
        _decimals,
    )


# --- own weights


def parse_kernel(text: str) -> Cells:
    """Read a matrix with an odd number of rows and columns.

    Raises:
        ToolError: If it is not one.
    """
    lines = [line.strip(" ,") for line in re.split(r"[;\n]", text)]
    rows = [
        [parse_number(part, "weights") for part in re.split(r"[,\s]+", line)]
        for line in lines
        if line
    ]
    if not rows:
        raise ToolError("weights: enter a matrix, such as 0 1 0; 1 4 1; 0 1 0")
    widths = {len(row) for row in rows}
    if len(widths) > 1:
        raise ToolError("weights: all rows need the same number of weights")
    height, width = len(rows), widths.pop()
    if height % 2 == 0 or width % 2 == 0:
        raise ToolError(
            f"weights: {height} rows and {width} columns have no middle; use odd"
            " numbers, if needed with a row or column of 0"
        )
    if max(height, width) > 51:
        raise ToolError("weights: at most 51 rows and columns are possible")
    kernel = np.array(rows)
    if not kernel.any():
        raise ToolError("weights: all weights are 0")
    return kernel


@tools.tool(
    "custom_kernel",
    "Custom kernel",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "weights",
            "text",
            "1 2 1; 2 4 2; 1 2 1",
            help="Weight of each cell in the window: rows separated by semicolons or"
            " new lines, numbers by spaces or commas. North is up",
        ),
        Param(
            "divide_by_sum",
            "boolean",
            True,
            help="Divide the result by the sum of the weights, so that values stay on"
            " the same scale. Not done if the sum is 0",
        ),
    ],
)
def custom_kernel(
    context: RunContext, raster: Raster, band: int, weights: str, divide_by_sum: bool
) -> Raster:
    """Calculate each cell from its neighbours with weights of your own.

    The matrix is laid over the raster with its middle on a cell. All cells under it are
    multiplied by their weight and added up. Positive weights smooth, and weights with
    the sum 0 show changes: -1 0 1 is the difference between east and west.

    An empty neighbour, or one outside of the raster, counts as if it had the value of
    the cell in the middle. Empty cells stay empty.
    """
    kernel = parse_kernel(weights)
    reach = max(kernel.shape) // 2
    total = float(kernel.sum())
    # Weights such as 0.1, 0.2 and -0.3 do not add up to exactly 0.
    if abs(total) < 1e-12 * np.abs(kernel).sum():
        total = 0.0
        if divide_by_sum:
            context.log("The sum of the weights is 0, so nothing is divided")

    def weigh(cells: Cells) -> Cells:
        cells = cells.astype(np.float64)
        result = change_filter(cells, kernel) + cells * total
        return result / total if divide_by_sum and total else result

    return _filter(context, raster, band, reach, "filtered", weigh)
