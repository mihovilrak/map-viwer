"""Image processing: how the tools treat cells, types and empty cells.

OpenCV knows neither nodata values nor most types of numbers. All image tools
follow the same rules, which are kept here:

- **Empty cells** never have an influence on others. Averages leave them out
  (:func:`box_sum`, :func:`gaussian_mean`), and so do minimum and maximum. Filters
  for changes treat a missing neighbour as if it were equal to the centre
  (:func:`change_filter`), so that no edge appears around a gap. Only functions that
  need a full picture get the nearest value in the empty cells
  (:func:`fill_nearest`). Empty cells stay empty, unless a tool is made to fill them.
  Cells outside of the raster count as empty.
- **Types.** Calculations use 64 bit numbers. A result is rounded and limited to
  what its type can hold; it never wraps around. A result that happens to be the
  nodata value is moved by the smallest possible step (:func:`settle`).
- **8 bit.** Functions that only take values from 0 to 255 get other types stretched
  from the lowest to the highest value (:class:`Scale`), and the log says so.
- **Blocks.** Filters read more cells on each side of a block, so that
  the result does not depend on the blocks. Functions for whole images have a limit.
- **Positions.** OpenCV counts from the centre of the first cell; :func:`to_map`
  converts that to map coordinates.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Callable, Generator, Iterator, Sequence
from typing import Any

import cv2
import numpy as np
import rasterio.features
from scipy import ndimage

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    IN_MEMORY,
    NAN,
    Grid,
    Layout,
    Reader,
    cell_areas,
    keep_layout,
    limits_of,
    metres_per_unit,
    named,
    open_raster,
    write,
)
from mapviewer.library._raster_math import (
    Cells,
    Window,
    focal_median,
    footprint,
    median_of,
    parse_numbers,
    sample,
    windows,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port

# One run must not take all processors of the server, and more threads could change
# the order in which random numbers are used.
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

BLOCK = 2048
"""Cells on each side of a block."""
SMALL_BLOCK = 256
"""The same for :func:`weighted_mean`, which is much faster if it fits in the cache."""
WHOLE = 25_000_000
"""Most cells, of all bands together, for tools that need the whole image."""
_CLASSES = 65_536

RASTER = Port("raster", "raster", help="Image to process")
RESULT = Port("result", "raster")
MASK = Port(
    "raster",
    "raster",
    help="Mask: cells with another value than 0 belong to objects",
)
BANDS = Param(
    "bands",
    "text",
    "",
    help="Numbers of the bands to use, such as 1, 2, 3; all if empty",
)
SEED = Param(
    "seed",
    "integer",
    0,
    minimum=0,
    maximum=2**31 - 1,
    help="Start of the random numbers; the same number gives the same result",
)


def radius_param(maximum: int, default: int = 1) -> Param:
    """Return the setting for the size of a window."""
    return Param(
        "radius",
        "integer",
        default,
        minimum=1,
        maximum=maximum,
        help="Size of the window: cells on each side of the centre; 1 gives 3 by 3",
    )


@contextlib.contextmanager
def opencv() -> Generator[None]:
    """Turn errors of OpenCV into messages for the user."""
    try:
        yield
    except cv2.error as exc:
        reason = " ".join(str(getattr(exc, "err", "") or exc).split())
        raise ToolError(f"The image cannot be processed: {reason}") from exc


# --- input


def check_amounts(reader: Reader) -> None:
    """Refuse classes, whose numbers cannot be mixed.

    Raises:
        ToolError: If the raster has a colour table.
    """
    if reader.colormap:
        raise ToolError(
            f"{reader.name} holds classes with a colour table; their numbers cannot"
            " be processed like brightness"
        )


def chosen_bands(reader: Reader, text: str, count: int | None = None) -> list[int]:
    """Read a list of bands.

    Args:
        reader: The raster.
        text: What the user typed; empty for all bands.
        count: How many are needed; the first ones are taken if the text is empty.

    Raises:
        ToolError: If a band does not exist, is listed twice, or the number is wrong.
    """
    bands = []
    for number in parse_numbers(text, "bands"):
        if number != int(number):
            raise ToolError(f"bands: {number:g} is not the number of a band")
        bands.append(reader.check_band(int(number)))
    bands = bands or reader.bands[:count]
    if len(set(bands)) < len(bands):
        raise ToolError("bands: each band can be used only once")
    if count is not None and len(bands) != count:
        raise ToolError(
            f"This tool needs {count} bands; {reader.name} has {len(reader.bands)}"
            if len(bands) < count and not text.strip()
            else f"bands: choose {count} bands"
        )
    return bands


def names_of(reader: Reader, bands: Sequence[int]) -> list[str]:
    """Return the names of some bands."""
    return [reader.descriptions[reader.bands.index(band)] for band in bands]


def read_bands(
    reader: Reader, bands: Sequence[int], window: Window, pad: int = 0
) -> Cells:
    """Read bands as 64 bit numbers by band, row and column, NaN where empty."""
    return np.stack([reader.read(b, window, pad) for b in bands]).astype(np.float64)


def read_whole(
    reader: Reader, bands: Sequence[int], limit: int = WHOLE
) -> tuple[Cells, Cells]:
    """Read whole bands.

    Returns:
        The values by band, row and column, NaN where empty; and which cells
        have data in all bands.

    Raises:
        ToolError: If they are too large, or have no data.
    """
    reader.grid.limit(max(1, limit // len(bands)))
    cells = read_bands(reader, bands, reader.grid.window)
    valid = ~np.isnan(cells).any(axis=0)
    if not valid.any():
        raise ToolError(f"{reader.name} has no cells with data")
    return cells, valid


def read_mask(reader: Reader, band: int, limit: int = IN_MEMORY) -> tuple[Cells, Cells]:
    """Read a mask.

    Returns:
        Which cells belong to objects (another value than 0), and which have data.
    """
    reader.check_band(band)
    reader.grid.limit(limit)
    data, valid = reader.raw(reader.grid.window, [band])
    if not valid.any():
        raise ToolError(f"{reader.name} has no cells with data")
    return (data[0] != 0) & valid[0], valid[0]


def components(mask: Cells, diagonal: bool) -> tuple[Cells, Cells]:
    """Number the connected groups of cells in a mask.

    Args:
        mask: Which cells to number.
        diagonal: Whether cells that touch at a corner are connected.

    Returns:
        The numbers from 1, 0 elsewhere, in the order of the first cell by rows; and
        for each group its first column, first row, width, height and cells.
    """
    with opencv():
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8 if diagonal else 4, ltype=cv2.CV_32S
        )
    if count < 2:
        return labels, np.zeros((0, 5), np.int32)
    # OpenCV's order depends on its method.
    top = stats[1:, cv2.CC_STAT_TOP]
    first = np.full(count, mask.size, np.int64)
    rows, columns = np.nonzero(mask)
    found = labels[rows, columns]
    starts = rows == stats[found, cv2.CC_STAT_TOP]
    np.minimum.at(first, found[starts], columns[starts])
    order = np.lexsort((first[1:], top))
    numbers = np.zeros(count, np.int32)
    numbers[order + 1] = np.arange(1, count)
    return numbers[labels], stats[1:][order]


def blocks(grid: Grid, context: RunContext) -> Iterator[Window]:
    """Split a raster into windows, and stop if the run is cancelled."""
    for window in windows(grid.height, grid.width, BLOCK):
        context.check_cancelled()
        yield window


def fill_nearest(cells: Cells, valid: Cells) -> Cells:
    """Return cells (by row and column, or with bands first) without gaps.

    Empty cells get the value of the nearest cell with data; 0 if there is none.
    """
    if valid.all():
        return cells
    if not valid.any():
        return np.zeros(cells.shape, cells.dtype)
    index = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    return cells[(..., *index)]


# --- distribution of the values


class Histogram:
    """How often the values of a band occur.

    Exact for 8 and 16 bit numbers. Others are sorted into 65,536 classes, each of
    which stands for the mean of its cells.

    Attributes:
        count: Cells with data.
        low: Lowest value.
        high: Highest value.
        values: Value of each class, increasing.
        counts: Number of cells of each class.
    """

    def __init__(self, reader: Reader, band: int, context: RunContext) -> None:
        """Read a band.

        Raises:
            ToolError: If it has no cells with data.
        """
        self._first, self._step = 0.0, 1.0
        dtype = np.dtype(reader.dtype)
        if dtype.kind in "iu" and dtype.itemsize <= 2 and not reader.scaled:
            self._first = float(np.iinfo(dtype).min)
        else:
            totals = reader.totals(band, context)
            if totals.count:
                self._first = totals.minimum
                self._step = (totals.maximum - totals.minimum) / (_CLASSES - 1)
        counts = np.zeros(_CLASSES, np.int64)
        sums = np.zeros(_CLASSES)
        for window in blocks(reader.grid, context):
            cells = reader.read(band, window)
            found = cells[~np.isnan(cells)].astype(np.float64)
            place = self._class(found)
            counts += np.bincount(place, minlength=_CLASSES)
            sums += np.bincount(place, found - self._first, minlength=_CLASSES)
        used = counts > 0
        if not used.any():
            raise ToolError(f"Band {band} of {reader.name} has no cells with data")
        self.counts = counts[used]
        self.values = sums[used] / self.counts + self._first
        self.count = int(self.counts.sum())
        self.low, self.high = float(self.values[0]), float(self.values[-1])

    def _class(self, values: Cells) -> Cells:
        if not self._step > 0:
            return np.zeros(values.shape, np.int64)
        place = np.rint((values - self._first) / self._step)
        return place.clip(0, _CLASSES - 1).astype(np.int64)

    def quantile(self, share: float) -> float:
        """Return the value below which a share of the cells lies."""
        ends = np.cumsum(self.counts)
        position = share * (self.count - 1)
        lower = math.floor(position)
        upper = min(lower + 1, self.count - 1)
        first, second = self.values[np.searchsorted(ends, [lower, upper], "right")]
        return float(first + (second - first) * (position - lower))

    def translate(self, cells: Cells, results: Cells) -> Cells:
        """Exchange each value for the result of its class; NaN stays."""
        table = np.zeros(_CLASSES)
        table[self._class(self.values)] = results
        empty = np.isnan(cells)
        return np.where(
            empty, np.nan, table[self._class(np.where(empty, self._first, cells))]
        )


@dataclasses.dataclass(slots=True, frozen=True)
class Scale:
    """Stretches values to 0..255.

    Attributes:
        low: Value that becomes 0.
        high: Value that becomes 255.
    """

    low: float
    high: float

    def apply(self, cells: Cells) -> Cells:
        """Return decimal numbers from 0 to 255; NaN stays."""
        if not self.high > self.low:
            return np.where(np.isnan(cells), np.nan, 0.0)
        return ((cells - self.low) / (self.high - self.low) * 255).clip(0, 255)

    def undo(self, cells: Cells) -> Cells:
        """Return the values that belong to numbers from 0 to 255."""
        return cells / 255 * (self.high - self.low) + self.low


def scale_of(reader: Reader, bands: Sequence[int], context: RunContext) -> Scale:
    """Choose how the values of some bands fit into 8 bits; 8 bit values stay.

    Raises:
        ToolError: If the bands have no cells with data.
    """
    if is_bytes(reader):
        return Scale(0, 255)
    low, high = math.inf, -math.inf
    for band in bands:
        totals = reader.totals(band, context)
        if totals.count:
            low, high = min(low, totals.minimum), max(high, totals.maximum)
    if low > high:
        raise ToolError(f"{reader.name} has no cells with data")
    context.log(f"The values from {low:g} to {high:g} are treated as 0 to 255")
    return Scale(low, high)


def is_bytes(reader: Reader) -> bool:
    """Whether the values are whole numbers from 0 to 255."""
    return reader.dtype == "uint8" and not reader.scaled


def tone_range(
    reader: Reader, bands: Sequence[int], context: RunContext
) -> tuple[float, float]:
    """Return black and white: 0 and 255 for 8 bit, else lowest and highest value."""
    scale = scale_of(reader, bands, context)
    return scale.low, scale.high


def to_bytes(cells: Cells) -> Cells:
    """Round numbers from 0 to 255 to 8 bits; empty cells have to be filled."""
    return np.rint(cells).clip(0, 255).astype(np.uint8)


def filled_bytes(
    reader: Reader, bands: Sequence[int], context: RunContext, limit: int = WHOLE
) -> tuple[Cells, Cells]:
    """Read whole bands as 8 bit numbers, with the nearest value in empty cells.

    Returns:
        The numbers by band, row and column, and which cells have data in all.
    """
    check_amounts(reader)
    cells, valid = read_whole(reader, bands, limit)
    cells = scale_of(reader, bands, context).apply(cells)
    return to_bytes(fill_nearest(cells, valid)), valid


# --- output


def like_input(
    reader: Reader,
    context: RunContext,
    bands: Sequence[int] | None = None,
    *,
    gaps: bool = False,
) -> Layout:
    """Choose how to store results on the same scale as the values of the input.

    Args:
        reader: The input.
        context: For the log.
        bands: Bands of the result; all if not given.
        gaps: Whether cells become empty that were not.
    """
    names = names_of(reader, reader.bands if bands is None else bands)
    if reader.scaled:
        return Layout(str(reader.float_type), NAN, descriptions=names)
    whole = np.dtype(reader.dtype).kind != "f"
    if gaps and whole and reader.nodata is None and not reader.colormap:
        # A larger type would spoil photos, so 0 (or the lowest number) becomes free.
        return typed_layout(reader.dtype, names, True, image=reader.is_image)
    return keep_layout([reader], context, gaps=gaps, descriptions=names)


def like_amounts(reader: Reader, names: Sequence[str]) -> Layout:
    """Choose how to store differences between values, which are often 0.

    Whole numbers without a sign are kept if there are no empty cells, or if an
    alpha band marks them. Everything else becomes decimal numbers.
    """
    dtype = np.dtype(reader.dtype)
    if dtype.kind == "u" and not reader.scaled:
        if reader.is_image:
            return Layout(reader.dtype, None, alpha=True, descriptions=names)
        if not reader.has_gaps:
            return Layout(reader.dtype, None, descriptions=names)
    return Layout(str(reader.float_type), NAN, descriptions=names)


def image_layout(reader: Reader, context: RunContext, names: Sequence[str]) -> Layout:
    """Choose how to store numbers from 0 to 255."""
    if is_bytes(reader):
        return dataclasses.replace(
            keep_layout([reader], context, gaps=False, descriptions=names),
            colormap=None,
        )
    return typed_layout(
        "uint8", names, has_empty_cells(reader, context), image=reader.is_image
    )


def typed_layout(
    dtype: str,
    names: Sequence[str],
    empty: bool,
    *,
    nodata: float | None = None,
    image: bool = False,
) -> Layout:
    """Choose how to mark empty cells in a raster of another type than the input.

    Args:
        dtype: Type of the cells.
        names: Names of the bands.
        empty: Whether there are empty cells.
        nodata: Value to mark them, if there is a good one.
        image: Whether the input has an alpha band.
    """
    if np.dtype(dtype).kind == "f":
        return Layout(dtype, NAN if nodata is None else nodata, descriptions=names)
    if not empty:
        return Layout(dtype, None, descriptions=names)
    if dtype in ("uint8", "uint16") and (image or (nodata is None and len(names) >= 3)):
        return Layout(dtype, None, alpha=True, descriptions=names)
    lowest = limits_of(dtype)[0]
    return Layout(dtype, lowest if nodata is None else nodata, descriptions=names)


def has_empty_cells(reader: Reader, context: RunContext) -> bool:
    """Whether a band has cells without data."""
    return reader.has_gaps and any(
        not reader.raw(window)[1].all() for window in blocks(reader.grid, context)
    )


def settle(
    values: Cells, layout: Layout, valid: Cells | None = None
) -> tuple[Cells, Cells]:
    """Convert results to the type of a new raster.

    They are rounded and limited to what the type can hold. One that is the nodata
    value by chance is moved by the smallest possible step, to stay visible.

    Args:
        values: Results; NaN where empty, unless ``valid`` is given.
        layout: How the raster is stored.
        valid: Which cells have data.

    Returns:
        The cells and which of them are valid, as :func:`_raster.write` wants it.
    """
    if valid is None:
        valid = ~np.isnan(values)
    dtype = np.dtype(layout.dtype)
    data = np.where(valid, values, 0)
    if dtype.kind == "f":
        limit = float(np.finfo(dtype).max)
        cells = data.clip(-limit, limit).astype(dtype)
    else:
        info = np.iinfo(dtype)
        if data.dtype.kind == "f":
            # Halves must not depend on tiny differences between blocks.
            data = np.rint(np.round(data, 6))
            low, high = float(info.min), float(info.max)
            cells = np.where((data > low) & (data < high), data, 0).astype(dtype)
            cells[data <= low], cells[data >= high] = info.min, info.max
        else:
            cells = data.clip(info.min, info.max).astype(dtype)
    if layout.nodata is not None and not math.isnan(layout.nodata) and not layout.alpha:
        cells[cells == dtype.type(layout.nodata)] = _next_to(layout.nodata, dtype)
    return cells, valid


def _next_to(nodata: float, dtype: np.dtype[Any]) -> Any:
    """Return the number next to the nodata value, nearer to 0 if possible."""
    if dtype.kind == "f":
        value = dtype.type(nodata)
        return np.nextafter(value, dtype.type(0 if nodata else 1))
    return int(nodata) + (1 if nodata <= 0 else -1)


def write_blocks(
    context: RunContext,
    raster: Raster,
    reader: Reader,
    layout: Layout,
    what: str,
    function: Callable[[Window], Cells],
    *,
    start: float = 0.0,
    size: int | None = None,
) -> Raster:
    """Create a raster from a function that returns the cells of a window.

    Args:
        context: The run.
        raster: The input, for the name of the result.
        reader: The input, for the position of the result.
        layout: How the result is stored.
        what: What was done, for the name.
        function: Returns decimal numbers with NaN where empty.
        start: Progress before the first block.
        size: Cells on each side of a block, at most :data:`BLOCK`.
    """
    return write(
        Workspace.of(context),
        context,
        reader.grid,
        layout,
        lambda window: settle(function(window), layout),
        name=named(raster, what),
        size=min(BLOCK, size or BLOCK),
        start=start,
    )


def write_whole(
    context: RunContext,
    raster: Raster,
    reader: Reader,
    layout: Layout,
    what: str,
    cells: Cells,
    valid: Cells | None = None,
) -> Raster:
    """Create a raster from cells in memory, on the grid of the input.

    The cells are settled, see :func:`settle`.
    """
    ready, filled = settle(cells, layout, valid)

    def part(window: Window) -> tuple[Cells, Cells]:
        area = (..., slice(window[0], window[1]), slice(window[2], window[3]))
        return ready[area], filled[area]

    return write(
        Workspace.of(context),
        context,
        reader.grid,
        layout,
        part,
        name=named(raster, what),
        size=BLOCK,
        start=0.9,
    )


def move_image(
    context: RunContext,
    raster: Raster,
    reader: Reader,
    grid: Grid,
    what: str,
    source: Callable[[Cells, Cells], tuple[Cells, Cells]],
    *,
    smooth: bool = True,
    start: float = 0.5,
) -> Raster:
    """Create a raster whose cells come from other places of an image.

    Args:
        context: The run.
        raster: The image.
        reader: The image.
        grid: Cells of the result.
        what: What was done, for the name.
        source: Gets rows and columns in the result, where 0.5 is the middle of the
            first cell, and returns those in the image.
        smooth: Interpolate between cells; never done for classes.
        start: Progress before the first block.
    """
    height, width = reader.grid.height, reader.grid.width

    def places(window: Window) -> tuple[Cells, Cells, Cells]:
        rows, columns = np.meshgrid(
            np.arange(window[0], window[1]) + 0.5,
            np.arange(window[2], window[3]) + 0.5,
            indexing="ij",
        )
        rows, columns = source(rows, columns)
        with np.errstate(invalid="ignore"):
            inside = (rows >= 0) & (rows <= height) & (columns >= 0)
            inside &= columns <= width
        return rows, columns, inside

    # Black must not become a little brighter if there are no empty cells at all.
    gaps = any(not places(window)[2].all() for window in blocks(grid, context))
    layout = like_input(reader, context, gaps=gaps)
    smooth = smooth and reader.colormap is None

    def part(window: Window) -> tuple[Cells, Cells]:
        rows, columns, inside = places(window)
        result = np.full((len(reader.bands), *rows.shape), np.nan)
        if inside.any():
            top = max(0, int(rows[inside].min()) - 2)
            left = max(0, int(columns[inside].min()) - 2)
            bottom = min(height, int(rows[inside].max()) + 3)
            right = min(width, int(columns[inside].max()) + 3)
            for number, band in enumerate(reader.bands):
                context.check_cancelled()
                result[number][inside] = sample(
                    reader.read(band, (top, bottom, left, right)),
                    rows[inside] - top,
                    columns[inside] - left,
                    smooth,
                )
        return settle(result, layout)

    return write(
        Workspace.of(context),
        context,
        grid,
        layout,
        part,
        name=named(raster, what),
        size=BLOCK,
        start=start,
    )


def filter_image(
    context: RunContext,
    raster: Raster,
    reach: int,
    what: str,
    function: Callable[[Cells], Cells],
) -> Raster:
    """Apply a filter to all bands; the result has the same type.

    Args:
        context: The run.
        raster: The image.
        reach: How far the filter looks, in cells.
        what: What it does, for the name of the result.
        function: Gets the cells by band, row and column, with ``reach`` more on
            each side, and returns as many.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)

        def part(window: Window) -> Cells:
            with opencv():
                cells = function(read_bands(reader, reader.bands, window, reach))
            return trim(cells, reach)

        return write_blocks(
            context, raster, reader, like_input(reader, context), what, part
        )


def filter_band(
    context: RunContext,
    raster: Raster,
    band: int,
    reach: int,
    what: str,
    function: Callable[[Cells], Cells],
) -> Raster:
    """Apply a filter to one band; the result has decimal numbers.

    Args:
        context: The run.
        raster: The image.
        band: Number of the band.
        reach: How far the filter looks, in cells.
        what: What it shows, for the name of the result.
        function: Gets the cells by row and column, with ``reach`` more on each side,
            and returns as many.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        reader.check_band(band)

        def part(window: Window) -> Cells:
            with opencv():
                return trim(
                    function(read_bands(reader, [band], window, reach)[0]), reach
                )

        layout = Layout(str(reader.float_type))
        return write_blocks(context, raster, reader, layout, what, part)


def surround(cells: Cells, reach: int) -> Cells:
    """Add empty cells on each side, for filters on a whole image."""
    sides = [(0, 0)] * (cells.ndim - 2) + [(reach, reach)] * 2
    return np.pad(cells, sides, constant_values=np.nan)


def trim(cells: Cells, reach: int) -> Cells:
    """Remove the cells that were added on each side."""
    return cells[..., reach:-reach, reach:-reach] if reach else cells


# --- windows. Cells near the border of the array are wrong unless it was padded.


def _planes(function: Callable[[Cells], Cells], cells: Cells) -> Cells:
    """Apply a function for one band to each band."""
    if cells.ndim == 2:
        return function(cells)
    return np.stack([function(plane) for plane in cells])


def box_total(cells: Cells, radius: int) -> Cells:
    """Sum the cells in a square window; there must be no empty ones."""
    side = (2 * radius + 1, 2 * radius + 1)
    return _planes(
        lambda plane: cv2.boxFilter(plane, cv2.CV_64F, side, normalize=False), cells
    )


def box_sum(cells: Cells, radius: int) -> tuple[Cells, Cells]:
    """Sum the cells with data in a square window.

    Returns:
        The sums, and the number of cells with data.
    """
    valid = ~np.isnan(cells)
    sums = box_total(np.where(valid, cells, 0.0), radius)
    return sums, np.rint(box_total(valid.astype(np.float64), radius))


def box_mean(cells: Cells, radius: int) -> Cells:
    """Average the cells with data in a square window; empty cells stay empty."""
    sums, counts = box_sum(cells, radius)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isnan(cells), np.nan, sums / counts)


def box_moments(cells: Cells, radius: int) -> tuple[Cells, Cells]:
    """Return mean and variance of the cells with data in a square window."""
    valid = ~np.isnan(cells)
    if not valid.any():
        return cells.copy(), cells.copy()
    # Squares of numbers near 0 are more exact.
    centre = float(cells[valid].mean())
    moved = cells - centre
    mean = box_mean(moved, radius)
    variance = np.maximum(box_mean(moved * moved, radius) - mean * mean, 0)
    return mean + centre, variance


def gaussian_reach(sigma: float) -> int:
    """Return how many cells on each side the bell curve uses."""
    return max(1, math.ceil(4 * sigma))


def gaussian_mean(cells: Cells, sigma: float) -> Cells:
    """Average the cells with data with a bell curve; empty cells stay empty."""
    side = 2 * gaussian_reach(sigma) + 1
    valid = ~np.isnan(cells)

    def blur(plane: Cells) -> Cells:
        return cv2.GaussianBlur(plane, (side, side), sigma)

    sums = _planes(blur, np.where(valid, cells, 0.0))
    weights = _planes(blur, valid.astype(np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(valid, sums / weights, np.nan)


def change_filter(cells: Cells, kernel: Any) -> Cells:
    """Weight the differences between the neighbours and the centre.

    For weights with the sum 0 this is the usual filter. A missing neighbour counts
    as if it were equal to the centre.

    Args:
        cells: One or several bands; empty cells stay empty.
        kernel: Weights by row and column, with an odd number of both.
    """
    weights = np.asarray(kernel, np.float64)
    valid = ~np.isnan(cells)
    if not valid.any():
        return cells.copy()
    centre = float(cells[valid].mean())
    known = np.where(valid, cells - centre, 0.0)

    def weigh(plane: Cells) -> Cells:
        return cv2.filter2D(plane, cv2.CV_64F, weights)

    total = _planes(weigh, known)
    share = _planes(weigh, valid.astype(np.float64))
    return np.where(valid, total - known * share, np.nan)


def median(cells: Cells, radius: int) -> Cells:
    """Return the median of the cells with data in a square window.

    Empty cells stay empty. OpenCV is used where it can be, which is much faster.
    """
    return _planes(lambda plane: _median(plane, radius), cells)


def _median(plane: Cells, radius: int) -> Cells:
    side = 2 * radius + 1
    empty = np.isnan(plane)
    known = np.where(empty, 0, plane)
    small = to_bytes(known) if radius > 2 else known.astype(np.float32)
    if min(plane.shape) < side or not np.array_equal(small, known):
        return focal_median(plane, footprint(radius, "square"))
    result = cv2.medianBlur(small, side).astype(np.float64)
    # OpenCV would count the empty cells. All windows with one are done again.
    near = cv2.dilate(
        np.pad(empty, radius, constant_values=True).astype(np.uint8),
        np.ones((side, side), np.uint8),
    )
    rows, columns = np.nonzero(trim(near, radius).astype(bool) & ~empty)
    view = np.lib.stride_tricks.sliding_window_view(
        np.pad(plane, radius, constant_values=np.nan), (side, side)
    )
    step = max(1, 16_000_000 // side**2)
    for first in range(0, len(rows), step):
        part = slice(first, first + step)
        stack = view[rows[part], columns[part]].reshape(-1, side**2).T
        result[rows[part], columns[part]] = median_of(stack)
    return np.where(empty, np.nan, result)


def extreme(cells: Cells, kernel: Cells, highest: bool) -> Cells:
    """Return the lowest or highest value with data in a window.

    Args:
        cells: One or several bands; empty cells stay empty.
        kernel: Which cells belong to the window, with an odd size.
        highest: Whether to look for the highest value.
    """
    empty = np.isnan(cells)
    nothing = -np.inf if highest else np.inf
    function = cv2.dilate if highest else cv2.erode

    def pick(plane: Cells) -> Cells:
        return function(
            plane, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=nothing
        )

    return np.where(empty, np.nan, _planes(pick, np.where(empty, nothing, cells)))


def steps_in(radius: int, shape: str) -> list[tuple[int, int]]:
    """Return the steps down and right to the cells of a window, with (0, 0).

    Args:
        radius: Cells on each side.
        shape: ``square`` or ``circle``.
    """
    steps = range(-radius, radius + 1)
    return [
        (down, right)
        for down in steps
        for right in steps
        if shape == "square" or down * down + right * right <= radius * radius
    ]


def weighted_mean(
    cells: Cells,
    reach: int,
    steps: Sequence[tuple[int, int]],
    weight: Callable[[Cells, int, int], Cells | float],
    context: RunContext,
) -> Cells:
    """Average neighbours with weights that depend on their values.

    Args:
        cells: Cells by band, row and column with ``reach`` more on each side.
        reach: Those cells.
        steps: Neighbours to use.
        weight: Gets the bands of the neighbours, on the area of the result, and
            the step to them; returns weights by row and column, or for each band.
            Neighbours that are empty do not count, whatever it returns.
        context: To stop if the run is cancelled.

    Returns:
        The averages, without the added cells.
    """
    height, width = cells.shape[1] - 2 * reach, cells.shape[2] - 2 * reach
    total = np.zeros((cells.shape[0], height, width))
    weights = np.zeros(total.shape)
    empty = np.isnan(cells)
    gaps = bool(empty.any())
    filled = np.where(empty, 0.0, cells) if gaps else cells
    for down, right in steps:
        context.check_cancelled()
        top, left = reach + down, reach + right
        area = (..., slice(top, top + height), slice(left, left + width))
        share = np.asarray(weight(cells[area], down, right))
        if gaps:
            share = np.where(empty[area] | np.isnan(share), 0.0, share)
        total += filled[area] * share
        weights += share
    middle = trim(cells, reach)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(weights > 0, total / weights, middle)
    return np.where(np.isnan(middle), np.nan, mean)


# --- positions


def to_map(grid: Grid, columns: Any, rows: Any) -> tuple[Cells, Cells]:
    """Convert positions of OpenCV to map coordinates.

    OpenCV counts from the centre of the first cell, so that 0, 0 is the middle
    of the cell in the corner, and -0.5, -0.5 the corner of the image.
    """
    return grid.centres(np.asarray(rows, np.float64), np.asarray(columns, np.float64))


def cell_metres(grid: Grid) -> tuple[float, float]:
    """Return the true width and height of a cell in the middle, in metres."""
    east, north = metres_per_unit(grid)
    dx, dy = grid.size
    return dx * east, dy * north


def shape_polygons(
    labels: Cells, grid: Grid, *, holes: bool = True
) -> Iterator[tuple[dict[str, Any], int]]:
    """Draw the outline of each group of cells with the same number.

    The outlines follow the edges of the cells. 0 is left out. Cells that touch only
    at a corner give polygons of their own.

    Args:
        labels: Whole numbers.
        grid: Position of the cells.
        holes: Whether the holes of the polygons are kept.
    """
    shapes = rasterio.features.shapes(
        labels.astype(np.int32),
        mask=labels != 0,
        connectivity=4,
        transform=grid.transform,
    )
    for geometry, label in shapes:
        if not holes:
            geometry = {**geometry, "coordinates": geometry["coordinates"][:1]}
        yield geometry, int(label)


def true_areas(labels: Cells, count: int, grid: Grid) -> Cells:
    """Return the square metres of the cells with each number from 1."""
    rows, columns = np.nonzero(labels)
    found = np.bincount(labels[rows, columns], cell_areas(grid)[rows], count + 1)
    return found[1:]
