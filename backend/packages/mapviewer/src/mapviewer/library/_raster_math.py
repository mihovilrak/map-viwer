"""Calculations on raster cells. Needs only NumPy.

Cells are two-dimensional arrays of floating point numbers, rows from north to
south, with NaN where there is no data, unless a function says otherwise. A
window is ``(first row, end row, first column, end column)``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from mapviewer.errors import ToolError

Window = tuple[int, int, int, int]
Cells = np.ndarray[Any, np.dtype[Any]]

CELL_STATISTICS = (
    "mean",
    "minimum",
    "maximum",
    "sum",
    "median",
    "standard deviation",
    "range",
    "count",
)
ZONE_STATISTICS = (
    "count",
    "sum",
    "mean",
    "minimum",
    "maximum",
    "range",
    "standard_deviation",
    "variance",
    "median",
    "majority",
    "minority",
    "variety",
)
NEIGHBOURS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
"""Row and column steps to the 8 neighbours, clockwise from the east."""


def windows(height: int, width: int, size: int = 2048) -> Iterator[Window]:
    """Split a raster into blocks."""
    for row in range(0, height, size):
        for column in range(0, width, size):
            yield (
                row,
                min(row + size, height),
                column,
                min(column + size, width),
            )


def float_type(dtype: Any) -> np.dtype[Any]:
    """Return the smallest usual floating point type that holds all values."""
    dtype = np.dtype(dtype)
    exact = np.can_cast(dtype, np.float32, "safe")
    return np.dtype(np.float32 if exact else np.float64)


def label(value: float) -> str:
    """Return a class value as text, exact for whole numbers."""
    if abs(value) < 1e15 and value == int(value):
        return str(int(value))
    return f"{value:.10g}"


def fits(value: float, dtype: Any) -> bool:
    """Whether a type can hold a value without changing it."""
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        if not math.isfinite(value):
            return True
        return abs(value) <= float(np.finfo(dtype).max)
    if not math.isfinite(value) or value != int(value):
        return False
    info = np.iinfo(dtype)
    return info.min <= int(value) <= info.max


def to_type(values: Cells, dtype: Any) -> tuple[Cells, Cells]:
    """Convert numbers to a type; whole number types are rounded and limited.

    Args:
        values: Numbers, without NaN where it matters.
        dtype: Type to convert to.

    Returns:
        The converted numbers, and where they did not fit.
    """
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        if np.can_cast(values.dtype, dtype):
            return values.astype(dtype), np.isinf(values)
        limit = float(np.finfo(dtype).max)
        outside = np.abs(values) > limit
        return np.clip(values, -limit, limit).astype(dtype), outside
    info = np.iinfo(dtype)
    rounded = values if values.dtype.kind in "iu" else np.rint(values)
    if rounded.dtype.kind == "f":
        # The largest 64 bit numbers cannot be represented as float.
        low, high = float(info.min), float(info.max)
        outside = ~((rounded >= low) & (rounded <= high))
        safe = np.where(outside, 0, rounded).astype(dtype)
        safe[rounded > high] = info.max
        safe[rounded < low] = info.min
        return safe, outside
    lowest, highest = np.iinfo(rounded.dtype).min, np.iinfo(rounded.dtype).max
    low, high = max(info.min, lowest), min(info.max, highest)
    outside = (rounded < low) | (rounded > high)
    return np.clip(rounded, low, high).astype(dtype), outside


# --- areas


def zone_area(
    south: Cells, north: Cells, width: float, axis: float, flattening: float
) -> Cells:
    """Return the area between two latitudes on the ellipsoid.

    Args:
        south: Lower latitudes, in degrees.
        north: Upper latitudes, in degrees.
        width: Difference in longitude, in degrees.
        axis: Semi-major axis, in metres.
        flattening: Flattening of the ellipsoid; 0 for a sphere.
    """
    square = flattening * (2 - flattening)
    polar = axis * axis * (1 - square)
    excentricity = math.sqrt(square)

    def from_equator(latitude: Cells) -> Cells:
        sine = np.sin(np.radians(latitude))
        if excentricity < 1e-9:
            return axis * axis * sine
        return (
            polar
            / 2
            * (
                sine / (1 - square * sine * sine)
                + np.arctanh(excentricity * sine) / excentricity
            )
        )

    return np.abs(from_equator(north) - from_equator(south)) * math.radians(abs(width))


# --- text settings


def split_list(text: str) -> list[str]:
    """Split text at commas, semicolons and line ends."""
    parts = text.replace(";", ",").replace("\n", ",").split(",")
    return [part.strip() for part in parts if part.strip()]


def parse_number(text: str, what: str = "value") -> float:
    """Read a number.

    Raises:
        ToolError: If it is not one.
    """
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise ToolError(f'"{text.strip()}" is not a number ({what})')
    return number


def parse_numbers(text: str, what: str) -> list[float]:
    """Read numbers separated by commas."""
    return [parse_number(part, what) for part in split_list(text)]


def _new_value(text: str) -> float:
    text = text.strip()
    if text.lower() in ("nodata", "empty", "nan"):
        return math.nan
    return parse_number(text, "new value")


def parse_ranges(text: str) -> list[tuple[float, float, float]]:
    """Read ranges such as ``0:10=1; 10:20=2; 20:=nodata``.

    Returns:
        Lower limit (included), upper limit (not included) and new value (NaN
        for no data), sorted.

    Raises:
        ToolError: If the text cannot be read, or ranges overlap.
    """
    ranges = []
    for part in split_list(text):
        limits, equals, new = part.partition("=")
        low, colon, high = limits.partition(":")
        if not equals or not colon:
            raise ToolError(f'"{part}" is not a range; write for example 0:10=1')
        lower = parse_number(low, "lower limit") if low.strip() else -math.inf
        upper = parse_number(high, "upper limit") if high.strip() else math.inf
        if lower >= upper:
            raise ToolError(f'"{part}": the lower limit must be below the upper limit')
        ranges.append((lower, upper, _new_value(new)))
    if not ranges:
        raise ToolError("Enter at least one range, for example 0:10=1")
    ranges.sort(key=lambda item: item[0])
    for before, after in itertools.pairwise(ranges):
        if after[0] < before[1]:
            raise ToolError(
                f"The ranges {before[0]:g}:{before[1]:g} and"
                f" {after[0]:g}:{after[1]:g} overlap"
            )
    return ranges


def parse_replacements(text: str) -> dict[float, float]:
    """Read replacements such as ``1=10; 2=20; 5=nodata``."""
    found: dict[float, float] = {}
    for part in split_list(text):
        old, equals, new = part.partition("=")
        if not equals:
            raise ToolError(f'"{part}" is not a replacement; write for example 1=10')
        value = parse_number(old, "old value")
        if value in found:
            raise ToolError(f"The value {value:g} is listed twice")
        found[value] = _new_value(new)
    if not found:
        raise ToolError("Enter at least one replacement, for example 1=10")
    return found


def reclassify(
    values: Cells, ranges: Sequence[tuple[float, float, float]], keep: bool
) -> Cells:
    """Give the values in each range a new value.

    Args:
        values: Cells.
        ranges: Sorted ranges, from :func:`parse_ranges`.
        keep: Keep values outside of all ranges instead of emptying them.
    """
    lower = np.array([r[0] for r in ranges])
    upper = np.array([r[1] for r in ranges])
    new = np.array([r[2] for r in ranges])
    data = values.astype(np.float64)
    index = np.searchsorted(lower, data, side="right") - 1
    inside = (index >= 0) & ~np.isnan(data)
    index = np.where(inside, index, 0)
    inside &= data < upper[index]
    return np.where(inside, new[index], data if keep else np.nan)


def replace(values: Cells, replacements: dict[float, float]) -> Cells:
    """Exchange single values; all others stay."""
    old = np.array(sorted(replacements))
    new = np.array([replacements[value] for value in old.tolist()])
    data = values.astype(np.float64)
    index = np.searchsorted(old, data).clip(0, len(old) - 1)
    return np.where(old[index] == data, new[index], data)


def slice_by(values: Cells, breaks: Sequence[float]) -> Cells:
    """Number the classes between limits, from 1; the lower limit is included.

    Args:
        values: Cells.
        breaks: Limits between the classes, without the lowest and highest.
    """
    classes = np.searchsorted(np.asarray(breaks, float), values, side="right") + 1.0
    return np.where(np.isnan(values), np.nan, classes)


def otsu(counts: Cells, centres: Cells) -> int:
    """Return the last histogram class of the lower group (Otsu's method).

    Raises:
        ToolError: If fewer than two classes are used.
    """
    weights = counts.astype(np.float64)
    total = weights.sum()
    if np.count_nonzero(weights) < 2:
        raise ToolError("All cells have the same value, so they cannot be split")
    below = np.cumsum(weights)[:-1]
    sums = np.cumsum(weights * centres)
    above = total - below
    with np.errstate(divide="ignore", invalid="ignore"):
        difference = sums[:-1] / below - (sums[-1] - sums[:-1]) / above
        between = np.where((below > 0) & (above > 0), below * above * difference**2, -1)
    # Every split inside a gap of the histogram is equally good; use its middle.
    best = np.flatnonzero(between >= between.max() * (1 - 1e-12))
    first = int(best[0])
    last = first
    while last + 1 < len(between) and weights[last + 1] == 0:
        last += 1
    return (first + last) // 2


# --- moving windows


def footprint(radius: int, shape: str) -> list[int]:
    """Return the half width of a window in each of its rows.

    Args:
        radius: Cells on each side of the centre.
        shape: ``square`` or ``circle``.
    """
    if shape == "square":
        return [radius] * (2 * radius + 1)
    return [
        math.isqrt(radius * radius - offset * offset)
        for offset in range(-radius, radius + 1)
    ]


def _row_sums(values: Cells, half: int) -> Cells:
    """Sum each cell and ``half`` cells on both sides of it."""
    height, width = values.shape
    total = np.zeros((height, width + 2 * half + 1))
    np.cumsum(values, axis=1, out=total[:, half + 1 : half + 1 + width])
    total[:, half + 1 + width :] = total[:, half + width : half + width + 1]
    return total[:, 2 * half + 1 :] - total[:, :width]


def _shifted(offset: int, size: int) -> tuple[slice, slice]:
    """Return where to write and where to read for a shift by some rows."""
    return (
        slice(max(0, -offset), min(size, size - offset)),
        slice(max(0, offset), min(size, size + offset)),
    )


def _by_width(halves: Sequence[int], height: int) -> Iterator[tuple[int, list[int]]]:
    """Group the rows of a window by their width.

    Large circles have hundreds of different widths. Working on one after the other
    needs the memory for one array only.
    """
    radius = len(halves) // 2
    offsets: dict[int, list[int]] = {}
    for offset, half in enumerate(halves, -radius):
        if abs(offset) < height:
            offsets.setdefault(half, []).append(offset)
    yield from offsets.items()


def window_sum(values: Cells, halves: Sequence[int]) -> Cells:
    """Sum the cells in a moving window; cells outside count as 0.

    Args:
        values: Cells without NaN.
        halves: The window, from :func:`footprint`.
    """
    height = values.shape[0]
    radius = len(halves) // 2
    data = values.astype(np.float64)
    if len(set(halves)) == 1:
        return _row_sums(_row_sums(data, halves[0]).T, radius).T
    result = np.zeros(data.shape)
    for half, offsets in _by_width(halves, height):
        rows = _row_sums(data, half)
        for offset in offsets:
            to, source = _shifted(offset, height)
            result[to] += rows[source]
    return result


def focal_count(values: Cells, halves: Sequence[int]) -> Cells:
    """Count the cells with data in a moving window."""
    return np.rint(window_sum(~np.isnan(values), halves))


def focal_mean(values: Cells, halves: Sequence[int]) -> Cells:
    """Average the cells with data in a moving window; empty cells stay empty."""
    valid = ~np.isnan(values)
    if not valid.any():
        return np.full(values.shape, np.nan)
    # Sums of small numbers are more exact.
    centre = float(np.mean(values[valid], dtype=np.float64))
    data = np.where(valid, values.astype(np.float64) - centre, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = window_sum(data, halves) / focal_count(values, halves) + centre
    return np.where(valid, mean, np.nan)


def _row_extremes(values: Cells, half: int, pick: Any) -> Cells:
    """Return the extreme of each cell and ``half`` cells on both sides."""
    height, width = values.shape
    length = 2 * half + 1
    current = np.full((height, width + 2 * half), np.nan, values.dtype)
    current[:, half : half + width] = values
    covered = 1
    while covered < length:
        step = min(covered, length - covered)
        current = pick(current[:, :-step], current[:, step:])
        covered += step
    return current


def focal_extreme(values: Cells, halves: Sequence[int], highest: bool) -> Cells:
    """Return the lowest or highest value in a moving window."""
    pick = np.fmax if highest else np.fmin
    height = values.shape[0]
    radius = len(halves) // 2
    if len(set(halves)) == 1:
        rows = _row_extremes(values, halves[0], pick)
        result = _row_extremes(rows.T, radius, pick).T
    else:
        result = np.full(values.shape, np.nan, values.dtype)
        for half, offsets in _by_width(halves, height):
            rows = _row_extremes(values, half, pick)
            for offset in offsets:
                to, source = _shifted(offset, height)
                result[to] = pick(result[to], rows[source])
    return np.where(np.isnan(values), np.nan, result)


def focal_median(values: Cells, halves: Sequence[int]) -> Cells:
    """Return the median of the cells with data in a moving window."""
    height, width = values.shape
    radius = len(halves) // 2
    side = 2 * radius + 1
    padded = np.pad(values, radius, constant_values=np.nan)
    view = np.lib.stride_tricks.sliding_window_view(padded, (side, side))
    offsets = np.arange(-radius, radius + 1)
    inside = np.abs(offsets)[None, :] <= np.asarray(halves)[:, None]
    result = np.full(values.shape, np.nan, values.dtype)
    rows = max(1, 16_000_000 // (side * side * width))
    for first in range(0, height, rows):
        part = view[first : first + rows][:, :, inside]
        part.sort(axis=-1)  # empty cells come last
        result[first : first + rows] = _sorted_median(part)
    return np.where(np.isnan(values), np.nan, result)


def _sorted_median(part: Cells) -> Cells:
    count = np.count_nonzero(~np.isnan(part), axis=-1)[..., None]
    lower = np.take_along_axis(part, np.maximum(count - 1, 0) // 2, axis=-1)
    upper = np.take_along_axis(
        part, np.minimum(count // 2, part.shape[-1] - 1), axis=-1
    )
    return (lower + (upper - lower) / 2)[..., 0]


def median_of(stack: Cells) -> Cells:
    """Return the median along the first axis, without the empty cells."""
    return _sorted_median(np.sort(np.moveaxis(stack, 0, -1), axis=-1))


def gaussian(values: Cells, sigma: float) -> Cells:
    """Smooth with a bell curve; empty cells stay empty and do not count.

    Args:
        values: Cells.
        sigma: Standard deviation of the curve, in cells.
    """
    radius = gaussian_radius(sigma)
    kernel = np.exp(-0.5 * (np.arange(radius + 1) / sigma) ** 2)
    valid = ~np.isnan(values)
    if not valid.any():
        return np.full(values.shape, np.nan)
    centre = float(np.mean(values[valid], dtype=np.float64))
    total = np.where(valid, values.astype(np.float64) - centre, 0.0)
    weight = valid.astype(np.float64)
    for _axis in range(2):
        total = _convolve_rows(total, kernel).T
        weight = _convolve_rows(weight, kernel).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(valid, total / weight + centre, np.nan)


def gaussian_radius(sigma: float) -> int:
    """Return how many cells on each side the bell curve uses."""
    return max(1, math.ceil(4 * sigma))


def _convolve_rows(values: Cells, half_kernel: Cells) -> Cells:
    """Weight neighbours in the same row with a symmetric kernel."""
    result = values * half_kernel[0]
    width = values.shape[1]
    for offset in range(1, min(len(half_kernel), width)):
        weight = half_kernel[offset]
        result[:, offset:] += weight * values[:, :-offset]
        result[:, :-offset] += weight * values[:, offset:]
    return result


# --- several rasters, several cells


def statistic_of(stack: Cells, statistic: str) -> Cells:
    """Return a statistic along the first axis, without the empty cells."""
    count = np.count_nonzero(~np.isnan(stack), axis=0)
    if statistic == "count":
        return count.astype(np.float64)
    if statistic == "median":
        return median_of(stack)
    if statistic == "minimum":
        return np.fmin.reduce(stack, axis=0)
    if statistic == "maximum":
        return np.fmax.reduce(stack, axis=0)
    if statistic == "range":
        return np.fmax.reduce(stack, axis=0) - np.fmin.reduce(stack, axis=0)
    data = np.where(np.isnan(stack), 0.0, stack.astype(np.float64))
    total = data.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if statistic == "sum":
            return np.where(count > 0, total, np.nan)
        mean = total / count
        if statistic == "mean":
            return mean
        if statistic == "standard deviation":
            squares = np.where(np.isnan(stack), 0.0, (stack - mean) ** 2).sum(axis=0)
            return np.sqrt(squares / count)
    raise ToolError(f"Unknown statistic {statistic}")


def most_common(stack: Cells) -> Cells:
    """Return the most common value along the first axis; the lowest of a tie."""
    data = np.sort(stack, axis=0)
    best = np.full(data.shape[1:], np.nan, data.dtype)
    best_run = np.zeros(data.shape[1:], np.int32)
    run = np.zeros(data.shape[1:], np.int32)
    for index in range(data.shape[0]):
        same = data[index] == data[index - 1] if index else np.zeros(run.shape, bool)
        run = np.where(same, run + 1, 1)
        better = (run > best_run) & ~np.isnan(data[index])
        best_run = np.where(better, run, best_run)
        best = np.where(better, data[index], best)
    return best


def aggregate(values: Cells, factor: int, statistic: str) -> Cells:
    """Combine squares of cells to one; those on the edges can be smaller."""
    height, width = values.shape
    rows, columns = -(-height // factor), -(-width // factor)
    padded = np.pad(
        values,
        ((0, rows * factor - height), (0, columns * factor - width)),
        constant_values=np.nan,
    )
    stack = (
        padded.reshape(rows, factor, columns, factor)
        .transpose(1, 3, 0, 2)
        .reshape(factor * factor, rows, columns)
    )
    if statistic == "most common":
        return most_common(stack)
    result = statistic_of(stack, statistic)
    if statistic == "count":
        return np.where(result > 0, result, np.nan)
    return result


class Totals:
    """Statistics of cells that arrive in parts.

    Attributes:
        count: Cells with data.
        minimum: Lowest value; NaN if there is no cell.
        maximum: Highest value.
        total: Sum of all values.
    """

    def __init__(self, distinct: bool = False) -> None:
        """Start without cells.

        Args:
            distinct: Also count each value, for the median and the like.
        """
        self.count = 0
        self.minimum = math.nan
        self.maximum = math.nan
        self.total = 0.0
        self._mean = 0.0
        self._squares = 0.0
        self._distinct = distinct
        self._parts: list[tuple[Cells, Cells]] = []
        self._waiting = 0

    def add(self, values: Cells) -> None:
        """Add cells of any shape; NaN is left out."""
        data = values[~np.isnan(values)].astype(np.float64)
        if not data.size:
            return
        mean = float(data.mean())
        difference = mean - self._mean
        count = self.count + data.size
        self._squares += float(((data - mean) ** 2).sum())
        self._squares += difference**2 * self.count * data.size / count
        self._mean += difference * data.size / count
        self.count = count
        self.total += float(data.sum())
        self.minimum = float(np.fmin(self.minimum, data.min()))
        self.maximum = float(np.fmax(self.maximum, data.max()))
        if self._distinct:
            found, counts = np.unique(data, return_counts=True)
            self._parts.append((found, counts))
            self._waiting += found.size
            if self._waiting > 4_000_000:
                self.values()

    @property
    def mean(self) -> float:
        """Mean value; NaN if there is no cell."""
        return self._mean if self.count else math.nan

    @property
    def variance(self) -> float:
        """Variance of all cells (not of a sample)."""
        return self._squares / self.count if self.count else math.nan

    def values(self) -> tuple[Cells, Cells]:
        """Return the different values and how often they occur."""
        if not self._parts:
            return np.empty(0), np.empty(0, np.int64)
        if len(self._parts) > 1:
            self._parts = [merge_counts(self._parts)]
        self._waiting = 0
        return self._parts[0]

    def get(self, statistic: str) -> float | None:
        """Return one of :data:`ZONE_STATISTICS`; ``None`` without cells."""
        if statistic == "count":
            return self.count
        if statistic == "variety":
            return len(self.values()[0])
        if not self.count:
            return None
        match statistic:
            case "sum":
                return self.total
            case "mean":
                return self.mean
            case "minimum":
                return self.minimum
            case "maximum":
                return self.maximum
            case "range":
                return self.maximum - self.minimum
            case "variance":
                return self.variance
            case "standard_deviation":
                return math.sqrt(self.variance)
            case "majority":
                values, counts = self.values()
                return float(values[np.argmax(counts)])
            case "minority":
                values, counts = self.values()
                return float(values[np.argmin(counts)])
            case "median":
                return self.quantile(0.5)
        raise ToolError(f"Unknown statistic {statistic}")

    def quantile(self, share: float) -> float:
        """Return a quantile, interpolated between two cells."""
        values, counts = self.values()
        ends = np.cumsum(counts)
        position = share * (self.count - 1)
        low = math.floor(position)
        first = values[np.searchsorted(ends, low, side="right")]
        second = values[
            np.searchsorted(ends, min(low + 1, self.count - 1), side="right")
        ]
        return float(first + (second - first) * (position - low))


def merge_counts(parts: Sequence[tuple[Cells, Cells]]) -> tuple[Cells, Cells]:
    """Add up counts of the same values."""
    values, index = np.unique(
        np.concatenate([part[0] for part in parts]), return_inverse=True
    )
    counts = np.zeros(len(values), parts[0][1].dtype)
    np.add.at(counts, index, np.concatenate([part[1] for part in parts]))
    return values, counts


# --- distance


def distance_transform(
    targets: Cells, height: float, width: float, tick: Callable[[float], None]
) -> tuple[Cells, Cells]:
    """Measure the exact straight distance to the nearest target cell.

    Felzenszwalb and Huttenlocher's lower envelope of parabolas, for many rows
    at the same time.

    Args:
        targets: Which cells are targets.
        height: Size of a cell from north to south.
        width: Size of a cell from west to east.
        tick: Called with the progress, from 0 to 1.

    Returns:
        The distance between cell centres, infinite if there is no target; and
        the flat index of the nearest target, -1 if there is none.
    """
    rows, columns = targets.shape
    index = np.arange(rows, dtype=np.int64)[:, None]
    above = np.maximum.accumulate(np.where(targets, index, -1), axis=0)
    below = np.minimum.accumulate(np.where(targets, index, 2 * rows)[::-1], axis=0)[
        ::-1
    ]
    nearer_above = (above >= 0) & ((index - above <= below - index) | (below >= rows))
    nearest_row = np.where(nearer_above, above, np.where(below < rows, below, -1))
    del above, below, nearer_above
    distance = np.full(targets.shape, np.inf, np.float32)
    nearest = np.full(targets.shape, -1, np.int64)
    for first in range(0, rows, 1024):
        tick(first / rows)
        part = nearest_row[first : first + 1024]
        along = (part - index[first : first + 1024]) * height
        squares = np.where(part >= 0, along * along, np.inf)
        column = _envelope(squares, width)
        if column is None:
            continue
        line = np.arange(len(part))[:, None]
        found = column >= 0
        across = (np.arange(columns) - column) * width
        distance[first : first + 1024] = np.where(
            found, np.sqrt(across * across + squares[line, column]), np.inf
        )
        nearest[first : first + 1024] = np.where(
            found, part[line, column] * columns + column, -1
        )
    return distance, nearest


def _envelope(squares: Cells, width: float) -> Cells | None:
    """Return for each cell the column in its row that is nearest.

    ``squares`` holds the squared distance to the target within each column.
    """
    rows, columns = squares.shape
    if not np.isfinite(squares).any():
        return None
    heights = squares / (width * width)
    centres = np.zeros((rows, columns), np.int64)
    starts = np.zeros((rows, columns))
    used = np.zeros(rows, np.int64)
    for column in range(columns):
        active = np.flatnonzero(np.isfinite(heights[:, column]))
        while active.size:
            last = used[active] - 1
            other = centres[active, last]
            with np.errstate(divide="ignore", invalid="ignore"):
                start = (
                    heights[active, column]
                    + column * column
                    - heights[active, other]
                    - other * other
                ) / (2.0 * (column - other))
            start = np.where(last < 0, -np.inf, start)
            hidden = (last >= 0) & (start <= starts[active, last])
            used[active[hidden]] -= 1
            keep = active[~hidden]
            place = used[keep]
            centres[keep, place] = column
            starts[keep, place] = start[~hidden]
            used[keep] += 1
            active = active[hidden]
    position = np.arange(columns)
    begin = np.where(
        position < used[:, None], np.ceil(starts.clip(0, columns)), columns
    ).astype(np.int64)
    begin[:, 0] = 0
    end = np.concatenate([begin[:, 1:], np.full((rows, 1), columns)], axis=1)
    lengths = end - begin
    empty = used == 0
    lengths[empty] = 0
    lengths[empty, 0] = columns
    centres[empty] = -1
    return np.repeat(centres.ravel(), lengths.ravel()).reshape(rows, columns)


# --- regions


def label_regions(values: Cells, valid: Cells, diagonal: bool) -> tuple[Cells, int]:
    """Number connected cells of equal value.

    Args:
        values: Cells of any type.
        valid: Cells to number.
        diagonal: Whether cells that touch at a corner are connected.

    Returns:
        Numbers from 1, in the order of the first cell; 0 where not valid. And
        how many there are.
    """
    height, width = values.shape
    if not valid.any():
        return np.zeros(values.shape, np.int32), 0
    start = np.ones(values.shape, bool)
    start[:, 1:] = (values[:, 1:] != values[:, :-1]) | (valid[:, 1:] != valid[:, :-1])
    runs = (np.cumsum(start.ravel()) - 1).reshape(height, width)
    count = int(runs[-1, -1]) + 1
    pairs = []
    for shift in (0, 1, -1) if diagonal else (0,):
        upper = (slice(0, height - 1), slice(max(0, -shift), width - max(0, shift)))
        lower = (slice(1, height), slice(max(0, shift), width - max(0, -shift)))
        same = valid[upper] & valid[lower] & (values[upper] == values[lower])
        found = np.stack([runs[upper][same], runs[lower][same]])
        if found.shape[1]:
            new = np.ones(found.shape[1], bool)
            new[1:] = (found[:, 1:] != found[:, :-1]).any(axis=0)
            pairs.append(found[:, new])
    root = np.arange(count)
    if pairs:
        first, second = np.concatenate(pairs, axis=1)
        while True:
            a, b = root[first], root[second]
            differ = a != b
            if not differ.any():
                break
            first, second = first[differ], second[differ]
            a, b = a[differ], b[differ]
            np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
            while True:
                next_root = root[root]
                if np.array_equal(next_root, root):
                    break
                root = next_root
    used = np.zeros(count, bool)
    used[runs[valid]] = True
    numbers = np.zeros(count, np.int32)
    kept = np.unique(root[used])
    numbers[kept] = np.arange(1, len(kept) + 1)
    return np.where(valid, numbers[root][runs], 0), len(kept)


# --- points between cells


def sample(values: Cells, rows: Cells, columns: Cells, smooth: bool) -> Cells:
    """Read values at positions given in cells.

    Args:
        values: Cells.
        rows: Row positions; 0.5 is the centre of the first row.
        columns: Column positions.
        smooth: Interpolate between the four nearest cell centres, using those
            with data, instead of taking the cell the point is in.

    Returns:
        The values; NaN outside, and where the cell of the point is empty.
    """
    height, width = values.shape
    with np.errstate(invalid="ignore"):
        inside = (rows >= 0) & (columns >= 0) & (rows <= height) & (columns <= width)
    result = np.full(rows.shape, np.nan)
    row, column = rows[inside], columns[inside]
    # Points on the last edge belong to the last cell.
    cell_row = np.minimum(row.astype(np.int64), height - 1)
    cell_column = np.minimum(column.astype(np.int64), width - 1)
    exact = values[cell_row, cell_column].astype(np.float64)
    if smooth and exact.size:
        top, left = np.floor(row - 0.5), np.floor(column - 0.5)
        down, right = row - 0.5 - top, column - 0.5 - left
        total, weights = np.zeros(exact.shape), np.zeros(exact.shape)
        for step, share in ((0, 1 - down), (1, down)):
            for side, part in ((0, 1 - right), (1, right)):
                at = values[
                    (top + step).clip(0, height - 1).astype(np.int64),
                    (left + side).clip(0, width - 1).astype(np.int64),
                ].astype(np.float64)
                weight = np.where(np.isnan(at), 0.0, share * part)
                total += np.where(np.isnan(at), 0.0, at) * weight
                weights += weight
        with np.errstate(divide="ignore", invalid="ignore"):
            exact = np.where(np.isnan(exact), np.nan, total / weights)
    result[inside] = exact
    return result


def visible(
    distance: Cells, heights: Cells, eye: float, target: float, curved: bool
) -> Cells:
    """Return which points of a profile are seen from its start.

    Args:
        distance: Metres from the start, increasing from 0.
        heights: Ground height in metres; empty points hide nothing.
        eye: Height of the observer above the ground.
        target: Height of the target above the ground.
        curved: Take the curvature of the earth and normal refraction into
            account.
    """
    ground = heights.astype(np.float64)
    if curved:
        ground = ground - (1 - 0.13) * distance**2 / (2 * 6_371_000.0)
    start = ground[0] + eye
    with np.errstate(divide="ignore", invalid="ignore"):
        terrain = (ground - start) / distance
        wanted = (ground + target - start) / distance
    terrain[0] = -np.inf
    terrain = np.where(np.isnan(terrain), -np.inf, terrain)
    horizon = np.concatenate([[-np.inf], np.maximum.accumulate(terrain)[:-1]])
    seen = wanted >= horizon - 1e-12
    seen[0] = True
    return seen & ~np.isnan(ground)


# --- density


def add_kernels(
    grid: Cells,
    rows: Cells,
    columns: Cells,
    weights: Cells,
    radius: float,
    size: float,
    tick: Callable[[float], None],
) -> None:
    """Add a quartic (biweight) kernel around each point to a grid.

    Every kernel has a volume equal to its weight, so the result is a density
    per square metre.

    Args:
        grid: Changed in place.
        rows: Row positions of the points; 0.5 is the centre of the first row.
        columns: Column positions.
        weights: Weight of each point.
        radius: Metres.
        size: Metres per cell.
        tick: Called with the progress, from 0 to 1.
    """
    height, width = grid.shape
    reach = radius / size
    factor = 3 / (math.pi * radius * radius)
    for number, (row, column, weight) in enumerate(
        zip(rows.tolist(), columns.tolist(), weights.tolist(), strict=True)
    ):
        if number % 1000 == 0:
            tick(number / len(rows))
        top = max(0, math.floor(row - reach))
        left = max(0, math.floor(column - reach))
        bottom = min(height, math.ceil(row + reach) + 1)
        right = min(width, math.ceil(column + reach) + 1)
        if top >= bottom or left >= right:
            continue
        down = (np.arange(top, bottom) + 0.5 - row) / reach
        across = (np.arange(left, right) + 0.5 - column) / reach
        inside = 1 - (down * down)[:, None] - across * across
        np.maximum(inside, 0, out=inside)
        grid[top:bottom, left:right] += weight * factor * inside * inside


def contour_levels(
    minimum: float, maximum: float, interval: float, base: float
) -> list[float]:
    """Return the limits of contour bands that hold every value.

    A band holds the values from its lower limit up to, but not including, its upper
    limit. So the last limit is above the maximum: cells with exactly that value,
    such as a flat summit, would be in no band otherwise.

    Args:
        minimum: Lowest value.
        maximum: Highest value.
        interval: Height of a band.
        base: A limit to count from.
    """
    # Only the rest counts. A base far away would leave no digits for the interval.
    base = math.fmod(base, interval)
    first = math.floor((minimum - base) / interval)
    while base + first * interval > minimum:
        first -= 1
    last = math.floor((maximum - base) / interval) + 1
    while base + last * interval <= maximum:
        last += 1
    return [base + number * interval for number in range(first, last + 1)]
