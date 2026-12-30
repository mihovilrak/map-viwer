"""Raster analysis: formulas, comparisons, weights and classes."""

from __future__ import annotations

import itertools
import math
import string
from collections.abc import Sequence
from typing import Any

import numexpr
import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._formula import HELP, Formula, parse_formula
from mapviewer.library._raster import (
    BAND,
    CLASSES,
    NAN,
    RESAMPLING,
    YES_NO,
    Layout,
    Reader,
    keep_layout,
    named,
    open_all,
    open_raster,
    write,
)
from mapviewer.library._raster_math import (
    Cells,
    Totals,
    Window,
    fits,
    float_type,
    otsu,
    parse_numbers,
    parse_ranges,
    parse_replacements,
    reclassify,
    replace,
    slice_by,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTER = Port("raster", "raster", help="Raster to process")
RASTERS = Port(
    "rasters", "raster", many=True, help="In the formula: A, B, C... in this order"
)
RESULT = Port("result", "raster")
FORMULA_NAMES = (
    "A, B, C... are the first bands of the rasters, A2 is band 2 of the first one."
    " Bands of the first raster can also be used by name. "
)
_SMALL_MEMORY = 24_000_000
"""Values to hold at the same time when many bands are combined."""


def block_size(count: int) -> int:
    """Return a block size for tools that combine many bands."""
    for size in (2048, 1024, 512):
        if count * size * size <= _SMALL_MEMORY:
            return size
    return 256


# --- formulas


class _Bands:
    """The names that a formula can use, and their cells."""

    def __init__(self, readers: Sequence[Reader]) -> None:
        if len(readers) > len(string.ascii_uppercase):
            raise ToolError("At most 26 rasters can be used in a formula")
        self.source: dict[str, tuple[Reader, int]] = {}
        for letter, reader in zip(string.ascii_lowercase, readers, strict=False):
            self.source[letter] = reader, reader.bands[0]
            for band in reader.bands:
                self.source[f"{letter}{band}"] = reader, band
        names = [text.strip().lower() for text in readers[0].descriptions]
        for band, name in zip(readers[0].bands, names, strict=True):
            if name.isidentifier() and names.count(name) == 1:
                self.source.setdefault(name, (readers[0], band))
        self.variables = {name: f"v{i}" for i, name in enumerate(self.source)}

    def parse(self, text: str) -> Formula:
        return parse_formula(text, self.variables)

    def read(
        self, names: Sequence[str], window: Window
    ) -> tuple[dict[str, Any], Cells]:
        """Return the variables of some names, and where all have data."""
        cells: dict[tuple[int, int], Cells] = {}
        found = {}
        valid = np.ones((window[1] - window[0], window[3] - window[2]), bool)
        for name in names:
            reader, band = self.source[name]
            key = id(reader), band
            if key not in cells:
                cells[key] = reader.read(band, window)
                valid &= ~np.isnan(cells[key])
            found[self.variables[name]] = cells[key]
        return found, valid

    def dtype(self, names: Sequence[str]) -> str:
        return str(np.result_type(*(self.source[name][0].float_type for name in names)))


def evaluate(formula: Formula, variables: dict[str, Any]) -> Cells:
    """Calculate a checked formula."""
    with np.errstate(all="ignore"):
        try:
            return np.asarray(
                numexpr.evaluate(
                    formula.text,
                    local_dict={
                        name: variables[name]
                        for name in variables
                        if name in formula.text
                    },
                    global_dict={},
                )
            )
        except (ValueError, TypeError, KeyError, NotImplementedError) as exc:
            raise ToolError(f"The formula cannot be calculated: {exc}") from exc


@tools.tool(
    "raster_calculator",
    "Raster calculator",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[
        Param(
            "formula",
            "text",
            help=FORMULA_NAMES + HELP + ". Example: (A - B) / (A + B)",
        ),
        Param(
            "resampling",
            "choice",
            "nearest",
            choices=RESAMPLING.choices,
            help="How cells are read if the grids differ; use nearest for classes",
        ),
    ],
)
def raster_calculator(
    context: RunContext, rasters: list[Raster], formula: str, resampling: str
) -> Raster:
    """Calculate a new raster with a formula, cell by cell.

    - ``A`` is the first band of the first raster, ``B`` that of the second, ``A3`` band
      3 of the first. Bands of the first raster can be used by name, if the file has
      names for them.
    - ``where(A > 100, B, 0)`` chooses between two values.
    - The result is empty where a raster in the formula is empty, and where it has no
      value, such as after a division by zero.
    - The result has the cells of the first raster. Conditions such as ``A > 5`` give 1
      or 0, everything else decimal numbers.
    """
    ws = Workspace.of(context)
    with open_all(rasters, context, resampling) as readers:
        bands = _Bands(readers)
        checked = bands.parse(formula)
        names = sorted(checked.names)

        def part(window: Window) -> tuple[Cells, Cells]:
            variables, valid = bands.read(names, window)
            result = np.broadcast_to(evaluate(checked, variables), valid.shape)
            return result, valid & np.isfinite(result)

        layout = YES_NO if checked.condition else Layout(bands.dtype(names))
        return write(
            ws,
            context,
            readers[0].grid,
            layout,
            part,
            name="Calculated raster",
            size=block_size(len(names)),
        )


@tools.tool(
    "conditional_raster",
    "Conditional raster",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[
        Param(
            "condition",
            "text",
            help=FORMULA_NAMES + "Example: A > 100 and B == 3",
        ),
        Param(
            "if_true", "text", "A", help="Value or formula where the condition holds"
        ),
        Param(
            "if_false",
            "text",
            "",
            help="Value or formula for the other cells; leave empty for no data",
        ),
        Param(
            "resampling",
            "choice",
            "nearest",
            choices=RESAMPLING.choices,
            help="How cells are read if the grids differ; use nearest for classes",
        ),
    ],
)
def conditional_raster(
    context: RunContext,
    rasters: list[Raster],
    condition: str,
    if_true: str,
    if_false: str,
    resampling: str,
) -> Raster:
    """Choose between two values or formulas by a condition.

    The formulas work as in the raster calculator. A cell is empty if a raster in the
    condition is empty there, or one in the formula that applies to the cell.
    """
    ws = Workspace.of(context)
    with open_all(rasters, context, resampling) as readers:
        bands = _Bands(readers)
        test = bands.parse(condition)
        choices = [
            _value_or_formula(text, bands) if text.strip() else NAN
            for text in (if_true, if_false)
        ]
        used = set(test.names)
        for choice in choices:
            if isinstance(choice, Formula):
                used |= choice.names

        def part(window: Window) -> tuple[Cells, Cells]:
            variables, valid = bands.read(sorted(test.names), window)
            chosen = np.broadcast_to(evaluate(test, variables), valid.shape) != 0
            results = []
            for choice in choices:
                if isinstance(choice, Formula):
                    more, known = bands.read(sorted(choice.names), window)
                    cells = np.broadcast_to(evaluate(choice, more), valid.shape)
                    results.append(np.where(known, cells.astype(np.float64), np.nan))
                else:
                    results.append(np.full(valid.shape, choice))
            result = np.where(chosen, *results)
            return result, valid & np.isfinite(result)

        return write(
            ws,
            context,
            readers[0].grid,
            Layout(bands.dtype(sorted(used))),
            part,
            name="Conditional raster",
            size=block_size(len(used)),
        )


def _value_or_formula(text: str, bands: _Bands) -> float | Formula:
    try:
        value = float(text)
    except ValueError:
        return bands.parse(text)
    if not math.isfinite(value):
        raise ToolError(f'"{text.strip()}" is not a number')
    return value


# --- one or two rasters


@tools.tool(
    "raster_difference",
    "Raster difference",
    inputs=[
        Port("raster", "raster", help="For example the later date"),
        Port("subtract", "raster", help="Raster to subtract, for example the earlier"),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "subtract_band", "integer", 1, minimum=1, help="Band of the second raster"
        ),
        RESAMPLING,
    ],
)
def raster_difference(
    context: RunContext,
    raster: Raster,
    subtract: Raster,
    band: int,
    subtract_band: int,
    resampling: str,
) -> Raster:
    """Subtract one raster from another.

    The result has the cells of the first raster and is empty where one of them is.
    Positive values mean that the first raster is higher.
    """
    ws = Workspace.of(context)
    with open_all([raster, subtract], context, resampling) as (first, second):
        first.check_band(band)
        second.check_band(subtract_band)
        dtype = str(np.result_type(first.float_type, second.float_type))
        return write(
            ws,
            context,
            first.grid,
            Layout(dtype),
            lambda window: (
                first.read(band, window).astype(np.float64)
                - second.read(subtract_band, window)
            ),
            name=f"{raster.name or 'Raster'} minus {subtract.name or 'raster'}",
        )


COMPARISONS = {
    "greater than": np.greater,
    "greater than or equal to": np.greater_equal,
    "less than": np.less,
    "less than or equal to": np.less_equal,
    "equal to": np.equal,
    "not equal to": np.not_equal,
}


@tools.tool(
    "compare_with_value",
    "Compare with value",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "comparison",
            "choice",
            "greater than",
            choices=tuple(COMPARISONS),
            help="What the cells have to be to get a 1",
        ),
        Param("value", "number", help="Value to compare the cells with"),
    ],
)
def compare_with_value(
    context: RunContext, raster: Raster, band: int, comparison: str, value: float
) -> Raster:
    """Mark cells with 1 if they fulfil a comparison, and with 0 if not.

    Empty cells stay empty.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)

        def part(window: Window) -> tuple[Cells, Cells]:
            values = reader.read(band, window)
            with np.errstate(over="ignore"):
                limit = values.dtype.type(value)  # 0.1 is another number in 32 bit
            return COMPARISONS[comparison](values, limit), ~np.isnan(values)

        return write(
            ws,
            context,
            reader.grid,
            YES_NO,
            part,
            name=f"{raster.name or 'Raster'} {comparison} {value:g}",
        )


# --- weights


WEIGHTED = Port("rasters", "raster", many=True, help="The first one sets the cells")


def _weights(text: str, count: int) -> list[float]:
    weights = parse_numbers(text, "weights")
    if len(weights) != count:
        raise ToolError(f"Enter one weight for each of the {count} rasters")
    return weights


def _weighted(
    readers: Sequence[Reader], weights: Sequence[float], window: Window
) -> Cells:
    total = np.zeros((window[1] - window[0], window[3] - window[2]))
    for reader, weight in zip(readers, weights, strict=True):
        total += reader.read(reader.bands[0], window) * weight
    return total


@tools.tool(
    "weighted_sum",
    "Weighted sum",
    inputs=[WEIGHTED],
    outputs=[RESULT],
    params=[
        Param(
            "weights", "text", help="One number for each raster, with commas between"
        ),
        RESAMPLING,
    ],
)
def weighted_sum(
    context: RunContext, rasters: list[Raster], weights: str, resampling: str
) -> Raster:
    """Multiply rasters by weights and add them up.

    The first band of each raster is used. The result is empty where any raster is.
    """
    ws = Workspace.of(context)
    factors = _weights(weights, len(rasters))
    with open_all(rasters, context, resampling) as readers:
        dtype = str(np.result_type(*(reader.float_type for reader in readers)))
        return write(
            ws,
            context,
            readers[0].grid,
            Layout(dtype),
            lambda window: _weighted(readers, factors, window),
            name="Weighted sum",
        )


@tools.tool(
    "weighted_overlay",
    "Weighted overlay",
    inputs=[WEIGHTED],
    outputs=[RESULT],
    params=[
        Param(
            "weights",
            "text",
            help="Influence of each raster in percent, with commas between; they must"
            " add up to 100",
        ),
        Param(
            "round_result", "boolean", True, help="Round to whole classes; halves go up"
        ),
    ],
)
def weighted_overlay(
    context: RunContext, rasters: list[Raster], weights: str, round_result: bool
) -> Raster:
    """Combine rasters with suitability classes to one map of suitability.

    All rasters need the same scale, such as 1 (poor) to 9 (good): use "Reclassify by
    table" first. The result is the weighted mean on that scale. The first band of each
    raster is used, and the result is empty where any raster is.
    """
    ws = Workspace.of(context)
    factors = _weights(weights, len(rasters))
    if min(factors) < 0 or abs(sum(factors) - 100) > 0.01:
        raise ToolError(f"The weights add up to {sum(factors):g}, not to 100")
    shares = [factor / sum(factors) for factor in factors]
    with open_all(rasters, context) as readers:

        def part(window: Window) -> Cells:
            total = _weighted(readers, shares, window)
            # Weights such as 0.1 are not exact: 2.5 must not become 2.4999...
            return np.floor(total + 0.5 + 1e-9) if round_result else total

        layout = Layout("int32", -(2**31)) if round_result else Layout()
        return write(
            ws, context, readers[0].grid, layout, part, name="Weighted overlay"
        )


# --- classes


def class_layout(values: Sequence[float], source: str | None = None) -> Layout:
    """Return a small type for new values, with room for "no data".

    Args:
        values: All values that can occur.
        source: Type of other values that can occur too.
    """
    used = [v for v in values if not math.isnan(v)]
    if source is None or np.dtype(source).kind != "f":
        for dtype, nodata in (("uint8", 255), ("int16", -32768), ("int32", -(2**31))):
            if source is not None and not np.can_cast(source, dtype):
                continue
            if source is not None and source == dtype:
                continue  # the value for "no data" could be in use
            if all(fits(v, dtype) and v != nodata for v in used):
                return Layout(dtype, nodata)
    exact = all(float(np.float32(v)) == v for v in used)
    if exact and (source is None or float_type(source) == np.float32):
        return Layout("float32")
    return Layout("float64")


@tools.tool(
    "reclassify_by_table",
    "Reclassify by table",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "table",
            "text",
            help="Ranges with their new value: 0:10=1; 10:20=2; 20:=3. The lower limit"
            " belongs to the range, the upper one does not; leave one out for no limit."
            " Write nodata to empty cells",
        ),
        Param(
            "other_values",
            "choice",
            "nodata",
            choices=("nodata", "keep"),
            help="What to do with cells outside of all ranges",
        ),
    ],
)
def reclassify_by_table(
    context: RunContext, raster: Raster, band: int, table: str, other_values: str
) -> Raster:
    """Give new values to ranges of values.

    ``0:10=1`` means: from 0 up to, but not including, 10 becomes 1. Use "Replace
    values" for single values.
    """
    ws = Workspace.of(context)
    ranges = parse_ranges(table)
    keep = other_values == "keep"
    with open_raster(raster) as reader:
        reader.check_band(band)
        source = str(reader.float_type) if reader.scaled else reader.dtype
        layout = class_layout([r[2] for r in ranges], source if keep else None)
        return write(
            ws,
            context,
            reader.grid,
            layout,
            lambda window: reclassify(reader.read(band, window), ranges, keep),
            name=named(raster, "reclassified"),
        )


@tools.tool(
    "replace_values",
    "Replace values",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "replacements",
            "text",
            help="Old and new values: 1=10; 2=20. Write nodata as the new value to"
            " empty cells",
        ),
    ],
)
def replace_values(
    context: RunContext, raster: Raster, band: int, replacements: str
) -> Raster:
    """Exchange single values; all other cells stay as they are.

    All replacements are made at the same time, so 1=2; 2=1 swaps two values. The result
    has the chosen band only.
    """
    ws = Workspace.of(context)
    changes = parse_replacements(replacements)
    with open_raster(raster) as reader:
        reader.check_band(band)
        if reader.scaled:
            layout = Layout("float64")
        else:
            layout = keep_layout(
                [reader],
                context,
                gaps=any(math.isnan(v) for v in changes.values()),
                values=changes.values(),
                descriptions=[reader.descriptions[reader.bands.index(band)]],
            )
        if np.dtype(reader.dtype).kind == "f":
            # 0.1 is another number in 32 bit.
            exact = np.dtype(reader.dtype).type
            changes = {float(exact(old)): new for old, new in changes.items()}
        return write(
            ws,
            context,
            reader.grid,
            layout,
            lambda window: replace(reader.read(band, window), changes),
            name=named(raster, "replaced"),
        )


CLASS_COUNT = Param(
    "classes", "integer", 5, minimum=2, maximum=254, help="Number of classes"
)


def _write_slices(
    context: RunContext, raster: Raster, reader: Reader, band: int, breaks: Cells
) -> Raster:
    for number, (low, high) in enumerate(itertools.pairwise(breaks), 1):
        context.log(f"Class {number}: {low:g} to {high:g}")
    inner = breaks[1:-1]
    return write(
        Workspace.of(context),
        context,
        reader.grid,
        CLASSES,
        lambda window: slice_by(reader.read(band, window), inner.tolist()),
        name=named(raster, "classes"),
    )


@tools.tool(
    "equal_interval_slice",
    "Equal interval slice",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, CLASS_COUNT],
)
def equal_interval_slice(
    context: RunContext, raster: Raster, band: int, classes: int
) -> Raster:
    """Divide the range of values into classes of the same width.

    The classes are numbered from 1; their limits are in the log. A value on a limit
    belongs to the higher class.
    """
    with open_raster(raster) as reader:
        totals = reader.totals(reader.check_band(band), context)
        if not totals.count:
            raise ToolError("The band has no cells with data")
        if totals.minimum == totals.maximum:
            raise ToolError("All cells have the same value")
        breaks = np.linspace(totals.minimum, totals.maximum, classes + 1)
        return _write_slices(context, raster, reader, band, breaks)


@tools.tool(
    "quantile_slice",
    "Quantile slice",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, CLASS_COUNT],
)
def quantile_slice(
    context: RunContext, raster: Raster, band: int, classes: int
) -> Raster:
    """Divide the cells into classes that cover about the same area.

    The classes are numbered from 1; their limits are in the log. Cells of equal value
    are never divided, so classes can differ in size, and there can be fewer of them.
    Rasters with more than 25 million different values are sampled.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        values, counts = _distinct(context, reader, band)
        if len(values) < 2:
            raise ToolError("The band has fewer than two different values")
        ends = np.cumsum(counts)
        # The first value for which more than the share of all cells is below or equal.
        wanted = np.arange(1, classes) / classes * ends[-1]
        inner = values[
            np.searchsorted(ends, wanted, side="right").clip(0, len(values) - 1)
        ]
        inner = np.unique(inner[inner > values[0]])
        breaks = np.concatenate([values[:1], inner, values[-1:]])
        if len(breaks) <= classes:
            context.log(f"Only {len(breaks) - 1} classes are possible", "warning")
        return _write_slices(context, raster, reader, band, breaks)


def _distinct(context: RunContext, reader: Reader, band: int) -> tuple[Cells, Cells]:
    """Return the different values of a band and how often they occur."""
    whole = np.dtype(reader.dtype).kind != "f" and not reader.scaled
    step = 1
    if not whole and reader.grid.cells > 25_000_000:
        step = math.ceil(reader.grid.cells / 25_000_000)
        context.log(f"One of {step} rows is used to find the limits")
    totals = Totals(distinct=True)
    for window in reader.blocks():
        context.check_cancelled()
        cells = reader.read(band, window)
        totals.add(cells[-window[0] % step :: step])
    return totals.values()


@tools.tool(
    "threshold_otsu",
    "Threshold (Otsu)",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND],
)
def threshold_otsu(context: RunContext, raster: Raster, band: int) -> Raster:
    """Split the cells into two groups, 0 (low) and 1 (high), at the best limit.

    Otsu's method makes both groups as uniform as possible. It works well if the
    histogram has two peaks, for example water and land. The limit is in the log.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        totals = reader.totals(reader.check_band(band), context)
        if not totals.count:
            raise ToolError("The band has no cells with data")
        low, high = totals.minimum, totals.maximum
        if low == high:
            raise ToolError("All cells have the same value, so they cannot be split")
        whole = np.dtype(reader.dtype).kind != "f" and not reader.scaled
        if whole and high - low < 4096:
            edges = np.arange(low, high + 2) - 0.5
        else:
            edges = np.linspace(low, high, 1025)
        counts = np.zeros(len(edges) - 1, np.int64)
        for window in reader.blocks():
            context.check_cancelled()
            cells = reader.read(band, window)
            counts += np.histogram(cells[~np.isnan(cells)], edges)[0]
        limit = float(edges[otsu(counts, (edges[:-1] + edges[1:]) / 2) + 1])
        context.log(f"Limit: {limit:g}")

        def part(window: Window) -> tuple[Cells, Cells]:
            values = reader.read(band, window)
            return values > limit, ~np.isnan(values)

        return write(
            ws, context, reader.grid, YES_NO, part, name=named(raster, "threshold")
        )
