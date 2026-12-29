"""Raster analysis: more ways to make classes."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._images import Histogram, box_sum
from mapviewer.library._raster import (
    BAND,
    CLASSES,
    YES_NO,
    Field,
    Layout,
    cell_areas,
    named,
    open_all,
    open_raster,
    store_table,
    write,
)
from mapviewer.library._raster_math import (
    Cells,
    Window,
    gaussian,
    reclassify,
    replace,
    slice_by,
)
from mapviewer.library._stacks import RASTER, RESULT, block_size, warn_of_classes
from mapviewer.library.attribute_numbers import natural_limits
from mapviewer.library.raster_algebra import CLASS_COUNT, class_layout
from mapviewer.postgis import Workspace, unique_name
from mapviewer.tools import Param, Port, tools

_STEPS = 2000
"""Most different values that natural breaks are calculated from."""
_COMBINATIONS = 100_000


# --- rules from a table


def _read_rules(
    ws: Workspace, rules: Table, start: str, end: str | None, new: str
) -> list[tuple[float, float, float]]:
    """Return lower limit, upper limit and new value of each rule, sorted.

    Raises:
        ToolError: If a field does not hold numbers, or rules contradict each other.
    """
    fields = [start, new] if end is None else [start, end, new]
    for field in fields:
        if not ws.column(rules, field).is_number:
            raise ToolError(f'The field "{field}" does not hold numbers')
    query = sql.SQL("SELECT {} FROM {} AS t ORDER BY t.fid").format(
        sql.SQL(", ").join(
            sql.SQL("{}::double precision").format(identifier("t", field))
            for field in fields
        ),
        ws.relation(rules),
    )
    with ws.connection() as conn:
        rows = conn.execute(query, {}).fetchall()
    found = []
    for row in rows:
        low, high = row[0], row[-2] if end is not None else row[0]
        value = math.nan if row[-1] is None else row[-1]
        if end is None:
            if low is None or math.isnan(low):
                raise ToolError(f'A row has no value in "{start}"')
        else:
            low = -math.inf if low is None or math.isnan(low) else low
            high = math.inf if high is None or math.isnan(high) else high
            if low >= high:
                raise ToolError(
                    f"The rule from {low:g} to {high:g} is empty: its start must be"
                    " below its end"
                )
        if math.isinf(value):
            raise ToolError(f'The field "{new}" has an infinite value')
        found.append((low, high, value))
    if not found:
        raise ToolError(f"{rules.name or 'The table'} has no rows")
    found.sort(key=lambda rule: rule[:2])
    for before, after in itertools.pairwise(found):
        if end is None and before[0] == after[0]:
            raise ToolError(f"The value {before[0]:g} is listed twice")
        if end is not None and after[0] < before[1]:
            raise ToolError(
                f"The rules {before[0]:g} to {before[1]:g} and {after[0]:g} to"
                f" {after[1]:g} overlap"
            )
    return found


@tools.tool(
    "reclassify_by_layer",
    "Reclassify by layer",
    inputs=[RASTER, Port("rules", "table", help="Table with a rule in each row")],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "from_field",
            "field",
            help="Field with the lower limit of each range, or with single values",
        ),
        Param(
            "to_field",
            "field",
            None,
            help="Field with the upper limit; leave empty if the rules are for single"
            " values",
        ),
        Param("value_field", "field", help="Field with the new value"),
        Param(
            "other_values",
            "choice",
            "nodata",
            choices=("nodata", "keep"),
            help="What to do with cells that no rule is for",
        ),
    ],
)
def reclassify_by_layer(
    context: RunContext,
    raster: Raster,
    rules: Table,
    band: int,
    from_field: str,
    to_field: str | None,
    value_field: str,
    other_values: str,
) -> Raster:
    """Give new values to cells, by rules in a table.

    With two limits, a rule is for values from the lower limit up to, but not including,
    the upper limit. An empty limit means no limit. Without the field for the upper
    limit, a rule is for one value. An empty new value empties the cells.

    Use "Reclassify by table" or "Replace values" to type the rules instead.
    """
    ws = Workspace.of(context)
    found = _read_rules(ws, rules, from_field, to_field, value_field)
    context.log(f"{len(found)} rules")
    keep = other_values == "keep"
    with open_raster(raster) as reader:
        reader.check_band(band)
        source = str(reader.float_type) if reader.scaled else reader.dtype
        layout = class_layout([rule[2] for rule in found], source if keep else None)
        exact = reader.float_type.type
        single = {float(exact(low)): new for low, _, new in found}

        def part(window: Window) -> Cells:
            values = reader.read(band, window)
            if to_field is not None:
                return reclassify(values, found, keep)
            result = replace(values, single)
            if keep:
                return result
            return np.where(np.isin(values, list(single)), result, np.nan)

        return write(
            ws,
            context,
            reader.grid,
            layout,
            part,
            name=named(raster, "reclassified"),
            size=block_size(4),
        )


# --- limits from the values


@tools.tool(
    "threshold_adaptive",
    "Threshold (adaptive)",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "radius",
            "integer",
            10,
            minimum=1,
            maximum=250,
            help="Size of the surroundings: cells on each side; take more than the size"
            " of the objects you look for",
        ),
        Param(
            "method",
            "choice",
            "mean",
            choices=("mean", "bell curve"),
            help="Mean: all cells in a square count the same. Bell curve: near cells"
            " count more; its standard deviation is half the radius",
        ),
        Param(
            "offset",
            "number",
            0,
            help="How much higher than its surroundings a cell must be to get 1; lower"
            " numbers than 0 give more cells",
        ),
    ],
)
def threshold_adaptive(
    context: RunContext,
    raster: Raster,
    band: int,
    radius: int,
    method: str,
    offset: float,
) -> Raster:
    """Mark cells with 1 if they are higher than their surroundings, and others with 0.

    One limit for the whole raster, as in "Threshold (Otsu)", fails if one side is
    brighter than the other, such as a scan with a shadow or hills with uneven light.
    Here every cell is compared with the mean of the cells around it. Empty cells do not
    count and stay empty.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        warn_of_classes(reader, context)
        reach = radius if method == "mean" else 2 * radius

        def part(window: Window) -> tuple[Cells, Cells]:
            cells = reader.read(band, window, pad=reach).astype(np.float64)
            valid = ~np.isnan(cells)
            if method == "mean":
                sums, counts = box_sum(cells, radius)
                limit = sums / np.maximum(counts, 1) + offset
            else:
                limit = gaussian(cells, radius / 2) + offset
            # Sums of decimal numbers are not exact; even areas must stay 0.
            tolerance = 1e-9 * np.abs(cells[valid]).max(initial=0)
            with np.errstate(invalid="ignore"):
                above = cells - limit > tolerance
            inner = (slice(reach, -reach), slice(reach, -reach))
            return above[inner], valid[inner]

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            YES_NO,
            part,
            name=named(raster, "above surroundings"),
            size=block_size(6),
        )


@tools.tool(
    "natural_breaks_slice",
    "Natural breaks slice",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, CLASS_COUNT],
)
def natural_breaks_slice(
    context: RunContext, raster: Raster, band: int, classes: int
) -> Raster:
    """Divide the values into classes with the limits in the gaps between them (Jenks).

    The values in each class differ from their mean as little as possible. The classes
    are numbered from 1; their limits are in the log. If there are more than 2,000
    different values, they are put into 2,000 steps to find the limits.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        warn_of_classes(reader, context)
        found = Histogram(reader, band, context)
        values, counts = _in_steps(found.values, found.counts)
        if len(values) < 2:
            raise ToolError("The band has fewer than two different values")
        if len(values) < classes:
            context.log(f"There are only {len(values)} different values", "warning")
            classes = len(values)
        context.progress(0.4)
        starts = natural_limits(values.tolist(), counts.tolist(), classes)
        place = np.searchsorted(values, starts)
        limits = ((values[place - 1] + values[place]) / 2).tolist()
        for number, (low, high) in enumerate(
            itertools.pairwise([found.low, *limits, found.high]), 1
        ):
            context.log(f"Class {number}: {low:g} to {high:g}")
        return write(
            Workspace.of(context),
            context,
            reader.grid,
            CLASSES,
            lambda window: slice_by(reader.read(band, window), limits),
            name=named(raster, "natural breaks"),
            size=block_size(3),
            start=0.5,
        )


def _in_steps(values: Cells, counts: Cells) -> tuple[Cells, Cells]:
    """Combine near values if there are too many; each step gets its mean."""
    if len(values) <= _STEPS:
        return values, counts
    share = (values - values[0]) / (values[-1] - values[0])
    step = (share * _STEPS).astype(np.int64).clip(0, _STEPS - 1)
    number = np.bincount(step, counts)
    used = number > 0
    # Differences to the first value keep more digits.
    total = np.bincount(step, counts * (values - values[0]))
    return total[used] / number[used] + values[0], number[used]


# --- combinations


def _encode(columns: Sequence[Cells]) -> tuple[Cells, Cells]:
    """Find the different rows of a table.

    Args:
        columns: Values of each column, without NaN.

    Returns:
        The different rows, sorted, and the number of the row of each value.
    """
    first, code = np.unique(columns[0], return_inverse=True)
    rows = first[:, None]
    for column in columns[1:]:
        values, index = np.unique(column, return_inverse=True)
        pairs, code = np.unique(code * len(values) + index, return_inverse=True)
        rows = np.column_stack(
            [rows[pairs // len(values)], values[pairs % len(values)]]
        )
    return rows, code


@tools.tool(
    "combine_rasters",
    "Combine rasters",
    inputs=[
        Port(
            "rasters",
            "raster",
            many=True,
            help="Two or more rasters with classes; the first one sets the cells",
        )
    ],
    outputs=[RESULT, Port("combinations", "table")],
    params=[BAND],
)
def combine_rasters(
    context: RunContext, rasters: list[Raster], band: int
) -> dict[str, Raster | Table]:
    """Give each combination of classes a number of its own.

    For example, land cover and soil type become one raster with a class for each pair
    that occurs. The table lists the combinations: the number, the class in each raster,
    the number of cells and the true area in square metres.

    The result is empty where any raster is. If the cells differ, the nearest cell is
    used. At most 100,000 combinations are possible: classify decimal numbers first.
    """
    ws = Workspace.of(context)
    if len(rasters) < 2:
        raise ToolError("At least two rasters are needed")
    with open_all(rasters, context) as readers:
        for reader in readers:
            reader.check_band(band)
        grid = readers[0].grid
        areas = cell_areas(grid)
        size = block_size(3 * len(readers))
        found: dict[tuple[float, ...], tuple[int, float]] = {}

        def read(window: Window) -> tuple[Cells, Cells, Cells]:
            """Return the combinations, the number of each cell and which have one."""
            stack = [reader.read(band, window).astype(np.float64) for reader in readers]
            valid = ~np.isnan(stack).any(axis=0)
            if not valid.any():
                return np.zeros((0, len(stack))), np.zeros(0, np.int64), valid
            # Adding 0 turns -0.0 into 0.0.
            rows, code = _encode([values[valid] + 0.0 for values in stack])
            return rows, code, valid

        def few_enough(count: int) -> None:
            if count > _COMBINATIONS:
                raise ToolError(
                    f"The rasters have more than {_COMBINATIONS:,} combinations;"
                    ' classify them first, for example with "Reclassify by table"'
                )

        for window in readers[0].blocks(size):
            context.progress(0.4 * window[0] / grid.height)
            rows, code, valid = read(window)
            few_enough(len(rows))
            cells = np.bincount(code)
            area = np.bincount(code, areas[window[0] + np.nonzero(valid)[0]])
            for row, n, a in zip(
                map(tuple, rows.tolist()), cells.tolist(), area.tolist(), strict=True
            ):
                old = found.get(row, (0, 0.0))
                found[row] = old[0] + n, old[1] + a
            few_enough(len(found))
        if not found:
            raise ToolError("The rasters have no cells in common that all have data")
        order = sorted(found)
        number = {row: place for place, row in enumerate(order, 1)}
        context.log(f"{len(order):,} combinations")

        def part(window: Window) -> tuple[Cells, Cells]:
            rows, code, valid = read(window)
            result = np.zeros(valid.shape, np.int32)
            numbers = np.array([number[row] for row in map(tuple, rows.tolist())], int)
            if len(numbers):
                result[valid] = numbers[code]
            return result, valid

        combined = write(
            ws,
            context,
            grid,
            Layout("int32", 0),
            part,
            name="Combined rasters",
            size=size,
            start=0.4,
        )
    taken = {"fid", "geom", "combination", "cells", "area"}
    fields: list[Field] = [("combination", "integer")]
    for place, reader in enumerate(readers, 1):
        name = unique_name(reader.name or f"raster_{place}", taken)
        taken.add(name)
        fields.append((name, "double precision"))
    fields += [("cells", "bigint"), ("area", "double precision")]
    table = store_table(
        ws,
        fields,
        ((number[row], *row, *found[row]) for row in order),
        name="Combinations",
    )
    return {"result": combined, "combinations": table}
