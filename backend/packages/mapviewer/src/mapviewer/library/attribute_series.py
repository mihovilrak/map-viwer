"""Attribute table: values in a series, and classes for values with a long tail."""

from __future__ import annotations

import math

import numpy as np
from psycopg import sql
from scipy import ndimage, signal

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    GROUP,
    ORDER,
    RESULT,
    ROWS,
    Rows,
    check_size,
    new_field,
)
from mapviewer.library._raster import stage
from mapviewer.library.attribute_numbers import FIELD
from mapviewer.postgis import unique_name
from mapviewer.tools import Param, tools

_MOST_ROWS = 5_000_000
_POLYNOMIAL, _MEDIAN = "polynomial (Savitzky-Golay)", "median"


def _series(
    t: Rows, field: str, order_field: str | None, group_field: str | None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the ids and values of each group, in the chosen order.

    Rows without a value are left out.
    """
    value = t.double(field)
    group = (
        sql.SQL("dense_rank() OVER (ORDER BY {})").format(t.sortable(group_field))
        if group_field
        else sql.SQL("1")
    )
    found = t.query(
        sql.SQL(
            "SELECT s.g, s.fid, s.v FROM (SELECT {} AS g, t.fid, {} AS v,"
            " row_number() OVER {} AS n FROM {} AS t) AS s"
            " WHERE s.v IS NOT NULL ORDER BY s.g, s.n LIMIT {}"
        ).format(
            group,
            value,
            t.window(order_field),
            t.source,
            sql.Literal(_MOST_ROWS + 1),
        )
    )
    if len(found) > _MOST_ROWS:
        raise ToolError(f"There are more than {_MOST_ROWS:,} values")
    if not found:
        return []
    groups = np.array([row[0] for row in found])
    ids = np.array([row[1] for row in found])
    values = np.array([row[2] for row in found], float)
    check_size([float(np.abs(values).max())])
    cuts = np.flatnonzero(np.diff(groups)) + 1
    return list(zip(np.split(ids, cuts), np.split(values, cuts), strict=True))


@tools.tool(
    "smooth_values",
    "Smooth values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "method",
            "choice",
            _POLYNOMIAL,
            choices=(_POLYNOMIAL, _MEDIAN),
            help="A polynomial keeps the height of peaks better than an average. The"
            " median removes single wrong values and keeps steps sharp",
        ),
        Param(
            "window",
            "integer",
            5,
            minimum=3,
            maximum=9999,
            help="Number of values that are used for each one; an odd number",
        ),
        Param(
            "degree",
            "integer",
            2,
            minimum=0,
            maximum=8,
            help="Of the polynomial: 1 is a straight line; higher follows the values"
            " more closely. It must be less than the window",
        ),
        ORDER,
        GROUP,
        new_field("smoothed"),
    ],
)
def smooth_values(
    context: RunContext,
    rows: Table,
    field: str,
    method: str,
    window: int,
    degree: int,
    order_field: str | None,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Remove noise from a series of measurements, such as heights along a line.

    Each value is replaced by what its neighbours in the chosen order suggest. The rows
    should have equal steps in time or distance. Rows without a value are left out and
    stay empty.

    At the ends, the polynomial of the last whole window is used, and for the median the
    last value is repeated. A group with fewer values than the window uses the largest
    window that fits; if that is not more than the degree, its values stay as they are.
    For a plain average use "Moving average".
    """
    if window % 2 == 0:
        raise ToolError("window: must be an odd number, such as 5 or 7")
    if method == _POLYNOMIAL and degree >= window:
        raise ToolError("degree: must be less than the window")
    t = Rows(context, rows)
    name = t.new(new_field)
    parts, short = [], 0
    for ids, values in _series(t, field, order_field, group_field):
        context.check_cancelled()
        fits = min(window, len(values) - (len(values) + 1) % 2)
        short += fits < window
        if method == _MEDIAN:
            smooth = ndimage.median_filter(values, size=fits, mode="nearest")
        elif fits > degree:
            smooth = signal.savgol_filter(values, fits, degree)
        else:
            smooth = values
        parts.append(zip(ids.tolist(), smooth.tolist(), strict=True))
    if short:
        noun = "group has" if short == 1 else "groups have"
        context.log(f"{short} {noun} fewer values than the window", "warning")
    table, _ = stage(
        t.ws, ["bigint", "double precision"], (row for part in parts for row in part)
    )
    return t.store(
        {name: sql.SQL("s.c1")},
        joins=sql.SQL(" LEFT JOIN {} AS s ON s.c0 = t.fid").format(table),
    )


@tools.tool(
    "detect_peaks",
    "Detect peaks",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "find",
            "choice",
            "peaks",
            choices=("peaks", "valleys", "peaks and valleys"),
            help="Values that are higher or lower than those around them",
        ),
        Param(
            "minimum_prominence",
            "number",
            0,
            minimum=0,
            help="How far a peak must rise above the lowest point on the way to a"
            " higher one, in the units of the field; leaves out small bumps",
        ),
        Param(
            "minimum_distance",
            "integer",
            1,
            minimum=1,
            maximum=1_000_000,
            help="Rows between two peaks; of closer ones, only the highest are kept",
        ),
        ORDER,
        GROUP,
        new_field("peak"),
    ],
)
def detect_peaks(
    context: RunContext,
    rows: Table,
    field: str,
    find: str,
    minimum_prominence: float,
    minimum_distance: int,
    order_field: str | None,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Mark the highest and lowest points in a series, such as floods in water levels.

    The new field is 1 for a peak, -1 for a valley and 0 for all others. The field
    "prominence" tells how far it stands out from its surroundings.

    A peak has lower values on both sides, so the first and the last row are never one.
    If its top is flat, the row in the middle is marked. Rows without a value are left
    out and stay empty.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    signs = {"peaks": (1,), "valleys": (-1,)}.get(find, (1, -1))
    parts = []
    total = 0
    for ids, values in _series(t, field, order_field, group_field):
        context.check_cancelled()
        marks = np.zeros(len(values), int)
        heights = np.zeros(len(values))
        for sign in signs:
            found, facts = signal.find_peaks(
                sign * values,
                distance=minimum_distance,
                prominence=minimum_prominence,
            )
            marks[found] = sign
            heights[found] = facts["prominences"]
        total += np.count_nonzero(marks)
        size = [h if m else None for h, m in zip(heights.tolist(), marks, strict=True)]
        parts.append(zip(ids.tolist(), marks.tolist(), size, strict=True))
    context.log(f"{total} {find} found")
    table, _ = stage(
        t.ws,
        ["bigint", "integer", "double precision"],
        (row for part in parts for row in part),
    )
    return t.store(
        {
            name: sql.SQL("s.c1"),
            unique_name("prominence", {"fid", "geom", name, *t.names}): sql.SQL("s.c2"),
        },
        joins=sql.SQL(" LEFT JOIN {} AS s ON s.c0 = t.fid").format(table),
    )


@tools.tool(
    "head_tail_breaks",
    "Head/tail breaks",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "largest_head",
            "number",
            40,
            minimum=1,
            maximum=99,
            help="Percent: go on while at most this share of the values is above the"
            " mean",
        ),
        Param(
            "maximum_classes",
            "integer",
            10,
            minimum=2,
            maximum=100,
            help="Stop at this number of classes",
        ),
        new_field("class"),
    ],
)
def head_tail_breaks(
    context: RunContext,
    rows: Table,
    field: str,
    largest_head: float,
    maximum_classes: int,
    new_field: str,
) -> Table:
    """Sort values into classes if there are many small and few large ones.

    This suits populations of towns, lengths of streets and the like. All values up to
    the mean are class 1. Those above it are split again at their own mean, and so on,
    as long as only a small share is above it. So the values decide how many classes
    there are, and a high class means that there are few such values.

    If the values are not skewed, there are only two classes. The log lists the limits.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    x = t.double(field)
    query = sql.SQL(
        "SELECT count(*), avg(v), min(v), max(v) FROM (SELECT {} AS v FROM {} AS t)"
        " AS s WHERE v > {}"
    )
    low = t.values(-math.inf, "double precision")
    [(count, mean, least, most)] = t.query(query.format(x, t.source, low))
    if not count:
        raise ToolError("The field has no values")
    check_size([least, most])
    limits: list[float] = []
    while least < most and len(limits) < maximum_classes - 1:
        limits.append(mean)
        above = t.values(mean, "double precision")
        [(head, mean, least, most)] = t.query(query.format(x, t.source, above))
        if not head or head / count * 100 > largest_head:
            break
        count = head
    if len(limits) == 1:
        context.log("The values are not skewed enough for more classes", "warning")
    listed = ", ".join(f"{v:.6g}" for v in limits)
    context.log(f"Limits: {listed}" if limits else "All values are the same")
    value: sql.Composable = sql.SQL("1")
    if limits:
        # A value that equals a limit is in the lower class.
        places = [math.nextafter(v, math.inf) for v in limits]
        value = sql.SQL("width_bucket({}, {}) + 1").format(
            x, t.values(places, "double precision[]")
        )
    return t.store(
        {name: sql.SQL("CASE WHEN {} IS NOT NULL THEN {} END").format(x, value)}
    )
