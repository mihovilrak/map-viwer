"""Attribute table: calculate with numbers, and sort them into classes."""

from __future__ import annotations

import decimal
import math
import re
from collections.abc import Sequence
from typing import LiteralString

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    DESCENDING,
    FIELDS_HELP,
    GROUP,
    ORDER,
    RANDOM,
    RESULT,
    ROWS,
    SEED,
    Rows,
    as_text,
    check_size,
    new_field,
    numbers,
    overwrite,
    random_seed,
    split_items,
    storage,
    unescape,
)
from mapviewer.tools import Param, tools

FIELD = Param("field", "field", help="Field with numbers")


# --- values


@tools.tool(
    "round_values",
    "Round values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "decimals",
            "integer",
            0,
            minimum=-12,
            maximum=12,
            help="-3 rounds to thousands",
        ),
        Param(
            "multiple_of",
            "number",
            None,
            help="Round to multiples of this number, such as 0.25, instead",
        ),
        Param(
            "direction",
            "choice",
            "nearest",
            choices=("nearest", "up", "down"),
            help="Up is towards larger numbers",
        ),
        overwrite(),
    ],
)
def round_values(
    context: RunContext,
    rows: Table,
    field: str,
    decimals: int,
    multiple_of: float | None,
    direction: str,
    new_field: str,
) -> Table:
    """Round numbers to decimals, or to multiples of a number.

    Halves are rounded away from zero: 2.5 becomes 3. Up means towards larger
    numbers, so -2.5 becomes -2.
    """
    if multiple_of is not None and multiple_of <= 0:
        raise ToolError("multiple_of: must be more than 0")
    t = Rows(context, rows)
    target = t.target(new_field, field)
    step = (
        decimal.Decimal(repr(multiple_of))
        if multiple_of is not None
        else decimal.Decimal(1).scaleb(-decimals)
    )
    functions: dict[str, LiteralString] = {
        "nearest": "round",
        "up": "ceil",
        "down": "floor",
    }
    value = sql.SQL("(" + functions[direction] + "(({})::numeric / {n}) * {n})").format(
        t.number(field), n=t.values(str(step), "numeric")
    )
    column = t.column(field)
    if column.type.startswith("numeric"):
        value = sql.SQL("trim_scale{}").format(value)
    elif "int" in column.type and step == step.to_integral_value():
        value = sql.SQL("{}::bigint").format(value)
    else:
        value = sql.SQL("{}::double precision").format(value)
    return t.store({target: value})


@tools.tool(
    "rescale_values",
    "Rescale values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param("new_minimum", "number", 0, help="Result for the lowest value"),
        Param("new_maximum", "number", 1, help="Result for the highest value"),
        GROUP,
        new_field("rescaled"),
    ],
)
def rescale_values(
    context: RunContext,
    rows: Table,
    field: str,
    new_minimum: float,
    new_maximum: float,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Stretch numbers evenly to a new range.

    The lowest value becomes the new minimum and the highest the new maximum. If
    all values are the same, the result is empty.
    """
    t = Rows(context, rows)
    x = t.double(field)
    over = _whole_group(t, group_field)
    value = sql.SQL(
        "{low} + ({x} - min({x}) OVER {w})"
        " / NULLIF(max({x}) OVER {w} - min({x}) OVER {w}, 0) * {size}"
    ).format(
        x=x,
        w=over,
        low=t.values(new_minimum, "double precision"),
        size=t.values(new_maximum - new_minimum, "double precision"),
    )
    return t.store({t.new(new_field): value})


def _whole_group(t: Rows, group_field: str | None) -> sql.Composable:
    """Return a window with all rows of the group."""
    if not group_field:
        return sql.SQL("()")
    return sql.SQL("(PARTITION BY {})").format(t.sortable(group_field))


@tools.tool(
    "standardize_values",
    "Standardize values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, GROUP, new_field("z_score")],
)
def standardize_values(
    context: RunContext,
    rows: Table,
    field: str,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Calculate how many standard deviations a value is from the mean (z-score).

    Uses the standard deviation of a sample (n - 1). If all values are the same,
    the result is empty.
    """
    t = Rows(context, rows)
    value = sql.SQL(
        "({x} - avg({x}) OVER {w}) / NULLIF(stddev_samp({x}) OVER {w}, 0)"
    ).format(x=t.double(field), w=_whole_group(t, group_field))
    return t.store({t.new(new_field): value})


_LOGARITHMS: dict[str, LiteralString] = {
    "natural": "ln({v})",
    "10": "log({v})",
    "2": "ln({v}) / ln(2::double precision)",
}


@tools.tool(
    "logarithm",
    "Logarithm",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "base",
            "choice",
            "natural",
            choices=tuple(_LOGARITHMS),
            help="Base of the logarithm",
        ),
        new_field("logarithm"),
    ],
)
def logarithm(
    context: RunContext, rows: Table, field: str, base: str, new_field: str
) -> Table:
    """Calculate the logarithm of numbers.

    Zero and negative numbers have no logarithm: they are left empty and counted
    in the log.
    """
    t = Rows(context, rows)
    x = t.double(field)
    (bad,) = t.counts(sql.SQL("{} <= 0").format(x))
    t.warn(bad, "are zero or negative and have no logarithm")
    value = sql.SQL("CASE WHEN {v} > 0 THEN " + _LOGARITHMS[base] + " END").format(v=x)
    return t.store({t.new(new_field): value})


@tools.tool(
    "clamp_values",
    "Clamp values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param("minimum", "number", None, help="Lower values become this one"),
        Param("maximum", "number", None, help="Higher values become this one"),
        overwrite(),
    ],
)
def clamp_values(
    context: RunContext,
    rows: Table,
    field: str,
    minimum: float | None,
    maximum: float | None,
    new_field: str,
) -> Table:
    """Limit numbers to a range. Empty values stay empty."""
    if minimum is None and maximum is None:
        raise ToolError("Enter a minimum, a maximum or both")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ToolError("The minimum is larger than the maximum")
    t = Rows(context, rows)
    target = t.target(new_field, field)
    x = t.number(field)
    column = t.column(field)
    limits = [v for v in (minimum, maximum) if v is not None]
    whole = "int" in column.type and all(v == int(v) for v in limits)
    value = x
    if minimum is not None:
        value = sql.SQL("GREATEST({}, {})").format(
            value, t.values(repr(minimum), "numeric")
        )
    if maximum is not None:
        value = sql.SQL("LEAST({}, {})").format(
            value, t.values(repr(maximum), "numeric")
        )
    if column.is_number and (whole or "int" not in column.type):
        kind = storage(column)
    else:
        kind = sql.SQL("double precision")
    value = sql.SQL("(CASE WHEN {} IS NOT NULL THEN {} END)::{}").format(x, value, kind)
    return t.store({target: value})


@tools.tool(
    "percent_of_total",
    "Percent of total",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, GROUP, new_field("percent")],
)
def percent_of_total(
    context: RunContext,
    rows: Table,
    field: str,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Calculate the share of each value in the sum of all rows, or of its group.

    The result is in percent. It is empty if the sum is zero.
    """
    t = Rows(context, rows)
    value = sql.SQL("100 * {x} / NULLIF(sum({x}) OVER {w}, 0)").format(
        x=t.double(field), w=_whole_group(t, group_field)
    )
    return t.store({t.new(new_field): value})


_RANKS: dict[str, LiteralString] = {
    "same rank, then a gap (1, 1, 3)": "rank()",
    "same rank, no gap (1, 1, 2)": "dense_rank()",
    "different ranks (1, 2, 3)": "row_number()",
}


@tools.tool(
    "rank_values",
    "Rank values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field to rank by; also text and dates"),
        Param("highest_first", "boolean", True, help="Rank 1 is the highest value"),
        Param(
            "equal_values",
            "choice",
            next(iter(_RANKS)),
            choices=tuple(_RANKS),
            help="Different ranks are given in the order of the row ids",
        ),
        GROUP,
        new_field("rank"),
    ],
)
def rank_values(
    context: RunContext,
    rows: Table,
    field: str,
    highest_first: bool,
    equal_values: str,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Number the rows by a value. Rows without a value get no rank."""
    t = Rows(context, rows)
    order = [t.order(field, highest_first)]
    if _RANKS[equal_values] == "row_number()":
        order.append(sql.SQL("t.fid"))
    value = sql.SQL(
        "CASE WHEN {} IS NOT NULL THEN "
        + _RANKS[equal_values]
        + " OVER ({} ORDER BY {}) END"
    ).format(
        t.ref(field),
        sql.SQL("PARTITION BY {}").format(t.sortable(group_field))
        if group_field
        else sql.SQL(""),
        sql.SQL(", ").join(order),
    )
    return t.store({t.new(new_field): value})


@tools.tool(
    "running_total",
    "Running total",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, ORDER, DESCENDING, GROUP, new_field("running_total")],
)
def running_total(
    context: RunContext,
    rows: Table,
    field: str,
    order_field: str | None,
    descending: bool,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Add up the values of all rows so far, in a chosen order.

    Empty values count as zero. Rows with the same value in the order field are
    taken in the order of their ids.
    """
    t = Rows(context, rows)
    window = t.window(
        order_field,
        group_field,
        descending=descending,
        frame=sql.SQL("ROWS UNBOUNDED PRECEDING"),
    )
    value = sql.SQL("coalesce(sum({}) OVER {}, 0)").format(t.number(field), window)
    return t.store({t.new(new_field): value})


@tools.tool(
    "moving_average",
    "Moving average",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "rows_before",
            "integer",
            1,
            minimum=0,
            maximum=10_000,
            help="Number of rows before each row that are used",
        ),
        Param(
            "rows_after",
            "integer",
            1,
            minimum=0,
            maximum=10_000,
            help="Number of rows after each row that are used",
        ),
        ORDER,
        GROUP,
        new_field("moving_average"),
    ],
)
def moving_average(
    context: RunContext,
    rows: Table,
    field: str,
    rows_before: int,
    rows_after: int,
    order_field: str | None,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Calculate the mean of a row and its neighbours in a chosen order.

    At the start and the end, and next to empty values, the mean is taken of
    the values that exist.
    """
    t = Rows(context, rows)
    frame = sql.SQL("ROWS BETWEEN {} PRECEDING AND {} FOLLOWING").format(
        sql.Literal(rows_before), sql.Literal(rows_after)
    )
    value = sql.SQL("avg({}) OVER {}").format(
        t.double(field), t.window(order_field, group_field, frame=frame)
    )
    return t.store({t.new(new_field): value})


@tools.tool(
    "difference_from_previous_row",
    "Difference from previous row",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, ORDER, DESCENDING, GROUP, new_field("difference")],
)
def difference_from_previous_row(
    context: RunContext,
    rows: Table,
    field: str,
    order_field: str | None,
    descending: bool,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Subtract the value of the previous row, in a chosen order.

    The first row, and rows where one of the two values is empty, stay empty.
    """
    t = Rows(context, rows)
    value = sql.SQL("{x} - lag({x}) OVER {w}").format(
        x=t.number(field), w=t.window(order_field, group_field, descending=descending)
    )
    return t.store({t.new(new_field): value})


@tools.tool(
    "percent_change",
    "Percent change",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, ORDER, DESCENDING, GROUP, new_field("percent_change")],
)
def percent_change(
    context: RunContext,
    rows: Table,
    field: str,
    order_field: str | None,
    descending: bool,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Calculate the change from the previous row in percent of its value.

    From 200 to 250 is 25. The first row stays empty, as do rows after an empty
    value or a zero.
    """
    t = Rows(context, rows)
    value = sql.SQL("100 * ({x} / NULLIF(lag({x}) OVER {w}, 0) - 1)").format(
        x=t.double(field), w=t.window(order_field, group_field, descending=descending)
    )
    return t.store({t.new(new_field): value})


@tools.tool(
    "percentile_rank",
    "Percentile rank",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, GROUP, new_field("percentile_rank")],
)
def percentile_rank(
    context: RunContext,
    rows: Table,
    field: str,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Calculate the position of a value among all values, from 0 to 1.

    The lowest value has 0 and the highest 1. Equal values have the same
    position, and rows without a value are left out.
    """
    t = Rows(context, rows)
    x = t.number(field)
    parts = [sql.SQL("({} IS NULL)").format(x)]
    if group_field:
        parts.append(sql.SQL("{}").format(t.sortable(group_field)))
    value = sql.SQL(
        "CASE WHEN {x} IS NOT NULL"
        " THEN percent_rank() OVER (PARTITION BY {parts} ORDER BY {x}) END"
    ).format(x=x, parts=sql.SQL(", ").join(parts))
    return t.store({t.new(new_field): value})


# Kind of unit, factor to the first unit of the kind, and offset.
UNITS: dict[str, tuple[str, float, float]] = {
    "metres": ("length", 1, 0),
    "millimetres": ("length", 0.001, 0),
    "centimetres": ("length", 0.01, 0),
    "kilometres": ("length", 1000, 0),
    "inches": ("length", 0.0254, 0),
    "feet": ("length", 0.3048, 0),
    "yards": ("length", 0.9144, 0),
    "miles": ("length", 1609.344, 0),
    "nautical miles": ("length", 1852, 0),
    "square metres": ("area", 1, 0),
    "ares": ("area", 100, 0),
    "hectares": ("area", 10_000, 0),
    "square kilometres": ("area", 1_000_000, 0),
    "square feet": ("area", 0.3048**2, 0),
    "square yards": ("area", 0.9144**2, 0),
    "acres": ("area", 4046.8564224, 0),
    "square miles": ("area", 1609.344**2, 0),
    "cubic metres": ("volume", 1, 0),
    "litres": ("volume", 0.001, 0),
    "millilitres": ("volume", 0.000001, 0),
    "cubic feet": ("volume", 0.3048**3, 0),
    "cubic yards": ("volume", 0.9144**3, 0),
    "US gallons": ("volume", 0.003785411784, 0),
    "imperial gallons": ("volume", 0.00454609, 0),
    "kilograms": ("mass", 1, 0),
    "grams": ("mass", 0.001, 0),
    "tonnes": ("mass", 1000, 0),
    "pounds": ("mass", 0.45359237, 0),
    "ounces": ("mass", 0.028349523125, 0),
    "metres per second": ("speed", 1, 0),
    "kilometres per hour": ("speed", 1 / 3.6, 0),
    "miles per hour": ("speed", 0.44704, 0),
    "knots": ("speed", 1852 / 3600, 0),
    "degrees Celsius": ("temperature", 1, 0),
    "degrees Fahrenheit": ("temperature", 5 / 9, -160 / 9),
    "kelvin": ("temperature", 1, -273.15),
    "degrees": ("angle", 1, 0),
    "radians": ("angle", 180 / math.pi, 0),
    "gradians": ("angle", 0.9, 0),
    "seconds": ("time", 1, 0),
    "minutes": ("time", 60, 0),
    "hours": ("time", 3600, 0),
    "days": ("time", 86_400, 0),
    "pascals": ("pressure", 1, 0),
    "hectopascals": ("pressure", 100, 0),
    "bars": ("pressure", 100_000, 0),
    "pounds per square inch": ("pressure", 6894.757293168, 0),
}


@tools.tool(
    "unit_conversion",
    "Unit conversion",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "from_unit",
            "choice",
            "metres",
            choices=tuple(UNITS),
            help="Unit of the values now",
        ),
        Param(
            "to_unit",
            "choice",
            "feet",
            choices=tuple(UNITS),
            help="Unit of the result",
        ),
        overwrite(),
    ],
)
def unit_conversion(
    context: RunContext,
    rows: Table,
    field: str,
    from_unit: str,
    to_unit: str,
    new_field: str,
) -> Table:
    """Convert numbers to another unit of the same kind.

    Lengths, areas, volumes, mass, speed, temperature, angles, time and pressure
    are supported. A foot is the international foot of 0.3048 m.
    """
    kind, factor, offset = UNITS[from_unit]
    to_kind, to_factor, to_offset = UNITS[to_unit]
    if kind != to_kind:
        raise ToolError(f"{from_unit} ({kind}) cannot become {to_unit} ({to_kind})")
    t = Rows(context, rows)
    target = t.target(new_field, field)
    value = sql.SQL("{} * {} + {}").format(
        t.double(field),
        t.values(factor / to_factor, "double precision"),
        t.values((offset - to_offset) / to_factor, "double precision"),
    )
    return t.store({target: value})


_ROW_STATISTICS: dict[str, LiteralString] = {
    "mean": "avg(v)",
    "sum": "sum(v)",
    "minimum": "min(v)",
    "maximum": "max(v)",
    "range": "max(v) - min(v)",
    "median": "percentile_cont(0.5) WITHIN GROUP (ORDER BY v)",
    "standard deviation": "stddev_samp(v)",
    "count": "count(v)",
}


@tools.tool(
    "row_statistics",
    "Row statistics",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("fields", "text", help=f"{FIELDS_HELP}; at least two, with numbers"),
        Param(
            "statistic",
            "choice",
            "mean",
            choices=tuple(_ROW_STATISTICS),
            help="What to calculate",
        ),
        new_field("row_statistic"),
    ],
)
def row_statistics(
    context: RunContext, rows: Table, fields: str, statistic: str, new_field: str
) -> Table:
    """Summarize several fields of the same row, such as the mean of 12 months.

    Empty values are left out. Count gives the number of values that exist.
    """
    t = Rows(context, rows)
    names = t.groups(fields)
    if len(names) < 2:
        raise ToolError("Enter at least two fields")
    cells = sql.SQL(", ").join(sql.SQL("({})").format(t.double(n)) for n in names)
    value = sql.SQL("(SELECT {} FROM (VALUES {}) AS c(v))").format(
        sql.SQL(_ROW_STATISTICS[statistic]), cells
    )
    return t.store({t.new(new_field): value})


@tools.tool(
    "random_values",
    "Random values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("minimum", "number", 0, help="Lowest possible number"),
        Param("maximum", "number", 1, help="Highest possible number"),
        Param("whole_numbers", "boolean", False, help="Both limits are included"),
        SEED,
        new_field("random"),
    ],
)
def random_values(
    context: RunContext,
    rows: Table,
    minimum: float,
    maximum: float,
    whole_numbers: bool,
    seed: int | None,
    new_field: str,
) -> Table:
    """Fill a new field with random numbers; all numbers are equally likely."""
    if minimum > maximum:
        raise ToolError("The minimum is larger than the maximum")
    t = Rows(context, rows)
    unit = sql.SQL(RANDOM).format(t.values(f"values {random_seed(context, seed)}"))
    if whole_numbers:
        low, high = math.ceil(minimum), math.floor(maximum)
        if low > high:
            raise ToolError("There is no whole number in this range")
        value = sql.SQL("floor({} + {} * {})::bigint").format(
            t.values(low, "bigint"), unit, t.values(high - low + 1, "bigint")
        )
    else:
        value = sql.SQL("{} + {} * {}").format(
            t.values(minimum, "double precision"),
            unit,
            t.values(maximum - minimum, "double precision"),
        )
    return t.store({t.new(new_field): value})


@tools.tool(
    "interpolate_missing_numbers",
    "Interpolate missing numbers",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "order_field",
            "field",
            None,
            help="Numbers or dates; larger steps get larger changes. Without it, rows"
            " count as equally far apart, in the order of their ids",
        ),
        GROUP,
        overwrite(),
    ],
)
def interpolate_missing_numbers(
    context: RunContext,
    rows: Table,
    field: str,
    order_field: str | None,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Fill gaps on a straight line between the known values before and after.

    Gaps at the start and the end stay empty, because nothing is known on one
    side. Rows without a value in the order field are not filled either.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    group = t.sortable(group_field) if group_field else sql.SQL("1")
    if order_field is None:
        place: sql.Composable = sql.SQL("t.fid")
    elif t.column(order_field).kind in ("date", "datetime"):
        place = sql.SQL("extract(epoch FROM {})").format(t.ref(order_field))
    else:
        place = t.number(order_field)
    position = (
        sql.SQL("({})::double precision").format(place)
        if order_field
        else sql.SQL(
            "(row_number() OVER (PARTITION BY {} ORDER BY t.fid))::double precision"
        ).format(group)
    )
    joins = sql.SQL(
        " JOIN (WITH a AS (SELECT t.fid, {} AS g, {} AS p, {} AS v FROM {} AS t),"
        " b AS (SELECT *, count(v) OVER (PARTITION BY g ORDER BY p, fid) AS before,"
        " count(v) OVER (PARTITION BY g ORDER BY p DESC, fid DESC) AS after"
        " FROM a WHERE p IS NOT NULL),"
        " c AS (SELECT *, first_value(v) OVER x AS v0, first_value(p) OVER x AS p0,"
        " first_value(v) OVER y AS v1, first_value(p) OVER y AS p1 FROM b"
        " WINDOW x AS (PARTITION BY g, before ORDER BY p, fid),"
        " y AS (PARTITION BY g, after ORDER BY p DESC, fid DESC))"
        " SELECT a.fid, coalesce(a.v,"
        " c.v0 + (c.v1 - c.v0) * coalesce((c.p - c.p0) / NULLIF(c.p1 - c.p0, 0), 0.5))"
        " AS v FROM a LEFT JOIN c ON c.fid = a.fid) AS s ON s.fid = t.fid"
    ).format(group, position, t.double(field), t.source)
    (missing,) = t.counts(sql.SQL("{} IS NULL").format(t.number(field)))
    result = t.store({target: sql.SQL("s.v")}, joins=joins)
    check = Rows(context, result)
    (left,) = check.counts(sql.SQL("{} IS NULL").format(check.ref(target)))
    context.log(f"{missing - left} of {missing} empty values filled")
    return result


# --- classes


CLASSES = Param("classes", "integer", 5, minimum=2, maximum=100, help="Number")


def _limits_text(limits: Sequence[float]) -> str:
    return ", ".join(f"{v:.6g}" for v in limits)


def _by_limits(
    t: Rows, value: sql.Composable, limits: Sequence[float]
) -> sql.Composable:
    """Return the class from 1; a value equal to a limit is in the higher one."""
    if not limits:
        return sql.SQL("CASE WHEN {} IS NOT NULL THEN 1 END").format(value)
    return sql.SQL("width_bucket({}, {}) + 1").format(
        value, t.values(list(limits), "double precision[]")
    )


def _range(t: Rows, value: sql.Composable) -> tuple[float, float]:
    [(low, high)] = t.query(
        sql.SQL("SELECT min({v}), max({v}) FROM {rows} AS t").format(
            v=value, rows=t.source
        )
    )
    if low is None:
        raise ToolError("The field has no values")
    return low, high


@tools.tool(
    "equal_interval_classes",
    "Equal interval classes",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, CLASSES, new_field("class")],
)
def equal_interval_classes(
    context: RunContext, rows: Table, field: str, classes: int, new_field: str
) -> Table:
    """Sort values into classes that are equally wide, numbered from 1.

    A value on the limit between two classes belongs to the higher one. The log
    lists the limits. Some classes can be empty.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    x = t.double(field)
    low, high = _range(t, x)
    limits = [low + (high - low) * i / classes for i in range(1, classes)]
    if low == high:
        limits = []
        context.log("All values are the same, so there is only one class", "warning")
    else:
        context.log(f"Limits: {_limits_text([low, *limits, high])}")
    return t.store({name: _by_limits(t, x, limits)})


@tools.tool(
    "quantile_classes",
    "Quantile classes",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, CLASSES, GROUP, new_field("class")],
)
def quantile_classes(
    context: RunContext,
    rows: Table,
    field: str,
    classes: int,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Sort values into classes with about the same number of rows, from 1.

    Equal values are always in the same class, so the classes differ in size if
    values are repeated often, and some can be empty.
    """
    t = Rows(context, rows)
    x = t.number(field)
    parts = [sql.SQL("({} IS NULL)").format(x)]
    if group_field:
        parts.append(sql.SQL("{}").format(t.sortable(group_field)))
    value = sql.SQL(
        "CASE WHEN {x} IS NOT NULL THEN ((rank() OVER (PARTITION BY {p} ORDER BY {x})"
        " - 1) * {n} / count(*) OVER (PARTITION BY {p}) + 1)::integer END"
    ).format(x=x, p=sql.SQL(", ").join(parts), n=sql.Literal(classes))
    return t.store({t.new(new_field): value})


SAMPLE = 2000
"""Most different values that natural breaks are calculated from."""


def natural_limits(
    values: Sequence[float], counts: Sequence[int], classes: int
) -> list[float]:
    """Return the lowest value of each class but the first (Fisher-Jenks).

    The squared differences from the class means are as small as possible.

    Args:
        values: Different values, ascending.
        counts: How often each occurs.
        classes: Number of classes, at most the number of values.
    """
    x = np.asarray(values, dtype=float)
    w = np.asarray(counts, dtype=float)
    size = len(x)
    # Centred and scaled, so that the differences of sums stay exact.
    x = (x - np.average(x, weights=w)) / (np.ptp(x) or 1.0)
    weight = np.concatenate(([0.0], np.cumsum(w)))
    total = np.concatenate(([0.0], np.cumsum(w * x)))
    square = np.concatenate(([0.0], np.cumsum(w * x * x)))
    # error[i, j]: squared differences if values i to j are one class.
    first, last = np.arange(size)[:, None], np.arange(size)[None, :]
    n = weight[last + 1] - weight[first]
    with np.errstate(divide="ignore", invalid="ignore"):
        error = (square[last + 1] - square[first]) - (
            total[last + 1] - total[first]
        ) ** 2 / n
    error = np.where(first <= last, np.maximum(error, 0.0), np.inf)
    best = error[0].copy()
    starts = []
    for _ in range(1, classes):
        # The last class starts at i, and the others end at i - 1.
        options = np.concatenate(([np.inf], best[:-1]))[:, None] + error
        start = np.argmin(options, axis=0)
        starts.append(start)
        best = options[start, np.arange(size)]
    limits = []
    end = size - 1
    for start in reversed(starts):
        limits.append(float(values[int(start[end])]))
        end = int(start[end]) - 1
    return limits[::-1]


@tools.tool(
    "natural_breaks",
    "Natural breaks",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param("classes", "integer", 5, minimum=2, maximum=30, help="Number"),
        SEED,
        new_field("class"),
    ],
)
def natural_breaks(
    context: RunContext,
    rows: Table,
    field: str,
    classes: int,
    seed: int | None,
    new_field: str,
) -> Table:
    """Sort values into classes of similar values, numbered from 1 (Jenks).

    The limits are where the gaps between groups of values are. If there are more
    than 2,000 different values, the limits are calculated from a random sample
    of 2,000 rows; the seed is only used then. The log lists the limits.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    x = t.double(field)
    query = sql.SQL(
        "SELECT v, count(*) FROM (SELECT {} AS v FROM {} AS t {}) AS s"
        " WHERE v IS NOT NULL GROUP BY v ORDER BY v LIMIT {}"
    )
    found = t.query(query.format(x, t.source, sql.SQL(""), sql.Literal(SAMPLE + 1)))
    sampled = len(found) > SAMPLE
    if sampled:
        context.log(f"The limits are calculated from a sample of {SAMPLE} rows")
        sample = sql.SQL("WHERE {} IS NOT NULL ORDER BY {}, t.fid LIMIT {}").format(
            x,
            sql.SQL(RANDOM).format(t.values(f"breaks {random_seed(context, seed)}")),
            sql.Literal(SAMPLE),
        )
        found = t.query(query.format(x, t.source, sample, sql.Literal(SAMPLE)))
    if not found:
        raise ToolError("The field has no values")
    if len(found) < classes:
        context.log(f"There are only {len(found)} different values", "warning")
        classes = len(found)
    context.progress(0.3)
    values = [v for v, _ in found]
    check_size(values)
    limits = natural_limits(values, [n for _, n in found], classes)
    if sampled:
        # Other rows can lie in the gap, so the limit is put in its middle.
        limits = [(v + values[values.index(v) - 1]) / 2 for v in limits]
    context.log(f"Classes start at: {_limits_text([found[0][0], *limits])}")
    return t.store({name: _by_limits(t, x, limits)})


@tools.tool(
    "standard_deviation_classes",
    "Standard deviation classes",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "class_width",
            "number",
            1,
            minimum=0.1,
            maximum=3,
            help="In standard deviations",
        ),
        new_field("class"),
    ],
)
def standard_deviation_classes(
    context: RunContext, rows: Table, field: str, class_width: float, new_field: str
) -> Table:
    """Sort values by their distance from the mean.

    Class 1 is up to one width above the mean, 2 the next one, and so on; -1 is
    up to one width below the mean, and so on. There is no class 0. If all
    values are the same, the result is empty.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    x = t.double(field)
    [(mean, deviation)] = t.query(
        sql.SQL("SELECT avg({v}), stddev_samp({v}) FROM {rows} AS t").format(
            v=x, rows=t.source
        )
    )
    if mean is None:
        raise ToolError("The field has no values")
    context.log(f"Mean {mean:.6g}, standard deviation {deviation or 0:.6g}")
    step = sql.SQL("floor(({} - {}) / NULLIF({}, 0))::integer").format(
        x,
        t.values(mean, "double precision"),
        t.values((deviation or 0.0) * class_width, "double precision"),
    )
    value = sql.SQL("CASE WHEN {s} >= 0 THEN {s} + 1 ELSE {s} END").format(s=step)
    return t.store({name: value})


@tools.tool(
    "custom_breaks",
    "Custom breaks",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param("limits", "text", help="Between the classes, for example: 10, 20, 50"),
        Param(
            "labels",
            "text",
            "",
            help="Names of the classes, separated by commas: one more than there are"
            " limits. Numbers from 1 if empty",
        ),
        Param(
            "value_on_a_limit",
            "choice",
            "higher class",
            choices=("higher class", "lower class"),
            help="Class of a value that is equal to a limit",
        ),
        new_field("class"),
    ],
)
def custom_breaks(
    context: RunContext,
    rows: Table,
    field: str,
    limits: str,
    labels: str,
    value_on_a_limit: str,
    new_field: str,
) -> Table:
    """Sort values into classes with your own limits.

    The limits 10, 20 make three classes: below 10, from 10 to 20, and above.
    """
    breaks = sorted(set(numbers(limits, "limits")))
    names = [part.strip() for part in labels.split(",")] if labels.strip() else []
    if names and len(names) != len(breaks) + 1:
        raise ToolError(
            f"labels: {len(breaks)} limits make {len(breaks) + 1} classes,"
            f" but there are {len(names)} labels"
        )
    t = Rows(context, rows)
    name = t.new(new_field)
    x = t.double(field)
    if value_on_a_limit == "higher class":
        value = _by_limits(t, x, breaks)
    else:
        # Counted from the other end, where equal values fall on the other side.
        value = sql.SQL("{} - width_bucket(-({}), {})").format(
            sql.Literal(len(breaks) + 1),
            x,
            t.values([-v for v in reversed(breaks)], "double precision[]"),
        )
    if names:
        value = sql.SQL("({})[{}]").format(t.values(names, "text[]"), value)
    return t.store({name: value})


_RANGE = re.compile(r"\s*(\S*?)\s*\.\.\s*(\S*?)\s*")


@tools.tool(
    "reclassify_values",
    "Reclassify values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with numbers or text"),
        Param(
            "rules",
            "text",
            help="Old value = new value, separated by semicolons. Ranges are written"
            " with two points: ..10 = low; 10..50 = medium; 50.. = high",
        ),
        Param(
            "other_values",
            "choice",
            "keep",
            choices=("keep", "leave empty"),
            help="Values without a rule",
        ),
        overwrite(),
    ],
)
def reclassify_values(
    context: RunContext,
    rows: Table,
    field: str,
    rules: str,
    other_values: str,
    new_field: str,
) -> Table:
    """Give values a new value from a list of rules.

    - A range includes its lower limit, but not the upper one.
    - The first rule that fits is used.
    - Without "..", the value has to be the same; capital letters matter.
    - The result is a number if all new values are numbers, else it is text.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    column = t.column(field)
    text = sql.SQL("btrim({})").format(t.text(field))
    parsed = [_rule(item) for item in split_items(rules)]
    if not parsed:
        raise ToolError("Enter at least one rule")
    keep = other_values == "keep"
    numeric = all(_is_number(new) for _, _, _, new in parsed) and (
        column.is_number or not keep
    )
    branches = []
    for low, high, same, new in parsed:
        if same is not None:
            if column.is_number:
                condition = sql.SQL("{} = {}").format(
                    t.number(field), t.values(_number(same), "double precision")
                )
            else:
                condition = sql.SQL("{} = {}").format(text, t.values(same))
        else:
            x = t.double(field)
            tests = [sql.SQL("{} IS NOT NULL").format(x)]
            if low is not None:
                tests.append(
                    sql.SQL("{} >= {}").format(x, t.values(low, "double precision"))
                )
            if high is not None:
                tests.append(
                    sql.SQL("{} < {}").format(x, t.values(high, "double precision"))
                )
            condition = sql.SQL(" AND ").join(tests)
        result = t.values(float(new), "double precision") if numeric else t.values(new)
        branches.append(sql.SQL("WHEN {} THEN {}").format(condition, result))
    if keep:
        rest = t.double(field) if numeric else as_text(column, t.ref(field))
    else:
        rest = sql.SQL("NULL")
    value = sql.SQL("CASE {} ELSE {} END").format(sql.SQL(" ").join(branches), rest)
    return t.store({target: value})


def _is_number(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def _number(text: str) -> float:
    if not _is_number(text):
        raise ToolError(f'rules: "{text}" is not a number')
    return float(text)


def _rule(item: str) -> tuple[float | None, float | None, str | None, str]:
    """Read a rule: lower limit, upper limit, same value and new value."""
    old, found, new = item.rpartition("=")
    if not found:
        raise ToolError(f"rules: write old value = new value, not {item}")
    old, new = (unescape(_unquote(part.strip())) for part in (old, new))
    if match := _RANGE.fullmatch(old):
        low, high = (_number(v) if v else None for v in match.groups())
        if low is None and high is None:
            raise ToolError("rules: a range needs at least one limit")
        if low is not None and high is not None and low >= high:
            raise ToolError(f"rules: {old} is empty, the first limit must be lower")
        return low, high, None, new
    return None, None, old, new


def _unquote(text: str) -> str:
    if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    return text


@tools.tool(
    "category_codes",
    "Category codes",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with categories"),
        new_field("code"),
    ],
)
def category_codes(
    context: RunContext, rows: Table, field: str, new_field: str
) -> Table:
    """Give every different value a number from 1, in alphabetical order.

    Rows without a value get no number. The numbers can change if the table
    gets new categories and the tool is run again.
    """
    t = Rows(context, rows)
    value = sql.SQL(
        "CASE WHEN {v} IS NOT NULL THEN dense_rank() OVER (ORDER BY {v}) END"
    ).format(v=t.sortable(field))
    return t.store({t.new(new_field): value})
