"""Table tools: statistics of a table, or of each group of rows in it."""

from __future__ import annotations

import math
from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportTable, Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    FIELDS_HELP,
    GROUPS,
    REPORT,
    RESULT,
    ROWS,
    STATISTICS,
    STATISTICS_HELP,
    TABLE,
    Output,
    Rows,
    comparable,
    finite,
    group_query,
    is_empty,
    new_field,
    numbers,
    pivot_query,
    plain,
    statistics,
    unescape,
)
from mapviewer.library.attribute_dates import truncated
from mapviewer.tools import Param, tools

NUMBER_FIELD = Param("field", "field", help="Field with numbers")

Named = tuple[sql.Composable, str]
_LEVELS, _EVERY = "from large to small groups", "every combination"
_FOR_NUMBERS = ("sum", "mean", "median", "standard deviation", "variance", "range")


def _keys(t: Rows, names: list[str]) -> list[Named]:
    return [(t.sortable(n), n) for n in names]


def _aggregates(t: Rows, fields: str, wanted: str) -> list[Named]:
    """Return the number of rows, and each statistic of each field."""
    result: list[Named] = [(sql.SQL("count(*)"), "rows")]
    names, stats = t.groups(fields), statistics(wanted)
    if names and not stats:
        raise ToolError("Enter at least one statistic")
    result += [
        (t.aggregate(name, stat), f"{name}_{stat.replace(' ', '_')}")
        for name in names
        for stat in stats
    ]
    return result


STATISTICS_PARAM = Param(
    "statistics", "text", "count, sum, mean, minimum, maximum", help=STATISTICS_HELP
)


@tools.tool(
    "group_and_summarize",
    "Group and summarize",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        GROUPS,
        Param("fields", "text", "", help=f"{FIELDS_HELP}, to calculate statistics of"),
        STATISTICS_PARAM,
    ],
)
def group_and_summarize(
    context: RunContext,
    rows: Table,
    group_fields: str,
    fields: str,
    statistics: str,
) -> Table:
    """Calculate statistics for every group of rows with the same values.

    - The field "rows" has the number of rows in the group.
    - The other fields are called field_statistic, such as area_sum.
    - Empty values are left out of the statistics. Rows with an empty group
      value make a group of their own.
    - The minimum and maximum of texts are by alphabet.
    """
    t = Rows(context, rows)
    query = group_query(
        t, _keys(t, t.groups(group_fields)), _aggregates(t, fields, statistics)
    )
    return t.table(query, "summary")


@tools.tool(
    "subtotals",
    "Subtotals",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param(
            "group_fields",
            "text",
            help=f"{FIELDS_HELP}, from large to small groups, such as country, city",
        ),
        Param("fields", "text", "", help=f"{FIELDS_HELP}, to calculate statistics of"),
        Param("statistics", "text", "sum", help=STATISTICS_HELP),
        Param(
            "combinations",
            "choice",
            _LEVELS,
            choices=(_LEVELS, _EVERY),
            help="Subtotals for country, and country with city; or also for city alone",
        ),
    ],
)
def subtotals(
    context: RunContext,
    rows: Table,
    group_fields: str,
    fields: str,
    statistics: str,
    combinations: str,
) -> Table:
    """Calculate statistics for groups, with subtotals and a grand total.

    The field "level" tells how many group fields a row stands for: 0 is the
    grand total. The group fields that a subtotal combines are empty.

    With every combination of up to six fields, the field "grouped_by" lists the group
    fields that a row stands for, because rows of the same level can stand for different
    ones.
    """
    t = Rows(context, rows)
    names = t.groups(group_fields)
    if not names:
        raise ToolError("Enter the fields to group by")
    every = combinations == _EVERY
    if every and len(names) > 6:
        raise ToolError("Enter at most six fields for every combination")
    keys = [value for value, _ in _keys(t, names)]
    level = sql.SQL(" + ").join(sql.SQL("1 - grouping({})").format(k) for k in keys)
    extra: list[Named] = [(level, "level")]
    if every:
        listed = sql.SQL(", ").join(
            sql.SQL("CASE WHEN grouping({}) = 0 THEN {} END").format(k, t.values(n))
            for k, n in zip(keys, names, strict=True)
        )
        extra.append((sql.SQL("concat_ws(', ', {})").format(listed), "grouped_by"))
    query = group_query(
        t,
        _keys(t, names),
        [*extra, *_aggregates(t, fields, statistics)],
        rollup=True,
        cube=every,
    )
    return t.table(query, "subtotals")


@tools.tool(
    "field_statistics",
    "Field statistics",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[Param("field", "field", help="Field of any type")],
)
def field_statistics(context: RunContext, rows: Table, field: str) -> Report:
    """Summarize one field: counts, range, mean, quartiles and common values.

    Which statistics are shown depends on the type of the field. The standard
    deviation is that of a sample (n - 1). Empty values are left out.
    """
    t = Rows(context, rows)
    column, ref = t.column(field), t.ref(field)
    value = t.sortable(field)
    parts: list[Named] = [
        (sql.SQL("count(*)"), "Rows"),
        (sql.SQL("count(*) FILTER (WHERE {})").format(is_empty(column, ref)), "Empty"),
        (sql.SQL("count(DISTINCT {})").format(value), "Different values"),
    ]
    if column.kind != "boolean":
        parts += [
            (t.aggregate(field, "minimum"), "Minimum"),
            (t.aggregate(field, "maximum"), "Maximum"),
        ]
    if column.is_number:
        quartile = sql.SQL("percentile_cont({}) WITHIN GROUP (ORDER BY {})")
        x = t.double(field)
        parts += [
            (t.aggregate(field, name), name.capitalize()) for name in _FOR_NUMBERS
        ]
        parts += [
            (quartile.format(sql.Literal(0.25), x), "First quartile"),
            (quartile.format(sql.Literal(0.75), x), "Third quartile"),
        ]
    elif column.is_text:
        parts += [
            (sql.SQL("min(char_length({}))").format(ref), "Shortest text"),
            (sql.SQL("max(char_length({}))").format(ref), "Longest text"),
        ]
    found = t.query(
        sql.SQL("SELECT {} FROM {} AS t").format(
            sql.SQL(", ").join(v for v, _ in parts), t.source
        )
    )[0]
    common = t.query(
        sql.SQL(
            "SELECT {v}, count(*) FROM {rows} AS t WHERE {v} IS NOT NULL"
            " GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 20"
        ).format(v=value, rows=t.source)
    )
    return Report(
        values={
            "Field": field,
            "Type": column.type,
            **{name: plain(v) for (_, name), v in zip(parts, found, strict=True)},
        },
        tables=[
            ReportTable(
                "Most common values",
                ["Value", "Rows"],
                [[plain(v), n] for v, n in common],
            )
        ],
    )


@tools.tool(
    "statistics_of_all_fields",
    "Statistics of all fields",
    inputs=[ROWS],
    outputs=[REPORT],
)
def statistics_of_all_fields(context: RunContext, rows: Table) -> Report:
    """Give an overview of every field in one table.

    The mean, sum and standard deviation are only shown for numbers. The minimum
    and maximum of texts are by alphabet.
    """
    t = Rows(context, rows)
    cells = []
    total = 0
    nothing = sql.SQL("NULL")
    for i, column in enumerate(t.columns):
        ref = t.ref(column.name)
        value = comparable(column, ref)
        if column.is_number:
            value = finite(column, value)
        sortable = column.kind != "boolean"
        numeric = column.is_number
        parts = [
            sql.SQL("count(*)"),
            sql.SQL("count(*) FILTER (WHERE {})").format(is_empty(column, ref)),
            sql.SQL("count(DISTINCT {})").format(value),
            sql.SQL("min({})").format(value) if sortable else nothing,
            sql.SQL("max({})").format(value) if sortable else nothing,
            *(
                t.aggregate(column.name, stat) if numeric else nothing
                for stat in ("mean", "sum", "standard deviation")
            ),
        ]
        total, *found = t.query(
            sql.SQL("SELECT {} FROM {} AS t").format(
                sql.SQL(", ").join(parts), t.source
            )
        )[0]
        cells.append([column.name, column.type, *(plain(v) for v in found)])
        context.progress((i + 1) / len(t.columns))
    return Report(
        values={"Rows": total, "Fields": len(t.columns)},
        tables=[
            ReportTable(
                "Fields",
                [
                    "Field",
                    "Type",
                    "Empty",
                    "Different values",
                    "Minimum",
                    "Maximum",
                    "Mean",
                    "Sum",
                    "Standard deviation",
                ],
                cells,
            )
        ],
    )


@tools.tool(
    "unique_values",
    "Unique values",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[Param("fields", "text", help=f"{FIELDS_HELP}; combinations if several")],
)
def unique_values(context: RunContext, rows: Table, fields: str) -> Table:
    """List every different value once, with the number of rows that have it.

    The list is sorted by value. Empty values are listed too, at the end.
    """
    t = Rows(context, rows)
    names = t.groups(fields)
    if not names:
        raise ToolError("Enter at least one field")
    query = group_query(t, _keys(t, names), [(sql.SQL("count(*)"), "count")])
    return t.table(query, "unique values")


@tools.tool(
    "frequency_table",
    "Frequency table",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[Param("field", "field", help="Field to count the values of")],
)
def frequency_table(context: RunContext, rows: Table, field: str) -> Table:
    """Count how often every value occurs, the most common one first.

    The shares are percentages of all rows, including rows with an empty value.
    The cumulative share adds up the shares from the top.
    """
    t = Rows(context, rows)
    key = t.sortable(field)
    order = sql.SQL("count(*) DESC, {}").format(key)
    count = sql.SQL("count(*)")
    running = sql.SQL("sum(count(*)) OVER (ORDER BY {} ROWS UNBOUNDED PRECEDING)")
    share = sql.SQL("(100.0 * {} / sum(count(*)) OVER ())::double precision")
    output = Output()
    output.add(key, field)
    output.add(count, "count")
    output.add(share.format(count), "percent")
    output.add(share.format(running.format(order)), "cumulative_percent")
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY {}) AS fid, {} FROM {} AS t GROUP BY {}"
    ).format(order, output.columns, t.source, key)
    return t.table(query, "frequencies")


@tools.tool(
    "cross_table",
    "Cross table",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param("row_field", "field", help="Its values become the rows"),
        Param(
            "column_field", "field", help="Its values become the fields; at most 200"
        ),
        Param(
            "statistic", "choice", "count", choices=STATISTICS, help="What to calculate"
        ),
        Param(
            "value_field",
            "field",
            None,
            help="Field to calculate the statistic of; rows are counted if empty",
        ),
        Param("total", "boolean", True, help="Add a field for all columns together"),
    ],
)
def cross_table(
    context: RunContext,
    rows: Table,
    row_field: str,
    column_field: str,
    statistic: str,
    value_field: str | None,
    total: bool,
) -> Table:
    """Compare two fields: one gives the rows, the other the columns.

    The cells have the number of rows with both values, or a statistic of a third
    field. Combinations that do not occur are 0 for counts, and empty for other
    statistics.
    """
    t = Rows(context, rows)
    query = pivot_query(
        t, [row_field], column_field, value_field, statistic, total=total
    )
    return t.table(query, "cross table")


@tools.tool(
    "percentiles",
    "Percentiles",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        NUMBER_FIELD,
        Param("percentiles", "text", "10, 25, 50, 75, 90", help="From 0 to 100"),
        GROUPS,
    ],
)
def percentiles(
    context: RunContext, rows: Table, field: str, percentiles: str, group_fields: str
) -> Table:
    """Calculate the values that a given share of the rows is below.

    The 50th percentile is the median. Between two rows the value is
    interpolated. The fields are called p10, p25 and so on.
    """
    t = Rows(context, rows)
    x = t.double(field)
    aggregates: list[Named] = [(sql.SQL("count({})").format(x), "count")]
    for value in dict.fromkeys(numbers(percentiles, "percentiles")):
        if not 0 <= value <= 100:
            raise ToolError("percentiles: enter numbers from 0 to 100")
        aggregates.append(
            (
                sql.SQL("percentile_cont({}) WITHIN GROUP (ORDER BY {})").format(
                    t.values(value / 100, "double precision"), x
                ),
                f"p{value:g}".replace(".", "_"),
            )
        )
    query = group_query(t, _keys(t, t.groups(group_fields)), aggregates)
    return t.table(query, "percentiles")


@tools.tool(
    "most_common_value",
    "Most common value",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[Param("field", "field", help="Field of any type"), GROUPS],
)
def most_common_value(
    context: RunContext, rows: Table, field: str, group_fields: str
) -> Table:
    """Find the value that occurs most often, and how often.

    If several values are equally common, the lowest one is given. Empty values
    are left out.
    """
    t = Rows(context, rows)
    value = t.sortable(field)
    mode = sql.SQL("mode() WITHIN GROUP (ORDER BY {})").format(value)
    # The counts of the values, from the largest: the first one is the answer.
    inner = _keys(t, t.groups(group_fields))
    keys = sql.SQL(", ").join([k for k, _ in inner] or [sql.SQL("1")])
    counted = sql.SQL(
        " JOIN (SELECT t.fid, count({v}) OVER (PARTITION BY {k}, {v}) AS n"
        " FROM {rows} AS t) AS s ON s.fid = t.fid"
    ).format(v=value, k=keys, rows=t.source)
    query = group_query(
        t,
        inner,
        [
            (mode, field),
            (sql.SQL("max(s.n)"), "count"),
            (sql.SQL("count({})").format(value), "values"),
        ],
        joins=counted,
    )
    return t.table(query, "most common values")


def bin_edges(low: float, high: float, bins: int, width: float | None) -> list[float]:
    """Return the lower limits of histogram bins, and the upper limit of the last.

    Args:
        low: Lowest value.
        high: Highest value.
        bins: Number of bins, if there is no width.
        width: Width of a bin; the bins then start at a multiple of it.
    """
    if width is None:
        if low == high:
            return [low, high]
        return [low + (high - low) * i / bins for i in range(bins)] + [high]
    first, last = math.floor(low / width), math.floor(high / width) + 1
    if last - first > 1000:
        raise ToolError("bin_width: this would make more than 1000 bins")
    return [i * width for i in range(first, last + 1)]


def histogram_counts(
    t: Rows, value: sql.Composable, bins: int, width: float | None
) -> tuple[list[float], list[int]]:
    """Count the values in each bin; returns the edges and the counts.

    A value on a limit is in the higher bin; the last bin includes its upper
    limit.
    """
    [(low, high)] = t.query(
        sql.SQL("SELECT min({v}), max({v}) FROM {rows} AS t").format(
            v=value, rows=t.source
        )
    )
    if low is None:
        raise ToolError("The field has no values")
    edges = bin_edges(low, high, bins, width)
    found = dict(
        t.query(
            sql.SQL(
                "SELECT width_bucket({v}, {edges}), count(*) FROM {rows} AS t"
                " WHERE {v} IS NOT NULL GROUP BY 1"
            ).format(
                v=value,
                edges=t.values(edges[:-1], "double precision[]"),
                rows=t.source,
            )
        )
    )
    return edges, [found.get(i, 0) for i in range(1, len(edges))]


BINS = Param("bins", "integer", 10, minimum=1, maximum=1000, help="Number of ranges")
BIN_WIDTH = Param(
    "bin_width",
    "number",
    None,
    help="Width of the ranges, instead of their number; they start at a multiple",
)


def check_width(width: float | None) -> None:
    """Raise if a width is not a positive number."""
    if width is not None and width <= 0:
        raise ToolError("bin_width: must be more than 0")


@tools.tool(
    "histogram_table",
    "Histogram table",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[NUMBER_FIELD, BINS, BIN_WIDTH],
)
def histogram_table(
    context: RunContext, rows: Table, field: str, bins: int, bin_width: float | None
) -> Table:
    """Count the values in ranges of the same width.

    A value on a limit belongs to the higher range. The last range includes its
    upper limit, unless a width is given. Empty values are not counted.
    """
    check_width(bin_width)
    t = Rows(context, rows)
    edges, counts = histogram_counts(t, t.double(field), bins, bin_width)
    total = sum(counts)
    query = sql.SQL(
        "SELECT n::integer AS fid, low AS from_value, high AS to_value, count,"
        " 100.0::double precision * count / {} AS percent"
        " FROM unnest({}, {}, {}) WITH ORDINALITY AS h(low, high, count, n)"
    ).format(
        sql.Literal(total),
        t.values(edges[:-1], "double precision[]"),
        t.values(edges[1:], "double precision[]"),
        t.values(counts, "bigint[]"),
    )
    return t.table(query, "histogram")


@tools.tool(
    "weighted_average",
    "Weighted average",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        NUMBER_FIELD,
        Param("weight_field", "field", help="Field with the weights, such as an area"),
        GROUPS,
    ],
)
def weighted_average(
    context: RunContext, rows: Table, field: str, weight_field: str, group_fields: str
) -> Table:
    """Calculate an average in which some rows count more than others.

    Only rows with both a value and a weight are used; "rows_used" is their
    number. The average is empty if the weights add up to zero.
    """
    t = Rows(context, rows)
    x, w = t.double(field), t.double(weight_field)
    (negative,) = t.counts(sql.SQL("{} < 0").format(w))
    t.warn(negative, "of the weights are negative")
    weight = sql.SQL("sum({w}) FILTER (WHERE {x} IS NOT NULL)").format(w=w, x=x)
    query = group_query(
        t,
        _keys(t, t.groups(group_fields)),
        [
            (
                sql.SQL("sum({x} * {w}) / NULLIF({s}, 0)").format(x=x, w=w, s=weight),
                "weighted_average",
            ),
            (weight, "weight_sum"),
            (sql.SQL("count({} * {})").format(x, w), "rows_used"),
        ],
    )
    return t.table(query, "weighted average")


@tools.tool(
    "top_n_per_group",
    "Top N per group",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field that decides which rows are on top"),
        Param("count", "integer", 1, minimum=1, help="Rows to keep in each group"),
        GROUPS,
        Param("highest_first", "boolean", True, help="Otherwise keep the lowest"),
    ],
)
def top_n_per_group(
    context: RunContext,
    rows: Table,
    field: str,
    count: int,
    group_fields: str,
    highest_first: bool,
) -> Table:
    """Keep the rows with the highest or lowest values in each group.

    Rows without a value are never kept. If values are equal, the row with the
    lowest id wins, so there are never more rows than asked for.
    """
    t = Rows(context, rows)
    names = t.groups(group_fields)
    joins = sql.SQL(
        " JOIN (SELECT t.fid, row_number() OVER ({} ORDER BY {}, t.fid) AS n"
        " FROM {} AS t) AS s ON s.fid = t.fid"
    ).format(
        sql.SQL("PARTITION BY {}").format(
            sql.SQL(", ").join(t.sortable(n) for n in names)
        )
        if names
        else sql.SQL(""),
        t.order(field, highest_first),
        t.source,
    )
    where = sql.SQL("s.n <= {} AND {} IS NOT NULL").format(
        t.values(count, "bigint"), t.ref(field)
    )
    return t.store(joins=joins, where=where)


@tools.tool(
    "concatenate_per_group",
    "Concatenate per group",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param("field", "field", help="Field with the values to join"),
        GROUPS,
        Param("separator", "text", ", ", help=r"\n for a new line"),
        Param("different_only", "boolean", True, help="Use repeated values only once"),
        new_field("joined"),
    ],
)
def concatenate_per_group(
    context: RunContext,
    rows: Table,
    field: str,
    group_fields: str,
    separator: str,
    different_only: bool,
    new_field: str,
) -> Table:
    """Join the values of each group into one text.

    Different values are sorted by alphabet; if all are used, they stay in the
    order of the row ids. Empty values are left out.
    """
    t = Rows(context, rows)
    names = t.groups(group_fields)
    template: LiteralString = (
        "string_agg(DISTINCT {v}, {s} ORDER BY {v})"
        if different_only
        else "string_agg({v}, {s} ORDER BY t.fid)"
    )
    # NULLIF also removes texts without characters.
    value = sql.SQL("NULLIF({}, '')").format(t.text(field))
    text = sql.SQL(template).format(v=value, s=t.values(unescape(separator)))
    query = group_query(
        t, _keys(t, names), [(text, new_field), (sql.SQL("count(*)"), "rows")]
    )
    return t.table(query, "joined values")


PERIOD = Param(
    "period",
    "choice",
    "month",
    choices=("hour", "day", "week", "month", "quarter", "year"),
    help="Length of each period",
)


@tools.tool(
    "summary_by_time_period",
    "Summary by time period",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param("date_field", "field", help="Field with dates"),
        PERIOD,
        Param("fields", "text", "", help=f"{FIELDS_HELP}, to calculate statistics of"),
        STATISTICS_PARAM,
        Param(
            "group_fields", "text", "", help=f"{FIELDS_HELP}, to separate each period"
        ),
    ],
)
def summary_by_time_period(
    context: RunContext,
    rows: Table,
    date_field: str,
    period: str,
    fields: str,
    statistics: str,
    group_fields: str,
) -> Table:
    """Calculate statistics for every day, month, year or other period.

    The field "period" has the first day of the period; weeks start on Monday.
    Periods without rows are not listed; use "Fill missing dates" to add them.
    Rows without a date are left out and counted in the log.
    """
    t = Rows(context, rows)
    date = t.date(date_field)
    (missing,) = t.counts(sql.SQL("{} IS NULL").format(date))
    t.warn(missing, f'in "{date_field}" are empty; these rows are left out')
    query = group_query(
        t,
        [(truncated(date, period), "period"), *_keys(t, t.groups(group_fields))],
        _aggregates(t, fields, statistics),
        where=sql.SQL("{} IS NOT NULL").format(date),
    )
    return t.table(query, f"by {period}")
