"""Attribute table: empty values, repeated rows and unusual values."""

from __future__ import annotations

import re
from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportChart, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    DESCENDING,
    FIELDS_HELP,
    GROUP,
    ISO_DATE,
    MAX_NEW_ROWS,
    ORDER,
    REPORT,
    RESULT,
    ROWS,
    TABLE,
    Output,
    Rows,
    as_text,
    field_names,
    is_empty,
    new_field,
    overwrite,
    partition_by,
    storage,
)
from mapviewer.tools import Param, tools

ALL_FIELDS = Param("fields", "text", "", help=f"{FIELDS_HELP}; all fields if empty")

_FILL: dict[str, LiteralString] = {
    "mean": "avg(v)::double precision",
    "median": "percentile_cont(0.5) WITHIN GROUP (ORDER BY v::double precision)",
    "minimum": "min(v)",
    "maximum": "max(v)",
    "most common value": "mode() WITHIN GROUP (ORDER BY v)",
}


@tools.tool(
    "fill_empty_values",
    "Fill empty values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field to fill"),
        Param(
            "fill_with",
            "choice",
            "value",
            choices=("value", "other field", *_FILL),
            help="The statistics are those of the values that are not empty",
        ),
        Param("value", "text", "", help='For "value"; dates as YYYY-MM-DD'),
        Param("other_field", "field", None, help='For "other field"'),
        Param(
            "group_field",
            "field",
            None,
            help="Calculate the statistic within each value of this field",
        ),
        overwrite(),
    ],
)
def fill_empty_values(
    context: RunContext,
    rows: Table,
    field: str,
    fill_with: str,
    value: str,
    other_field: str | None,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Replace empty values by a fixed value, another field or a statistic.

    Texts without any characters count as empty. Whole numbers become decimal
    numbers if they are filled with a mean or a median.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    column = t.column(field)
    kind = storage(column)
    joins = None
    if fill_with == "value":
        if column.kind in ("date", "datetime") and not re.match(ISO_DATE, value):
            raise ToolError("value: enter the date as YYYY-MM-DD")
        text = t.values(value)
        [(valid,)] = t.query(
            sql.SQL("SELECT pg_input_is_valid({}, {})").format(
                text, sql.Literal(column.type)
            )
        )
        if not valid or (not value.strip() and not column.is_text):
            raise ToolError(f'value: "{value}" does not fit the field ({column.type})')
        if column.is_text and not value:
            raise ToolError("Enter the value to fill in")
        new = sql.SQL("{}::{}").format(text, kind)
    elif fill_with == "other field":
        if not other_field:
            raise ToolError("Choose the other field")
        other = t.column(other_field)
        new = t.ref(other_field)
        if column.is_text:
            new = as_text(other, new)
        elif other.kind != column.kind or other.kind == "other":
            raise ToolError(f'"{other_field}" has another type than "{field}"')
        elif not column.type.startswith(("double", "real")) and column.is_number:
            # Decimals from the other field must not be lost.
            kind = kind if other.type == column.type else sql.SQL("double precision")
    else:
        if fill_with in ("mean", "median"):
            source = t.double(field)
            kind = sql.SQL("double precision")
        else:
            source = sql.SQL("CASE WHEN NOT {} THEN {} END").format(
                is_empty(column, t.ref(field)), t.sortable(field)
            )
            if column.kind in ("other", "boolean") and fill_with != "most common value":
                raise ToolError(f'"{field}" has no {fill_with}')
        joins = t.group_join(source, _FILL[fill_with], group_field)
        new = sql.SQL("s.v")
    old = t.double(field) if fill_with in ("mean", "median") else t.ref(field)
    empty = is_empty(column, t.ref(field))
    (count,) = t.counts(empty)
    result = sql.SQL("CASE WHEN {} THEN ({})::{} ELSE ({})::{} END").format(
        empty, new, kind, old, kind
    )
    context.log(f"{count} empty values")
    return t.store({target: result}, joins=joins)


@tools.tool(
    "fill_from_previous_row",
    "Fill from previous row",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field to fill"),
        ORDER,
        DESCENDING,
        GROUP,
        overwrite(),
    ],
)
def fill_from_previous_row(
    context: RunContext,
    rows: Table,
    field: str,
    order_field: str | None,
    descending: bool,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Fill empty values with the last value before them, in a chosen order.

    Empty values at the start stay empty. Texts without any characters count as
    empty. Choose descending to fill from the next row instead.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    column = t.column(field)
    filled = sql.SQL("CASE WHEN NOT {} THEN {} END").format(
        is_empty(column, t.ref(field)), t.ref(field)
    )
    window = t.window(order_field, group_field, descending=descending)
    # Rows between two values get the same number as the value before them.
    joins = sql.SQL(
        " JOIN (SELECT fid, first_value(v) OVER (PARTITION BY g, block ORDER BY n) AS v"
        " FROM (SELECT t.fid, {group} AS g, {value} AS v, row_number() OVER {w} AS n,"
        " count({value}) OVER {w} AS block FROM {source} AS t) AS b"
        ") AS s ON s.fid = t.fid"
    ).format(
        group=t.sortable(group_field) if group_field else sql.SQL("1"),
        value=filled,
        w=window,
        source=t.source,
    )
    return t.store({target: sql.SQL("s.v")}, joins=joins)


@tools.tool(
    "remove_empty_rows",
    "Remove empty rows",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        ALL_FIELDS,
        Param(
            "remove_if",
            "choice",
            "all fields are empty",
            choices=("all fields are empty", "any field is empty"),
            help="When a row is removed",
        ),
    ],
)
def remove_empty_rows(
    context: RunContext, rows: Table, fields: str, remove_if: str
) -> Table:
    """Remove rows without values in the chosen fields.

    Texts without any characters count as empty. In a layer, the features are
    removed too, even if they have a geometry.
    """
    t = Rows(context, rows)
    names = t.fields(fields)
    if not names:
        raise ToolError("The table has no fields")
    tests = [is_empty(t.column(n), t.ref(n)) for n in names]
    word: LiteralString = " AND " if remove_if == "all fields are empty" else " OR "
    empty = sql.SQL("({})").format(sql.SQL(word).join(tests))
    (count,) = t.counts(empty)
    context.log(f"{count} rows removed")
    return t.store(where=sql.SQL("NOT {}").format(empty))


@tools.tool(
    "values_to_null",
    "Values to null",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        ALL_FIELDS,
        Param(
            "values",
            "text",
            "-999, -9999, N/A, NULL",
            help="Codes that mean no value, separated by commas",
        ),
    ],
)
def values_to_null(context: RunContext, rows: Table, fields: str, values: str) -> Table:
    """Turn codes for missing values, such as -999, into empty values.

    Numbers are compared as numbers, so -999 also finds -999.0. In texts the
    whole value must be the same; capital letters and outer spaces do not matter.
    """
    codes = field_names(values)
    if not codes:
        raise ToolError("Enter the values to remove")
    t = Rows(context, rows)
    texts = t.values([c.lower() for c in codes], "text[]")
    found = []
    for code in codes:
        try:
            found.append(float(code))
        except ValueError:
            continue
    decimals = t.values(found, "double precision[]")
    changes, tests = {}, []
    for name in t.fields(fields):
        column, value = t.column(name), t.ref(name)
        if column.is_number:
            if not found:
                continue
            test = sql.SQL("({})::double precision = ANY({})").format(value, decimals)
        else:
            test = sql.SQL("lower(btrim({})) = ANY({})").format(
                as_text(column, value), texts
            )
        tests.append(test)
        changes[name] = sql.SQL("CASE WHEN {} THEN NULL ELSE {} END").format(
            test, value
        )
    if tests:
        context.log(f"{sum(t.counts(*tests))} values removed")
    return t.store(changes)


def _keys(t: Rows, fields: str) -> list[sql.Composable]:
    """Return what must be equal for two rows to be the same.

    All fields and the geometry, if the user lists none.
    """
    keys = [t.sortable(n) for n in t.fields(fields)]
    if not field_names(fields) and isinstance(t.data, Vector):
        keys.append(sql.SQL("ST_AsEWKB(t.geom)"))
    if not keys:
        raise ToolError("The table has no fields to compare")
    return keys


KEY_FIELDS = Param(
    "fields",
    "text",
    "",
    help=f"{FIELDS_HELP}. Rows are the same if all these are equal; all fields and"
    " the geometry if empty",
)


@tools.tool(
    "delete_duplicate_rows",
    "Delete duplicate rows",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        KEY_FIELDS,
        Param(
            "order_field",
            "field",
            None,
            help="Decides which row is kept, such as a date; the row id if empty",
        ),
        Param(
            "keep",
            "choice",
            "first",
            choices=("first", "last"),
            help="Which row of equal ones to keep",
        ),
    ],
)
def delete_duplicate_rows(
    context: RunContext, rows: Table, fields: str, order_field: str | None, keep: str
) -> Table:
    """Keep one row of all rows that have the same values.

    Empty values count as equal to each other. To keep the newest row, order by
    a date and keep the last one; rows without a date are only kept if there is
    no other.
    """
    t = Rows(context, rows)
    last = keep == "last"
    order: list[sql.Composable] = [sql.SQL("t.fid DESC" if last else "t.fid")]
    if order_field:
        order.insert(0, t.order(order_field, last))
    joins = sql.SQL(
        " JOIN (SELECT t.fid, row_number() OVER ({} ORDER BY {}) AS n FROM {} AS t)"
        " AS s ON s.fid = t.fid"
    ).format(partition_by(_keys(t, fields)), sql.SQL(", ").join(order), t.source)
    result = t.store(joins=joins, where=sql.SQL("s.n = 1"))
    after = Rows(context, result)
    (before,), (left,) = t.counts(sql.SQL("true")), after.counts(sql.SQL("true"))
    context.log(f"{before - left} rows removed")
    return result


@tools.tool(
    "mark_duplicates",
    "Mark duplicates",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[KEY_FIELDS, new_field("duplicate")],
)
def mark_duplicates(
    context: RunContext, rows: Table, fields: str, new_field: str
) -> Table:
    """Number the rows that have the same values.

    Rows that occur only once get 0. Repeated rows get 1, 2, 3 and so on, in the
    order of their ids. Empty values count as equal to each other.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    part = partition_by(_keys(t, fields))
    value = sql.SQL(
        "CASE WHEN count(*) OVER ({p}) > 1"
        " THEN row_number() OVER ({p} ORDER BY t.fid) ELSE 0 END::integer"
    ).format(p=part)
    return t.store({name: value})


@tools.tool(
    "find_missing_numbers",
    "Find missing numbers",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param("field", "field", help="Field with whole numbers, such as house numbers"),
        Param("first", "integer", None, help="Start here; the lowest value if empty"),
        Param("last", "integer", None, help="End here; the highest value if empty"),
        GROUP,
    ],
)
def find_missing_numbers(
    context: RunContext,
    rows: Table,
    field: str,
    first: int | None,
    last: int | None,
    group_field: str | None,
) -> Table:
    """List the whole numbers that do not occur between the first and the last.

    The result is a table with one row per missing number.
    """
    if first is not None and last is not None and first > last:
        raise ToolError("The first number is above the last")
    t = Rows(context, rows)
    x = t.number(field)
    group = t.sortable(group_field) if group_field else sql.SQL("1")
    cte = sql.SQL(
        "WITH a AS (SELECT {group} AS g, {x} AS v FROM {source} AS t),"
        " e AS (SELECT g, coalesce({first}, ceil(min(v))::bigint) AS low,"
        " coalesce({last}, floor(max(v))::bigint) AS high FROM a"
        " WHERE v IS NOT NULL GROUP BY g)"
    ).format(
        group=group,
        x=x,
        source=t.source,
        first=t.values(first, "bigint"),
        last=t.values(last, "bigint"),
    )
    [(total,)] = t.query(
        sql.SQL("{} SELECT sum(greatest(high::numeric - low + 1, 0)) FROM e").format(
            cte
        )
    )
    if total is None:
        raise ToolError("The field has no values")
    if total > 10 * MAX_NEW_ROWS:
        raise ToolError("The numbers are too far apart to list all between them")
    output = Output()
    if group_field:
        output.add(sql.SQL("s.g"), group_field)
    output.add(sql.SQL("s.n"), "missing")
    query = sql.SQL(
        "{} SELECT row_number() OVER (ORDER BY s.g, s.n) AS fid, {} FROM"
        " (SELECT e.g, i.n FROM e"
        " CROSS JOIN LATERAL generate_series(e.low, e.high) AS i(n)"
        " EXCEPT SELECT a.g, a.v::bigint FROM a"
        " WHERE a.v = floor(a.v) AND abs(a.v) < 9e18) AS s"
    ).format(cte, output.columns)
    return t.table(query, "missing numbers")


@tools.tool(
    "find_outliers",
    "Find outliers",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with numbers"),
        Param(
            "method",
            "choice",
            "interquartile range",
            choices=("interquartile range", "standard deviation"),
            help="How the allowed range is calculated",
        ),
        Param(
            "factor",
            "number",
            None,
            minimum=0,
            help="Allowed distance; 1.5 interquartile ranges or 3 standard deviations"
            " if empty",
        ),
        GROUP,
        new_field("outlier"),
    ],
)
def find_outliers(
    context: RunContext,
    rows: Table,
    field: str,
    method: str,
    factor: float | None,
    group_field: str | None,
    new_field: str,
) -> Table:
    """Mark unusually high or low values in a new true or false field.

    - Interquartile range: values far below the first or above the third
      quartile. It works for most data.
    - Standard deviation: values far from the mean. Only for data without a long
      tail, and for more than about ten values.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    x = t.double(field)
    aggregate: LiteralString
    if method == "interquartile range":
        aggregate = "percentile_cont(ARRAY[0.25, 0.75]) WITHIN GROUP (ORDER BY v)"
        value = sql.SQL(
            "{x} < s.v[1] - {f} * (s.v[2] - s.v[1])"
            " OR {x} > s.v[2] + {f} * (s.v[2] - s.v[1])"
        )
        factor = 1.5 if factor is None else factor
    else:
        aggregate = "ARRAY[avg(v), stddev_samp(v)]"
        value = sql.SQL("abs({x} - s.v[1]) > {f} * s.v[2]")
        factor = 3.0 if factor is None else factor
    result = t.store(
        {name: value.format(x=x, f=t.values(factor, "double precision"))},
        joins=t.group_join(x, aggregate, group_field),
    )
    after = Rows(context, result)
    (count,) = after.counts(after.ref(name))
    context.log(f"{count} outliers")
    return result


@tools.tool(
    "missing_data_report", "Missing data report", inputs=[ROWS], outputs=[REPORT]
)
def missing_data_report(context: RunContext, rows: Table) -> Report:
    """Count the empty values of every field.

    Texts without any characters are counted as empty and are also shown on their
    own.
    """
    t = Rows(context, rows)
    (total,) = t.counts(sql.SQL("true"))
    cells: list[list[object]] = []
    for i, column in enumerate(t.columns):
        ref = t.ref(column.name)
        blank = (
            sql.SQL("btrim({}) = ''").format(ref)
            if column.is_text
            else sql.SQL("false")
        )
        empty, blanks = t.counts(is_empty(column, ref), blank)
        share = round(100 * empty / total, 2) if total else 0.0
        cells.append([column.name, column.type, empty, blanks, share])
        context.progress((i + 1) / len(t.columns))
    complete = 0
    if t.columns:
        full = sql.SQL(" AND ").join(
            sql.SQL("NOT {}").format(is_empty(c, t.ref(c.name))) for c in t.columns
        )
        (complete,) = t.counts(full)
    return Report(
        values={"Rows": total, "Rows without empty values": complete},
        tables=[
            ReportTable(
                "Empty values",
                ["Field", "Type", "Empty", "Of these, blank text", "Percent"],
                cells,
            )
        ],
        charts=[
            ReportChart(
                "Empty values in percent",
                "bar",
                [row[0] for row in cells],
                {"Percent": [float(str(row[4])) for row in cells]},
            )
        ],
    )
