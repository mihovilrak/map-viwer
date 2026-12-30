"""Table tools: turn, stack, compare, sort and make tables."""

from __future__ import annotations

import datetime
import math
from collections.abc import Sequence
from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._fields import (
    FIELD_TYPES,
    FIELDS_HELP,
    MAX_NEW_FIELDS,
    MAX_NEW_ROWS,
    RANDOM,
    RESULT,
    ROWS,
    SEED,
    STATISTICS,
    TABLE,
    Output,
    Rows,
    as_text,
    check_name,
    field_names,
    is_empty,
    new_field,
    pivot_query,
    random_seed,
    type_sql,
    unquote,
)
from mapviewer.library.attribute_dates import INTERVALS
from mapviewer.library.attribute_fields import definitions
from mapviewer.postgis import GEOMETRY, ID, Column, Workspace, unique_name
from mapviewer.tools import Param, Port, tools


@tools.tool(
    "pivot",
    "Pivot",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param("row_fields", "text", help=f"{FIELDS_HELP}, that identify a row"),
        Param("column_field", "field", help="Its values become fields; at most 200"),
        Param("value_field", "field", help="Field with the values for the cells"),
        Param(
            "statistic",
            "choice",
            "sum",
            choices=STATISTICS,
            help="Used if several rows fall in one cell; choose first for texts",
        ),
    ],
)
def pivot(
    context: RunContext,
    rows: Table,
    row_fields: str,
    column_field: str,
    value_field: str,
    statistic: str,
) -> Table:
    """Turn the values of a field into fields (long to wide).

    A table with one row per place and year becomes a table with one row per
    place and a field for each year. Cells without a value stay empty.
    """
    t = Rows(context, rows)
    names = t.groups(row_fields)
    if not names:
        raise ToolError("Enter the fields that identify a row")
    query = pivot_query(t, names, column_field, value_field, statistic)
    return t.table(query, "pivot")


def _common_cast(columns: Sequence[Column]) -> LiteralString | None:
    """Return the type that holds all columns; ``None`` if they are the same."""
    if len({c.type for c in columns}) == 1:
        return None
    if all(c.is_number for c in columns):
        whole = all("int" in c.type for c in columns)
        exact = all("int" in c.type or c.type.startswith("numeric") for c in columns)
        return "bigint" if whole else "numeric" if exact else "double precision"
    if all(c.kind in ("date", "datetime") for c in columns):
        return "timestamp"
    return "text"


def _cast(
    column: Column, value: sql.Composable, kind: LiteralString | None
) -> sql.Composable:
    if kind is None:
        return value
    if kind == "text":
        return as_text(column, value)
    return sql.SQL("({})::" + kind).format(value)


@tools.tool(
    "unpivot",
    "Unpivot",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param("fields", "text", help=f"{FIELDS_HELP}, that become rows"),
        Param(
            "keep_fields",
            "text",
            "",
            help=f"{FIELDS_HELP}, to repeat in every row; all others if empty",
        ),
        Param("name_field", "text", "field", help="New field for the old field names"),
        Param("value_field", "text", "value", help="New field for the values"),
        Param("skip_empty", "boolean", False, help="No rows for empty values"),
    ],
)
def unpivot(
    context: RunContext,
    rows: Table,
    fields: str,
    keep_fields: str,
    name_field: str,
    value_field: str,
    skip_empty: bool,
) -> Table:
    """Turn fields into rows (wide to long).

    A table with a field for each year becomes a table with one row for each
    place and year. The values become text if the fields have different types.
    The result is a table without geometries.
    """
    t = Rows(context, rows)
    names = t.groups(fields)
    if not names:
        raise ToolError("Enter the fields that become rows")
    kept = t.groups(keep_fields) or [n for n in t.names if n not in names]
    check_name(name_field, kept)
    check_name(value_field, [*kept, name_field])
    columns = [t.column(n) for n in names]
    kind = _common_cast(columns)
    cells = sql.SQL(", ").join(
        sql.SQL("({}, {}, {})").format(
            sql.Literal(i), t.values(c.name), _cast(c, t.ref(c.name), kind)
        )
        for i, c in enumerate(columns)
    )
    output = Output()
    for name in kept:
        output.add(t.ref(name), name)
    output.add(sql.SQL("u.name"), name_field)
    output.add(sql.SQL("u.value"), value_field)
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY t.fid, u.n) AS fid, {} FROM {} AS t"
        " CROSS JOIN LATERAL (VALUES {}) AS u(n, name, value) WHERE {}"
    ).format(
        output.columns,
        t.source,
        cells,
        sql.SQL("u.value IS NOT NULL" if skip_empty else "true"),
    )
    return t.table(query, "unpivot")


@tools.tool(
    "transpose",
    "Transpose",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param(
            "name_field",
            "field",
            None,
            help="Its values become the new field names; row_1, row_2... if empty",
        )
    ],
)
def transpose(context: RunContext, rows: Table, name_field: str | None) -> Table:
    """Swap rows and fields. The table can have at most 200 rows.

    The first field of the result has the old field names. The values become text
    if the fields have different types.
    """
    t = Rows(context, rows)
    names = [n for n in t.names if n != name_field]
    if not names:
        raise ToolError("The table has no fields to swap")
    label = t.text(name_field) if name_field else sql.SQL("NULL::text")
    found = t.query(
        sql.SQL("SELECT t.fid, {} FROM {} AS t ORDER BY t.fid LIMIT {}").format(
            label, t.source, sql.Literal(MAX_NEW_FIELDS + 1)
        )
    )
    if len(found) > MAX_NEW_FIELDS:
        raise ToolError(f"The table has more than {MAX_NEW_FIELDS} rows")
    columns = [t.column(n) for n in names]
    kind = _common_cast(columns)
    cells = sql.SQL(", ").join(
        sql.SQL("({}, {}, {})").format(
            sql.Literal(i), t.values(c.name), _cast(c, t.ref(c.name), kind)
        )
        for i, c in enumerate(columns, 1)
    )
    output = Output()
    output.add(sql.SQL("u.name"), "field")
    for i, (fid, name) in enumerate(found, 1):
        # There is exactly one value for each row and field.
        output.add(
            sql.SQL("(array_agg(u.value) FILTER (WHERE t.fid = {}))[1]").format(
                sql.Literal(fid)
            ),
            name if name_field else f"row_{i}",
        )
    query = sql.SQL(
        "SELECT u.n AS fid, {} FROM {} AS t"
        " CROSS JOIN LATERAL (VALUES {}) AS u(n, name, value) GROUP BY u.n, u.name"
    ).format(output.columns, t.source, cells)
    return t.table(query, "transposed")


@tools.tool(
    "append_tables",
    "Append tables",
    inputs=[Port("tables", "table", many=True, help="Two or more tables or layers")],
    outputs=[TABLE],
    params=[
        Param(
            "source_field",
            "text",
            "",
            help="Name of a new field with the name of the table; none if empty",
        )
    ],
)
def append_tables(context: RunContext, tables: list[Table], source_field: str) -> Table:
    """Put the rows of several tables below each other.

    Fields with the same name are put together. A table that lacks a field gets
    empty values. If the types of a field differ, numbers become the more precise
    type, and other combinations become text. Geometries are left out.
    """
    if len(tables) < 2:
        raise ToolError("Choose at least two tables")
    inputs = [Rows(context, table) for table in tables]
    names = list(dict.fromkeys(n for t in inputs for n in t.names))
    if not names:
        raise ToolError("The tables have no fields")
    if source_field:
        check_name(source_field, names)
    casts: dict[str, LiteralString | None] = {}
    kinds: dict[str, sql.SQL] = {}
    for name in names:
        columns = [t.column(name) for t in inputs if name in t.names]
        casts[name] = _common_cast(columns)
        kinds[name] = type_sql(casts[name] or columns[0].type)
        if casts[name] == "text":
            context.log(f'"{name}" has different types and becomes text', "warning")
    parts = []
    values = inputs[0].values
    for i, t in enumerate(inputs):
        cells = [sql.SQL("{} AS source_n, t.fid AS row_n").format(sql.Literal(i))]
        if source_field:
            cells.append(
                sql.SQL("{} AS {}").format(
                    values(t.data.name or f"table {i + 1}"), identifier(source_field)
                )
            )
        for name in names:
            value = (
                _cast(t.column(name), t.ref(name), casts[name])
                if name in t.names
                else sql.SQL("NULL")
            )
            cells.append(
                sql.SQL("{}::{} AS {}").format(value, kinds[name], identifier(name))
            )
        parts.append(
            sql.SQL("SELECT {} FROM {} AS t").format(
                sql.SQL(", ").join(cells), t.source
            )
        )
    result = [*([source_field] if source_field else []), *names]
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY source_n, row_n) AS fid, {} FROM ({}) AS a"
    ).format(
        sql.SQL(", ").join(identifier("a", n) for n in result),
        sql.SQL(" UNION ALL ").join(parts),
    )
    return inputs[0].table(query, "appended")


SECOND = Port("other", "table", help="Table or layer to compare with")
COMPARED = Param(
    "fields",
    "text",
    "",
    help=f"{FIELDS_HELP}, to compare; all that both tables have if empty",
)


def _shared(t: Rows, o: Rows, fields: str) -> list[str]:
    names = field_names(fields)
    for name in names:
        t.column(name)
        o.column(name)
    if names:
        return names
    names = [n for n in t.names if n in o.names]
    if not names:
        raise ToolError("The tables have no field names in common")
    left = [n for n in (*t.names, *o.names) if n not in names]
    if left:
        t.context.log(f"Not compared, only in one table: {', '.join(left)}", "warning")
    return names


def _same_type(t: Rows, o: Rows, name: str) -> tuple[sql.Composable, sql.Composable]:
    """Return a field of both tables in a form that can be compared."""
    a, b = t.column(name), o.column(name)
    kind = _common_cast([a, b])
    if a.kind == "other" or b.kind == "other":
        kind = "text"
    return (
        _cast(a, identifier("t", name), kind),
        _cast(b, identifier("o", name), kind),
    )


def _set_operation(
    context: RunContext, rows: Table, other: Table, fields: str, common: bool
) -> Table:
    t, o = Rows(context, rows), Rows(context, other)
    names = _shared(t, o, fields)
    pairs = [_same_type(t, o, n) for n in names]
    columns = sql.SQL(", ").join(
        sql.SQL("{} AS {}").format(a, identifier(n))
        for n, (a, _) in zip(names, pairs, strict=True)
    )
    result = sql.SQL(", ").join(identifier("s", n) for n in names)
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY {}) AS fid, {} FROM"
        " (SELECT {} FROM {} AS t {} SELECT {} FROM {} AS o) AS s"
    ).format(
        result,
        result,
        columns,
        t.source,
        sql.SQL("INTERSECT" if common else "EXCEPT"),
        sql.SQL(", ").join(b for _, b in pairs),
        o.source,
    )
    return t.table(query, "common rows" if common else "other rows")


@tools.tool(
    "common_rows",
    "Common rows",
    inputs=[ROWS, SECOND],
    outputs=[TABLE],
    params=[COMPARED],
)
def common_rows(context: RunContext, rows: Table, other: Table, fields: str) -> Table:
    """List the rows that are the same in both tables.

    Only the compared fields are in the result, and repeated rows are listed
    once. Empty values count as equal to each other. Geometries are not compared.
    """
    return _set_operation(context, rows, other, fields, True)


@tools.tool(
    "rows_only_in_first_table",
    "Rows only in first table",
    inputs=[ROWS, SECOND],
    outputs=[TABLE],
    params=[COMPARED],
)
def rows_only_in_first_table(
    context: RunContext, rows: Table, other: Table, fields: str
) -> Table:
    """List the rows of the first table that are not in the second one.

    Only the compared fields are in the result, and repeated rows are listed
    once. Empty values count as equal to each other. Geometries are not compared.
    """
    return _set_operation(context, rows, other, fields, False)


@tools.tool(
    "compare_tables",
    "Compare tables",
    inputs=[
        Port("rows", "table", help="Old version of the table or layer"),
        Port("other", "table", help="New version of the table or layer"),
    ],
    outputs=[TABLE],
    params=[
        Param("key_field", "field", help="Field in both that identifies a row"),
        COMPARED,
    ],
)
def compare_tables(
    context: RunContext, rows: Table, other: Table, key_field: str, fields: str
) -> Table:
    """List the added, removed and changed rows between two versions of a table.

    The field "change" tells what happened, and "changed_fields" which fields are
    different. The other fields have the new values, or the old ones of removed
    rows. Rows without a difference are not listed. Geometries are not compared.
    """
    t, o = Rows(context, rows), Rows(context, other)
    a, b = _same_type(t, o, key_field)
    for table, key, alias in ((t, a, "t"), (o, b, "o")):
        [(repeated,)] = t.query(
            sql.SQL(
                "SELECT count(*) FROM (SELECT 1 FROM {} AS {} WHERE {} IS NOT NULL"
                " GROUP BY {} HAVING count(*) > 1) AS s"
            ).format(table.source, sql.Identifier(alias), key, key)
        )
        if repeated:
            raise ToolError(
                f'"{key_field}" does not identify the rows of'
                f" {table.data.name or 'a table'}: {repeated} values are repeated"
            )
    names = [n for n in _shared(t, o, fields) if n != key_field]
    pairs = {n: _same_type(t, o, n) for n in names}
    tests = [
        sql.SQL("CASE WHEN {} IS DISTINCT FROM {} THEN {} END").format(
            old, new, t.values(n)
        )
        for n, (old, new) in pairs.items()
    ]
    different = sql.SQL("array_to_string(ARRAY[{}]::text[], ', ')").format(
        sql.SQL(", ").join(tests)
    )
    output = Output()
    change = output.add(
        sql.SQL(
            "CASE WHEN o.fid IS NULL THEN 'removed' WHEN t.fid IS NULL THEN 'added'"
            " ELSE 'changed' END"
        ),
        "change",
    )
    output.add(
        sql.SQL("CASE WHEN t.fid IS NOT NULL AND o.fid IS NOT NULL THEN {} END").format(
            different
        ),
        "changed_fields",
    )
    output.add(sql.SQL("coalesce({}, {})").format(b, a), key_field)
    for name, (old, new) in pairs.items():
        output.add(
            sql.SQL("CASE WHEN o.fid IS NULL THEN {} ELSE {} END").format(old, new),
            name,
        )
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY coalesce({b}, {a}), t.fid, o.fid) AS fid,"
        " {columns} FROM {rows} AS t FULL JOIN {other} AS o ON {a} = {b}"
        " WHERE t.fid IS NULL OR o.fid IS NULL OR {different} <> ''"
    ).format(
        a=a,
        b=b,
        columns=output.columns,
        rows=t.source,
        other=o.source,
        different=different,
    )
    result = t.table(query, "changes")
    check = Rows(context, result)
    counts = check.query(
        sql.SQL("SELECT {c}, count(*) FROM {rows} AS t GROUP BY 1 ORDER BY 1").format(
            c=identifier("t", change), rows=check.source
        )
    )
    summary = ", ".join(f"{n} {name}" for name, n in counts)
    context.log(summary or "The tables are the same")
    return result


@tools.tool(
    "sort_table",
    "Sort table",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "fields",
            "text",
            help=f'{FIELDS_HELP}. Add " desc" to start with the highest value:'
            " country, population desc",
        )
    ],
)
def sort_table(context: RunContext, rows: Table, fields: str) -> Table:
    """Store the rows in the order of one or more fields.

    The row ids are made new, from 1 in the new order. Empty values come last.
    """
    t = Rows(context, rows)
    order: list[sql.Composable] = []
    for item in field_names(fields):
        name, descending = item, False
        if item not in t.names:
            for ending in (" desc", " asc"):
                if item.lower().endswith(ending):
                    name = unquote(item[: -len(ending)].strip())
                    descending = ending == " desc"
        order.append(t.order(name, descending))
    if not order:
        raise ToolError("Enter the fields to sort by")
    attributes, _ = t.ws.attributes(rows, "t")
    return t.ws.create_like(
        rows,
        sql.SQL(
            "SELECT row_number() OVER w AS fid {} {} FROM {} AS t"
            " WINDOW w AS (ORDER BY {}, t.fid)"
        ).format(
            t.ws.geometry(rows, "t"),
            attributes,
            t.source,
            sql.SQL(", ").join(order),
        ),
        name=f"{rows.name} sorted",
        context=context,
    )


@tools.tool(
    "sample_rows",
    "Sample rows",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("amount", "number", 10, minimum=0, help="Number or share of rows"),
        Param(
            "unit",
            "choice",
            "percent",
            choices=("percent", "rows"),
            help="What the amount or step is measured in",
        ),
        SEED,
    ],
)
def sample_rows(
    context: RunContext, rows: Table, amount: float, unit: str, seed: int | None
) -> Table:
    """Keep randomly chosen rows; all rows are equally likely.

    The number of rows is exact, also for a percentage, which is rounded.
    """
    if unit == "percent" and amount > 100:
        raise ToolError("amount: must be at most 100 percent")
    t = Rows(context, rows)
    (total,) = t.counts(sql.SQL("true"))
    size = round(total * amount / 100) if unit == "percent" else int(amount)
    joins = sql.SQL(
        " JOIN (SELECT t.fid FROM {} AS t ORDER BY {}, t.fid LIMIT {}) AS s"
        " ON s.fid = t.fid"
    ).format(
        t.source,
        sql.SQL(RANDOM).format(t.values(f"sample {random_seed(context, seed)}")),
        t.values(size, "bigint"),
    )
    context.log(f"{min(size, total)} of {total} rows")
    return t.store(joins=joins)


@tools.tool(
    "split_table_by_field",
    "Split table by field",
    inputs=[ROWS],
    outputs=[Port("results", "table", many=True, follows="rows")],
    params=[Param("field", "field", help="One result is made for each of its values")],
)
def split_table_by_field(context: RunContext, rows: Table, field: str) -> list[Table]:
    """Make a table for every different value of a field, at most 100.

    The tables are named after the values. Rows with an empty value get a table
    of their own.
    """
    t = Rows(context, rows)
    key = t.text(field)
    found = t.query(
        sql.SQL("SELECT DISTINCT {} FROM {} AS t ORDER BY 1 LIMIT 101").format(
            key, t.source
        )
    )
    if len(found) > 100:
        raise ToolError(f'"{field}" has more than 100 different values')
    attributes, _ = t.ws.attributes(rows, "t")
    results = []
    for i, (value,) in enumerate(found):
        query = sql.SQL(
            "SELECT t.fid {} {} FROM {} AS t WHERE {} IS NOT DISTINCT FROM {}"
        ).format(t.ws.geometry(rows, "t"), attributes, t.source, key, t.values(value))
        name = f"{rows.name} {value if value is not None else '(empty)'}"
        results.append(
            t.ws.create_like(rows, query, t.values.params, name=name, context=context)
        )
        context.progress((i + 1) / len(found))
    return results


@tools.tool(
    "number_series",
    "Number series",
    outputs=[TABLE],
    params=[
        Param("start", "number", 1, help="First number"),
        Param("end", "number", 100, help="Included if the steps reach it"),
        Param("step", "number", 1, help="Negative to count down"),
        new_field("number"),
    ],
)
def number_series(
    context: RunContext, start: float, end: float, step: float, new_field: str
) -> Table:
    """Make a table with a series of numbers, at most a million."""
    check_name(new_field)
    if step == 0:
        raise ToolError("step: must not be zero")
    # A small tolerance, so that 0 to 1 in steps of 0.1 includes 1.
    count = math.floor((end - start) / step + 1e-9) + 1
    if count < 1:
        raise ToolError("The end cannot be reached with this step")
    if count > MAX_NEW_ROWS:
        raise ToolError(f"This would make more than {MAX_NEW_ROWS:,} rows")
    whole = start == int(start) and step == int(step)
    query = sql.SQL(
        "SELECT i + 1 AS fid, ({}::numeric + i * {}::numeric)::{} AS {}"
        " FROM generate_series(0, {}) AS s(i)"
    ).format(
        sql.Placeholder("start"),
        sql.Placeholder("step"),
        sql.SQL("bigint" if whole else "double precision"),
        identifier(new_field),
        sql.Literal(count - 1),
    )
    params = {"start": repr(start), "step": repr(step)}
    return Workspace.of(context).create_table(query, params, name="Number series")


def _date(text: str, what: str) -> datetime.datetime:
    try:
        return datetime.datetime.fromisoformat(text.strip()).replace(tzinfo=None)
    except ValueError:
        raise ToolError(
            f"{what}: enter the date as YYYY-MM-DD or YYYY-MM-DD HH:MM"
        ) from None


_SHORTEST = {
    "minutes": 60,
    "hours": 3600,
    "days": 86_400,
    "weeks": 604_800,
    "months": 28 * 86_400,
    "years": 365 * 86_400,
}


@tools.tool(
    "date_series",
    "Date series",
    outputs=[TABLE],
    params=[
        Param("start", "text", help="First date, as 2026-01-01 or 2026-01-01 08:00"),
        Param("end", "text", help="Last date; included if the steps reach it"),
        Param(
            "step",
            "integer",
            1,
            minimum=1,
            maximum=100_000,
            help="Number of units between two dates",
        ),
        Param(
            "unit",
            "choice",
            "days",
            choices=tuple(_SHORTEST),
            help="What the amount or step is measured in",
        ),
        Param(
            "calendar_fields",
            "boolean",
            True,
            help="Add the year, quarter, month, ISO week, day and weekday (Monday is"
            " 1)",
        ),
        new_field("date"),
    ],
)
def date_series(
    context: RunContext,
    start: str,
    end: str,
    step: int,
    unit: str,
    calendar_fields: bool,
    new_field: str,
) -> Table:
    """Make a table with a series of dates, at most a million.

    Steps of months keep the day of the first date where the month has it: from
    31 January to 28 or 29 February to 31 March.
    """
    extra = ["year", "quarter", "month", "week", "day", "weekday"]
    check_name(new_field, extra if calendar_fields else [])
    first, last = _date(start, "start"), _date(end, "end")
    if last < first:
        raise ToolError("The end is before the start")
    count = int((last - first).total_seconds() // (step * _SHORTEST[unit])) + 1
    if count > MAX_NEW_ROWS:
        raise ToolError(f"This would make more than {MAX_NEW_ROWS:,} rows")
    dates = unit not in ("minutes", "hours") and first.time() == datetime.time()
    kind: LiteralString = "date" if dates else "timestamp"
    parts = [sql.SQL("s.d::" + kind + " AS {}").format(identifier(new_field))]
    if calendar_fields:
        codes: list[LiteralString] = [
            "year",
            "quarter",
            "month",
            "week",
            "day",
            "isodow",
        ]
        parts += [
            sql.SQL("extract(" + code + " FROM s.d)::integer AS {}").format(
                identifier(name)
            )
            for code, name in zip(codes, extra, strict=True)
        ]
    query = sql.SQL(
        "SELECT s.i + 1 AS fid, {} FROM (SELECT i, {}::timestamp + i * {} * {} AS d"
        " FROM generate_series(0, {}) AS g(i)) AS s WHERE s.d <= {}::timestamp"
    ).format(
        sql.SQL(", ").join(parts),
        sql.Placeholder("first"),
        sql.Literal(step),
        sql.SQL(INTERVALS[unit]),
        sql.Literal(count),
        sql.Placeholder("last"),
    )
    params = {"first": first.isoformat(), "last": last.isoformat()}
    return Workspace.of(context).create_table(query, params, name="Date series")


@tools.tool(
    "parent_and_child_tree",
    "Parent and child tree",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("id_field", "field", help="Field that identifies each row"),
        Param("parent_field", "field", help="Field with the id of the parent"),
        Param(
            "name_field",
            "field",
            None,
            help="Names for the path; the ids are used if empty",
        ),
        Param("separator", "text", " / ", help="Between the names in the path"),
    ],
)
def parent_and_child_tree(
    context: RunContext,
    rows: Table,
    id_field: str,
    parent_field: str,
    name_field: str | None,
    separator: str,
) -> Table:
    """Add the level, path and top row of each row in a hierarchy.

    - Rows without a parent, or whose parent is not in the table, have level 1.
    - "path" lists the names from the top down to the row.
    - "root" is the id of the row at the top.
    - Rows whose parents form a circle have no top, so these fields stay empty.
    """
    t = Rows(context, rows)
    used = {ID, GEOMETRY, *t.names}
    level, path, root = (unique_name(n, used) for n in ("level", "path", "root"))
    key = t.text(id_field)
    [(repeated,)] = t.query(
        sql.SQL(
            "SELECT count(*) FROM (SELECT 1 FROM {} AS t WHERE {} IS NOT NULL"
            " GROUP BY {} HAVING count(*) > 1) AS s"
        ).format(t.source, key, key)
    )
    if repeated:
        raise ToolError(f'"{id_field}" has {repeated} repeated values')
    column = t.column(parent_field)
    parent = sql.SQL("CASE WHEN NOT {} THEN {} END").format(
        is_empty(column, t.ref(parent_field)), t.text(parent_field)
    )
    joins = sql.SQL(
        " LEFT JOIN (WITH RECURSIVE n AS MATERIALIZED (SELECT t.fid, {id} AS id,"
        " {parent} AS parent, coalesce({name}, {id}, '') AS name FROM {rows} AS t),"
        " tree AS (SELECT n.fid, n.id, 1 AS level, n.name AS path, n.id AS root"
        " FROM n LEFT JOIN n AS p ON p.id = n.parent AND p.fid <> n.fid"
        " WHERE p.fid IS NULL"
        " UNION ALL SELECT n.fid, n.id, tree.level + 1, tree.path || {sep} || n.name,"
        " tree.root FROM tree JOIN n ON n.parent = tree.id AND n.fid <> tree.fid)"
        " SELECT * FROM tree) AS s ON s.fid = t.fid"
    ).format(
        id=key,
        parent=parent,
        name=t.text(name_field) if name_field else key,
        rows=t.source,
        sep=t.values(separator),
    )
    result = t.store(
        {
            level: sql.SQL("s.level"),
            path: sql.SQL("s.path"),
            root: sql.SQL("s.root"),
        },
        joins=joins,
    )
    check = Rows(context, result)
    (circles,) = check.counts(sql.SQL("{} IS NULL").format(check.ref(level)))
    if circles:
        context.log(f"The parents of {circles} rows form a circle", "warning")
    return result


@tools.tool(
    "create_table",
    "Create table",
    outputs=[TABLE],
    params=[
        Param(
            "fields",
            "text",
            help="Name and type, separated by semicolons, for example:"
            f" name: text; pop: integer. Types: {', '.join(FIELD_TYPES)}",
        ),
        Param("name", "text", "New table", help="Name of the table"),
        Param(
            "empty_rows",
            "integer",
            0,
            minimum=0,
            maximum=10_000,
            help="Number of rows without values",
        ),
    ],
)
def create_table(context: RunContext, fields: str, name: str, empty_rows: int) -> Table:
    """Make a new table without geometries, to fill in later.

    A field without a type is a text field.
    """
    parts = []
    for field, kind, expression in definitions(fields):
        if expression is not None:
            raise ToolError(f'"{field}": a new table cannot have expressions')
        parts.append(
            sql.SQL("NULL::{} AS {}").format(
                sql.SQL(FIELD_TYPES[kind or "text"]), identifier(field)
            )
        )
    query = sql.SQL("SELECT i AS fid, {} FROM generate_series(1, {}) AS s(i)").format(
        sql.SQL(", ").join(parts), sql.Literal(empty_rows)
    )
    return Workspace.of(context).create_table(query, name=name)


@tools.tool(
    "delete_rows_by_condition",
    "Delete rows by condition",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "condition",
            "expression",
            help='Rows for which this is true are deleted, for example "area" < 10',
        )
    ],
)
def delete_rows_by_condition(context: RunContext, rows: Table, condition: str) -> Table:
    """Delete the rows that meet a condition, also from the map if it is a layer.

    Rows for which the condition cannot be decided, because a value is empty, are
    kept. The log shows how many rows are deleted.
    """
    t = Rows(context, rows)
    found = t.ws.condition(rows, condition)
    t.values.params |= found.params
    (count, total) = t.counts(found.sql, sql.SQL("true"))
    context.log(f"{count} of {total} rows deleted")
    return t.store(where=sql.SQL("({}) IS NOT TRUE").format(found.sql))
