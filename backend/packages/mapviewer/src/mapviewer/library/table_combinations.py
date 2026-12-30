"""Table tools: combine all rows of two tables, and repeat rows."""

from __future__ import annotations

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    MAX_NEW_ROWS,
    RESULT,
    ROWS,
    Rows,
    field_names,
    named,
    new_field,
)
from mapviewer.library.table_joins import PREFIX
from mapviewer.tools import Param, Port, tools


@tools.tool(
    "cross_join",
    "Cross join",
    inputs=[ROWS, Port("other", "table", help="Table or layer to combine with")],
    outputs=[RESULT],
    params=[
        Param(
            "fields_to_add",
            "text",
            "",
            help="Field names of other, separated by commas; all if empty",
        ),
        PREFIX,
    ],
)
def cross_join(
    context: RunContext, rows: Table, other: Table, fields_to_add: str, prefix: str
) -> Table:
    """Combine every row of a table with every row of another one.

    For example, 10 towns and 12 months give 120 rows, one for each month in each town.
    The geometry comes from the first table, and all rows get new ids. The result can
    have at most a million rows.
    """
    t, o = Rows(context, rows), Rows(context, other)
    chosen = field_names(fields_to_add)
    for name in chosen:
        o.column(name)
    count = t.counts(sql.SQL("true"))[0] * o.counts(sql.SQL("true"))[0]
    if count > MAX_NEW_ROWS:
        raise ToolError(
            f"The result would have {count:,} rows; at most {MAX_NEW_ROWS:,} are"
            " possible"
        )
    first, names = t.ws.attributes(rows, "t")
    second, _ = t.ws.attributes(
        other,
        "o",
        exclude=[n for n in o.names if chosen and n not in chosen],
        prefix=prefix,
        taken=names,
    )
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY t.fid, o.fid) AS fid {} {} {}"
        " FROM {} AS t CROSS JOIN {} AS o"
    ).format(t.ws.geometry(rows, "t"), first, second, t.source, o.source)
    context.log(f"{count} rows")
    return t.ws.create_like(
        rows,
        query,
        name=f"{rows.name} with {other.name or 'other'}",
        context=context,
    )


@tools.tool(
    "repeat_rows",
    "Repeat rows",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "count_field",
            "field",
            None,
            help="Field that tells how often each row is needed",
        ),
        Param(
            "count",
            "integer",
            2,
            minimum=1,
            maximum=MAX_NEW_ROWS,
            help="How often each row is needed, if there is no field for it",
        ),
        new_field("copy"),
    ],
)
def repeat_rows(
    context: RunContext,
    rows: Table,
    count_field: str | None,
    count: int,
    new_field: str,
) -> Table:
    """Copy rows a number of times, such as one row for each house in a building plan.

    The new field numbers the copies of a row from 1, and all rows get new ids. With a
    field, numbers with decimals are rounded, and rows with 0, a negative number or no
    number are left out. The result can have at most a million rows.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    if count_field is None:
        times = sql.SQL("{}::numeric").format(sql.Literal(count))
    else:
        times = sql.SQL("greatest(0, round(coalesce({}, 0)::numeric))").format(
            t.number(count_field)
        )
    [(total, dropped)] = t.query(
        sql.SQL(
            "SELECT coalesce(sum({n}), 0), count(*) FILTER (WHERE {n} = 0)"
            " FROM {rows} AS t"
        ).format(n=times, rows=t.source)
    )
    if total > MAX_NEW_ROWS:
        raise ToolError(
            f"The result would have {total:,} rows; at most {MAX_NEW_ROWS:,} are"
            " possible"
        )
    if dropped:
        context.log(f"{dropped} rows without a positive number are left out", "warning")
    attributes, _ = t.ws.attributes(rows, "t")
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY t.fid, s.i) AS fid {} {}, {} FROM {} AS t"
        " CROSS JOIN LATERAL generate_series(1, {}::integer) AS s(i)"
    ).format(
        t.ws.geometry(rows, "t"),
        attributes,
        named(sql.SQL("s.i"), name),
        t.source,
        times,
    )
    return t.ws.create_like(
        rows,
        query,
        t.values.params,
        name=rows.name,
        context=context,
    )
