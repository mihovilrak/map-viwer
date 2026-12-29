"""Database: the tables of layers on the server."""

from __future__ import annotations

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportTable, Table
from mapviewer.library._fields import REPORT, RESULT, ROWS
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

_UNITS = ("bytes", "kB", "MB", "GB", "TB")


def _readable(size: float) -> str:
    """Return a number of bytes as people read it, such as ``1.5 MB``."""
    unit = 0
    while size >= 1024 and unit < len(_UNITS) - 1:
        size, unit = size / 1024, unit + 1
    return f"{size:.0f} {_UNITS[unit]}" if unit == 0 else f"{size:.1f} {_UNITS[unit]}"


@tools.tool(
    "table_size_report",
    "Table size report",
    inputs=[
        Port("tables", "table", many=True, help="Layers and tables to look at"),
    ],
    outputs=[REPORT],
)
def table_size_report(context: RunContext, tables: list[Table]) -> Report:
    """Show how much space layers and tables take on the server.

    "Data" are the rows, and "large values" the geometries and texts that are too long
    to be stored in their row. The indexes make the map and searches fast; every layer
    has two for its geometries. After many changes, a table can be larger than its rows
    need. All rows are counted, even if some are selected. Rasters are files and are
    not listed here.
    """
    ws = Workspace.of(context)
    rows = []
    totals = [0, 0, 0, 0]
    # A table that was given twice is only listed once.
    for data in {table.table: table for table in tables}.values():
        name = sql.Identifier(ws.schema, data.table)
        with ws.connection() as conn:
            row = conn.execute(
                sql.SQL(
                    "SELECT count(*), pg_relation_size({name}),"
                    " pg_table_size({name}) - pg_relation_size({name}),"
                    " pg_indexes_size({name}) FROM {table} AS t"
                ).format(
                    name=sql.SQL("{}::regclass").format(
                        sql.Literal(name.as_string(conn))
                    ),
                    table=name,
                )
            ).fetchone()
        count, rows_size, long_size, index_size = row or (0, 0, 0, 0)
        sizes = [rows_size, long_size, index_size]
        whole = sum(sizes)
        totals = [a + b for a, b in zip(totals, [count, *sizes], strict=True)]
        rows.append(
            [
                data.name or "Table",
                count,
                *map(_readable, (*sizes, whole)),
                whole,
                round(whole / count, 1) if count else None,
            ]
        )
    rows.sort(key=lambda row: -row[6])
    return Report(
        values={
            "Tables": len(rows),
            "Rows": totals[0],
            "Total size": _readable(sum(totals[1:])),
            "Total size (bytes)": sum(totals[1:]),
            "Indexes": _readable(totals[3]),
        },
        tables=[
            ReportTable(
                "Sizes",
                [
                    "Name",
                    "Rows",
                    "Data",
                    "Large values",
                    "Indexes",
                    "Total",
                    "Total (bytes)",
                    "Bytes per row",
                ],
                rows,
            )
        ],
    )


@tools.tool(
    "duplicate_layer",
    "Duplicate layer",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[Param("name", "text", "", help='Empty for the old name and "copy"')],
)
def duplicate_layer(context: RunContext, rows: Table, name: str) -> Table:
    """Copy a layer or table on the server.

    All fields, ids and geometries stay the same, and rows without a geometry are
    copied too. The copy is a layer of its own: changes to one do not change the other.
    If rows are selected, only these are copied. Colours and other settings of the map
    are not copied.
    """
    ws = Workspace.of(context)
    attributes, _ = ws.attributes(rows, "t")
    return ws.create_like(
        rows,
        sql.SQL("SELECT t.fid {} {} FROM {} AS t ORDER BY t.fid").format(
            ws.geometry(rows, "t"), attributes, ws.relation(rows)
        ),
        name=name.strip() or f"{rows.name or 'Table'} copy",
        context=context,
    )
