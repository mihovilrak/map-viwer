"""Database: care for the tables of layers, and what the server can do."""

from __future__ import annotations

import re
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import psycopg
import rasterio
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportTable, Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import REPORT, plain
from mapviewer.library.database import _readable
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

TABLES = Port("tables", "table", many=True, help="Layers and tables to look at")
_BOTH, _STATISTICS = "free space and update statistics", "update statistics only"


def _once(tables: Sequence[Table]) -> list[Table]:
    """Return the tables; one that was given twice only once."""
    return list({table.table: table for table in tables}.values())


@contextmanager
def _outside_transaction(ws: Workspace) -> Generator[psycopg.Connection]:
    """Open a connection for statements that cannot run in a transaction."""
    with ws.pool.connection() as conn:
        conn.autocommit = True
        try:
            conn.execute(
                "SELECT set_config('statement_timeout', %s, false),"
                " set_config('lock_timeout', '10s', false)",
                (str(int(ws.timeout * 1000)),),
            )
            yield conn
        except psycopg.errors.LockNotAvailable:
            raise ToolError(
                "The layer is in use by another change; try again in a moment"
            ) from None
        except psycopg.errors.QueryCanceled:
            raise ToolError("The operation took too long") from None
        finally:
            if not conn.closed:
                conn.execute("RESET statement_timeout")
                conn.execute("RESET lock_timeout")
                conn.autocommit = False


@tools.tool(
    "vacuum_and_analyze",
    "Vacuum and analyze",
    inputs=[TABLES],
    outputs=[REPORT],
    params=[
        Param(
            "work",
            "choice",
            _BOTH,
            choices=(_BOTH, _STATISTICS),
            help="Statistics alone are quick, because only some of the rows are read",
        )
    ],
)
def vacuum_and_analyze(context: RunContext, tables: list[Table], work: str) -> Report:
    """Clean up the tables of layers after many changes.

    When rows are changed or deleted, their old versions stay in the table for a while.
    This makes their space free for new rows. The statistics help the database to find
    the fastest way for a search; they matter after large changes.

    The server does the same by itself from time to time, so this is only needed right
    after many changes. The layers can be used and edited in the meantime, and their
    data does not change. A table seldom gets smaller, because the free space is kept
    for new rows; "Duplicate layer" gives a copy without any free space.
    """
    ws = Workspace.of(context)
    rows: list[list[Any]] = []
    chosen = _once(tables)
    size = sql.SQL("SELECT pg_table_size({0}), pg_stat_get_dead_tuples({0})")
    with _outside_transaction(ws) as conn:
        for number, data in enumerate(chosen):
            context.check_cancelled()
            context.progress(number / len(chosen))
            name = sql.Identifier(ws.schema, data.table)
            place = sql.SQL("{}::regclass").format(sql.Literal(name.as_string(conn)))
            before, old = conn.execute(size.format(place)).fetchone() or (0, 0)
            conn.execute(
                sql.SQL(
                    "VACUUM (ANALYZE) {}" if work == _BOTH else "ANALYZE {}"
                ).format(name)
            )
            after, _ = conn.execute(size.format(place)).fetchone() or (0, 0)
            [count] = conn.execute(
                sql.SQL("SELECT reltuples FROM pg_class WHERE oid = {}").format(place)
            ).fetchone() or (0,)
            rows.append(
                [
                    data.name or "Table",
                    int(max(0, count)),
                    old,
                    _readable(before),
                    _readable(after),
                    after,
                ]
            )
    return Report(
        values={"Tables": len(rows), "Work": work},
        tables=[
            ReportTable(
                "Tables",
                [
                    "Name",
                    "Rows (estimate)",
                    "Old versions of rows (estimate)",
                    "Size before",
                    "Size after",
                    "Size after (bytes)",
                ],
                rows,
            )
        ],
    )


@tools.tool(
    "index_usage_report",
    "Index usage report",
    inputs=[TABLES],
    outputs=[REPORT],
)
def index_usage_report(context: RunContext, tables: list[Table]) -> Report:
    """Show the indexes of layers and tables, how large they are, and how often used.

    An index makes a search faster, but takes space and time when rows change. Every
    layer has one for the ids and two for the geometries: one in the system of the
    layer, for the tools, and one in that of the map.

    The numbers count from the last restart of the statistics, which can be long ago.
    Small tables are read as a whole, because that is faster, so their indexes are
    hardly ever used.
    """
    ws = Workspace.of(context)
    rows: list[list[Any]] = []
    for data in _once(tables):
        with ws.connection() as conn:
            name = sql.Identifier(ws.schema, data.table).as_string(conn)
            found = conn.execute(
                "SELECT x.indisprimary, x.indisunique, a.amname, (SELECT"
                " string_agg(pg_get_indexdef(x.indexrelid, n, true), ', ' ORDER BY n)"
                " FROM generate_series(1, x.indnkeyatts) AS n),"
                " pg_relation_size(x.indexrelid), s.idx_scan, s.idx_tup_read,"
                " s.last_idx_scan, t.seq_scan"
                " FROM pg_index AS x JOIN pg_class AS c ON c.oid = x.indexrelid"
                " JOIN pg_am AS a ON a.oid = c.relam"
                " LEFT JOIN pg_stat_user_indexes AS s ON s.indexrelid = x.indexrelid"
                " LEFT JOIN pg_stat_user_tables AS t ON t.relid = x.indrelid"
                " WHERE x.indrelid = %s::regclass ORDER BY x.indexrelid",
                (name,),
            ).fetchall()
        for primary, unique, method, columns, size, scans, read, last, whole in found:
            kind = f"{method}, unique" if unique else method
            rows.append(
                [
                    data.name or "Table",
                    _purpose(columns, primary),
                    columns,
                    kind,
                    _readable(size),
                    size,
                    scans or 0,
                    read or 0,
                    plain(last.replace(microsecond=0)) if last else None,
                    whole or 0,
                ]
            )
    return Report(
        values={
            "Indexes": len(rows),
            "Never used": sum(row[6] == 0 for row in rows),
            "Total size": _readable(sum(row[5] for row in rows)),
        },
        tables=[
            ReportTable(
                "Indexes",
                [
                    "Table",
                    "Purpose",
                    "Fields",
                    "Kind",
                    "Size",
                    "Size (bytes)",
                    "Searches",
                    "Entries read",
                    "Last used",
                    "Times the whole table was read",
                ],
                rows,
            )
        ],
    )


def _purpose(columns: str, primary: bool) -> str:
    if primary:
        return "Finds rows by their id"
    if columns.lower().startswith("st_transform(geom"):
        return "Finds geometries for the map"
    if columns == "geom":
        return "Finds geometries for the tools"
    return "Finds rows by a field"


@tools.tool(
    "database_extensions_report",
    "Database extensions report",
    outputs=[REPORT],
)
def database_extensions_report(context: RunContext) -> Report:
    """Show the versions of the database and of the libraries behind the tools.

    A few tools need newer versions of PostGIS or GDAL, and results can differ a little
    between versions. Add these numbers if you report a problem. The report has nothing
    else about the server.
    """
    ws = Workspace.of(context)
    with ws.connection() as conn:
        row = conn.execute(
            "SELECT current_setting('server_version'), postgis_lib_version(),"
            " postgis_geos_version(), postgis_proj_version()"
        ).fetchone()
    # Some answers go on with addresses and folders of the server.
    versions = [_version(text) for text in row or ("",) * 4]
    program = _version(ws.run_program(["ogr2ogr", "--version"], context))
    uses = (
        ("PostgreSQL", "Tables and calculations with fields"),
        ("PostGIS", "Geometries"),
        ("GEOS", "Overlays, buffers and the like, in PostGIS"),
        ("PROJ", "Coordinate systems, in PostGIS"),
        ("GDAL", "Import and export of files"),
        ("GDAL for rasters", "Calculations with rasters"),
    )
    found = [*versions, program, _version(rasterio.__gdal_version__)]
    return Report(
        values={name: version for (name, _), version in zip(uses, found, strict=True)},
        tables=[
            ReportTable(
                "Versions",
                ["Part", "Version", "Used for"],
                [
                    [name, version, use]
                    for (name, use), version in zip(uses, found, strict=True)
                ],
            )
        ],
    )


def _version(text: str | None) -> str | None:
    """Return the first number with dots in a text."""
    found = re.search(r"\d+(\.\d+)*", text or "")
    return found[0] if found else None
