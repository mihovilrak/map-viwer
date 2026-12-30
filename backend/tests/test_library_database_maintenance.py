"""Integration: care for the tables of layers, indexes and versions."""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

import psycopg
import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library import database_maintenance as maintenance
from mapviewer.postgis import Workspace
from psycopg import sql

pytestmark = pytest.mark.integration
library.load()


def ask(ws: Workspace, query: str, data: Table) -> Any:
    """Return one value; ``%s`` stands for the name of the table."""
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(query),  # ty: ignore[invalid-argument-type]
            (f"{ws.schema}.{data.table}",),
        ).fetchone()
    assert row
    return row[0]


@pytest.fixture
def full(workspace: Workspace) -> Table:
    """A table with 2,000 long rows, of which all but the first ten were deleted.

    The server does not clean it up by itself in the meantime.
    """
    table = workspace.create_table(
        sql.SQL(
            "SELECT i AS fid, repeat('x', 500) AS t FROM generate_series(1, 2000) i"
        ),
        name="Cijene",
    )
    name = sql.Identifier(workspace.schema, table.table)
    with workspace.connection() as conn:
        conn.execute(
            sql.SQL("ALTER TABLE {} SET (autovacuum_enabled = false)").format(name)
        )
        conn.execute(sql.SQL("DELETE FROM {} WHERE fid > 10").format(name))
    return table


SIZE = "SELECT pg_relation_size(%s::regclass)"
ROWS = "SELECT reltuples::integer FROM pg_class WHERE oid = %s::regclass"
CLEANED = (
    "SELECT last_vacuum IS NOT NULL FROM pg_stat_all_tables WHERE relid = %s::regclass"
)


def test_vacuum(workspace: Workspace, context: RunContext, full: Table) -> None:
    before = ask(workspace, SIZE, full)
    report = tools.vacuum_and_analyze([full, full], context=context)
    assert before > 1_000_000
    # Ten rows of 500 letters fit in one page of 8 kB.
    assert ask(workspace, SIZE, full) == 8192
    assert ask(workspace, ROWS, full) == 10
    assert ask(workspace, CLEANED, full) is True
    [table] = report.tables
    [row] = table.rows
    assert row[:2] == ["Cijene", 10]
    assert row[5] == ask(workspace, "SELECT pg_table_size(%s::regclass)", full)
    assert report.values["Tables"] == 1
    json.dumps(report.to_dict())


def test_statistics_only(
    workspace: Workspace, context: RunContext, full: Table
) -> None:
    """The size stays, but the number of rows is known."""
    before = ask(workspace, SIZE, full)
    report = tools.vacuum_and_analyze(
        [full], work="update statistics only", context=context
    )
    assert ask(workspace, SIZE, full) == before
    assert ask(workspace, ROWS, full) == 10
    assert ask(workspace, CLEANED, full) is False
    assert report.tables[0].rows[0][1] == 10
    count = "SELECT count(*) FROM pg_stats WHERE schemaname || '.' || tablename = %s"
    assert ask(workspace, count, full) == 2


def test_other_tables_are_left_alone(
    workspace: Workspace, context: RunContext, full: Table, make_vector: Any
) -> None:
    """Only the chosen layer is cleaned, and the connection is as before."""
    layer = make_vector("POINT(1 1)", "POINT(2 2)")
    before = ask(workspace, SIZE, full)
    report = tools.vacuum_and_analyze(
        [dataclasses.replace(layer, fids=(1,))], context=context
    )
    assert ask(workspace, SIZE, full) == before
    assert ask(workspace, CLEANED, full) is False
    assert report.tables[0].rows[0][1] == 2
    for _ in range(4):
        with workspace.pool.connection() as conn:
            assert not conn.autocommit
            row = conn.execute(
                "SELECT current_setting('lock_timeout'),"
                " current_setting('statement_timeout')"
            ).fetchone()
            assert row == ("0", "0")


def test_layer_in_use(
    workspace: Workspace,
    context: RunContext,
    full: Table,
    postgis_url: str,
) -> None:
    """The tool does not wait for ever, and does not stop the other change."""
    workspace.timeout = 0.5
    with psycopg.connect(postgis_url) as other:
        other.execute(
            sql.SQL("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE").format(
                sql.Identifier(workspace.schema, full.table)
            )
        )
        with pytest.raises(ToolError, match=r"took too long|in use by another"):
            tools.vacuum_and_analyze([full], context=context)
    workspace.timeout = 30
    tools.vacuum_and_analyze([full], context=context)


# --- indexes


def test_index_usage(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)", name="Točke")
    plain = workspace.create_table(sql.SQL('SELECT 1 AS "Broj ""1"""'), name="Brojevi")
    with workspace.connection() as conn:
        conn.execute(
            sql.SQL('CREATE UNIQUE INDEX ON {} ("Broj ""1""")').format(
                sql.Identifier(workspace.schema, plain.table)
            )
        )
    report = tools.index_usage_report([layer, plain, layer], context=context)
    [table] = report.tables
    assert [row[:4] for row in table.rows] == [
        ["Točke", "Finds rows by their id", "fid", "btree, unique"],
        ["Točke", "Finds geometries for the tools", "geom", "gist"],
        [
            *("Točke", "Finds geometries for the map"),
            *("st_transform(geom, 3857)", "gist"),
        ],
        ["Brojevi", "Finds rows by their id", "fid", "btree, unique"],
        ["Brojevi", "Finds rows by a field", '"Broj ""1"""', "btree, unique"],
    ]
    assert report.values["Indexes"] == 5
    assert report.values["Never used"] == 5
    assert sum(row[5] for row in table.rows[:3]) == ask(
        workspace, "SELECT pg_indexes_size(%s::regclass)", layer
    )
    text = json.dumps(report.to_dict())
    assert "vec_" not in text
    assert workspace.schema not in text


def test_used_index(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)")
    with workspace.connection() as conn:
        conn.execute("SET LOCAL enable_seqscan = off")
        for fid in (1, 2, 1):
            conn.execute(
                sql.SQL("SELECT name FROM {} WHERE fid = {}").format(
                    workspace.relation(layer), sql.Literal(fid)
                )
            ).fetchall()
        conn.execute("SELECT pg_stat_force_next_flush()")
    with workspace.connection() as conn:
        conn.execute("SELECT 1")
    # The numbers of a connection arrive when it is idle.
    for _ in range(100):
        [table] = tools.index_usage_report([layer], context=context).tables
        if table.rows[0][6]:
            break
    assert table.rows[0][6:8] == [3, 3]
    assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", table.rows[0][8])
    assert table.rows[1][6] == 0


# --- versions


def test_versions(workspace: Workspace, context: RunContext) -> None:
    report = tools.database_extensions_report(context=context)
    with workspace.connection() as conn:
        row = conn.execute("SELECT version(), postgis_full_version()").fetchone()
    assert row
    server, full = row
    assert server.startswith(f"PostgreSQL {report.values['PostgreSQL']}")
    assert f'POSTGIS="{report.values["PostGIS"]}' in full
    assert f'GEOS="{report.values["GEOS"]}' in full
    assert f'PROJ="{report.values["PROJ"]}' in full
    assert all(re.fullmatch(r"\d+(\.\d+)+", v) for v in report.values.values())
    # No folders, addresses or names of the server.
    text = json.dumps(report.to_dict())
    assert "/" not in text
    assert "http" not in text


@pytest.mark.parametrize(
    ("text", "version"),
    [
        ("9.8.0 NETWORK_ENABLED=OFF DATABASE_PATH=/usr/share/proj/proj.db", "9.8.0"),
        ("GDAL 3.12.1, released 2026/01/01", "3.12.1"),
        ("19", "19"),
        ("", None),
        (None, None),
    ],
)
def test_version(text: str | None, version: str | None) -> None:
    assert maintenance._version(text) == version
