"""Integration: sizes and copies of the tables of layers."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pytest
from mapviewer import Report, RunContext, Table, Vector, library, tools
from mapviewer.library.database import _readable
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


@pytest.fixture
def table(workspace: Workspace) -> Table:
    """A table with awkward names, types and gaps in its ids."""
    return workspace.create_table(
        sql.SQL(
            "SELECT i AS fid, a AS \"50%% ''A''\", b::numeric(6,2) AS \"Geom\", d"
            " FROM (VALUES (7, 'č \"x\"', 1.50, DATE '2020-02-29'),"
            " (3, NULL, NULL, NULL)) AS v(i, a, b, d)"
        ),
        name="prices",
    )


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (0, "0 bytes"),
        (1023, "1023 bytes"),
        (1024, "1.0 kB"),
        (1536, "1.5 kB"),
        (1024**2 * 2.5, "2.5 MB"),
        (1024**5, "1024.0 TB"),
    ],
)
def test_readable_sizes(size: float, text: str) -> None:
    assert _readable(size) == text


def _size(ws: Workspace, data: Table, function: str) -> int:
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL("SELECT {}(%s::regclass)").format(sql.Identifier(function)),
            (f"{ws.schema}.{data.table}",),
        ).fetchone()
    assert row
    return row[0]


class TestSizes:
    def test_report(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        table: Table,
    ) -> None:
        layer = make_vector("POINT(1 2)", "POINT(3 4)", "POINT(5 6)", name="wells")
        hidden = make_vector("POINT(0 0)", name="secret")
        some = dataclasses.replace(layer, fids=(1,))
        report = tools.table_size_report([table, some, layer], context=context)
        assert isinstance(report, Report)
        [sizes] = report.tables
        rows = {row[0]: row for row in sizes.rows}
        # The largest first; a table that is given twice counts once.
        assert [row[0] for row in sizes.rows] == ["wells", "prices"]
        wells = rows["wells"]
        total = _size(workspace, layer, "pg_total_relation_size")
        assert wells[1] == 3
        assert wells[4] == _readable(_size(workspace, layer, "pg_indexes_size"))
        assert wells[5:] == [_readable(total), total, round(total / 3, 1)]
        whole = total + _size(workspace, table, "pg_total_relation_size")
        assert report.values["Total size (bytes)"] == whole
        assert report.values["Rows"] == 5
        assert report.values["Tables"] == 2
        # Neither other tables nor the names on the server are shown.
        text = str(report.to_dict())
        assert "secret" not in text
        for data in (layer, table, hidden):
            assert data.table not in text

    def test_large_values_and_no_rows(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        text = workspace.create_table(
            sql.SQL(
                "SELECT string_agg(md5(i::text), '') AS a"
                " FROM generate_series(1, 5000) AS i"
            )
        )
        empty = workspace.create_table(sql.SQL("SELECT 1 AS a WHERE false"), name="e")
        report = tools.table_size_report([text, empty], context=context)
        big, none = report.tables[0].rows
        assert big[0] == "Table"
        assert big[6] > 100_000
        assert big[3].endswith("kB")
        assert (none[0], none[1], none[7]) == ("e", 0, None)
        single = tools.table_size_report(empty, context=context)
        assert single.values["Rows"] == 0


class TestDuplicate:
    def test_table(
        self, workspace: Workspace, context: RunContext, table: Table
    ) -> None:
        copy = tools.duplicate_layer(table, context=context)
        assert copy.table != table.table
        assert copy.name == "prices copy"
        assert not isinstance(copy, Vector)
        assert workspace.columns(copy) == workspace.columns(table)
        assert [c.type for c in workspace.columns(copy)][1] == "numeric(6,2)"
        assert read_rows(workspace, copy, "*") == read_rows(workspace, table, "*")
        assert [row[0] for row in read_rows(workspace, copy, "fid")] == [3, 7]

    @pytest.mark.parametrize(
        "shapes",
        [
            ["POINT Z(1 2 3)", "MULTIPOINT Z((4 5 6), (7 8 9))"],
            ["LINESTRING M(0 0 1, 1 1 2)"],
            ["POLYGON((0 0, 9 0, 9 9, 0 0))", "POINT(1 1)"],
            # A bow tie is not valid, but a copy does not repair it.
            ["POLYGON((0 0, 2 2, 2 0, 0 2, 0 0))"],
        ],
    )
    def test_layers(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        shapes: list[str],
    ) -> None:
        layer = make_vector(*shapes, srid=4326)
        copy = tools.duplicate_layer(layer, name="  Mine ", context=context)
        assert copy.name == "Mine"
        assert (copy.srid, copy.geom_type) == (4326, layer.geom_type)
        columns = "fid, name, value, ST_AsEWKT(geom)"
        assert read_rows(workspace, copy, columns) == read_rows(
            workspace, layer, columns
        )
        # Changes to the copy leave the layer alone.
        with workspace.connection() as conn:
            conn.execute(sql.SQL("DELETE FROM {}").format(workspace.relation(copy)))
        assert len(read_rows(workspace, layer, "fid")) == len(shapes)

    def test_selection_and_empty_geometries(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        layer = workspace.create_vector(
            sql.SQL(
                "SELECT i AS fid, CASE WHEN i < 3 THEN ST_SetSRID(ST_MakePoint(i, 0),"
                " 3765) END AS geom FROM generate_series(1, 4) AS i"
            ),
            srid=3765,
            keep_empty=True,
        )
        copy = tools.duplicate_layer(
            dataclasses.replace(layer, fids=(2, 4)), context=context
        )
        assert read_rows(workspace, copy, "fid, geom IS NULL") == [
            (2, False),
            (4, True),
        ]
        assert copy.name == "Table copy"
        none = tools.duplicate_layer(
            dataclasses.replace(layer, fids=()), context=context
        )
        assert isinstance(none, Vector)
        assert read_rows(workspace, none, "fid") == []

    def test_new_rows_get_new_ids(
        self, workspace: Workspace, context: RunContext, table: Table
    ) -> None:
        copy = tools.duplicate_layer(table, context=context)
        with workspace.connection() as conn:
            conn.execute(
                sql.SQL('INSERT INTO {} ("Geom") VALUES (1)').format(
                    workspace.relation(copy)
                )
            )
        assert [row[0] for row in read_rows(workspace, copy, "fid")] == [3, 7, 8]
