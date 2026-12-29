"""Integration: tools that reshape, combine and make tables."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def make_table(ws: Workspace, query: str, name: str = "table") -> Table:
    """Create a plain table from a query."""
    return ws.create_table(sql.SQL(cast(Any, query.replace("%", "%%"))), name=name)


def messages(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


WIDE = """
    SELECT * FROM (VALUES ('a', 1, 2.5), ('b', NULL, 4), (NULL, 5, NULL))
    AS s(name, y2020, y2021)
"""


def test_unpivot_and_pivot(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, WIDE)
    long = tools.unpivot(
        table, fields="y2020, y2021", name_field="year", context=context
    )
    assert read_rows(workspace, long, "name, year, value::text") == [
        ("a", "y2020", "1"),
        ("a", "y2021", "2.5"),
        ("b", "y2020", None),
        ("b", "y2021", "4"),
        (None, "y2020", "5"),
        (None, "y2021", None),
    ]
    wide = tools.pivot(
        long,
        row_fields="name",
        column_field="year",
        value_field="value",
        context=context,
    )
    assert read_rows(workspace, wide, "name, y2020::text, y2021::text") == [
        ("a", "1", "2.5"),
        ("b", None, "4"),
        (None, "5", None),
    ]
    mixed = tools.unpivot(
        table,
        fields="name, y2020",
        keep_fields="y2021",
        skip_empty=True,
        context=context,
    )
    assert read_rows(workspace, mixed, "field, value") == [
        ("name", "a"),
        ("y2020", "1"),
        ("name", "b"),
        ("y2020", "5"),
    ]


def test_pivot_column_names(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES (1, 10.0, 'x'), (1, 9, 'y'), (1, 9.0, 'z'),"
        " (1, NULL, 'n')) AS s(id, c, v)",
    )
    result = tools.pivot(
        table,
        row_fields="id",
        column_field="c",
        value_field="v",
        statistic="first",
        context=context,
    )
    assert [c.name for c in workspace.columns(result)] == ["id", "9", "10", "(empty)"]
    assert read_rows(workspace, result, '"9", "10", "(empty)"') == [("y", "x", "n")]


def test_transpose(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, WIDE)
    result = tools.transpose(table, name_field="name", context=context)
    assert read_rows(workspace, result, 'field, a::text, b::text, "(empty)"::text') == [
        ("y2020", "1", None, "5"),
        ("y2021", "2.5", "4", None),
    ]
    result = tools.transpose(table, context=context)
    assert read_rows(workspace, result, "field, row_1, row_2")[0] == ("name", "a", "b")


def test_append_tables(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    first = make_table(workspace, "SELECT 1 AS a, 'x'::text AS b, 1 AS c", "one")
    second = make_table(workspace, "SELECT 2.5 AS a, 7 AS b, 1::bigint AS c", "two")
    layer = make_vector("POINT(1 1)")
    result = tools.append_tables(
        [first, second, layer], source_field="source", context=context
    )
    assert [(c.name, c.type) for c in workspace.columns(result)] == [
        ("source", "text"),
        ("a", "numeric"),
        ("b", "text"),
        ("c", "bigint"),
        ("name", "text"),
        ("value", "double precision"),
    ]
    assert read_rows(workspace, result, "source, a::text, b, c, name") == [
        ("one", "1", "x", 1, None),
        ("two", "2.5", "7", 1, None),
        ("layer", None, None, None, "f1"),
    ]
    with pytest.raises(ToolError, match="at least two"):
        tools.append_tables([first], context=context)


OLD = """
    SELECT * FROM (VALUES (1, 'a', 1.0), (2, 'b', NULL), (3, 'c', 3), (4, NULL, 4))
    AS s(id, name, v)
"""
NEW = """
    SELECT * FROM (VALUES (1, 'a', 1), (2, 'B', NULL), (4, NULL, 5), (5, 'e', 5))
    AS s(id, name, v)
"""


def test_compare_tables(workspace: Workspace, context: RunContext) -> None:
    old, new = make_table(workspace, OLD), make_table(workspace, NEW)
    result = tools.compare_tables(old, new, key_field="id", context=context)
    assert read_rows(
        workspace, result, "change, changed_fields, id, name, v::integer"
    ) == [
        ("changed", "name", 2, "B", None),
        ("removed", None, 3, "c", 3),
        ("changed", "v", 4, None, 5),
        ("added", None, 5, "e", 5),
    ]
    assert "1 added, 2 changed, 1 removed" in messages(context)
    same = tools.compare_tables(old, old, key_field="id", context=context)
    assert read_rows(workspace, same, "fid") == []
    assert "the same" in messages(context)
    repeated = make_table(
        workspace, "SELECT 1 AS id, 2 AS v FROM generate_series(1, 2)"
    )
    with pytest.raises(ToolError, match="repeated"):
        tools.compare_tables(old, repeated, key_field="id", context=context)


def test_common_and_other_rows(workspace: Workspace, context: RunContext) -> None:
    old, new = make_table(workspace, OLD), make_table(workspace, NEW)
    result = tools.common_rows(old, new, context=context)
    assert read_rows(workspace, result, "id, name") == [(1, "a")]
    result = tools.rows_only_in_first_table(
        old, new, fields="id, name", context=context
    )
    assert read_rows(workspace, result, "id, name") == [(2, "b"), (3, "c")]
    other = make_table(workspace, "SELECT 1 AS x")
    with pytest.raises(ToolError, match="in common"):
        tools.common_rows(old, other, context=context)


def test_sort_table(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES ('b', 1), ('a', 1), ('a', 2), (NULL, 3)) AS s(k, v)",
    )
    result = tools.sort_table(table, fields="k, v desc", context=context)
    assert read_rows(workspace, result, "fid, k, v") == [
        (1, "a", 2),
        (2, "a", 1),
        (3, "b", 1),
        (4, None, 3),
    ]
    layer = make_vector("POINT(1 1)", "POINT(2 2)")
    result = tools.sort_table(layer, fields="value DESC", context=context)
    assert isinstance(result, Vector)
    assert read_rows(workspace, result, "fid, name") == [(1, "f2"), (2, "f1")]


def test_sample_rows(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, "SELECT i AS v FROM generate_series(1, 200) AS s(i)")
    samples = [
        read_rows(
            workspace,
            tools.sample_rows(table, amount=5, seed=seed, context=context),
            "fid, v",
        )
        for seed in (1, 1, 2)
    ]
    assert samples[0] == samples[1] != samples[2]
    assert len(samples[0]) == 10
    result = tools.sample_rows(table, amount=500, unit="rows", context=context)
    assert len(read_rows(workspace, result, "fid")) == 200


def test_split_table_by_field(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)", "POINT(3 3)")
    layer = tools.field_calculator(
        layer,
        field_name="name",
        expression="CASE WHEN value < 3 THEN 'x' END",
        context=context,
    )
    results = tools.split_table_by_field(layer, field="name", context=context)
    assert [r.name for r in results] == ["layer x", "layer (empty)"]
    assert all(isinstance(r, Vector) for r in results)
    assert read_rows(workspace, results[0], "fid") == [(1,), (2,)]
    assert read_rows(workspace, results[1], "fid") == [(3,)]


def test_number_series(workspace: Workspace, context: RunContext) -> None:
    result = tools.number_series(start=0, end=1, step=0.1, context=context)
    values = [v for (v,) in read_rows(workspace, result, "number")]
    assert values == [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    result = tools.number_series(start=5, end=0, step=-2, context=context)
    assert read_rows(workspace, result, "number") == [(5,), (3,), (1,)]
    for settings in ({"step": 0}, {"end": -1}, {"end": 1e9}):
        with pytest.raises(ToolError):
            tools.number_series(context=context, **settings)


def test_date_series(workspace: Workspace, context: RunContext) -> None:
    result = tools.date_series(
        start="2024-01-31", end="2024-04-30", unit="months", context=context
    )
    assert read_rows(workspace, result, "date::text, week, weekday, quarter") == [
        ("2024-01-31", 5, 3, 1),
        ("2024-02-29", 9, 4, 1),
        ("2024-03-31", 13, 7, 1),
        ("2024-04-30", 18, 2, 2),
    ]
    result = tools.date_series(
        start="2026-01-01 08:00",
        end="2026-01-01 09:00",
        step=30,
        unit="minutes",
        calendar_fields=False,
        new_field="t",
        context=context,
    )
    assert read_rows(workspace, result, "t::text") == [
        ("2026-01-01 08:00:00",),
        ("2026-01-01 08:30:00",),
        ("2026-01-01 09:00:00",),
    ]
    with pytest.raises(ToolError, match="YYYY-MM-DD"):
        tools.date_series(start="1.2.2026", end="2026-02-02", context=context)
    with pytest.raises(ToolError, match="before"):
        tools.date_series(start="2026-02-03", end="2026-02-02", context=context)


def test_parent_and_child_tree(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        """
        SELECT * FROM (VALUES (1, NULL, 'top'), (2, '1', 'mid'), (3, '2', 'low'),
            (4, '99', 'lost'), (5, '6', 'x'), (6, '5', 'y'), (7, '7', 'self'))
        AS s(id, parent, name)
        """,
    )
    result = tools.parent_and_child_tree(
        table,
        id_field="id",
        parent_field="parent",
        name_field="name",
        context=context,
    )
    assert read_rows(workspace, result, "fid, level, path, root") == [
        (1, 1, "top", "1"),
        (2, 2, "top / mid", "1"),
        (3, 3, "top / mid / low", "1"),
        (4, 1, "lost", "4"),
        (5, None, None, None),
        (6, None, None, None),
        (7, 1, "self", "7"),
    ]
    assert "2 rows form a circle" in messages(context)


def test_create_table(workspace: Workspace, context: RunContext) -> None:
    result = tools.create_table(
        fields="name; pop: integer; since: date",
        name="Places",
        empty_rows=2,
        context=context,
    )
    assert result.name == "Places"
    assert [(c.name, c.type) for c in workspace.columns(result)] == [
        ("name", "text"),
        ("pop", "bigint"),
        ("since", "date"),
    ]
    assert read_rows(workspace, result, "fid, name") == [(1, None), (2, None)]
    result = tools.create_table(fields="a", context=context)
    assert read_rows(workspace, result, "fid") == []


def test_delete_rows_by_condition(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    table = make_table(workspace, WIDE)
    result = tools.delete_rows_by_condition(
        table, condition="y2020 < 3 OR name = 'x%'", context=context
    )
    assert read_rows(workspace, result, "fid") == [(2,), (3,)]
    assert "1 of 3 rows deleted" in messages(context)
    layer = make_vector("POINT(1 1)", "POINT(2 2)")
    result = tools.delete_rows_by_condition(
        layer, condition="value = 1", context=context
    )
    assert isinstance(result, Vector)
    assert read_rows(workspace, result, "fid") == [(2,)]
    with pytest.raises(ToolError, match="condition"):
        tools.delete_rows_by_condition(layer, condition="value", context=context)


def test_sort_by_a_quoted_name(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace, 'SELECT * FROM (VALUES (1, 5), (2, 9), (3, 7)) AS s(n, "a, b")'
    )
    result = tools.sort_table(table, fields='"a, b" desc, n', context=context)
    assert read_rows(workspace, result, "n") == [(2,), (3,), (1,)]


def test_tree_keeps_fields_with_the_names_of_its_own(
    workspace: Workspace, context: RunContext
) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES (1, NULL, 'x'), (2, 1, 'y')) AS s(id, up, level)",
    )
    result = tools.parent_and_child_tree(
        table, id_field="id", parent_field="up", context=context
    )
    assert read_rows(workspace, result, "level, level_2, path, root") == [
        ("x", 1, "1", "1"),
        ("y", 2, "1 / 2", "1"),
    ]
