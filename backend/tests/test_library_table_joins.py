"""Integration: tools that join and relate tables."""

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


LEFT = """
    SELECT * FROM (VALUES ('a', 1, 'p'), ('B ', 2, 'q'), ('c', 3, 'r'), (NULL, 4, 's'))
    AS s(k, n, name)
"""
RIGHT = """
    SELECT * FROM (VALUES
        ('a', '1', 'one', 10), ('a', '1', 'uno', 20), ('b', '2', 'two', 30),
        ('z', '9', 'nine', 40), (NULL, NULL, 'none', 50)
    ) AS s(code, num, name, extra)
"""


@pytest.mark.parametrize(
    ("settings", "columns", "expected"),
    [
        (
            {"field": "k", "other_field": "code"},
            "fid, k, name, num, name_2, extra",
            [
                (1, "a", "p", "1", "one", 10),
                (2, "B ", "q", None, None, None),
                (3, "c", "r", None, None, None),
                (4, None, "s", None, None, None),
            ],
        ),
        (
            {"field": "k", "other_field": "code", "ignore_case": True, "prefix": "o_"},
            "o_name",
            [("one",), ("two",), (None,), (None,)],
        ),
        (
            {
                "field": "n",
                "other_field": "num",
                "several_matches": "all matches",
                "fields_to_add": "extra",
            },
            "fid, n, extra",
            [(1, 1, 10), (2, 1, 20), (3, 2, 30), (4, 3, None), (5, 4, None)],
        ),
    ],
)
def test_join_by_field(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    columns: str,
    expected: list[tuple[Any, ...]],
) -> None:
    result = tools.join_by_field(
        make_table(workspace, LEFT),
        make_table(workspace, RIGHT),
        context=context,
        **settings,
    )
    assert read_rows(workspace, result, columns) == expected
    assert "rows have no match" in messages(context)


def test_join_keeps_a_layer(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)")
    other = make_table(
        workspace, "SELECT * FROM (VALUES (1.0, 'x'), (1.00, 'y')) AS s(id, text)"
    )
    result = tools.join_by_field(
        layer, other, field="value", other_field="id", context=context
    )
    assert isinstance(result, Vector)
    assert read_rows(workspace, result, "fid, text") == [(1, "x"), (2, None)]
    assert "1 of 2" in messages(context)
    assert "more than once" in messages(context)
    result = tools.flatten_relationship(
        layer, other, field="value", other_field="id", context=context
    )
    assert read_rows(workspace, result, "fid, value, text") == [
        (1, 1, "x"),
        (2, 1, "y"),
        (3, 2, None),
    ]


def test_numbers_and_text_match(workspace: Workspace, context: RunContext) -> None:
    numbers = make_table(
        workspace, "SELECT * FROM (VALUES (5.00), (7.5), (8)) AS s(id)"
    )
    texts = make_table(
        workspace, "SELECT * FROM (VALUES (' 5'), ('7.5'), ('08')) AS s(id)"
    )
    for first, second in ((numbers, texts), (texts, numbers)):
        result = tools.keep_matching_rows(
            first, second, field="id", other_field="id", context=context
        )
        assert read_rows(workspace, result, "fid") == [(1,), (2,)]


def test_join_by_several_fields(workspace: Workspace, context: RunContext) -> None:
    result = tools.join_by_several_fields(
        make_table(workspace, LEFT),
        make_table(workspace, RIGHT),
        fields="k, n",
        other_fields="code, num",
        context=context,
    )
    assert read_rows(workspace, result, "name_2, extra") == [
        ("one", 10),
        (None, None),
        (None, None),
        (None, None),
    ]


def test_matching_and_unmatched_rows(workspace: Workspace, context: RunContext) -> None:
    left, right = make_table(workspace, LEFT), make_table(workspace, RIGHT)
    settings = {"field": "k", "other_field": "code"}
    found = tools.keep_matching_rows(left, right, context=context, **settings)
    assert read_rows(workspace, found, "fid, n") == [(1, 1)]
    found = tools.find_unmatched_rows(left, right, context=context, **settings)
    assert read_rows(workspace, found, "fid, n") == [(2, 2), (3, 3), (4, 4)]


def test_full_join(workspace: Workspace, context: RunContext) -> None:
    result = tools.full_join(
        make_table(workspace, LEFT),
        make_table(workspace, RIGHT),
        field="k",
        other_field="code",
        context=context,
    )
    assert read_rows(workspace, result, "k, name, code, name_2") == [
        ("a", "p", "a", "one"),
        ("a", "p", "a", "uno"),
        ("B ", "q", None, None),
        ("c", "r", None, None),
        (None, "s", None, None),
        (None, None, "b", "two"),
        (None, None, "z", "nine"),
        (None, None, None, "none"),
    ]


def test_join_by_value_range(workspace: Workspace, context: RunContext) -> None:
    rows = make_table(workspace, "SELECT * FROM (VALUES (5), (10), (99), (NULL)) s(v)")
    ranges = make_table(
        workspace,
        "SELECT * FROM (VALUES (0, 10, 'low'), (10, 20, 'mid'), (20, NULL, 'high'))"
        " AS s(a, b, class)",
    )
    settings = {"field": "v", "from_field": "a", "to_field": "b"}
    result = tools.join_by_value_range(rows, ranges, context=context, **settings)
    assert read_rows(workspace, result, "class") == [
        ("low",),
        ("mid",),
        ("high",),
        (None,),
    ]
    result = tools.join_by_value_range(
        rows,
        ranges,
        include_upper_limit=True,
        several_matches="all matches",
        context=context,
        **settings,
    )
    assert read_rows(workspace, result, "v, class")[1:3] == [(10, "low"), (10, "mid")]


def test_join_by_nearest_time(workspace: Workspace, context: RunContext) -> None:
    rows = make_table(
        workspace,
        "SELECT ('2026-01-01 ' || t)::timestamp AS t FROM (VALUES"
        " ('10:00'), ('10:31'), ('00:00'), ('23:00'), (NULL), ('11:30')) AS s(t)",
    )
    other = make_table(
        workspace,
        "SELECT ('2026-01-01 ' || t)::timestamp AS at, v FROM (VALUES"
        " ('12:00', 3), ('10:00', 1), ('11:00', 2)) AS s(t, v)",
    )
    settings = {"date_field": "t", "other_date_field": "at"}
    result = tools.join_by_nearest_time(rows, other, context=context, **settings)
    expected = [1, 2, 1, 3, None, 2]
    assert [v for (v,) in read_rows(workspace, result, "v")] == expected
    result = tools.join_by_nearest_time(
        rows, other, maximum_difference=30, context=context, **settings
    )
    expected = [1, 2, None, None, None, 2]
    assert [v for (v,) in read_rows(workspace, result, "v")] == expected
    assert "3 of 6 rows" in messages(context)


def test_check_relationship(workspace: Workspace, context: RunContext) -> None:
    report = tools.check_relationship(
        make_table(workspace, LEFT, "left"),
        make_table(workspace, RIGHT, "right"),
        field="k",
        other_field="code",
        context=context,
    )
    assert report.values == {"Relationship": "One to many"}
    keys, only_left, only_right = report.tables
    assert keys.rows == [
        ["Rows", 4, 5],
        ["Empty keys", 1, 1],
        ["Different keys", 3, 3],
        ["Rows without a match", 3, 3],
    ]
    assert only_left.rows == [["B ", 1], ["c", 1]]
    assert only_right.rows == [["b", 1], ["z", 1]]


@pytest.mark.parametrize(
    ("settings", "column", "expected"),
    [
        ({}, "n", ["one", "two", "3", "4"]),
        ({"unknown_codes": "leave empty"}, "n", ["one", "two", None, None]),
        (
            {"field": "k", "code_field": "code", "new_field": "x"},
            "x",
            ["one", "B ", "c", None],
        ),
    ],
)
def test_lookup_values(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    column: str,
    expected: list[Any],
) -> None:
    result = tools.lookup_values(
        make_table(workspace, LEFT),
        make_table(workspace, RIGHT),
        context=context,
        **{"field": "n", "code_field": "num", "name_field": "name", **settings},
    )
    assert [v for (v,) in read_rows(workspace, result, column)] == expected


def test_errors(workspace: Workspace, context: RunContext) -> None:
    left, right = make_table(workspace, LEFT), make_table(workspace, RIGHT)
    with pytest.raises(ToolError, match="no field"):
        tools.join_by_field(left, right, field="k", other_field="k", context=context)
    with pytest.raises(ToolError, match="same number"):
        tools.join_by_several_fields(
            left, right, fields="k, n", other_fields="code", context=context
        )
    with pytest.raises(ToolError, match="numbers"):
        tools.join_by_value_range(
            left, right, field="k", from_field="num", to_field="num", context=context
        )
