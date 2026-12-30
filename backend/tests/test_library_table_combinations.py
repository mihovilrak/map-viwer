"""Integration: every row with every row, and repeated rows."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library import table_combinations
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()


def make(ws: Workspace, query: str, name: str = "t") -> Table:
    return ws.create_table(sql.SQL(cast(Any, query)), name=name)


def names(ws: Workspace, data: Table) -> list[str]:
    return [c.name for c in ws.columns(data)]


TOWNS = "SELECT * FROM (VALUES (5, 'Split', 1), (9, 'Knin', 2)) AS s(fid, name, n)"
MONTHS = (
    "SELECT * FROM (VALUES (1, 'May', 'x'), (4, NULL, 'y')) AS s(fid, name, \"a %%\")"
)


@pytest.mark.parametrize(
    ("settings", "fields"),
    [
        ({}, ["name", "n", "name_2", "a %"]),
        ({"prefix": "m_"}, ["name", "n", "m_name", "m_a %"]),
        ({"fields_to_add": "name"}, ["name", "n", "name_2"]),
    ],
)
def test_cross_join(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    fields: list[str],
) -> None:
    result = tools.cross_join(
        make(workspace, TOWNS, "towns"),
        make(workspace, MONTHS, "months"),
        **settings,
        context=context,
    )
    assert names(workspace, result) == fields
    month = "m_name" if "prefix" in settings else "name_2"
    assert read_rows(workspace, result, f"fid, name, n, {month}") == [
        *((1, "Split", 1, "May"), (2, "Split", 1, None)),
        *((3, "Knin", 2, "May"), (4, "Knin", 2, None)),
    ]
    assert result.name == "towns with months"


def test_cross_join_of_layers(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """The first geometry stays, and only selected rows count."""
    layer = make_vector("POINT(1 1)", "POINT(2 2)", "POINT(3 3)")
    some = dataclasses.replace(layer, fids=(2, 3))
    other = dataclasses.replace(layer, fids=(1,))
    result = tools.cross_join(some, other, context=context)
    assert read_rows(workspace, result, "name, value_2, ST_AsText(geom)") == [
        *(("f2", 1, "MULTIPOINT((2 2))"), ("f3", 1, "MULTIPOINT((3 3))")),
    ]
    nothing = make(workspace, "SELECT 1 AS a WHERE false")
    assert not read_rows(
        workspace, tools.cross_join(layer, nothing, context=context), "fid"
    )


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            {},
            [
                ("a", 1),
                ("a", 2),
                ("b", 1),
                ("b", 2),
                *[(v, i) for v in "cdef" for i in (1, 2)],
            ],
        ),
        ({"count": 1}, [(v, 1) for v in "abcdef"]),
        # 2, 1.5, 0.4, -3, NULL and NaN.
        ({"count_field": "n"}, [("a", 1), ("a", 2), ("b", 1), ("b", 2)]),
        # The same as text.
        ({"count_field": "s"}, [("a", 1), ("a", 2), ("d", 1)]),
    ],
)
def test_repeat_rows(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    expected: list[Any],
) -> None:
    table = make(
        workspace,
        "SELECT * FROM (VALUES ('a', 2::float8, '2'), ('b', 1.5, ''), ('c', 0.4, 'x'),"
        " ('d', -3, '1'), ('e', NULL, NULL), ('f', 'NaN', '0')) AS s(v, n, s)",
    )
    result = tools.repeat_rows(table, **settings, context=context)
    found = read_rows(workspace, result, "fid, v, copy")
    assert [row[1:] for row in found] == expected
    assert [row[0] for row in found] == list(range(1, len(expected) + 1))
    left_out = any("without a positive number" in e.message for e in context.entries)
    assert left_out == ("count_field" in settings)


def test_repeat_features(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)")
    result = tools.repeat_rows(
        layer, count_field="value", new_field="nr", context=context
    )
    assert read_rows(workspace, result, "name, nr, ST_X(ST_Centroid(geom))") == [
        *(("f1", 1, 1), ("f2", 1, 2), ("f2", 2, 2)),
    ]


def test_limits(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(table_combinations, "MAX_NEW_ROWS", 3)
    table = make(workspace, "SELECT 1 AS n FROM generate_series(1, 2)")
    with pytest.raises(ToolError, match="would have 4 rows; at most 3"):
        tools.cross_join(table, table, context=context)
    with pytest.raises(ToolError, match="would have 4 rows; at most 3"):
        tools.repeat_rows(table, context=context)
    huge = make(workspace, "SELECT 1e300::float8 AS n")
    with pytest.raises(ToolError, match="would have 1,000,000,000"):
        tools.repeat_rows(huge, count_field="n", context=context)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"count": 0}, "at least 1"),
        ({"count_field": "x"}, 'no field "x"'),
        ({"count_field": "s"}, "does not hold plain numbers"),
        ({"new_field": "n"}, "already exists"),
    ],
)
def test_errors(
    workspace: Workspace, context: RunContext, settings: dict[str, Any], message: str
) -> None:
    table = make(workspace, "SELECT 1 AS n, 'a' AS s")
    with pytest.raises(ToolError, match=message):
        tools.repeat_rows(table, **settings, context=context)
    with pytest.raises(ToolError, match='no field "zz"'):
        tools.cross_join(table, table, fields_to_add="zz", context=context)
