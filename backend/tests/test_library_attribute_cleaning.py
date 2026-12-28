"""Integration: tools for empty, repeated and unusual values."""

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


GAPS = """
    SELECT g, v, s, d::date AS d FROM (VALUES
        ('a', 1, 'x', '2026-01-01'), ('a', NULL, ' ', '2026-01-02'),
        ('b', 5, 'y', NULL), ('b', NULL, NULL, '2026-01-04'), ('b', 7, 'y', NULL)
    ) AS s(g, v, s, d)
"""


@pytest.mark.parametrize(
    ("settings", "column", "expected"),
    [
        ({"field": "v", "value": "0"}, "v", [1, 0, 5, 0, 7]),
        ({"field": "s", "value": "?"}, "s", ["x", "?", "y", "?", "y"]),
        (
            {"field": "d", "value": "2000-01-01"},
            "extract(year FROM d)::integer",
            [2026, 2026, 2000, 2026, 2000],
        ),
        (
            {"field": "s", "fill_with": "other field", "other_field": "g"},
            "s",
            ["x", "a", "y", "b", "y"],
        ),
        (
            {"field": "v", "fill_with": "mean", "group_field": "g"},
            "v",
            [1, 1, 5, 6, 7],
        ),
        ({"field": "v", "fill_with": "median"}, "v", [1, 5, 5, 5, 7]),
        (
            {"field": "v", "fill_with": "maximum", "new_field": "w"},
            "w",
            [1, 7, 5, 7, 7],
        ),
        (
            {"field": "s", "fill_with": "most common value"},
            "s",
            ["x", "y", "y", "y", "y"],
        ),
    ],
)
def test_fill_empty_values(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    column: str,
    expected: list[Any],
) -> None:
    result = tools.fill_empty_values(
        make_table(workspace, GAPS), context=context, **settings
    )
    assert [v for (v,) in read_rows(workspace, result, column)] == expected
    assert "2 empty values" in messages(context)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"field": "v", "value": "x"}, "does not fit"),
        ({"field": "v", "value": ""}, "does not fit"),
        ({"field": "d", "value": "3.4.2026"}, "YYYY-MM-DD"),
        ({"field": "v", "fill_with": "other field"}, "Choose"),
        (
            {"field": "v", "fill_with": "other field", "other_field": "s"},
            "another type",
        ),
        ({"field": "s", "fill_with": "mean"}, "plain numbers"),
    ],
)
def test_fill_errors(
    workspace: Workspace, context: RunContext, settings: dict[str, Any], message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.fill_empty_values(
            make_table(workspace, GAPS), context=context, **settings
        )


def test_fill_from_previous_row(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, GAPS)
    result = tools.fill_from_previous_row(table, field="v", context=context)
    assert read_rows(workspace, result, "v") == [(1,), (1,), (5,), (5,), (7,)]
    result = tools.fill_from_previous_row(
        table, field="v", descending=True, group_field="g", context=context
    )
    assert read_rows(workspace, result, "v") == [(1,), (None,), (5,), (7,), (7,)]
    result = tools.fill_from_previous_row(
        table, field="s", order_field="d", new_field="t", context=context
    )
    assert read_rows(workspace, result, "s, t")[1] == (" ", "x")


@pytest.mark.parametrize(
    ("settings", "fids"),
    [
        ({"fields": "v, s"}, [1, 3, 5]),
        ({"remove_if": "any field is empty"}, [1]),
        ({}, [1, 2, 3, 4, 5]),
    ],
)
def test_remove_empty_rows(
    workspace: Workspace, context: RunContext, settings: dict[str, Any], fids: list[int]
) -> None:
    result = tools.remove_empty_rows(
        make_table(workspace, GAPS), context=context, **settings
    )
    assert [f for (f,) in read_rows(workspace, result, "fid")] == fids


def test_values_to_null(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES (-999.0, ' n/a', 1), (2, 'N/A2', -999), (NULL, 'x', 3))"
        " AS s(a, b, c)",
    )
    result = tools.values_to_null(table, values="-999, N/A", context=context)
    assert read_rows(workspace, result, "a::integer, b, c") == [
        (None, None, 1),
        (2, "N/A2", None),
        (None, "x", 3),
    ]
    assert "3 values" in messages(context)
    result = tools.values_to_null(table, fields="c", values="x", context=context)
    assert read_rows(workspace, result, "c") == [(1,), (-999,), (3,)]


REPEATED = """
    SELECT k, d, j::json AS j FROM (VALUES
        ('a', 1, '{}'), ('b', 5, '{}'), ('a', 3, '{}'), (NULL, 4, '{}'),
        ('a', NULL, '{}'), (NULL, 4, '{}')
    ) AS s(k, d, j)
"""


@pytest.mark.parametrize(
    ("settings", "fids"),
    [
        ({"fields": "k"}, [1, 2, 4]),
        ({"fields": "k", "keep": "last"}, [2, 5, 6]),
        ({"fields": "k", "order_field": "d", "keep": "last"}, [2, 3, 6]),
        ({}, [1, 2, 3, 4, 5]),
    ],
)
def test_delete_duplicate_rows(
    workspace: Workspace, context: RunContext, settings: dict[str, Any], fids: list[int]
) -> None:
    result = tools.delete_duplicate_rows(
        make_table(workspace, REPEATED), context=context, **settings
    )
    assert [f for (f,) in read_rows(workspace, result, "fid")] == fids
    assert f"{6 - len(fids)} rows removed" in messages(context)


def test_mark_duplicates(workspace: Workspace, context: RunContext) -> None:
    result = tools.mark_duplicates(
        make_table(workspace, REPEATED), fields="k", context=context
    )
    assert [v for (v,) in read_rows(workspace, result, "duplicate")] == [
        1,
        0,
        2,
        1,
        3,
        2,
    ]


def test_duplicates_in_a_layer(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)", "POINT(1 1)")
    layer = tools.keep_fields(
        tools.field_calculator(
            layer, field_name="value", expression="1", context=context
        ),
        fields="value",
        context=context,
    )
    result = tools.delete_duplicate_rows(layer, context=context)
    assert isinstance(result, Vector)
    assert read_rows(workspace, result, "fid") == [(1,), (2,)]
    result = tools.delete_duplicate_rows(layer, fields="value", context=context)
    assert read_rows(workspace, result, "fid") == [(1,)]


def test_find_missing_numbers(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES ('a', 1), ('a', 4), ('b', 7), ('b', 9), ('b', NULL))"
        " AS s(g, n)",
    )
    result = tools.find_missing_numbers(table, field="n", last=6, context=context)
    assert [v for (v,) in read_rows(workspace, result, "missing")] == [2, 3, 5, 6]
    result = tools.find_missing_numbers(
        table, field="n", group_field="g", context=context
    )
    assert read_rows(workspace, result, "g, missing") == [("a", 2), ("a", 3), ("b", 8)]
    with pytest.raises(ToolError, match="too far apart"):
        tools.find_missing_numbers(table, field="n", last=10**12, context=context)


def test_find_outliers(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT CASE WHEN i = 21 THEN 500 WHEN i = 22 THEN NULL ELSE i END AS v"
        " FROM generate_series(1, 22) AS s(i)",
    )
    for method in ("interquartile range", "standard deviation"):
        result = tools.find_outliers(table, field="v", method=method, context=context)
        assert read_rows(workspace, result, "outlier") == [
            *[(False,)] * 20,
            (True,),
            (None,),
        ]
    result = tools.find_outliers(table, field="v", factor=1000, context=context)
    assert (True,) not in read_rows(workspace, result, "outlier")


def test_missing_data_report(workspace: Workspace, context: RunContext) -> None:
    report = tools.missing_data_report(make_table(workspace, GAPS), context=context)
    assert report.values == {"Rows": 5, "Rows without empty values": 1}
    assert report.tables[0].rows == [
        ["g", "text", 0, 0, 0],
        ["v", "integer", 2, 0, 40],
        ["s", "text", 2, 1, 40],
        ["d", "date", 2, 0, 40],
    ]
    assert report.charts[0].series == {"Percent": [0, 40, 40, 40]}
    empty = make_table(workspace, "SELECT 1 AS a WHERE false")
    report = tools.missing_data_report(empty, context=context)
    assert report.tables[0].rows == [["a", "integer", 0, 0, 0]]
