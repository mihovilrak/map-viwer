"""Integration: tools that summarize tables."""

from __future__ import annotations

import dataclasses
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


SALES = """
    SELECT shop, item, n, w, d::date AS d FROM (VALUES
        ('a', 'x', 1, 1.0, '2026-01-05'), ('a', 'x', 3, 3.0, '2026-01-20'),
        ('a', 'y', NULL, 5.0, '2026-03-01'), ('b', 'x', 10, NULL, '2026-01-31'),
        (NULL, 'z', 6, 0.0, NULL)
    ) AS s(shop, item, n, w, d)
"""


@pytest.mark.parametrize(
    ("tool", "settings", "columns", "expected"),
    [
        (
            "group_and_summarize",
            {
                "group_fields": "shop",
                "fields": "n",
                "statistics": "count, sum, mean, median, range, first, last",
            },
            "shop, rows, n_count, n_sum::integer, n_mean, n_median, n_range, n_first,"
            " n_last",
            [
                ("a", 3, 2, 4, 2, 2, 2, 1, 3),
                ("b", 1, 1, 10, 10, 10, 0, 10, 10),
                (None, 1, 1, 6, 6, 6, 0, 6, 6),
            ],
        ),
        (
            "group_and_summarize",
            {
                "fields": "item, d",
                "statistics": "minimum, maximum, distinct, most common",
            },
            "rows, item_minimum, item_maximum, item_distinct, item_most_common,"
            " d_minimum::text",
            [(5, "x", "z", 3, "x", "2026-01-05")],
        ),
        (
            "group_and_summarize",
            {"fields": "n", "statistics": "standard deviation, variance"},
            "round(n_standard_deviation::numeric, 4)::text, n_variance",
            [("3.9158", pytest.approx(46 / 3))],
        ),
        (
            "subtotals",
            {"group_fields": "shop, item", "fields": "n"},
            "shop, item, level, rows, n_sum::integer",
            [
                ("a", "x", 2, 2, 4),
                ("a", "y", 2, 1, None),
                ("a", None, 1, 3, 4),
                ("b", "x", 2, 1, 10),
                ("b", None, 1, 1, 10),
                (None, "z", 2, 1, 6),
                (None, None, 1, 1, 6),
                (None, None, 0, 5, 20),
            ],
        ),
        (
            "subtotals",
            {
                **{"group_fields": "shop, item", "fields": "n"},
                "combinations": "every combination",
            },
            "shop, item, level, grouped_by, rows, n_sum::integer",
            [
                ("a", "x", 2, "shop, item", 2, 4),
                ("a", "y", 2, "shop, item", 1, None),
                ("a", None, 1, "shop", 3, 4),
                ("b", "x", 2, "shop, item", 1, 10),
                ("b", None, 1, "shop", 1, 10),
                (None, "z", 2, "shop, item", 1, 6),
                (None, None, 1, "shop", 1, 6),
                (None, "x", 1, "item", 3, 14),
                (None, "y", 1, "item", 1, None),
                (None, "z", 1, "item", 1, 6),
                (None, None, 0, "", 5, 20),
            ],
        ),
        (
            "unique_values",
            {"fields": "shop"},
            "shop, count",
            [("a", 3), ("b", 1), (None, 1)],
        ),
        (
            "frequency_table",
            {"field": "item"},
            "item, count, percent, cumulative_percent",
            [("x", 3, 60, 60), ("y", 1, 20, 80), ("z", 1, 20, 100)],
        ),
        (
            "cross_table",
            {"row_field": "shop", "column_field": "item"},
            "shop, x, y, z, total",
            [("a", 2, 1, 0, 3), ("b", 1, 0, 0, 1), (None, 0, 0, 1, 1)],
        ),
        (
            "cross_table",
            {
                "row_field": "item",
                "column_field": "shop",
                "statistic": "sum",
                "value_field": "n",
                "total": False,
            },
            'item, a::integer, b::integer, "(empty)"::integer',
            [("x", 4, 10, None), ("y", None, None, None), ("z", None, None, 6)],
        ),
        (
            "percentiles",
            {"field": "n", "percentiles": "0, 50, 97.5"},
            "count, p0, p50, p97_5",
            [(4, 1, 4.5, pytest.approx(9.7))],
        ),
        (
            "most_common_value",
            {"field": "item", "group_fields": "shop"},
            "shop, item, count, values",
            [("a", "x", 2, 3), ("b", "x", 1, 1), (None, "z", 1, 1)],
        ),
        (
            "most_common_value",
            {"field": "n"},
            "n, count, values",
            [(1, 1, 4)],
        ),
        (
            "histogram_table",
            {"field": "n", "bins": 3},
            "from_value, to_value, count, percent",
            [(1, 4, 2, 50), (4, 7, 1, 25), (7, 10, 1, 25)],
        ),
        (
            "histogram_table",
            {"field": "n", "bin_width": 5},
            "from_value, to_value, count",
            [(0, 5, 2), (5, 10, 1), (10, 15, 1)],
        ),
        (
            "weighted_average",
            {"field": "n", "weight_field": "w"},
            "weighted_average, weight_sum, rows_used",
            [(2.5, 4, 3)],
        ),
        (
            "weighted_average",
            {"field": "n", "weight_field": "w", "group_fields": "shop"},
            "weighted_average, rows_used",
            [(2.5, 2), (None, 0), (None, 1)],
        ),
        (
            "top_n_per_group",
            {"field": "n", "group_fields": "shop"},
            "fid, n",
            [(2, 3), (4, 10), (5, 6)],
        ),
        (
            "top_n_per_group",
            {"field": "n", "count": 2, "highest_first": False},
            "fid",
            [(1,), (2,)],
        ),
        (
            "concatenate_per_group",
            {"field": "item", "group_fields": "shop", "separator": "+"},
            "shop, joined, rows",
            [("a", "x+y", 3), ("b", "x", 1), (None, "z", 1)],
        ),
        (
            "concatenate_per_group",
            {"field": "n", "different_only": False},
            "joined",
            [("1, 3, 10, 6",)],
        ),
        (
            "summary_by_time_period",
            {"date_field": "d", "fields": "n", "statistics": "sum"},
            "period::text, rows, n_sum::integer",
            [("2026-01-01", 3, 14), ("2026-03-01", 1, None)],
        ),
        (
            "summary_by_time_period",
            {"date_field": "d", "period": "week", "group_fields": "shop"},
            "period::text, shop, rows",
            [
                ("2026-01-05", "a", 1),
                ("2026-01-19", "a", 1),
                ("2026-01-26", "b", 1),
                ("2026-02-23", "a", 1),
            ],
        ),
    ],
)
def test_summaries(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    columns: str,
    expected: list[tuple[Any, ...]],
) -> None:
    result = tools[tool](make_table(workspace, SALES), context=context, **settings)
    assert not isinstance(result, Vector)
    assert read_rows(workspace, result, columns) == expected


def test_histogram_of_one_value(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, "SELECT 4 AS v FROM generate_series(1, 3)")
    result = tools.histogram_table(table, field="v", context=context)
    assert read_rows(workspace, result, "from_value, to_value, count") == [(4, 4, 3)]


def test_empty_table(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, SALES + " WHERE false")
    result = tools.group_and_summarize(
        table, fields="n", statistics="sum, mean", context=context
    )
    assert read_rows(workspace, result, "rows, n_sum, n_mean") == [(0, None, None)]
    result = tools.group_and_summarize(table, group_fields="shop", context=context)
    assert read_rows(workspace, result, "shop") == []
    with pytest.raises(ToolError, match="no values"):
        tools.histogram_table(table, field="n", context=context)


def test_field_statistics(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, SALES)
    report = tools.field_statistics(table, field="n", context=context)
    assert report.values["Rows"] == 5
    assert report.values["Empty"] == 1
    assert report.values["Minimum"] == 1
    assert report.values["Mean"] == 5
    assert report.values["First quartile"] == 2.5
    assert report.values["Standard deviation"] == pytest.approx(3.915780041)
    report = tools.field_statistics(table, field="d", context=context)
    assert report.values["Maximum"] == "2026-03-01"
    report = tools.field_statistics(table, field="item", context=context)
    assert report.tables[0].rows == [["x", 3], ["y", 1], ["z", 1]]
    assert report.values["Longest text"] == 1


def test_statistics_of_all_fields(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace, "SELECT 1.5 AS a, true AS b, '{}'::json AS c, 'x'::text AS d"
    )
    report = tools.statistics_of_all_fields(table, context=context)
    assert report.values == {"Rows": 1, "Fields": 4}
    assert report.tables[0].rows == [
        ["a", "numeric", 0, 1, 1.5, 1.5, 1.5, 1.5, None],
        ["b", "boolean", 0, 1, None, None, None, None, None],
        ["c", "json", 0, 1, "{}", "{}", None, None, None],
        ["d", "text", 0, 1, "x", "x", None, None, None],
    ]


def test_too_many_columns(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, "SELECT i AS v FROM generate_series(1, 201) AS s(i)")
    with pytest.raises(ToolError, match="more than 200"):
        tools.cross_table(table, row_field="v", column_field="v", context=context)


def test_top_rows_of_a_layer(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)", "POINT(3 3)")
    result = tools.top_n_per_group(layer, field="value", context=context)
    assert isinstance(result, Vector)
    assert read_rows(workspace, result, "fid, name") == [(3, "f3")]


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        (
            "group_and_summarize",
            {"fields": "n", "statistics": "average"},
            "Unknown statistic",
        ),
        ("group_and_summarize", {"fields": "item", "statistics": "sum"}, "plain num"),
        ("group_and_summarize", {"fields": "d", "statistics": "sum"}, "numbers"),
        ("percentiles", {"field": "n", "percentiles": "101"}, "0 to 100"),
        ("histogram_table", {"field": "n", "bin_width": -1}, "more than 0"),
        (
            "cross_table",
            {"row_field": "shop", "column_field": "item", "statistic": "sum"},
            "Choose a value field",
        ),
    ],
)
def test_errors(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_table(workspace, SALES), context=context, **settings)


def test_only_selected_rows_are_used(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)", "POINT(3 3)")
    selected = dataclasses.replace(layer, fids=(2, 3))
    result = tools.group_and_summarize(
        selected, fields="value", statistics="sum", context=context
    )
    assert read_rows(workspace, result, "rows, value_sum") == [(2, 5)]
    result = tools.percent_of_total(selected, field="value", context=context)
    assert read_rows(workspace, result, "fid, percent") == [(2, 40), (3, 60)]
    result = tools.join_by_field(
        selected,
        dataclasses.replace(layer, fids=(3,)),
        field="value",
        other_field="value",
        context=context,
    )
    assert read_rows(workspace, result, "fid, name_2") == [(2, None), (3, "f3")]
