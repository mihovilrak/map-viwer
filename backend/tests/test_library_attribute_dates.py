"""Integration: tools for dates and times."""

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


@pytest.mark.parametrize(
    ("format_", "with_time", "values", "expected"),
    [
        (
            "DD.MM.YYYY",
            False,
            [
                "5.3.2026",
                "05. 03. 2026.",
                "29.2.2025",
                "5.3.26",
                "x",
                "05.03.2026 10:00",
            ],
            ["2026-03-05", "2026-03-05", None, None, None, "2026-03-05"],
        ),
        ("MM/DD/YYYY", False, ["05/03/2026", "13/01/2026"], ["2026-05-03", None]),
        (
            "DD/MM/YYYY",
            False,
            ["05/03/2026", "13/01/2026"],
            ["2026-03-05", "2026-01-13"],
        ),
        ("YYYYMMDD", False, ["20260531", "20261301"], ["2026-05-31", None]),
        (
            "YYYY-MM-DD",
            True,
            ["2026-05-31T14:30:15.5", "2026-05-31", "2026-05-31 25:00"],
            ["2026-05-31 14:30:15.5", "2026-05-31 00:00:00", None],
        ),
    ],
)
def test_text_to_date(
    workspace: Workspace,
    context: RunContext,
    format_: str,
    with_time: bool,
    values: list[str],
    expected: list[str | None],
) -> None:
    cells = ", ".join(f"('{v}')" for v in values)
    table = make_table(workspace, f"SELECT * FROM (VALUES {cells}, ('')) AS s(d)")  # noqa: S608
    result = tools.text_to_date(
        table, field="d", format=format_, with_time=with_time, context=context
    )
    assert workspace.column(result, "d").kind == ("datetime" if with_time else "date")
    found = [v for (v,) in read_rows(workspace, result, "d::text")]
    assert found == [*expected, None]
    bad = expected.count(None)
    assert (f"{bad} value" in messages(context)) == bool(bad)


def test_text_to_date_reads_numbers(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, "SELECT 20260531 AS d")
    result = tools.text_to_date(
        table, field="d", format="YYYYMMDD", new_field="day", context=context
    )
    assert read_rows(workspace, result, "d, day::text") == [(20260531, "2026-05-31")]


TIMES = """
    SELECT a::date AS a, b::timestamp AS b, c, n FROM (VALUES
        ('2026-01-31', '2026-03-01 18:30:15', '8:05', 1),
        ('2024-12-30', '2020-02-29 00:00:00', '25:00', -2),
        (NULL, NULL, NULL, NULL)
    ) AS s(a, b, c, n)
"""


@pytest.mark.parametrize(
    ("tool", "settings", "columns", "expected"),
    [
        (
            "date_to_text",
            {"field": "a", "format": "31 May 2026"},
            "a",
            ["31 January 2026", "30 December 2024"],
        ),
        (
            "date_to_text",
            {"field": "b", "format": "DD.MM.YYYY HH:MM", "new_field": "x"},
            "x",
            ["01.03.2026 18:30", "29.02.2020 00:00"],
        ),
        (
            "extract_date_parts",
            {"field": "a", "parts": "year, week year, week, weekday, Quarter, hour"},
            "concat_ws(',', a_year, a_week_year, a_week, a_weekday, a_quarter, a_hour)",
            ["2026,2026,5,6,1,0", "2024,2025,1,1,4,0"],
        ),
        (
            "truncate_dates",
            {"field": "b", "to": "month"},
            "b::text",
            ["2026-03-01", "2020-02-01"],
        ),
        (
            "truncate_dates",
            {"field": "b", "to": "hour"},
            "b::text",
            ["2026-03-01 18:00:00", "2020-02-29 00:00:00"],
        ),
        (
            "truncate_dates",
            {"field": "a", "to": "week"},
            "a::text",
            ["2026-01-26", "2024-12-30"],
        ),
        (
            "date_difference",
            {"start_field": "a", "end_field": "b", "unit": "hours"},
            "round(difference::numeric, 4)::text",
            ["714.5042", "-42384.0000"],
        ),
        (
            "date_difference",
            {"start_field": "a", "end_field": "b", "unit": "months"},
            "difference",
            [1, -58],
        ),
        (
            "date_difference",
            {"start_field": "a", "end_field": "b", "unit": "years"},
            "difference",
            [0, -4],
        ),
        (
            "add_time_to_dates",
            {"field": "a", "unit": "months"},
            "a::text",
            ["2026-02-28", "2025-01-30"],
        ),
        (
            "add_time_to_dates",
            {"field": "a", "unit": "hours", "amount": -1},
            "a::text",
            ["2026-01-30 23:00:00", "2024-12-29 23:00:00"],
        ),
        (
            "add_time_to_dates",
            {"field": "b", "unit": "days", "amount_field": "n", "new_field": "x"},
            "x::text",
            ["2026-03-02 18:30:15", "2020-02-27 00:00:00"],
        ),
        (
            "combine_date_and_time",
            {"date_field": "a", "time_field": "c"},
            "date_time::text",
            ["2026-01-31 08:05:00", None],
        ),
        (
            "time_bins",
            {"field": "b", "size": 15},
            "time_bin::text",
            ["2026-03-01 18:30:00", "2020-02-29 00:00:00"],
        ),
        (
            "time_bins",
            {"field": "a", "size": 7, "unit": "days"},
            "time_bin::text",
            ["2026-01-26", "2024-12-30"],
        ),
        (
            "convert_time_zone",
            {"field": "b", "to_zone": "europe/zagreb"},
            "b::text",
            ["2026-03-01 19:30:15", "2020-02-29 01:00:00"],
        ),
    ],
)
def test_values(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    columns: str,
    expected: list[Any],
) -> None:
    result = tools[tool](make_table(workspace, TIMES), context=context, **settings)
    found = [v for (v,) in read_rows(workspace, result, columns)]
    assert found[:2] == expected
    assert found[2] in (None, "")


def test_time_zone_in_summer(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT '2026-07-01 12:00+00'::timestamptz AS a, '2026-07-01 12:00'::timestamp"
        " AS b",
    )
    result = tools.convert_time_zone(table, field="a", context=context)
    result = tools.convert_time_zone(
        result,
        field="b",
        from_zone="America/New_York",
        to_zone="UTC",
        context=context,
    )
    assert read_rows(workspace, result, "a::text, b::text") == [
        ("2026-07-01 14:00:00", "2026-07-01 16:00:00")
    ]


def test_fill_missing_dates(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        """
        SELECT g, d::date AS d, v FROM (VALUES
            ('a', '2026-01-04', 4), ('a', '2026-01-01', 1), ('a', '2026-01-02', 2),
            (NULL, '2026-01-01', 5), (NULL, '2026-01-03', 6), ('b', NULL, 7)
        ) AS s(g, d, v)
        """,
    )
    result = tools.fill_missing_dates(
        table, field="d", group_field="g", context=context
    )
    assert read_rows(workspace, result, "g, d::text, v") == [
        ("a", "2026-01-01", 1),
        ("a", "2026-01-02", 2),
        ("a", "2026-01-03", None),
        ("a", "2026-01-04", 4),
        ("b", None, 7),
        (None, "2026-01-01", 5),
        (None, "2026-01-02", None),
        (None, "2026-01-03", 6),
    ]
    result = tools.fill_missing_dates(table, field="d", step="month", context=context)
    assert len(read_rows(workspace, result, "fid")) == 6


def test_too_many_dates(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT d::date AS d FROM (VALUES ('0001-01-01'), ('9999-01-01')) AS s(d)",
    )
    with pytest.raises(ToolError, match="periods"):
        tools.fill_missing_dates(table, field="d", step="hour", context=context)


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("date_to_text", {"field": "c"}, "Text to date"),
        ("extract_date_parts", {"field": "a", "parts": "moon"}, "Unknown part"),
        ("convert_time_zone", {"field": "b", "to_zone": "Mars"}, "Unknown time zone"),
        ("convert_time_zone", {"field": "a"}, "with times"),
        ("combine_date_and_time", {"date_field": "a", "time_field": "n"}, "times"),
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
        tools[tool](make_table(workspace, TIMES), context=context, **settings)


def test_layer(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 2)", "POINT(3 4)")
    layer = tools.field_calculator(
        layer, field_name="name", expression="'1.2.2026'", context=context
    )
    result = tools.text_to_date(layer, field="name", context=context)
    assert isinstance(result, Vector)
    assert read_rows(workspace, result, "fid, name::text") == [
        (1, "2026-02-01"),
        (2, "2026-02-01"),
    ]


def test_groups_can_be_lists(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES (date '2026-01-01', ARRAY['a']),"
        " ('2026-01-03', ARRAY['a']), ('2026-01-05', ARRAY['b', 'c'])) AS s(d, g)",
    )
    result = tools.fill_missing_dates(
        table, field="d", group_field="g", context=context
    )
    assert read_rows(workspace, result, "d::text, g") == [
        ("2026-01-01", ["a"]),
        ("2026-01-02", ["a"]),
        ("2026-01-03", ["a"]),
        ("2026-01-05", ["b", "c"]),
    ]


def test_dates_out_of_range_are_left_empty(
    workspace: Workspace, context: RunContext
) -> None:
    """Other programs, and the attribute table, cannot read them."""
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES (timestamp '9999-12-31 23:30'), ('2026-01-01'),"
        " (NULL)) AS s(t)",
    )
    result = tools.add_time_to_dates(table, field="t", unit="hours", context=context)
    assert read_rows(workspace, result, "t::text") == [
        (None,),
        ("2026-01-01 01:00:00",),
        (None,),
    ]
    assert "1 value in" in messages(context)
    result = tools.convert_time_zone(table, field="t", context=context)
    assert read_rows(workspace, result, "t::text")[:2] == [
        (None,),
        ("2026-01-01 01:00:00",),
    ]
    with pytest.raises(ToolError, match="years 1 to 9999"):
        tools.add_time_to_dates(table, field="t", amount=10**12, context=context)
