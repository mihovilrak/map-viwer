"""Integration: tools that calculate with numbers and make classes."""

from __future__ import annotations

import itertools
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


def numbers_of(*values: float | str | None, type_: str = "double precision") -> str:
    """Return a query with a number field ``v``, and a group ``g`` (a, b, a, b...)."""
    cells = ", ".join(
        f"({'NULL' if v is None else repr(str(v))}::{type_}, '{'ab'[i % 2]}')"
        for i, v in enumerate(values)
    )
    return f"SELECT * FROM (VALUES {cells}) AS s(v, g)"  # noqa: S608


@pytest.mark.parametrize(
    ("tool", "settings", "values", "column", "expected"),
    [
        ("round_values", {}, [2.5, -2.5, 2.4, None], "v", [3, -3, 2, None]),
        ("round_values", {"decimals": 2}, [2.675, 1.0], "v", [2.68, 1]),
        ("round_values", {"decimals": -2}, [1250, 1249], "v", [1300, 1200]),
        ("round_values", {"direction": "up"}, [2.1, -2.5], "v", [3, -2]),
        (
            "round_values",
            {"multiple_of": 0.25, "direction": "down"},
            [0.3, 0.75],
            "v",
            [0.25, 0.75],
        ),
        ("rescale_values", {}, [10, 20, None, 30], "rescaled", [0, 0.5, None, 1]),
        (
            "rescale_values",
            {"new_minimum": 100, "new_maximum": 0, "group_field": "g"},
            [1, 5, 2, 7],
            "rescaled",
            [100, 100, 0, 0],
        ),
        ("rescale_values", {}, [5, 5], "rescaled", [None, None]),
        ("standardize_values", {}, [1, 2, 3], "z_score", [-1, 0, 1]),
        ("standardize_values", {}, [4, 4], "z_score", [None, None]),
        ("logarithm", {"base": "10"}, [1000, 0, -1], "logarithm", [3, None, None]),
        ("logarithm", {"base": "2"}, [8], "logarithm", [3]),
        ("clamp_values", {"minimum": 0}, [-5, 5, None], "v", [0, 5, None]),
        (
            "clamp_values",
            {"minimum": 0, "maximum": 1.5},
            [-5, 5, 1],
            "v",
            [0, 1.5, 1],
        ),
        ("percent_of_total", {}, [1, 3, None], "percent", [25, 75, None]),
        ("percent_of_total", {}, [1, -1], "percent", [None, None]),
        (
            "percent_of_total",
            {"group_field": "g"},
            [1, 5, 3, 5],
            "percent",
            [25, 50, 75, 50],
        ),
        ("rank_values", {}, [5, 9, 9, None, 7], "rank", [4, 1, 1, None, 3]),
        (
            "rank_values",
            {"equal_values": "same rank, no gap (1, 1, 2)", "highest_first": False},
            [5, 9, 9, None, 7],
            "rank",
            [1, 3, 3, None, 2],
        ),
        (
            "rank_values",
            {"equal_values": "different ranks (1, 2, 3)"},
            [9, 9, 1],
            "rank",
            [1, 2, 3],
        ),
        ("running_total", {}, [None, 1, 2, None, 3], "running_total", [0, 1, 3, 3, 6]),
        (
            "running_total",
            {"order_field": "v", "descending": True, "group_field": "g"},
            [1, 10, 2, 20],
            "running_total",
            [3, 30, 2, 20],
        ),
        (
            "running_total",
            {"order_field": "v"},
            [2, 2, 1],
            "running_total",
            [3, 5, 1],
        ),
        ("moving_average", {}, [1, 2, 6, None], "moving_average", [1.5, 3, 4, 6]),
        (
            "difference_from_previous_row",
            {},
            [1, 4, None, 5],
            "difference",
            [None, 3, None, None],
        ),
        (
            "percent_change",
            {},
            [200, 250, 0, 5],
            "percent_change",
            [None, 25, -100, None],
        ),
        (
            "percentile_rank",
            {},
            [10, 30, 20, None],
            "percentile_rank",
            [0, 1, 0.5, None],
        ),
        (
            "unit_conversion",
            {"to_unit": "kilometres"},
            [1500, None],
            "v",
            [1.5, None],
        ),
        (
            "unit_conversion",
            {"from_unit": "degrees Fahrenheit", "to_unit": "degrees Celsius"},
            [212, 32],
            "v",
            [100, 0],
        ),
        (
            "unit_conversion",
            {"from_unit": "kelvin", "to_unit": "degrees Fahrenheit"},
            [273.15],
            "v",
            [32],
        ),
        (
            "unit_conversion",
            {"from_unit": "acres", "to_unit": "hectares"},
            [1],
            "v",
            [0.40468564224],
        ),
        (
            "interpolate_missing_numbers",
            {},
            [None, 1, None, None, 4, None],
            "v",
            [None, 1, 2, 3, 4, None],
        ),
        (
            "equal_interval_classes",
            {"classes": 4},
            [0, 2.5, 9.9, 10, None],
            "class",
            [1, 2, 4, 4, None],
        ),
        ("equal_interval_classes", {}, [7, 7, None], "class", [1, 1, None]),
        (
            "quantile_classes",
            {"classes": 2},
            [4, 3, None, 2, 1],
            "class",
            [2, 2, None, 1, 1],
        ),
        ("quantile_classes", {"classes": 3}, [1, 1, 1, 9], "class", [1, 1, 1, 3]),
        (
            "natural_breaks",
            {"classes": 3},
            [1, 100, 2, 51, 101, 50, None],
            "class",
            [1, 3, 1, 2, 3, 2, None],
        ),
        ("natural_breaks", {"classes": 5}, [1, 2, 2], "class", [1, 2, 2]),
        (
            "standard_deviation_classes",
            {},
            [1, 2, 3, 4, 5],
            "class",
            [-2, -1, 1, 1, 2],
        ),
        ("standard_deviation_classes", {}, [3, 3], "class", [None, None]),
        (
            "custom_breaks",
            {"limits": "20, 10"},
            [5, 10, 19, 20, None],
            "class",
            [1, 2, 2, 3, None],
        ),
        (
            "custom_breaks",
            {
                "limits": "10; 20",
                "value_on_a_limit": "lower class",
                "labels": "low, mid, high",
            },
            [5, 10, 19, 20, 21, None],
            "class",
            ["low", "low", "mid", "mid", "high", None],
        ),
        (
            "reclassify_values",
            {"rules": "..10 = 1; 10..20 = 2; 30 = 3"},
            [5, 10, 20, 30, None],
            "v",
            [1, 2, 20, 3, None],
        ),
        (
            "reclassify_values",
            {"rules": "0..10 = low; 10.. = 'high'", "other_values": "leave empty"},
            [5, 10, -1, None],
            "v",
            ["low", "high", None, None],
        ),
        (
            "category_codes",
            {"field": "g"},
            [1, 1, 1],
            "code",
            [1, 2, 1],
        ),
    ],
)
def test_values(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    values: list[Any],
    column: str,
    expected: list[Any],
) -> None:
    table = make_table(workspace, numbers_of(*values))
    result = tools[tool](table, context=context, **{"field": "v", **settings})
    found = [v for (v,) in read_rows(workspace, result, column)]
    if any(isinstance(v, str) for v in expected):
        assert found == expected
    else:
        assert found == [None if v is None else pytest.approx(v) for v in expected]


def test_numbers_stored_as_text(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES ('1'), (' 3.5 '), ('x'), (''), (NULL), ('1e999'),"
        " ('NaN')) AS s(v)",
    )
    result = tools.running_total(table, field="v", context=context)
    assert read_rows(workspace, result, "running_total")[-1] == (4.5,)
    assert "3 values" in messages(context)
    with pytest.raises(ToolError, match="plain numbers"):
        tools.running_total(
            make_table(workspace, "SELECT 'a'::text AS v"), field="v", context=context
        )


def test_special_numbers_are_left_out(
    workspace: Workspace, context: RunContext
) -> None:
    table = make_table(workspace, numbers_of(0, 10, "NaN", "Infinity", 5))
    result = tools.rescale_values(table, field="v", context=context)
    assert [v for (v,) in read_rows(workspace, result, "rescaled")] == [
        0,
        1,
        None,
        None,
        0.5,
    ]


def test_types_are_kept(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, numbers_of(1234, 5678, type_="integer"))
    result = tools.round_values(table, field="v", decimals=-2, context=context)
    assert workspace.column(result, "v").type == "bigint"
    result = tools.clamp_values(table, field="v", maximum=2000, context=context)
    assert workspace.column(result, "v").type == "integer"
    table = make_table(workspace, numbers_of("1.255", type_="numeric(12, 3)"))
    result = tools.round_values(table, field="v", decimals=2, context=context)
    assert read_rows(workspace, result, "v::text") == [("1.26",)]


def test_row_statistics(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES (1, 2.0, '6'), (NULL, 4, NULL), (NULL, NULL, NULL))"
        " AS s(a, b, c)",
    )
    for statistic, expected in {
        "mean": [3, 4, None],
        "median": [2, 4, None],
        "range": [5, 0, None],
        "count": [3, 1, 0],
    }.items():
        result = tools.row_statistics(
            table, fields="a, b, c", statistic=statistic, context=context
        )
        found = [v for (v,) in read_rows(workspace, result, "row_statistic")]
        assert found == expected


def test_random_values(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, "SELECT 1 AS x FROM generate_series(1, 2000)")
    first, second, other = (
        read_rows(
            workspace,
            tools.random_values(
                table,
                minimum=1,
                maximum=6,
                whole_numbers=True,
                seed=seed,
                context=context,
            ),
            "random",
        )
        for seed in (1, 1, 2)
    )
    assert first == second != other
    counts = {v: first.count((v,)) for v in range(1, 7)}
    assert sum(counts.values()) == 2000
    assert min(counts.values()) > 250
    result = tools.random_values(table, minimum=-1, maximum=1, context=context)
    [(low, high, mean)] = read_rows(
        workspace,
        tools.group_and_summarize(
            result,
            fields="random",
            statistics="minimum, maximum, mean",
            context=context,
        ),
        "random_minimum, random_maximum, random_mean",
    )
    assert -1 <= low < -0.98
    assert 0.98 < high < 1
    assert abs(mean) < 0.06
    assert "Seed" in messages(context)


def test_interpolation_uses_dates_and_groups(
    workspace: Workspace, context: RunContext
) -> None:
    table = make_table(
        workspace,
        """
        SELECT g, d::date AS d, v::double precision AS v FROM (VALUES
            ('a', '2026-01-01', 0), ('a', '2026-01-11', 10), ('a', '2026-01-03', NULL),
            ('b', '2026-01-02', 5), ('b', '2026-01-04', NULL), ('b', '2026-01-05', 8),
            ('b', NULL, NULL)
        ) AS s(g, d, v)
        """,
    )
    result = tools.interpolate_missing_numbers(
        table, field="v", order_field="d", group_field="g", context=context
    )
    assert [v for (v,) in read_rows(workspace, result, "v")] == [
        0,
        10,
        pytest.approx(2),
        5,
        pytest.approx(7),
        8,
        None,
    ]
    assert "2 of 3" in messages(context)


def test_natural_breaks_of_a_large_table(
    workspace: Workspace, context: RunContext
) -> None:
    table = make_table(
        workspace,
        "SELECT (i % 3) * 1000 + i / 100.0 AS v FROM generate_series(1, 9000) AS s(i)",
    )
    result = tools.natural_breaks(table, field="v", classes=3, seed=1, context=context)
    assert set(read_rows(workspace, result, "floor(v / 1000)::integer, class")) == {
        (0, 1),
        (1, 2),
        (2, 3),
    }
    assert "sample" in messages(context)


def test_natural_limits_are_the_best(workspace: Workspace) -> None:
    from mapviewer.library.attribute_numbers import natural_limits

    values = [1.0, 2.0, 4.0, 7.0, 7.5, 8.0, 15.0, 16.0, 30.0]
    counts = [3, 1, 2, 1, 4, 1, 1, 2, 1]

    def error(limits: tuple[float, ...]) -> float:
        total = 0.0
        edges = [-1e9, *limits, 1e9]
        for low, high in itertools.pairwise(edges):
            part = [
                (v, n) for v, n in zip(values, counts, strict=True) if low <= v < high
            ]
            size = sum(n for _, n in part)
            mean = sum(v * n for v, n in part) / size
            total += sum(n * (v - mean) ** 2 for v, n in part)
        return total

    for classes in (2, 3, 4):
        best = min(itertools.combinations(values[1:], classes - 1), key=error)
        assert tuple(natural_limits(values, counts, classes)) == best


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("round_values", {"multiple_of": 0}, "more than 0"),
        ("clamp_values", {}, "Enter"),
        ("clamp_values", {"minimum": 2, "maximum": 1}, "larger"),
        ("unit_conversion", {"to_unit": "hectares"}, "cannot become"),
        ("custom_breaks", {"limits": "1, a"}, "not a number"),
        ("custom_breaks", {"limits": "1", "labels": "a"}, "2 classes"),
        ("reclassify_values", {"rules": "1"}, "old value"),
        ("reclassify_values", {"rules": "5..1 = 2"}, "empty"),
        ("reclassify_values", {"rules": "a = 2"}, "not a number"),
        ("rank_values", {"new_field": "v"}, "exists"),
        ("natural_breaks", {"field": "nope"}, "no field"),
    ],
)
def test_errors(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    table = make_table(workspace, numbers_of(1, 2))
    with pytest.raises(ToolError, match=message):
        tools[tool](table, context=context, **{"field": "v", **settings})


def test_layer_keeps_its_geometry(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 2)", "POINT(3 4)", "POINT(5 6)")
    result = tools.quantile_classes(layer, field="value", classes=3, context=context)
    assert isinstance(result, Vector)
    assert result.srid == 3765
    assert read_rows(workspace, result, "fid, class") == [(1, 1), (2, 2), (3, 3)]


def test_category_codes(workspace: Workspace, context: RunContext) -> None:
    """Numbers and dates count in their own order; an empty text is a category."""
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES (10, date '2024-02-29', 'b'), (9, '0044-03-15 BC', ''),"
        " (NULL, '2023-12-31', 'c'), (10, NULL, 'b'), (-1, '2024-02-29', NULL))"
        " AS s(n, d, t)",
    )
    for field, codes in (
        ("n", [3, 2, None, 3, 1]),
        ("d", [3, 1, 2, None, 3]),
        ("t", [2, 1, 3, 2, None]),
    ):
        result = tools.category_codes(table, field=field, context=context)
        assert [c for (c,) in read_rows(workspace, result, "code")] == codes
