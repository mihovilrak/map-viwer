"""Integration: tests that compare two fields or groups of rows."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from mapviewer import Report, RunContext, Table, ToolError, library, tools
from mapviewer.library import table_group_tests
from mapviewer.postgis import Workspace
from psycopg import sql

pytestmark = pytest.mark.integration
library.load()

SIGNIFICANT = "Statistically significant"


def pairs(
    ws: Workspace, first: Sequence[float | None], second: Sequence[float | None]
) -> Table:
    """Return a table with the fields ``a`` and ``b``."""
    return ws.create_table(
        sql.SQL("SELECT * FROM unnest({}::float8[], {}::float8[]) AS s(a, b)").format(
            *(
                sql.Literal([None if v is None else float(v) for v in values])
                for values in (first, second)
            )
        ),
        name="t",
    )


def groups(ws: Workspace, **values: Sequence[float | None]) -> Table:
    """Return a table with the fields ``g`` and ``v``."""
    rows = [(name, v) for name, items in values.items() for v in items]
    return ws.create_table(
        sql.SQL("SELECT * FROM unnest({}::text[], {}::float8[]) AS s(g, v)").format(
            sql.Literal([name for name, _ in rows]),
            sql.Literal([None if v is None else float(v) for _, v in rows]),
        ),
        name="t",
    )


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


# --- paired


def test_paired_t_test(workspace: Workspace, context: RunContext) -> None:
    """Sleep gained with two drugs (Student, 1908): t = 4.0621, p = 0.002833."""
    first = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0, None, 5]
    second = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4, 1, None]
    report = tools.paired_t_test(
        pairs(workspace, first, second), field="a", other_field="b", context=context
    )
    values = report.values
    assert values["Average difference"] == pytest.approx(1.58)
    assert values["T"] == pytest.approx(4.0621, abs=1e-4)
    assert values["P-value"] == pytest.approx(0.002833, abs=1e-6)
    assert values["95% confidence interval"] == "0.700114 to 2.45989"
    assert values["Degrees of freedom"] == 9
    assert values["Rows with a higher second value"] == 9
    assert values["Rows with a lower second value"] == 0
    assert values[SIGNIFICANT].startswith("Yes")
    assert "2 rows without both values" in log(context)
    back = tools.paired_t_test(
        pairs(workspace, first, second), field="b", other_field="a", context=context
    )
    assert back.values["T"] == pytest.approx(-values["T"])
    assert back.values["P-value"] == pytest.approx(values["P-value"])


# --- Mann-Whitney


def ranks_by_hand(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Return U and the exact p-value, by trying every division into two groups."""
    u = sum((x > y) + (x == y) / 2 for x in a for y in b)
    both = [*a, *b]
    middle = len(a) * len(b) / 2
    extreme = total = 0
    for chosen in itertools.combinations(range(len(both)), len(a)):
        rest = set(range(len(both))) - set(chosen)
        other = sum(both[i] > both[j] for i in chosen for j in rest)
        total += 1
        extreme += abs(other - middle) >= abs(u - middle)
    return u, extreme / total


def test_mann_whitney(workspace: Workspace, context: RunContext) -> None:
    a, b = [1.1, 2.5, 3.7, 9.9], [2.6, 4.4, 5.0, 7.7, 100]
    report = tools.mann_whitney_test(
        groups(workspace, b=b, a=[*a, None]),
        field="v",
        group_field="g",
        context=context,
    )
    u, p = ranks_by_hand(a, b)
    assert report.values["U"] == u == 5
    assert report.values["P-value"] == pytest.approx(p)
    chance = "Chance that a value of a is higher than one of b"
    assert report.values[chance] == pytest.approx(5 / 20)
    assert report.values["Difference of the medians"] == pytest.approx(3.1 - 5)
    assert report.values["Rows used"] == 9
    assert report.tables[0].rows[0] == ["a", 4, 3.1, 2.15, 5.25, pytest.approx(4.3)]


def test_mann_whitney_with_equal_values(
    workspace: Workspace, context: RunContext
) -> None:
    """The normal approximation with corrections for ties and continuity."""
    a, b = [1, 2, 2, 3, 3, 3], [2, 3, 4, 4, 5, 5, 5]
    report = tools.mann_whitney_test(
        groups(workspace, a=a, b=b), field="v", group_field="g", context=context
    )
    u = sum((x > y) + (x == y) / 2 for x in a for y in b)
    n = len(a) + len(b)
    ties = sum(t**3 - t for t in np.unique([*a, *b], return_counts=True)[1])
    spread = math.sqrt(len(a) * len(b) / 12 * (n + 1 - ties / (n * (n - 1))))
    z = (abs(u - len(a) * len(b) / 2) - 0.5) / spread
    assert report.values["U"] == u
    assert report.values["P-value"] == pytest.approx(math.erfc(z / math.sqrt(2)))


# --- Kruskal-Wallis


def test_kruskal_wallis(workspace: Workspace, context: RunContext) -> None:
    """By hand: ranks 1, 2, 3, 5 and 4, 6, 7 and 8, 9; H = 12/90 * sum(R²/n) - 30."""
    table = groups(workspace, a=[1, 2, 3, 5], b=[4, 6, 7], c=[8, 9, None])
    report = tools.kruskal_wallis_test(
        table, field="v", group_field="g", context=context
    )
    h = 12 / 90 * (11**2 / 4 + 17**2 / 3 + 17**2 / 2) - 30
    assert report.values["H"] == pytest.approx(h)
    # With two degrees of freedom, the chi-square distribution is exp(-h / 2).
    assert report.values["P-value"] == pytest.approx(math.exp(-h / 2))
    assert report.values["Degrees of freedom"] == 2
    assert [row[:3] for row in report.tables[0].rows] == [
        *(["a", 4, 2.5], ["b", 3, 6], ["c", 2, 8.5]),
    ]
    assert "3 of 3 groups have fewer than 5 rows" in log(context)


def test_two_groups_are_like_mann_whitney(
    workspace: Workspace, context: RunContext
) -> None:
    """H is the square of z without the correction for continuity."""
    a, b = [1, 3, 5, 7, 9, 11], [2, 8, 10, 12, 14]
    report = tools.kruskal_wallis_test(
        groups(workspace, a=a, b=b), field="v", group_field="g", context=context
    )
    u = sum(x > y for x in a for y in b)
    z = (u - 15) / math.sqrt(30 * 12 / 12)
    assert report.values["H"] == pytest.approx(z * z)


# --- Kolmogorov-Smirnov


def test_kolmogorov_smirnov(workspace: Workspace, context: RunContext) -> None:
    """The largest distance of the steps, and an exact p-value by counting paths."""
    a, b = [1.0, 2.0, 3.0, 4.0], [3.5, 5.0, 6.0]
    report = tools.kolmogorov_smirnov_test(
        groups(workspace, a=a, b=b), field="v", group_field="g", context=context
    )
    assert report.values["Largest distance (0 to 1)"] == pytest.approx(0.75)
    assert report.values["At the value"] == 3
    extreme = total = 0
    for chosen in itertools.combinations(range(7), 4):
        steps = np.cumsum([1 / 4 if i in chosen else -1 / 3 for i in range(7)])
        total += 1
        extreme += bool(np.abs(steps).max() >= 0.75 - 1e-9)
    assert report.values["P-value"] == pytest.approx(extreme / total)
    [chart] = report.charts
    assert chart.x == [1, 2, 3, 3.5, 4, 5, 6]
    assert chart.series["a"] == [0.25, 0.5, 0.75, 0.75, 1, 1, 1]
    assert chart.series["b"] == pytest.approx([0, 0, 0, 1 / 3, 1 / 3, 2 / 3, 1])


def test_same_average_and_another_spread(
    workspace: Workspace, context: RunContext
) -> None:
    """What the test finds, and the Mann-Whitney test does not."""
    near = np.linspace(-1, 1, 60).tolist()
    table = groups(workspace, near=near, wide=[10 * v for v in near])
    settings: dict[str, Any] = {"field": "v", "group_field": "g", "context": context}
    assert tools.kolmogorov_smirnov_test(table, **settings).values["P-value"] < 0.001
    assert tools.mann_whitney_test(table, **settings).values["P-value"] > 0.9


def test_charts_of_many_values(workspace: Workspace, context: RunContext) -> None:
    table = groups(workspace, a=range(400), b=range(100, 500))
    report = tools.kolmogorov_smirnov_test(
        table, field="v", group_field="g", context=context
    )
    assert report.values["Largest distance (0 to 1)"] == pytest.approx(0.25)
    assert len(report.charts[0].x) == 200


# --- all of them


@pytest.mark.parametrize(
    ("tool", "values", "message"),
    [
        ("mann_whitney_test", {"a": [1, 2]}, "exactly two values, but has 1"),
        ("mann_whitney_test", {"a": [1], "b": [2], "c": [3]}, "but has 3"),
        ("mann_whitney_test", {"a": [2, 2], "b": [2]}, "All values are the same"),
        ("mann_whitney_test", {"a": [None], "b": [None]}, "but has 0"),
        ("kolmogorov_smirnov_test", {"a": [1, 2], "b": [None]}, "but has 1"),
        ("kruskal_wallis_test", {"a": [1, 2]}, "At least two groups"),
        ("kruskal_wallis_test", {"a": [2], "b": [2]}, "All values are the same"),
        ("kruskal_wallis_test", {"a": [2], "b": [1e200]}, "too large to calculate"),
    ],
)
def test_data_that_does_not_fit(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    values: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](
            groups(workspace, **values), field="v", group_field="g", context=context
        )


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        ([1, 2], [None, 3], "At least two rows with both"),
        ([1, 2, 3], [2, 3, 4], "difference is the same in all rows"),
        ([1, 2], [1, 2], "difference is the same in all rows"),
        ([1, 1e200], [1, 2], "too large to calculate"),
        ([], [], "At least two rows"),
    ],
)
def test_pairs_that_do_not_fit(
    workspace: Workspace,
    context: RunContext,
    first: list[Any],
    second: list[Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.paired_t_test(
            pairs(workspace, first, second), field="a", other_field="b", context=context
        )


def test_wrong_fields(workspace: Workspace, context: RunContext) -> None:
    table = groups(workspace, a=[1], b=[2])
    with pytest.raises(ToolError, match="two different fields"):
        tools.paired_t_test(table, field="v", other_field="v", context=context)
    with pytest.raises(ToolError, match="does not hold plain numbers"):
        tools.kruskal_wallis_test(table, field="g", group_field="v", context=context)
    with pytest.raises(ToolError, match='no field "x"'):
        tools.mann_whitney_test(table, field="v", group_field="x", context=context)


def test_too_many_values(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(table_group_tests, "MAX_VALUES", 2)
    with pytest.raises(ToolError, match="more than 2 values"):
        tools.kruskal_wallis_test(
            groups(workspace, a=[1, 2], b=[3]),
            field="v",
            group_field="g",
            context=context,
        )
    many = {f"g{i}": [i] for i in range(1001)}
    monkeypatch.undo()
    with pytest.raises(ToolError, match="more than 1000 different"):
        tools.kruskal_wallis_test(
            groups(workspace, **many), field="v", group_field="g", context=context
        )


def test_reports_are_json(workspace: Workspace, context: RunContext) -> None:
    table = groups(workspace, a=[1, 2, 4], b=[3, 5, 9])
    report: Report = tools.kolmogorov_smirnov_test(
        table, field="v", group_field="g", context=context
    )
    assert all(type(v) in (float, int, str) for v in report.values.values())
