"""Integration: statistical tests and correlations."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def make_table(ws: Workspace, query: str, name: str = "table") -> Table:
    """Create a plain table from a query."""
    return ws.create_table(sql.SQL(cast(Any, query.replace("%", "%%"))), name=name)


def messages(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


PAIRS = """
    SELECT * FROM (VALUES (1, 2.0, 'a'), (2, 4.1, 'a'), (3, 6.2, 'a'), (4, 7.8, 'b'),
        (5, 10.1, 'b'), (6, NULL, 'b'), (6, 11.9, 'b')) AS s(x, y, g)
"""


def test_linear_regression(workspace: Workspace, context: RunContext) -> None:
    report = tools.linear_regression(
        make_table(workspace, PAIRS), x_field="x", y_field="y", context=context
    )
    x = np.arange(1, 7)
    y = np.array([2.0, 4.1, 6.2, 7.8, 10.1, 11.9])
    slope, intercept = np.polyfit(x, y, 1)
    rest = ((y - slope * x - intercept) ** 2).sum()
    error = math.sqrt(rest / 4 / ((x - x.mean()) ** 2).sum())
    values = report.values
    assert values["Slope"] == pytest.approx(slope)
    assert values["Intercept"] == pytest.approx(intercept)
    assert values["R squared"] == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)
    assert values["Standard error of the slope"] == pytest.approx(error)
    # Student's t with 4 degrees of freedom has a simple formula.
    t = slope / error
    s = t / math.sqrt(4 + t * t)
    assert values["P-value"] == pytest.approx(1 - 1.5 * (s - s**3 / 3), rel=1e-3)
    assert values["Rows used"] == 6
    assert "1 rows" in messages(context)


def test_correlations(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT x, x * x AS square, -x AS minus, CASE WHEN x < 3 THEN 1 ELSE x END"
        " AS ties, 5 AS same FROM generate_series(1, 6) AS s(x)",
    )

    def value(tool: str, y: str, key: str = "Correlation") -> float:
        report = tools[tool](table, x_field="x", y_field=y, context=context)
        return report.values[key]

    x = np.arange(1, 7)
    assert value("pearson_correlation", "square") == pytest.approx(
        np.corrcoef(x, x**2)[0, 1]
    )
    assert value("pearson_correlation", "minus") == pytest.approx(-1)
    assert value("pearson_correlation", "minus", "P-value") == pytest.approx(0)
    assert value("spearman_correlation", "square") == pytest.approx(1)
    assert value("spearman_correlation", "ties") == pytest.approx(
        np.corrcoef(x, [1.5, 1.5, 3, 4, 5, 6])[0, 1]
    )
    for tool in ("pearson_correlation", "spearman_correlation"):
        with pytest.raises(ToolError, match="the same"):
            value(tool, "same")


def test_groups(workspace: Workspace, context: RunContext) -> None:
    """Checked by hand: means 2 and 5, variances 1 and 2.5."""
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES ('a', 1), ('a', 2), ('a', 3), ('b', 3), ('b', 4),"
        " ('b', 5), ('b', 6), ('b', 7), ('b', NULL), (NULL, 100)) AS s(g, v)",
    )
    settings = {"field": "v", "group_field": "g"}
    report = tools.t_test(table, context=context, **settings)
    spread = 1 / 3 + 0.5
    assert report.values["Difference of the averages"] == -3
    assert report.values["T"] == pytest.approx(-3 / math.sqrt(spread))
    assert report.values["Degrees of freedom"] == pytest.approx(
        spread**2 / ((1 / 3) ** 2 / 2 + 0.5**2 / 4)
    )
    assert 0.01 < report.values["P-value"] < 0.03
    assert report.tables[0].rows[0] == ["a", 3, 2, 1]
    report = tools.analysis_of_variance(table, context=context, **settings)
    assert report.values["F"] == pytest.approx(16.875 / (12 / 6))
    assert report.values["Degrees of freedom"] == "1, 6"
    assert report.values["Share of the variation between groups"] == pytest.approx(
        16.875 / 28.875
    )


def test_chi_square(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT a, b FROM (VALUES ('m', 'yes', 10), ('m', 'no', 20), ('f', 'yes', 20),"
        " ('f', 'no', 10)) AS s(a, b, n), generate_series(1, n)",
    )
    report = tools.chi_square_test(table, x_field="a", y_field="b", context=context)
    assert report.values["Chi-square"] == pytest.approx(20 / 3)
    assert report.values["Degrees of freedom"] == 1
    assert report.values["P-value"] == pytest.approx(math.erfc(math.sqrt(10 / 3)))
    assert report.tables[0].rows == [["f", 10, 20], ["m", 20, 10]]


def test_trends(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT '2026-01-01'::date + i AS d, 2 * i + CASE WHEN i = 5 THEN 100 ELSE 0"
        " END AS v FROM generate_series(1, 10) AS s(i)",
    )
    report = tools.theil_sen_slope(table, field="v", order_field="d", context=context)
    assert report.values["Slope per day"] == pytest.approx(2)
    report = tools.theil_sen_slope(table, field="v", context=context)
    assert report.values["Slope"] == pytest.approx(2)
    report = tools.mann_kendall_trend(
        table, field="v", order_field="d", context=context
    )
    # 45 pairs, 5 of them falling: S = 35, variance 10 * 9 * 25 / 18 = 125.
    assert report.values["Z"] == pytest.approx(34 / math.sqrt(125))
    assert report.values["Kendall's tau (-1 to 1)"] == pytest.approx(35 / 45)
    assert report.values["Trend"] == "Rising"


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("linear_regression", {"x_field": "x", "y_field": "g"}, "plain numbers"),
        ("t_test", {"field": "y", "group_field": "x"}, "exactly two"),
        ("chi_square_test", {"x_field": "one", "y_field": "g"}, "two different"),
        ("mann_kendall_trend", {"field": "y", "order_field": "one"}, "one value"),
        ("theil_sen_slope", {"field": "y", "order_field": "one"}, "same time"),
    ],
)
def test_errors(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    table = make_table(workspace, f"SELECT *, 1 AS one FROM ({PAIRS}) AS p")  # noqa: S608
    with pytest.raises(ToolError, match=message):
        tools[tool](table, context=context, **settings)
