"""Integration: how the values of a field are spread."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library import table_distributions, table_group_tests
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy import special

pytestmark = pytest.mark.integration
library.load()

SHAPIRO_1965 = [148, 154, 158, 160, 161, 162, 166, 170, 182, 195, 236]
"""Weights of eleven men, from the article about the test."""


def table_of(ws: Workspace, values: Sequence[float | None]) -> Table:
    """Return a table with the field ``v``."""
    return ws.create_table(
        sql.SQL("SELECT v FROM unnest({}::float8[]) AS s(v)").format(
            sql.Literal([None if v is None else float(v) for v in values])
        ),
        name="t",
    )


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


SAMPLE = np.random.default_rng(5).gamma(3, 2, 400).tolist()


# --- normality


def test_shapiro_wilk(workspace: Workspace, context: RunContext) -> None:
    """R gives W = 0.7888 and p = 0.006704 for this example."""
    report = tools.normality_test(
        table_of(workspace, [*SHAPIRO_1965, None]), field="v", context=context
    )
    values = report.values
    assert values["Test"] == "Shapiro-Wilk"
    assert values["Statistic"] == pytest.approx(0.7888, abs=1e-4)
    assert values["P-value"] == pytest.approx(0.006704, abs=2e-5)
    assert values["Different from normal"].startswith("Yes")
    assert values["Mean"] == pytest.approx(172)
    assert values["Rows used"] == 11
    x = np.array(SHAPIRO_1965) - 172.0
    assert values["Skewness"] == pytest.approx(np.mean(x**3) / np.mean(x**2) ** 1.5)
    assert values["Kurtosis"] == pytest.approx(np.mean(x**4) / np.mean(x**2) ** 2 - 3)
    [chart] = report.charts
    assert chart.series["v"] == SHAPIRO_1965
    # The value in the middle is expected at the mean.
    assert chart.x[5] == pytest.approx(172)
    assert chart.x[0] == pytest.approx(
        172 - values["Standard deviation"] * 1.5926, 1e-3
    )


def test_normality_of_many_values(workspace: Workspace, context: RunContext) -> None:
    """The quantiles of a normal distribution are as normal as can be."""
    places = (np.arange(6000) + 0.5) / 6000
    normal = tools.normality_test(
        table_of(workspace, special.ndtri(places).tolist()), field="v", context=context
    )
    assert normal.values["Test"] == "D'Agostino-Pearson"
    assert normal.values["P-value"] > 0.8
    assert len(normal.charts[0].x) == 200
    skewed = tools.normality_test(
        table_of(workspace, (-np.log(places)).tolist()), field="v", context=context
    )
    assert skewed.values["P-value"] == pytest.approx(0, abs=1e-9)
    assert skewed.values["Skewness"] == pytest.approx(2, abs=0.05)  # exponential


@pytest.mark.parametrize("factor", [1e-60, 1e60])
def test_units_do_not_matter(
    workspace: Workspace, context: RunContext, factor: float
) -> None:
    report = tools.normality_test(
        table_of(workspace, [v * factor for v in SHAPIRO_1965]),
        field="v",
        context=context,
    )
    assert report.values["Statistic"] == pytest.approx(0.7888, abs=1e-4)


# --- distributions


def fitted(
    ws: Workspace, context: RunContext, name: str, values: Sequence[float]
) -> dict[str, Any]:
    return tools.fit_distribution(
        table_of(ws, values), field="v", distribution=name, context=context
    ).values


@pytest.mark.parametrize("unit", [1, 1e6, 1e-6])
def test_most_likely_parameters(
    workspace: Workspace, context: RunContext, unit: float
) -> None:
    """Against the known solutions, or the equations that the best ones fulfil."""
    x = np.array(SAMPLE)
    values = (x * unit).tolist()
    logs = np.log(x)

    normal = fitted(workspace, context, "normal", values)
    assert normal["Mean"] == pytest.approx(x.mean() * unit)
    assert normal["Standard deviation"] == pytest.approx(x.std() * unit)
    spread = 2 * math.pi * (x.std() * unit) ** 2
    assert normal["AIC"] == pytest.approx(len(x) * (math.log(spread) + 1) + 4)
    places = special.ndtr((np.sort(x) - x.mean()) / x.std())
    ranks = np.arange(len(x)) / len(x)
    distance = max((places - ranks).max(), (ranks + 1 / len(x) - places).max())
    assert normal["Largest distance (0 to 1)"] == pytest.approx(distance)

    lognormal = fitted(workspace, context, "lognormal", values)
    assert lognormal["Mean of the logarithm"] == pytest.approx(
        logs.mean() + math.log(unit), abs=1e-6
    )
    assert lognormal["Standard deviation of the logarithm"] == pytest.approx(
        logs.std(), rel=1e-6
    )

    exponential = fitted(workspace, context, "exponential", values)
    assert exponential["Mean"] == pytest.approx(x.mean() * unit)
    assert exponential["Rate"] == pytest.approx(1 / (x.mean() * unit))

    uniform = fitted(workspace, context, "uniform", values)
    assert uniform["Lowest"] == pytest.approx(x.min() * unit)
    assert uniform["Highest"] == pytest.approx(x.max() * unit)

    gamma = fitted(workspace, context, "gamma", values)
    k = gamma["Shape"]
    assert gamma["Scale"] * k == pytest.approx(x.mean() * unit, rel=1e-6)
    assert math.log(k) - special.digamma(k) == pytest.approx(
        math.log(x.mean()) - logs.mean(), rel=1e-6
    )
    assert k == pytest.approx(3, abs=0.5)  # what the sample was drawn from

    weibull = fitted(workspace, context, "Weibull", values)
    k = weibull["Shape"]
    assert (x**k * logs).sum() / (x**k).sum() - 1 / k == pytest.approx(
        logs.mean(), rel=1e-4
    )
    assert weibull["Scale"] == pytest.approx((x**k).mean() ** (1 / k) * unit, rel=1e-4)

    gumbel = fitted(workspace, context, "Gumbel", values)
    scale = gumbel["Scale"] / unit
    weight = np.exp(-x / scale)
    assert x.mean() - (x * weight).sum() / weight.sum() == pytest.approx(
        scale, rel=1e-6
    )
    assert gumbel["Location (most frequent value)"] == pytest.approx(
        -scale * math.log(weight.mean()) * unit, rel=1e-6
    )


def test_the_best_distribution(workspace: Workspace, context: RunContext) -> None:
    report = tools.fit_distribution(
        table_of(workspace, SAMPLE), field="v", context=context
    )
    assert report.values["Distribution"] == "gamma"
    [table] = report.tables
    assert len(table.rows) == 7
    assert [row[1] for row in table.rows] == sorted(row[1] for row in table.rows)
    [chart] = report.charts
    assert sum(v or 0 for v in chart.series["Rows"]) == 400
    assert sum(v or 0 for v in chart.series["Expected"]) == pytest.approx(400, rel=0.03)


def test_negative_values(workspace: Workspace, context: RunContext) -> None:
    """Distributions for positive values are not tried, or refused if chosen."""
    values = [v - 5 for v in SAMPLE]
    report = tools.fit_distribution(
        table_of(workspace, values), field="v", context=context
    )
    assert {row[0] for row in report.tables[0].rows} == {"normal", "Gumbel", "uniform"}
    for name in ("lognormal", "gamma", "Weibull"):
        with pytest.raises(ToolError, match="all values must be positive"):
            fitted(workspace, context, name, [0, 1, 2, 3, 4])
    assert fitted(workspace, context, "exponential", [0, 1, 2, 3, 4])["Mean"] == 2
    with pytest.raises(ToolError, match="all values must be not negative"):
        fitted(workspace, context, "exponential", [-1, 1, 2, 3, 4])


# --- confidence


def test_interval_of_the_mean(workspace: Workspace, context: RunContext) -> None:
    """For many rows it is the mean and 1.96 standard errors on both sides."""
    values = np.array(SAMPLE)
    report = tools.confidence_interval(
        table_of(workspace, SAMPLE), field="v", seed=3, context=context
    )
    error = values.std() / math.sqrt(len(values))
    found = report.values
    assert found["Mean"] == pytest.approx(values.mean())
    assert found["Standard error"] == pytest.approx(error, rel=0.04)
    low, high = (found[f"95% interval, {end} limit"] for end in ("lower", "upper"))
    assert low == pytest.approx(values.mean() - 1.96 * error, abs=0.2 * error)
    assert high == pytest.approx(values.mean() + 1.96 * error, abs=0.2 * error)


@pytest.mark.parametrize(
    ("statistic", "estimate"),
    [
        ("median", np.median(SAMPLE)),
        ("standard deviation", np.std(SAMPLE, ddof=1)),
        ("mean", np.mean(SAMPLE)),
    ],
)
def test_levels(
    workspace: Workspace, context: RunContext, statistic: str, estimate: float
) -> None:
    """A higher level gives a wider range, and a seed the same one."""
    table = table_of(workspace, SAMPLE)

    def limits(**settings: Any) -> tuple[float, float]:
        found = tools.confidence_interval(
            table,
            **{"field": "v", "statistic": statistic, "repetitions": 2000, "seed": 1},
            **settings,
            context=context,
        ).values
        assert found[statistic.capitalize()] == pytest.approx(estimate)
        low, high = (v for k, v in found.items() if "interval" in k)
        return low, high

    usual, narrow, wide = limits(), limits(level=50), limits(level=99.9)
    assert wide[0] < usual[0] < narrow[0] < estimate < narrow[1] < usual[1] < wide[1]
    assert limits() == usual


def test_other_intervals(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Percentiles for many rows, equal values, and medians that cannot be corrected."""
    settings: dict[str, Any] = {"field": "v", "repetitions": 500, "context": context}
    monkeypatch.setattr(table_distributions, "_SHAPIRO", 100)
    plain = tools.confidence_interval(table_of(workspace, SAMPLE), seed=2, **settings)
    draws = np.random.default_rng(2).integers(0, 400, (500, 400))
    means = np.array(SAMPLE)[draws].mean(axis=1)
    assert plain.values["95% interval, lower limit"] == pytest.approx(
        np.percentile(means, 2.5), abs=0.05
    )
    same = tools.confidence_interval(table_of(workspace, [4, 4, 4]), **settings)
    assert set(same.values.values()) == {4, 0, 3}
    assert "All values are the same" in log(context)
    assert "Seed: " in log(context)
    odd = tools.confidence_interval(
        table_of(workspace, [1, 5, 5, 5, 5]), statistic="median", **settings
    )
    assert odd.values["95% interval, lower limit"] in (1, 5)


# --- wrong use


@pytest.mark.parametrize(
    ("tool", "values", "message"),
    [
        ("normality_test", [1, 2, None], "At least three values"),
        ("normality_test", [2, 2, 2], "All values are the same"),
        ("normality_test", [1, 2, 1e200], "too large to calculate"),
        ("fit_distribution", [1, 2, 3, 4], "At least five values"),
        ("fit_distribution", [3] * 5, "All values are the same"),
        ("fit_distribution", [], "At least five values"),
        ("confidence_interval", [1, 2], "At least three values"),
    ],
)
def test_data_that_does_not_fit(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    values: list[Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](table_of(workspace, values), field="v", context=context)


def test_limits(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(table_distributions, "_STEPS", 1000)
    with pytest.raises(ToolError, match="so many repetitions"):
        tools.confidence_interval(
            table_of(workspace, [1, 2, 3]), field="v", context=context
        )
    with pytest.raises(ToolError, match=r"at most 99\.9"):
        tools.confidence_interval(
            table_of(workspace, [1, 2, 3]), field="v", level=100, context=context
        )
    monkeypatch.setattr(table_group_tests, "MAX_VALUES", 2)
    with pytest.raises(ToolError, match="more than 2 values"):
        tools.normality_test(table_of(workspace, [1, 2, 3]), field="v", context=context)
