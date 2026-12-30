"""Table tools: tests that compare two fields or groups of rows."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from psycopg import sql
from scipy import special, stats

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportChart, ReportTable, Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import REPORT, ROWS, Rows, check_size
from mapviewer.library.table_statistics import SIGNIFICANT, VALUE, t_probability
from mapviewer.tools import Param, tools

MAX_VALUES = 2_000_000
"""Most values that are sorted for a test."""

_TWO_GROUPS = Param("group_field", "field", help="Field with exactly two values")


def verdict(probability: float) -> str:
    """Say whether a result is significant, as all tests here do."""
    if probability < 0.05:
        return "Yes, at the 5% level"
    return "No, not at the 5% level"


def read_values(t: Rows, field: str) -> np.ndarray:
    """Return the values of a field, without the empty ones."""
    value = t.double(field)
    found = t.query(
        sql.SQL(
            "SELECT v FROM (SELECT t.fid, {} AS v FROM {} AS t) AS s"
            " WHERE v IS NOT NULL ORDER BY fid LIMIT {}"
        ).format(value, t.source, sql.Literal(MAX_VALUES + 1))
    )
    if len(found) > MAX_VALUES:
        raise ToolError(
            f'"{field}" has more than {MAX_VALUES:,} values; use "Sample rows" first'
        )
    values = np.array([v for (v,) in found], float)
    check_size([float(np.abs(values).max(initial=0))])
    return values


def read_groups(t: Rows, field: str, group_field: str) -> dict[str, np.ndarray]:
    """Return the values of each group, in the order of the names."""
    found = t.query(
        sql.SQL(
            "SELECT g, v FROM (SELECT t.fid, {} AS g, {} AS v FROM {} AS t) AS s"
            " WHERE g IS NOT NULL AND v IS NOT NULL ORDER BY fid LIMIT {}"
        ).format(
            t.text(group_field), t.double(field), t.source, sql.Literal(MAX_VALUES + 1)
        )
    )
    if len(found) > MAX_VALUES:
        raise ToolError(
            f'"{field}" has more than {MAX_VALUES:,} values; use "Sample rows" first'
        )
    groups: dict[str, list[float]] = {}
    for name, value in found:
        groups.setdefault(name, []).append(value)
        if len(groups) > 1000:
            raise ToolError(f'"{group_field}" has more than 1000 different values')
    result = {name: np.array(groups[name], float) for name in sorted(groups)}
    check_size(float(np.abs(v).max()) for v in result.values())
    return result


def _two(groups: dict[str, np.ndarray], group_field: str) -> list[np.ndarray]:
    if len(groups) != 2:
        raise ToolError(
            f'"{group_field}" must have exactly two values, but has {len(groups)}'
        )
    return list(groups.values())


def _table(groups: dict[str, np.ndarray]) -> ReportTable:
    """Return a table with the middle of each group."""
    rows = []
    for name, values in groups.items():
        low, middle, high = np.percentile(values, [25, 50, 75])
        rows.append(
            [name, len(values), *(float(v) for v in (middle, low, high, values.mean()))]
        )
    columns = ["Group", "Rows", "Median", "First quartile", "Third quartile", "Mean"]
    return ReportTable("Groups", columns, rows)


@tools.tool(
    "paired_t_test",
    "Paired t-test",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param("field", "field", help="Field with the first value of each row"),
        Param(
            "other_field", "field", help="Field with the second value, such as after"
        ),
    ],
)
def paired_t_test(
    context: RunContext, rows: Table, field: str, other_field: str
) -> Report:
    """Test whether values have changed, for rows that were measured twice.

    Each row has two values, such as noise before and after a new road. The test looks
    at the difference in each row, the second value minus the first, and so is not
    disturbed by differences between the rows. To compare two groups of different rows,
    use "T-test".

    The p-value is the probability of such an average difference if nothing changed. The
    differences should be roughly normal, or there should be more than about 30 rows.
    Rows without one of the values are left out.
    """
    if field == other_field:
        raise ToolError("Choose two different fields")
    t = Rows(context, rows)
    change = sql.SQL("({} - {})").format(t.double(other_field), t.double(field))
    check_size(
        value or 0
        for name in (field, other_field)
        for value in t.query(
            sql.SQL("SELECT min({v}), max({v}) FROM {rows} AS t").format(
                v=t.double(name), rows=t.source
            )
        )[0]
    )
    [(total, n, mean, spread, up, down)] = t.query(
        sql.SQL(
            "SELECT count(*), count({d}), avg({d}), stddev_samp({d}),"
            " count(*) FILTER (WHERE {d} > 0), count(*) FILTER (WHERE {d} < 0)"
            " FROM {rows} AS t"
        ).format(d=change, rows=t.source)
    )
    if total - n:
        context.log(f"{total - n} rows without both values are left out", "warning")
    if n < 2:
        raise ToolError("At least two rows with both values are needed")
    if not spread:
        raise ToolError("The difference is the same in all rows")
    error = spread / math.sqrt(n)
    ratio = mean / error
    p = t_probability(ratio, n - 1)
    reach = float(special.stdtrit(n - 1, 0.975)) * error
    return Report(
        values={
            "Average difference": mean,
            "95% confidence interval": f"{mean - reach:.6g} to {mean + reach:.6g}",
            "Standard deviation of the differences": spread,
            "T": ratio,
            "Degrees of freedom": n - 1,
            "P-value": p,
            SIGNIFICANT: verdict(p),
            "Rows with a higher second value": up,
            "Rows with a lower second value": down,
            "Rows used": n,
        }
    )


@tools.tool(
    "mann_whitney_test",
    "Mann-Whitney test",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[VALUE, _TWO_GROUPS],
)
def mann_whitney_test(
    context: RunContext, rows: Table, field: str, group_field: str
) -> Report:
    """Test whether the values of one group tend to be higher than those of another.

    It uses the order of the values and not their size. So they need not be normal, and
    a few extreme values do no harm. For averages use "T-test".

    - The p-value is the probability of such an order if both groups are alike. It is
      exact for small groups without equal values, and an approximation otherwise.
    - The chance of a higher value compares a random row of the first group with one of
      the second: 0.5 means that no group is higher.
    """
    groups = read_groups(Rows(context, rows), field, group_field)
    first, second = _two(groups, group_field)
    if np.ptp(np.concatenate([first, second])) == 0:
        raise ToolError("All values are the same")
    found = stats.mannwhitneyu(first, second)
    u, p = float(found.statistic), float(found.pvalue)
    a, b = groups
    return Report(
        values={
            "U": u,
            "P-value": p,
            SIGNIFICANT: verdict(p),
            f"Chance that a value of {a} is higher than one of {b}": u
            / (len(first) * len(second)),
            "Difference of the medians": float(np.median(first) - np.median(second)),
            "Rows used": len(first) + len(second),
        },
        tables=[_table(groups)],
    )


@tools.tool(
    "kruskal_wallis_test",
    "Kruskal-Wallis test",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[VALUE, Param("group_field", "field", help="Field with the groups")],
)
def kruskal_wallis_test(
    context: RunContext, rows: Table, field: str, group_field: str
) -> Report:
    """Test whether at least one of several groups has higher or lower values.

    It uses the order of the values and not their size, so they need not be normal. For
    averages use "Analysis of variance", and for two groups "Mann-Whitney test".

    The p-value is the probability of such an order if all groups are alike. It is an
    approximation that needs about five rows in each group; the log warns if there are
    fewer. It does not tell which groups differ.
    """
    groups = read_groups(Rows(context, rows), field, group_field)
    if len(groups) < 2:
        raise ToolError("At least two groups are needed")
    values = list(groups.values())
    if np.ptp(np.concatenate(values)) == 0:
        raise ToolError("All values are the same")
    small = sum(len(v) < 5 for v in values)
    if small:
        context.log(
            f"{small} of {len(values)} groups have fewer than 5 rows; the p-value is"
            " not reliable",
            "warning",
        )
    found = stats.kruskal(*values)
    h, p = float(found.statistic), float(found.pvalue)
    return Report(
        values={
            "H": h,
            "Degrees of freedom": len(values) - 1,
            "P-value": p,
            SIGNIFICANT: verdict(p),
            "Rows used": sum(map(len, values)),
        },
        tables=[_table(groups)],
    )


@tools.tool(
    "kolmogorov_smirnov_test",
    "Kolmogorov-Smirnov test",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[VALUE, _TWO_GROUPS],
)
def kolmogorov_smirnov_test(
    context: RunContext, rows: Table, field: str, group_field: str
) -> Report:
    """Test whether the values of two groups are spread in the same way.

    Unlike the tests of averages, it also finds a difference if the average is the same
    but one group is more spread out. It needs more rows to be sure.

    - The largest distance is that between the two lines in the chart. They show for
      each value which share of a group is not higher.
    - The p-value is the probability of such a distance if both groups are alike.
    """
    groups = read_groups(Rows(context, rows), field, group_field)
    first, second = _two(groups, group_field)
    with warnings.catch_warnings():
        # Falls back from the exact calculation for large groups.
        warnings.simplefilter("ignore", RuntimeWarning)
        found = stats.ks_2samp(first, second)
    p = min(1.0, max(0.0, float(found.pvalue)))
    places = np.unique(np.concatenate([first, second]))
    if len(places) > 200:
        places = np.quantile(places, np.linspace(0, 1, 200))
    return Report(
        values={
            "Largest distance (0 to 1)": float(found.statistic),
            "At the value": float(found.statistic_location),
            "P-value": p,
            SIGNIFICANT: verdict(p),
            "Rows used": len(first) + len(second),
        },
        tables=[_table(groups)],
        charts=[
            ReportChart(
                f"Share of rows up to a value of {field}",
                "line",
                [float(f"{v:.6g}") for v in places],
                {name: shares(values, places) for name, values in groups.items()},
            )
        ],
    )


def shares(values: np.ndarray, places: Sequence[float] | np.ndarray) -> list[Any]:
    """Return which part of the values is not higher than each place."""
    count = np.searchsorted(np.sort(values), places, side="right")
    return (count / len(values)).tolist()
