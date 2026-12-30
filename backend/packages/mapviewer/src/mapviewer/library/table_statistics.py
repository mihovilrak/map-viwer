"""Table tools: statistical tests and relations between fields.

The sums come from the database. Probabilities are calculated here with the usual
continued fractions, because SciPy is not installed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportTable, Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import REPORT, ROWS, Rows, check_size, plain
from mapviewer.tools import Param, tools

X = Param("x_field", "field", help="Field with the first values")
Y = Param("y_field", "field", help="Field with the second values")
_STEPS = 20_000
_TINY = 1e-300


def _beta(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1 - _beta(b, a, 1 - x)
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    # Lentz's method for the continued fraction.
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > _TINY else _TINY)
    result = d
    for m in range(1, _STEPS):
        for term in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 + term * d
            d = 1 / (d if abs(d) > _TINY else _TINY)
            c = 1 + term / c
            c = c if abs(c) > _TINY else _TINY
            change = c * d
            result *= change
        if abs(change - 1) < 1e-14:
            break
    return front * result / a


def t_probability(t: float, freedom: float) -> float:
    """Two-sided probability of a value at least as far from 0 (Student's t)."""
    if math.isinf(t):
        return 0.0
    return _beta(freedom / 2, 0.5, freedom / (freedom + t * t))


def f_probability(f: float, between: float, within: float) -> float:
    """Probability of a value of at least ``f`` in an F distribution."""
    if math.isinf(f):
        return 0.0
    return _beta(within / 2, between / 2, within / (within + between * f))


def chi_square_probability(value: float, freedom: float) -> float:
    """Probability of at least this value in a chi-square distribution."""
    a, x = freedom / 2, value / 2
    if x <= 0:
        return 1.0
    front = math.exp(a * math.log(x) - x - math.lgamma(a))
    if x < a + 1:
        term = total = 1 / a
        for n in range(1, _STEPS):
            term *= x / (a + n)
            total += term
            if term < total * 1e-16:
                break
        return 1 - front * total
    b = x + 1 - a
    c, d = 1 / _TINY, 1 / b
    result = d
    for n in range(1, _STEPS):
        step = -n * (n - a)
        b += 2
        d = step * d + b
        d = 1 / (d if abs(d) > _TINY else _TINY)
        c = b + step / c
        c = c if abs(c) > _TINY else _TINY
        change = c * d
        result *= change
        if abs(change - 1) < 1e-14:
            break
    return front * result


def _verdict(probability: float) -> str:
    if probability < 0.05:
        return "Yes, at the 5% level"
    return "No, not at the 5% level"


SIGNIFICANT = "Statistically significant"


def _pairs(t: Rows, x_field: str, y_field: str) -> dict[str, float]:
    """Return sums of the rows in which both fields have a value."""
    x, y = t.double(x_field), t.double(y_field)
    [row] = t.query(
        sql.SQL(
            "SELECT regr_count(y, x), regr_avgx(y, x), regr_avgy(y, x),"
            " regr_sxx(y, x), regr_syy(y, x), regr_sxy(y, x), count(*)"
            " FROM (SELECT {} AS x, {} AS y FROM {} AS t) AS s"
        ).format(x, y, t.source)
    )
    names: tuple[str, ...] = ("n", "mean_x", "mean_y", "sxx", "syy", "sxy", "rows")
    values = [float(v or 0) for v in row]
    found: dict[str, float] = dict(zip(names, values, strict=True))
    left = int(found["rows"] - found["n"])
    if left:
        t.context.log(f"{left} rows without both values are left out", "warning")
    if found["n"] < 3:
        raise ToolError("At least three rows with both values are needed")
    if found["sxx"] <= 0:
        raise ToolError(f'All values of "{x_field}" are the same')
    return found


@tools.tool(
    "linear_regression",
    "Linear regression",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param("x_field", "field", help="Field that explains the other one"),
        Param("y_field", "field", help="Field to explain or predict"),
    ],
)
def linear_regression(
    context: RunContext, rows: Table, x_field: str, y_field: str
) -> Report:
    """Fit a straight line y = slope * x + intercept through two fields.

    - R squared is the share of the variation that the line explains, from 0
      to 1.
    - The p-value is the probability of such a slope if there is no relation.
      It assumes independent rows, which places close together often are not.
    """
    s = _pairs(Rows(context, rows), x_field, y_field)
    n, sxx, syy, sxy = s["n"], s["sxx"], s["syy"], s["sxy"]
    slope = sxy / sxx
    intercept = s["mean_y"] - slope * s["mean_x"]
    rest = max(syy - slope * sxy, 0.0)
    error = math.sqrt(rest / (n - 2) / sxx)
    values: dict[str, Any] = {
        "Formula": f"{y_field} = {slope:.6g} * {x_field} + {intercept:.6g}",
        "Slope": slope,
        "Intercept": intercept,
        "R squared": 1 - rest / syy if syy > 0 else None,
        "Standard error of the slope": error,
        "Standard deviation of the residuals": math.sqrt(rest / (n - 2)),
        "Rows used": int(n),
    }
    if syy > 0:
        p = t_probability(slope / error if error else math.inf, n - 2)
        values |= {"P-value": p, SIGNIFICANT: _verdict(p)}
    return Report(values=values)


def _correlation(r: float, n: float) -> dict[str, Any]:
    r = max(-1.0, min(1.0, r))
    t = math.inf if abs(r) == 1 else r * math.sqrt((n - 2) / (1 - r * r))
    p = t_probability(t, n - 2)
    return {
        "Correlation": r,
        "P-value": p,
        SIGNIFICANT: _verdict(p),
        "Rows used": int(n),
    }


@tools.tool(
    "pearson_correlation",
    "Pearson correlation",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[X, Y],
)
def pearson_correlation(
    context: RunContext, rows: Table, x_field: str, y_field: str
) -> Report:
    """Measure how well two fields lie on a straight line, from -1 to 1.

    1 is a perfect line upwards, -1 one downwards, and 0 means no linear
    relation. A curved relation can have a low value. The p-value is the
    probability of such a correlation if there is no relation, for independent
    rows with roughly normal values. A correlation does not show a cause.
    """
    s = _pairs(Rows(context, rows), x_field, y_field)
    if s["syy"] <= 0:
        raise ToolError(f'All values of "{y_field}" are the same')
    r = s["sxy"] / math.sqrt(s["sxx"]) / math.sqrt(s["syy"])
    return Report(values=_correlation(r, s["n"]))


@tools.tool(
    "spearman_correlation",
    "Spearman correlation",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[X, Y],
)
def spearman_correlation(
    context: RunContext, rows: Table, x_field: str, y_field: str
) -> Report:
    """Measure whether two fields rise and fall together, from -1 to 1.

    It uses the ranks of the values, so the relation need not be a straight line
    and outliers matter less. Equal values share a rank. The p-value is an
    approximation that is good from about ten rows.
    """
    t = Rows(context, rows)
    x, y = t.double(x_field), t.double(y_field)
    [(n, r)] = t.query(
        sql.SQL(
            "WITH s AS (SELECT {} AS x, {} AS y FROM {} AS t),"
            " r AS (SELECT rank() OVER (ORDER BY x)"
            " + (count(*) OVER (PARTITION BY x) - 1) / 2.0::double precision AS a,"
            " rank() OVER (ORDER BY y)"
            " + (count(*) OVER (PARTITION BY y) - 1) / 2.0::double precision AS b"
            " FROM s WHERE x IS NOT NULL AND y IS NOT NULL)"
            " SELECT count(*), corr(a, b) FROM r"
        ).format(x, y, t.source)
    )
    if n < 3:
        raise ToolError("At least three rows with both values are needed")
    if r is None:
        raise ToolError("All values of one of the fields are the same")
    return Report(values=_correlation(r, n))


def _group_table(t: Rows, field: str, group_field: str) -> list[tuple[Any, ...]]:
    """Return group, count, mean and variance of the groups with values."""
    found = t.query(
        sql.SQL(
            "SELECT {g}, count({v}), avg({v}), var_samp({v}) FROM {rows} AS t"
            " WHERE {v} IS NOT NULL AND {g} IS NOT NULL GROUP BY 1 ORDER BY 1"
            " LIMIT 1001"
        ).format(g=t.text(group_field), v=t.double(field), rows=t.source)
    )
    if len(found) > 1000:
        raise ToolError(f'"{group_field}" has more than 1000 different values')
    return found


def _groups_report(found: Sequence[tuple[Any, ...]]) -> ReportTable:
    return ReportTable(
        "Groups",
        ["Group", "Rows", "Mean", "Standard deviation"],
        [[g, n, m, None if v is None else math.sqrt(v)] for g, n, m, v in found],
    )


VALUE = Param("field", "field", help="Field with numbers to compare")


@tools.tool(
    "t_test",
    "T-test",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[VALUE, Param("group_field", "field", help="Field with exactly two values")],
)
def t_test(context: RunContext, rows: Table, field: str, group_field: str) -> Report:
    """Test whether the averages of two groups are really different.

    This is Welch's test, which does not need groups of the same size or with
    the same spread. The p-value is the probability of such a difference if both
    groups have the same average. The values should be roughly normal, or the
    groups larger than about 30 rows.
    """
    found = _group_table(Rows(context, rows), field, group_field)
    if len(found) != 2:
        raise ToolError(
            f'"{group_field}" must have exactly two values, but has {len(found)}'
        )
    (_, n1, m1, v1), (_, n2, m2, v2) = found
    if min(n1, n2) < 2:
        raise ToolError("Each group needs at least two rows")
    a, b = v1 / n1, v2 / n2
    if a + b <= 0:
        raise ToolError("All values within the groups are the same")
    t = (m1 - m2) / math.sqrt(a + b)
    freedom = (a + b) ** 2 / (a * a / (n1 - 1) + b * b / (n2 - 1))
    p = t_probability(t, freedom)
    return Report(
        values={
            "Difference of the averages": m1 - m2,
            "T": t,
            "Degrees of freedom": freedom,
            "P-value": p,
            SIGNIFICANT: _verdict(p),
        },
        tables=[_groups_report(found)],
    )


@tools.tool(
    "analysis_of_variance",
    "Analysis of variance",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[VALUE, Param("group_field", "field", help="Field with the groups")],
)
def analysis_of_variance(
    context: RunContext, rows: Table, field: str, group_field: str
) -> Report:
    """Test whether the averages of several groups are different (one-way ANOVA).

    The p-value is the probability of such differences if all groups have the
    same average. It does not tell which groups differ. The groups should have a
    similar spread and roughly normal values.
    """
    found = _group_table(Rows(context, rows), field, group_field)
    total = sum(row[1] for row in found)
    if len(found) < 2 or total <= len(found):
        raise ToolError("At least two groups, one with several rows, are needed")
    mean = math.fsum(n * m for _, n, m, _ in found) / total
    between = math.fsum(n * (m - mean) ** 2 for _, n, m, _ in found)
    within = math.fsum((n - 1) * (v or 0.0) for _, n, _, v in found)
    if within <= 0:
        raise ToolError("All values within the groups are the same")
    free = (len(found) - 1, total - len(found))
    f = (between / free[0]) / (within / free[1])
    p = f_probability(f, *free)
    return Report(
        values={
            "F": f,
            "Degrees of freedom": f"{free[0]}, {free[1]}",
            "P-value": p,
            SIGNIFICANT: _verdict(p),
            "Share of the variation between groups": between / (between + within),
        },
        tables=[_groups_report(found)],
    )


@tools.tool(
    "chi_square_test",
    "Chi-square test",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param("x_field", "field", help="First field with categories"),
        Param("y_field", "field", help="Second field with categories"),
    ],
)
def chi_square_test(
    context: RunContext, rows: Table, x_field: str, y_field: str
) -> Report:
    """Test whether two fields with categories are related.

    The p-value is the probability of such counts if the fields have nothing to
    do with each other. It is only reliable if most expected counts are 5 or
    more; the log warns if they are not. No correction is applied to tables of
    two by two.
    """
    t = Rows(context, rows)
    found = t.query(
        sql.SQL(
            "SELECT {x}, {y}, count(*) FROM {rows} AS t"
            " WHERE {x} IS NOT NULL AND {y} IS NOT NULL GROUP BY 1, 2 LIMIT 10001"
        ).format(x=t.text(x_field), y=t.text(y_field), rows=t.source)
    )
    xs, ys = (sorted({row[i] for row in found}) for i in (0, 1))
    if len(xs) < 2 or len(ys) < 2:
        raise ToolError("Both fields need at least two different values")
    if len(xs) > 100 or len(ys) > 100 or len(found) > 10_000:
        raise ToolError("Each field can have at most 100 different values")
    counts = np.zeros((len(xs), len(ys)))
    for x, y, n in found:
        counts[xs.index(x), ys.index(y)] = n
    total = counts.sum()
    expected = counts.sum(axis=1)[:, None] * counts.sum(axis=0)[None, :] / total
    chi = float(((counts - expected) ** 2 / expected).sum())
    small = float((expected < 5).mean())
    if small > 0.2:
        context.log(
            f"{small:.0%} of the expected counts are below 5; the p-value is not"
            " reliable",
            "warning",
        )
    freedom = (len(xs) - 1) * (len(ys) - 1)
    p = chi_square_probability(chi, freedom)
    return Report(
        values={
            "Chi-square": chi,
            "Degrees of freedom": freedom,
            "P-value": p,
            SIGNIFICANT: _verdict(p),
            "Strength (Cramer's V, 0 to 1)": math.sqrt(
                chi / total / (min(len(xs), len(ys)) - 1)
            ),
            "Rows used": int(total),
        },
        tables=[
            ReportTable(
                "Counts",
                [x_field, *ys],
                [[x, *(int(v) for v in counts[i])] for i, x in enumerate(xs)],
            )
        ],
    )


MAX_SERIES = 5000


def _series(
    t: Rows, field: str, order_field: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return times and values, sorted by time. Without a field, rows are counted."""
    if order_field is None:
        time = sql.SQL("(row_number() OVER (ORDER BY t.fid))::double precision")
    elif t.column(order_field).kind in ("date", "datetime"):
        # In days.
        time = sql.SQL("(extract(epoch FROM {}) / 86400)::double precision").format(
            t.ref(order_field)
        )
    else:
        time = t.double(order_field)
    found = t.query(
        sql.SQL(
            "SELECT x, y FROM (SELECT t.fid, {} AS x, {} AS y FROM {} AS t) AS s"
            " WHERE x IS NOT NULL AND y IS NOT NULL ORDER BY x, fid LIMIT {}"
        ).format(time, t.double(field), t.source, sql.Literal(MAX_SERIES + 1))
    )
    if len(found) > MAX_SERIES:
        raise ToolError(
            f"There can be at most {MAX_SERIES:,} rows; summarize them first"
        )
    if len(found) < 4:
        raise ToolError("At least four rows with values are needed")
    data = np.array(found, dtype=float)
    check_size(data.ravel())
    return data[:, 0], data[:, 1]


TIME = Param(
    "order_field",
    "field",
    None,
    help="Field with dates or numbers that gives the time; the row ids if empty",
)


@tools.tool(
    "mann_kendall_trend",
    "Mann-Kendall trend",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[Param("field", "field", help="Field with the measured values"), TIME],
)
def mann_kendall_trend(
    context: RunContext, rows: Table, field: str, order_field: str | None
) -> Report:
    """Test whether values rise or fall over time, not necessarily in a line.

    Every pair of values is compared. The p-value is the probability of such a
    result without a trend; it is an approximation that is good from about ten
    values. Seasons and values that depend on the one before can mislead it.
    There can be one value for each time, and at most 5,000.
    """
    x, y = _series(Rows(context, rows), field, order_field)
    if len(np.unique(x)) < len(x):
        raise ToolError("There can be only one value for each time")
    n = len(y)
    score = 0
    for i in range(n - 1):
        score += int(np.sign(y[i + 1 :] - y[i]).sum())
    ties = np.unique(y, return_counts=True)[1].astype(float)
    spread = (
        n * (n - 1) * (2 * n + 5) - float((ties * (ties - 1) * (2 * ties + 5)).sum())
    ) / 18
    z = (score - np.sign(score)) / math.sqrt(spread) if spread > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    direction = "No significant trend"
    if p < 0.05:
        direction = "Rising" if score > 0 else "Falling"
    pairs = n * (n - 1) / 2
    untied = pairs - float((ties * (ties - 1)).sum()) / 2
    return Report(
        values={
            "Trend": direction,
            "P-value": p,
            "Z": float(z),
            "Kendall's tau (-1 to 1)": score / math.sqrt(pairs * untied)
            if untied
            else None,
            "Rows used": n,
        }
    )


@tools.tool(
    "theil_sen_slope",
    "Theil-Sen slope",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[Param("field", "field", help="Field with the measured values"), TIME],
)
def theil_sen_slope(
    context: RunContext, rows: Table, field: str, order_field: str | None
) -> Report:
    """Calculate the slope of a trend that outliers hardly change.

    It is the median of the slopes between all pairs of rows. With dates, the
    slope is the change per day. At most 5,000 rows can be used.
    """
    t = Rows(context, rows)
    x, y = _series(t, field, order_field)
    slopes = []
    for i in range(len(x) - 1):
        steps = x[i + 1 :] - x[i]
        use = steps > 0
        slopes.append((y[i + 1 :] - y[i])[use] / steps[use])
    every = np.concatenate(slopes)
    if not len(every):
        raise ToolError("All rows have the same time")
    slope = float(np.median(every))
    values: dict[str, Any] = {"Slope": slope}
    if order_field and t.column(order_field).kind in ("date", "datetime"):
        values = {"Slope per day": slope, "Slope per year": slope * 365.2425}
    else:
        values["Intercept"] = float(np.median(y) - slope * np.median(x))
    values["Rows used"] = len(x)
    return Report(values={k: plain(v) for k, v in values.items()})
