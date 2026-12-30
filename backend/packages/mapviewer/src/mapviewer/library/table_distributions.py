"""Table tools: how the values of a field are spread."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy import stats

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportChart, ReportTable, Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import REPORT, ROWS, SEED, Rows, random_seed
from mapviewer.library.table_group_tests import read_values, verdict
from mapviewer.tools import Param, tools

FIELD = Param("field", "field", help="Field with numbers")
_SHAPIRO = 5000
_POINTS = 200


@tools.tool(
    "normality_test",
    "Normality test",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[FIELD],
)
def normality_test(context: RunContext, rows: Table, field: str) -> Report:
    """Test whether values follow a normal distribution (a bell curve).

    Many other tests expect this. Up to 5,000 values the Shapiro-Wilk test is used, and
    for more the one of D'Agostino and Pearson.

    - A small p-value means that the values are not normal. A large one is no proof that
      they are: with few rows, the test hardly ever finds anything.
    - With many rows, even small deviations that do not matter are found. So look at the
      chart too: normal values lie on a straight line.
    - The skewness is 0 if both sides are alike, and positive with a long tail of high
      values. The kurtosis is 0 for a bell curve, and positive if extreme values are
      more frequent.
    """
    values = read_values(Rows(context, rows), field)
    if len(values) < 3:
        raise ToolError("At least three values are needed")
    spread = float(values.std(ddof=1))
    if np.ptp(values) == 0 or spread == 0:
        raise ToolError("All values are the same")
    # The tests do not depend on the units, but sums of small numbers get lost.
    scaled = (values - values.mean()) / spread
    if len(values) <= _SHAPIRO:
        name, found = "Shapiro-Wilk", stats.shapiro(scaled)
    else:
        name, found = "D'Agostino-Pearson", stats.normaltest(scaled)
    p = float(found.pvalue)
    ordered = np.sort(values)
    count = min(len(values), _POINTS)
    ranks = np.linspace(0, len(values) - 1, count).round().astype(int)
    expected = stats.norm.ppf((ranks + 0.625) / (len(values) + 0.25))
    return Report(
        values={
            "Test": name,
            "Statistic": float(found.statistic),
            "P-value": p,
            "Different from normal": verdict(p),
            "Mean": float(values.mean()),
            "Standard deviation": spread,
            "Skewness": float(stats.skew(scaled)),
            "Kurtosis": float(stats.kurtosis(scaled)),
            "Rows used": len(values),
        },
        charts=[
            ReportChart(
                f"{field} compared with a normal distribution",
                "scatter",
                [float(v) for v in values.mean() + spread * expected],
                {field: ordered[ranks].tolist()},
            )
        ],
    )


# Name, SciPy's distribution, its fixed parameters, what is allowed, and the parameters
# as pairs of a name and a function of SciPy's parameters.
_BEST = "the best one"
_SHAPES: dict[str, tuple[Any, dict[str, float], str]] = {
    "normal": (stats.norm, {}, ""),
    "lognormal": (stats.lognorm, {"floc": 0}, "positive"),
    "exponential": (stats.expon, {"floc": 0}, "not negative"),
    "gamma": (stats.gamma, {"floc": 0}, "positive"),
    "Weibull": (stats.weibull_min, {"floc": 0}, "positive"),
    "Gumbel": (stats.gumbel_r, {}, ""),
    "uniform": (stats.uniform, {}, ""),
}


def _parameters(name: str, found: tuple[float, ...]) -> dict[str, float]:
    """Return the parameters with their usual names."""
    *shape, loc, scale = (float(v) for v in found)
    match name:
        case "normal":
            return {"Mean": loc, "Standard deviation": scale}
        case "lognormal":
            return {
                "Mean of the logarithm": float(np.log(scale)),
                "Standard deviation of the logarithm": shape[0],
            }
        case "exponential":
            return {"Mean": scale, "Rate": 1 / scale}
        case "gamma" | "Weibull":
            return {"Shape": shape[0], "Scale": scale}
        case "Gumbel":
            return {"Location (most frequent value)": loc, "Scale": scale}
        case _:
            return {"Lowest": loc, "Highest": loc + scale}


@tools.tool(
    "fit_distribution",
    "Fit distribution",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        FIELD,
        Param(
            "distribution",
            "choice",
            _BEST,
            choices=(_BEST, *_SHAPES),
            help="Lognormal, gamma and Weibull are for positive values; Gumbel suits"
            " the highest values of each year, such as floods",
        ),
    ],
)
def fit_distribution(
    context: RunContext, rows: Table, field: str, distribution: str
) -> Report:
    """Find the distribution that describes the values of a field, and its parameters.

    The parameters are those that make the values most likely. If you do not choose a
    distribution, all that are possible are compared. The one with the lowest AIC, a
    measure that also counts the number of parameters, is described in detail.

    Look at the chart before you use the result: the best one can still be a bad one.
    The largest distance is that between the share of rows and the expected share up to
    any value; it is small if the distribution fits. There can be at most 100,000 rows.
    """
    values = read_values(Rows(context, rows), field)
    if len(values) < 5:
        raise ToolError("At least five values are needed")
    if len(values) > 100_000:
        raise ToolError('There are more than 100,000 values; use "Sample rows" first')
    if np.ptp(values) <= 1e-12 * float(np.abs(values).max()):
        raise ToolError("All values are the same")
    # Fits are calculated with numbers around 1, whatever the units are.
    unit = float(np.abs(values).max())
    scaled = values / unit
    results = {}
    for number, (name, (shape, fixed, needs)) in enumerate(_SHAPES.items()):
        if distribution not in (_BEST, name):
            continue
        context.check_cancelled()
        context.progress(number / len(_SHAPES))
        low = scaled.min()
        if (needs == "positive" and low <= 0) or (needs and low < 0):
            if distribution == name:
                raise ToolError(f"For this distribution, all values must be {needs}")
            continue
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                found = shape.fit(scaled, **fixed)
                likelihood = float(shape.logpdf(scaled, *found).sum())
            except stats.FitError:
                found, likelihood = (), np.nan
        if not np.isfinite([*found, likelihood]).all() or not found:
            if distribution == name:
                raise ToolError("This distribution cannot be fitted to the values")
            continue
        likelihood -= len(values) * float(np.log(unit))
        found = (*found[:-2], found[-2] * unit, found[-1] * unit)
        free = len(found) - len(fixed)
        distance = float(stats.kstest(values, shape(*found).cdf).statistic)
        results[name] = (2 * free - 2 * likelihood, distance, found)
    if not results:
        raise ToolError("No distribution can be fitted to the values")
    order = sorted(results, key=lambda name: results[name][0])
    best = order[0]
    aic, distance, found = results[best]
    edges = np.histogram_bin_edges(
        values, bins=min(40, max(5, int(len(values) ** 0.5)))
    )
    counts, _ = np.histogram(values, edges)
    expected = np.diff(_SHAPES[best][0](*found).cdf(edges)) * len(values)
    return Report(
        values={
            "Distribution": best,
            **_parameters(best, found),
            "Largest distance (0 to 1)": distance,
            "AIC": aic,
            "Rows used": len(values),
        },
        tables=[
            ReportTable(
                "Distributions, the best first",
                ["Distribution", "AIC", "Largest distance", "Parameters"],
                [
                    [
                        name,
                        results[name][0],
                        results[name][1],
                        ", ".join(
                            f"{key}: {value:.6g}"
                            for key, value in _parameters(
                                name, results[name][2]
                            ).items()
                        ),
                    ]
                    for name in order
                ],
            )
        ],
        charts=[
            ReportChart(
                f"Rows by {field}, and as expected",
                "line",
                [float(f"{v:.6g}") for v in (edges[1:] + edges[:-1]) / 2],
                {"Rows": counts.astype(float).tolist(), "Expected": expected.tolist()},
            )
        ],
    )


def _deviation(values: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.std(values, axis=axis, ddof=1)


_ESTIMATES: dict[str, Any] = {
    "mean": np.mean,
    "median": np.median,
    "standard deviation": _deviation,
}
_STEPS = 2_000_000_000


@tools.tool(
    "confidence_interval",
    "Confidence interval",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        FIELD,
        Param(
            "statistic",
            "choice",
            "mean",
            choices=tuple(_ESTIMATES),
            help="Of what the range is calculated",
        ),
        Param(
            "level",
            "number",
            95,
            minimum=50,
            maximum=99.9,
            help="Percent; a higher level gives a wider range",
        ),
        Param(
            "repetitions",
            "integer",
            5000,
            minimum=100,
            maximum=100_000,
            help="Number of random samples; more make the result more stable",
        ),
        SEED,
    ],
)
def confidence_interval(
    context: RunContext,
    rows: Table,
    field: str,
    statistic: str,
    level: float,
    repetitions: int,
    seed: int | None,
) -> Report:
    """Calculate how sure a mean, median or standard deviation is (bootstrap).

    The rows are seen as a sample of something larger. Many new samples are drawn from
    them at random, with repetitions, and the statistic is calculated for each. The
    range holds 95% of these results; its limits are corrected for skewed values (BCa)
    if there are up to 5,000.

    The values need not be normal. But rows that depend on each other, such as places
    close together, make the range too narrow. With fewer than about 10 rows, the result
    is only a rough guess.
    """
    values = read_values(Rows(context, rows), field)
    if len(values) < 3:
        raise ToolError("At least three values are needed")
    if len(values) * repetitions > _STEPS:
        raise ToolError(
            "There are too many rows for so many repetitions; choose fewer, or use"
            ' "Sample rows" first'
        )
    function = _ESTIMATES[statistic]
    estimate = float(function(values))
    low = high = estimate
    error = 0.0
    generator = np.random.default_rng(random_seed(context, seed) % 2**64)
    if np.ptp(values) == 0:
        context.log("All values are the same", "warning")
    else:
        # The correction needs the statistic without each row in turn.
        method = "BCa" if len(values) <= _SHAPIRO else "percentile"
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            found = stats.bootstrap(
                (values,),
                function,
                n_resamples=repetitions,
                batch=max(1, 5_000_000 // len(values)),
                vectorized=True,
                confidence_level=level / 100,
                method=method,
                rng=generator,
            )
        limits = found.confidence_interval
        if not np.isfinite([limits.low, limits.high]).all():
            tail = (100 - level) / 2
            low, high = (
                float(v)
                for v in np.percentile(found.bootstrap_distribution, [tail, 100 - tail])
            )
        else:
            low, high = float(limits.low), float(limits.high)
        error = float(found.standard_error)
    return Report(
        values={
            statistic.capitalize(): estimate,
            f"{level:g}% interval, lower limit": low,
            f"{level:g}% interval, upper limit": high,
            "Standard error": error,
            "Rows used": len(values),
        }
    )
