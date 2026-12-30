"""Table tools: fit a formula to two fields."""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Callable, Sequence

import numpy as np
from psycopg import sql
from scipy import optimize

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import RESULT, ROWS, Rows, check_size, new_field
from mapviewer.library._raster import stage
from mapviewer.postgis import unique_name
from mapviewer.tools import Param, tools

_MOST_ROWS = 200_000
Values = np.ndarray


@dataclasses.dataclass(slots=True, frozen=True)
class Curve:
    """A formula whose value is a sum of simple parts.

    Attributes:
        text: The formula, with ``{0}``, ``{1}``... for the numbers: first the factors
            of the parts, then the other numbers.
        parts: Returns the parts for x and the other numbers, one in each column.
        grid: Values to try for each of the other numbers, for x from 0 to 1.
        positive: Only for positive x.
    """

    text: str
    parts: Callable[..., Sequence[Values]]
    grid: tuple[Values, ...] = ()
    positive: bool = False


_RATES = np.concatenate([-np.geomspace(100, 0.01, 60), np.geomspace(0.01, 100, 60)])
_CURVES: dict[str, Curve] = {
    "straight line": Curve("{0} + {1} * x", lambda x: [np.ones_like(x), x]),
    "parabola": Curve(
        "{0} + {1} * x + {2} * x^2", lambda x: [np.ones_like(x), x, x**2]
    ),
    "cubic curve": Curve(
        "{0} + {1} * x + {2} * x^2 + {3} * x^3",
        lambda x: [np.ones_like(x), x, x**2, x**3],
    ),
    "logarithm": Curve(
        "{0} + {1} * ln(x)", lambda x: [np.ones_like(x), np.log(x)], positive=True
    ),
    "power": Curve(
        "{0} * x^{1}",
        lambda x, power: [x**power],
        (np.linspace(-8, 8, 161),),
        positive=True,
    ),
    "exponential": Curve(
        "{0} * exp({1} * x)", lambda x, rate: [np.exp(rate * x)], (_RATES,)
    ),
    "exponential with a limit": Curve(
        "{0} + {1} * exp({2} * x)",
        lambda x, rate: [np.ones_like(x), np.exp(rate * x)],
        (_RATES,),
    ),
    "S-curve": Curve(
        "{0} / (1 + exp(-{1} * (x - {2})))",
        lambda x, rate, middle: [1 / (1 + np.exp(-rate * (x - middle)))],
        (
            np.concatenate([np.geomspace(0.5, 200, 30), -np.geomspace(0.5, 200, 30)]),
            np.linspace(-0.5, 1.5, 41),
        ),
    ),
    "wave": Curve(
        "{0} + {1} * sin({3} * x) + {2} * cos({3} * x)",
        lambda x, turn: [np.ones_like(x), np.sin(turn * x), np.cos(turn * x)],
        (np.linspace(0.25, 400, 1999) * 2 * math.pi,),
    ),
}


@dataclasses.dataclass(slots=True, frozen=True)
class Fit:
    """A curve that was fitted.

    Attributes:
        curve: The curve.
        factors: Factors of its parts.
        others: The other numbers.
    """

    curve: Curve
    factors: Values
    others: Values

    def __call__(self, x: Values) -> Values:
        """Return the value of the formula."""
        return np.stack(self.curve.parts(x, *self.others), axis=1) @ self.factors


def _factors(curve: Curve, x: Values, y: Values, others: Sequence[float]) -> Values:
    """Return the best factors of the parts, for given other numbers."""
    parts = np.stack(curve.parts(x, *others), axis=1)
    if not np.isfinite(parts).all():
        return np.full(parts.shape[1], np.nan)
    size = np.abs(parts).max(axis=0)
    size[size == 0] = 1
    return np.linalg.lstsq(parts / size, y, rcond=None)[0] / size


def _rest(curve: Curve, x: Values, y: Values, others: Sequence[float]) -> Values:
    found = Fit(curve, _factors(curve, x, y, others), np.asarray(others))(x) - y
    return np.nan_to_num(found, nan=1e100, posinf=1e100, neginf=-1e100)


def fit(name: str, x: Values, y: Values) -> Fit:
    """Fit a curve so that the squared differences are as small as possible.

    Only the numbers inside a function, such as a rate, need a search: for each value of
    them, the best factors follow from a system of equations. So the search starts from
    the best of many values, and cannot be led astray by a bad start.

    Args:
        name: One of the curves.
        x: Places; from 0 to 1, or up to 1 for curves that need positive ones.
        y: Values, of about 1.
    """
    curve = _CURVES[name]
    if not curve.grid:
        return Fit(curve, _factors(curve, x, y, ()), np.empty(0))
    grid = curve.grid
    if name == "wave":
        # Faster waves than one for two places cannot be told from slow ones.
        most = max(0.5, (len(np.unique(x)) - 1) / 2) * 2 * math.pi
        grid = (grid[0][grid[0] <= most],)
    step = max(1, len(x) // 2000)
    order = np.argsort(x, kind="stable")[::step]
    few_x, few_y = x[order], y[order]
    tried = []
    for others in zip(*(g.ravel() for g in np.meshgrid(*grid)), strict=True):
        rest = _rest(curve, few_x, few_y, others)
        tried.append((float(rest @ rest), others))
    tried.sort(key=lambda item: item[0])
    best = None
    for _, others in tried[:3]:
        found = optimize.least_squares(
            lambda v: _rest(curve, x, y, v),
            others,
            x_scale=np.maximum(np.abs(others), 0.01),
            xtol=1e-13,
            ftol=1e-13,
            gtol=1e-13,
        )
        if best is None or found.cost < best.cost:
            best = found
    assert best is not None  # noqa: S101 - there are always three
    return Fit(curve, _factors(curve, x, y, best.x), best.x)


def _own_units(
    name: str, fitted: Fit, shift: float, width: float, height: float
) -> tuple[list[float], float]:
    """Return the numbers for x and y in the units of the fields.

    The formula was fitted to ``(x - shift) / width`` and ``y / height``.

    Returns:
        The numbers, and what has to be subtracted from x first.
    """
    a, b = (fitted.factors * height).tolist(), fitted.others.tolist()
    match name:
        case "straight line" | "parabola" | "cubic curve":
            return [v / width**i for i, v in enumerate(a)], shift
        case "logarithm":
            return [a[0] - a[1] * math.log(width), a[1]], shift
        case "power":
            return [a[0] * width ** -b[0], b[0]], shift
        case "S-curve":
            return [a[0], b[0] / width, b[1] * width + shift], 0
        case _:
            return [*a, *(v / width for v in b)], shift


@tools.tool(
    "curve_fitting",
    "Curve fitting",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("x_field", "field", help="Field that explains the other one"),
        Param("y_field", "field", help="Field to explain or predict"),
        Param(
            "curve",
            "choice",
            "straight line",
            choices=tuple(_CURVES),
            help="Shape of the formula. The logarithm and the power need positive x",
        ),
        new_field("fitted"),
    ],
)
def curve_fitting(
    context: RunContext,
    rows: Table,
    x_field: str,
    y_field: str,
    curve: str,
    new_field: str,
) -> Table:
    """Fit a formula to two fields, and add the values that it gives.

    The numbers in the formula are chosen so that the squares of the differences from
    the real values are as small as possible. The new field is also filled for rows with
    x but without y, so it can close gaps or look ahead. The field "difference" is the
    real value minus the fitted one.

    The log shows the formula and R squared, the share of the variation that it
    explains. A formula with more numbers always fits better, but can go far astray
    outside of the range of the data. There can be at most 200,000 rows with both
    values.

    - The exponential grows or falls by the same percentage; with a limit it approaches
      a value.
    - The S-curve starts at 0 and levels off at its limit, like a growing population.
    - The wave repeats itself, like temperatures over the years. Up to 400 waves are
      possible, if there are at least two rows for each.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    x_value, y_value = t.double(x_field), t.double(y_field)
    found = t.query(
        sql.SQL(
            "SELECT t.fid, {} , {} FROM {} AS t WHERE {} IS NOT NULL ORDER BY t.fid"
            " LIMIT 5000001"
        ).format(x_value, y_value, t.source, x_value)
    )
    if len(found) > 5_000_000:
        raise ToolError("There are more than 5,000,000 rows")
    ids = [row[0] for row in found]
    x = np.array([row[1] for row in found], float)
    y = np.array([row[2] for row in found], float)
    check_size(float(np.nan_to_num(np.abs(v)).max(initial=0)) for v in (x, y))
    chosen = _CURVES[curve]
    usable = np.ones(len(x), bool)
    if chosen.positive:
        usable = x > 0
        t.warn(
            int((~usable).sum()), f'in "{x_field}" are not positive and were left out'
        )
    known = usable & ~np.isnan(y)
    count = int(known.sum())
    if count > _MOST_ROWS:
        raise ToolError(f"There are more than {_MOST_ROWS:,} rows with both values")
    numbers = len(chosen.parts(np.ones(1), *(g[0] for g in chosen.grid))) + len(
        chosen.grid
    )
    different = len(np.unique(x[known]))
    if different < numbers:
        raise ToolError(
            f"This curve needs at least {numbers} rows with different values of x;"
            f" there are {different}"
        )
    low, high = float(x[known].min()), float(x[known].max())
    shift = 0.0 if chosen.positive else low
    width = high if chosen.positive else high - low
    height = float(np.abs(y[known]).max()) or 1.0
    with np.errstate(all="ignore"):
        fitted = fit(curve, (x[known] - shift) / width, y[known] / height)
        values = np.full(len(x), np.nan)
        values[usable] = fitted((x[usable] - shift) / width) * height
        constants, less = _own_units(curve, fitted, shift, width, height)
    if not np.isfinite([*constants, *values[known]]).all():
        raise ToolError("This curve cannot be fitted to the values")
    formula = chosen.text.format(*(f"{v:.8g}" for v in constants))
    if less:
        # Not the x in "exp".
        formula = re.sub(r"\bx\b", f"(x - {less:.10g})", formula)
    context.log(f"y = {formula}".replace("+ -", "- ").replace("- -", "+ "))
    rest = y[known] - values[known]
    spread = y[known] - y[known].mean()
    total = float(spread @ spread)
    if total > 0:
        context.log(f"R squared: {1 - float(rest @ rest) / total:.6f}")
    if count > numbers:
        error = math.sqrt(float(rest @ rest) / (count - numbers))
        context.log(f"Standard deviation of the differences: {error:.6g}")
    table, _ = stage(
        t.ws,
        ["bigint", "double precision"],
        (
            (fid, v if math.isfinite(v) and abs(v) < 1e300 else None)
            for fid, v in zip(ids, values.tolist(), strict=True)
        ),
    )
    difference = unique_name("difference", {"fid", "geom", name, *t.names})
    return t.store(
        {name: sql.SQL("s.c1"), difference: sql.SQL("({} - s.c1)").format(y_value)},
        joins=sql.SQL(" LEFT JOIN {} AS s ON s.c0 = t.fid").format(table),
    )
