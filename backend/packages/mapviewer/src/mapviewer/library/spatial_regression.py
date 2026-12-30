"""Spatial statistics: relations between fields, and surfaces through values."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Report, ReportChart, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    MAX_NEW_FIELDS,
    RESULT,
    ROWS,
    Rows,
    check_size,
)
from mapviewer.library._raster import (
    Field,
    Layout,
    add_fields,
    read_points,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._shapes import LAYER, metric_of, transformed
from mapviewer.library.feature_preparation import NUMBER_FIELDS, number_fields
from mapviewer.library.interpolation import CELL_SIZE, MARGIN
from mapviewer.library.raster_management import grid_for
from mapviewer.library.table_statistics import f_probability, t_probability
from mapviewer.postgis import Workspace, unique_name
from mapviewer.tools import Param, Port, tools

Numbers = np.ndarray[Any, np.dtype[np.float64]]

REPORT = Port("report", "report")
ANSWER = Param("field", "field", help="Field to explain, such as a price")
CAUSES = dataclasses.replace(
    NUMBER_FIELDS,
    help="Fields that explain it, separated by commas; if empty, all other fields with"
    " numbers, except those that look like an id",
)
_MOST_ROWS = 1_000_000


def _causes(t: Rows, field: str, fields: str) -> list[str]:
    """Return the names of the fields that explain another one."""
    names = [name for name in number_fields(t, fields) if name != field]
    if not names:
        raise ToolError("Choose at least one other field with numbers")
    if len(names) > 100:
        raise ToolError("At most 100 fields are possible; choose some")
    return names


def _read(
    t: Rows, names: Sequence[str], limit: int, extra: sql.Composable | None = None
) -> tuple[list[int], Numbers]:
    """Return ids and values of the rows that have all fields.

    Args:
        t: The rows.
        names: Fields.
        limit: Most rows.
        extra: More columns of the query; rows without them are left out as well.
    """
    columns = [t.double(name) for name in names]
    if extra is not None:
        columns.append(extra)
    found = t.query(
        sql.SQL("SELECT t.fid, {} FROM {} AS t ORDER BY t.fid LIMIT {}").format(
            sql.SQL(", ").join(columns), t.source, sql.Literal(limit + 1)
        )
    )
    if len(found) > limit:
        raise ToolError(f"This tool can use at most {limit:,} rows")
    used = [row for row in found if None not in row]
    if left := len(found) - len(used):
        t.context.log(f"{left} rows with empty fields are left out", "warning")
    if not used:
        raise ToolError("No row has a value in all fields")
    data = np.array(used, float)
    check_size([float(np.abs(data[:, 1:]).max())])
    return [row[0] for row in used], data[:, 1:]


@dataclasses.dataclass(slots=True, frozen=True)
class Fit:
    """A linear regression.

    Attributes:
        coefficients: Intercept, then one for each field.
        errors: Their standard errors.
        predicted: Value of each row.
        leverage: How much each row decides about its own value, from 0 to 1.
        inflation: Variance inflation factor of each field.
    """

    coefficients: Numbers
    errors: Numbers
    predicted: Numbers
    leverage: Numbers
    inflation: Numbers


def scaled(x: Numbers, names: Sequence[str]) -> tuple[Numbers, Numbers, Numbers]:
    """Bring columns to the mean 0 and the spread 1.

    Returns:
        The new columns, and the mean and spread of each.

    Raises:
        ToolError: If all values of a column are the same.
    """
    mean, spread = x.mean(axis=0), x.std(axis=0)
    size = np.abs(x).max(axis=0)
    for name, wide, high in zip(names, spread.tolist(), size.tolist(), strict=True):
        if wide <= 1e-12 * high or not wide:
            raise ToolError(f'All values of "{name}" are the same')
    return (x - mean) / spread, mean, spread


def least_squares(x: Numbers, y: Numbers, names: Sequence[str]) -> Fit:
    """Fit a plane through values.

    Raises:
        ToolError: If there are too few rows, or fields that say the same.
    """
    n, k = x.shape
    if n < k + 2:
        raise ToolError(
            f"{n} rows are too few for {k} fields; at least {k + 2} are needed"
        )
    z, mean, spread = scaled(x, names)
    values, vectors = np.linalg.eigh(z.T @ z / n)
    if values[0] < 1e-10:
        weak = np.abs(vectors[:, 0]) > 0.05
        listed = ", ".join(f'"{n}"' for n, w in zip(names, weak, strict=True) if w)
        raise ToolError(
            "Some fields say the same, so their effects cannot be told apart:"
            f" {listed}. Leave out one of them"
        )
    basis, upper = np.linalg.qr(np.column_stack([np.ones(n), z]))
    inverse = np.linalg.inv(upper)
    slopes = inverse @ (basis.T @ y)
    predicted = basis @ (basis.T @ y)
    variance = float(((y - predicted) ** 2).sum()) / (n - k - 1)
    # From the scaled fields back to the real ones.
    back = np.diag(np.concatenate([[1.0], 1 / spread]))
    back[0, 1:] = -mean / spread
    covariance = back @ inverse @ inverse.T @ back.T * variance
    return Fit(
        back @ slopes,
        np.sqrt(np.maximum(np.diag(covariance), 0)),
        predicted,
        np.clip((basis**2).sum(axis=1), 0, 1),
        np.diag(np.linalg.inv(np.corrcoef(z.T).reshape(k, k))),
    )


def aicc(residuals: Numbers, parameters: float) -> float | None:
    """Return the corrected information criterion of Akaike.

    Args:
        residuals: Differences between real and predicted values.
        parameters: How many numbers were fitted, without the variance.
    """
    n = len(residuals)
    variance = float((residuals**2).mean())
    if variance <= 0 or n - 2 - parameters <= 0:
        return None
    return n * (
        math.log(variance)
        + math.log(math.tau)
        + (n + parameters) / (n - 2 - parameters)
    )


@tools.tool(
    "ordinary_least_squares",
    "Ordinary least squares",
    inputs=[ROWS],
    outputs=[RESULT, REPORT],
    params=[ANSWER, CAUSES],
)
def ordinary_least_squares(
    context: RunContext, rows: Table, field: str, fields: str
) -> dict[str, Any]:
    """Explain a field by others with a linear regression.

    For example, the price of flats by their size and the distance to the centre. The
    result is value = intercept + a * first field + b * second field and so on, with
    the smallest sum of squared differences to the real values.

    New fields: ``predicted``, ``residual`` (real minus predicted value) and
    ``standard_residual``, the residual divided by its standard deviation: values beyond
    2.5 are unusual.

    The report has for each field:

    - the coefficient: how much the value changes if the field grows by 1 and the others
      stay the same, with its standard error
    - the p-value: the probability of a coefficient at least this far from 0 if the
      field had no effect and the residuals were independent and normal
    - the variance inflation factor: above about 7.5, the field says much the same as
      others, and its coefficient is not reliable

    R² is the share of the variation that is explained. Lower values of AICc are better
    when models for the same rows are compared. Neighbours are often alike: run "Global
    Moran's I" on the residuals; if they form clusters, the p-values are too low and a
    field is missing. Rows with empty fields are left out.
    """
    t = Rows(context, rows)
    names = _causes(t, field, fields)
    fids, data = _read(t, [field, *names], _MOST_ROWS)
    y, x = data[:, 0], data[:, 1:]
    context.progress(0.3)
    scaled(y[:, None], [field])
    fit = least_squares(x, y, names)
    n, k = x.shape
    residual = y - fit.predicted
    around = y - y.mean()
    whole, left = float(around @ around), float(residual @ residual)
    explained = 1 - left / whole
    freedom = n - k - 1
    # A perfect line leaves only rounding errors.
    perfect = left <= 1e-20 * whole
    spread = math.sqrt(left / freedom)
    below = spread * np.sqrt(np.maximum(1 - fit.leverage, 0))
    standard = np.where(below > 1e-10 * math.sqrt(whole / n), residual, np.nan)
    standard = standard / np.where(below > 0, below, 1)
    ratio = math.inf if perfect else (whole - left) / k / (left / freedom)
    listed = []
    for name, value, error, factor in zip(
        ["intercept", *names],
        fit.coefficients.tolist(),
        fit.errors.tolist(),
        [None, *fit.inflation.tolist()],
        strict=True,
    ):
        score = None if perfect or not error else value / error
        p = None if score is None else t_probability(score, freedom)
        listed.append([name, value, error, score, p, factor])
    order = np.argsort(fit.predicted, kind="stable")
    shown = order[np.linspace(0, n - 1, min(n, 1000)).astype(int)]
    report = Report(
        {
            "Explained field": field,
            "Rows used": n,
            "R²": explained,
            "Adjusted R²": 1 - (1 - explained) * (n - 1) / freedom,
            "Standard deviation of the residuals": spread,
            "AICc": None if perfect else aicc(residual, k + 1),
            "F": None if perfect else ratio,
            "P-value of the model": f_probability(ratio, k, freedom),
        },
        [
            ReportTable(
                "Coefficients",
                [
                    *("Field", "Coefficient", "Standard error", "t", "P-value"),
                    "Variance inflation",
                ],
                listed,
            )
        ],
        [
            ReportChart(
                "Residuals by predicted value",
                "scatter",
                fit.predicted[shown].tolist(),
                {"Residual": residual[shown].tolist()},
            )
        ],
    )
    result = _with_fields(
        t,
        fids,
        {
            "predicted": fit.predicted,
            "residual": residual,
            "standard_residual": standard,
        },
        "regression",
    )
    return {"result": result, "report": report}


def _with_fields(
    t: Rows,
    fids: Sequence[int],
    columns: dict[str, Numbers],
    name: str,
    whole: Sequence[str] = (),
) -> Any:
    """Copy the rows with new number fields; NaN is stored as empty.

    Args:
        t: The rows.
        fids: Ids of the rows with values.
        columns: Values by the name of the field.
        name: Put after the name of the rows.
        whole: Fields with whole numbers.
    """
    if len(columns) > MAX_NEW_FIELDS:
        raise ToolError(f"There would be more than {MAX_NEW_FIELDS} new fields")
    fields: list[Field] = []
    taken: set[str] = set()
    for column in columns:
        kind = "integer" if column in whole else "double precision"
        fields.append((unique_name(column, taken), kind))
        taken.add(fields[-1][0])
    values = [
        [
            None if not math.isfinite(v) else int(v) if title in whole else v
            for v in column.tolist()
        ]
        for title, column in columns.items()
    ]
    return add_fields(
        t.ws,
        t.context,
        t.data,
        fields,
        zip(fids, *values, strict=True),
        name=f"{t.data.name or 'Rows'} {name}",
        geometry=isinstance(t.data, Vector),
    )


# --- geographically weighted

_MOST_PLACES = 5000


@dataclasses.dataclass(slots=True, frozen=True)
class LocalFit:
    """A regression for each place.

    Attributes:
        coefficients: By place; the intercept first.
        predicted: Value at each place.
        explained: Local R², NaN if the values around do not vary.
        parameters: How many numbers this is worth (trace of the hat matrix).
    """

    coefficients: Numbers
    predicted: Numbers
    explained: Numbers
    parameters: float


def local_fits(
    xy: Numbers, x: Numbers, y: Numbers, neighbours: int, tick: Callable[[], None]
) -> LocalFit | None:
    """Fit a regression at each place, with the nearest places counting most.

    The weights fall from 1 at the place itself to 0 at the last of the neighbours
    (bisquare kernel).

    Returns:
        The result; ``None`` if a place has too few neighbours that differ.
    """
    n = len(xy)
    a = np.column_stack([np.ones(n), x])
    coefficients = np.empty(a.shape)
    predicted, explained = np.empty((2, n))
    trace = 0.0
    for place in range(n):
        if place % 200 == 0:
            tick()
        away = np.hypot(*(xy - xy[place]).T)
        reach = np.partition(away, neighbours - 1)[neighbours - 1]
        near = np.flatnonzero(away < reach)
        weights = (1 - (away[near] / reach) ** 2) ** 2 if reach > 0 else near * 0.0
        part = a[near] * weights[:, None]
        square = part.T @ a[near]
        if len(near) < a.shape[1] or np.linalg.cond(square) > 1e12:
            return None
        inverse = np.linalg.inv(square)
        slopes = inverse @ (part.T @ y[near])
        coefficients[place] = slopes
        predicted[place] = a[place] @ slopes
        trace += float(a[place] @ inverse @ a[place])  # its own weight is 1
        middle = weights @ y[near] / weights.sum()
        whole = float(weights @ (y[near] - middle) ** 2)
        left = float(weights @ (y[near] - a[near] @ slopes) ** 2)
        explained[place] = 1 - left / whole if whole > 0 else math.nan
    return LocalFit(coefficients, predicted, explained, trace)


@tools.tool(
    "geographically_weighted_regression",
    "Geographically weighted regression",
    inputs=[LAYER],
    outputs=[Port("result", "vector"), REPORT],
    params=[
        ANSWER,
        CAUSES,
        Param(
            "neighbours",
            "integer",
            None,
            minimum=3,
            maximum=_MOST_PLACES,
            help="How many features around each one to use, itself included; if empty,"
            " the number with the lowest AICc is searched",
        ),
    ],
)
def geographically_weighted_regression(
    context: RunContext, layer: Vector, field: str, fields: str, neighbours: int | None
) -> dict[str, Any]:
    """Explain a field by others, with a relation that differs from place to place.

    A garden may add much to the price of a house in the city, and nothing in a village.
    For each feature, a regression is made from its neighbours; the nearest ones count
    most, the last one not at all (bisquare weights).

    New fields: ``predicted``, ``residual``, ``local_r2`` (how much is explained around
    the feature, from 0 to 1), ``coef_intercept`` and ``coef_`` with the name of each
    field. Show the coefficients on a map to see where a field matters.

    Start with "Ordinary least squares": this tool is for relations that are known to
    exist. The report compares the AICc of both; GWR is better if it is lower by more
    than 3. Few neighbours give more detail, but also coefficients that only follow
    chance. Categories and fields that hardly vary nearby do not work.

    Distances are between the centres (centroids). At most 5,000 features; the search
    for the best number of neighbours takes some minutes then.
    """
    t = Rows(context, layer)
    names = _causes(t, field, fields)
    centre = sql.SQL("ST_Centroid({})").format(
        transformed(sql.SQL("t.geom"), layer.srid, metric_of(context, layer))
    )
    place = sql.SQL("ST_X({0}), ST_Y({0})").format(centre)
    fids, data = _read(t, [field, *names], _MOST_PLACES, place)
    y, raw, xy = data[:, 0], data[:, 1:-2], data[:, -2:]
    scaled(y[:, None], [field])
    x, mean, spread = scaled(raw, names)
    middle, wide = float(y.mean()), float(y.std())
    global_fit = least_squares(raw, y, names)
    n, k = x.shape
    least = k + 3
    if n < least + 1:
        raise ToolError(f"At least {least + 1} features with all fields are needed")

    def fit(count: int) -> LocalFit | None:
        return local_fits(xy, x, (y - middle) / wide, count, context.check_cancelled)

    if neighbours is not None:
        if neighbours > n:
            context.log(f"All {n} features are used as neighbours", "warning")
        count = min(neighbours, n)
        found = fit(count)
    else:
        count, found = _best(context, fit, least, n, (y - middle) / wide)
    if found is None:
        raise ToolError(
            "Around some features the fields do not vary enough; use more neighbours or"
            " fewer fields"
        )
    predicted = found.predicted * wide + middle
    residual = y - predicted
    slopes = found.coefficients[:, 1:] * wide / spread
    intercept = found.coefficients[:, 0] * wide + middle - slopes @ mean
    columns = {
        "predicted": predicted,
        "residual": residual,
        "local_r2": found.explained,
        "coef_intercept": intercept,
        **{f"coef_{name}": slopes[:, i] for i, name in enumerate(names)},
    }
    result = _with_fields(t, fids, columns, "local regression")
    whole = float(((y - middle) ** 2).sum())
    left = float((residual**2).sum())
    listed = []
    for name, local, whole_layer in zip(
        ["intercept", *names],
        [intercept, *slopes.T],
        global_fit.coefficients.tolist(),
        strict=True,
    ):
        quarters = np.percentile(local, [0, 25, 50, 75, 100]).tolist()
        listed.append([name, *quarters, whole_layer])
    report = Report(
        {
            "Explained field": field,
            "Features used": n,
            "Neighbours": count,
            "R²": 1 - left / whole,
            "AICc": aicc(residual, found.parameters),
            "AICc of ordinary least squares": aicc(y - global_fit.predicted, k + 1),
            "Effective number of parameters": found.parameters,
        },
        [
            ReportTable(
                "Coefficients",
                [
                    *("Field", "Lowest", "Lower quarter", "Median", "Upper quarter"),
                    *("Highest", "Ordinary least squares"),
                ],
                listed,
            )
        ],
    )
    return {"result": result, "report": report}


def _best(
    context: RunContext,
    fit: Callable[[int], LocalFit | None],
    least: int,
    most: int,
    y: Numbers,
) -> tuple[int, LocalFit | None]:
    """Search the number of neighbours with the lowest AICc (golden section)."""
    tried: dict[int, tuple[float, LocalFit | None]] = {}

    def score(count: int) -> float:
        if count not in tried:
            context.progress(min(0.85, 0.05 + 0.05 * len(tried)))
            found = fit(count)
            value = None
            if found is not None:
                value = aicc(y - found.predicted, found.parameters)
            tried[count] = (math.inf if value is None else value, found)
        return tried[count][0]

    low, high = least, most
    golden = (math.sqrt(5) - 1) / 2
    while high - low > 3:
        step = round(golden * (high - low))
        one, two = high - step, low + step
        if one >= two:
            one, two = low + 1, high - 1
        if score(one) < score(two):
            high = two
        else:
            low = one
    for count in range(low, high + 1):
        score(count)
    score(most)
    best = min(tried, key=lambda count: (tried[count][0], count))
    context.log(f"{best} neighbours have the lowest AICc of {len(tried)} numbers")
    return best, tried[best][1]


# --- surfaces


@tools.tool(
    "trend_surface",
    "Trend surface",
    inputs=[Port("points", "vector", help="Points with measured values")],
    outputs=[Port("result", "raster")],
    params=[
        Param("field", "field", help="Number field of the points"),
        Param(
            "order",
            "integer",
            1,
            minimum=1,
            maximum=5,
            help="1 gives a plane, 2 one bend such as a dome or a bowl, 3 two bends,"
            " and so on. Higher ones need many points and go wild at the edges",
        ),
        CELL_SIZE,
        MARGIN,
    ],
)
def trend_surface(
    context: RunContext,
    points: Vector,
    field: str,
    order: int,
    cell_size: float,
    margin: float,
) -> Raster:
    """Lay a smooth surface through values at points, which shows their general trend.

    It is a polynomial of the coordinates with the smallest squared differences, so it
    does not go through the points; the other interpolation tools do. Subtract it from
    the values to see what is special at a place.

    The log has R², the share of the variation that the surface explains. An order of 1,
    2, 3, 4 or 5 needs at least 4, 7, 11, 16 or 22 points, and better several times as
    many. Outside of the points, the surface soon has no meaning. The result is in
    metres; layers in degrees are converted to the UTM zone in their middle.
    """
    ws = Workspace.of(context)
    grid = grid_for(ws, context, points, cell_size, margin, 100_000_000)
    found = read_points(ws, context, points, grid.crs, field)
    check_size([float(np.abs(found.values).max())])
    needed = (order + 1) * (order + 2) // 2 + 1
    if len(found.fids) < needed:
        raise ToolError(
            f"{len(found.fids)} points are too few; the order {order} needs at least"
            f" {needed}"
        )
    middle = np.array([found.xs.mean(), found.ys.mean()])
    size = max(np.ptp(found.xs), np.ptp(found.ys)) / 2 or 1.0
    powers = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]

    def terms(xs: Numbers, ys: Numbers) -> list[Numbers]:
        x, y = (xs - middle[0]) / size, (ys - middle[1]) / size
        return [x**i * y**j for i, j in powers]

    a = np.column_stack(terms(found.xs, found.ys))
    centre = float(found.values.mean())
    factors, _, rank, _ = np.linalg.lstsq(a, found.values - centre, rcond=1e-9)
    if rank < len(powers):
        raise ToolError(
            "The points do not define a surface, for example because they are on one"
            " line; use a lower order or more points"
        )
    around = found.values - centre
    whole = float(around @ around)
    left = float(((around - a @ factors) ** 2).sum())
    if whole > 0:
        context.log(f"R² = {1 - left / whole:.4f}")

    def part(window: Window) -> Cells:
        rows, columns = np.arange(window[0], window[1]), np.arange(window[2], window[3])
        xs, ys = grid.centres(rows, columns)
        total = np.full((len(rows), len(columns)), centre)
        x, y = (xs - middle[0]) / size, (ys - middle[1]) / size
        for factor, (i, j) in zip(factors.tolist(), powers, strict=True):
            total += factor * np.outer(y**j, x**i)
        return total

    return write(
        ws,
        context,
        grid,
        Layout("float64"),
        part,
        name=f"{points.name or 'Points'} {field} trend",
        start=0.2,
    )


# --- fewer fields


@tools.tool(
    "principal_components_of_fields",
    "Principal components of fields",
    inputs=[ROWS],
    outputs=[RESULT, REPORT],
    params=[
        NUMBER_FIELDS,
        Param(
            "components",
            "integer",
            2,
            minimum=1,
            maximum=100,
            help="How many new fields to make; at most as many as there are fields",
        ),
        Param(
            "same_spread",
            "boolean",
            True,
            help="Bring all fields to the same spread first, so that those with large"
            " numbers do not decide alone. Turn it off only if all have the same unit",
        ),
    ],
)
def principal_components_of_fields(
    context: RunContext, rows: Table, fields: str, components: int, same_spread: bool
) -> dict[str, Any]:
    """Replace many related fields by a few that hold most of their variation.

    For example, one field "wealth" for income, size of flats and number of cars. The
    new fields ``component_1``, ``component_2`` and so on are weighted sums of the old
    ones. The first has the largest variation that is possible, and each further one
    the largest of what is left; they are not correlated with each other.

    The report has the share of the variation in each component, and the weight of each
    field in it. Fields with high weights belong together, and a negative weight works
    in the opposite direction. The sign of a component as a whole has no meaning; here,
    the largest weight is positive.

    Rows with empty fields are left out and get no values. At least two fields and three
    rows are needed.
    """
    t = Rows(context, rows)
    names = number_fields(t, fields)
    if len(names) < 2:
        raise ToolError("At least two fields with numbers are needed")
    if len(names) > 1000:
        raise ToolError("At most 1,000 fields are possible; choose some")
    if components > len(names):
        context.log(f"Only {len(names)} components are possible", "warning")
        components = len(names)
    fids, x = _read(t, names, _MOST_ROWS)
    n = len(x)
    if n < 3:
        raise ToolError("At least three rows with all fields are needed")
    z, _, spread = scaled(x, names)
    if not same_spread:
        # Together, so that very large numbers cause no overflow.
        z = z * (spread / spread.max())
    context.progress(0.3)
    values, vectors = np.linalg.eigh(z.T @ z / n)
    values, vectors = np.maximum(values[::-1], 0), vectors[:, ::-1]
    signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(len(names))])
    vectors = vectors * signs
    scores = z @ vectors[:, :components]
    unit = 1.0 if same_spread else float(spread.max())
    share = values / values.sum()
    titles = [f"component_{i}" for i in range(1, components + 1)]
    result = _with_fields(
        t,
        fids,
        {title: scores[:, i] * unit for i, title in enumerate(titles)},
        "components",
    )
    every = [f"component_{i}" for i in range(1, len(names) + 1)]
    report = Report(
        {
            "Rows used": n,
            "Fields": len(names),
            f"Share of the first {components} (%)": 100
            * float(share[:components].sum()),
        },
        [
            ReportTable(
                "Components",
                ["Component", "Variance", "Percent", "Percent so far"],
                [
                    [title, value * unit * unit, 100 * part, 100 * so_far]
                    for title, value, part, so_far in zip(
                        every,
                        values.tolist(),
                        share.tolist(),
                        np.cumsum(share).tolist(),
                        strict=True,
                    )
                ],
            ),
            ReportTable(
                "Weights",
                ["Field", *titles],
                [
                    [name, *weights]
                    for name, weights in zip(
                        names, vectors[:, :components].tolist(), strict=True
                    )
                ],
            ),
        ],
        [
            ReportChart(
                "Percent of the variation",
                "bar",
                every,
                {"Percent": (100 * share).tolist()},
            )
        ],
    )
    return {"result": result, "report": report}
