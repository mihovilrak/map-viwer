"""Interpolation and density: variograms, kriging, and comparing methods."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.spatial import KDTree

from mapviewer.context import RunContext
from mapviewer.data import Raster, Report, ReportChart, ReportTable, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _kriging as kr
from mapviewer.library import _relations as r
from mapviewer.library._raster import (
    BAND,
    Grid,
    metric_grid,
    open_all,
    open_raster,
    read_points,
)
from mapviewer.library._sites import (
    MAX_CELLS,
    Indexes,
    Numbers,
    Sites,
    Surface,
    draw,
    natural_surface,
    radial_surface,
    read_only,
    read_sites,
)
from mapviewer.library.interpolation import CELL_SIZE, FIELD, MARGIN, POINTS, RESULT
from mapviewer.library.interpolation_surfaces import cubic_surface, linear_surface
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

AUTOMATIC = "automatic"
MODEL = Param(
    "model",
    "choice",
    AUTOMATIC,
    choices=(AUTOMATIC, *kr.MODELS),
    help='How the difference between values grows with distance. "automatic" takes the'
    ' one that fits best; "Variogram" shows it',
)
NUGGET = Param(
    "nugget",
    "number",
    None,
    minimum=0,
    maximum=1e100,
    help="Half of the mean square difference between values at nearly the same place,"
    " such as measuring errors. Fitted if empty",
)
SILL = Param(
    "sill",
    "number",
    None,
    minimum=0,
    maximum=1e100,
    help="Half of the mean square difference far apart, with the nugget. Fitted if"
    " empty",
)
RANGE = Param(
    "range",
    "number",
    None,
    minimum=1e-6,
    maximum=1e8,
    help="Metres from which values have nothing to do with each other. Fitted if empty",
)
VARIOGRAM = (MODEL, NUGGET, SILL, RANGE)
NEIGHBOURS = Param(
    "neighbours",
    "integer",
    24,
    minimum=2,
    maximum=500,
    help="How many of the nearest points are used for each cell",
)
ERRORS = Param(
    "errors",
    "boolean",
    True,
    help="Add a second band with the standard error of each cell",
)
BANDS = ("Estimate", "Standard error")
_WORK = 1.5e12


def _choose(
    context: RunContext,
    places: Numbers,
    values: Numbers,
    model: str,
    nugget: float | None,
    sill: float | None,
    reach: float | None,
) -> kr.Variogram:
    """Fit what the user left open, and write the variogram to the log."""
    if len(values) > kr.MAX_SAMPLE:
        context.log(f"The variogram is taken from {kr.MAX_SAMPLE:,} of the points")
    chosen = kr.fit(
        kr.measure(places, values),
        None if model == AUTOMATIC else model,
        nugget,
        sill,
        reach,
    )
    context.log(
        f"Variogram: {chosen.model}, nugget {chosen.nugget:.4g}, sill"
        f" {chosen.sill:.4g}, range {chosen.reach:.4g} m"
    )
    return chosen


def _krige(
    context: RunContext,
    sites: Sites,
    grid: Grid,
    kriging: kr.Kriging,
    errors: bool,
    name: str,
    *,
    limits: tuple[float, float] | None = None,
    base: Surface | None = None,
) -> Raster:
    """Calculate a kriging surface, with an optional band for the errors.

    Args:
        context: Context of the run.
        sites: Gives the middle.
        grid: Cells of the result.
        kriging: The method.
        errors: Add the band.
        name: Name for the user.
        limits: Lowest and highest value of the estimate.
        base: Added to the estimate.
    """
    whole = kriging.count == len(kriging.values)
    each = (kriging.count + 10) ** (2 if whole else 3)
    if grid.cells * each > _WORK:
        raise ToolError(
            f"{grid.cells:,} cells with {kriging.count} points each would take too"
            " long; choose larger cells or fewer neighbours"
        )
    step = max(1, 4_000_000 // (kriging.count + 10) ** 2)

    def surface(places: Numbers) -> Numbers:
        found = []
        for low in range(0, len(places), step):
            context.check_cancelled()
            found.append(kriging(places[low : low + step]))
        value, error = (np.concatenate(part) for part in zip(*found, strict=True))
        if limits is not None:
            value = value.clip(*limits)
        if base is not None:
            value = value + base(places)
            error = np.where(np.isfinite(value), error, np.nan)
        return np.stack([value, error]) if errors else value

    bands = BANDS if errors else BANDS[:1]
    return draw(context, sites, grid, surface, name, bands=bands, size=128)


@tools.tool(
    "ordinary_kriging",
    "Ordinary kriging",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[FIELD, CELL_SIZE, MARGIN, *VARIOGRAM, NEIGHBOURS, ERRORS],
)
def ordinary_kriging(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    model: str,
    nugget: float | None,
    sill: float | None,
    range: float | None,
    neighbours: int,
    errors: bool,
) -> Raster:
    """Estimate values between points, and how large the error may be.

    First the tool looks at how much values differ at each distance (the variogram).
    From that follow the weights of the nearest points for each cell, with the smallest
    expected error. The surface goes through the points; with a nugget, it jumps there.
    The mean of the values should be about the same everywhere: use "Universal kriging"
    if there is a trend. The second band is in the unit of the values; about 2 of 3
    true values are within one standard error. The raster is in the system of the
    points if that is projected in metres, otherwise in the UTM zone in their middle.
    """
    sites, grid = read_sites(context, points, field, cell_size, margin, 3)
    sites.need_change()
    variogram = _choose(context, sites.places, sites.values, model, nugget, sill, range)
    kriging = kr.Kriging(sites.places, sites.values, variogram, neighbours)
    name = f"{r.label(points, 'Points')} {field} kriging"
    return _krige(context, sites, grid, kriging, errors, name)


@tools.tool(
    "universal_kriging",
    "Universal kriging",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        FIELD,
        CELL_SIZE,
        MARGIN,
        Param(
            "trend",
            "choice",
            "plane",
            choices=("plane", "curved"),
            help="Shape of the trend: rising evenly in one direction, or a curved"
            " surface",
        ),
        *VARIOGRAM,
        NEIGHBOURS,
        ERRORS,
    ],
)
def universal_kriging(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    trend: str,
    model: str,
    nugget: float | None,
    sill: float | None,
    range: float | None,
    neighbours: int,
    errors: bool,
) -> Raster:
    """Estimate values between points if they rise or fall across the area.

    Works like "Ordinary kriging", but the weights also follow a trend, such as falling
    temperatures from south to north. The variogram is taken from what is left after a
    trend was fitted to all points. Beyond the points, the trend goes on, so do not use
    a large margin. The second band is the standard error. The raster is in the system
    of the points if that is projected in metres, otherwise in the UTM zone in their
    middle.
    """
    order = 1 if trend == "plane" else 2
    fewest = 5 if order == 1 else 8
    sites, grid = read_sites(context, points, field, cell_size, margin, fewest)
    sites.need_area()
    sites.need_change()
    terms = kr.trend(order, float(np.abs(sites.places).max()))
    rest, _, _ = _regress(terms(sites.places), sites.values)
    if _is_nothing(rest, sites.values):
        # The trend explains everything; any variogram gives the same estimate.
        context.log("The trend goes through all points")
        variogram = kr.Variogram(
            kr.SPHERICAL, 0, max(rest.var(), 1e-12 * sites.values.var()), sites.spacing
        )
    else:
        variogram = _choose(context, sites.places, rest, model, nugget, sill, range)
    kriging = kr.Kriging(sites.places, sites.values, variogram, neighbours, terms)
    name = f"{r.label(points, 'Points')} {field} universal kriging"
    return _krige(context, sites, grid, kriging, errors, name)


def _regress(terms: Numbers, values: Numbers) -> tuple[Numbers, Numbers, int]:
    """Fit values by least squares: what is left, the numbers, and their rank."""
    matrix = np.column_stack([np.ones(len(values)), terms])
    found, _, rank, _ = np.linalg.lstsq(matrix, values)
    return values - matrix @ found, found, int(rank)


def _is_nothing(rest: Numbers, values: Numbers) -> bool:
    return bool(np.abs(rest).max() <= 1e-9 * max(np.abs(values).max(), 1e-300))


@tools.tool(
    "indicator_kriging",
    "Indicator kriging",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param("limit", "number", help="Value that is looked at"),
        CELL_SIZE,
        MARGIN,
        *VARIOGRAM,
        NEIGHBOURS,
    ],
)
def indicator_kriging(
    context: RunContext,
    points: Vector,
    field: str,
    limit: float,
    cell_size: float,
    margin: float,
    model: str,
    nugget: float | None,
    sill: float | None,
    range: float | None,
    neighbours: int,
) -> Raster:
    """Estimate how likely it is that the value of a cell is above a limit.

    For example, the probability that soil is polluted more than allowed. Points above
    the limit count as 1 and the others as 0, and these numbers are interpolated with
    "Ordinary kriging". The variogram settings are about these numbers, whose sill is
    at most about 0.25. Results are from 0 to 1. Unlike with other methods, a few very
    high values do no harm. The raster is in the system of the points if that is
    projected in metres, otherwise in the UTM zone in their middle.
    """
    sites, grid = read_sites(context, points, field, cell_size, margin, 3)
    above = (sites.values > limit).astype(float)
    if np.ptp(above) == 0:
        raise ToolError(
            f"All values are {'above' if above[0] else 'at or below'} {limit:g};"
            " choose another limit"
        )
    variogram = _choose(context, sites.places, above, model, nugget, sill, range)
    kriging = kr.Kriging(sites.places, above, variogram, neighbours)
    name = f"{r.label(points, 'Points')} {field} above {limit:g}"
    return _krige(context, sites, grid, kriging, False, name, limits=(0, 1))


@tools.tool(
    "regression_kriging",
    "Regression kriging",
    inputs=[
        POINTS,
        Port(
            "rasters",
            "raster",
            many=True,
            help="Rasters that the values depend on, such as heights",
        ),
    ],
    outputs=[RESULT],
    params=[FIELD, BAND, *VARIOGRAM, NEIGHBOURS, ERRORS],
)
def regression_kriging(
    context: RunContext,
    points: Vector,
    rasters: list[Raster],
    field: str,
    band: int,
    model: str,
    nugget: float | None,
    sill: float | None,
    range: float | None,
    neighbours: int,
    errors: bool,
) -> Raster:
    """Estimate values between points with the help of rasters that explain them.

    For example, rain that depends on the height. First, the values are explained by the
    rasters as well as possible (linear regression); the log shows the formula and which
    part it explains. What is left at the points is interpolated with "Ordinary
    kriging" and added. The result has the cells of the first raster, or of its UTM zone
    if it is not projected in metres; cells where a raster is empty stay empty. The
    second band is the standard error of the kriging alone, without that of the
    regression.
    """
    ws = Workspace.of(context)
    with open_raster(rasters[0]) as reader:
        grid = metric_grid(reader.grid, context)
    grid.limit(MAX_CELLS)
    with open_all(rasters, context, "bilinear", grid) as readers:
        for reader in readers:
            reader.check_band(band)
        found = read_points(ws, context, points, grid.crs, field)
        fewest = len(readers) + 3
        sites = Sites.of(context, found, fewest)
        sites.need_change()

        def explain(places: Numbers, *, smooth: bool = True) -> Numbers:
            xs, ys = (places + sites.middle).T
            return np.column_stack([x.at(band, xs, ys, smooth) for x in readers])

        known = explain(sites.places)
        use = np.isfinite(known).all(axis=1)
        if not use.all():
            context.log(
                f"{int((~use).sum())} points are on empty cells or outside of a raster"
                " and are not used",
                "warning",
            )
        if use.sum() < fewest:
            raise ToolError(f"At least {fewest} points on all rasters are needed")
        places, values, known = sites.places[use], sites.values[use], known[use]
        middle, spread = known.mean(axis=0), known.std(axis=0)
        same = spread <= 1e-12 * np.abs(middle)
        flat = [x.name for x, s in zip(readers, same, strict=True) if s]
        if flat:
            raise ToolError(f"{flat[0]} has the same value at all points")
        rest, numbers, rank = _regress((known - middle) / spread, values)
        if rank < len(numbers):
            raise ToolError("Two of the rasters say the same; leave one out")
        slopes = numbers[1:] / spread
        base = float(numbers[0] - middle @ slopes)
        text = "".join(
            f" {'+' if s >= 0 else '-'} {abs(s):.4g} * {x.name}"
            for s, x in zip(slopes, readers, strict=True)
        )
        change = values.var()
        part = 1 - rest.var() / change if change else 1.0
        context.log(f"{field} = {base:.4g}{text}; this explains {part:.0%}")
        if _is_nothing(rest, values):
            rest = np.zeros(len(rest))
            variogram = kr.Variogram(kr.SPHERICAL, 0, 1e-24, sites.spacing)
        else:
            variogram = _choose(context, places, rest, model, nugget, sill, range)
        kriging = kr.Kriging(places, rest, variogram, neighbours)

        def fitted(spots: Numbers) -> Numbers:
            return base + explain(spots) @ slopes

        name = f"{r.label(points, 'Points')} {field} regression kriging"
        return _krige(context, sites, grid, kriging, errors, name, base=fitted)


@tools.tool(
    "variogram",
    "Variogram",
    inputs=[POINTS],
    outputs=[Port("result", "report")],
    params=[
        FIELD,
        Param(
            "classes",
            "integer",
            15,
            minimum=3,
            maximum=100,
            help="Number of classes of distance",
        ),
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=1e-6,
            help="Compare points up to this distance, in metres; half of the largest"
            " distance if empty",
        ),
        *VARIOGRAM,
    ],
)
def variogram(
    context: RunContext,
    points: Vector,
    field: str,
    classes: int,
    maximum_distance: float | None,
    model: str,
    nugget: float | None,
    sill: float | None,
    range: float | None,
) -> Report:
    """Show how much values differ at each distance, and fit a model for kriging.

    All pairs of points are sorted into classes by distance. The chart shows half of the
    mean square difference of each class, and the model. Values near each other are
    alike if it starts low and rises: the height at the start is the nugget, the level
    at the end the sill, and the distance where it is reached the range. If it is flat,
    distance does not matter, and interpolation makes no sense. With more than 2,000
    points, 2,000 of them are compared.
    """
    sites = read_only(context, points, field, 3)
    sites.need_change()
    if len(sites.values) > kr.MAX_SAMPLE:
        context.log(f"{kr.MAX_SAMPLE:,} of the points are compared")
    lags = kr.measure(sites.places, sites.values, classes, maximum_distance)
    chosen = kr.fit(lags, None if model == AUTOMATIC else model, nugget, sill, range)
    line = chosen(lags.distance)
    weight = lags.pairs / lags.pairs.sum()
    return Report(
        values={
            "Points": len(sites.values),
            "Pairs": int(lags.pairs.sum()),
            "Model": chosen.model,
            "Nugget": chosen.nugget,
            "Sill": chosen.sill,
            "Range (m)": chosen.reach,
            "Nugget / sill": chosen.nugget / chosen.sill if chosen.sill else None,
            "Mean error of the model": float(
                np.sqrt((weight * (line - lags.difference) ** 2).sum())
            ),
        },
        tables=[
            ReportTable(
                "Classes",
                ["Distance (m)", "Pairs", "Half mean square difference", "Model"],
                [
                    [distance, int(pairs), difference, fitted]
                    for distance, pairs, difference, fitted in zip(
                        lags.distance.tolist(),
                        lags.pairs.tolist(),
                        lags.difference.tolist(),
                        line.tolist(),
                        strict=True,
                    )
                ],
            )
        ],
        charts=[
            ReportChart(
                f"Variogram of {field}",
                "scatter",
                [round(d, 3) for d in lags.distance.tolist()],
                {"Measured": lags.difference.tolist(), "Model": line.tolist()},
            )
        ],
    )


# --- comparing methods

_NEAR = 60
"""Points used to repeat a method without one of them."""

Method = Callable[[Sites, Numbers], Numbers]


def _nearest(sites: Sites, place: Numbers) -> Numbers:
    return sites.values[KDTree(sites.places).query(place)[1]]


def _inverse_distance(sites: Sites, place: Numbers) -> Numbers:
    away, near = KDTree(sites.places).query(place, k=min(12, len(sites.values)))
    weights = 1 / np.maximum(away.reshape(1, -1), 1e-9) ** 2
    return (sites.values[near.reshape(1, -1)] * weights).sum(axis=1) / weights.sum()


def _over_triangles(function: Callable[[Sites], Surface]) -> Method:
    def method(sites: Sites, place: Numbers) -> Numbers:
        sites.need_area()
        return function(sites)(place)

    return method


METHODS: dict[str, Method] = {
    "Nearest neighbour": _nearest,
    "Inverse distance weighting": _inverse_distance,
    "Linear (TIN)": _over_triangles(linear_surface),
    "Cubic": _over_triangles(cubic_surface),
    "Natural neighbour": _over_triangles(natural_surface),
    "Thin plate spline": _over_triangles(
        lambda sites: radial_surface(sites, "thin plate", _NEAR)
    ),
}


@tools.tool(
    "interpolation_cross_validation",
    "Interpolation cross-validation",
    inputs=[POINTS],
    outputs=[Port("result", "report")],
    params=[
        FIELD,
        Param(
            "sample",
            "integer",
            500,
            minimum=1,
            maximum=5000,
            help="Test this many points, chosen at random; all if there are fewer",
        ),
        Param(
            "seed",
            "integer",
            None,
            minimum=0,
            help="Number to get the same random choice again",
        ),
        *VARIOGRAM,
    ],
)
def interpolation_cross_validation(
    context: RunContext,
    points: Vector,
    field: str,
    sample: int,
    seed: int | None,
    model: str,
    nugget: float | None,
    sill: float | None,
    range: float | None,
) -> Report:
    """Find out which interpolation method suits the points best.

    Each point is left out once, and its value is estimated from the others with every
    method: nearest neighbour, inverse distance weighting with 12 points and a power of
    2, linear, cubic, natural neighbour, thin plate spline and ordinary kriging. The
    report compares the estimates with the true values. The best method has the smallest
    root mean square error; a mean error far from 0 means that estimates are too high or
    too low in general.

    Methods with triangles have no value for points on the outline. So that the
    comparison is fair, the errors are those of the points that all methods can
    estimate. Methods use the 60 nearest points; kriging uses 24, and a variogram of
    all points with the settings given here.
    """
    sites = read_only(context, points, field, 5)
    sites.need_area()
    sites.need_change()
    chosen = np.arange(len(sites.values))
    if sample < len(chosen):
        random = np.random.default_rng(r.random_seed(context, seed))
        chosen = np.sort(random.choice(chosen, sample, replace=False))
        context.log(f"{sample:,} of {len(sites.values):,} points are tested")
    shape = _choose(context, sites.places, sites.values, model, nugget, sill, range)
    errors = _leave_out(context, sites, shape, chosen)
    fair = np.isfinite(np.column_stack(list(errors.values()))).all(axis=1)
    if not fair.any():
        raise ToolError(
            "No point can be estimated with all methods; the points are all on their"
            " outline"
        )
    rows = []
    for name, error in errors.items():
        own = error[fair]
        rows.append(
            [
                name,
                float(np.sqrt((own**2).mean())),
                float(np.abs(own).mean()),
                float(own.mean()),
                float(np.abs(own).max()),
                int(np.isfinite(error).sum()),
            ]
        )
    rows.sort(key=lambda row: row[1])
    return Report(
        values={
            "Best method": rows[0][0],
            "Points tested": len(chosen),
            "Points compared": int(fair.sum()),
            "Standard deviation of the values": float(sites.values.std(ddof=1)),
        },
        tables=[
            ReportTable(
                "Errors",
                [
                    "Method",
                    "Root mean square error",
                    "Mean absolute error",
                    "Mean error",
                    "Largest error",
                    "Points with an estimate",
                ],
                rows,
            )
        ],
        charts=[
            ReportChart(
                "Root mean square error",
                "bar",
                [row[0] for row in rows],
                {"Root mean square error": [row[1] for row in rows]},
            )
        ],
    )


def _leave_out(
    context: RunContext, sites: Sites, shape: kr.Variogram, chosen: Indexes
) -> dict[str, Numbers]:
    """Return the error of each method at points that were left out."""
    count = min(_NEAR + 1, len(sites.values))
    _, near = KDTree(sites.places).query(sites.places[chosen], k=count)
    methods: Sequence[str] = [*METHODS, "Ordinary kriging"]
    found = {name: np.full(len(chosen), np.nan) for name in methods}
    for row, (point, others) in enumerate(zip(chosen.tolist(), near, strict=True)):
        context.progress(0.1 + 0.9 * row / len(chosen))
        others = others[others != point]
        rest = Sites(sites.places[others], sites.values[others], sites.middle)
        place = sites.places[[point]]
        for name in methods:
            try:
                value: Any = (
                    METHODS[name](rest, place)
                    if name in METHODS
                    else kr.Kriging(rest.places, rest.values, shape, 24)(place)[0]
                )
            except ToolError:
                # The others are on one line, for example.
                continue
            found[name][row] = value[0] - sites.values[point]
    return found
