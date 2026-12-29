"""Interpolation and density: smooth surfaces through measured points."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.interpolate import (
    CloughTocher2DInterpolator,
    LinearNDInterpolator,
    SmoothBivariateSpline,
)
from scipy.spatial import QhullError

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library._raster import Points, read_shapes
from mapviewer.library._sites import (
    KERNELS,
    MAX_CELLS,
    Numbers,
    Sites,
    Surface,
    draw,
    natural_surface,
    radial_surface,
    read_sites,
)
from mapviewer.library.interpolation import CELL_SIZE, FIELD, MARGIN, POINTS, RESULT
from mapviewer.library.raster_management import grid_for
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

NEIGHBOURS = Param(
    "neighbours",
    "integer",
    50,
    minimum=3,
    maximum=1000,
    help="How many of the nearest points are used for each cell. If there are no more"
    " points than this, all are used, which gives the smoothest surface",
)
SMOOTHING = Param(
    "smoothing",
    "number",
    0,
    minimum=0,
    maximum=1e6,
    help="0: the surface goes through the points. Larger numbers, such as 0.1 or 1,"
    " make it smoother, for values with errors",
)
_WORK = 2e10


def _name(points: Vector, field: str, what: str) -> str:
    return f"{points.name or 'Points'} {field} {what}"


def _check_work(sites: Sites, cells: int, neighbours: int) -> None:
    """Stop if the cells would take too long."""
    count = min(neighbours, len(sites.values))
    # With fewer neighbours than points, equations are solved for many cells.
    each = count if count == len(sites.values) else count * (10 + count / 5)
    if cells * each > _WORK:
        raise ToolError(
            f"{cells:,} cells with {count} points each would take too long; choose"
            " larger cells or fewer neighbours"
        )


def _radial(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    neighbours: int,
    smoothing: float,
    kernel: str,
    width: float,
    what: str,
) -> Raster:
    sites, grid = read_sites(context, points, field, cell_size, margin, 3)
    sites.need_area()
    _check_work(sites, grid.cells, neighbours)
    surface = radial_surface(sites, kernel, neighbours, smoothing, width)
    return draw(context, sites, grid, surface, _name(points, field, what), size=128)


@tools.tool(
    "thin_plate_spline",
    "Thin plate spline",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[FIELD, CELL_SIZE, MARGIN, NEIGHBOURS, SMOOTHING],
)
def thin_plate_spline(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    neighbours: int,
    smoothing: float,
) -> Raster:
    """Calculate the surface through the points that bends least, like a metal sheet.

    Suits values that change smoothly, such as air temperature. The surface can get
    higher or lower than all points, mostly where there are none and at the edge. With
    many points, only the nearest ones are used for each cell, and small steps can
    appear; use more neighbours then. The raster is in the system of the points if that
    is projected in metres, otherwise in the UTM zone in their middle.
    """
    return _radial(
        context,
        points,
        field,
        cell_size,
        margin,
        neighbours,
        smoothing,
        "thin plate",
        1,
        "thin plate spline",
    )


@tools.tool(
    "radial_basis_functions",
    "Radial basis functions",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        FIELD,
        CELL_SIZE,
        MARGIN,
        Param(
            "kernel",
            "choice",
            "multiquadric",
            choices=tuple(KERNELS),
            help="Shape of the influence of a point. Linear, thin plate, cubic and"
            " quintic get smoother in this order; the others have a width",
        ),
        Param(
            "width",
            "number",
            1,
            minimum=0.01,
            maximum=100,
            help="Width of the last four kernels, as a multiple of the usual distance"
            " between points. Wider is smoother, but very wide ones cannot be solved",
        ),
        NEIGHBOURS,
        SMOOTHING,
    ],
)
def radial_basis_functions(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    kernel: str,
    width: float,
    neighbours: int,
    smoothing: float,
) -> Raster:
    """Calculate a surface through the points as a sum of simple functions.

    There is one function around each point, and their heights are chosen so that the
    sum goes through all points. The surface can get higher or lower than all points.
    With many points, only the nearest ones are used for each cell. The raster is in the
    system of the points if that is projected in metres, otherwise in the UTM zone in
    their middle.
    """
    return _radial(
        context,
        points,
        field,
        cell_size,
        margin,
        neighbours,
        smoothing,
        kernel,
        width,
        f"{kernel} functions",
    )


@tools.tool(
    "cubic_interpolation",
    "Cubic interpolation",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[FIELD, CELL_SIZE],
)
def cubic_interpolation(
    context: RunContext, points: Vector, field: str, cell_size: float
) -> Raster:
    """Join the points to triangles, and lay a smooth surface through their corners.

    There are no edges between the triangles, unlike with "Linear interpolation (TIN)".
    The surface can get a little higher or lower than the points. Cells outside of all
    triangles stay empty. The raster is in the system of the points if that is projected
    in metres, otherwise in the UTM zone in their middle.
    """
    sites, grid = read_sites(context, points, field, cell_size, 0, 3)
    sites.need_area()
    return draw(
        context, sites, grid, cubic_surface(sites), _name(points, field, "cubic")
    )


def cubic_surface(sites: Sites) -> Surface:
    """Return a smooth surface over the triangles between the points."""
    scale = sites.spacing
    try:
        found = CloughTocher2DInterpolator(sites.places / scale, sites.values)
    except QhullError:
        raise ToolError("The points cannot be joined to triangles") from None
    return lambda places: found(places / scale)


def linear_surface(sites: Sites) -> Surface:
    """Return flat triangles between the points."""
    scale = sites.spacing
    try:
        found = LinearNDInterpolator(sites.places / scale, sites.values)
    except QhullError:
        raise ToolError("The points cannot be joined to triangles") from None
    return lambda places: found(places / scale)


@tools.tool(
    "natural_neighbour",
    "Natural neighbour",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[FIELD, CELL_SIZE],
)
def natural_neighbour(
    context: RunContext, points: Vector, field: str, cell_size: float
) -> Raster:
    """Average the points around each cell, weighted by the area they would lose.

    Each point has an area that is nearer to it than to the others. If a cell were a
    point too, it would take a part of the areas of its neighbours; the size of each
    part is the weight (Sibson's method). The surface goes through the points, never
    gets higher or lower than them, and needs no settings, also if points are spread
    unevenly. Cells outside of the outline of the points stay empty. The raster is in
    the system of the points if that is projected in metres, otherwise in the UTM zone
    in their middle.
    """
    sites, grid = read_sites(context, points, field, cell_size, 0, 3)
    sites.need_area()
    return draw(
        context,
        sites,
        grid,
        natural_surface(sites),
        _name(points, field, "natural neighbour"),
    )


@tools.tool(
    "bivariate_spline",
    "Bivariate spline",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        FIELD,
        CELL_SIZE,
        Param(
            "error",
            "number",
            1,
            minimum=0,
            maximum=1e100,
            help="How far the surface may be from the points, as the root of the mean"
            " square, in the unit of the values. Larger is smoother",
        ),
        Param(
            "degree",
            "integer",
            3,
            minimum=1,
            maximum=5,
            help="1 for straight pieces, 3 for a smooth surface",
        ),
    ],
)
def bivariate_spline(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    error: float,
    degree: int,
) -> Raster:
    """Fit a smooth surface that stays within an error of the points.

    The surface is made of as few pieces as the error allows, so it shows the general
    shape and leaves out noise. It covers the rectangle around the points; far from any
    point it can be wrong. The log says how close it got. At least (degree + 1) squared
    points are needed, 16 for degree 3. The raster is in the system of the points if
    that is projected in metres, otherwise in the UTM zone in their middle.
    """
    fewest = (degree + 1) ** 2
    sites, grid = read_sites(context, points, field, cell_size, 0, fewest)
    sites.need_area()
    size = np.abs(sites.places).max(axis=0)
    middle, spread = sites.values.mean(), max(float(np.ptp(sites.values)), 1e-300)
    x, y = (sites.places / size).T
    allowed = len(x) * (error / spread) ** 2
    try:
        with warnings.catch_warnings(record=True) as problems:
            warnings.simplefilter("always")
            spline = SmoothBivariateSpline(
                x,
                y,
                (sites.values - middle) / spread,
                bbox=[-1, 1, -1, 1],
                kx=degree,
                ky=degree,
                s=allowed,
            )
    except ValueError:
        raise ToolError(
            "No surface can be fitted to these points; use a larger error"
        ) from None

    def surface(places: Numbers) -> Numbers:
        east, north = np.clip(places / size, -1, 1).T
        return spline.ev(east, north) * spread + middle

    away = surface(sites.places) - sites.values
    reached = float(np.sqrt((away**2).mean()))
    if not np.isfinite(reached):
        raise ToolError("No surface can be fitted to these points; use a larger error")
    context.log(f"The surface is {reached:.4g} away from the points on average")
    if problems and reached > error * 1.01:
        context.log("It could not get as close as wanted", "warning")
    return draw(context, sites, grid, surface, _name(points, field, "spline"))


@tools.tool(
    "topographic_surface_from_contours",
    "Topographic surface from contours",
    inputs=[Port("contours", "vector", help="Contour lines")],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Number field of the lines with their height"),
        CELL_SIZE,
        Param(
            "method",
            "choice",
            "straight",
            choices=("straight", "smooth"),
            help='"straight": even slopes between two lines, and flat hilltops.'
            ' "smooth": rounded shapes, and hilltops a little above the highest line',
        ),
    ],
)
def topographic_surface_from_contours(
    context: RunContext, contours: Vector, field: str, cell_size: float, method: str
) -> Raster:
    """Make an elevation raster from contour lines.

    Points along the lines, one for each cell, are joined to triangles, and the height
    is interpolated within each. Where a line bends sharply, as in valleys, triangles
    can lie between points of the same line; the ground is flat there with the method
    "straight". Cells outside of the outline of the lines stay empty. Lines without a
    height are left out. The raster is in the system of the lines if that is projected
    in metres, otherwise in the UTM zone in their middle.
    """
    r.require(contours, r.LINES, what="The contours")
    ws = Workspace.of(context)
    grid = grid_for(ws, context, contours, cell_size, 0, MAX_CELLS)
    places, heights = [], []
    skipped = count = 0
    for shape in read_shapes(ws, contours, grid.crs, field):
        kind, parts = shape.geometry["type"], shape.geometry.get("coordinates")
        if shape.value is None or not np.isfinite(shape.value) or "Line" not in kind:
            skipped += 1
            continue
        for part in parts if kind == "MultiLineString" else [parts]:
            spots = _along(np.array(part, float)[:, :2], cell_size)
            count += len(spots)
            if count > MAX_POINTS:
                raise ToolError(
                    f"The lines need more than {MAX_POINTS:,} points; choose larger"
                    " cells"
                )
            places.append(spots)
            heights.append(np.full(len(spots), shape.value))
        context.check_cancelled()
    if skipped:
        context.log(
            f"{skipped} features were left out: they are not lines or have no height",
            "warning",
        )
    if not places:
        raise ToolError(f'No line has a height in "{field}"')
    xs, ys = np.concatenate(places).T
    sites = Sites.of(context, Points([], xs, ys, np.concatenate(heights)), 3)
    sites.need_area()
    context.progress(0.1)
    surface = linear_surface(sites) if method == "straight" else cubic_surface(sites)
    return draw(context, sites, grid, surface, _name(contours, field, "surface"))


MAX_POINTS = 2_000_000


def _along(corners: Numbers, step: float) -> Numbers:
    """Return the corners of a line and points between them, for each cell."""
    length = np.hypot(*np.diff(corners, axis=0).T)
    count = np.maximum(np.ceil(length / step), 1).astype(int)
    if count.sum() > MAX_POINTS:
        return np.empty((MAX_POINTS + 1, 2))
    piece = np.repeat(np.arange(len(count)), count)
    share = np.concatenate([np.arange(n) / n for n in count])[:, None]
    spots = corners[piece] + (corners[piece + 1] - corners[piece]) * share
    return np.concatenate([spots, corners[-1:]])
