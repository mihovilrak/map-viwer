"""Measured points to interpolate between, and the math of the methods.

Coordinates are metres from the middle of the points. A place with several points has
their average, because no surface can go through different values at one place.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay, KDTree

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import check_size
from mapviewer.library._raster import (
    Grid,
    Layout,
    Points,
    layer_crs,
    read_points,
    write,
)
from mapviewer.library._raster_math import Window
from mapviewer.library.raster_management import grid_for
from mapviewer.postgis import Workspace

MAX_CELLS = 25_000_000
_SAME_LINE = 1e-7

Numbers = np.ndarray[Any, np.dtype[np.float64]]
Indexes = np.ndarray[Any, np.dtype[np.int64]]
Surface = Callable[[Numbers], Numbers]
"""Returns values at places, given as rows of x and y."""


@dataclasses.dataclass(slots=True, frozen=True)
class Sites:
    """Places with a value.

    Attributes:
        places: x and y of each, from the middle.
        values: Their values.
        middle: Coordinates of the middle in the system in metres.
    """

    places: Numbers
    values: Numbers
    middle: Numbers

    @classmethod
    def of(cls, context: RunContext, found: Points, fewest: int = 1) -> Sites:
        """Join points at the same place.

        Raises:
            ToolError: If there are too few places.
        """
        raw = np.column_stack([found.xs, found.ys])
        if not np.isfinite(raw).all():
            raise ToolError("Some points are outside of the coordinate system")
        check_size(found.values)
        middle = (raw.min(axis=0) + raw.max(axis=0)) / 2
        _, first, member = np.unique(
            raw.round(3), axis=0, return_index=True, return_inverse=True
        )
        member = member.reshape(-1)
        if len(first) < fewest:
            raise ToolError(f"Points at {fewest} or more different places are needed")
        if len(first) < len(raw):
            context.log(
                f"{len(raw) - len(first)} points share a place with others; the average"
                " is used there"
            )
        # The order of the points stays, so that results can be repeated.
        order = np.argsort(first)
        total = np.bincount(member, weights=found.values)
        values = (total / np.bincount(member))[order]
        # An average of equal numbers can differ in the last digit.
        alone = np.bincount(member)[order] == 1
        values = np.where(alone, found.values[first[order]], values)
        return cls(raw[first[order]] - middle, values, middle)

    @property
    def spacing(self) -> float:
        """Usual distance between neighbours, if they were spread evenly."""
        width, height = np.ptp(self.places, axis=0)
        count = len(self.values)
        return max(np.sqrt(width * height / count), max(width, height) / count)

    def need_area(self) -> None:
        """Stop if all points are on one line.

        Raises:
            ToolError: If they are.
        """
        away = self.places - self.places.mean(axis=0)
        sizes = np.linalg.svd(away, compute_uv=False)
        if len(sizes) < 2 or sizes[1] <= _SAME_LINE * sizes[0]:
            raise ToolError("All points are on one line; this method needs an area")

    def need_change(self) -> None:
        """Stop if all values are the same.

        Raises:
            ToolError: If they are.
        """
        if np.ptp(self.values) == 0:
            raise ToolError("All values are the same; there is nothing to interpolate")


def read_sites(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    fewest: int = 1,
) -> tuple[Sites, Grid]:
    """Read points with a value, and make a grid around them, in true metres."""
    ws = Workspace.of(context)
    grid = grid_for(ws, context, points, cell_size, margin, MAX_CELLS)
    found = read_points(ws, context, points, grid.crs, field)
    return Sites.of(context, found, fewest), grid


def read_only(
    context: RunContext, points: Vector, field: str, fewest: int = 1
) -> Sites:
    """Read points with a value, without a grid."""
    ws = Workspace.of(context)
    srid = ws.metric_srid(points)
    if srid != points.srid:
        context.log(f"Measuring in EPSG:{srid}")
    crs = layer_crs(dataclasses.replace(points, srid=srid))
    return Sites.of(context, read_points(ws, context, points, crs, field), fewest)


def draw(
    context: RunContext,
    sites: Sites,
    grid: Grid,
    surface: Surface,
    name: str,
    *,
    bands: tuple[str, ...] = ("",),
    size: int = 256,
    start: float = 0.2,
) -> Raster:
    """Calculate a surface at all cell centres.

    Args:
        context: Context of the run.
        sites: Gives the middle.
        grid: Cells of the result.
        surface: Returns the values; one row for each band if there are several.
        name: Name for the user.
        bands: Names of the bands.
        size: Cells on each side of a block.
        start: Progress before the first block.

    Raises:
        ToolError: If no cell gets a value.
    """
    filled = 0

    def cells(window: Window) -> Numbers:
        nonlocal filled
        rows, columns = np.mgrid[window[0] : window[1], window[2] : window[3]]
        xs, ys = grid.centres(rows.ravel(), columns.ravel())
        values = surface(np.column_stack([xs, ys]) - sites.middle)
        filled += int(np.isfinite(values).sum())
        return values.reshape(*((len(bands),) if len(bands) > 1 else ()), *rows.shape)

    result = write(
        Workspace.of(context),
        context,
        grid,
        Layout("float32", descriptions=bands),
        cells,
        name=name,
        size=size,
        start=start,
    )
    if not filled:
        raise ToolError("No cell got a value; check the settings and the points")
    return result


# --- radial basis functions

KERNELS = {
    "thin plate": "thin_plate_spline",
    "linear": "linear",
    "cubic": "cubic",
    "quintic": "quintic",
    "gaussian": "gaussian",
    "multiquadric": "multiquadric",
    "inverse multiquadric": "inverse_multiquadric",
    "inverse quadratic": "inverse_quadratic",
}


def radial_surface(
    sites: Sites,
    kernel: str,
    neighbours: int,
    smoothing: float = 0,
    width: float = 1,
) -> Surface:
    """Return a surface of radial basis functions.

    Args:
        sites: The points.
        kernel: One of :data:`KERNELS`.
        neighbours: Most points used for each place.
        smoothing: 0 goes through the points.
        width: Width of bell-shaped kernels, as a multiple of the usual spacing.

    Raises:
        ToolError: If the points do not allow it.
    """
    scale = sites.spacing
    middle, spread = sites.values.mean(), max(float(np.ptp(sites.values)), 1e-300)
    count = len(sites.values)
    message = (
        "The surface cannot be calculated from these points; use more neighbours,"
        " another kernel or some smoothing"
    )
    try:
        found = RBFInterpolator(
            sites.places / scale,
            (sites.values - middle) / spread,
            neighbors=neighbours if neighbours < count else None,
            smoothing=smoothing,
            kernel=KERNELS[kernel],
            epsilon=1 / width,
        )
    except (np.linalg.LinAlgError, ValueError):
        raise ToolError(message) from None

    def surface(places: Numbers) -> Numbers:
        try:
            return found(places / scale) * spread + middle
        except np.linalg.LinAlgError:
            raise ToolError(message) from None

    return surface


# --- natural neighbours


def natural_surface(sites: Sites) -> Surface:
    """Return Sibson's natural neighbour interpolation.

    If a place became one of the points, its Voronoi cell would take a part of the
    cells of its neighbours. These parts are the weights. The triangles whose circle
    holds the place are found first, for all places at once; then the area of each
    part follows from the centres of these circles and of those through the place and
    the outer edges of the triangles.
    """
    scale = sites.spacing
    points = sites.places / scale
    mesh = Delaunay(points)
    corners = points[mesh.simplices]
    centres = _circle_centres(corners[:, 0], corners[:, 1], corners[:, 2])
    squares = ((centres - corners[:, 0]) ** 2).sum(axis=1)
    tree = KDTree(points)

    def surface(places: Numbers) -> Numbers:
        spots = places / scale
        result = np.full(len(spots), np.nan)
        away, nearest = tree.query(spots)
        exact = away < 1e-9
        result[exact] = sites.values[nearest[exact]]
        inside = mesh.find_simplex(spots)
        cell = np.flatnonzero(~exact & (inside >= 0))
        if cell.size:
            result[cell] = _sibson(
                mesh, centres, squares, sites.values, spots[cell], inside[cell]
            )
        return result

    return surface


def _circle_centres(a: Numbers, b: Numbers, c: Numbers) -> Numbers:
    """Return the centres of the circles through three points."""
    u, v = b - a, c - a
    turn = 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    uu, vv = (u**2).sum(axis=1), (v**2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (v[:, 1] * uu - u[:, 1] * vv) / turn
        y = (u[:, 0] * vv - v[:, 0] * uu) / turn
    return a + np.column_stack([x, y])


def _sibson(
    mesh: Any,
    centres: Numbers,
    squares: Numbers,
    values: Numbers,
    spots: Numbers,
    inside: Indexes,
) -> Numbers:
    """Return the interpolated values at places inside of the triangles."""
    spot, triangle = _cavities(mesh, centres, squares, spots, inside)
    size = len(mesh.simplices) + 1
    keys = spot * size + triangle
    order = np.argsort(keys)
    spot, triangle, keys = spot[order], triangle[order], keys[order]
    # Each edge of each triangle, from corner j to k, seen from its left side.
    edge_spot = np.repeat(spot, 3)
    edge_triangle = np.repeat(triangle, 3)
    corner = np.tile(np.arange(3), len(spot))
    start = mesh.simplices[edge_triangle, (corner + 1) % 3]
    end = mesh.simplices[edge_triangle, (corner + 2) % 3]
    beyond = mesh.neighbors[edge_triangle, corner]
    wanted = edge_spot * size + np.where(beyond < 0, size - 1, beyond)
    place = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    outer = keys[place] != wanted

    # Areas are added up as cross products of their corners, relative to the place.
    count = len(mesh.points)
    here = centres[edge_triangle] - spots[edge_spot]
    inner = np.flatnonzero(~outer)
    there = centres[beyond[inner]] - spots[edge_spot[inner]]
    parts = [(edge_spot[inner], start[inner], _cross(here[inner], there))]

    rim = np.flatnonzero(outer)
    zero = np.zeros((len(rim), 2))
    one = mesh.points[start[rim]] - spots[edge_spot[rim]]
    two = mesh.points[end[rim]] - spots[edge_spot[rim]]
    flat = np.abs(_cross(one, two)) < 1e-10
    new = _circle_centres(zero, one, two)
    new[flat] = 0
    parts.append((edge_spot[rim], start[rim], _cross(here[rim], new)))
    parts.append((edge_spot[rim], end[rim], _cross(new, here[rim])))
    # Each corner of the hole is the start of one outer edge and the end of another.
    starts = np.argsort(edge_spot[rim] * count + start[rim])
    ends = np.argsort(edge_spot[rim] * count + end[rim])
    parts.append(
        (edge_spot[rim][starts], start[rim][starts], _cross(new[starts], new[ends]))
    )
    total, weighted = np.zeros(len(spots)), np.zeros(len(spots))
    for number, neighbour, area in parts:
        np.add.at(total, number, area)
        np.add.at(weighted, number, area * values[neighbour])
    with np.errstate(divide="ignore", invalid="ignore"):
        result = weighted / total
    # A place on the outline lies between two points only.
    for edge in np.flatnonzero(flat).tolist():
        along = two[edge] - one[edge]
        share = float(-(one[edge] @ along) / (along @ along))
        first, last = values[start[rim[edge]]], values[end[rim[edge]]]
        result[edge_spot[rim[edge]]] = first + (last - first) * share
    return result


def _cavities(
    mesh: Any, centres: Numbers, squares: Numbers, spots: Numbers, inside: Indexes
) -> tuple[Indexes, Indexes]:
    """Return pairs of places and the triangles whose circle holds them.

    The triangles of a place are connected, so they are found from neighbour to
    neighbour, beginning with the one around the place.
    """
    size = len(mesh.simplices)
    spot, triangle = np.arange(len(spots)), inside.astype(np.int64)
    seen = spot * size + triangle
    newest = seen
    while newest.size:
        spot, triangle = np.divmod(newest, size)
        beyond = mesh.neighbors[triangle].astype(np.int64)
        spot = np.repeat(spot, 3)
        beyond = beyond.reshape(-1)
        known = beyond >= 0
        spot, beyond = spot[known], beyond[known]
        away = ((centres[beyond] - spots[spot]) ** 2).sum(axis=1)
        near = away < squares[beyond] * (1 - 1e-10)
        found = np.unique(spot[near] * size + beyond[near])
        newest = found[~np.isin(found, seen)]
        seen = np.concatenate([seen, newest])
    return np.divmod(seen, size)


def _cross(a: Numbers, b: Numbers) -> Numbers:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
