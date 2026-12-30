"""Point clouds: rasters, layers, tables and meshes from points."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterator
from itertools import pairwise
from typing import Any

import numpy as np
import rasterio.features
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Table, Vector, unique_name
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library._point_clouds import CLOUD, Cloud, Frame, Numbers, Points
from mapviewer.library._raster import (
    NAN,
    Grid,
    Layout,
    read_tracks,
    stage,
    store_shapes,
    write_array,
)
from mapviewer.library.point_cloud_classes import heights_above_ground
from mapviewer.library.point_cloud_thinning import metres_of
from mapviewer.library.terrain import contours
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTER = Port("result", "raster")
CELL_SIZE = Param("cell_size", "number", 1, minimum=0.0001, maximum=1e6, help="Metres")
FILL = Param(
    "fill_distance",
    "number",
    0,
    minimum=0,
    maximum=100_000,
    help="Metres; empty cells this near to one with points get a value between those"
    " around them",
)
GROUND = pc.classes_param("classes", "Ground", "Points to use")
SURFACE = pc.classes_param("classes", "", "Points to use; empty for all without noise")
_CELLS = 25_000_000

Chosen = Callable[[Points], Numbers]
"""Returns which points to use."""


def usable(classes: str) -> Chosen:
    """Return a function that finds the points of some classes.

    Points that are marked as deleted are never used. Without classes, all points are
    used but noise.
    """
    numbers = pc.read_classes(classes) if classes.strip() else None

    def chosen(points: Points) -> Numbers:
        found = points["classification"]
        if numbers is None:
            return points.usable & ~np.isin(found, pc.NOISE)
        return points.usable & np.isin(found, numbers)

    return chosen


@dataclasses.dataclass(slots=True, frozen=True)
class Cells:
    """A raster over a cloud.

    Attributes:
        cloud: The cloud.
        frame: The system that the raster is in.
        grid: Its cells.
    """

    cloud: Cloud
    frame: Frame
    grid: Grid

    def of(self, points: Points) -> Numbers:
        """Return the number of the cell of each point, row by row from the north."""
        x, y = self.frame.place(points["x"], points["y"])
        size = self.grid.size[0]
        west, south, _, _ = self.grid.bounds
        column = pm.cell_numbers(x, size) - round(west / size)
        row = pm.cell_numbers(y, size) - round(south / size)
        # Points beside the extent are only there because of rounding.
        column = column.clip(0, self.grid.width - 1)
        row = (self.grid.height - 1 - row).clip(0, self.grid.height - 1)
        return row * self.grid.width + column

    def shaped(self, values: Numbers) -> Numbers:
        """Return values of all cells as rows."""
        return values.reshape(self.grid.height, self.grid.width)


def lay_cells(
    context: RunContext, cloud: Cloud, cell_size: float, chosen: Chosen
) -> Cells:
    """Lay square cells over the points that are used.

    The borders are at multiples of the cell size. A point on a border belongs to the
    cell to the east or north.

    Raises:
        ToolError: If there are no points, no coordinate system, or too many cells.
    """
    cloud.require_points()
    cloud.require_system()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for points in cloud.chunks(context, 0, 0.3):
        some = points.take(chosen(points))
        if len(some):
            for axis, name in enumerate("xyz"):
                values = some[name]
                low[axis] = min(low[axis], values.min())
                high[axis] = max(high[axis], values.max())
    if np.isinf(low[0]):
        raise ToolError(
            f"{cloud.name} has no points of these classes; find the ground with"
            ' "Classify ground (SMRF)", or choose others'
        )
    frame = pc.frame_of(cloud, context, (low, high))
    if frame.convert is not None:
        # The outline of a box in degrees is not straight in metres.
        share = np.linspace(0, 1, 21)
        x = low[0] + (high[0] - low[0]) * share
        y = low[1] + (high[1] - low[1]) * share
        ends = np.ones(21)
        xs = np.concatenate([x, x, ends * low[0], ends * high[0]])
        ys = np.concatenate([ends * low[1], ends * high[1], y, y])
        xs, ys = frame.place(xs, ys)
        low, high = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
    size = cell_size / frame.unit
    west, south = pm.cell_numbers(low[:2], size)
    east, north = pm.cell_numbers(high[:2], size) + 1
    crs = frame.crs
    if crs is None:
        raise ToolError("The coordinate system cannot be used")
    grid = Grid(
        crs,
        Affine(size, 0, west * size, 0, -size, north * size),
        int(east - west),
        int(north - south),
    )
    grid.limit(
        _CELLS,
        "Choose larger cells, or divide the cloud into tiles. Single points far from"
        " all others also make many cells",
    )
    return Cells(cloud, frame, grid)


def gather(
    context: RunContext, cells: Cells, method: str, field: str, chosen: Chosen
) -> Numbers:
    """Return a statistic of the points in each cell, NaN without points.

    Args:
        context: The run.
        cells: The raster.
        method: ``count``, ``lowest``, ``highest`` or ``mean``.
        field: Field of the points.
        chosen: Which points to use.
    """
    size = cells.grid.cells
    count = np.zeros(size, np.int64)
    # Heights are added up as the stored whole numbers, so that the parts in which the
    # points are read make no difference.
    axis = "xyz".find(field)
    total = np.zeros(size)
    extreme = np.full(size, -np.inf)
    sign = -1 if method == "lowest" else 1
    for points in cells.cloud.chunks(context, 0.3, 0.8):
        some = points.take(chosen(points))
        cell = cells.of(some)
        if method == "count":
            count += np.bincount(cell, minlength=size)
            continue
        values = some.record.array["XYZ"[axis]] if axis >= 0 else some[field]
        values = values.astype(float)
        known = np.isfinite(values)
        cell, values = cell[known], values[known]
        count += np.bincount(cell, minlength=size)
        if method == "mean":
            total += np.bincount(cell, values, size)
        else:
            np.maximum.at(extreme, cell, sign * values)
    if method == "count":
        return cells.shaped(count.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        result = total / count if method == "mean" else sign * extreme
    if axis >= 0:
        result = result * cells.cloud.scales[axis] + cells.cloud.offsets[axis]
    return cells.shaped(np.where(count > 0, result, np.nan))


def filled(values: Numbers, distance: float) -> Numbers:
    """Fill empty cells that are near cells with values.

    Args:
        values: The cells.
        distance: How far, in cells.
    """
    empty = np.isnan(values)
    if distance <= 0 or not empty.any() or empty.all():
        return values
    near = ndimage.distance_transform_edt(empty) <= distance + 1e-9
    return np.where(near, pm.fill_gaps(values), np.nan)


def _write(
    context: RunContext,
    cells: Cells,
    values: Numbers,
    what: str,
    dtype: str = "float32",
) -> Raster:
    if np.isnan(values).all():
        raise ToolError("No cell got a value")
    return write_array(
        Workspace.of(context),
        context,
        cells.grid,
        Layout(dtype, NAN),
        values,
        pc.title(cells.cloud, what),
    )


# --- rasters


@tools.tool(
    "terrain_model_from_points",
    "Terrain model from points",
    inputs=[CLOUD],
    outputs=[RASTER],
    params=[
        CELL_SIZE,
        Param(
            "method",
            "choice",
            "mean",
            choices=("mean", "lowest", "highest"),
            help="Height of a cell with several points",
        ),
        dataclasses.replace(
            FILL,
            default=10,
        ),
        GROUND,
    ],
)
def terrain_model_from_points(
    context: RunContext,
    cloud: File,
    cell_size: float,
    method: str,
    fill_distance: float,
    classes: str,
) -> Raster:
    """Make an elevation raster from the ground points.

    Cells without ground points, such as under buildings, are filled from the cells
    around them. "Triangulated terrain model" is better if there are fewer points than
    cells. Heights stay in the unit of the cloud. The raster is in the system of the
    cloud if that is projected, otherwise in the UTM zone in its middle. The ground has
    to be classified first.
    """
    chosen = usable(classes)
    cells = lay_cells(context, pc.open_cloud(cloud), cell_size, chosen)
    heights = gather(context, cells, method, "z", chosen)
    return _write(context, cells, filled(heights, fill_distance / cell_size), "terrain")


@tools.tool(
    "surface_model_from_points",
    "Surface model from points",
    inputs=[CLOUD],
    outputs=[RASTER],
    params=[
        CELL_SIZE,
        Param(
            "heights",
            "choice",
            "in the cloud",
            choices=("in the cloud", "above the ground"),
            help="Above the ground gives a canopy height model, in metres; it needs"
            " points of the class Ground",
        ),
        FILL,
        SURFACE,
    ],
)
def surface_model_from_points(
    context: RunContext,
    cloud: File,
    cell_size: float,
    heights: str,
    fill_distance: float,
    classes: str,
) -> Raster:
    """Make an elevation raster from the highest points, with trees and buildings.

    Noise and points marked as deleted are left out. Heights in the cloud stay in its
    unit. The raster is in the system of the cloud if that is projected, otherwise in
    the UTM zone in its middle.
    """
    chosen = usable(classes)
    found = pc.open_cloud(cloud)
    reach = fill_distance / cell_size
    if heights == "in the cloud":
        cells = lay_cells(context, found, cell_size, chosen)
        values = gather(context, cells, "highest", "z", chosen)
        return _write(context, cells, filled(values, reach), "surface")
    data = pc.load(found, context, ["classification", "withheld"])
    above = heights_above_ground(context, data, metres_of(data, context))
    cells = lay_cells(context, found, cell_size, chosen)
    values = np.full(cells.grid.cells, -np.inf)
    for points in found.chunks(context, 0.6, 0.8):
        use = chosen(points)
        part = above[points.first : points.first + len(points)][use]
        np.maximum.at(values, cells.of(points.take(use)), part)
    values[np.isinf(values)] = np.nan
    return _write(
        context, cells, filled(cells.shaped(values), reach), "height above ground"
    )


@tools.tool(
    "intensity_image",
    "Intensity image",
    inputs=[CLOUD],
    outputs=[RASTER],
    params=[
        CELL_SIZE,
        Param(
            "method",
            "choice",
            "mean",
            choices=("mean", "lowest", "highest"),
            help="Value of a cell with several points",
        ),
        Param(
            "returns",
            "choice",
            "first",
            choices=("first", "all"),
            help="Later returns of a pulse are weaker, because the first took a part of"
            " its light",
        ),
        FILL,
        SURFACE,
    ],
)
def intensity_image(
    context: RunContext,
    cloud: File,
    cell_size: float,
    method: str,
    returns: str,
    fill_distance: float,
    classes: str,
) -> Raster:
    """Make a raster of how strongly the ground sent the laser light back.

    It looks like a grey photo: asphalt is dark, grass is bright. Noise and points
    marked as deleted are left out. The raster is in the system of the cloud if that is
    projected, otherwise in the UTM zone in its middle.
    """
    wanted = usable(classes)

    def chosen(points: Points) -> Numbers:
        found = wanted(points)
        if returns == "first":
            found &= points["return_number"] <= 1
        return found

    cells = lay_cells(context, pc.open_cloud(cloud), cell_size, chosen)
    values = gather(context, cells, method, "intensity", chosen)
    return _write(
        context, cells, filled(values, fill_distance / cell_size), "intensity"
    )


@tools.tool(
    "point_density_raster",
    "Point density raster",
    inputs=[CLOUD],
    outputs=[RASTER],
    params=[
        CELL_SIZE,
        Param(
            "unit",
            "choice",
            "points per square metre",
            choices=("points per square metre", "points per cell"),
            help="What the cells hold",
        ),
        SURFACE,
    ],
)
def point_density_raster(
    context: RunContext, cloud: File, cell_size: float, unit: str, classes: str
) -> Raster:
    """Count the points in each cell, for example to check a survey.

    Cells without points are 0. Noise and points marked as deleted are left out. The
    raster is in the system of the cloud if that is projected, otherwise in the UTM zone
    in its middle.
    """
    chosen = usable(classes)
    cells = lay_cells(context, pc.open_cloud(cloud), cell_size, chosen)
    values = gather(context, cells, "count", "z", chosen)
    if unit == "points per square metre":
        values = values / cell_size**2
    return _write(context, cells, values, "density")


@tools.tool(
    "triangulated_terrain_model",
    "Triangulated terrain model",
    inputs=[CLOUD],
    outputs=[RASTER],
    params=[
        CELL_SIZE,
        Param(
            "longest_edge",
            "number",
            None,
            minimum=0.001,
            help="Metres; triangles with longer edges stay empty, such as over lakes"
            " and at the edge. Empty: use all",
        ),
        GROUND,
    ],
)
def triangulated_terrain_model(
    context: RunContext,
    cloud: File,
    cell_size: float,
    longest_edge: float | None,
    classes: str,
) -> Raster:
    """Join the ground points with triangles, and take the heights from these.

    The surface goes through the points, and is even between them. Each cell gets the
    height in its centre; cells outside of all triangles stay empty. The raster is in
    the system of the cloud if that is projected, otherwise in the UTM zone in its
    middle. The ground has to be classified first.
    """
    chosen = usable(classes)
    found = pc.open_cloud(cloud)
    cells = lay_cells(context, found, cell_size, chosen)
    if found.count > pc.IN_MEMORY:
        raise ToolError(
            f"{found.name} has {found.count:,} points; this tool can use at most"
            f" {pc.IN_MEMORY:,}. Divide it into tiles first"
        )
    places, heights = [], []
    for points in found.chunks(context, 0.3, 0.4):
        some = points.take(chosen(points))
        places.append(np.column_stack(cells.frame.place(some["x"], some["y"])))
        heights.append(some["z"])
    known, values = np.concatenate(places), np.concatenate(heights)
    if len(known) > pm.MOST_CORNERS:
        context.log(
            f"There are {len(known):,} points; about {pm.MOST_CORNERS:,} of them,"
            " spread evenly, are used"
        )
    row, column = np.mgrid[0 : cells.grid.height, 0 : cells.grid.width]
    centres = np.column_stack(
        cells.grid.centres(row.ravel(), column.ravel())  # from the north
    )
    context.progress(0.5)
    result = pm.triangles(known, values, centres)
    if longest_edge is not None:
        result[
            ~_in_small_triangles(known, centres, longest_edge / cells.frame.unit)
        ] = np.nan
    if np.isnan(result).all():
        raise ToolError(
            "No cell has its centre in a triangle; choose smaller cells or longer edges"
        )
    return _write(context, cells, cells.shaped(result), "terrain")


def _in_small_triangles(known: Numbers, places: Numbers, longest: float) -> Numbers:
    """Return which places are in triangles without a longer edge."""
    mesh = pm.mesh_of(known)
    if mesh is None:
        return np.zeros(len(places), bool)
    chosen, middle, triangulation = mesh
    corners = known[chosen][triangulation.simplices]
    edges = corners - np.roll(corners, 1, axis=1)
    small = (np.linalg.norm(edges, axis=2) <= longest * (1 + 1e-9)).all(axis=1)
    order = pm.snake(places)
    triangle = np.empty(len(places), np.int64)
    triangle[order] = triangulation.find_simplex(places[order] - middle)
    return (triangle >= 0) & small[triangle]


@tools.tool(
    "contours_from_points",
    "Contours from points",
    inputs=[CLOUD],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "interval",
            "number",
            1,
            minimum=0.001,
            help="Height between two lines, in the unit of the cloud",
        ),
        dataclasses.replace(
            CELL_SIZE,
            help="Metres; larger cells give smoother lines",
        ),
        Param(
            "smoothing",
            "number",
            1,
            minimum=0,
            maximum=50,
            help="Cells; evens out the surface first, so that lines are less ragged",
        ),
        GROUND,
    ],
)
def contours_from_points(
    context: RunContext,
    cloud: File,
    interval: float,
    cell_size: float,
    smoothing: float,
    classes: str,
) -> Vector:
    """Draw lines of equal height from the ground points.

    The points are made to an elevation raster first, with the mean height of each cell
    and gaps of up to 10 cells filled. The height of a line is in the field "height".
    The ground has to be classified first.
    """
    chosen = usable(classes)
    found = pc.open_cloud(cloud)
    cells = lay_cells(context, found, cell_size, chosen)
    heights = filled(gather(context, cells, "mean", "z", chosen), 10)
    if smoothing:
        heights = _smooth(heights, smoothing)
    surface = _write(context, cells, heights, "terrain", "float64")
    result = contours(context, surface, 1, interval, 0.0, "height")
    return dataclasses.replace(result, name=pc.title(found, "contours"))


def _smooth(values: Numbers, sigma: float) -> Numbers:
    """Even out a surface; empty cells stay empty and have no influence."""
    known = ~np.isnan(values)
    middle = values[known].mean()
    total = ndimage.gaussian_filter(np.where(known, values - middle, 0), sigma)
    weight = ndimage.gaussian_filter(known.astype(float), sigma)
    return np.where(known, total / np.maximum(weight, 1e-9) + middle, np.nan)


# --- layers and tables


@tools.tool(
    "point_cloud_boundary",
    "Point cloud boundary",
    inputs=[CLOUD],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "method",
            "choice",
            "cells",
            choices=("cells", "convex hull"),
            help="Cells follow the points, with holes; the convex hull is like a rubber"
            " band around them",
        ),
        Param(
            "cell_size",
            "number",
            10,
            minimum=0.0001,
            maximum=1e6,
            help="Metres; a few times the distance between the points",
        ),
        Param(
            "minimum_points",
            "integer",
            1,
            minimum=1,
            help="Leave out cells with fewer points",
        ),
        SURFACE,
    ],
)
def point_cloud_boundary(
    context: RunContext,
    cloud: File,
    method: str,
    cell_size: float,
    minimum_points: int,
    classes: str,
) -> Vector:
    """Draw the outline of a point cloud.

    The result is one feature with the number of points and the area in square metres.
    Noise and points marked as deleted are left out.
    """
    chosen = usable(classes)
    found = pc.open_cloud(cloud)
    if method == "convex hull":
        return _hull(context, found, chosen)
    cells = lay_cells(context, found, cell_size, chosen)
    count = gather(context, cells, "count", "z", chosen)
    inside = count >= minimum_points
    if not inside.any():
        raise ToolError(f"No cell has {minimum_points} points; choose larger cells")
    parts = [
        shape["coordinates"]
        for shape, _ in rasterio.features.shapes(
            inside.astype(np.uint8), inside, transform=cells.grid.transform
        )
    ]
    geometry = {"type": "MultiPolygon", "coordinates": parts}
    area = float(inside.sum()) * cell_size**2
    row = (geometry, int(count[inside].sum()), area)
    return _outline(context, cells.grid.crs, row, found)


def _outline(context: RunContext, crs: CRS, row: Any, cloud: Cloud) -> Vector:
    return store_shapes(
        Workspace.of(context),
        context,
        crs,
        [("points", "bigint"), ("area_m2", "double precision")],
        [row],
        name=pc.title(cloud, "boundary"),
    )


def _hull(context: RunContext, cloud: Cloud, chosen: Chosen) -> Vector:
    """Draw the smallest shape without dents around all points."""
    cloud.require_system()
    corners = np.empty((0, 2))
    count = 0
    bounds = pc.bounds_of(cloud, context, 0, 0.3)
    frame = pc.frame_of(cloud, context, bounds)
    for points in cloud.chunks(context, 0.3):
        some = points.take(chosen(points))
        count += len(some)
        places = np.column_stack(frame.place(some["x"], some["y"]))
        corners = np.unique(np.concatenate([corners, places]), axis=0)
        if len(corners) > 1000:
            corners = _hull_corners(corners)
    corners = _hull_corners(corners) if len(corners) else corners
    if len(corners) < 3:
        raise ToolError("The points are all on one line, so they have no outline")
    x, y = (corners - corners[0]).T
    area = abs(float(x @ np.roll(y, 1) - y @ np.roll(x, 1))) / 2 * frame.unit**2
    ring = [*corners.tolist(), corners[0].tolist()]
    if frame.crs is None:
        raise ToolError("The coordinate system cannot be used")
    geometry = {"type": "Polygon", "coordinates": [ring]}
    return _outline(context, frame.crs, (geometry, count, area), cloud)


def _hull_corners(places: Numbers) -> Numbers:
    middle = places.mean(axis=0)
    try:
        return places[ConvexHull(places - middle).vertices]
    except (QhullError, ValueError):
        # On a line, only its ends matter.
        order = np.lexsort((places[:, 1], places[:, 0]))
        return places[order[[0, -1]]]


_MOST_FEATURES = 1_000_000


@tools.tool(
    "points_to_vector_layer",
    "Points to vector layer",
    inputs=[CLOUD],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "fields",
            "text",
            "intensity, classification",
            help="Field names to copy, separated by commas; empty for none",
        ),
        pc.classes_param("classes", "", "Points to use; empty for all without noise"),
    ],
)
def points_to_vector_layer(
    context: RunContext, cloud: File, fields: str, classes: str
) -> Vector:
    """Make a layer with a point feature for each point, with its height as Z.

    At most 1,000,000 points can be used, and layers with many are slow on the map: thin
    the cloud first. Points marked as deleted are left out.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    crs = found.require_system()
    chosen = usable(classes)
    names = [name.strip().strip('"') for name in fields.split(",") if name.strip()]
    used = [found.field(name) for name in dict.fromkeys(names)]
    count = sum(int(chosen(p).sum()) for p in found.chunks(context, 0, 0.3))
    if not count:
        raise ToolError(f"{found.name} has no points of these classes")
    if count > _MOST_FEATURES:
        raise ToolError(
            f"{count:,} points are too many for a layer; at most {_MOST_FEATURES:,} can"
            ' be used. Thin the cloud first, for example with "Thin by distance"'
        )
    kinds: Any = [
        "double precision" if field.type.lstrip("<|")[0] == "f" else "bigint"
        for field in used
    ]

    code = crs.to_epsg()
    convert = None
    if code is None:
        code = 4326
        convert = pc.converter(crs, CRS.from_epsg(code))
        context.log("The coordinate system has no EPSG code; the layer is in degrees")

    def rows() -> Iterator[tuple[Any, ...]]:
        for points in found.chunks(context, 0.3, 0.8, 100_000):
            some = points.take(chosen(points))
            columns = [pc.field_values(some, field) for field in used]
            lists = [
                [
                    None if math.isnan(v) else int(v) if kind == "bigint" else v
                    for v in values.tolist()
                ]
                for values, kind in zip(columns, kinds, strict=True)
            ]
            x, y = some["x"], some["y"]
            if convert is not None:
                x, y = convert(x, y)
            places = (x.tolist(), y.tolist(), some["z"].tolist())
            yield from zip(*places, *lists, strict=True)

    ws = Workspace.of(context)
    table, _ = stage(ws, ["double precision"] * 3 + kinds, rows())
    point = sql.SQL("ST_SetSRID(ST_MakePoint(s.c0, s.c1, s.c2), {})").format(
        sql.Literal(code)
    )
    taken = {"fid", "geom"}
    columns = []
    for number, field in enumerate(used, 3):
        new = unique_name(field.name, taken)
        taken.add(new)
        columns.append(
            sql.SQL(", {} AS {}").format(
                sql.Identifier("s", f"c{number}"), identifier(new)
            )
        )
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom {} FROM {} AS s").format(
            point, sql.Composed(columns), table
        ),
        srid=code,
        name=pc.title(found, "points"),
        context=context,
    )


@tools.tool(
    "point_cloud_profile",
    "Point cloud profile",
    inputs=[CLOUD, Port("lines", "vector", help="One or more section lines")],
    outputs=[Port("result", "table")],
    params=[
        Param(
            "width",
            "number",
            1,
            minimum=0.001,
            help="Metres; points up to half of it on both sides of the line are used",
        ),
        Param(
            "fields",
            "text",
            "classification",
            help="Field names to copy, separated by commas; empty for none",
        ),
    ],
)
def point_cloud_profile(
    context: RunContext, cloud: File, lines: Vector, width: float, fields: str
) -> Table:
    """List the points along lines, to draw a section.

    The table has the id of the line, the distance from its start and from the line in
    metres (positive to the left), the height, and the chosen fields, in the order along
    the line. At bends, a point belongs to the nearest part of the line. Noise and
    points marked as deleted are left out.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    crs = found.require_system()
    names = [name.strip().strip('"') for name in fields.split(",") if name.strip()]
    used = [found.field(name) for name in dict.fromkeys(names)]
    ws = Workspace.of(context)
    frame = pc.frame_of(found, context)
    # Only the corners are needed, so the step is very long.
    tracks = read_tracks(ws, context, lines, 1e12)
    chosen = usable("")
    parts: list[list[Numbers]] = []
    total = 0
    for points in found.chunks(context, 0.1, 0.8):
        some = points.take(chosen(points))
        x, y = frame.place(some["x"], some["y"])
        places = np.column_stack([x, y]) * frame.unit
        for track in tracks:
            context.check_cancelled()
            corners = np.column_stack(frame.place(*track.in_crs(crs))) * frame.unit
            along, aside = beside(places, corners, width / 2)
            near = np.flatnonzero(~np.isnan(along))
            total += len(near)
            if total > _MOST_FEATURES:
                raise ToolError(
                    f"More than {_MOST_FEATURES:,} points are near the lines; make the"
                    " width smaller, or thin the cloud"
                )
            parts.append(
                [
                    np.full(len(near), float(track.fid)),
                    along[near],
                    aside[near],
                    some["z"][near],
                    *(pc.field_values(some, field)[near] for field in used),
                ]
            )
    if not total:
        raise ToolError("No point is near a line; make the width larger")
    columns = [np.concatenate(column) for column in zip(*parts, strict=True)]
    order = np.lexsort((columns[2], columns[1], columns[0]))
    kinds: Any = ["bigint", *["double precision"] * 3] + [
        "double precision" if field.type.lstrip("<|")[0] == "f" else "bigint"
        for field in used
    ]
    lists = [
        [
            None if math.isnan(v) else int(v) if kind == "bigint" else v
            for v in column[order].tolist()
        ]
        for column, kind in zip(columns, kinds, strict=True)
    ]
    titles = ["line", "distance_m", "offset_m", "z"]
    taken = {"fid", "geom", *titles}
    for field in used:
        titles.append(unique_name(field.name, taken))
        taken.add(titles[-1])
    rows = ((i, *row) for i, row in enumerate(zip(*lists, strict=True), 1))
    table, _ = stage(ws, ["integer", *kinds], rows)
    query = sql.SQL("SELECT s.c0 AS fid, {} FROM {} AS s").format(
        sql.SQL(", ").join(
            sql.SQL("{} AS {}").format(sql.Identifier("s", f"c{i}"), identifier(name))
            for i, name in enumerate(titles, 1)
        ),
        table,
    )
    return ws.create_table(query, name=pc.title(found, "profile"))


def beside(places: Numbers, corners: Numbers, reach: float) -> tuple[Numbers, Numbers]:
    """Return where points are along a line, and how far beside it.

    Both are NaN for points that are farther away than the reach. Points beyond the ends
    of the line are left out.
    """
    along = np.full(len(places), np.nan)
    aside = np.full(len(places), np.nan)
    best = np.full(len(places), np.inf)
    start = 0.0
    last = len(corners) - 2
    for number, (a, b) in enumerate(pairwise(corners)):
        length = float(np.hypot(*(b - a)))
        if length <= 0:
            continue
        low, high = np.minimum(a, b) - reach, np.maximum(a, b) + reach
        near = np.flatnonzero(((places >= low) & (places <= high)).all(axis=1))
        way = (b - a) / length
        offset = places[near] - a
        distance = offset @ way
        side = way[0] * offset[:, 1] - way[1] * offset[:, 0]
        tiny = 1e-9 * max(1.0, float(np.abs(a).max()))
        beyond = (distance < -tiny) & (number == 0)
        beyond |= (distance > length + tiny) & (number == last)
        kept = np.clip(distance, 0, length)
        apart = np.hypot(side, distance - kept)
        good = (apart <= reach + tiny) & (apart < best[near] - tiny)
        rows = near[good]
        best[rows] = apart[good]
        along[rows] = np.where(beyond, np.nan, start + kept)[good]
        aside[rows] = np.where(side[good] >= 0, apart[good], -apart[good])
        start += length
    aside[np.isnan(along)] = np.nan
    return along, aside


@tools.tool(
    "building_footprints_from_points",
    "Building footprints from points",
    inputs=[CLOUD],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "cell_size",
            "number",
            1,
            minimum=0.05,
            maximum=100,
            help="Metres; not less than the distance between two points",
        ),
        Param(
            "minimum_area",
            "number",
            20,
            minimum=0,
            help="Square metres; smaller buildings are left out",
        ),
        Param(
            "simplify",
            "number",
            1,
            minimum=0,
            maximum=100,
            help="Cells; how much the stairs in the outline are evened out",
        ),
        pc.classes_param("classes", "Building", "Points of roofs"),
    ],
)
def building_footprints_from_points(
    context: RunContext,
    cloud: File,
    cell_size: float,
    minimum_area: float,
    simplify: float,
    classes: str,
) -> Vector:
    """Draw outlines around the points of roofs.

    Cells with roof points that touch are one building; single empty cells in a roof are
    filled. The outlines are only as exact as the cells, and roofs are a little larger
    than walls. The fields have the number of points, and the heights of the lowest and
    highest one. The buildings have to be classified first, for example with
    "Coplanar points" and "Assign point values".
    """
    chosen = usable(classes)
    found = pc.open_cloud(cloud)
    if not classes.strip():
        raise ToolError("Name the classes of the roofs")
    cells = lay_cells(context, found, cell_size, chosen)
    count = gather(context, cells, "count", "z", chosen)
    low = gather(context, cells, "lowest", "z", chosen)
    high = gather(context, cells, "highest", "z", chosen)
    # Room around the cells, so that buildings at the edge are closed too.
    roofs = np.pad(count > 0, 1)
    roofs = ndimage.binary_closing(roofs, np.ones((3, 3), bool)) | roofs
    labels, _ = ndimage.label(roofs)
    labels = labels[1:-1, 1:-1].astype(np.int32)
    names = np.arange(1, int(labels.max()) + 1)
    points = ndimage.sum_labels(count, labels, names)
    lowest = ndimage.minimum(np.where(np.isnan(low), np.inf, low), labels, names)
    highest = ndimage.maximum(np.where(np.isnan(high), -np.inf, high), labels, names)
    areas = np.bincount(labels.ravel())[1:] * cell_size**2
    kept = [
        (
            shape,
            int(points[int(value) - 1]),
            float(lowest[int(value) - 1]),
            float(highest[int(value) - 1]),
        )
        for shape, value in rasterio.features.shapes(
            labels, labels > 0, transform=cells.grid.transform
        )
        if areas[int(value) - 1] >= minimum_area - 1e-9
    ]
    if not kept:
        raise ToolError("No building is large enough; choose a smaller area")
    # Cells that touch at a corner would make an invalid shape.
    shape = "ST_SimplifyPreserveTopology(ST_Buffer({}, 0), %s)"
    shape = f"ST_Buffer({shape % repr(float(simplify * cells.grid.size[0]))}, 0)"
    return store_shapes(
        Workspace.of(context),
        context,
        cells.grid.crs,
        [
            ("points", "bigint"),
            ("z_min", "double precision"),
            ("z_max", "double precision"),
        ],
        kept,
        name=pc.title(found, "buildings"),
        shape=shape,  # ty: ignore[invalid-argument-type]
    )


# --- meshes


@tools.tool(
    "mesh_from_points",
    "Mesh from points",
    inputs=[CLOUD],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "format",
            "choice",
            "ply",
            choices=("ply", "obj", "stl"),
            help="PLY and OBJ share corners between triangles; STL is for 3D printers",
        ),
        Param(
            "longest_edge",
            "number",
            None,
            minimum=0.001,
            help="Metres in plan; triangles with longer edges are left out. Empty: keep"
            " all",
        ),
        pc.classes_param("classes", "", "Points to use; empty for all without noise"),
    ],
)
def mesh_from_points(
    context: RunContext,
    cloud: File,
    format: str,
    longest_edge: float | None,
    classes: str,
) -> File:
    """Join the points with triangles, for programs that show 3D models.

    The triangles are chosen as seen from above (Delaunay), so this suits land, but not
    walls or overhangs. At most a million points are used, spread evenly; of points
    above each other, one is used. Coordinates are metres from the lowest corner of the
    points, which the log names, because many 3D programs cannot show large numbers.
    """
    found = pc.open_cloud(cloud)
    data = pc.load(found, context, ["classification", "withheld"])
    numbers = pc.read_classes(classes) if classes.strip() else None
    used = data["withheld"] == 0
    if numbers is None:
        used &= ~np.isin(data["classification"], pc.NOISE)
    else:
        used &= np.isin(data["classification"], numbers)
    if not used.any():
        raise ToolError(f"{found.name} has no points of these classes")
    frame = pc.frame_of(found, context, data.bounds)
    points = frame.metres(data.x, data.y, data.z)[used]
    corner = points.min(axis=0)
    points = points - corner
    mesh = pm.mesh_of(points[:, :2])
    if mesh is None:
        raise ToolError("The points are all on one line, so there is no triangle")
    chosen, _, triangulation = mesh
    triangles = chosen[triangulation.simplices]
    context.progress(0.5)
    a, b, c = (points[triangles[:, i], :2] for i in range(3))
    # All triangles look up.
    one, other = b - a, c - a
    turned = one[:, 0] * other[:, 1] < one[:, 1] * other[:, 0]
    triangles[turned] = triangles[turned][:, ::-1]
    if longest_edge is not None:
        edges = np.stack([a - b, b - c, c - a])
        good = (np.linalg.norm(edges, axis=2) <= longest_edge * (1 + 1e-9)).all(axis=0)
        triangles = triangles[good]
    if not len(triangles):
        raise ToolError("No triangle has only short edges; allow longer ones")
    place = " ".join(f"{value:.3f}" for value in corner)
    context.log(f"{len(triangles):,} triangles; the corner is at {place} m")
    names, triangles = np.unique(triangles, return_inverse=True)
    path = Workspace.of(context).new_file(f".{format}")
    _write_mesh(path, format, points[names], triangles.reshape(-1, 3))
    return File(path, f"{pc.title(found, 'mesh')}.{format}")


def _write_mesh(path: Any, format_: str, points: Numbers, triangles: Numbers) -> None:
    """Write triangles to a file."""
    if format_ == "obj":
        with path.open("w", encoding="ascii") as file:
            np.savetxt(file, points, "v %.4f %.4f %.4f")
            np.savetxt(file, triangles + 1, "f %d %d %d")
        return
    if format_ == "ply":
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(triangles)}\n"
            "property list uchar int vertex_indices\nend_header\n"
        )
        faces = np.empty(len(triangles), [("n", "u1"), ("v", "<i4", 3)])
        faces["n"], faces["v"] = 3, triangles
        path.write_bytes(
            header.encode() + points.astype("<f4").tobytes() + faces.tobytes()
        )
        return
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    faces = np.zeros(
        len(triangles), [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]
    )
    faces["n"], faces["v"] = normals, corners
    path.write_bytes(
        b"Map Viewer".ljust(80) + len(triangles).to_bytes(4, "little") + faces.tobytes()
    )
