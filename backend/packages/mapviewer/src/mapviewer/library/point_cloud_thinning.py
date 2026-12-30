"""Point clouds: choose points by place, value, class or spacing, and remove noise."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from pyproj import Transformer

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library._ground_math import low_noise
from mapviewer.library._point_clouds import (
    CLOUD,
    RESULT,
    Cloud,
    Loaded,
    Numbers,
    Points,
)
from mapviewer.library._point_expressions import Expression
from mapviewer.library._raster import (
    BAND,
    move_points,
    open_raster,
    part_of,
    read_shapes,
)
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port, tools

NOISE_ACTION = Param(
    "action",
    "choice",
    "remove",
    choices=("remove", "mark as noise"),
    help="Marked points stay in the file with the class noise, which other tools leave"
    " out",
)
_MOST_FARTHEST = 20_000_000_000


def metres_of(data: Loaded, context: RunContext) -> Numbers:
    """Return the positions of all points in metres, counted from a near corner."""
    frame = pc.frame_of(data.cloud, context, data.bounds)
    points = frame.metres(data.x, data.y, data.z)
    # Small numbers are more exact. Whole kilometres keep cells at round coordinates.
    points -= np.floor(points.min(axis=0) / 1000) * 1000
    return points


def keep(
    context: RunContext, cloud: Cloud, what: str, chosen: Numbers, start: float = 0.8
) -> File:
    """Write the chosen points of a cloud.

    Args:
        context: The run.
        cloud: The cloud.
        what: What was done, for the name of the result.
        chosen: Whether to keep each point.
        start: Progress before writing.
    """
    with pc.create(Workspace.of(context), cloud, pc.title(cloud, what)) as output:
        for points in cloud.chunks(context, start):
            part = slice(points.first, points.first + len(points))
            output.write(points.take(chosen[part]))
    pc.log_kept(context, output.count, cloud.count)
    return output.file


def without_noise(
    context: RunContext, cloud: Cloud, noise: Numbers, action: str, high: Numbers | bool
) -> File:
    """Remove points, or give them the class of noise.

    Args:
        context: The run.
        cloud: The cloud.
        noise: Whether each point is noise.
        action: ``remove`` or ``mark as noise``.
        high: Which of them are high noise; the others are low noise.
    """
    context.log(f"{int(noise.sum()):,} of {cloud.count:,} points are noise")
    if action == "remove":
        return keep(context, cloud, "without noise", ~noise)
    highest = pc.HIGH_NOISE if np.any(high & noise) else pc.LOW_NOISE
    classes = np.where(high, highest, pc.LOW_NOISE)
    with pc.create(
        Workspace.of(context), cloud, pc.title(cloud, "with noise marked")
    ) as output:
        for points in cloud.chunks(context, 0.8):
            part = slice(points.first, points.first + len(points))
            new = np.where(
                noise[part],
                np.broadcast_to(classes, cloud.count)[part],
                points["classification"],
            )
            output.write(points, classification=new)
    return output.file


# --- by place


class Area:
    """A polygon in the system of a cloud.

    Attributes:
        rings: Its borders and holes.
        bounds: West, south, east and north.
        fid: Number of its feature.
        value: Value of a field of the feature.
    """

    def __init__(
        self,
        rings: list[Numbers],
        bounds: tuple[float, float, float, float],
        fid: int = 0,
        value: float | None = None,
    ) -> None:
        """Create an area."""
        self.rings = rings
        self.bounds = bounds
        self.fid = fid
        self.value = value

    def holds(self, x: Numbers, y: Numbers) -> Numbers:
        """Return which positions are inside."""
        west, south, east, north = self.bounds
        near = (x >= west) & (x <= east) & (y >= south) & (y <= north)
        if near.any():
            near[near] = pm.inside(self.rings, x[near], y[near])
        return near


def read_areas(
    ws: Workspace, cloud: Cloud, layer: Vector, field: str | None = None
) -> Iterator[Area]:
    """Read the polygons of a layer in the system of a cloud.

    Raises:
        ToolError: If there is none.
    """
    found = False
    for shape in read_shapes(ws, layer, cloud.require_system(), field):
        parts = [shape.geometry]
        if shape.geometry["type"] == "GeometryCollection":
            parts = shape.geometry["geometries"]
        rings = []
        for part in parts:
            if part["type"] == "Polygon":
                rings += part["coordinates"]
            elif part["type"] == "MultiPolygon":
                rings += [ring for polygon in part["coordinates"] for ring in polygon]
        if rings:
            found = True
            corners = [np.array(ring, float)[:, :2] for ring in rings]
            yield Area(corners, shape.bounds, shape.fid, shape.value)
    if not found:
        raise ToolError(f"{layer.name or 'The layer'} has no polygons")


@tools.tool(
    "clip_point_cloud",
    "Clip point cloud",
    inputs=[
        CLOUD,
        Port(
            "polygons", "vector", optional=True, help="Keep the points inside of these"
        ),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "extent",
            "extent",
            None,
            help="Or keep the points in this rectangle on the map (EPSG:3857)",
        ),
        Param("invert", "boolean", False, help="Keep the points outside instead"),
    ],
)
def clip_point_cloud(
    context: RunContext,
    cloud: File,
    polygons: Vector | None,
    extent: tuple[float, float, float, float] | None,
    invert: bool,
) -> File:
    """Keep the points inside polygons, a rectangle, or both.

    With polygons and a rectangle, points have to be in both. Holes of polygons are
    outside. The cloud needs to say its coordinate system.
    """
    if polygons is None and extent is None:
        raise ToolError("Choose a polygon layer or a rectangle")
    found = pc.open_cloud(cloud)
    crs = found.require_system()
    areas = (
        None
        if polygons is None
        else list(read_areas(Workspace.of(context), found, polygons))
    )
    convert: Callable[..., Numbers] | None = None
    if extent is not None:
        convert = Transformer.from_crs(
            crs.to_epsg() or crs.to_wkt(), WEB_SRID, always_xy=True
        ).transform

    def chosen(points: Points) -> Numbers:
        x, y = points["x"], points["y"]
        result = np.ones(len(points), bool)
        if areas is not None:
            result = np.zeros(len(points), bool)
            for area in areas:
                context.check_cancelled()
                left = np.flatnonzero(~result)
                result[left] = area.holds(x[left], y[left])
        if convert is not None and extent is not None:
            x, y = convert(x, y)
            result &= (x >= extent[0]) & (x <= extent[2])
            result &= (y >= extent[1]) & (y <= extent[3])
        return result != invert

    return pc.selected(context, cloud, "clipped", chosen)


# --- by value


@tools.tool(
    "filter_by_expression",
    "Filter by expression",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "condition",
            "expression",
            help='Points for which it is true are kept, such as "classification" = 2'
            ' AND "z" > 100',
        )
    ],
)
def filter_by_expression(context: RunContext, cloud: File, condition: str) -> File:
    """Keep the points that meet a condition.

    The condition has the same form as in the attribute table. The fields are those of
    the points: x, y, z, intensity, return_number, number_of_returns, classification,
    scan_angle, user_data, point_source_id, gps_time, red, green, blue and extra fields;
    "Point cloud information" lists them. Text and dates cannot be used. Points for
    which the condition cannot be calculated are left out.
    """
    found = pc.open_cloud(cloud)
    expression = Expression(condition, usable_fields(found), "condition")
    return pc.selected(
        context,
        cloud,
        "filtered",
        lambda points: expression.true(points.__getitem__, len(points)),
    )


def usable_fields(cloud: Cloud) -> list[str]:
    """Return the names of the fields that hold one number."""
    return [field.name for field in cloud.fields.values() if field.type]


@tools.tool(
    "filter_by_class",
    "Filter by class",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        pc.classes_param(),
        Param("invert", "boolean", False, help="Remove these classes instead"),
    ],
)
def filter_by_class(
    context: RunContext, cloud: File, classes: str, invert: bool
) -> File:
    """Keep the points of some classes.

    The classes are those of the LAS format, such as 2 for ground and 6 for buildings.
    """
    numbers = pc.read_classes(classes)
    return pc.selected(
        context,
        cloud,
        "filtered",
        lambda points: np.isin(points["classification"], numbers) != invert,
    )


@tools.tool(
    "first_or_last_points",
    "First or last points",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("count", "integer", 1000, minimum=1, help="Number of points"),
        Param("part", "choice", "first", choices=("first", "last"), help="Which ones"),
    ],
)
def first_or_last_points(
    context: RunContext, cloud: File, count: int, part: str
) -> File:
    """Keep the points at the start or end of the file, for example to look at a few."""
    total = pc.open_cloud(cloud).count
    first = 0 if part == "first" else total - count

    def chosen(points: Points) -> Numbers:
        number = points.first + np.arange(len(points))
        return (number >= first) & (number < first + count)

    return pc.selected(context, cloud, f"{part} points", chosen)


# --- fewer points


@tools.tool(
    "thin_by_step",
    "Thin by step",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("step", "integer", 10, minimum=1, help="Keep one point of this many"),
        Param(
            "start",
            "integer",
            1,
            minimum=1,
            help="Number of the first point to keep; at most the step",
        ),
    ],
)
def thin_by_step(context: RunContext, cloud: File, step: int, start: int) -> File:
    """Keep every Nth point in the order of the file.

    This is fast and works for any size, but the points that are left are only spread
    evenly if the scanner wrote them in order. "Thin by distance" gives an even spacing.
    """
    if start > step:
        raise ToolError("The first point can be at most the step")

    def chosen(points: Points) -> Numbers:
        number = points.first + np.arange(len(points))
        return number % step == start - 1

    return pc.selected(context, cloud, "thinned", chosen)


@tools.tool(
    "thin_by_distance",
    "Thin by distance",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "spacing",
            "number",
            1,
            minimum=0.0001,
            help="Smallest distance between two points, in metres",
        )
    ],
)
def thin_by_distance(context: RunContext, cloud: File, spacing: float) -> File:
    """Keep so many points that no two are closer than a distance.

    This is Poisson disk sampling: the points that are left are spread evenly, and every
    removed point is closer than the spacing to one of them. Distances are measured in
    space, so walls keep their points.
    """
    data = pc.load(pc.open_cloud(cloud), context, limit=pc.NEIGHBOURS)
    points = metres_of(data, context)
    chosen = pm.thin_by_distance(points, spacing, part_of(context, 0.1, 0.8))
    return keep(context, data.cloud, "thinned", chosen)


@tools.tool(
    "thin_by_grid",
    "Thin by grid",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("cell_size", "number", 1, minimum=0.0001, help="Metres"),
        Param(
            "which",
            "choice",
            "highest",
            choices=("highest", "lowest", "nearest to the middle", "first"),
            help="Which point of each cell is kept",
        ),
    ],
)
def thin_by_grid(
    context: RunContext, cloud: File, cell_size: float, which: str
) -> File:
    """Keep one point in each square cell, seen from above.

    The highest points show the surface with trees and roofs, the lowest are near the
    ground. Heights do not matter for the cells, so one point is left of a whole wall.
    """
    data = pc.load(pc.open_cloud(cloud), context)
    points = metres_of(data, context)
    cells = pm.cell_numbers(points[:, :2], cell_size)
    order = None
    if which == "highest":
        order = -data.z
    elif which == "lowest":
        order = data.z
    elif which != "first":
        order = _from_middle(points[:, :2], cells, cell_size)
    chosen = np.zeros(len(data), bool)
    chosen[pm.first_of_each(pm.keys_of(cells), order)] = True
    return keep(context, data.cloud, "thinned", chosen)


def _from_middle(points: Numbers, cells: Numbers, size: float) -> Numbers:
    """Return how far each point is from the middle of its cell, without tiny parts."""
    apart = ((points - (cells + 0.5) * size) ** 2).sum(axis=1)
    return np.round(apart / size**2, 9)


@tools.tool(
    "thin_by_voxel",
    "Thin by voxel",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("size", "number", 1, minimum=0.0001, help="Side of a cube in metres"),
        Param(
            "place",
            "choice",
            "first point",
            choices=("first point", "mean of the points", "middle of the cube"),
            help="Where the point of each cube is. All but the first point move it",
        ),
    ],
)
def thin_by_voxel(context: RunContext, cloud: File, size: float, place: str) -> File:
    """Keep one point in each cube of space.

    The other fields are always those of the first point in the file. "Nearest to voxel
    centroid" keeps real points that lie better.
    """
    found = pc.open_cloud(cloud)
    data = pc.load(found, context)
    frame = pc.frame_of(found, context, data.bounds)
    points = metres_of(data, context)
    cells = pm.cell_numbers(points, size)
    keys = pm.keys_of(cells)
    first = pm.first_of_each(keys)
    chosen = np.zeros(len(data), bool)
    chosen[first] = True
    if place == "first point":
        return keep(context, found, "thinned", chosen)
    axes = np.column_stack([data.x, data.y, data.z])
    if place == "mean of the points":
        names, inverse, counts = np.unique(
            keys, return_inverse=True, return_counts=True
        )
        low = axes.min(axis=0)
        means = np.column_stack(
            [np.bincount(inverse, axis) / counts for axis in (axes - low).T]
        )
        axes[first] = means[np.searchsorted(names, keys[first])] + low
    else:
        if frame.convert is not None:
            raise ToolError(
                "The cubes are not at right angles to degrees; reproject the cloud"
                " first, or choose the mean of the points"
            )
        units = np.array([frame.unit, frame.unit, frame.height_unit])
        axes[first] += ((cells[first] + 0.5) * size - points[first]) / units
    with pc.create(Workspace.of(context), found, pc.title(found, "thinned")) as output:
        for part in found.chunks(context, 0.8):
            rows = slice(part.first, part.first + len(part))
            x, y, z = axes[rows][chosen[rows]].T
            output.write(part.take(chosen[rows]), x=x, y=y, z=z)
    pc.log_kept(context, output.count, found.count)
    return output.file


@tools.tool(
    "nearest_to_voxel_centroid",
    "Nearest to voxel centroid",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("size", "number", 1, minimum=0.0001, help="Side of a cube in metres")
    ],
)
def nearest_to_voxel_centroid(context: RunContext, cloud: File, size: float) -> File:
    """Keep the point of each cube of space that is nearest to the mean of its points.

    The points that are left are real ones, and more typical of their surroundings than
    the first of each cube.
    """
    data = pc.load(pc.open_cloud(cloud), context)
    points = metres_of(data, context)
    keys = pm.keys_of(pm.cell_numbers(points, size))
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    means = np.column_stack([np.bincount(inverse, axis) / counts for axis in points.T])
    apart = np.round(((points - means[inverse]) ** 2).sum(axis=1) / size**2, 9)
    chosen = np.zeros(len(data), bool)
    chosen[pm.first_of_each(keys, apart)] = True
    return keep(context, data.cloud, "thinned", chosen)


@tools.tool(
    "farthest_point_sampling",
    "Farthest point sampling",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("count", "integer", 1000, minimum=1, help="Number of points to keep")
    ],
)
def farthest_point_sampling(context: RunContext, cloud: File, count: int) -> File:
    """Keep a set number of points that are spread as evenly as possible.

    Points are chosen one after the other, each as far as possible from those before.
    This takes long for many points: their number times the number to keep can be at
    most 20 billion.
    """
    found = pc.open_cloud(cloud)
    if min(count, found.count) * found.count > _MOST_FARTHEST:
        raise ToolError(
            f"{count:,} of {found.count:,} points would take too long; keep fewer, or"
            ' use "Thin by distance"'
        )
    data = pc.load(found, context)
    if count >= len(data):
        return keep(context, found, "sampled", np.ones(len(data), bool))
    points = metres_of(data, context)
    chosen = pm.farthest(points, count, part_of(context, 0.1, 0.8))
    return keep(context, found, "sampled", chosen)


# --- noise


@tools.tool(
    "remove_outliers",
    "Remove outliers",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "method",
            "choice",
            "statistical",
            choices=("statistical", "radius"),
            help="Statistical compares the distance to the neighbours with that of all"
            " points; radius counts the neighbours within a distance",
        ),
        Param(
            "neighbours",
            "integer",
            8,
            minimum=1,
            maximum=200,
            help="Neighbours to measure, or that a point needs within the radius",
        ),
        Param(
            "factor",
            "number",
            2,
            minimum=0,
            help="Only for the statistical method: how many standard deviations above"
            " the mean the distance to the neighbours can be",
        ),
        Param(
            "radius",
            "number",
            1,
            minimum=0.0001,
            help="Only for the radius method: metres",
        ),
        NOISE_ACTION,
    ],
)
def remove_outliers(
    context: RunContext,
    cloud: File,
    method: str,
    neighbours: int,
    factor: float,
    radius: float,
    action: str,
) -> File:
    """Remove points that are far from all others, such as birds and wrong echoes.

    Points that are higher than the mean of their neighbours are marked as high noise,
    the others as low noise. Points with a noise class already are not used, and are
    removed too.
    """
    data = pc.load(
        pc.open_cloud(cloud), context, ["classification"], limit=pc.NEIGHBOURS
    )
    noise = np.isin(data["classification"], pc.NOISE)
    usable = np.flatnonzero(~noise)
    pm.check_neighbours(len(usable), neighbours)
    points = metres_of(data, context)[usable]
    far = np.empty(len(points))
    middle = np.empty(len(points))
    progress = part_of(context, 0.1, 0.8)
    for part, distances, found in pm.nearest(points, neighbours + 1, progress):
        # The farthest neighbour decides whether there are enough within the radius.
        far[part] = (
            distances[:, 1:].mean(axis=1)
            if method == "statistical"
            else distances[:, -1]
        )
        middle[part] = points[found[:, 1:], 2].mean(axis=1)
    limit = far.mean() + factor * far.std() if method == "statistical" else radius
    # Equal distances can differ by a rounding error.
    wrong = far > limit * (1 + 1e-9)
    noise[usable] = wrong
    high = data["classification"] == pc.HIGH_NOISE
    high[usable] = points[:, 2] > middle
    return without_noise(context, data.cloud, noise, action, high)


@tools.tool(
    "mark_low_noise",
    "Mark low noise",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("cell_size", "number", 10, minimum=0.01, help="Metres"),
        Param(
            "gap",
            "number",
            1,
            minimum=0.001,
            help="Metres that a point has to be below the next one",
        ),
        Param(
            "action",
            "choice",
            "mark as noise",
            choices=("mark as noise", "remove"),
            help="Marked points stay in the file with the class low noise",
        ),
    ],
)
def mark_low_noise(
    context: RunContext, cloud: File, cell_size: float, gap: float, action: str
) -> File:
    """Find single points far below the ground, before the ground is classified.

    This is the extended local minimum method of Chen et al. (2012): in each cell, the
    lowest point is noise if the next one is higher by at least the gap. The same is
    then done with the next point. Groups of low points at the same height are not
    found; larger cells help against them.
    """
    data = pc.load(pc.open_cloud(cloud), context, ["classification", "withheld"])
    noise = data["classification"] == pc.LOW_NOISE
    usable = (data["withheld"] == 0) & ~np.isin(data["classification"], pc.NOISE)
    points = metres_of(data, context)
    if usable.any():
        noise[usable] = low_noise(points[usable], cell_size, gap)
    return without_noise(context, data.cloud, noise, action, False)


FIELD = Param("field", "field", "z", help="Such as z, intensity or an extra field")


def _by_limits(
    context: RunContext,
    cloud: File,
    field: str,
    limits: Callable[[Numbers], list[float]],
) -> File:
    """Keep the points whose value is between limits that depend on all values."""
    found = pc.open_cloud(cloud)
    used = found.field(field)
    found.require_points()
    if found.count > pc.IN_MEMORY:
        raise ToolError(
            f"{found.name} has {found.count:,} points; this tool can use at most"
            f" {pc.IN_MEMORY:,}"
        )
    parts = [pc.field_values(p, used) for p in found.chunks(context, 0, 0.4)]
    values = np.concatenate(parts)
    known = ~np.isnan(values)
    if not known.any():
        raise ToolError(f'No point has a value in "{used.name}"')
    low, high = limits(values[known])
    context.log(f'Values of "{used.name}" from {low:.6g} to {high:.6g} are kept')
    with np.errstate(invalid="ignore"):
        chosen = (values >= low) & (values <= high)
    return keep(context, found, "without extremes", chosen, 0.5)


@tools.tool(
    "remove_statistical_extremes",
    "Remove statistical extremes",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "factor",
            "number",
            1.5,
            minimum=0,
            help="How many times the quartile range a value can be outside of it",
        ),
    ],
)
def remove_statistical_extremes(
    context: RunContext, cloud: File, field: str, factor: float
) -> File:
    """Remove points whose value is far outside the middle half of all values.

    The quartile range is the distance between the value that a quarter of the points is
    below and the one that a quarter is above. Points without a value are removed too.
    """

    def limits(values: Numbers) -> list[float]:
        low, high = np.percentile(values, [25, 75])
        reach = factor * (high - low)
        return [float(low - reach), float(high + reach)]

    return _by_limits(context, cloud, field, limits)


@tools.tool(
    "remove_by_median_deviation",
    "Remove by median deviation",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "factor",
            "number",
            3,
            minimum=0,
            help="How many deviations a value can be from the median",
        ),
    ],
)
def remove_by_median_deviation(
    context: RunContext, cloud: File, field: str, factor: float
) -> File:
    """Remove points whose value is far from the median.

    The deviation is the median of the distances to the median, times 1.4826, which is
    the standard deviation if values are spread normally. Unlike that, extremes hardly
    change it. Points without a value are removed too.
    """

    def limits(values: Numbers) -> list[float]:
        middle = float(np.median(values))
        reach = factor * 1.4826 * float(np.median(np.abs(values - middle)))
        return [middle - reach, middle + reach]

    return _by_limits(context, cloud, field, limits)


@tools.tool(
    "filter_by_elevation_raster",
    "Filter by elevation raster",
    inputs=[
        CLOUD,
        Port("heights", "raster", help="Elevations in metres, such as a terrain model"),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "below",
            "number",
            1,
            help="How far below the surface points can be, in metres",
        ),
        Param(
            "above",
            "number",
            1,
            help="How far above the surface points can be, in metres; negative values"
            " mean that they have to be below it",
        ),
        Param("invert", "boolean", False, help="Remove these points instead"),
    ],
)
def filter_by_elevation_raster(
    context: RunContext,
    cloud: File,
    heights: Raster,
    band: int,
    below: float,
    above: float,
    invert: bool,
) -> File:
    """Keep the points near a surface, such as those within a metre of the terrain.

    The surface is interpolated between the centres of the cells. Points outside of the
    raster, or over cells without data, are removed in any case.
    """
    if below + above < 0:
        raise ToolError("There is no height between these limits")
    found = pc.open_cloud(cloud)

    def chosen(points: Points) -> Numbers:
        height = above_raster(context, found, points, heights, band)
        with np.errstate(invalid="ignore"):
            near = (height >= -below - 1e-9) & (height <= above + 1e-9)
        return (near != invert) & ~np.isnan(height)

    return pc.selected(context, cloud, "near the surface", chosen)


def above_raster(
    context: RunContext, cloud: Cloud, points: Points, heights: Raster, band: int
) -> Numbers:
    """Return the metres of points above a raster, NaN where it has no data."""
    crs = cloud.require_system()
    unit = cloud.height_unit or pc.length_unit(pc.horizontal(cloud.system))
    with open_raster(heights) as reader:
        reader.check_band(band)
        x, y = move_points(crs, reader.grid.crs, points["x"], points["y"])
        surface = reader.at(band, x, y, smooth=True)
    return points["z"] * unit - surface
