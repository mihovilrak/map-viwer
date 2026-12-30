"""Point clouds: find the ground, heights above it, trees and groups of points."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _ground_math as ground
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library._point_clouds import CLOUD, RESULT, Cloud, Extra, Loaded, Numbers
from mapviewer.library._point_expressions import Expression
from mapviewer.library._raster import BAND, part_of
from mapviewer.library.point_cloud_thinning import (
    above_raster,
    metres_of,
    read_areas,
    usable_fields,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

CELL_SIZE = Param(
    "cell_size",
    "number",
    1,
    minimum=0.01,
    help="Metres; about the distance between two points",
)
SLOPE = Param(
    "slope",
    "number",
    15,
    minimum=0,
    maximum=1000,
    help="Percent; a little more than the steepest ground",
)
CLEAR = Param(
    "clear_classes",
    "boolean",
    False,
    help="Give all other points the class Unclassified. Otherwise classes such as"
    " Building are kept",
)
FLAT = Param(
    "distance_in",
    "choice",
    "space",
    choices=("space", "plan"),
    help="Whether heights count for the distance; in plan, a tree and the ground below"
    " it are together",
)

Method = Callable[[Numbers, Callable[[float], None]], Numbers]


def add_field(
    context: RunContext, cloud: Cloud, what: str, field: Extra, values: Numbers
) -> File:
    """Write a cloud with a new field."""
    with pc.create(
        Workspace.of(context), cloud, pc.title(cloud, what), extra=[field]
    ) as output:
        for points in cloud.chunks(context, 0.8):
            part = slice(points.first, points.first + len(points))
            output.write(points, **{field.name: values[part]})
    return output.file


# --- ground


def _find_ground(context: RunContext, cloud: File, clear: bool, method: Method) -> File:
    """Write a cloud with the class ground from one of the methods."""
    data = pc.load(pc.open_cloud(cloud), context, ["classification", "withheld"])
    classes = data["classification"]
    used = (data["withheld"] == 0) & ~np.isin(classes, pc.NOISE)
    if not used.any():
        raise ToolError("All points are noise or marked as deleted")
    points = metres_of(data, context)[used]
    found = method(points, part_of(context, 0.1, 0.8))
    old = classes[used]
    others = np.where(clear | (old == pc.GROUND) | (old == 0), 1, old)
    classes[used] = np.where(found, pc.GROUND, others)
    share = found.mean()
    context.log(f"{int(found.sum()):,} points are ground ({share:.0%})")
    return _with_classes(context, data.cloud, "with ground", classes)


def _with_classes(
    context: RunContext, cloud: Cloud, what: str, classes: Numbers
) -> File:
    with pc.create(
        Workspace.of(context),
        cloud,
        pc.title(cloud, what),
        largest_class=int(classes.max(initial=0)),
    ) as output:
        for points in cloud.chunks(context, 0.8):
            part = slice(points.first, points.first + len(points))
            output.write(points, classification=classes[part])
    return output.file


@tools.tool(
    "classify_ground_smrf",
    "Classify ground (SMRF)",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        CELL_SIZE,
        Param(
            "window",
            "number",
            18,
            minimum=0.01,
            help="Metres; half the width of the largest building",
        ),
        SLOPE,
        Param(
            "threshold",
            "number",
            0.5,
            minimum=0,
            help="Metres that ground points can be above or below the surface",
        ),
        Param(
            "scaling",
            "number",
            1.25,
            minimum=0,
            help="More metres for each 100 % of slope",
        ),
        CLEAR,
    ],
)
def classify_ground_smrf(
    context: RunContext,
    cloud: File,
    cell_size: float,
    window: float,
    slope: float,
    threshold: float,
    scaling: float,
    clear_classes: bool,
) -> File:
    """Find the ground with the simple morphological filter; a good first choice.

    This is the method of Pingel et al. (2013). It takes the lowest point of each cell,
    removes everything that rises more steeply than the slope with larger and larger
    windows, and keeps the points near the surface that is left. If buildings are taken
    for ground, make the window larger or the slope smaller; if hills get holes, the
    other way round. Points with a noise class, or marked as deleted, are not used and
    stay as they are.
    """
    return _find_ground(
        context,
        cloud,
        clear_classes,
        lambda points, progress: ground.smrf(
            points, cell_size, window, slope / 100, threshold, scaling, progress
        ),
    )


@tools.tool(
    "classify_ground_pmf",
    "Classify ground (PMF)",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        CELL_SIZE,
        Param(
            "window",
            "number",
            33,
            minimum=0.01,
            help="Metres; the width of the largest building",
        ),
        SLOPE,
        Param(
            "initial_distance",
            "number",
            0.5,
            minimum=0,
            help="Metres that the smallest window may lower the ground, and that ground"
            " points can be from the surface",
        ),
        Param(
            "maximum_distance",
            "number",
            3,
            minimum=0,
            help="Metres that the largest windows may lower the ground",
        ),
        CLEAR,
    ],
)
def classify_ground_pmf(
    context: RunContext,
    cloud: File,
    cell_size: float,
    window: float,
    slope: float,
    initial_distance: float,
    maximum_distance: float,
    clear_classes: bool,
) -> File:
    """Find the ground with the progressive morphological filter.

    This is the method of Zhang et al. (2003). The lowest points of all cells are opened
    with windows that double in size; cells that become much lower are objects. Ground
    points are near the surface through the other cells. "Classify ground (SMRF)" is a
    later method that is less sensitive to its settings. Points with a noise class, or
    marked as deleted, are not used and stay as they are.
    """
    if maximum_distance < initial_distance:
        raise ToolError("The maximum distance is below the initial one")
    return _find_ground(
        context,
        cloud,
        clear_classes,
        lambda points, progress: ground.pmf(
            points,
            cell_size,
            window,
            slope / 100,
            initial_distance,
            maximum_distance,
            progress,
        ),
    )


_TERRAIN = {"flat": 3, "hilly": 2, "steep": 1}


@tools.tool(
    "classify_ground_cloth",
    "Classify ground (cloth)",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        CELL_SIZE,
        Param(
            "terrain",
            "choice",
            "hilly",
            choices=tuple(_TERRAIN),
            help="How stiff the cloth is: stiff for flat land, soft for mountains",
        ),
        Param(
            "distance",
            "number",
            0.5,
            minimum=0,
            help="Metres that ground points can be from the cloth",
        ),
        Param(
            "steep_edges",
            "boolean",
            True,
            help="Press the cloth to the ground at steep edges, where it would hang in"
            " the air",
        ),
        Param(
            "iterations",
            "integer",
            500,
            minimum=1,
            maximum=2000,
            help="Most steps of the simulation",
        ),
        CLEAR,
    ],
)
def classify_ground_cloth(
    context: RunContext,
    cloud: File,
    cell_size: float,
    terrain: str,
    distance: float,
    steep_edges: bool,
    iterations: int,
    clear_classes: bool,
) -> File:
    """Find the ground by dropping a cloth on the points, which are turned upside down.

    This is the cloth simulation of Zhang et al. (2016). The cloth lies on the ground
    and spans the holes that buildings and trees leave. It needs no slope or window, but
    knows only three kinds of terrain. Points with a noise class, or marked as deleted,
    are not used and stay as they are.
    """
    return _find_ground(
        context,
        cloud,
        clear_classes,
        lambda points, progress: ground.cloth(
            points,
            cell_size,
            _TERRAIN[terrain],
            distance,
            steep_edges,
            iterations,
            progress,
        ),
    )


@tools.tool(
    "classify_ground_skewness",
    "Classify ground (skewness)",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[CLEAR],
)
def classify_ground_skewness(
    context: RunContext, cloud: File, clear_classes: bool
) -> File:
    """Find flat ground from the heights alone, without any settings.

    This is the skewness balancing of Bartels et al. (2006). Heights of bare ground are
    spread evenly around their mean, and objects pull them to one side. The highest
    points are removed until the heights are balanced. All ground points are then lower
    than all others, so this only suits flat land. Mark low noise first. Points with a
    noise class, or marked as deleted, are not used and stay as they are.
    """
    return _find_ground(
        context, cloud, clear_classes, lambda points, _: ground.skewness(points[:, 2])
    )


# --- heights

HEIGHT = Extra("height_above_ground", "f4", "Metres")
REPLACE = Param(
    "replace_heights",
    "boolean",
    False,
    help='Write the result to z instead of the extra field "height_above_ground"',
)


def _ground_of(data: Loaded, points: Numbers) -> tuple[Numbers, Numbers]:
    """Return the places and heights of the ground points.

    Raises:
        ToolError: If there are none.
    """
    used = (data["classification"] == pc.GROUND) & (data["withheld"] == 0)
    if not used.any():
        raise ToolError(
            f"{data.cloud.name} has no points of the class Ground; find them first, for"
            ' example with "Classify ground (SMRF)"'
        )
    return points[used, :2], points[used, 2]


def _write_heights(
    context: RunContext, cloud: Cloud, heights: Numbers, replace: bool
) -> File:
    """Write heights above the ground, in metres; NaN where they are not known."""
    missing = int(np.isnan(heights).sum())
    if missing:
        context.log(
            f"{missing:,} points have no ground near them"
            + (" and were left out" if replace else "; their field is empty (NaN)"),
            "warning",
        )
    if not replace:
        return add_field(context, cloud, "with heights", HEIGHT, heights)
    unit = cloud.height_unit or pc.length_unit(pc.horizontal(cloud.system))
    with pc.create(
        Workspace.of(context), cloud, pc.title(cloud, "above ground")
    ) as output:
        for points in cloud.chunks(context, 0.8):
            part = heights[points.first : points.first + len(points)]
            known = ~np.isnan(part)
            output.write(points.take(known), z=part[known] / unit)
    return output.file


@tools.tool(
    "height_above_ground",
    "Height above ground",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "neighbours",
            "integer",
            1,
            minimum=1,
            maximum=100,
            help="Number of the nearest ground points to use; near ones count more",
        ),
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=0.001,
            help="Metres; points without ground this near get no height. Empty: no"
            " limit",
        ),
        REPLACE,
    ],
)
def height_above_ground(
    context: RunContext,
    cloud: File,
    neighbours: int,
    maximum_distance: float | None,
    replace_heights: bool,
) -> File:
    """Calculate how high each point is above the nearest ground points.

    Ground points are those with the class 2. The nearest ones are looked for in plan.
    With several, their heights are averaged; the weight is one divided by the distance.
    Ground points themselves get about 0. Steep land needs "Height above ground
    (triangles)".
    """
    data = pc.load(
        pc.open_cloud(cloud),
        context,
        ["classification", "withheld"],
        limit=pc.NEIGHBOURS,
    )
    points = metres_of(data, context)
    places, heights = _ground_of(data, points)
    count = min(neighbours, len(places))
    tree = pm.cKDTree(places)
    result = np.empty(len(data))
    for part in pm.parts(len(data), part_of(context, 0.1, 0.8)):
        apart, found = tree.query(points[part, :2], k=[*range(1, count + 1)])
        known = heights[found]
        # A point at the same place counts alone.
        weights = 1 / np.maximum(apart, 1e-9)
        level = (known * weights).sum(axis=1) / weights.sum(axis=1)
        if maximum_distance is not None:
            level[apart[:, 0] > maximum_distance] = np.nan
        result[part] = points[part, 2] - level
    return _write_heights(context, data.cloud, result, replace_heights)


def heights_above_ground(context: RunContext, data: Loaded, points: Numbers) -> Numbers:
    """Return the heights of points above triangles between the ground points."""
    places, heights = _ground_of(data, points)
    if len(places) > pm.MOST_CORNERS:
        context.log(
            f"There are {len(places):,} ground points; about {pm.MOST_CORNERS:,} of"
            " them, spread evenly, are used"
        )
    context.progress(0.3)
    return points[:, 2] - pm.surface(places, heights, points[:, :2])


@tools.tool(
    "height_above_ground_triangles",
    "Height above ground (triangles)",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[REPLACE],
)
def height_above_ground_triangles(
    context: RunContext, cloud: File, replace_heights: bool
) -> File:
    """Calculate how high each point is above a surface between the ground points.

    The points with the class 2 are joined with triangles. Under buildings and trees,
    the surface goes on evenly, so this suits slopes better than the nearest ground
    points.
    Beyond the outermost ground points, the nearest one counts.
    """
    data = pc.load(pc.open_cloud(cloud), context, ["classification", "withheld"])
    points = metres_of(data, context)
    result = heights_above_ground(context, data, points)
    return _write_heights(context, data.cloud, result, replace_heights)


@tools.tool(
    "height_above_terrain_raster",
    "Height above terrain raster",
    inputs=[CLOUD, Port("heights", "raster", help="Terrain model in metres")],
    outputs=[RESULT],
    params=[BAND, REPLACE],
)
def height_above_terrain_raster(
    context: RunContext, cloud: File, heights: Raster, band: int, replace_heights: bool
) -> File:
    """Calculate how high each point is above a terrain model.

    The model is interpolated between the centres of its cells. Points outside of it, or
    over cells without data, get no height. Make sure that both have heights above the
    same zero: the ellipsoid and the sea can be 50 m apart.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    result = np.empty(_checked(found))
    for points in found.chunks(context, 0, 0.7):
        part = slice(points.first, points.first + len(points))
        result[part] = above_raster(context, found, points, heights, band)
    if np.isnan(result).all():
        raise ToolError("No point is over a cell with data")
    return _write_heights(context, found, result, replace_heights)


def _checked(cloud: Cloud) -> int:
    if cloud.count > pc.MAX_POINTS // 5:
        raise ToolError(f"{cloud.name} has too many points; divide it into tiles first")
    return cloud.count


# --- other classes


@tools.tool(
    "assign_point_values",
    "Assign point values",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "field",
            "field",
            "classification",
            help="Field to change, or the name of a new one",
        ),
        Param(
            "value",
            "expression",
            help='The new value: a number, or a calculation such as "z" * 0.3048',
        ),
        Param(
            "condition",
            "expression",
            "",
            help="Only change points for which it is true, such as"
            ' "classification" = 1. Empty: all',
        ),
    ],
)
def assign_point_values(
    context: RunContext, cloud: File, field: str, value: str, condition: str
) -> File:
    """Write a value to a field of some points, or of all.

    Values and conditions have the same form as in the attribute table, but only for
    numbers. A name that is not there yet makes a new field with decimal numbers, which
    is empty (NaN) where the condition is not true. The name of another field as value
    copies it. Points for which the value cannot be calculated keep theirs.
    """
    found = pc.open_cloud(cloud)
    fields = usable_fields(found)
    known = {name.casefold(): name for name in found.fields}
    target = known.get(field.strip().casefold())
    extra = []
    if target is None:
        extra = [Extra(new_name(field), "f8", "")]
        target = extra[0].name
    else:
        found.field(target)
    number = Expression(value, fields, "number")
    test = Expression(condition, fields, "condition") if condition.strip() else None
    changed = 0
    largest = 0
    if target == "classification":
        for points in found.chunks(context, 0, 0.4):
            values = number.values(points.__getitem__, len(points))
            values = values[~np.isnan(values)]
            largest = max(largest, 255 if values.max(initial=0) > 31 else 0)
    with pc.create(
        Workspace.of(context),
        found,
        pc.title(found, "changed"),
        extra=extra,
        largest_class=largest,
    ) as output:
        for points in found.chunks(context, 0.4):
            values = number.values(points.__getitem__, len(points))
            chosen = ~np.isnan(values)
            if test is not None:
                chosen &= test.true(points.__getitem__, len(points))
            old = np.full(len(points), np.nan) if extra else points[target]
            kind = np.dtype("f8") if extra else np.dtype(found.fields[target].type)
            changed += int(chosen.sum())
            output.write(points, **{target: _mixed(target, kind, chosen, values, old)})
    context.log(f"{changed:,} of {found.count:,} points were changed")
    return output.file


def new_name(name: str) -> str:
    """Check the name of a new field.

    Raises:
        ToolError: If the LAS format cannot hold it.
    """
    name = name.strip()
    if not name or not name.isprintable() or len(name.encode()) > 31:
        raise ToolError(
            "The name of a new field can have 1 to 31 letters; special letters count"
            " twice"
        )
    if name in ("X", "Y", "Z"):
        raise ToolError(f'"{name}" cannot be the name of a new field')
    return name


def _mixed(
    name: str, kind: np.dtype[Any], chosen: Numbers, values: Numbers, old: Numbers
) -> Numbers:
    """Put new values among old ones, if they fit the field."""
    new = values[chosen]
    if kind.kind in "iu" and new.size:
        limits = np.iinfo(kind)
        whole = np.rint(new)
        if (np.abs(new - whole) > 1e-6).any():
            raise ToolError(f'The field "{name}" only holds whole numbers')
        if whole.min() < limits.min or whole.max() > float(limits.max):
            raise ToolError(
                f'The field "{name}" holds numbers from {limits.min} to {limits.max}'
            )
        new = whole.astype(kind)
    elif kind.itemsize == 4 and new.size and np.abs(new).max() > 3.4e38:
        raise ToolError(f'The numbers are too large for the field "{name}"')
    result = old.copy()
    result[chosen] = new
    return result


@tools.tool(
    "classify_from_polygons",
    "Classify from polygons",
    inputs=[CLOUD, Port("polygons", "vector", help="Such as buildings or lakes")],
    outputs=[RESULT],
    params=[
        Param(
            "value",
            "integer",
            6,
            minimum=0,
            maximum=255,
            help="Class for the points inside, such as 6 for buildings or 9 for water",
        ),
        Param(
            "value_field",
            "text",
            "",
            help="Or a number field of the polygons with the value for each",
        ),
        Param(
            "target",
            "text",
            "classification",
            help="Field of the points to change, or the name of a new one",
        ),
        Param(
            "only_classes",
            "text",
            "",
            help="Only change points of these classes, separated by commas, such as"
            " Unclassified; empty for all",
        ),
    ],
)
def classify_from_polygons(
    context: RunContext,
    cloud: File,
    polygons: Vector,
    value: int,
    value_field: str,
    target: str,
    only_classes: str,
) -> File:
    """Give the points inside polygons a class or another value.

    Points outside keep their value; a new field is 0 there. Where polygons overlap, the
    one with the highest id counts. Polygons without a value are left out. The cloud
    needs to say its coordinate system.
    """
    found = pc.open_cloud(cloud)
    ws = Workspace.of(context)
    known = {name.casefold(): name for name in found.fields}
    name = known.get(target.strip().casefold())
    extra = []
    if name is None:
        extra = [Extra(new_name(target), "f8", "From polygons")]
        name = extra[0].name
    kind = np.dtype("f8") if extra else np.dtype(found.field(name).type)
    classes = pc.read_classes(only_classes) if only_classes.strip() else None
    areas = []
    for area in read_areas(ws, found, polygons, value_field.strip() or None):
        area.value = value if not value_field.strip() else area.value
        if area.value is not None and np.isfinite(area.value):
            areas.append(area)
    if not areas:
        raise ToolError(f'No polygon has a value in "{value_field.strip()}"')
    largest = max(float(area.value or 0) for area in areas)
    changed = 0
    with pc.create(
        ws,
        found,
        pc.title(found, "classified"),
        extra=extra,
        largest_class=int(min(largest, 255)) if name == "classification" else 0,
    ) as output:
        for points in found.chunks(context):
            values = np.full(len(points), np.nan)
            x, y = points["x"], points["y"]
            for area in areas:
                context.check_cancelled()
                values[area.holds(x, y)] = area.value
            chosen = ~np.isnan(values)
            if classes is not None:
                chosen &= np.isin(points["classification"], classes)
            old = np.zeros(len(points)) if extra else points[name]
            changed += int(chosen.sum())
            output.write(points, **{name: _mixed(name, kind, chosen, values, old)})
    context.log(f"{changed:,} of {found.count:,} points were changed")
    return output.file


@tools.tool(
    "clean_classification",
    "Clean classification",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "neighbours",
            "integer",
            8,
            minimum=1,
            maximum=100,
            help="Number of the nearest points that vote",
        ),
        Param(
            "only_classes",
            "text",
            "",
            help="Only change points of these classes, separated by commas; empty for"
            " all. All points vote",
        ),
    ],
)
def clean_classification(
    context: RunContext, cloud: File, neighbours: int, only_classes: str
) -> File:
    """Give each point the class that most of its neighbours have.

    This removes single points with a wrong class. A point also votes itself, and keeps
    its class if that has as many votes as any other. All points vote with their old
    class, so the order in the file does not matter.
    """
    wanted = pc.read_classes(only_classes) if only_classes.strip() else None
    data = pc.load(
        pc.open_cloud(cloud), context, ["classification"], limit=pc.NEIGHBOURS
    )
    pm.check_neighbours(len(data), neighbours)
    points = metres_of(data, context)
    names, classes = np.unique(data["classification"], return_inverse=True)
    result = np.empty(len(data), np.int64)
    progress = part_of(context, 0.1, 0.8)
    for part, _, found in pm.nearest(points, neighbours + 1, progress):
        rows = np.arange(len(found))
        # Among many points at one place, the point itself may not be found.
        lost = ~(found == rows[:, None] + part.start).any(axis=1)
        found[lost, -1] = rows[lost] + part.start
        votes = np.zeros((len(found), len(names)), np.int32)
        np.add.at(votes, (rows[:, None], classes[found]), 1)
        own = classes[part]
        best = votes.argmax(axis=1)
        result[part] = np.where(votes[rows, own] >= votes[rows, best], own, best)
    old = data["classification"]
    new = names[result]
    if wanted is not None:
        new = np.where(np.isin(old, wanted), new, old)
    context.log(f"{int((new != old).sum()):,} points got another class")
    return _with_classes(context, data.cloud, "cleaned", new)


# --- trees and groups


@tools.tool(
    "segment_trees",
    "Segment trees",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "cell_size",
            "number",
            0.5,
            minimum=0.01,
            help="Metres; about the distance between two points",
        ),
        Param(
            "minimum_height",
            "number",
            2,
            minimum=0,
            help="Metres above the ground; lower trees and points are left out",
        ),
        Param(
            "spacing",
            "number",
            2,
            minimum=0.01,
            maximum=100,
            help="Metres; smallest distance between two tree tops",
        ),
        Param(
            "smoothing",
            "number",
            0.5,
            minimum=0,
            maximum=100,
            help="Metres; evens out the canopy, so that branches do not count as tops",
        ),
        pc.classes_param(
            "classes",
            "0, 1, Low vegetation, Medium vegetation, High vegetation",
            "Points that can belong to a tree",
        ),
    ],
)
def segment_trees(
    context: RunContext,
    cloud: File,
    cell_size: float,
    minimum_height: float,
    spacing: float,
    smoothing: float,
    classes: str,
) -> File:
    """Give the points of each tree a number.

    The highest points above the ground make a raster of the canopy. From each of its
    cells, a path climbs to a tree top, and all cells whose paths end at the same top
    are one tree. This is a watershed of the canopy turned upside down; trees under
    others are not found. The field "tree_id" counts from the highest tree; it is 0 for points
    without a tree. The ground has to be classified first.
    """
    numbers = pc.read_classes(classes)
    data = pc.load(pc.open_cloud(cloud), context, ["classification", "withheld"])
    points = metres_of(data, context)
    heights = heights_above_ground(context, data, points)
    used = (data["withheld"] == 0) & np.isin(data["classification"], numbers)
    context.progress(0.5)
    result = np.zeros(len(data), np.int64)
    if used.any():
        raster = pm.Raster.over(points[used], cell_size, ground.MOST_CELLS)
        canopy = -raster.lowest(-heights[used])
        canopy = _smoothed(canopy, smoothing / cell_size)
        trees, count = ground.trees(raster, canopy, minimum_height, spacing)
        context.progress(0.7)
        result[used] = trees[raster.cell]
        result[heights < minimum_height] = 0
        # Tops without any point high enough are no trees.
        kept = np.unique(result)
        kept = kept[kept > 0]
        order = np.zeros(count + 1, np.int64)
        order[kept] = np.arange(1, len(kept) + 1)
        result = order[result]
        context.log(f"{len(kept):,} trees")
    return add_field(
        context, data.cloud, "with trees", Extra("tree_id", "u4", "0: no tree"), result
    )


def _smoothed(canopy: Numbers, sigma: float) -> Numbers:
    """Fill single empty cells of a canopy, and even it out."""
    known = ~np.isnan(canopy)
    heights = np.where(known, np.maximum(canopy, 0), 0)
    around = np.ones((3, 3))
    total = ndimage.convolve(heights, around, mode="constant")
    count = ndimage.convolve(known.astype(float), around, mode="constant")
    heights = np.where(~known & (count >= 5), total / np.maximum(count, 1), heights)
    return ndimage.gaussian_filter(heights, sigma) if sigma > 0 else heights


MINIMUM = Param(
    "minimum_points",
    "integer",
    10,
    minimum=1,
    help="Smaller groups get the number 0",
)
CLUSTER = Extra("cluster_id", "u4", "0: no group")


def _places(data: Loaded, context: RunContext, distance_in: str) -> Numbers:
    points = metres_of(data, context)
    return points if distance_in == "space" else points[:, :2]


@tools.tool(
    "cluster_points",
    "Cluster points",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "distance",
            "number",
            1,
            minimum=0.0001,
            help="Metres; points that are this near are in the same group",
        ),
        MINIMUM,
        Param(
            "maximum_points",
            "integer",
            None,
            minimum=1,
            help="Larger groups get the number 0 too; empty for no limit",
        ),
        FLAT,
    ],
)
def cluster_points(
    context: RunContext,
    cloud: File,
    distance: float,
    minimum_points: int,
    maximum_points: int | None,
    distance_in: str,
) -> File:
    """Number groups of points that are apart from others, such as cars or poles.

    Two points are in the same group if there is a chain of points between them with
    steps up to the distance. The field "cluster_id" counts the groups in the order of
    the file. Remove the ground first, because it joins everything that stands on it.
    """
    if maximum_points is not None and maximum_points < minimum_points:
        raise ToolError("The maximum of points is below the minimum")
    data = pc.load(pc.open_cloud(cloud), context, limit=pc.NEIGHBOURS)
    labels = pm.groups(
        _places(data, context, distance_in), distance, 1, part_of(context, 0.1, 0.8)
    )
    result = pm.drop_small_groups(labels, minimum_points, maximum_points)
    context.log(f"{int(result.max()):,} groups")
    return add_field(context, data.cloud, "with groups", CLUSTER, result)


@tools.tool(
    "cluster_points_dbscan",
    "Cluster points (DBSCAN)",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("distance", "number", 1, minimum=0.0001, help="Metres"),
        Param(
            "minimum_points",
            "integer",
            8,
            minimum=1,
            maximum=1000,
            help="Points, itself included, that a point needs within the distance to"
            " belong to the inside of a group",
        ),
        FLAT,
    ],
)
def cluster_points_dbscan(
    context: RunContext,
    cloud: File,
    distance: float,
    minimum_points: int,
    distance_in: str,
) -> File:
    """Number groups of dense points; scattered points between them belong to none.

    Points with enough others around them make up the inside of groups. Other points
    join the nearest of these within the distance, or get the number 0. Unlike "Cluster
    points", a thin chain of points does not join two groups.
    """
    data = pc.load(pc.open_cloud(cloud), context, limit=pc.NEIGHBOURS)
    labels = pm.groups(
        _places(data, context, distance_in),
        distance,
        minimum_points,
        part_of(context, 0.1, 0.8),
    )
    context.log(f"{int(labels.max(initial=-1)) + 1:,} groups")
    return add_field(context, data.cloud, "with groups", CLUSTER, labels + 1)


_SAMPLE = 200_000


@tools.tool(
    "cluster_points_k_means",
    "Cluster points (k-means)",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("count", "integer", 10, minimum=1, maximum=1000, help="Number of groups"),
        FLAT,
        Param("seed", "integer", 1, minimum=0, maximum=2**32 - 1, help="Start value"),
    ],
)
def cluster_points_k_means(
    context: RunContext, cloud: File, count: int, distance_in: str, seed: int
) -> File:
    """Divide the points into a set number of compact groups.

    Each point belongs to the group with the nearest centre, and the centres are the
    middle of their points. The start is random; the same seed gives the same result.
    The centres of clouds with more than 200,000 points are found with a random part.
    """
    data = pc.load(pc.open_cloud(cloud), context)
    points = _places(data, context, distance_in)
    if count > len(points):
        raise ToolError(f"There are only {len(points)} points for {count} groups")
    sample = points
    if len(points) > _SAMPLE:
        rng = np.random.default_rng(seed)
        sample = points[rng.choice(len(points), _SAMPLE, replace=False)]
    different = len(np.unique(sample, axis=0)) if count > 1 else count
    if count > different:
        raise ToolError(f"There are only {different} different places for the groups")
    model = KMeans(count, n_init=3, random_state=seed).fit(sample)
    centres = pm.cKDTree(model.cluster_centers_)
    labels = np.empty(len(points), np.int64)
    for part in pm.parts(len(points), part_of(context, 0.4, 0.8)):
        labels[part] = centres.query(points[part])[1]
    names = np.unique(labels, return_index=True)[1]
    order = np.argsort(np.argsort(names))
    return add_field(
        context,
        data.cloud,
        "with groups",
        CLUSTER,
        order[np.unique(labels, return_inverse=True)[1]] + 1,
    )
