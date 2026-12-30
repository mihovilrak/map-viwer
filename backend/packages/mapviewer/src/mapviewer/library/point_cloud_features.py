"""Point clouds: values from the neighbours of each point, colours and order."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import File, Raster
from mapviewer.errors import ToolError
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library._point_clouds import (
    CLOUD,
    RESULT,
    Cloud,
    Extra,
    Loaded,
    Numbers,
    Points,
)
from mapviewer.library._raster import move_points, open_raster, part_of
from mapviewer.library.point_cloud_classes import add_field
from mapviewer.library.point_cloud_thinning import metres_of
from mapviewer.library.terrain import RAMPS
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

NEIGHBOURS = Param(
    "neighbours",
    "integer",
    12,
    minimum=3,
    maximum=200,
    help="Number of the nearest points to look at; more give smoother results",
)


def add_fields(
    context: RunContext, cloud: Cloud, what: str, fields: dict[Extra, Numbers]
) -> File:
    """Write a cloud with several new fields."""
    with pc.create(
        Workspace.of(context), cloud, pc.title(cloud, what), extra=list(fields)
    ) as output:
        for points in cloud.chunks(context, 0.85):
            part = slice(points.first, points.first + len(points))
            values = {field.name: v[part] for field, v in fields.items()}
            output.write(points, **values)
    return output.file


def _each_shape(
    context: RunContext,
    cloud: File,
    neighbours: int,
    use: Callable[[slice, pm.Shape], None],
) -> Loaded:
    """Describe the neighbours of each point, itself included."""
    data = pc.load(pc.open_cloud(cloud), context, limit=pc.NEIGHBOURS)
    pm.check_neighbours(len(data), neighbours)
    points = metres_of(data, context)
    progress = part_of(context, 0.1, 0.85)
    for part, _, found in pm.nearest(points, neighbours + 1, progress):
        use(part, pm.shapes(points, found, part))
    return data


# --- surfaces around points


@tools.tool(
    "normals_and_curvature",
    "Normals and curvature",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[NEIGHBOURS],
)
def normals_and_curvature(context: RunContext, cloud: File, neighbours: int) -> File:
    """Find the direction that the surface faces at each point.

    A plane is laid through each point and its neighbours. The fields "normal_x",
    "normal_y" and "normal_z" hold a direction of the length 1 at right angles to it. It
    looks up, because a cloud does not say which side is outside. "curvature" is the
    part of the spread of the neighbours that is out of the plane: 0 if they are all in
    it, up to 1/3 if they are spread in all directions.
    """
    count = pc.open_cloud(cloud).count
    normals = np.empty((count, 3), np.float32)
    curvature = np.empty(count, np.float32)

    def use(part: slice, shape: pm.Shape) -> None:
        normal = shape.axes[:, :, 0].copy()
        # A wall faces east or north, so that the result does not depend on chance.
        tiny = 1e-9
        flat = np.abs(normal[:, 2]) < tiny
        down = np.where(
            flat,
            np.where(np.abs(normal[:, 0]) < tiny, normal[:, 1], normal[:, 0]),
            normal[:, 2],
        )
        normal[down < 0] *= -1
        total = shape.sizes.sum(axis=1)
        same = total <= 0
        normal[same] = 0, 0, 1
        normals[part] = normal
        curvature[part] = shape.sizes[:, 0] / np.where(same, 1, total)

    data = _each_shape(context, cloud, neighbours, use)
    fields = {
        Extra(f"normal_{axis}", "f4", "Direction of the surface"): normals[:, i]
        for i, axis in enumerate("xyz")
    }
    fields[Extra("curvature", "f4", "0 for a plane, at most 1/3")] = curvature
    return add_fields(context, data.cloud, "with normals", fields)


@tools.tool(
    "covariance_features",
    "Covariance features",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[NEIGHBOURS],
)
def covariance_features(context: RunContext, cloud: File, neighbours: int) -> File:
    """Describe how the neighbours of each point are spread, to tell objects apart.

    The variances of the neighbours along the three main directions are a, b and c, the
    largest first. "linearity" is (a - b) / a: near 1 on wires and edges. "planarity" is
    (b - c) / a: near 1 on roofs and roads. "scattering" is c / a: high in trees. Their
    sum is 1. "verticality" is 0 on level surfaces and 1 on walls. Points whose
    neighbours are all at the same place get 0.
    """
    count = pc.open_cloud(cloud).count
    values = np.empty((count, 4), np.float32)

    def use(part: slice, shape: pm.Shape) -> None:
        small, middle, large = shape.sizes.T
        same = large <= 0
        large = np.where(same, 1, large)
        found = np.column_stack(
            [
                (large - middle) / large,
                (middle - small) / large,
                small / large,
                1 - np.abs(shape.axes[:, 2, 0]),
            ]
        )
        found[same] = 0
        values[part] = found

    data = _each_shape(context, cloud, neighbours, use)
    names = ("linearity", "planarity", "scattering", "verticality")
    fields = {Extra(name, "f4", "0 to 1"): values[:, i] for i, name in enumerate(names)}
    return add_fields(context, data.cloud, "with features", fields)


@tools.tool(
    "coplanar_points",
    "Coplanar points",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        NEIGHBOURS,
        Param(
            "flatness",
            "number",
            25,
            minimum=1,
            help="How many times larger the spread along the surface has to be than the"
            " spread out of it; larger values are stricter",
        ),
        Param(
            "roundness",
            "number",
            6,
            minimum=1,
            help="How many times larger the spread in the longest direction can be than"
            " across it; smaller values leave out more edges and wires",
        ),
    ],
)
def coplanar_points(
    context: RunContext,
    cloud: File,
    neighbours: int,
    flatness: float,
    roundness: float,
) -> File:
    """Mark points that lie in a plane with their neighbours, such as roofs and walls.

    The field "coplanar" is 1 for them and 0 for others. The test is that of Limberger
    and Oliveira (2015): the middle variance of the neighbours has to be larger than the
    smallest one times the flatness, and that times the roundness larger than the
    largest one.
    """
    count = pc.open_cloud(cloud).count
    values = np.zeros(count, np.uint8)

    def use(part: slice, shape: pm.Shape) -> None:
        small, middle, large = shape.sizes.T
        # Rounding errors must not decide about points that are exactly in a plane.
        small = np.where(small < 1e-9 * large, 0, small)
        values[part] = (middle / flatness > small) & (middle > large / roundness)

    data = _each_shape(context, cloud, neighbours, use)
    context.log(f"{int(values.sum()):,} of {count:,} points are coplanar")
    field = Extra("coplanar", "u1", "1: in a plane")
    return add_field(context, data.cloud, "with coplanar points", field, values)


@tools.tool(
    "plane_fit",
    "Plane fit",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[NEIGHBOURS],
)
def plane_fit(context: RunContext, cloud: File, neighbours: int) -> File:
    """Measure how far each point is from the plane through its neighbours.

    The field "plane_distance" holds metres, always positive. The point itself does not
    count for the plane. High values are single wrong points, or edges.
    """
    data = pc.load(pc.open_cloud(cloud), context, limit=pc.NEIGHBOURS)
    pm.check_neighbours(len(data), neighbours)
    points = metres_of(data, context)
    values = np.empty(len(data))
    progress = part_of(context, 0.1, 0.85)
    for part, _, found in pm.nearest(points, neighbours + 1, progress):
        shape = pm.shapes(points, _others(found, part), part)
        values[part] = np.abs(shape.offset)
    field = Extra("plane_distance", "f4", "Metres")
    return add_field(context, data.cloud, "with plane distances", field, values)


def _others(found: Numbers, part: slice) -> Numbers:
    """Return the neighbours without the point itself.

    Among points at the same place, it can be missing or not be the first.
    """
    own = found == np.arange(part.start, part.stop)[:, None]
    own[~own.any(axis=1), -1] = True
    return found[~own].reshape(len(found), -1)


# --- distances


@tools.tool(
    "point_density_field",
    "Point density field",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("radius", "number", 1, minimum=0.0001, maximum=1e6, help="Metres"),
        Param(
            "unit",
            "choice",
            "points per square metre",
            choices=(
                "points per square metre",
                "points per cubic metre",
                "points",
            ),
            help="Square metres are for the points above and below a circle, cubic"
            " metres and numbers for those in a ball",
        ),
    ],
)
def point_density_field(
    context: RunContext, cloud: File, radius: float, unit: str
) -> File:
    """Write how many points are around each point to the field "density".

    The point itself is counted too. At the edge of a cloud, the density is lower,
    because a part of the circle has no points.
    """
    data = pc.load(pc.open_cloud(cloud), context, limit=pc.NEIGHBOURS)
    points = metres_of(data, context)
    size = 1.0
    if unit == "points per square metre":
        points, size = points[:, :2], math.pi * radius**2
    elif unit == "points per cubic metre":
        size = 4 / 3 * math.pi * radius**3
    # Points at exactly this distance are inside.
    counts = pm.count_within(points, radius * (1 + 1e-9), part_of(context, 0.1, 0.85))
    with np.errstate(over="ignore"):
        values = counts / size
    if values.max() > 3e38:
        raise ToolError("The radius is too small to give a density")
    field = Extra("density", "f4", unit.capitalize())
    return add_field(context, data.cloud, "with density", field, values)


@tools.tool(
    "neighbour_distance",
    "Neighbour distance",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "neighbours",
            "integer",
            1,
            minimum=1,
            maximum=200,
            help="Number of the nearest points",
        ),
        Param(
            "method",
            "choice",
            "mean",
            choices=("mean", "farthest"),
            help="Mean distance to these points, or the distance to the farthest one",
        ),
    ],
)
def neighbour_distance(
    context: RunContext, cloud: File, neighbours: int, method: str
) -> File:
    """Write the distance to the nearest points to the field "neighbour_distance".

    It is in metres and measured in space. Points with a copy at the same place get 0.
    """
    data = pc.load(pc.open_cloud(cloud), context, limit=pc.NEIGHBOURS)
    pm.check_neighbours(len(data), neighbours)
    values = np.empty(len(data))
    progress = part_of(context, 0.1, 0.85)
    for part, distances, _ in pm.nearest(
        metres_of(data, context), neighbours + 1, progress
    ):
        others = distances[:, 1:]
        values[part] = others.mean(axis=1) if method == "mean" else others[:, -1]
    field = Extra("neighbour_distance", "f4", "Metres")
    return add_field(context, data.cloud, "with distances", field, values)


@tools.tool(
    "local_outlier_factor",
    "Local outlier factor",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "neighbours",
            "integer",
            20,
            minimum=1,
            maximum=200,
            help="Number of the nearest points to compare with",
        )
    ],
)
def local_outlier_factor(context: RunContext, cloud: File, neighbours: int) -> File:
    """Compare how dense the points are around each point and around its neighbours.

    The field "outlier_factor" is about 1 inside of a group of points, also of a thin
    one, and much higher for single points beside a dense group. This is the method of
    Breunig et al. (2000).
    """
    data = pc.load(pc.open_cloud(cloud), context, limit=pc.NEIGHBOURS)
    pm.check_neighbours(len(data), neighbours)
    points = metres_of(data, context)
    count = len(points)
    tree = pm.cKDTree(points)
    reach = np.empty(count)
    for part, distances, _ in pm.nearest(
        points, neighbours + 1, part_of(context, 0.1, 0.3), tree
    ):
        reach[part] = distances[:, -1]
    density = np.empty(count)
    for part, distances, found in pm.nearest(
        points, neighbours + 1, part_of(context, 0.3, 0.6), tree
    ):
        far = np.maximum(distances[:, 1:], reach[_others(found, part)])
        # Many points at one place are dense, but not infinitely.
        density[part] = 1 / (far.mean(axis=1) + 1e-10)
    factor = np.empty(count)
    for part, _, found in pm.nearest(
        points, neighbours + 1, part_of(context, 0.6, 0.85), tree
    ):
        around = density[_others(found, part)].mean(axis=1)
        factor[part] = around / density[part]
    field = Extra("outlier_factor", "f4", "About 1 inside of groups")
    values = np.minimum(factor, 3e38)
    return add_field(context, data.cloud, "with outlier factor", field, values)


@tools.tool(
    "smooth_heights",
    "Smooth heights",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "neighbours",
            "integer",
            8,
            minimum=1,
            maximum=200,
            help="Number of the nearest points, seen from above",
        ),
        Param(
            "method",
            "choice",
            "median",
            choices=("median", "mean"),
            help="The median keeps edges and is not changed by single wrong points",
        ),
        Param(
            "classes",
            "text",
            "",
            help="Only smooth points of these classes, with each other: names or"
            " numbers, separated by commas, such as Ground; empty for all",
        ),
    ],
)
def smooth_heights(
    context: RunContext, cloud: File, neighbours: int, method: str, classes: str
) -> File:
    """Replace the height of each point by the middle of those around it.

    The point itself counts too. This removes the noise of a scanner from land and
    roofs. Trees and walls lose their shape, so choose the classes.
    """
    numbers = pc.read_classes(classes) if classes.strip() else None
    data = pc.load(
        pc.open_cloud(cloud), context, ["classification"], limit=pc.NEIGHBOURS
    )
    used = np.ones(len(data), bool)
    if numbers is not None:
        used = np.isin(data["classification"], numbers)
    pm.check_neighbours(int(used.sum()), neighbours)
    places = metres_of(data, context)[used, :2]
    heights = data.z[used]
    new = np.empty(len(heights))
    middle = np.median if method == "median" else np.mean
    for part, _, found in pm.nearest(
        places, neighbours + 1, part_of(context, 0.1, 0.85)
    ):
        new[part] = middle(heights[found], axis=1)
    data.z[used] = new
    with pc.create(
        Workspace.of(context), data.cloud, pc.title(data.cloud, "smoothed")
    ) as output:
        for points in data.cloud.chunks(context, 0.85):
            output.write(points, z=data.z[points.first : points.first + len(points)])
    return output.file


# --- colours


@tools.tool(
    "colour_points_from_raster",
    "Colour points from raster",
    inputs=[CLOUD, Port("image", "raster", help="Orthophoto of the same area")],
    outputs=[RESULT],
    params=[
        Param("red", "integer", 1, minimum=1, help="Number of the band for red"),
        Param(
            "green",
            "integer",
            None,
            minimum=1,
            help="Band for green; empty for the one after red, if there is one",
        ),
        Param(
            "blue",
            "integer",
            None,
            minimum=1,
            help="Band for blue; empty for the one after green, if there is one",
        ),
    ],
)
def colour_points_from_raster(
    context: RunContext,
    cloud: File,
    image: Raster,
    red: int,
    green: int | None,
    blue: int | None,
) -> File:
    """Give each point the colour of the image at its place.

    All points above each other get the same colour, also those under trees. Images with
    one band or a colour table work too. Colours with 8 bits are stored with 16, as the
    LAS format asks for. Points outside of the image, or over cells without data, keep
    their colour or get black.
    """
    found = pc.open_cloud(cloud)
    crs = found.require_system()
    outside = 0
    with (
        open_raster(image) as reader,
        pc.create(
            Workspace.of(context), found, pc.title(found, "coloured"), colours=True
        ) as output,
    ):
        last = max(reader.bands)
        green = green or min(red + 1, last)
        bands = (red, green, blue or min(green + 1, last))
        for band in bands:
            reader.check_band(band)
        table = reader.colormap if len(reader.bands) == 1 else None
        kind = np.dtype(reader.dtype)
        factor = 256 if kind == np.uint8 or table is not None else 1
        if factor == 1 and kind != np.uint16:
            context.log(
                "The image has other values than colours with 8 or 16 bits; they are"
                " used as they are, from 0 to 65535",
                "warning",
            )
        colours = np.zeros((256, 3))
        for value, colour in (table or {}).items():
            if 0 <= value < 256:
                colours[value] = colour[:3]
        for points in found.chunks(context):
            x, y = move_points(crs, reader.grid.crs, points["x"], points["y"])
            cells = [
                reader.at(band, x, y, smooth=False) for band in dict.fromkeys(bands)
            ]
            by_band = dict(zip(dict.fromkeys(bands), cells, strict=True))
            missing = np.any([np.isnan(c) for c in cells], axis=0)
            outside += int(missing.sum())
            values = {}
            for number, name in enumerate(("red", "green", "blue")):
                new = np.where(missing, 0, by_band[bands[number]])
                if table is not None:
                    new = colours[new.astype(np.int64).clip(0, 255), number]
                new = np.rint(new * factor).clip(0, 65535)
                old = points[name] if name in found.fields else 0
                values[name] = np.where(missing, old, new).astype(np.uint16)
            output.write(points, **values)
    if outside:
        context.log(
            f"{outside:,} points are outside of the image or over empty cells",
            "warning",
        )
    return output.file


@tools.tool(
    "colour_points_by_value",
    "Colour points by value",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("field", "field", "z", help="Such as z, intensity or an extra field"),
        Param("colours", "choice", "viridis", choices=tuple(RAMPS), help="Colour ramp"),
        Param(
            "lowest",
            "number",
            None,
            help="Value of the first colour; empty for the 2 % that are lowest",
        ),
        Param(
            "highest",
            "number",
            None,
            help="Value of the last colour; empty for the 2 % that are highest",
        ),
    ],
)
def colour_points_by_value(
    context: RunContext,
    cloud: File,
    field: str,
    colours: str,
    lowest: float | None,
    highest: float | None,
) -> File:
    """Colour the points by one of their fields, for programs that show 3D views.

    Values below and above the limits get the first and the last colour. Points without
    a value become black.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    used = found.field(field)
    if lowest is None or highest is None:
        # Every point of large clouds is not needed for this.
        step = -(-found.count // 2_000_000)
        parts = [
            pc.field_values(p, used)[-p.first % step :: step]
            for p in found.chunks(context, 0, 0.4)
        ]
        sample = np.concatenate(parts)
        sample = sample[~np.isnan(sample)]
        if not len(sample):
            raise ToolError(f'No point has a value in "{used.name}"')
        low, high = np.percentile(sample, [2, 98]).tolist()
        lowest = low if lowest is None else lowest
        highest = high if highest is None else highest
    if lowest > highest:
        raise ToolError("The lowest value is above the highest")
    context.log(f"Colours from {lowest:.6g} to {highest:.6g}")
    stops = RAMPS[colours]
    places = np.array([place for place, _ in stops])
    tones = np.array([colour for _, colour in stops], float)
    span = highest - lowest

    def colour(points: Points) -> dict[str, Any]:
        values = pc.field_values(points, used)
        missing = np.isnan(values)
        with np.errstate(over="ignore", invalid="ignore"):
            share = (np.where(missing, lowest, values) - lowest) / (span or 1)
        share = np.nan_to_num(share, nan=0.0).clip(0, 1)
        result = {}
        for number, name in enumerate(("red", "green", "blue")):
            new = np.interp(share, places, tones[:, number]) * 256
            result[name] = np.where(missing, 0, np.rint(new)).astype(np.uint16)
        return result

    with pc.create(
        Workspace.of(context), found, pc.title(found, "coloured"), colours=True
    ) as output:
        for points in found.chunks(context, 0.4):
            output.write(points, **colour(points))
    return output.file


# --- order


def reordered(context: RunContext, cloud: Cloud, what: str, order: Numbers) -> File:
    """Write the points of a cloud in another order.

    The unpacked points are put in a file first, so that they need no memory.
    """
    ws = Workspace.of(context)
    raw = ws.new_file(".points")
    try:
        with raw.open("wb") as file:
            for points in cloud.chunks(context, 0.4, 0.6):
                file.write(points.record.array.tobytes())
        with pc.create(ws, cloud, pc.title(cloud, what)) as output:
            if cloud.count:
                records = np.memmap(raw, cloud.format.dtype(), "r")
                for start in range(0, cloud.count, 200_000):
                    context.progress(0.6 + 0.4 * start / cloud.count)
                    part = np.asarray(records[order[start : start + 200_000]])
                    output.write(Points(cloud, pc.packed(cloud, part), start))
                del records
    finally:
        raw.unlink(missing_ok=True)
    return output.file


@tools.tool(
    "sort_points",
    "Sort points",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "field",
            "field",
            "gps_time",
            help="Such as gps_time, z or classification",
        ),
        Param("descending", "boolean", False, help="Start with the highest value"),
    ],
)
def sort_points(context: RunContext, cloud: File, field: str, descending: bool) -> File:
    """Sort the points of a file by a field, for example by the time of the pulse.

    Points with the same value stay in their order. Points without a value come last.
    """
    found = pc.open_cloud(cloud)
    used = found.field(field)
    _check_memory(found)
    parts = [pc.field_values(p, used) for p in found.chunks(context, 0, 0.3)]
    values = np.concatenate([np.empty(0), *parts])
    order = np.argsort(-values if descending else values, kind="stable")
    return reordered(context, found, "sorted", order)


@tools.tool(
    "sort_points_spatially",
    "Sort points spatially",
    inputs=[CLOUD],
    outputs=[RESULT],
)
def sort_points_spatially(context: RunContext, cloud: File) -> File:
    """Sort the points so that those near each other are near in the file.

    Programs then find a part of the area faster, and the file often gets smaller. The
    points follow a Z-shaped curve through ever smaller squares (Morton order), seen
    from above.
    """
    found = pc.open_cloud(cloud)
    _check_memory(found)
    if not found.count:
        return reordered(context, found, "sorted", np.empty(0, np.int64))
    axes = [np.empty(found.count, np.int64) for _ in range(2)]
    for points in found.chunks(context, 0, 0.3):
        part = slice(points.first, points.first + len(points))
        for axis, name in zip(axes, "XY", strict=True):
            axis[part] = points.record.array[name]
    ratio = found.scales[0] / found.scales[1]
    axes[0] -= axes[0].min()
    axes[1] -= axes[1].min()
    if abs(ratio - 1) > 1e-9:
        # Steps of x and y can have different sizes.
        largest = max(axes[0].max() * ratio, axes[1].max(), 1)
        finest = 2.0 ** (math.floor(math.log2(largest)) - 30)
        axes = [
            (axes[0] * ratio / finest).astype(np.int64).clip(0, 2**32 - 1),
            (axes[1] / finest).astype(np.int64).clip(0, 2**32 - 1),
        ]
    order = np.argsort(morton(axes), kind="stable")
    return reordered(context, found, "sorted", order)


def morton(axes: Sequence[Numbers]) -> Numbers:
    """Return a number with the bits of two whole numbers by turns."""
    result = np.zeros(len(axes[0]), np.uint64)
    for shift, axis in enumerate(axes):
        bits = axis.astype(np.uint64)
        for step, mask in (
            (16, 0x0000FFFF0000FFFF),
            (8, 0x00FF00FF00FF00FF),
            (4, 0x0F0F0F0F0F0F0F0F),
            (2, 0x3333333333333333),
            (1, 0x5555555555555555),
        ):
            bits = (bits | (bits << np.uint64(step))) & np.uint64(mask)
        result |= bits << np.uint64(shift)
    return result


def _check_memory(cloud: Cloud) -> None:
    if cloud.count > pc.IN_MEMORY:
        raise ToolError(
            f"{cloud.name} has {cloud.count:,} points; this tool can use at most"
            f" {pc.IN_MEMORY:,}. Divide it into tiles first"
        )
