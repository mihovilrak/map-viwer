"""Point clouds: move one to fit another, compare two, and unroll along a line."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import File, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library._point_clouds import CLOUD, RESULT, Cloud, Extra, Loaded, Numbers
from mapviewer.library._raster import part_of, read_tracks
from mapviewer.library.point_cloud_classes import add_field
from mapviewer.library.point_cloud_surfaces import beside
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

MOVING = Port("cloud", "point_cloud", help="Point cloud to move")
FIXED = Port("target", "point_cloud", help="Point cloud that stays where it is")
_SAMPLE = 100_000
_MOST_DEFORMED = 2000

Move = Callable[[Numbers], Numbers]


@dataclasses.dataclass(slots=True, frozen=True)
class Pair:
    """Two clouds in the same frame, in metres from a common corner.

    Attributes:
        moving: The first cloud.
        points: Its points that are used to compare.
        target: Points of the second cloud.
        origin: The corner, in metres.
        frame: The frame, for the coordinates of the first cloud.
    """

    moving: Loaded
    points: Numbers
    target: Numbers
    origin: Numbers
    frame: pc.Frame


def _useful(data: Loaded) -> Numbers:
    return (data["withheld"] == 0) & ~np.isin(data["classification"], pc.NOISE)


def read_pair(context: RunContext, cloud: File, target: File) -> Pair:
    """Read two clouds and bring them to the same system.

    Raises:
        ToolError: If only one of them says its system.
    """
    first, second = pc.open_cloud(cloud), pc.open_cloud(target)
    if (first.crs is None) != (second.crs is None):
        missing = first if first.crs is None else second
        raise ToolError(
            f"{missing.name} does not say which coordinate system it has, but the other"
            ' cloud does; give it one with "Convert point cloud"'
        )
    fields = ("classification", "withheld")
    moving = pc.load(first, context, fields, end=0.05)
    other = pc.load(second, context, fields, end=0.1)
    frame = pc.frame_of(first, context, moving.bounds)
    x, y = other.x, other.y
    if first.crs is not None and second.crs is not None and first.crs != second.crs:
        x, y = pc.converter(second.crs, first.crs)(x, y)
    unit = second.height_unit or pc.length_unit(pc.horizontal(second.system))
    there = frame.metres(x, y, other.z * unit / frame.height_unit)
    here = frame.metres(moving.x, moving.y, moving.z)
    origin = np.floor(there.min(axis=0) / 1000) * 1000
    here, there = here[_useful(moving)] - origin, there[_useful(other)] - origin
    if not len(here) or not len(there):
        raise ToolError("All points are noise or marked as deleted")
    return Pair(moving, here, there, origin, frame)


def write_moved(context: RunContext, pair: Pair, move: Move, what: str) -> File:
    """Write the first cloud of a pair after a move in metres."""
    cloud, frame = pair.moving.cloud, pair.frame
    if frame.convert is not None:
        raise ToolError(
            "The coordinates of this cloud are not in metres or feet; reproject it"
            " first"
        )
    units = np.array([frame.unit, frame.unit, frame.height_unit])

    def places(part: slice) -> Numbers:
        data = pair.moving
        old = np.column_stack([data.x[part], data.y[part], data.z[part]])
        return (move(old * units - pair.origin) + pair.origin) / units

    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for part in pm.parts(cloud.count):
        new = places(part)
        low = np.minimum(low, new.min(axis=0))
        high = np.maximum(high, new.max(axis=0))
    scales, offsets = pc.scaling_for(low, high, cloud.scales, cloud)
    with pc.create(
        Workspace.of(context),
        cloud,
        pc.title(cloud, what),
        scales=scales,
        offsets=offsets,
    ) as output:
        for points in cloud.chunks(context, 0.85):
            x, y, z = places(slice(points.first, points.first + len(points))).T
            output.write(points, x=x, y=y, z=z)
    return output.file


def _sample(points: Numbers, most: int, seed: int = 0) -> Numbers:
    """Return some of the points, chosen at random but always the same."""
    if len(points) <= most:
        return points
    chosen = np.random.default_rng(seed).choice(len(points), most, replace=False)
    return points[np.sort(chosen)]


def _report(context: RunContext, matrix: Numbers, pair: Pair) -> None:
    """Write a move to the log, also as a matrix for the coordinates of the file."""
    units = np.array([pair.frame.unit, pair.frame.unit, pair.frame.height_unit])
    middle = pair.points.mean(axis=0)
    shift = pm.moved(middle[None], matrix)[0] - middle
    turn = np.degrees(np.arccos(np.clip((np.trace(matrix[:3, :3]) - 1) / 2, -1, 1)))
    east, north, up = shift
    context.log(
        f"The middle was moved by {east:.3f} m to the east, {north:.3f} m to the north"
        f" and {up:.3f} m up, and the cloud turned by {turn:.4f} degrees"
    )
    line = matrix[:3, :3]
    moved = (line @ -pair.origin + matrix[:3, 3] + pair.origin) / units
    whole = np.column_stack([line * units / units[:, None], moved])
    text = ", ".join(f"{value:.12g}" for value in whole.ravel())
    context.log(f'Matrix for "Transform point cloud": {text}')


# --- ICP


@tools.tool(
    "align_point_clouds_icp",
    "Align point clouds (ICP)",
    inputs=[MOVING, FIXED],
    outputs=[RESULT],
    params=[
        Param(
            "maximum_distance",
            "number",
            5,
            minimum=0.0001,
            help="Metres; points without a partner this near are not compared. It has"
            " to be larger than the error to correct",
        ),
        Param(
            "compare",
            "choice",
            "surfaces",
            choices=("surfaces", "points"),
            help="Surfaces lets points slide along the ground and walls, which suits"
            " scans; points suits clouds with the same points",
        ),
        Param(
            "start",
            "choice",
            "as they are",
            choices=("as they are", "middle on middle"),
            help="Middle on middle first moves the cloud so that the means of both are"
            " at the same place",
        ),
        Param(
            "only_shift",
            "boolean",
            False,
            help="Move the cloud without turning it",
        ),
        Param(
            "iterations",
            "integer",
            50,
            minimum=1,
            maximum=1000,
            help="Most steps",
        ),
    ],
)
def align_point_clouds_icp(
    context: RunContext,
    cloud: File,
    target: File,
    maximum_distance: float,
    compare: str,
    start: str,
    only_shift: bool,
    iterations: int,
) -> File:
    """Move and turn a point cloud so that it fits another one, such as two surveys.

    This is the iterative closest point method: each point is paired with the nearest
    one of the other cloud, the cloud is moved so that the pairs come closer, and so on.
    Both have to overlap and be roughly in place already. Up to 100,000 points are used
    to find the move. Noise is left out. The log has the move, the distance that is
    left, and a matrix to do the same with other files.
    """
    pair = read_pair(context, cloud, target)
    moving = _sample(pair.points, _SAMPLE)
    matrix = np.eye(4)
    if start == "middle on middle":
        matrix[:3, 3] = pair.target.mean(axis=0) - pair.points.mean(axis=0)
    tree = pm.cKDTree(pair.target)
    normals = None
    if compare == "surfaces":
        normals = _normals(pair.target, tree)
    left = 0.0
    for step in range(iterations):
        context.progress(0.1 + 0.7 * step / iterations)
        here = pm.moved(moving, matrix)
        distance, partner = tree.query(here, distance_upper_bound=maximum_distance)
        near = np.isfinite(distance)
        if near.sum() < 6:
            raise ToolError(
                "Too few points have a partner in the other cloud; allow a larger"
                " distance, or start with the middle on the middle"
            )
        source, goal = here[near], pair.target[partner[near]]
        if normals is None:
            change = _points_move(source, goal, only_shift)
        else:
            change = _planes_move(source, goal, normals[partner[near]], only_shift)
        matrix = change @ matrix
        left = pm.rms(distance[near])
        still = np.abs(pm.moved(source, change) - source).max()
        if still < 1e-6:
            break
    else:
        context.log(
            f"The cloud was still moving after {iterations} steps; allow more, or run"
            " the tool again with the result",
            "warning",
        )
    share = near.sum() / len(moving)
    context.log(
        f"{share:.0%} of the points have a partner; their distance is {left:.4f} m"
        " (root mean square)"
    )
    _report(context, matrix, pair)
    return write_moved(context, pair, lambda p: pm.moved(p, matrix), "aligned")


def _points_move(source: Numbers, goal: Numbers, only_shift: bool) -> Numbers:
    if not only_shift:
        return pm.best_move(source, goal)
    change = np.eye(4)
    change[:3, 3] = (goal - source).mean(axis=0)
    return change


def _planes_move(
    source: Numbers, goal: Numbers, normals: Numbers, only_shift: bool
) -> Numbers:
    """Return the move that brings points to the planes through their partners."""
    middle = source.mean(axis=0)
    size = max(1e-9, pm.rms(source - middle))
    apart = np.einsum("ni,ni->n", goal - source, normals)
    parts = [normals]
    if not only_shift:
        parts.append(np.cross((source - middle) / size, normals))
    # Where the surfaces do not say how to move, such as along a plane, nothing moves.
    unknown = np.linalg.lstsq(np.hstack(parts), apart, rcond=1e-4)[0]
    change = np.eye(4)
    if not only_shift:
        change[:3, :3] = _turn(unknown[3:] / size)
    change[:3, 3] = middle + unknown[:3] - change[:3, :3] @ middle
    return change


def _turn(angles: Numbers) -> Numbers:
    """Return the matrix for a turn around an axis, by the length of the axis."""
    size = float(np.linalg.norm(angles))
    if size < 1e-15:
        return np.eye(3)
    x, y, z = angles / size
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(size) * cross + (1 - np.cos(size)) * cross @ cross


def _normals(points: Numbers, tree: Any) -> Numbers:
    count = min(9, len(points))
    normals = np.empty((len(points), 3))
    for part in pm.parts(len(points)):
        _, found = tree.query(points[part], k=[*range(1, count + 1)])
        normals[part] = pm.shapes(points, found, part).axes[:, :, 0]
    return normals


# --- CPD


@tools.tool(
    "align_point_clouds_cpd",
    "Align point clouds (CPD)",
    inputs=[MOVING, FIXED],
    outputs=[RESULT],
    params=[
        Param(
            "change",
            "choice",
            "move and turn",
            choices=("move and turn", "move, turn and scale", "deform"),
            help="Deform lets parts of the cloud move differently, but near ones alike",
        ),
        Param(
            "points",
            "integer",
            800,
            minimum=10,
            maximum=_MOST_DEFORMED,
            help="Points of each cloud that are compared, chosen evenly",
        ),
        Param(
            "outliers",
            "number",
            0.1,
            minimum=0,
            maximum=0.9,
            help="Share of points that have no partner in the other cloud",
        ),
        Param(
            "stiffness",
            "number",
            3,
            minimum=0.001,
            maximum=1000,
            help="Only for deform: larger values bend the cloud less",
        ),
        Param(
            "reach",
            "number",
            2,
            minimum=0.05,
            maximum=100,
            help="Only for deform: how far points move together, as a share of the size"
            " of the cloud",
        ),
        Param("iterations", "integer", 150, minimum=1, maximum=1000, help="Most steps"),
    ],
)
def align_point_clouds_cpd(
    context: RunContext,
    cloud: File,
    target: File,
    change: str,
    points: int,
    outliers: float,
    stiffness: float,
    reach: float,
    iterations: int,
) -> File:
    """Fit a point cloud to another one that is turned further, or has another shape.

    This is coherent point drift, Myronenko and Song (2010): every point is compared
    with all points of the other cloud, and near ones count more and more. It starts
    from farther away than ICP, but only compares a few points, so run ICP after it for
    an exact result. Both clouds have to show the same objects as a whole. Shapes that
    look the same after a turn, such as a square, can end up turned.
    """
    pair = read_pair(context, cloud, target)
    progress = part_of(context, 0.1, 0.8)
    source, goal = (_even(p, points) for p in (pair.points, pair.target))
    middle, centre = source.mean(axis=0), goal.mean(axis=0)
    size, scope = pm.rms(source - middle), pm.rms(goal - centre)
    if size <= 0 or scope <= 0:
        raise ToolError("All points of a cloud are at the same place")
    # Both get the same size, unless this is what has to be found out.
    common = scope if change != "deform" else max(size, scope)
    y, x = (source - middle) / common, (goal - centre) / common
    if change == "deform":
        weights = _deform(x, y, outliers, stiffness, reach, iterations, progress)

        def move(places: Numbers) -> Numbers:
            scaled = (places - middle) / common
            moved = np.empty(scaled.shape)
            for part in pm.parts(len(scaled)):
                near = _closeness(scaled[part], y, reach)
                moved[part] = scaled[part] + near @ weights
            return moved * common + centre

        return write_moved(context, pair, move, "aligned")
    matrix = _drift(
        x, y, outliers, change == "move, turn and scale", iterations, progress
    )
    line = matrix[:3, :3]
    whole = np.eye(4)
    whole[:3, :3] = line
    whole[:3, 3] = matrix[:3, 3] * common + centre - line @ middle
    if change == "move and turn":
        _report(context, whole, pair)
    else:
        context.log(f"The cloud was scaled by {np.cbrt(np.linalg.det(line)):.6g}")
    return write_moved(context, pair, lambda p: pm.moved(p, whole), "aligned")


def _even(points: Numbers, count: int) -> Numbers:
    """Return a few points that are spread evenly."""
    points = _sample(points, 20_000)
    if len(points) <= count:
        return points
    return points[pm.farthest(points, count, lambda _: None)]


def _partners(
    x: Numbers, moved: Numbers, spread: float, outliers: float
) -> tuple[Numbers, Numbers, Numbers, float]:
    """Return how likely points belong together: sums by column, row, times x, total."""
    apart = ((x[None] - moved[:, None]) ** 2).sum(axis=2)
    likely = np.exp(-apart / (2 * spread))
    count, amount = len(x), len(moved)
    noise = (2 * np.pi * spread) ** 1.5 * outliers / (1 - outliers) * amount / count
    likely /= np.maximum(likely.sum(axis=0) + noise, 1e-300)
    return likely.sum(axis=0), likely.sum(axis=1), likely @ x, float(likely.sum())


def _first_spread(x: Numbers, y: Numbers) -> float:
    apart = ((x[None] - y[:, None]) ** 2).sum()
    return float(apart) / (3 * len(x) * len(y))


def _drift(
    x: Numbers,
    y: Numbers,
    outliers: float,
    scaled: bool,
    iterations: int,
    progress: pm.Progress,
) -> Numbers:
    """Find the turn, scale and shift of y that fits x."""
    spread = _first_spread(x, y)
    turn, scale, shift = np.eye(3), 1.0, np.zeros(3)
    for step in range(iterations):
        progress(step / iterations)
        moved = scale * y @ turn.T + shift
        columns, rows, product, total = _partners(x, moved, spread, outliers)
        if total <= 1e-12:
            break
        x_mean, y_mean = columns @ x / total, rows @ y / total
        joint = product.T @ y - total * np.outer(x_mean, y_mean)
        left, sizes, right = np.linalg.svd(joint)
        sign = np.array([1, 1, np.sign(np.linalg.det(left @ right)) or 1])
        turn = left @ np.diag(sign) @ right
        inside = rows @ ((y - y_mean) ** 2).sum(axis=1)
        outside = columns @ ((x - x_mean) ** 2).sum(axis=1)
        match = float(sizes @ sign)
        scale = match / max(float(inside), 1e-300) if scaled else 1.0
        shift = x_mean - scale * turn @ y_mean
        new = (outside - 2 * scale * match + scale**2 * inside) / (3 * total)
        new = max(float(new), 1e-10)
        if abs(new - spread) < 1e-9 * spread or new <= 1e-10:
            break
        spread = new
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = scale * turn, shift
    return matrix


def _closeness(places: Numbers, centres: Numbers, reach: float) -> Numbers:
    apart = ((places[:, None] - centres[None]) ** 2).sum(axis=2)
    return np.exp(-apart / (2 * reach**2))


def _deform(
    x: Numbers,
    y: Numbers,
    outliers: float,
    stiffness: float,
    reach: float,
    iterations: int,
    progress: pm.Progress,
) -> Numbers:
    """Find how each point of y has to move to fit x, with near ones moving alike."""
    spread = _first_spread(x, y)
    near = _closeness(y, y, reach)
    weights = np.zeros(y.shape)
    for step in range(iterations):
        progress(step / iterations)
        moved = y + near @ weights
        columns, rows, product, total = _partners(x, moved, spread, outliers)
        if total <= 1e-12:
            break
        left = rows[:, None] * near + stiffness * spread * np.eye(len(y))
        weights = np.linalg.solve(left, product - rows[:, None] * y)
        moved = y + near @ weights
        new = (
            columns @ (x**2).sum(axis=1)
            - 2 * (product * moved).sum()
            + rows @ (moved**2).sum(axis=1)
        ) / (3 * total)
        new = max(float(new), 1e-8)
        if abs(new - spread) < 1e-9 * spread or new <= 1e-8:
            break
        spread = new
    return weights


# --- comparing


@tools.tool(
    "compare_point_clouds",
    "Compare point clouds",
    inputs=[
        Port("cloud", "point_cloud", help="Point cloud that gets the distances"),
        Port("reference", "point_cloud", help="Point cloud to measure to"),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "method",
            "choice",
            "nearest point",
            choices=("nearest point", "height difference"),
            help="Distance in space to the nearest point, always positive; or height"
            " above a surface through the points of the other cloud, negative below it",
        ),
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=0.0001,
            help="Metres; larger distances are left empty (NaN), such as where only one"
            " cloud has points. Empty: no limit",
        ),
    ],
)
def compare_point_clouds(
    context: RunContext,
    cloud: File,
    reference: File,
    method: str,
    maximum_distance: float | None,
) -> File:
    """Measure how far each point is from another survey, to find what has changed.

    The field "change" holds metres. For heights, the points of the other cloud are
    joined with triangles as seen from above; points outside of them get no value. This
    suits bare ground, so choose its class first with "Filter by class". The distance to
    the nearest point is never 0 for scans, because they do not hit the same places.
    Noise in the reference is not used.
    """
    pair = read_pair(context, cloud, reference)
    data, frame = pair.moving, pair.frame
    points = frame.metres(data.x, data.y, data.z) - pair.origin
    values = np.empty(len(points))
    context.progress(0.2)
    if method == "nearest point":
        tree = pm.cKDTree(pair.target)
        for part in pm.parts(len(points), part_of(context, 0.2, 0.8)):
            values[part] = tree.query(points[part])[0]
    else:
        target = pair.target
        values = points[:, 2] - pm.triangles(target[:, :2], target[:, 2], points[:, :2])
        if np.isnan(values).all():
            raise ToolError("No point is over the surface of the other cloud")
    if maximum_distance is not None:
        with np.errstate(invalid="ignore"):
            values[np.abs(values) > maximum_distance] = np.nan
    known = values[~np.isnan(values)]
    if len(known):
        context.log(
            f"The change is {known.mean():.4f} m in the mean, from {known.min():.4f} to"
            f" {known.max():.4f} m"
        )
    if len(known) < len(values):
        context.log(f"{len(values) - len(known):,} points have no value", "warning")
    field = Extra("change", "f4", "Metres")
    return add_field(context, data.cloud, "compared", field, values)


# --- along a line


@tools.tool(
    "straighten_along_line",
    "Straighten along line",
    inputs=[CLOUD, Port("line", "vector", help="One line, such as the axis of a road")],
    outputs=[RESULT],
    params=[
        Param(
            "width",
            "number",
            None,
            minimum=0.001,
            help="Metres; only points up to half of it on both sides of the line are"
            " used. Empty: all beside the line",
        )
    ],
)
def straighten_along_line(
    context: RunContext, cloud: File, line: Vector, width: float | None
) -> File:
    """Unroll the points along a line, for example to see a road or river as a strip.

    The new x is the distance along the line, y the distance from it, positive to the
    left, both in metres. z does not change. Points beyond the ends of the line are left
    out. At bends, points belong to the nearest part of the line, so the inside of a
    bend is pressed together. The result has no coordinate system, because its
    coordinates are no places any more.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    crs = found.require_system()
    ws = Workspace.of(context)
    tracks = read_tracks(ws, context, line, 1e12)
    if len(tracks) != 1:
        raise ToolError(
            f"The layer has {len(tracks)} lines, but one is needed; select it"
        )
    bounds = pc.bounds_of(found, context, 0, 0.2)
    frame = pc.frame_of(found, context, bounds)
    corners = np.column_stack(frame.place(*tracks[0].in_crs(crs))) * frame.unit
    reach = 1e9 if width is None else width / 2

    def strip(cloud: Cloud, start: float, end: float) -> Any:
        for points in cloud.chunks(context, start, end):
            x, y = frame.place(points["x"], points["y"])
            places = np.column_stack([x, y]) * frame.unit
            along, aside = beside(places, corners, reach)
            yield points, along, aside

    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for _, along, aside in strip(found, 0.2, 0.6):
        for axis, values in enumerate((along, aside)):
            values = values[~np.isnan(values)]
            low[axis] = min(low[axis], values.min(initial=np.inf))
            high[axis] = max(high[axis], values.max(initial=-np.inf))
    if np.isinf(low[0]):
        raise ToolError("No point is beside the line; make the width larger")
    low[2], high[2] = bounds[0][2], bounds[1][2]
    step = min(0.001, *(s * frame.unit for s in found.scales[:2]))
    if frame.convert is not None:
        step = 0.001
    scales, offsets = pc.scaling_for(low, high, (step, step, found.scales[2]), found)
    with pc.create(
        ws,
        found,
        pc.title(found, "straightened"),
        no_system=True,
        scales=scales,
        offsets=offsets,
    ) as output:
        for points, along, aside in strip(found, 0.6, 1):
            near = ~np.isnan(along)
            output.write(points.take(near), x=along[near], y=aside[near])
    pc.log_kept(context, output.count, found.count)
    return output.file
