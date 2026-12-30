"""3D: blocks, surfaces and solids, and their size."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
from psycopg import sql
from rasterio.crs import CRS
from scipy.spatial import ConvexHull, QhullError

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library import _solids as solids
from mapviewer.library._raster import Field, store_shapes
from mapviewer.library._roofs import hipped_roof, without_needless
from mapviewer.library._shapes import (
    POLYGONS,
    RESULT,
    check_type,
    metric_of,
    numeric_field,
    transformed,
)
from mapviewer.library._solid_overlay import healed
from mapviewer.library._solids import Body, Face, Points
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

SURFACES = Port("layer", "vector", help="Polygons with heights, each part being a face")
SOLIDS = Port(
    "layer",
    "vector",
    help='Closed solids, each part of a feature being a face, such as from "Extrude"',
)


# --- making solids

EXTRUDE = (
    Param(
        "height",
        "number",
        10,
        minimum=-1e6,
        maximum=1e6,
        help="Height of the blocks in metres, if there is no field for it; below 0"
        " they go down",
    ),
    Param(
        "height_field",
        "field",
        None,
        help="Field with the height of each block in metres",
    ),
    Param(
        "base",
        "number",
        None,
        minimum=-1e6,
        maximum=1e6,
        help="Height above sea at which blocks begin, in metres; the lowest height"
        " of each polygon if empty, or 0 if it has none",
    ),
    Param(
        "base_field",
        "field",
        None,
        help="Field with the height at which each block begins",
    ),
)


@tools.tool(
    "extrude",
    "Extrude",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[*EXTRUDE],
)
def extrude(
    context: RunContext,
    layer: Vector,
    height: float,
    height_field: str | None,
    base: float | None,
    base_field: str | None,
) -> Vector:
    """Turn polygons into blocks, such as buildings from their outlines.

    The result keeps the fields. Each feature is a closed solid: a multi polygon with
    heights, whose parts are the bottom, the top and the walls. On the map, it looks
    like the outline. Use "Volume" and "3D area" to measure it, and "Export 3D model" to
    look at it in another program.

    Polygons without a height, or with 0, are left out. The parts of a multi polygon
    get blocks of their own.
    """
    return _extruded(
        context,
        layer,
        (height, height_field, base, base_field),
        lambda face, low, high: (block(face, min(low, high), max(low, high)), None),
        "blocks",
    )


def _extruded(
    context: RunContext,
    layer: Vector,
    settings: tuple[float, str | None, float | None, str | None],
    build: Callable[[Face, float, float], tuple[list[Face], float | None]],
    name: str,
    fields: Sequence[Field] = (),
) -> Vector:
    """Build a solid on each polygon.

    Args:
        context: The run.
        layer: The polygons.
        settings: The settings in :data:`EXTRUDE`.
        build: Gets a polygon, and where the walls begin and end. Returns the faces of
            the solid, and a number for the new field.
        name: Put after the name of the layer.
        fields: The new field, if there is one; it gets the largest number of all parts.
    """
    ws = Workspace.of(context)
    height, height_field, base, base_field = settings
    metric = metric_of(context, layer)
    clean = r.aligned(ws, context, layer, metric, valid=True, only=r.POLYGONS)
    heights = _numbers(ws, layer, height_field)
    bases = _numbers(ws, layer, base_field)
    left = 0

    def rows() -> Iterator[tuple[Any, ...]]:
        nonlocal left
        bodies = solids.read_bodies(ws, clean, metric)
        for body in solids.counted(context, layer, bodies):
            high = height if height_field is None else heights.get(body.fid)
            low = base
            if base_field is not None:
                low = bases.get(body.fid)
            elif low is None and body.faces:
                low = min(float(ring[:, 2].min()) for f in body.faces for ring in f)
            if not high or low is None or not body.faces or (fields and high < 0):
                left += 1
                continue
            faces: list[Face] = []
            values = []
            for face in body.faces:
                walls, value = build(face, low, low + high)
                faces += walls
                values.append(value)
            row = solids.multipolygon(faces), body.fid
            yield (*row, max(v or 0.0 for v in values)) if fields else row

    try:
        result = solids.replace_shapes(context, layer, metric, fields, rows(), name)
    except ToolError:
        if left:
            raise ToolError("No polygon has a height above or below 0") from None
        raise
    if left:
        context.log(f"{left} polygons without a height were left out", "warning")
    return result


@tools.tool(
    "extrude_with_roof",
    "Extrude with roof",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        *EXTRUDE,
        Param(
            "slope",
            "number",
            35,
            minimum=1,
            maximum=80,
            help="Slope of the roof in degrees, the same on all sides",
        ),
    ],
)
def extrude_with_roof(
    context: RunContext,
    layer: Vector,
    height: float,
    height_field: str | None,
    base: float | None,
    base_field: str | None,
    slope: float,
) -> Vector:
    """Turn outlines of buildings into solids with hipped roofs.

    The roof begins on top of the walls and has the same slope on all sides, so its
    ridges are in the middle between them, also for buildings with several wings or a
    yard. The height is that of the walls. ``roof_height`` is how much higher the ridge
    is, in metres.

    The result is a closed solid as from "Extrude". Polygons without a height above 0
    are left out. If the ridges of an outline cannot be found, it gets a flat roof, and
    the log says so. Real roofs often have gables or other slopes; this is a guess from
    the outline.
    """
    rise = math.tan(math.radians(slope))
    failed = 0

    def build(face: Face, low: float, high: float) -> tuple[list[Face], float]:
        nonlocal failed
        rings = []
        for ring in face:
            corners = without_needless(ring[:-1, :2])
            if len(corners) < 3:
                return block(face, low, high), 0.0
            flat = np.concatenate([corners, corners[:1]])
            rings.append(np.column_stack([flat, np.zeros(len(flat))]))
        faces = block(rings, low, high)
        # Small numbers are more exact.
        origin = faces[1][0][0][:2]
        sides = hipped_roof([ring[:, :2] - origin for ring in faces[1]])
        if sides is not None:
            roof = [
                [np.column_stack([side[:, :2] + origin, high + side[:, 2] * rise])]
                for side in sides
            ]
            found = healed([faces[0], *roof, *faces[2:]], 1e-5)
            if not solids.open_edges(found):
                return found, rise * max(float(side[:, 2].max()) for side in sides)
        failed += 1
        return faces, 0.0

    result = _extruded(
        context,
        layer,
        (height, height_field, base, base_field),
        build,
        "buildings",
        [("roof_height", "double precision")],
    )
    if failed:
        context.log(
            f"{failed} outlines are too complicated for a roof and got a flat one",
            "warning",
        )
    return result


def _numbers(ws: Workspace, layer: Vector, field: str | None) -> dict[int, float]:
    """Return the numbers in a field by feature."""
    if field is None:
        return {}
    value = numeric_field(ws, layer, "t", field)
    rows = r.fetch(
        ws,
        sql.SQL("SELECT t.fid, {} FROM {} AS t").format(value, ws.relation(layer)),
    )
    return {fid: number for fid, number in rows if number is not None}


def block(outline: Face, low: float, high: float) -> list[Face]:
    """Return the faces of an upright block, looking outwards."""
    rings = []
    for number, ring in enumerate(outline):
        flat = ring[:, :2]
        upright = float(solids.area_vector(np.pad(flat, ((0, 0), (0, 1))))[2]) > 0
        # The outline goes counter-clockwise and holes clockwise.
        rings.append(flat if upright == (number == 0) else flat[::-1])

    def at(ring: Points, height: float) -> Points:
        return np.column_stack([ring, np.full(len(ring), height)])

    faces: list[Face] = [
        [at(ring, low)[::-1] for ring in rings],
        [at(ring, high) for ring in rings],
    ]
    for ring in rings:
        bottom, top = at(ring, low), at(ring, high)
        faces += [
            [np.stack([bottom[i], bottom[i + 1], top[i + 1], top[i], bottom[i]])]
            for i in range(len(ring) - 1)
        ]
    return faces


@tools.tool(
    "3d_convex_hull",
    "3D convex hull",
    inputs=[Port("layer", "vector", help="Points, lines or polygons with heights")],
    outputs=[RESULT],
    params=[
        Param(
            "whole_layer",
            "boolean",
            False,
            help="One solid around all features instead of one for each",
        )
    ],
)
def convex_hull(context: RunContext, layer: Vector, whole_layer: bool) -> Vector:
    """Create the smallest solid without dents around points in space.

    It is like a film wrapped tightly around all corners of a feature. The faces are
    triangles, and the parts of a multi polygon. At least four corners that are not all
    in one plane are needed; features without them are left out. Heights must be in
    metres.

    The solid around the whole layer has the field ``count``, the number of features.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    bodies = solids.counted(context, layer, solids.read_bodies(ws, layer, metric))
    if whole_layer:
        parts = [_corners(body) for body in bodies]
        faces = hull(np.concatenate(parts)) if parts else None
        if faces is None:
            raise ToolError(_NO_SPACE)
        shapes = store_shapes(
            ws,
            context,
            CRS.from_epsg(metric),
            [("count", "integer")],
            [(solids.multipolygon(faces), len(parts))],
            name="hull",
        )
        return ws.create_vector(
            sql.SQL("SELECT {} AS geom, s.count FROM {} AS s").format(
                transformed(sql.SQL("s.geom"), metric, layer.srid), ws.relation(shapes)
            ),
            srid=layer.srid,
            name=f"{r.label(layer, 'Layer')} hull",
        )
    left = 0

    def rows() -> Iterator[tuple[Any, ...]]:
        nonlocal left
        for body in bodies:
            faces = hull(_corners(body))
            if faces is None:
                left += 1
            else:
                yield solids.multipolygon(faces), body.fid

    try:
        result = solids.replace_shapes(context, layer, metric, [], rows(), "hulls")
    except ToolError:
        if left:
            raise ToolError(_NO_SPACE) from None
        raise
    if left:
        context.log(f"{left} features were left out: their corners are flat", "warning")
    return result


_NO_SPACE = (
    "A solid needs at least four corners that are not all in one plane; the layer may"
    " have no heights"
)


def _corners(body: Body) -> Points:
    rings = [ring for face in body.faces for ring in face]
    return np.concatenate([np.empty((0, 3)), *body.points, *body.lines, *rings])


def hull(points: Points) -> list[Face] | None:
    """Return the triangles around points, looking outwards; ``None`` if all is flat."""
    points = np.unique(points, axis=0)
    if len(points) < 4:
        return None
    middle = points.mean(axis=0)
    moved = points - middle
    spread = np.linalg.svd(moved, compute_uv=False)
    if spread[2] <= 1e-9 * spread[0]:
        return None
    try:
        found = ConvexHull(moved)
    except QhullError:
        return None
    faces: list[Face] = []
    for corners, plane in zip(found.simplices, found.equations, strict=True):
        ring = moved[corners]
        if np.cross(ring[1] - ring[0], ring[2] - ring[0]) @ plane[:3] < 0:
            ring = ring[::-1]
        faces.append([np.concatenate([ring, ring[:1]]) + middle])
    return faces


@tools.tool(
    "make_solid",
    "Make solid",
    inputs=[SURFACES],
    outputs=[RESULT],
)
def make_solid(context: RunContext, layer: Vector) -> Vector:
    """Check whether the faces of each feature close a solid, and turn them outwards.

    Volumes, 3D printing and viewers need faces whose corners go counter-clockwise if
    they are seen from outside. Faces that share an edge are made to agree; the shape
    does not change. New fields:

    - ``closed``: whether every edge belongs to faces on both sides
    - ``open_edges``: number of edges at which a face is missing

    Corners that are less than a thousandth of a millimetre apart are the same. Features
    without polygons are left out. Heights must be in metres.
    """
    check_type(layer, "polygon")
    metric = metric_of(context, layer)
    ws = Workspace.of(context)
    closed = whole = 0

    def rows() -> Iterator[tuple[Any, ...]]:
        nonlocal closed, whole
        bodies = solids.read_bodies(ws, layer, metric)
        for body in solids.counted(context, layer, bodies):
            if not body.faces:
                continue
            faces = solids.as_solid(body.faces)
            gaps = 0
            if faces is None:
                faces = solids.outwards(body.faces)
                gaps = solids.open_edges(faces)
            whole += 1
            closed += not gaps
            yield solids.multipolygon(faces), body.fid, not gaps, gaps

    result = solids.replace_shapes(
        context,
        layer,
        metric,
        [("closed", "boolean"), ("open_edges", "integer")],
        rows(),
        "solids",
    )
    context.log(f"{closed:,} of {whole:,} features are closed solids")
    return result


# --- triangles

TOGETHER, SEPARATE = "one feature for each surface", "one feature for each triangle"


@tools.tool(
    "triangulate_surface",
    "Triangulate surface",
    inputs=[SURFACES],
    outputs=[RESULT],
    params=[
        Param(
            "output",
            "choice",
            TOGETHER,
            choices=(TOGETHER, SEPARATE),
            help="Keep the triangles of a feature together or apart",
        )
    ],
)
def triangulate_surface(context: RunContext, layer: Vector, output: str) -> Vector:
    """Divide polygons in space into triangles, also if they are steep or upright.

    Every triangle is flat, which many programs for 3D need. The corners are those of
    the polygons, and holes stay open. Triangles look to the same side as their polygon.
    All fields are kept; triangles that are features of their own also get
    ``triangle_area``, the true area in space in square metres.

    "Triangulate polygons" does the same on the map and cannot divide upright walls.
    Heights must be in metres.
    """
    check_type(layer, "polygon")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    apart = output == SEPARATE

    def rows() -> Iterator[tuple[Any, ...]]:
        bodies = solids.read_bodies(ws, layer, metric)
        for body in solids.counted(context, layer, bodies):
            parts = solids.triangulate(ws, body.faces, f"Feature {body.fid}")
            corners = np.concatenate([np.empty((0, 3, 3)), *parts])
            closed = np.concatenate([corners, corners[:, :1]], axis=1)
            if apart:
                areas = solids.triangle_areas(corners).tolist()
                for ring, area in zip(closed, areas, strict=True):
                    yield solids.multipolygon([[ring]]), body.fid, area
            elif len(closed):
                yield solids.multipolygon([[ring] for ring in closed]), body.fid

    fields: list[Field] = [("triangle_area", "double precision")] if apart else []
    return solids.replace_shapes(context, layer, metric, fields, rows(), "triangles")


# --- measures


def _measured(
    context: RunContext,
    layer: Vector,
    fields: Sequence[Field],
    name: str,
    function: Callable[[Body], Sequence[Any]],
) -> Vector:
    """Add fields that are calculated from the faces of each feature."""
    check_type(layer, "polygon")
    metric = metric_of(context, layer)
    bodies = solids.read_bodies(Workspace.of(context), layer, metric)
    return solids.add_values(
        context,
        layer,
        fields,
        (
            (body.fid, *function(body))
            for body in solids.counted(context, layer, bodies)
            if body.faces
        ),
        name,
    )


@tools.tool(
    "3d_area",
    "3D area",
    inputs=[SURFACES],
    outputs=[RESULT],
)
def area_in_space(context: RunContext, layer: Vector) -> Vector:
    """Add a field with the true area of sloped surfaces, in square metres.

    ``area_3d`` is the sum of all faces of a feature: a roof has more area than its
    outline, and an upright wall has an area too. A solid gets its whole surface,
    bottom included. Faces that are not flat are measured as triangles.

    Heights must be in metres. Without heights, it is the ordinary area. "Surface area
    ratio" measures the ground in a height model.
    """
    ws = Workspace.of(context)

    def area(body: Body) -> Sequence[Any]:
        parts = solids.triangulate(ws, body.faces, f"Feature {body.fid}")
        return [math.fsum(float(solids.triangle_areas(p).sum()) for p in parts)]

    return _measured(context, layer, [("area_3d", "double precision")], "3D area", area)


@tools.tool(
    "volume",
    "Volume",
    inputs=[SOLIDS],
    outputs=[RESULT],
)
def volume(context: RunContext, layer: Vector) -> Vector:
    """Add a field with the volume of closed solids, in cubic metres.

    A feature is a solid if its polygons close a space on all sides, such as the result
    of "Extrude" or "3D convex hull". ``volume`` is empty for others; "Make solid" tells
    how many edges are open. Hollow spaces inside are subtracted if their faces look
    into them.

    Heights must be in metres. "Raster surface volume" measures the volume above a level
    in a height model.
    """
    open_ones = 0

    def measure(body: Body) -> Sequence[Any]:
        nonlocal open_ones
        faces = solids.as_solid(body.faces)
        if faces is None:
            open_ones += 1
            return [None]
        return [solids.signed_volume(faces)]

    result = _measured(
        context, layer, [("volume", "double precision")], "volume", measure
    )
    if open_ones:
        context.log(f"{open_ones} features are no closed solids", "warning")
    return result


@tools.tool(
    "check_planar",
    "Check planar",
    inputs=[SURFACES],
    outputs=[RESULT],
    params=[
        Param(
            "tolerance",
            "number",
            0.01,
            minimum=0,
            maximum=1e6,
            help="How far corners may be from the plane, in metres",
        )
    ],
)
def check_planar(context: RunContext, layer: Vector, tolerance: float) -> Vector:
    """Check whether polygons in space are flat.

    A polygon with four or more corners can be bent, for example if its heights were
    measured one by one. ``deviation`` is the largest distance of a corner from the
    plane that fits best, in metres, and ``planar`` tells whether it is within the
    tolerance. If a feature has several polygons, each has its own plane, and the worst
    one counts. "Triangulate surface" turns bent polygons into flat triangles.

    Heights must be in metres. Polygons without heights are always flat.
    """

    def check(body: Body) -> Sequence[Any]:
        away = max(solids.deviation(face) for face in body.faces)
        # Coordinates have about a nanometre of rounding.
        return [away <= tolerance + 1e-8, away]

    return _measured(
        context,
        layer,
        [("planar", "boolean"), ("deviation", "double precision")],
        "planar",
        check,
    )
