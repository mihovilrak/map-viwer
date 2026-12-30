"""Surfaces and solids in space, as lists of flat faces.

PostGIS has no tools for solids without another extension, so they are kept as multi
polygons whose parts are the faces. The outer ring of a face goes counter-clockwise
when it is seen from outside, and holes go the other way.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, LiteralString

import numpy as np
from psycopg import sql
from rasterio.crs import CRS
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library._raster import Field, stage, store_shapes
from mapviewer.library._shapes import transformed
from mapviewer.postgis import Workspace

Points = np.ndarray[Any, np.dtype[np.float64]]
"""Coordinates: one row for each point, with x, y and z."""
Face = list[Points]
"""Outer ring and holes. The last point of a ring is the first one again."""

_BATCH = 500
_MOST_CORNERS = 5_000_000
_SNAP = 1e-6
"""Metres; corners that are closer than this are the same."""


@dataclasses.dataclass(slots=True, frozen=True)
class Body:
    """A feature in space.

    Attributes:
        fid: Id of the feature.
        points: Its single points.
        lines: Its lines.
        faces: Its polygons.
    """

    fid: int
    points: list[Points]
    lines: list[Points]
    faces: list[Face]


def read_bodies(ws: Workspace, layer: Vector, srid: int) -> Iterator[Body]:
    """Read features with their heights, by id.

    Those without a geometry are left out. Points without a height get 0.

    Args:
        ws: Workspace of the run.
        layer: The layer.
        srid: Coordinate system to convert to.
    """
    [(corners,)] = r.fetch(
        ws,
        sql.SQL("SELECT coalesce(sum(ST_NPoints(t.geom)), 0) FROM {} AS t").format(
            ws.relation(layer)
        ),
    )
    if corners > _MOST_CORNERS:
        raise ToolError(
            f"The layer has {corners:,} corners; at most {_MOST_CORNERS:,} are possible"
        )
    query = sql.SQL(
        "SELECT s.fid, (SELECT json_agg(json_build_array(ST_Dimension(d.geom),"
        " ST_AsGeoJSON(CASE WHEN GeometryType(d.geom) LIKE 'TRIANGLE%%' THEN"
        " ST_MakePolygon(ST_ExteriorRing(d.geom)) ELSE d.geom END, 15, 0)::json"
        " -> 'coordinates') ORDER BY d.path)"
        " FROM ST_Dump(ST_Force3DZ({})) AS d WHERE NOT ST_IsEmpty(d.geom))"
        " FROM (SELECT t.fid, t.geom FROM {} AS t WHERE t.fid > %(last)s"
        " AND NOT ST_IsEmpty(t.geom) ORDER BY t.fid LIMIT %(batch)s) AS s"
        " ORDER BY s.fid"
    ).format(transformed(sql.SQL("s.geom"), layer.srid, srid), ws.relation(layer))
    last = -(2**31)
    while True:
        with ws.connection() as conn:
            rows = conn.execute(query, {"last": last, "batch": _BATCH}).fetchall()
        for fid, parts in rows:
            body = Body(fid, [], [], [])
            for dimension, coordinates in parts or []:
                if dimension == 0:
                    body.points.append(np.array([coordinates], float))
                elif dimension == 1:
                    body.lines.append(np.array(coordinates, float))
                else:
                    body.faces.append([np.array(ring, float) for ring in coordinates])
            yield body
        if len(rows) < _BATCH:
            return
        last = rows[-1][0]


def counted(
    context: RunContext, layer: Vector, bodies: Iterable[Body], end: float = 0.8
) -> Iterator[Body]:
    """Report the progress while features are read."""
    whole = max(1, r.count(Workspace.of(context), layer))
    for number, body in enumerate(bodies):
        if number % 50 == 0:
            context.progress(end * number / whole)
        yield body


# --- measures


def area_vector(ring: Points) -> Points:
    """Return a vector upright on a ring, as long as its area (Newell).

    It points to the side from which the ring goes counter-clockwise.
    """
    moved = ring - ring[0]
    return np.cross(moved[:-1], moved[1:]).sum(axis=0) / 2


def directed(face: Face) -> Face:
    """Turn holes so that they go the other way than the outer ring."""
    outer = area_vector(face[0])
    return [
        face[0],
        *(h[::-1] if float(area_vector(h) @ outer) > 0 else h for h in face[1:]),
    ]


def face_vector(face: Face) -> Points:
    """Return the vector of a face without its holes; see :func:`area_vector`."""
    return np.sum([area_vector(ring) for ring in directed(face)], axis=0)


def deviation(face: Face) -> float:
    """Return how far the corners of a face are from the plane that fits best."""
    points = np.concatenate([ring[:-1] for ring in face])
    if len(points) < 4:
        return 0.0
    moved = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(moved, full_matrices=False)
    return float(np.abs(moved @ axes[-1]).max())


# --- closed surfaces


def _corner_numbers(points: Points) -> Any:
    """Number points; those that are very close to each other get the same number."""
    pairs = cKDTree(points).query_pairs(_SNAP, output_type="ndarray")
    count = len(points)
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (count, count)
    )
    return csgraph.connected_components(graph, directed=False)[1]


def near_each_other(one: Points, two: Points) -> bool:
    """Whether two sets of points have a common one."""
    return any(cKDTree(one).query_ball_tree(cKDTree(two), _SNAP))


def _edges(faces: Sequence[Face]) -> list[list[tuple[int, int]]]:
    """Return the edges of each face, between corners that are the same if close."""
    rings = [[*directed(face)] for face in faces]
    every = [ring for face in rings for ring in face]
    if not every:
        return []
    places, first = np.unique(np.concatenate(every), axis=0, return_inverse=True)
    numbers = _corner_numbers(places)[first.ravel()].tolist()
    at = 0
    found = []
    for face in rings:
        edges = []
        for ring in face:
            keys = numbers[at : at + len(ring)]
            at += len(ring)
            edges += [(a, b) for a, b in itertools.pairwise(keys) if a != b]
        found.append(edges)
    return found


def open_edges(faces: Sequence[Face]) -> int:
    """Return at how many edges the faces do not close a solid.

    Every edge must be used in both directions equally often.
    """
    balance: Counter[tuple[int, int]] = Counter()
    for edges in _edges(faces):
        for a, b in edges:
            if a < b:
                balance[a, b] += 1
            else:
                balance[b, a] -= 1
    return sum(1 for number in balance.values() if number)


def signed_volume(faces: Sequence[Face]) -> float:
    """Return the volume in a closed surface; below 0 if its faces look inwards."""
    if not faces:
        return 0.0
    origin = faces[0][0][0]
    return sum(float((face[0][0] - origin) @ face_vector(face)) for face in faces) / 3


def outwards(faces: Sequence[Face]) -> list[Face]:
    """Turn faces so that they all look outwards.

    Faces that share an edge with exactly one other are turned like that one. Then each
    connected group is turned inside out if its volume is below 0.
    """
    edges = _edges(faces)
    users: dict[tuple[int, int], list[tuple[int, bool]]] = defaultdict(list)
    for number, own in enumerate(edges):
        for a, b in own:
            users[(a, b) if a < b else (b, a)].append((number, a < b))
    turn: dict[int, bool] = {}
    result = [directed(face) for face in faces]
    for start in range(len(faces)):
        if start in turn:
            continue
        turn[start] = False
        group, waiting = [start], [start]
        while waiting:
            number = waiting.pop()
            for a, b in edges[number]:
                near = users[(a, b) if a < b else (b, a)]
                if len(near) != 2:
                    continue
                for other, forward in near:
                    if other != number and other not in turn:
                        same = forward == (a < b)
                        turn[other] = turn[number] ^ same
                        group.append(other)
                        waiting.append(other)
        members = [_turned(result[n]) if turn[n] else result[n] for n in group]
        if signed_volume(members) < 0:
            members = [_turned(face) for face in members]
        for number, face in zip(group, members, strict=True):
            result[number] = face
    return result


def _turned(face: Face) -> Face:
    return [ring[::-1] for ring in face]


def as_solid(faces: Sequence[Face]) -> list[Face] | None:
    """Return the faces of a closed solid, looking outwards; ``None`` if it is open.

    Faces that fit together already are not turned, so that hollow spaces inside stay.
    """
    if not faces:
        return None
    if not open_edges(faces):
        found = [directed(face) for face in faces]
        return [_turned(f) for f in found] if signed_volume(found) < 0 else found
    found = outwards(faces)
    return None if open_edges(found) else found


# --- triangles


def triangulate(ws: Workspace, faces: Sequence[Face], what: str) -> list[Points]:
    """Divide each face into triangles between its corners.

    Args:
        ws: PostGIS divides the faces that are not simple.
        faces: The faces.
        what: Where they are from, for messages.

    Returns:
        For each face the corners of its triangles, by triangle, corner and axis. They
        look to the same side as the face.
    """
    result: list[Points | None] = []
    hard: list[tuple[int, Points, Points]] = []
    for number, face in enumerate(faces):
        normal = face_vector(face)
        size = float(np.linalg.norm(normal))
        if size <= 1e-12:
            result.append(np.empty((0, 3, 3)))
            continue
        normal = normal / size
        ring = face[0][:-1]
        if len(face) == 1 and _convex(ring, normal):
            count = len(ring) - 2
            corners = np.empty((count, 3, 3))
            corners[:, 0] = ring[0]
            corners[:, 1], corners[:, 2] = ring[1:-1], ring[2:]
            result.append(corners)
            continue
        result.append(None)
        points = np.concatenate(face)
        hard.append((number, points, _flat(points, normal)))
    for first in range(0, len(hard), 200):
        part = hard[first : first + 200]
        texts = []
        for number, _, flat in part:
            rings, at = [], 0
            for ring in faces[number]:
                corners = [
                    f"{x!r} {y!r}" for x, y in flat[at : at + len(ring)].tolist()
                ]
                corners[-1] = corners[0]
                rings.append(f"({','.join(corners)})")
                at += len(ring)
            texts.append((number, f"POLYGON({','.join(rings)})"))
        table, _ = stage(ws, ["integer", "text"], texts)
        found = r.fetch(
            ws,
            sql.SQL(
                "SELECT s.c0, ST_IsValid(s.g), CASE WHEN ST_IsValid(s.g) THEN"
                " ST_AsGeoJSON(ST_CollectionHomogenize(ST_TriangulatePolygon(s.g)), 15,"
                " 0) END FROM (SELECT t.c0, ST_GeomFromText(t.c1) AS g FROM {} AS t)"
                " AS s ORDER BY s.c0"
            ).format(table),
        )
        for (number, points, flat), (_, valid, text) in zip(part, found, strict=True):
            if not valid:
                raise ToolError(
                    f"{what} has a face that crosses itself; repair it with"
                    ' "Fix geometries" first'
                )
            result[number] = _lifted(json.loads(text), points, flat, faces[number])
    return [corners for corners in result if corners is not None]


def _flat(points: Points, normal: Points) -> Points:
    """Return the coordinates of points in the plane upright on a vector."""
    axis = np.zeros(3)
    axis[int(np.abs(normal).argmin())] = 1
    along = np.cross(axis, normal)
    along /= np.linalg.norm(along)
    moved = points - points[0]
    flat = np.column_stack([moved @ along, moved @ np.cross(normal, along)])
    # PostGIS writes 15 digits at most, and the corners have to be found again.
    return np.round(flat, 9 if np.abs(flat).max() < 1e5 else 6)


def _convex(ring: Points, normal: Points) -> bool:
    if len(ring) == 3:
        return True
    if len(ring) > 64:
        return False
    before, after = ring - np.roll(ring, 1, axis=0), np.roll(ring, -1, axis=0) - ring
    turns = np.cross(before, after) @ normal
    if not (turns > 0).all():
        return False
    # A star turns to the same side as well, but more than once.
    lengths = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    angles = np.arctan2(turns / lengths, (before * after).sum(axis=1) / lengths)
    return bool(abs(angles.sum() - math.tau) < 1e-6)


def _lifted(shape: dict[str, Any], points: Points, flat: Points, face: Face) -> Points:
    """Put flat triangles back to their place in space."""
    place = {(x, y): i for i, (x, y) in reversed(list(enumerate(flat.tolist())))}
    polygons = shape["coordinates"]
    if shape["type"] == "Polygon":
        polygons = [polygons]
    rows = [[place[x, y] for x, y in polygon[0][:3]] for polygon in polygons]
    corners = points[np.array(rows, np.int64)]
    normal = face_vector(face)
    looks = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    wrong = looks @ normal < 0
    corners[wrong] = corners[wrong][:, ::-1]
    return corners


def triangle_areas(corners: Points) -> Points:
    """Return the area of each triangle."""
    looks = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return np.linalg.norm(looks, axis=1) / 2


# --- results


def multipolygon(faces: Iterable[Face]) -> dict[str, Any]:
    """Return faces as a geometry in GeoJSON."""
    return {
        "type": "MultiPolygon",
        "coordinates": [[ring.tolist() for ring in face] for face in faces],
    }


def replace_shapes(
    context: RunContext,
    layer: Vector,
    srid: int,
    fields: Sequence[Field],
    rows: Iterable[tuple[Any, ...]],
    name: str,
) -> Vector:
    """Give the features of a layer new geometries, and more fields.

    Args:
        context: Context of the run.
        layer: The layer.
        srid: Coordinate system of the new geometries, in metres.
        fields: New fields; a number is added to names that are taken.
        rows: Geometry in GeoJSON, id of the feature, and a value for each field. A
            feature can have several rows.
        name: Put after the name of the layer.
    """
    ws = Workspace.of(context)
    kinds: list[Field] = [("source", "integer")]
    kinds += [(f"v{number}", kind) for number, (_, kind) in enumerate(fields)]
    shapes = store_shapes(ws, context, CRS.from_epsg(srid), kinds, rows, name="shapes")
    attributes, names = ws.attributes(layer, "a")
    values: dict[str, sql.Composable] = {
        field: sql.SQL("s.{}").format(sql.Identifier(f"v{number}"))
        for number, (field, _) in enumerate(fields)
    }
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {} AS geom {} {} FROM {} AS a JOIN {} AS s"
            " ON s.source = a.fid ORDER BY a.fid, s.fid"
        ).format(
            transformed(sql.SQL("s.geom"), srid, layer.srid),
            attributes,
            r.new_columns(values, names),
            ws.relation(layer),
            ws.relation(shapes),
        ),
        srid=layer.srid,
        name=f"{layer.name or 'Layer'} {name}",
        context=context,
    )


def add_values(
    context: RunContext,
    layer: Vector,
    fields: Sequence[Field],
    rows: Iterable[Sequence[Any]],
    name: str,
) -> Vector:
    """Copy a layer with new fields; geometries and features stay as they are."""
    ws = Workspace.of(context)
    kinds: list[LiteralString] = ["integer", *(kind for _, kind in fields)]
    table, _ = stage(ws, kinds, rows)
    attributes, names = ws.attributes(layer, "a")
    values: dict[str, sql.Composable] = {
        field: sql.SQL("s.{}").format(sql.Identifier(f"c{number}"))
        for number, (field, _) in enumerate(fields, 1)
    }
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, a.geom {} {} FROM {} AS a LEFT JOIN {} AS s ON s.c0 = a.fid"
        ).format(attributes, r.new_columns(values, names), ws.relation(layer), table),
        srid=layer.srid,
        name=f"{layer.name or 'Layer'} {name}",
        context=context,
        keep_empty=True,
    )
