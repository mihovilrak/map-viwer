"""Union, intersection and difference of closed solids.

Every face is cut where the other solid goes through it or lies on it. The pieces are
inside the other solid, outside, or on its surface, and those that belong to the result
are put together. PostGIS finds the pieces, each face in its own plane; whether a piece
is inside follows from the solid angle under which the other solid is seen.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from psycopg import sql
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree

from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library import _solids as solids
from mapviewer.library._raster import stage
from mapviewer.library._solids import Face, Points
from mapviewer.postgis import Workspace

Kind = Literal["union", "intersection", "difference"]

_NEAR = 1e-7
"""Metres; faces are flat if no corner is farther from their plane."""


@dataclasses.dataclass(slots=True, frozen=True)
class _Exactness:
    """How exact the calculation is, in metres.

    Attributes:
        near: A corner this close to a plane is on it.
        grid: Coordinates in the plane of a face are rounded to this.
        join: Corners of the result that are closer than this are the same.
    """

    near: float
    grid: float
    join: float


_ATTEMPTS = (
    _Exactness(1e-7, 1e-8, 2e-6),
    _Exactness(1e-6, 1e-6, 1e-5),
    _Exactness(1e-6, 1.37e-6, 1e-5),
    _Exactness(1e-5, 1e-5, 1e-4),
    _Exactness(1e-5, 0.73e-5, 1e-4),
)
"""Tried one after the other until the result is closed. Faces that are nearly in one
plane, such as after a change of the coordinate system, need less exact numbers."""
_MOST_FACES = 20_000


@dataclasses.dataclass(slots=True, frozen=True)
class Solid:
    """A closed solid, ready to be cut.

    Attributes:
        faces: Flat faces that look outwards.
        normals: A vector of length 1 upright on each face.
        origins: A corner of each face.
        lows: Lowest coordinates of each face.
        highs: Highest coordinates.
        triangles: Corners of triangles that cover the surface.
    """

    faces: list[Face]
    normals: Points
    origins: Points
    lows: Points
    highs: Points
    triangles: Points

    @classmethod
    def of(cls, ws: Workspace, faces: Sequence[Face], what: str) -> Solid:
        """Prepare faces that close a solid; bent ones are divided into triangles."""
        flat: list[Face] = []
        for face in faces:
            if float(np.linalg.norm(solids.face_vector(face))) <= 1e-12:
                continue
            if solids.deviation(face) <= _NEAR:
                flat.append(solids.directed(face))
            else:
                for corners in solids.triangulate(ws, [face], what)[0]:
                    flat.append([np.concatenate([corners, corners[:1]])])
        if len(flat) > _MOST_FACES:
            raise ToolError(
                f"{what} has {len(flat):,} faces; at most {_MOST_FACES:,} are possible"
            )
        vectors = np.array([solids.face_vector(face) for face in flat])
        return cls(
            flat,
            vectors / np.linalg.norm(vectors, axis=1)[:, None],
            np.array([face[0][0] for face in flat]),
            np.array([face[0].min(axis=0) for face in flat]),
            np.array([face[0].max(axis=0) for face in flat]),
            np.concatenate(solids.triangulate(ws, flat, what)),
        )

    @property
    def low(self) -> Points:
        """Lowest coordinates."""
        return self.lows.min(axis=0)

    @property
    def high(self) -> Points:
        """Highest coordinates."""
        return self.highs.max(axis=0)


def apart(one: Solid, two: Solid) -> bool:
    """Whether the boxes around two solids do not touch."""
    return bool(
        (one.low > two.high + _NEAR).any() or (two.low > one.high + _NEAR).any()
    )


def combine(ws: Workspace, one: Solid, two: Solid, kind: Kind) -> list[Face]:
    """Return the faces of the union, intersection or difference of two solids.

    Raises:
        ToolError: If the result is not closed, because the solids meet in a way that
            the numbers are not exact enough for.
    """
    if apart(one, two):
        if kind == "union":
            return [*one.faces, *two.faces]
        return [] if kind == "intersection" else list(one.faces)
    sizes = [solids.signed_volume(solid.faces) for solid in (one, two)]
    least, most = {
        "union": (max(sizes), sum(sizes)),
        "intersection": (0.0, min(sizes)),
        "difference": (sizes[0] - min(sizes), sizes[0]),
    }[kind]
    margin = 1e-3 * max(sizes)
    for exact in _ATTEMPTS:
        result = _combined(ws, one, two, kind, exact)
        size = solids.signed_volume(result)
        if least - margin <= size <= most + margin and not solids.open_edges(result):
            return result
    raise ToolError(
        "The solids meet in a way that cannot be calculated exactly; move one of them a"
        " little"
    )


def _combined(
    ws: Workspace, one: Solid, two: Solid, kind: Kind, exact: _Exactness
) -> list[Face]:
    """Cut both solids and put the pieces of the result together."""
    pieces = [_pieces(ws, one, two, exact), _pieces(ws, two, one, exact)]
    chosen: list[Face] = []
    for number, (own, other) in enumerate(((one, two), (two, one))):
        places = np.array([piece.point for piece in pieces[number]]).reshape(-1, 3)
        inside = winding(places, other.triangles) > 0.5
        wanted: dict[int, list[_Piece]] = {}
        for piece, within in zip(pieces[number], inside.tolist(), strict=True):
            if piece.touches:
                # Faces on top of each other count once, as faces of the first solid.
                same = 1 if kind != "difference" else -1
                keep = number == 0 and piece.touches == same
            else:
                keep = within == (kind == "intersection")
                if kind == "difference" and number == 1:
                    keep = within
            if keep:
                wanted.setdefault(piece.face, []).append(piece)
        faces = _joined(ws, own, wanted)
        if kind == "difference" and number == 1:
            faces = [[ring[::-1] for ring in face] for face in faces]
        chosen += faces
    return healed(chosen, exact.join)


@dataclasses.dataclass(slots=True, frozen=True)
class _Piece:
    """A part of a face.

    Attributes:
        face: Number of the face.
        shape: The part in the plane of the face, as GeoJSON.
        point: A place inside of it, in space.
        touches: 1 if it lies on a face of the other solid that looks to the same side,
            -1 if to the opposite side, 0 if it is on none.
    """

    face: int
    shape: str
    point: Points
    touches: int


def _frame(normal: Points) -> Points:
    """Return two directions in the plane upright on a vector."""
    axis = np.zeros(3)
    axis[int(np.abs(normal).argmin())] = 1
    along = np.cross(axis, normal)
    along /= np.linalg.norm(along)
    return np.stack([along, np.cross(normal, along)])


def _pieces(ws: Workspace, own: Solid, other: Solid, exact: _Exactness) -> list[_Piece]:
    """Cut all faces of a solid with the surface of another one."""
    result: list[_Piece] = []
    rows: list[tuple[int, str, str]] = []
    beside: dict[int, list[tuple[int, int]]] = {}
    for number, face in enumerate(own.faces):
        frame = _frame(own.normals[number])
        origin = own.origins[number]
        near = (own.lows[number] <= other.highs + _NEAR).all(axis=1)
        near &= (own.highs[number] >= other.lows - _NEAR).all(axis=1)
        cuts: list[Points] = []
        for place in np.flatnonzero(near).tolist():
            found, side = _meeting(own, number, other, place, exact.near)
            cuts += found
            if side:
                beside.setdefault(number, []).append((place, side))

        def flat(points: Points, frame: Points = frame, origin: Points = origin) -> str:
            moved = (points - origin) @ frame.T
            return ",".join(f"{x!r} {y!r}" for x, y in moved.tolist())

        rings = ",".join(f"({flat(ring)})" for ring in face)
        lines = ",".join(f"({flat(cut)})" for cut in cuts)
        rows.append(
            (
                number,
                f"POLYGON({rings})",
                f"MULTILINESTRING({lines})" if lines else "MULTILINESTRING EMPTY",
            )
        )
    table, _ = stage(ws, ["integer", "text", "text"], rows)
    found = r.fetch(
        ws,
        sql.SQL(
            "WITH s AS (SELECT t.c0 AS n, ST_GeomFromText(t.c1) AS face,"
            " ST_GeomFromText(t.c2) AS cuts FROM {} AS t),"
            " lines AS (SELECT s.n, ST_UnaryUnion(ST_Collect("
            "ST_Boundary(s.face), s.cuts), {}) AS geom FROM s),"
            " areas AS (SELECT l.n, ST_Polygonize(l.geom) AS geom FROM lines AS l"
            " GROUP BY l.n),"
            " parts AS (SELECT s.n, s.face, d.geom, ST_PointOnSurface(d.geom) AS inside"
            " FROM areas AS a JOIN s ON s.n = a.n, LATERAL ST_Dump(a.geom) AS d)"
            " SELECT p.n, ST_AsGeoJSON(p.geom, 15, 0), ST_X(p.inside), ST_Y(p.inside)"
            " FROM parts AS p WHERE ST_Intersects(p.inside, p.face)"
            " ORDER BY p.n, p.geom"
        ).format(table, sql.Literal(exact.grid)),
    )
    for number, shape, x, y in found:
        frame = _frame(own.normals[number])
        point = own.origins[number] + x * frame[0] + y * frame[1]
        touches = 0
        for place, side in beside.get(number, []):
            if _inside(other.faces[place], other.normals[place], point):
                touches = side
        result.append(_Piece(number, shape, point, touches))
    return result


def _meeting(
    own: Solid, number: int, other: Solid, place: int, near: float
) -> tuple[list[Points], int]:
    """Return the lines in which a face of another solid meets a face of this one.

    Returns:
        The lines; and 1 or -1 if both faces are in one plane and look to the same or to
        opposite sides, otherwise 0.
    """
    normal, origin = own.normals[number], own.origins[number]
    face = other.faces[place]
    away = [(ring - origin) @ normal for ring in face]
    low, high = min(a.min() for a in away), max(a.max() for a in away)
    if low > near or high < -near:
        return [], 0
    across = other.normals[place]
    if low >= -near and high <= near:
        return list(face), 1 if float(normal @ across) > 0 else -1
    along = np.cross(normal, across)
    lines: list[Points] = []
    places: list[Points] = []
    for ring, side in zip(face, away, strict=True):
        on = np.abs(side) <= near
        places += list(ring[:-1][on[:-1]])
        for i in range(len(ring) - 1):
            if on[i] and on[i + 1]:
                lines.append(ring[i : i + 2])
            elif not on[i] and not on[i + 1] and side[i] * side[i + 1] < 0:
                share = side[i] / (side[i] - side[i + 1])
                places.append(ring[i] + (ring[i + 1] - ring[i]) * share)
    places.sort(key=lambda point: float(point @ along))
    for a, b in itertools.pairwise(places):
        if float(np.linalg.norm(b - a)) > near and _inside(face, across, (a + b) / 2):
            lines.append(np.stack([a, b]))
    return lines, 0


def _inside(face: Face, normal: Points, point: Points) -> bool:
    """Whether a point in the plane of a face is inside of it."""
    first, second = (axis for axis in range(3) if axis != int(np.abs(normal).argmax()))
    x, y = float(point[first]), float(point[second])
    crossings = 0
    for ring in face:
        xs, ys = ring[:, first], ring[:, second]
        above = ys > y
        change = above[:-1] != above[1:]
        if change.any():
            x1, x2 = xs[:-1][change], xs[1:][change]
            y1, y2 = ys[:-1][change], ys[1:][change]
            crossings += int((x < x1 + (y - y1) / (y2 - y1) * (x2 - x1)).sum())
    return crossings % 2 == 1


def winding(places: Points, triangles: Points) -> Points:
    """Return how often a closed surface goes around each place: 1 inside, 0 outside.

    It is the sum of the solid angles of all triangles (Van Oosterom and Strackee,
    1983), which needs no ray that could hit an edge.
    """
    result = np.empty(len(places))
    chunk = max(1, 2_000_000 // max(1, len(triangles)))
    for first in range(0, len(places), chunk):
        part = places[first : first + chunk, None, None]
        moved = triangles[None] - part
        a, b, c = moved[:, :, 0], moved[:, :, 1], moved[:, :, 2]
        la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
        above = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
        below = (
            la * lb * lc
            + (a * b).sum(axis=2) * lc
            + (b * c).sum(axis=2) * la
            + (c * a).sum(axis=2) * lb
        )
        result[first : first + chunk] = np.arctan2(above, below).sum(axis=1) / math.tau
    return result


def _joined(ws: Workspace, own: Solid, wanted: dict[int, list[_Piece]]) -> list[Face]:
    """Put pieces of the same face together, back in space."""
    if not wanted:
        return []
    table, _ = stage(
        ws,
        ["integer", "text"],
        ((face, piece.shape) for face, pieces in wanted.items() for piece in pieces),
    )
    found = r.fetch(
        ws,
        sql.SQL(
            "SELECT s.n, ST_AsGeoJSON(d.geom, 15, 0) FROM (SELECT t.c0 AS n,"
            " ST_UnaryUnion(ST_Collect(ST_GeomFromGeoJSON(t.c1))) AS geom FROM {} AS t"
            " GROUP BY t.c0) AS s, LATERAL ST_Dump(s.geom) AS d"
            " WHERE ST_Dimension(d.geom) = 2 ORDER BY s.n, d.path"
        ).format(table),
    )
    faces: list[Face] = []
    for number, shape in found:
        frame = _frame(own.normals[number])
        rings = [np.array(ring, float) for ring in json.loads(shape)["coordinates"]]
        face = [own.origins[number] + ring[:, :2] @ frame for ring in rings]
        if float(solids.area_vector(face[0]) @ own.normals[number]) < 0:
            face = [ring[::-1] for ring in face]
        faces.append(solids.directed(face))
    return faces


def healed(faces: Sequence[Face], join: float) -> list[Face]:
    """Give faces that meet exactly the same corners.

    Args:
        faces: The faces.
        join: Corners that are closer than this many metres are the same.
    """
    return _with_corners(_snapped(faces, join), join)


def _snapped(faces: Sequence[Face], join: float) -> list[Face]:
    """Move corners that are nearly at the same place onto each other."""
    if not faces:
        return []
    points = np.concatenate([ring for face in faces for ring in face])
    pairs = cKDTree(points).query_pairs(join, output_type="ndarray")
    count = len(points)
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (count, count)
    )
    _, group = csgraph.connected_components(graph, directed=False)
    _, first = np.unique(group, return_index=True)
    moved, numbers = points[first][group], group
    result: list[Face] = []
    at = 0
    for face in faces:
        kept: list[Points] = []
        for place, ring in enumerate(face):
            part = slice(at, at + len(ring))
            at += len(ring)
            if len(np.unique(numbers[part])) < 3 or (place and not kept):
                continue  # a sliver, or a hole in one
            change = np.append(numbers[part][:-1] != numbers[part][1:], True)
            kept.append(moved[part][change])
        if kept:
            result.append(kept)
    return result


def _with_corners(faces: Sequence[Face], join: float) -> list[Face]:
    """Add corners of other faces to the edges on which they lie.

    Rounding can give one of two faces at an edge a corner more than the other.
    """
    if not faces:
        return []
    corners = np.unique(np.concatenate([r for face in faces for r in face]), axis=0)
    tree = cKDTree(corners)

    def filled(ring: Points) -> Points:
        parts = []
        for a, b in itertools.pairwise(ring):
            parts.append(a[None])
            way = b - a
            length = float(np.linalg.norm(way))
            near = tree.query_ball_point((a + b) / 2, length / 2)
            if len(near) < 2:
                continue
            moved = corners[near] - a
            share = moved @ way / length**2
            beside = np.linalg.norm(moved - share[:, None] * way, axis=1) <= join
            beside &= (share * length > join) & ((1 - share) * length > join)
            order = np.argsort(share[beside])
            parts.append(corners[near][beside][order])
        return np.concatenate([*parts, ring[-1:]])

    return [[filled(ring) for ring in face] for face in faces]
