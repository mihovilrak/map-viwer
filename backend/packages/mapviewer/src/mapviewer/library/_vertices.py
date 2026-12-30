"""Change the vertices of features in Python, for what PostGIS cannot do.

A *part* is a point, a line or a polygon, given as its *paths*: arrays with one row for
each vertex and the columns x, y and, if the layer has them, z and m. Points and lines
have one path. Polygons have one for each ring, the outer one first; the last vertex of
a ring repeats the first.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterator, Sequence

import numpy as np
import psycopg
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import Kind, check_type, metric_of, transformed
from mapviewer.postgis import Workspace

_Z = 0x80000000
_M = 0x40000000
_SRID = 0x20000000
_KINDS: dict[int, Kind] = {1: "point", 2: "line", 3: "polygon"}
_LISTS = (4, 5, 6, 7)

Paths = list[np.ndarray]
Change = Callable[[Kind, Paths], Paths | None]
"""Gets a part and returns its new paths, or nothing if the part goes away."""


def read_parts(shape: bytes) -> list[tuple[Kind, Paths]]:
    """Return the parts of an EWKB geometry, also of nested collections."""
    parts: list[tuple[Kind, Paths]] = []

    def note(kind: Kind, paths: Paths) -> Paths:
        parts.append((kind, paths))
        return paths

    change_parts(shape, note)
    return parts


def change_parts(shape: bytes, change: Change) -> bytes | None:
    """Return an EWKB geometry with every part changed, without its system.

    Args:
        shape: The geometry.
        change: Gets each part that is not empty.

    Returns:
        The new geometry, or ``None`` if nothing is left of it.

    Raises:
        ToolError: If the geometry has curves.
    """

    def read(at: int) -> tuple[bytes | None, int]:
        order = "<" if shape[at] == 1 else ">"
        (code,) = struct.unpack_from(f"{order}I", shape, at + 1)
        at += 9 if code & _SRID else 5
        width = 2 + bool(code & _Z) + bool(code & _M)
        flags, type_ = code & (_Z | _M), code & 0xFF

        def path(at: int, count: int) -> tuple[np.ndarray, int]:
            values = np.frombuffer(shape, f"{order}f8", count * width, at)
            return values.reshape(count, width).astype("<f8"), at + count * width * 8

        if type_ not in _KINDS and type_ not in _LISTS:
            raise ToolError("Curved geometries are not supported")
        if type_ == 1:
            point, at = path(at, 1)
            # An empty point is one without numbers.
            paths = [point] if np.isfinite(point[0, :2]).all() else []
        else:
            (count,) = struct.unpack_from(f"{order}I", shape, at)
            at += 4
            if type_ in _LISTS:
                members = []
                for _ in range(count):
                    member, at = read(at)
                    if member is not None:
                        members.append(member)
                if not members:
                    return None, at
                head = struct.pack("<BII", 1, type_ | flags, len(members))
                return head + b"".join(members), at
            paths = []
            if type_ == 2:
                line, at = path(at, count)
                paths = [line] if count else []
            else:
                for _ in range(count):
                    (points,) = struct.unpack_from(f"{order}I", shape, at)
                    ring, at = path(at + 4, points)
                    paths.append(ring)
        new = change(_KINDS[type_], paths) if paths else None
        return write_part(_KINDS[type_], new, flags) if new else None, at

    return read(0)[0]


def write_part(kind: Kind, paths: Sequence[np.ndarray], flags: int = 0) -> bytes:
    """Return a part as EWKB; ``flags`` tell whether it has heights and measures."""
    code = {"point": 1, "line": 2, "polygon": 3}[kind] | flags
    texts = [np.ascontiguousarray(path, "<f8").tobytes() for path in paths]
    if kind == "point":
        return struct.pack("<BI", 1, code) + texts[0]
    counts = [struct.pack("<I", len(path)) for path in paths]
    body = b"".join(n + t for n, t in zip(counts, texts, strict=True))
    if kind == "line":
        return struct.pack("<BI", 1, code) + body
    return struct.pack("<BII", 1, code, len(paths)) + body


def stream(
    context: RunContext, layer: Vector, srid: int, *, share: float = 0.9
) -> Iterator[list[tuple[int, bytes]]]:
    """Yield the ids and geometries (EWKB) of a layer, in blocks and by id.

    Args:
        context: Gets the progress, and stops the run if it was cancelled.
        layer: Layer to read; features without a geometry are skipped.
        srid: Coordinate system of the geometries.
        share: Part of the whole work that this is.
    """
    ws = Workspace.of(context)
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {} AS a").format(ws.relation(layer))
        ).fetchone()
    count, done, last = row[0] if row else 0, 0, -(2**63)
    while True:
        context.progress(share * min(1, done / max(count, 1)))
        with ws.connection() as conn:
            rows = conn.execute(
                sql.SQL(
                    "SELECT a.fid, ST_AsEWKB({}, 'NDR') FROM {} AS a WHERE a.fid > {}"
                    " AND NOT ST_IsEmpty(a.geom) ORDER BY a.fid LIMIT 1000"
                ).format(
                    transformed(sql.Identifier("a", "geom"), layer.srid, srid),
                    ws.relation(layer),
                    sql.Literal(last),
                )
            ).fetchall()
        if not rows:
            return
        yield [(fid, bytes(shape)) for fid, shape in rows]
        last, done = rows[-1][0], done + len(rows)


def store_shapes(
    context: RunContext,
    blocks: Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]],
    fields: Sequence[str] = (),
) -> sql.Identifier:
    """Store geometries made in Python in a temporary table.

    Args:
        context: Context of the run.
        blocks: Rows with an id, a geometry (EWKB) and the values of the fields.
        fields: Names of fields for numbers.

    Returns:
        The table, with the columns ``n`` (order of the rows), ``id``, ``shape``
        (geometry without a system) and the fields.
    """
    ws = Workspace.of(context)
    target = sql.Identifier(ws.schema, ws.new_table())
    names = sql.SQL("").join(
        sql.SQL(", {} double precision").format(sql.Identifier(name)) for name in fields
    )
    with ws.connection() as conn:
        conn.execute(
            sql.SQL(
                "CREATE TABLE {} (n bigserial, id bigint, shape geometry {})"
            ).format(target, names)
        )
    columns = sql.SQL(", ").join(map(sql.Identifier, ("id", "shape", *fields)))
    for rows in blocks:
        # COPY needs a cursor that talks to the server directly
        with (
            ws.connection() as conn,
            psycopg.Cursor(conn) as cursor,
            cursor.copy(
                sql.SQL("COPY {} ({}) FROM STDIN").format(target, columns)
            ) as copy,
        ):
            for fid, shape, values in rows:
                copy.write_row((fid, shape.hex(), *values))
    with ws.connection() as conn:
        conn.execute(sql.SQL("CREATE INDEX ON {} (id)").format(target))
        conn.execute(sql.SQL("ANALYZE {}").format(target))
    return target


def reshape_vertices(
    context: RunContext,
    layer: Vector,
    name: str,
    change: Change,
    *,
    kinds: Sequence[Kind] = (),
    metric: bool = False,
) -> Vector:
    """Replace the vertices of each feature; id and attributes stay.

    Args:
        context: Context of the run.
        layer: Layer to read.
        name: Put after the layer's name.
        change: Gets each part of a feature. Features without any part left are
            left out.
        kinds: Kinds of layers that the tool accepts; all if empty.
        metric: Calculate in metres.
    """
    if kinds:
        check_type(layer, *kinds)
    ws = Workspace.of(context)
    work = metric_of(context, layer) if metric else layer.srid

    def changed() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        for rows in stream(context, layer, work):
            new = ((fid, change_parts(shape, change)) for fid, shape in rows)
            yield [(fid, shape, ()) for fid, shape in new if shape is not None]

    shapes = store_shapes(context, changed())
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {} AS geom {} FROM {} AS a LEFT JOIN {} AS s ON s.id = a.fid"
        ).format(
            transformed(
                sql.SQL("ST_SetSRID(s.shape, {})").format(sql.Literal(work)),
                work,
                layer.srid,
            ),
            attributes,
            ws.relation(layer),
            shapes,
        ),
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


def unless_invalid(context: RunContext, layer: Vector, result: Vector) -> Vector:
    """Return a result in which features that became invalid are as they were.

    Args:
        context: Context of the run; its log gets their number.
        layer: The layer before the change.
        result: The layer after it, with the same ids.
    """
    ws = Workspace.of(context)
    join = sql.SQL("{} AS b JOIN {} AS a ON a.fid = b.fid").format(
        ws.relation(layer), ws.relation(result)
    )
    broken = sql.SQL("(ST_IsValid(b.geom) AND NOT ST_IsValid(a.geom))")
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {} WHERE {}").format(join, broken)
        ).fetchone()
    if row is None or not row[0]:
        return result
    context.log(f"{row[0]} features would become invalid and were not changed")
    attributes, _ = ws.attributes(result, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, CASE WHEN {} THEN b.geom ELSE a.geom END AS geom {} FROM {}"
        ).format(broken, attributes, join),
        srid=layer.srid,
        name=result.name,
        context=context,
    )
