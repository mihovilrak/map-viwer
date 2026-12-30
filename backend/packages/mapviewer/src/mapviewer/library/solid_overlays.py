"""3D: what solids have in common, and one without the other."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from psycopg import sql
from rasterio.crs import CRS

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library import _solids as solids
from mapviewer.library._raster import store_shapes
from mapviewer.library._shapes import RESULT, check_type, metric_of, transformed
from mapviewer.library._solid_overlay import Solid, apart, combine
from mapviewer.library.solids import SOLIDS
from mapviewer.postgis import Workspace
from mapviewer.tools import Port, tools

OVERLAY = Port(
    "overlay", "vector", help="Layer with the other solids, of the same kind"
)
_MOST_STEPS = 5_000


def _read(
    context: RunContext, layer: Vector, metric: int, origin: Any | None
) -> tuple[dict[int, Solid], Any]:
    """Return the closed solids of a layer by id, seen from a place near them."""
    check_type(layer, "polygon")
    ws = Workspace.of(context)
    found: dict[int, Solid] = {}
    left = 0
    for body in solids.read_bodies(ws, layer, metric):
        context.check_cancelled()
        if not body.faces:
            continue
        if origin is None:
            # Small numbers are more exact.
            origin = np.floor(body.faces[0][0][0])
        faces = solids.as_solid([[ring - origin for ring in f] for f in body.faces])
        if faces is None or solids.signed_volume(faces) <= 1e-9:
            left += 1
            continue
        found[body.fid] = Solid.of(ws, faces, f"Feature {body.fid}")
    if left:
        context.log(
            f"{r.label(layer, 'A layer')}: {left} features are no closed solids and are"
            ' not used; "Make solid" tells why',
            "warning",
        )
    if not found:
        raise ToolError(f"{r.label(layer, 'A layer')} has no closed solids")
    return found, origin


def _meeting(
    context: RunContext, one: dict[int, Solid], two: dict[int, Solid], *, same: bool
) -> list[tuple[int, int]]:
    """Return the pairs of solids whose boxes touch."""
    ids = list(two)
    lows = np.array([two[fid].low for fid in ids])
    highs = np.array([two[fid].high for fid in ids])
    pairs = []
    for fid, solid in one.items():
        context.check_cancelled()
        near = ((solid.low <= highs) & (lows <= solid.high)).all(axis=1)
        pairs += [(fid, ids[place]) for place in np.flatnonzero(near).tolist()]
        if len(pairs) > _MOST_STEPS:
            raise ToolError(
                f"More than {_MOST_STEPS:,} pairs of solids are close to each other;"
                " select fewer features"
            )
    return [pair for pair in pairs if not same or pair[0] < pair[1]]


def _shape(faces: list[solids.Face], origin: Any) -> dict[str, Any]:
    return solids.multipolygon([[ring + origin for ring in face] for face in faces])


@tools.tool(
    "3d_intersection",
    "3D intersection",
    inputs=[SOLIDS, OVERLAY],
    outputs=[RESULT],
)
def intersection_in_space(
    context: RunContext, layer: Vector, overlay: Vector
) -> Vector:
    """Find the space that solids of two layers have in common.

    There is a solid for each pair of features that overlap, with the fields of both;
    those of the overlay start with ``overlay_``. Solids that only touch have nothing in
    common. If both layers are the same, the overlaps within the layer are found, each
    pair once.

    The input must be closed solids, such as from "Extrude", with heights in metres;
    other features are not used. Hollow spaces are possible. At most 5,000 pairs of
    solids that are close to each other.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    one, origin = _read(context, layer, metric, None)
    two, _ = _read(context, overlay, metric, origin)
    pairs = _meeting(context, one, two, same=layer.table == overlay.table)

    def rows() -> Iterator[tuple[Any, ...]]:
        for number, (a, b) in enumerate(pairs):
            context.progress(0.1 + 0.8 * number / len(pairs))
            faces = combine(ws, one[a], two[b], "intersection")
            if faces:
                yield _shape(faces, origin), a, b

    found = list(rows())
    if not found:
        raise ToolError("No solids overlap")
    shapes = store_shapes(
        ws,
        context,
        CRS.from_epsg(metric),
        [("one", "integer"), ("two", "integer")],
        found,
        name="parts",
    )
    attributes, names = ws.attributes(layer, "a")
    more, _ = ws.attributes(overlay, "b", prefix="overlay_", taken=names)
    return ws.create_vector(
        sql.SQL(
            "SELECT {} AS geom {} {} FROM {} AS s JOIN {} AS a ON a.fid = s.one"
            " JOIN {} AS b ON b.fid = s.two ORDER BY s.fid"
        ).format(
            transformed(sql.SQL("s.geom"), metric, layer.srid),
            attributes,
            more,
            ws.relation(shapes),
            ws.relation(layer),
            ws.relation(overlay),
        ),
        srid=layer.srid,
        name=f"{r.label(layer, 'Solids')} 3D intersection",
        context=context,
    )


@tools.tool(
    "3d_difference",
    "3D difference",
    inputs=[SOLIDS, OVERLAY],
    outputs=[RESULT],
)
def difference_in_space(context: RunContext, layer: Vector, overlay: Vector) -> Vector:
    """Cut the solids of one layer out of those of another.

    For example, a tunnel out of a hill. All solids of the overlay are removed from each
    feature of the first layer, which keeps its fields. Features that are completely
    inside of others disappear. The result can have several parts and hollow spaces.

    The input must be closed solids, such as from "Extrude", with heights in metres;
    other features are not used. At most 5,000 pairs of solids that are close to each
    other.
    """
    if layer.table == overlay.table:
        raise ToolError("Choose two different layers")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    one, origin = _read(context, layer, metric, None)
    two, _ = _read(context, overlay, metric, origin)
    pairs: dict[int, list[int]] = {}
    for a, b in _meeting(context, one, two, same=False):
        pairs.setdefault(a, []).append(b)
    rows = []
    for number, (fid, solid) in enumerate(one.items()):
        context.progress(0.1 + 0.8 * number / len(one))
        faces = solid.faces
        for other in pairs.get(fid, []):
            context.check_cancelled()
            faces = combine(ws, solid, two[other], "difference")
            if not faces:
                break
            solid = Solid.of(ws, faces, f"Feature {fid}")
        if faces:
            rows.append((_shape(faces, origin), fid))
    if not rows:
        raise ToolError("Nothing is left of the solids")
    if gone := len(one) - len(rows):
        context.log(f"Nothing is left of {gone} features")
    return solids.replace_shapes(context, layer, metric, [], rows, "3D difference")


@tools.tool(
    "3d_union",
    "3D union",
    inputs=[
        SOLIDS,
        Port(
            "overlay",
            "vector",
            optional=True,
            help="Layer with more solids; only those of the first are joined if empty",
        ),
    ],
    outputs=[RESULT],
)
def union_in_space(
    context: RunContext, layer: Vector, overlay: Vector | None
) -> Vector:
    """Join solids that overlap or touch, so that walls between them disappear.

    The result has a solid for each group of connected ones, with ``count``, the number
    of features in it. The volume of overlaps is only counted once. Solids that share
    only an edge or a corner are in one feature as well.

    The input must be closed solids, such as from "Extrude", with heights in metres;
    other features are not used. At most 5,000 pairs of solids that are close to each
    other.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    one, origin = _read(context, layer, metric, None)
    every = list(one.values())
    if overlay is not None and overlay.table != layer.table:
        two, _ = _read(context, overlay, metric, origin)
        every += two.values()
    pairs = _meeting(context, dict(enumerate(every)), dict(enumerate(every)), same=True)
    groups = {number: [number] for number in range(len(every))}
    joined = dict(enumerate(every))
    where = {number: number for number in range(len(every))}
    for step, (a, b) in enumerate(pairs):
        context.progress(0.1 + 0.8 * step / len(pairs))
        first, second = sorted((where[a], where[b]))
        if first == second or apart(joined[first], joined[second]):
            continue
        faces = combine(ws, joined[first], joined[second], "union")
        if not _connected(joined[first], joined[second], faces):
            continue
        joined[first] = Solid.of(ws, faces, "A joined solid")
        for number in groups.pop(second):
            groups[first].append(number)
            where[number] = first
        del joined[second]
    shapes = store_shapes(
        ws,
        context,
        CRS.from_epsg(metric),
        [("count", "integer")],
        [
            (_shape(joined[number].faces, origin), len(members))
            for number, members in groups.items()
        ],
        name="joined",
    )
    context.log(f"{len(every):,} solids were joined to {len(groups):,}")
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom, s.count FROM {} AS s ORDER BY s.fid").format(
            transformed(sql.SQL("s.geom"), metric, layer.srid), ws.relation(shapes)
        ),
        srid=layer.srid,
        name=f"{r.label(layer, 'Solids')} 3D union",
        context=context,
    )


def _connected(one: Solid, two: Solid, faces: list[solids.Face]) -> bool:
    """Whether two solids overlap or touch: a cut or a common corner tells."""
    if len(faces) != len(one.faces) + len(two.faces):
        return True
    corners = [
        np.concatenate([ring for face in s.faces for ring in face]) for s in (one, two)
    ]
    whole = np.concatenate([ring for face in faces for ring in face])
    return len(whole) != len(corners[0]) + len(corners[1]) or bool(
        solids.near_each_other(*corners)
    )
