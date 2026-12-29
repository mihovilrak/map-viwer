"""Vector geometry: the middle lines of long polygons, such as roads and rivers."""

from __future__ import annotations

import struct
from collections.abc import Iterator

import numpy as np
from psycopg import sql
from scipy.sparse import csgraph, csr_array
from scipy.spatial import KDTree, QhullError, Voronoi

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._relations import POLYGONS as ONLY_POLYGONS
from mapviewer.library._relations import aligned
from mapviewer.library._shapes import (
    POLYGONS,
    RESULT,
    added_fields,
    metric_of,
    transformed,
)
from mapviewer.library._vertices import (
    Paths,
    read_parts,
    store_shapes,
    stream,
    write_part,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

_MOST_POINTS = 50_000
"""Most points on the outline of one polygon."""

_ROUND = 1.5
"""An end of a line that is shorter than this many times the distance to the outline
only leads into a corner."""


def _spaced(ring: np.ndarray, spacing: float) -> np.ndarray:
    """Return points on a closed ring, at most a spacing apart."""
    steps = np.diff(ring, axis=0)
    counts = np.maximum(1, np.ceil(np.hypot(*steps.T) / spacing)).astype(np.int64)
    starts = np.repeat(np.arange(len(steps)), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    share = (np.arange(len(starts)) - first) / counts[starts]
    return ring[starts] + steps[starts] * share[:, None]


def _inside(places: np.ndarray, rings: list[np.ndarray]) -> np.ndarray:
    """Return which places are in a polygon, by counting borders to their right."""
    starts = np.concatenate([ring[:-1] for ring in rings])
    ends = np.concatenate([ring[1:] for ring in rings])
    steps = ends - starts
    result = np.zeros(len(places), bool)
    size = max(1, 4_000_000 // len(starts))
    for at in range(0, len(places), size):
        x, y = places[at : at + size].T[:, :, None]
        above = (starts[:, 1] > y) != (ends[:, 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            border = starts[:, 0] + (y - starts[:, 1]) * steps[:, 0] / steps[:, 1]
        result[at : at + size] = (above & (x < border)).sum(axis=1) % 2 == 1
    return result


def _hit(place: np.ndarray, towards: np.ndarray, rings: list[np.ndarray]) -> float:
    """Return how far the outline is from a place in a direction; 0 if it is not."""
    starts = np.concatenate([ring[:-1] for ring in rings]) - place
    steps = np.concatenate([np.diff(ring, axis=0) for ring in rings])
    turn = towards[0] * steps[:, 1] - towards[1] * steps[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (starts[:, 0] * steps[:, 1] - starts[:, 1] * steps[:, 0]) / turn
        across = (starts[:, 0] * towards[1] - starts[:, 1] * towards[0]) / turn
    met = (turn != 0) & (along > 0) & (across >= -1e-9) & (across <= 1 + 1e-9)
    return float(along[met].min()) if met.any() else 0.0


def default_spacing(rings: list[np.ndarray]) -> float:
    """Return a spacing of about a quarter of the usual width of a polygon."""
    length = sum(float(np.hypot(*np.diff(r, axis=0).T).sum()) for r in rings)
    area = sum(
        float((r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1]).sum() / 2)
        * (1 if i == 0 else -1)
        * (1 if _turns_left(r) else -1)
        for i, r in enumerate(np.subtract(ring, rings[0][0]) for ring in rings)
    )
    return max(min(area / length / 2, length / 50), length / 5000)


def _turns_left(ring: np.ndarray) -> bool:
    return bool((ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]).sum() > 0)


def middle_edges(
    rings: list[np.ndarray], spacing: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a network of lines that are equally far from two sides of a polygon.

    Args:
        rings: Closed rings; the outer one first.
        spacing: Longest distance between the points of the outline that are used.

    Returns:
        Places, pairs of their numbers for the lines, and for each place the distance to
        the outline.
    """
    border = np.unique(np.concatenate([_spaced(r, spacing) for r in rings]), axis=0)
    nothing = np.empty((0, 2)), np.empty((0, 2), np.int64), np.empty(0)
    try:
        cells = Voronoi(border)
    except QhullError:
        return nothing
    pairs = np.array(cells.ridge_vertices).reshape(-1, 2)
    good = np.append(_inside(cells.vertices, rings), False)  # -1 is infinity
    pairs = pairs[good[pairs].all(axis=1)]
    used, numbers = np.unique(pairs, return_inverse=True)
    if not len(used):
        return nothing
    places = cells.vertices[used]
    return places, numbers.reshape(-1, 2), KDTree(border).query(places)[0]


def longest_way(places: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Return the places along the longest way through a network without detours."""
    lengths = np.hypot(*(places[pairs[:, 0]] - places[pairs[:, 1]]).T)
    # A length of zero would mean that there is no connection.
    graph = csr_array(
        (np.maximum(lengths, 1e-12), (pairs[:, 0], pairs[:, 1])),
        shape=(len(places), len(places)),
    )
    # The largest of the pieces that are not connected.
    _, piece = csgraph.connected_components(graph, directed=False)
    weight = np.bincount(piece[pairs[:, 0]], lengths)
    start = int(np.flatnonzero(piece == weight.argmax())[0])
    before = np.empty(0, int)
    # The place that is farthest from any place is one end of the longest way.
    for _ in range(3):
        away, before = csgraph.dijkstra(
            graph, directed=False, indices=start, return_predecessors=True
        )
        end, start = start, int(np.where(np.isfinite(away), away, -1).argmax())
    way = [start]
    while way[-1] != end:
        way.append(int(before[way[-1]]))
    return np.array(way)


def _without_corner(way: np.ndarray, away: np.ndarray) -> int:
    """Return how many places at the start of a way only lead into a corner."""
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(way, axis=0).T))])
    # What is left between the last place and the outline belongs to the corner.
    short = run + away[0] <= _ROUND * away
    # The way through a round place such as a square has to keep some length.
    return min(int(np.flatnonzero(short).max(initial=0)), (len(way) - 1) // 2)


def middle_line(rings: list[np.ndarray], spacing: float, extend: bool) -> np.ndarray:
    """Return the middle line of a polygon, without branches; empty if there is none."""
    places, pairs, away = middle_edges(rings, spacing)
    if not len(pairs):
        return places
    way = longest_way(places, pairs)
    line, away = places[way], away[way]
    for _ in range(2):
        cut = _without_corner(line, away)
        line, away = line[cut:][::-1], away[cut:][::-1]
    if len(line) > 3:
        # The places lie a little on one and then on the other side of the middle.
        line, away = (line[:-1] + line[1:]) / 2, (away[:-1] + away[1:]) / 2
    if len(line) < 2 or not extend:
        return line
    for _ in range(2):
        # The direction over the width of the polygon, to not follow small bends.
        run = np.cumsum(np.hypot(*np.diff(line, axis=0).T))
        far = min(int(np.searchsorted(run, away[0])) + 1, len(line) - 1)
        towards = line[0] - line[far]
        size = np.hypot(*towards)
        if size > 0:
            towards = towards / size
            end = line[0] + towards * _hit(line[0], towards, rings)
            line = np.concatenate([end[None], line])
            away = np.concatenate([[0], away])
        line, away = line[::-1], away[::-1]
    return line


@tools.tool(
    "polygon_centerlines",
    "Polygon centerlines",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "lines",
            "choice",
            "one line",
            choices=("one line", "all branches"),
            help="The longest line through a polygon, or the whole network of lines in"
            " its middle, with all side arms",
        ),
        Param(
            "extend",
            "boolean",
            True,
            help="Lengthen the line at both ends to the outline; not used for all"
            " branches",
        ),
        Param(
            "spacing",
            "number",
            None,
            minimum=0.000001,
            help="Metres between the points of the outline that are used; less than the"
            " width of the polygons. Empty: chosen for each polygon by its width",
        ),
    ],
)
def polygon_centerlines(
    context: RunContext,
    layer: Vector,
    lines: str,
    extend: bool,
    spacing: float | None,
) -> Vector:
    """Create the line in the middle of long polygons, such as rivers and roads.

    Every place of the line is equally far from the two sides, up to about a tenth of
    the spacing. Each part of a feature gets a line of its own. The field
    ``centerline_length`` has the length in metres.

    With one line, side arms are left out: a cross gets a line through two of its arms,
    and a ring only a line around a part of it. All branches also lead into the corners.
    For polygons that are about as wide as long, one line does not mean much.
    """
    ws = Workspace.of(context)
    source = aligned(ws, context, layer, layer.srid, valid=True, only=ONLY_POLYGONS)
    metric = metric_of(context, source)
    without = 0

    def shapes() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        nonlocal without
        for rows in stream(context, source, metric):
            found = []
            for fid, shape in rows:
                context.check_cancelled()
                parts = [
                    part
                    for kind, paths in read_parts(shape)
                    if kind == "polygon"
                    for part in _middle(paths, lines == "one line", extend, spacing)
                ]
                if not parts:
                    without += 1
                    continue
                text = b"".join(write_part("line", [part]) for part in parts)
                head = struct.pack("<BII", 1, 5, len(parts))
                found.append((fid, head + text, ()))
            yield found

    stored = store_shapes(context, shapes())
    if without:
        context.log(f"{without} polygons are too narrow or small for a line", "warning")
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {} AS geom {} {} FROM {} AS a JOIN {} AS s ON s.id = a.fid"
            " CROSS JOIN LATERAL (SELECT ST_LineMerge(ST_SetSRID(s.shape, {}))"
            " AS geom) AS g"
        ).format(
            transformed(sql.Identifier("g", "geom"), metric, layer.srid),
            attributes,
            added_fields(names, {"centerline_length": "ST_Length(g.geom)"}, {}),
            ws.relation(layer),
            stored,
            sql.Literal(metric),
        ),
        srid=layer.srid,
        name=f"{layer.name} centerlines",
        context=context,
    )


def _middle(
    paths: Paths, one_line: bool, extend: bool, spacing: float | None
) -> list[np.ndarray]:
    """Return the lines in the middle of a polygon."""
    corner = paths[0][0, :2]
    rings = [path[:, :2] - corner for path in paths]
    step = default_spacing(rings) if spacing is None else spacing
    length = sum(float(np.hypot(*np.diff(ring, axis=0).T).sum()) for ring in rings)
    if length / step > _MOST_POINTS:
        raise ToolError(
            f"The outline of a polygon is {length:,.0f} m long, which needs a spacing"
            f" of at least {length / _MOST_POINTS:.3g} m"
        )
    if one_line:
        line = middle_line(rings, step, extend)
        return [line + corner] if len(line) > 1 else []
    places, pairs, _ = middle_edges(rings, step)
    return [
        places[pair] + corner for pair in pairs if (np.ptp(places[pair], 0) > 0).any()
    ]
