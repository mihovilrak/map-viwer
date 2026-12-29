"""Lines as a network of nodes and edges, shared by the tools for routes.

Everything is calculated in a system in metres. The lines are cut where they are
joined; each piece is an edge. An edge knows its line and the part of it that it
covers, so that the shape of a route can be put together at the end. Points become
nodes: the edge next to them is cut there. That is why routes can start and end
anywhere, and why no tool needs special rules for the first and last edge.
"""

from __future__ import annotations

import dataclasses
import struct
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, LiteralString

import numpy as np
from psycopg import sql
from scipy.sparse import csgraph, csr_array
from scipy.spatial import KDTree

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _relations as r
from mapviewer.library._raster import Field, stage
from mapviewer.library._shapes import added_fields, numeric_field, transformed
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port

MAX_VERTICES = 3_000_000
MAX_PAIRS = 10_000_000
MAX_MATRIX = 25_000_000
MAX_WORK = 5_000_000_000
"""Most searches times edges."""
MAX_ROUTE_POINTS = 20_000_000
_BLOCK_CELLS = 8_000_000
_SAME = 1e-3
"""Metres: places on a line that are closer are the same place."""

NETWORK = Port("network", "vector", help="Lines of the network, such as roads")
POINTS = Port("points", "vector", help="Point layer")
ENDS, TOUCHING, CROSSING = "line ends", "touching", "crossing"
DISTANCE, TIME, FIELD = "distance", "time", "field"

CONNECT = Param(
    "connect",
    "choice",
    TOUCHING,
    choices=(ENDS, TOUCHING, CROSSING),
    help='Where lines are joined. "line ends": only where ends meet. "touching": also'
    " where the end of a line lies on another line, or two lines share a corner."
    ' "crossing": also wherever they cross, even if one of them is a bridge',
)
TOLERANCE = Param(
    "tolerance",
    "number",
    0.1,
    minimum=0,
    maximum=1000,
    help="Lines that are closer than this are joined, in metres",
)
STRUCTURE = (CONNECT, TOLERANCE)
"""Settings of tools that only look at how lines are joined."""

DIRECTIONS = (
    Param(
        "direction_field",
        "field",
        None,
        help="Field of the network that marks one-way lines. If empty, all lines can be"
        " used both ways",
    ),
    Param(
        "forward_values",
        "text",
        "yes, true, 1, F, FT, forward",
        help="Values for lines that can only be used in the direction they are drawn;"
        " separated by commas, upper and lower case are the same",
    ),
    Param(
        "backward_values",
        "text",
        "-1, reverse, B, T, TF, backward",
        help="Values for lines that can only be used against their direction. Lines"
        " with any other value can be used both ways",
    ),
)
COSTS = (
    Param(
        "cost",
        "choice",
        DISTANCE,
        choices=(DISTANCE, TIME, FIELD),
        help='What to keep low. "distance": metres. "time": minutes, with the speed in'
        ' the cost field. "field": the number in the cost field, for the whole line',
    ),
    Param(
        "cost_field",
        "field",
        None,
        help="Number field of the network: speed in km/h, or the cost of a line",
    ),
    Param(
        "default_speed",
        "number",
        None,
        minimum=1e-6,
        help='Speed in km/h of lines without one, for "time". If empty, such lines are'
        " closed",
    ),
)
SETTINGS = (*COSTS, *DIRECTIONS, *STRUCTURE)
SNAP = Param(
    "snap_distance",
    "number",
    500,
    minimum=0,
    help="Points farther away from the network are not used, in metres",
)
MAXIMUM_COST = Param(
    "maximum_cost",
    "number",
    None,
    minimum=0,
    help="Ignore routes that cost more: metres, minutes or the unit of the cost field."
    " No limit if empty",
)

Numbers = np.ndarray[Any, np.dtype[np.float64]]
Indexes = np.ndarray[Any, np.dtype[np.int64]]


@dataclasses.dataclass(slots=True, frozen=True)
class Lines:
    """The lines of a layer, one after the other, in metres.

    Attributes:
        fids: Feature of each line.
        first: Number of the first corner of each line; one more entry at the end.
        corners: Coordinates of all corners.
        places: Position of each corner along all lines laid end to end, with a gap
            of a metre between them. A place is thus one number.
        starts: Place of the start of each line.
    """

    fids: Indexes
    first: Indexes
    corners: Numbers
    places: Numbers
    starts: Numbers

    @classmethod
    def of(cls, fids: Sequence[int], shapes: Sequence[Numbers]) -> Lines:
        """Create it from the corners of each line."""
        first = np.concatenate([[0], np.cumsum([len(s) for s in shapes])])
        corners = np.concatenate(shapes)
        steps = np.zeros(len(corners))
        steps[1:] = np.hypot(*np.diff(corners, axis=0).T)
        steps[first[:-1]] = 1
        places = np.cumsum(steps)
        return cls(
            np.array(fids, np.int64),
            first.astype(np.int64),
            corners,
            places,
            places[first[:-1]],
        )

    @property
    def ends(self) -> Numbers:
        """Place of the end of each line."""
        return self.places[self.first[1:] - 1]

    def line_at(self, places: Numbers) -> Indexes:
        """Return the number of the line of each place."""
        return np.searchsorted(self.starts, places + 0.5 * _SAME, "right") - 1

    def points_at(self, places: Numbers) -> Numbers:
        """Return the coordinates of places."""
        lines = self.line_at(places)
        before = np.searchsorted(self.places, places, "right") - 1
        before = np.clip(before, self.first[lines], self.first[lines + 1] - 2)
        low, high = self.places[before], self.places[before + 1]
        share = np.clip((places - low) / np.maximum(high - low, 1e-300), 0, 1)
        # Corners are returned exactly.
        share = np.where(places - low < 1e-6, 0, share)
        share = np.where(high - places < 1e-6, 1, share)[:, None]
        return self.corners[before] * (1 - share) + self.corners[before + 1] * share

    def between(self, start: float, end: float) -> Numbers:
        """Return the corners of a piece of a line."""
        low, high = np.searchsorted(self.places, [start + 1e-6, end - 1e-6])
        ends = self.points_at(np.array([start, end]))
        return np.concatenate([ends[:1], self.corners[low:high], ends[1:]])


@dataclasses.dataclass(slots=True, frozen=True)
class Arcs:
    """The edges as a matrix, to search the cheapest ways.

    Of several edges between the same two nodes only the cheapest is kept; a matrix
    could only hold their sum. Edges back to the same node are never on a cheapest
    way.

    Attributes:
        matrix: Cost from a node (row) to the next (column). Costs of 0 are stored.
        edges: Edge of each stored cost.
        ahead: Whether it is used in the direction it is drawn.
        keys: ``row * nodes + column`` of each stored cost, sorted.
    """

    matrix: csr_array
    edges: Indexes
    ahead: np.ndarray[Any, np.dtype[np.bool_]]
    keys: Indexes

    @property
    def nodes(self) -> int:
        """Number of nodes."""
        return self.matrix.shape[0]

    def find(self, start: Indexes, end: Indexes) -> Indexes:
        """Return the number of the stored cost between two nodes."""
        return np.searchsorted(self.keys, start * self.nodes + end)


@dataclasses.dataclass(slots=True, frozen=True)
class Network:
    """Nodes and edges.

    Attributes:
        layer: Where the lines come from.
        srid: The system in metres.
        lines: The lines.
        low: Place where each edge starts, see :class:`Lines`; sorted.
        high: Place where it ends.
        tails: Node at its start.
        heads: Node at its end.
        forward: Cost from the start to the end; infinite if that is not allowed.
        backward: Cost from the end to the start.
        nodes: Coordinates of the nodes.
        tiny: Places of pieces that are so short that both ends are the same node.
        tiny_nodes: That node.
    """

    layer: Vector
    srid: int
    lines: Lines
    low: Numbers
    high: Numbers
    tails: Indexes
    heads: Indexes
    forward: Numbers
    backward: Numbers
    nodes: Numbers
    tiny: Numbers
    tiny_nodes: Indexes

    @property
    def lengths(self) -> Numbers:
        """Length of each edge in metres."""
        return self.high - self.low

    @property
    def fids(self) -> Indexes:
        """Feature of each edge."""
        return self.lines.fids[self.lines.line_at(self.low)]

    def points_on(self, edges: Indexes, share: Numbers) -> Numbers:
        """Return the coordinates of places on edges, from 0 to 1."""
        return self.lines.points_at(self.low[edges] + self.lengths[edges] * share)

    def shape(self, edge: int, start: float = 0, end: float = 1) -> Numbers:
        """Return the corners of an edge, or of a part of it."""
        low, length = float(self.low[edge]), float(self.high[edge] - self.low[edge])
        return self.lines.between(low + length * start, low + length * end)

    def arcs(self, *, against: bool = False) -> Arcs:
        """Return the edges as a matrix.

        Args:
            against: Turn all directions around, to search from the destination.
        """
        count = len(self.low)
        start = np.concatenate([self.tails, self.heads])
        end = np.concatenate([self.heads, self.tails])
        cost = np.concatenate([self.forward, self.backward])
        edge = np.tile(np.arange(count), 2)
        ahead = np.repeat([True, False], count)
        if against:
            start, end = end, start
        used = np.flatnonzero(np.isfinite(cost) & (start != end))
        used = used[np.lexsort((edge[used], cost[used], end[used], start[used]))]
        size = len(self.nodes)
        keys = start[used] * size + end[used]
        first = np.diff(keys, prepend=-1) != 0
        used, keys = used[first], keys[first]
        rows = np.concatenate(
            [[0], np.cumsum(np.bincount(start[used], minlength=size))]
        )
        matrix = csr_array((cost[used], end[used], rows), shape=(size, size))
        return Arcs(matrix, edge[used], ahead[used], keys)

    def with_nodes_at(self, places: Numbers) -> tuple[Network, Indexes]:
        """Cut edges at places on their lines.

        Returns:
            The new network, and the node at each place. The nodes there were keep
            their numbers.
        """
        edge = np.clip(np.searchsorted(self.low, places, "right") - 1, 0, None)
        node = np.full(len(places), -1, np.int64)
        outside = (places < self.low[edge] - _SAME) | (places > self.high[edge] + _SAME)
        if outside.any():
            nearest = np.searchsorted(self.tiny, places[outside], "right") - 1
            node[outside] = self.tiny_nodes[np.clip(nearest, 0, None)]
        after, before = places - self.low[edge], self.high[edge] - places
        at_tail = ~outside & (after <= _SAME) & (after <= before)
        at_head = ~outside & ~at_tail & (before <= _SAME)
        node[at_tail] = self.tails[edge[at_tail]]
        node[at_head] = self.heads[edge[at_head]]
        inside = np.flatnonzero(node < 0)
        if not inside.size:
            return self, node
        order = inside[np.argsort(places[inside], kind="stable")]
        new = np.diff(places[order], prepend=-np.inf) > _SAME
        cuts = places[order][new]
        numbers = len(self.nodes) + np.arange(len(cuts))
        node[order] = numbers[np.cumsum(new) - 1]

        of = edge[order][new]
        pieces = np.concatenate([np.arange(len(self.low)), of])
        low = np.concatenate([self.low, cuts])
        tails = np.concatenate([self.tails, numbers])
        order = np.argsort(low, kind="stable")
        pieces, low, tails = pieces[order], low[order], tails[order]
        last = np.diff(pieces, append=-1) != 0
        high = np.where(last, self.high[pieces], np.append(low[1:], 0))
        heads = np.where(last, self.heads[pieces], np.append(tails[1:], 0))
        share = (high - low) / self.lengths[pieces]
        cut = dataclasses.replace(
            self,
            low=low,
            high=high,
            tails=tails,
            heads=heads,
            forward=self.forward[pieces] * share,
            backward=self.backward[pieces] * share,
            nodes=np.concatenate([self.nodes, self.lines.points_at(cuts)]),
        )
        return cut, node


# --- reading


def read(
    context: RunContext,
    layer: Vector,
    *,
    connect: str = TOUCHING,
    tolerance: float = 0.1,
    cost: str = DISTANCE,
    cost_field: str | None = None,
    default_speed: float | None = None,
    direction_field: str | None = None,
    forward_values: str = "",
    backward_values: str = "",
) -> tuple[Network, sql.Composable]:
    """Turn a line layer into a network. The settings are those of :data:`SETTINGS`.

    Returns:
        The network, and a table with its segments for :func:`snap`.

    Raises:
        ToolError: If there are no lines, or a cost or setting cannot be used.
    """
    r.require(layer, r.LINES, what="The network")
    ws = Workspace.of(context)
    srid = ws.metric_srid(layer)
    if srid != layer.srid:
        context.log(f"Measuring in EPSG:{srid}")
    if cost == DISTANCE and cost_field is not None:
        raise ToolError('cost_field: is only used if the cost is "time" or "field"')
    if cost == FIELD and cost_field is None:
        raise ToolError('cost_field: a field is needed if the cost is "field"')
    if cost == TIME and cost_field is None and default_speed is None:
        raise ToolError('A speed field or a default speed is needed for "time"')
    if default_speed is not None and cost != TIME:
        raise ToolError('default_speed: is only used if the cost is "time"')
    parts, segments = _read_parts(
        ws, layer, srid, cost, cost_field, default_speed, direction_field
    )
    rows = r.fetch(
        ws,
        sql.SQL(
            "SELECT p.fid, ST_AsBinary(p.geom, 'NDR'), p.value, p.direction, p.whole"
            " FROM {} AS p WHERE p.used ORDER BY p.n"
        ).format(parts),
    )
    _explain(context, ws, parts, cost, len(rows))
    context.progress(0.05)
    lines = Lines.of(
        [row[0] for row in rows],
        [np.frombuffer(row[1], "<f8", offset=9).reshape(-1, 2) for row in rows],
    )
    if not np.isfinite(lines.corners).all():
        raise ToolError("The network has lines outside of its coordinate system")
    joined = _joints(context, ws, segments, lines, connect, max(tolerance, 1e-6))
    ahead, back = _unit_costs(context, rows, cost, default_speed)
    _one_way(
        context, rows, ahead, back, direction_field, forward_values, backward_values
    )
    network = _cut(layer, srid, lines, joined, ahead, back, max(tolerance, 1e-6))
    context.log(f"{len(network.low):,} edges and {len(network.nodes):,} nodes")
    context.progress(0.15)
    return network, segments


def _read_parts(
    ws: Workspace,
    layer: Vector,
    srid: int,
    cost: str,
    cost_field: str | None,
    default_speed: float | None,
    direction_field: str | None,
) -> tuple[sql.Composable, sql.Composable]:
    """Copy the lines to a table with single lines, and one with their segments."""
    value: sql.Composable = sql.SQL("NULL::double precision")
    if cost_field is not None:
        value = numeric_field(ws, layer, "t", cost_field)
    direction: sql.Composable = sql.SQL("NULL::text")
    if direction_field is not None:
        ws.column(layer, direction_field)
        direction = sql.SQL("{}::text").format(identifier("t", direction_field))
    shape: sql.Composable = sql.SQL("ST_Force2D(t.geom)")
    if srid != layer.srid:
        # A straight line in degrees is a curve in metres: ends that lie on a long
        # segment would be metres away from it.
        step = 1000 if layer.srid == WEB_SRID else _degrees(ws, layer.srid)
        shape = sql.SQL("ST_Segmentize({}, {})").format(shape, sql.Literal(step))
    shape = transformed(shape, layer.srid, srid)
    closed = {
        DISTANCE: sql.SQL("false"),
        TIME: sql.SQL("coalesce(value, {}, 0) = 0").format(sql.Literal(default_speed)),
        FIELD: sql.SQL("value IS NULL"),
    }[cost]
    size = r.fetch(
        ws,
        sql.SQL("SELECT coalesce(sum(ST_NPoints(t.geom)), 0) FROM {} AS t").format(
            ws.relation(layer)
        ),
    )[0][0]
    if size > MAX_VERTICES:
        raise ToolError(
            f"The network has {size:,} points; at most {MAX_VERTICES:,} are possible."
            " Select a part of the lines"
        )
    parts = sql.Identifier(ws.schema, ws.new_table())
    segments = sql.Identifier(ws.schema, ws.new_table())
    with ws.connection() as conn:
        conn.execute(
            sql.SQL(
                "CREATE TABLE {} AS SELECT row_number() OVER"
                " (PARTITION BY used ORDER BY fid, path)::integer - 1 AS n, * FROM"
                " (SELECT *, NOT ({}) AND length > 0 AS used,"
                " sum(length) OVER (PARTITION BY fid) AS whole FROM"
                " (SELECT t.fid, d.path, {} AS value, {} AS direction,"
                " ST_RemoveRepeatedPoints(d.geom) AS geom, ST_Length(d.geom) AS length"
                " FROM {} AS t CROSS JOIN LATERAL ST_Dump({}) AS d"
                " WHERE GeometryType(d.geom) = 'LINESTRING'"
                " AND NOT ST_IsEmpty(d.geom)) AS a) AS b"
            ).format(parts, closed, value, direction, ws.relation(layer), shape),
            {},
        )
        conn.execute(
            sql.SQL(
                "CREATE TABLE {} AS SELECT p.n, d.path[1] - 1 AS i,"
                " d.path[1] = ST_NPoints(p.geom) - 1 AS last, d.geom"
                " FROM {} AS p CROSS JOIN LATERAL ST_DumpSegments(p.geom) AS d"
                " WHERE p.used"
            ).format(segments, parts)
        )
        conn.execute(sql.SQL("CREATE INDEX ON {} USING gist (geom)").format(segments))
        conn.execute(sql.SQL("ANALYZE {}").format(segments))
    return parts, segments


def _degrees(ws: Workspace, srid: int) -> float:
    """Return how long segments may be before they are converted to metres."""
    return 0.005 if r.Space.of(ws, srid).degrees else 1000


def _explain(
    context: RunContext, ws: Workspace, parts: sql.Composable, cost: str, used: int
) -> None:
    """Say which lines are not used, and stop if there is a problem."""
    [(empty, closed, negative)] = r.fetch(
        ws,
        sql.SQL(
            "SELECT count(DISTINCT fid) FILTER (WHERE NOT length > 0),"
            " count(DISTINCT fid) FILTER (WHERE length > 0 AND NOT used),"
            " min(fid) FILTER (WHERE value < 0) FROM {} AS p"
        ).format(parts),
    )
    if negative is not None:
        raise ToolError(
            f"Costs and speeds must not be negative, as for line {negative}"
        )
    if empty:
        context.log(f"{empty} lines have no length and are not used", "warning")
    if closed:
        what = "speed, or a speed of 0," if cost == TIME else "cost"
        context.log(f"{closed} lines have no {what} and are closed", "warning")
    if not used:
        raise ToolError("The network has no lines that can be used")


def _unit_costs(
    context: RunContext,
    rows: Sequence[tuple[Any, ...]],
    cost: str,
    default_speed: float | None,
) -> tuple[Numbers, Numbers]:
    """Return the cost of a metre of each line, in both directions."""
    unit = np.ones(len(rows))
    if cost == TIME:
        speed = np.array(
            [row[2] if row[2] is not None else default_speed for row in rows], float
        )
        unit = 0.06 / speed
    elif cost == FIELD:
        unit = np.array([row[2] / row[4] for row in rows], float)
    if not np.isfinite(unit).all():
        raise ToolError("A cost is too large, or a speed too small")
    if cost == TIME:
        context.log("Costs are in minutes")
    return unit, unit.copy()


def _values(text: str) -> set[str]:
    return {_plain(value) for value in text.split(",") if value.strip()}


def _plain(value: str) -> str:
    """Return a value in the form to compare: ``Yes`` as ``yes``, 1.0 as ``1``."""
    value = value.strip().lower()
    try:
        return f"{float(value):g}"
    except ValueError:
        return value


def _one_way(
    context: RunContext,
    rows: Sequence[tuple[Any, ...]],
    ahead: Numbers,
    back: Numbers,
    field: str | None,
    forward_values: str,
    backward_values: str,
) -> None:
    """Close the wrong direction of one-way lines."""
    if field is None:
        return
    forward, backward = _values(forward_values), _values(backward_values)
    if both := forward & backward:
        raise ToolError(
            f'"{min(both)}" is among the values for both directions; use it once'
        )
    known = {
        value: (plain in forward, plain in backward)
        for value in {row[3] for row in rows if row[3] is not None}
        for plain in [_plain(value)]
    }
    marks = np.array([known.get(row[3], (False, False)) for row in rows], bool)
    back[marks[:, 0]] = np.inf
    ahead[marks[:, 1]] = np.inf
    count = int(marks.any(axis=1).sum())
    if count:
        context.log(f"{count:,} lines are one-way")
    else:
        context.log(
            f'No line is one-way: "{field}" has none of the values given', "warning"
        )


# --- joining lines


def _joints(
    context: RunContext,
    ws: Workspace,
    segments: sql.Composable,
    lines: Lines,
    connect: str,
    tolerance: float,
) -> Numbers:
    """Return all places where lines have to be cut."""
    found = [lines.starts, lines.ends]
    if connect != ENDS:
        # Corners are only shared if they are the same, whatever the tolerance.
        near, _ = KDTree(lines.corners).query(
            lines.corners, k=2, distance_upper_bound=_SAME
        )
        found.append(lines.places[np.isfinite(near[:, 1])])
    if connect == TOUCHING:
        ends = sql.SQL(
            "SELECT e.n, e.i + v.at_end::integer, 0, s.n, s.i FROM {s} AS e"
            " CROSS JOIN (VALUES (false), (true)) AS v(at_end) JOIN {s} AS s"
            " ON ST_DWithin(s.geom, CASE WHEN v.at_end THEN ST_EndPoint(e.geom)"
            " ELSE ST_StartPoint(e.geom) END, {d}) WHERE {w}"
            " AND CASE WHEN v.at_end THEN e.last ELSE e.i = 0 END"
            " AND NOT (s.n = e.n AND s.i = e.i)"
        )
        for pairs in _pairs(context, ws, segments, ends, len(lines.fids), tolerance):
            corner = lines.first[pairs[:, 0]] + pairs[:, 1]
            segment = lines.first[pairs[:, 3]] + pairs[:, 4]
            _, place = _project(lines, corner, segment)
            found.append(place)
    elif connect == CROSSING:
        both = sql.SQL(
            "SELECT e.n, e.i, 0, s.n, s.i FROM {s} AS e JOIN {s} AS s"
            " ON ST_DWithin(s.geom, e.geom, {d}) WHERE {w}"
            " AND (e.n, e.i) < (s.n, s.i) AND NOT (e.n = s.n AND s.i = e.i + 1)"
        )
        for pairs in _pairs(context, ws, segments, both, len(lines.fids), tolerance):
            first = lines.first[pairs[:, 0]] + pairs[:, 1]
            second = lines.first[pairs[:, 3]] + pairs[:, 4]
            found += _crossings(lines, first, second, tolerance)
    return np.concatenate(found)


def _pairs(
    context: RunContext,
    ws: Workspace,
    segments: sql.Composable,
    query: sql.SQL,
    count: int,
    tolerance: float,
) -> Iterator[Indexes]:
    """Run a query for pairs of segments, block by block."""
    total = 0
    size = 5000
    for low in range(0, count, size):
        context.progress(0.05 + 0.08 * low / count)
        rows = r.fetch(
            ws,
            sql.SQL("{} LIMIT {}").format(
                query.format(
                    s=segments,
                    d=sql.Literal(tolerance),
                    w=sql.SQL("e.n >= {} AND e.n < {}").format(
                        sql.Literal(low), sql.Literal(low + size)
                    ),
                ),
                sql.Literal(MAX_PAIRS - total + 1),
            ),
        )
        total += len(rows)
        if total > MAX_PAIRS:
            raise ToolError("Too many lines are close together; use a lower tolerance")
        if rows:
            yield np.array(rows, np.int64)


def _project(lines: Lines, corner: Indexes, segment: Indexes) -> tuple[Numbers, Any]:
    """Return the distance of corners to segments, and the nearest place on them."""
    return project(lines, lines.corners[corner], segment)


def project(lines: Lines, points: Numbers, segment: Indexes) -> tuple[Numbers, Any]:
    """Return the distance of points to segments, and the nearest place on them."""
    start = lines.corners[segment]
    along = lines.corners[segment + 1] - start
    share = ((points - start) * along).sum(axis=1) / (along**2).sum(axis=1)
    share = np.clip(share, 0, 1)
    away = np.hypot(*(start + along * share[:, None] - points).T)
    low = lines.places[segment]
    return away, low + share * (lines.places[segment + 1] - low)


def _crossings(
    lines: Lines, first: Indexes, second: Indexes, tolerance: float
) -> list[Numbers]:
    """Return the places where pairs of segments meet."""
    found = []
    for one, other in ((first, second), (second, first)):
        for corner in (one, one + 1):
            away, place = _project(lines, corner, other)
            near = away <= tolerance
            found += [place[near], lines.places[corner[near]]]
    p, q = lines.corners[first], lines.corners[second]
    u, v = lines.corners[first + 1] - p, lines.corners[second + 1] - q
    turn = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = ((q - p)[:, 0] * v[:, 1] - (q - p)[:, 1] * v[:, 0]) / turn
        t = ((q - p)[:, 0] * u[:, 1] - (q - p)[:, 1] * u[:, 0]) / turn
        cross = (s > 0) & (s < 1) & (t > 0) & (t < 1)
    for segment, share in ((first, s), (second, t)):
        low = lines.places[segment[cross]]
        length = lines.places[segment[cross] + 1] - low
        found.append(low + share[cross] * length)
    return found


def _cut(
    layer: Vector,
    srid: int,
    lines: Lines,
    joined: Numbers,
    ahead: Numbers,
    back: Numbers,
    tolerance: float,
) -> Network:
    """Cut the lines, and join the ends of the pieces that are close together."""
    joined = np.sort(joined)
    joined = joined[np.diff(joined, prepend=-np.inf) > 1e-7]
    line = lines.line_at(joined)
    points = lines.points_at(joined)
    node, nodes = _clusters(points, tolerance)
    piece = np.flatnonzero(line[:-1] == line[1:])
    low, high = joined[piece], joined[piece + 1]
    tails, heads = node[piece], node[piece + 1]
    tiny = (tails == heads) & (high - low <= 2 * tolerance)
    if tiny.all():
        raise ToolError("All lines are shorter than the tolerance; use a lower one")
    of = line[piece][~tiny]
    length = (high - low)[~tiny]
    return Network(
        layer=layer,
        srid=srid,
        lines=lines,
        low=low[~tiny],
        high=high[~tiny],
        tails=tails[~tiny],
        heads=heads[~tiny],
        forward=length * ahead[of],
        backward=length * back[of],
        nodes=nodes,
        tiny=low[tiny],
        tiny_nodes=tails[tiny],
    )


def _clusters(points: Numbers, tolerance: float) -> tuple[Indexes, Numbers]:
    """Return the node of each point, and the coordinates of the nodes."""
    places, member = np.unique(points, axis=0, return_inverse=True)
    member = member.reshape(-1)
    tree = KDTree(places)
    reach = tolerance * (1 + 1e-9) + 1e-7
    if tree.count_neighbors(tree, reach) > 2 * MAX_PAIRS:
        raise ToolError("Too many lines are close together; use a lower tolerance")
    pairs = tree.query_pairs(reach, output_type="ndarray")
    size = len(places)
    links = csr_array(
        (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(size, size)
    )
    count, group = csgraph.connected_components(links, directed=False)
    # Numbers in the order of the lines, so that results are easy to follow.
    label = group[member]
    _, first, node = np.unique(label, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    node = order[node.reshape(-1)]
    nodes = np.empty((count, 2))
    nodes[order] = points[first]
    return node.astype(np.int64), nodes


# --- points


@dataclasses.dataclass(slots=True, frozen=True)
class Stops:
    """Points that were put on the network.

    Attributes:
        layer: Where they come from.
        fids: Ids of the points that are used.
        nodes: Node of each point.
        away: Metres from the point to the network.
    """

    layer: Vector
    fids: list[int]
    nodes: Indexes
    away: Numbers

    def pick(self, chosen: Sequence[int]) -> Stops:
        """Return some of the stops, by position."""
        return Stops(
            self.layer,
            [self.fids[i] for i in chosen],
            self.nodes[list(chosen)],
            self.away[list(chosen)],
        )


def snap(
    context: RunContext,
    network: Network,
    segments: sql.Composable,
    layers: Sequence[Vector],
    maximum: float,
) -> tuple[Network, list[Stops]]:
    """Put points on the nearest edge, which is cut there.

    Args:
        context: Context of the run.
        network: The network.
        segments: Second result of :func:`read`.
        layers: Point layers.
        maximum: Largest distance to the network in metres.

    Returns:
        The network with a node for each point, and the points of each layer, by id.

    Raises:
        ToolError: If a layer has no point near the network.
    """
    found = []
    for layer in layers:
        fids, places, away = nearest(
            context, network.lines, segments, layer, network.srid, maximum
        )
        found.append((layer, fids, places, away))
    network, nodes = network.with_nodes_at(np.concatenate([f[2] for f in found]))
    stops, low = [], 0
    for layer, fids, places, away in found:
        stops.append(Stops(layer, fids, nodes[low : low + len(places)], away))
        low += len(places)
    context.progress(0.2)
    return network, stops


def nearest(
    context: RunContext,
    lines: Lines,
    segments: sql.Composable,
    layer: Vector,
    srid: int,
    maximum: float,
) -> tuple[list[int], Numbers, Numbers]:
    """Return ids of points, their place on the network and the distance to it."""
    r.require(layer, r.POINTS, what="The points")
    ws = Workspace.of(context)
    name = r.label(layer, "The point layer")
    rows = r.fetch(
        ws,
        sql.SQL(
            "SELECT t.fid, ST_X(p.g), ST_Y(p.g), s.n, s.i FROM {t} AS t"
            " CROSS JOIN LATERAL (SELECT {g} AS g) AS p"
            " LEFT JOIN LATERAL (SELECT s.n, s.i FROM {s} AS s"
            " WHERE ST_DWithin(s.geom, p.g, {d})"
            " ORDER BY s.geom <-> p.g, s.n, s.i LIMIT 1) AS s ON true ORDER BY t.fid"
        ).format(
            t=ws.relation(layer),
            g=transformed(
                sql.SQL(
                    "ST_Force2D(CASE WHEN ST_Dimension(t.geom) = 0"
                    " AND ST_NumGeometries(t.geom) = 1 THEN ST_GeometryN(t.geom, 1)"
                    " END)"
                ),
                layer.srid,
                srid,
            ),
            s=segments,
            d=sql.Literal(maximum),
        ),
    )
    single = [row for row in rows if row[1] is not None and np.isfinite(row[1])]
    near = [row for row in single if row[3] is not None]
    if len(single) < len(rows):
        context.log(
            f"{name}: {len(rows) - len(single)} features are not used, because they"
            " are not single points",
            "warning",
        )
    if len(near) < len(single):
        far = [str(row[0]) for row in single if row[3] is None]
        context.log(
            f"{name}: {len(far)} points are not used, because they are more than"
            f" {maximum:g} m from the network: {listed(far)}",
            "warning",
        )
    if not near:
        raise ToolError(f"{name} has no points near the network")
    where = np.array([row[3:5] for row in near], np.int64)
    away, places = project(
        lines,
        np.array([row[1:3] for row in near], float),
        lines.first[where[:, 0]] + where[:, 1],
    )
    return [row[0] for row in near], places, away


def listed(values: Sequence[object], most: int = 10) -> str:
    """Return values for a message; only the first ones if there are many."""
    text = ", ".join(map(str, values[:most]))
    return f"{text}..." if len(values) > most else text


# --- searching


def search(
    context: RunContext,
    arcs: Arcs,
    sources: Indexes,
    *,
    limit: float | None = None,
    paths: bool = False,
    part: tuple[float, float] = (0.2, 0.8),
) -> Iterator[tuple[int, Numbers, Indexes | None]]:
    """Find the cheapest ways from nodes to all others, block by block.

    Args:
        context: For the progress; a cancelled run stops between two blocks.
        arcs: The network.
        sources: Nodes to start from.
        limit: Highest cost.
        paths: Also return the previous node on the way.
        part: Progress at the start and at the end.

    Yields:
        Position of the first source of the block, the costs by source and node
        (infinite if there is no way), and the previous nodes.

    Raises:
        ToolError: If it would take too long.
    """
    if len(sources) * max(arcs.matrix.nnz, 1) > MAX_WORK:
        raise ToolError(
            f"{len(sources):,} searches in a network with {arcs.matrix.nnz:,}"
            " connections would take too long; use fewer points or a part of the lines"
        )
    size = max(1, min(256, _BLOCK_CELLS // max(arcs.nodes, 1)))
    for low in range(0, len(sources), size):
        context.progress(part[0] + (part[1] - part[0]) * low / len(sources))
        result = csgraph.dijkstra(
            arcs.matrix,
            indices=sources[low : low + size],
            return_predecessors=paths,
            limit=np.inf if limit is None else limit,
        )
        costs, before = result if paths else (result, None)
        yield low, costs, before
    context.progress(part[1])


def cost_matrix(
    context: RunContext,
    network: Network,
    origins: Indexes,
    destinations: Indexes,
    *,
    limit: float | None = None,
    part: tuple[float, float] = (0.2, 0.8),
) -> Numbers:
    """Return the lowest cost from each origin to each destination, by node.

    Raises:
        ToolError: If there are too many pairs.
    """
    if len(origins) * len(destinations) > MAX_MATRIX:
        raise ToolError(
            f"{len(origins):,} by {len(destinations):,} points give too many pairs; at"
            f" most {MAX_MATRIX:,} are possible"
        )
    against = len(np.unique(destinations)) < len(np.unique(origins))
    starts, ends = (destinations, origins) if against else (origins, destinations)
    nodes, member = np.unique(starts, return_inverse=True)
    costs = np.empty((len(nodes), len(ends)))
    arcs = network.arcs(against=against)
    for low, found, _ in search(context, arcs, nodes, limit=limit, part=part):
        costs[low : low + len(found)] = found[:, ends]
    costs = costs[member.reshape(-1)]
    return costs.T if against else costs


@dataclasses.dataclass(slots=True, frozen=True)
class Route:
    """A way through the network.

    Attributes:
        cost: What it costs.
        edges: Its edges in order.
        ahead: Whether each is used in the direction it is drawn.
    """

    cost: float
    edges: Indexes
    ahead: np.ndarray[Any, np.dtype[np.bool_]]

    def length(self, network: Network) -> float:
        """Return the metres."""
        return float(network.lengths[self.edges].sum())

    def shape(self, network: Network) -> str | None:
        """Return the line; ``None`` if start and end are the same place."""
        if not len(self.edges):
            return None
        pieces = []
        for edge, ahead in zip(self.edges.tolist(), self.ahead.tolist(), strict=True):
            piece = network.shape(edge)
            pieces.append(piece if ahead else piece[::-1])
        points = np.concatenate(pieces)
        moved = (np.diff(points, axis=0) != 0).any(axis=1)
        return wkb([points[np.concatenate([[True], moved])]])


def find_routes(
    context: RunContext,
    network: Network,
    starts: Indexes,
    ends: Indexes,
    *,
    limit: float | None = None,
    part: tuple[float, float] = (0.2, 0.8),
) -> list[Route | None]:
    """Return the cheapest route for pairs of nodes; ``None`` if there is none."""
    against = len(np.unique(ends)) < len(np.unique(starts))
    if against:
        starts, ends = ends, starts
    arcs = network.arcs(against=against)
    nodes, member = np.unique(starts, return_inverse=True)
    order = np.argsort(member.reshape(-1), kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(member.reshape(-1)[order])) + 1)
    routes: list[Route | None] = [None] * len(starts)
    total = 0
    for low, costs, before in search(
        context, arcs, nodes, limit=limit, paths=True, part=part
    ):
        for row, group in enumerate(groups[low : low + len(costs)]):
            for pair in group.tolist():
                end = int(ends[pair])
                if not np.isfinite(costs[row, end]):
                    continue
                way = follow(before[row], end)  # type: ignore[index]
                route = along(arcs, way, float(costs[row, end]), against=against)
                routes[pair] = route
                total += len(route.edges)
                if total > MAX_ROUTE_POINTS:
                    raise ToolError(
                        "The routes are too long together; use fewer points"
                    )
    return routes


def follow(before: Indexes, end: int) -> list[int]:
    """Return the nodes from the start of a search to a node."""
    way = [end]
    node = int(before[end])
    while node >= 0:
        way.append(node)
        node = int(before[node])
    return way[::-1]


def along(
    arcs: Arcs, way: Sequence[int], cost: float, *, against: bool = False
) -> Route:
    """Return the route along nodes; turned around if the search was as well."""
    nodes = np.array(way, np.int64)
    found = arcs.find(nodes[:-1], nodes[1:])
    if against:
        found = found[::-1]
    return Route(cost, arcs.edges[found], arcs.ahead[found])


# --- results


def wkb(lines: Iterable[Numbers]) -> str | None:
    """Return lines as well-known binary in hexadecimal digits."""
    parts = [
        struct.pack("<BII", 1, 2, len(line)) + line.astype("<f8").tobytes()
        for line in lines
    ]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0].hex()
    return (struct.pack("<BII", 1, 5, len(parts)) + b"".join(parts)).hex()


def point_wkb(x: float, y: float) -> str:
    """Return a point as well-known binary in hexadecimal digits."""
    return struct.pack("<BIdd", 1, 1, x, y).hex()


def store(
    context: RunContext,
    network: Network,
    fields: Sequence[Field],
    rows: Iterable[Sequence[Any]],
    *,
    name: str,
    source: Vector | None = None,
    shape: LiteralString = "{}",
) -> Vector:
    """Store shapes in the system of the network's layer.

    Args:
        context: Context of the run.
        network: Gives the coordinate systems.
        fields: Fields of the result.
        rows: The shape from :func:`wkb` or ``None``, the id of a feature of
            ``source`` or ``None``, and a value for each field.
        name: Name for the user.
        source: Layer to copy attributes from.
        shape: SQL to change the shape, with ``{}`` in its place.
    """
    ws = Workspace.of(context)
    table, _ = stage(
        ws,
        ["bigint", "geometry", "integer", *(kind for _, kind in fields)],
        ((number, *row) for number, row in enumerate(rows, 1)),
    )
    context.progress(0.95)
    attributes: sql.Composable = sql.SQL("")
    names: list[str] = []
    joined: sql.Composable = sql.SQL("")
    if source is not None:
        attributes, names = ws.attributes(source, "t")
        joined = sql.SQL("LEFT JOIN {} AS t ON t.fid = s.c2").format(
            ws.relation(source)
        )
    columns: dict[str, LiteralString] = {
        field: "{" + field + "}" for field, _ in fields
    }
    values = {
        field: sql.Identifier("s", f"c{number}")
        for number, (field, _) in enumerate(fields, 3)
    }
    geometry = sql.SQL("ST_SetSRID(s.c1, {})").format(sql.Literal(network.srid))
    return ws.create_vector(
        sql.SQL(
            "SELECT s.c0::integer AS fid, {} AS geom {} {} FROM {} AS s {}"
            " ORDER BY s.c0"
        ).format(
            transformed(
                sql.SQL(shape).format(geometry), network.srid, network.layer.srid
            ),
            attributes,
            added_fields(names, columns, values),
            table,
            joined,
        ),
        srid=network.layer.srid,
        name=name,
        context=context,
        keep_empty=True,
    )


def edge_rows(
    network: Network, edges: Iterable[int], *values: Sequence[Any]
) -> Iterator[tuple[Any, ...]]:
    """Return rows for :func:`store`: the shape and line of edges, and values."""
    fids = network.fids
    for edge in edges:
        yield (
            wkb([network.shape(edge)]),
            int(fids[edge]),
            *(column[edge] for column in values),
        )
