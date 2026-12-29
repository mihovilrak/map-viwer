"""Network analysis: how a network hangs together, and what flows through it."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.sparse import csgraph, csr_array
from scipy.sparse.linalg import spsolve_triangular

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library import _network as net
from mapviewer.library import _relations as r
from mapviewer.library._network import Indexes, Numbers
from mapviewer.library._raster import Field, add_fields
from mapviewer.library._shapes import numeric_field
from mapviewer.library.network_routes import ORDER, ordered
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RESULT = Port("result", "vector")
LINE_ID: Field = ("line_id", "integer")


@dataclasses.dataclass(slots=True, frozen=True)
class Nodes:
    """The nodes that edges end at, numbered from 0.

    Attributes:
        tails: Number of the node at the start of each edge.
        heads: Number of the node at its end.
        places: Coordinates of the nodes.
    """

    tails: Indexes
    heads: Indexes
    places: Numbers

    @classmethod
    def of(cls, graph: net.Network) -> Nodes:
        """Leave out nodes without edges; they come from very short lines."""
        used, number = np.unique(
            np.concatenate([graph.tails, graph.heads]), return_inverse=True
        )
        tails, heads = np.split(number.reshape(-1), 2)
        return cls(tails, heads, graph.nodes[used])

    @property
    def count(self) -> int:
        """Number of nodes."""
        return len(self.places)

    def degree(self) -> Indexes:
        """Return how many ends of edges are at each node."""
        ends = np.concatenate([self.tails, self.heads])
        return np.bincount(ends, minlength=self.count)

    def links(self) -> csr_array:
        """Return which nodes are linked, in either direction, as a matrix."""
        return csr_array(
            (np.ones(len(self.tails)), (self.tails, self.heads)),
            shape=(self.count, self.count),
        )

    def components(self) -> tuple[int, Indexes]:
        """Return the number of separate parts, and the part of each node."""
        return csgraph.connected_components(self.links(), directed=False)

    def rows(self, *values: Sequence[Any]) -> list[tuple[Any, ...]]:
        """Return a row for each node for :func:`_network.store`."""
        return [
            (net.point_wkb(x, y), None, number, *more)
            for number, ((x, y), *more) in enumerate(
                zip(self.places.tolist(), *values, strict=True), 1
            )
        ]


def _name(layer: Vector, what: str) -> str:
    return f"{r.label(layer, 'Network')} {what}"


def _no_closed(cost: Numbers) -> list[float | None]:
    """Return costs, with ``None`` for directions that are not allowed."""
    return [value if np.isfinite(value) else None for value in cost.tolist()]


@tools.tool(
    "build_network",
    "Build network",
    inputs=[net.NETWORK],
    outputs=[Port("edges", "vector"), Port("nodes", "vector")],
    params=net.SETTINGS,
)
def build_network(
    context: RunContext, network: Vector, **settings: Any
) -> dict[str, Vector]:
    """Cut lines where they are joined, and number the nodes and edges.

    Use it to check a network before looking for routes: ends that should meet but do
    not are nodes with one line. The edges keep the attributes of their line and get
    its id, the numbers of the nodes at the start and end, the length in metres, and
    the costs in the direction of the line and against it; a cost is empty if that
    direction is not allowed. The nodes have the same numbers, and how many ends of
    lines they join.
    """
    graph, _ = net.read(context, network, **settings)
    nodes = Nodes.of(graph)
    edges = net.store(
        context,
        graph,
        [
            LINE_ID,
            ("from_node", "integer"),
            ("to_node", "integer"),
            ("length", "double precision"),
            ("cost", "double precision"),
            ("reverse_cost", "double precision"),
        ],
        net.edge_rows(
            graph,
            range(len(graph.low)),
            graph.fids.tolist(),
            (nodes.tails + 1).tolist(),
            (nodes.heads + 1).tolist(),
            graph.lengths.tolist(),
            _no_closed(graph.forward),
            _no_closed(graph.backward),
        ),
        name=_name(network, "edges"),
        source=network,
    )
    points = net.store(
        context,
        graph,
        [("node", "integer"), ("degree", "integer")],
        nodes.rows(nodes.degree().tolist()),
        name=_name(network, "nodes"),
    )
    return {"edges": edges, "nodes": points}


@tools.tool(
    "network_components",
    "Network components",
    inputs=[net.NETWORK],
    outputs=[RESULT],
    params=net.STRUCTURE,
)
def network_components(context: RunContext, network: Vector, **settings: Any) -> Vector:
    """Find the parts of a network that are not connected with each other.

    Each line gets the number of its part, and the number of lines and the length in
    metres of that part. Part 1 is the longest one; small parts often are mistakes,
    where lines do not quite meet. One-way lines are not looked at. If the parts of a
    line with several parts are not connected, it gets the lowest number.
    """
    graph, _ = net.read(context, network, **settings)
    nodes = Nodes.of(graph)
    count, part = nodes.components()
    of = part[nodes.tails]
    length = np.bincount(of, weights=graph.lengths, minlength=count)
    rank = np.empty(count, np.int64)
    rank[np.argsort(-length, kind="stable")] = np.arange(count)
    pairs = np.unique(np.column_stack([graph.fids, rank[of]]), axis=0)
    lines = np.bincount(pairs[:, 1], minlength=count)
    length = np.bincount(rank[of], weights=graph.lengths, minlength=count)
    first = np.diff(pairs[:, 0], prepend=-1) != 0
    if several := len(np.unique(pairs[~first, 0])):
        context.log(f"{several} lines have parts that are not connected", "warning")
    context.log(f"The network has {count:,} parts that are not connected")
    return add_fields(
        Workspace.of(context),
        context,
        network,
        [
            ("component", "integer"),
            ("component_lines", "integer"),
            ("component_length", "double precision"),
        ],
        (
            (fid, number + 1, int(lines[number]), float(length[number]))
            for fid, number in pairs[first].tolist()
        ),
        name=_name(network, "components"),
    )


@tools.tool(
    "node_degree",
    "Node degree",
    inputs=[net.NETWORK],
    outputs=[RESULT],
    params=net.STRUCTURE,
)
def node_degree(context: RunContext, network: Vector, **settings: Any) -> Vector:
    """Create a point at each node of a network, with the number of lines there.

    The field "kind" is "end" for one line, "passage" for two and "junction" for more.
    A line that starts and ends at the same node counts twice.
    """
    graph, _ = net.read(context, network, **settings)
    nodes = Nodes.of(graph)
    degree = nodes.degree()
    kinds = np.array(["end", "passage", "junction"])[np.minimum(degree, 3) - 1]
    return net.store(
        context,
        graph,
        [("node", "integer"), ("degree", "integer"), ("kind", "text")],
        nodes.rows(degree.tolist(), kinds.tolist()),
        name=_name(network, "nodes"),
    )


# --- directions


def _spread(matrix: csr_array, starts: Indexes) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """Return the nodes that can be reached from any of the starts."""
    size = matrix.shape[0]
    reached = np.zeros(size + 1, bool)
    # One more node, with a way to every start.
    rows = np.concatenate([matrix.indptr, [matrix.nnz + len(starts)]])
    columns = np.concatenate([matrix.indices, starts])
    wide = csr_array((np.ones(len(columns)), columns, rows), shape=(size + 1, size + 1))
    order = csgraph.breadth_first_order(wide, size, return_predecessors=False)
    reached[order] = True
    return reached[:-1]


@tools.tool(
    "one_way_dead_ends",
    "One-way dead ends",
    inputs=[net.NETWORK],
    outputs=[RESULT],
    params=[*net.DIRECTIONS, *net.STRUCTURE],
)
def one_way_dead_ends(
    context: RunContext, network: Vector, direction_field: str | None, **settings: Any
) -> Vector:
    """Find lines that one-way streets cut off: nobody can get there, or get away.

    In each connected part of the network, the largest group of nodes that can all
    reach each other is taken as its core. The result has the lines, or pieces of
    them, with a "problem": "cannot be left" if there is no way back to the core,
    "cannot be reached" if there is no way from the core, or "neither". Often the
    direction of a line is wrong. The result is empty if there is no problem.
    """
    if direction_field is None:
        raise ToolError("direction_field: a field is needed")
    graph, _ = net.read(context, network, direction_field=direction_field, **settings)
    arcs = graph.arcs()
    count, group = csgraph.connected_components(
        arcs.matrix, directed=True, connection="strong"
    )
    _, part = csgraph.connected_components(arcs.matrix, directed=False)
    size = np.bincount(group, minlength=count)
    of = np.empty(count, np.int64)
    of[group] = part
    # The largest group of each part.
    order = np.lexsort((np.arange(count), -size, of))
    core = order[np.diff(of[order], prepend=-1) != 0]
    starts = np.flatnonzero(np.isin(group, core))
    there = _spread(arcs.matrix, starts)
    back = _spread(graph.arcs(against=True).matrix, starts)
    ahead, behind = np.isfinite(graph.forward), np.isfinite(graph.backward)
    reached = (ahead & there[graph.tails]) | (behind & there[graph.heads])
    left = (ahead & back[graph.heads]) | (behind & back[graph.tails])
    problem = np.where(
        reached, "cannot be left", np.where(left, "cannot be reached", "neither")
    )
    edges = np.flatnonzero(~(reached & left))
    context.log(f"{len(edges)} lines or pieces of lines have a problem")
    return net.store(
        context,
        graph,
        [LINE_ID, ("problem", "text"), ("length", "double precision")],
        net.edge_rows(
            graph,
            edges.tolist(),
            graph.fids.tolist(),
            problem.tolist(),
            graph.lengths.tolist(),
        ),
        name=_name(network, "one-way dead ends"),
        source=network,
    )


FLOW = (
    Param(
        "direction_field",
        "field",
        None,
        help="Field of the network that marks lines drawn against the flow. If empty,"
        " all lines are drawn in the direction of the flow",
    ),
    Param(
        "backward_values",
        "text",
        "-1, reverse, B, T, TF, backward",
        help="Values for lines that are drawn against the flow, separated by commas",
    ),
)


def _trace(
    context: RunContext,
    network: Vector,
    points: Vector,
    snap_distance: float,
    settings: dict[str, Any],
    *,
    up: bool,
) -> Vector:
    """Return all edges from which, or to which, something flows."""
    graph, segments = net.read(context, network, **settings)
    graph, [stops] = net.snap(context, graph, segments, [points], snap_distance)
    # Lines that are not marked could be used both ways.
    graph = dataclasses.replace(
        graph,
        backward=np.where(np.isfinite(graph.forward), np.inf, graph.backward),
    )
    first = np.isfinite(graph.forward) != up
    entry = np.where(first, graph.tails, graph.heads)
    found, _, source = csgraph.dijkstra(
        graph.arcs(against=up).matrix,
        indices=stops.nodes,
        min_only=True,
        return_predecessors=True,
    )
    fids = dict(zip(stops.nodes.tolist()[::-1], stops.fids[::-1], strict=True))
    point = [fids.get(node) for node in source[entry].tolist()]
    edges = np.flatnonzero(np.isfinite(found[entry]))
    if not edges.size:
        context.log("Nothing flows there from the points", "warning")
    return net.store(
        context,
        graph,
        [
            LINE_ID,
            ("point", "integer"),
            ("distance", "double precision"),
            ("length", "double precision"),
        ],
        net.edge_rows(
            graph,
            edges.tolist(),
            graph.fids.tolist(),
            point,
            found[entry].tolist(),
            graph.lengths.tolist(),
        ),
        name=_name(network, "upstream" if up else "downstream"),
        source=network,
    )


@tools.tool(
    "upstream_trace",
    "Upstream trace",
    inputs=[net.NETWORK, Port("points", "vector", help="Points to start from")],
    outputs=[RESULT],
    params=[*FLOW, *net.STRUCTURE, net.SNAP],
)
def upstream_trace(
    context: RunContext,
    network: Vector,
    points: Vector,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find all lines from which something flows to a point, such as water in pipes.

    Things flow in the direction in which the lines are drawn. The lines are cut at the
    points. Each piece gets the id of its line, the id of the nearest point that it
    flows to, the distance to that point, and its length, both in metres. A piece is
    in the result once, even if it flows to several points.
    """
    return _trace(context, network, points, snap_distance, settings, up=True)


@tools.tool(
    "downstream_trace",
    "Downstream trace",
    inputs=[net.NETWORK, Port("points", "vector", help="Points to start from")],
    outputs=[RESULT],
    params=[*FLOW, *net.STRUCTURE, net.SNAP],
)
def downstream_trace(
    context: RunContext,
    network: Vector,
    points: Vector,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find all lines to which something flows from a point, such as water in pipes.

    Things flow in the direction in which the lines are drawn. The lines are cut at the
    points. Each piece gets the id of its line, the id of the nearest point that it
    comes from, the distance from that point, and its length, both in metres. A piece
    is in the result once, even if it can be reached from several points.
    """
    return _trace(context, network, points, snap_distance, settings, up=False)


# --- flow


def _line_numbers(context: RunContext, graph: net.Network, field: str) -> Numbers:
    """Return the number in a field of the line of each edge; 0 if there is none."""
    ws = Workspace.of(context)
    found = dict(
        r.fetch(
            ws,
            net.sql.SQL("SELECT t.fid, {} FROM {} AS t").format(
                numeric_field(ws, graph.layer, "t", field), ws.relation(graph.layer)
            ),
        )
    )
    used = set(graph.fids.tolist())
    if low := [f for f in used if found[f] is not None and found[f] < 0]:
        raise ToolError(f"{field}: must not be negative, as for line {min(low)}")
    if empty := sum(found[fid] is None for fid in used):
        context.log(f"{empty} lines have no capacity and are closed", "warning")
    return np.array([found[fid] or 0 for fid in graph.fids.tolist()], float)


_LARGEST = 2**31 - 1


@tools.tool(
    "maximum_flow",
    "Maximum flow",
    inputs=[net.NETWORK, Port("points", "vector", help="Source and destination")],
    outputs=[RESULT],
    params=[
        Param(
            "capacity_field",
            "field",
            help="Number field of the network: how much a line can take, such as"
            " vehicles in an hour",
        ),
        ORDER,
        *net.DIRECTIONS,
        *net.STRUCTURE,
        net.SNAP,
    ],
)
def maximum_flow(
    context: RunContext,
    network: Vector,
    points: Vector,
    capacity_field: str,
    order_field: str | None,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find how much can flow through a network from one point to another at once.

    The largest flow is written to the log. The result has the network, cut at its
    nodes, with the capacity and the flow of each piece; pieces are drawn in the
    direction of the flow. Often there are several ways to reach the same total, and
    this is one of them. "bottleneck" marks the pieces that limit it: their capacities
    together are the largest flow, so only a larger capacity there can increase it.
    A line without a direction can take its capacity either way.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [stops] = net.snap(context, graph, segments, [points], snap_distance)
    stops = ordered(context, stops, order_field, 2)
    if len(stops.fids) > 2:
        raise ToolError(
            f"There are {len(stops.fids)} points; select only the source and the"
            " destination"
        )
    start, end = stops.nodes.tolist()
    if start == end:
        raise ToolError("Both points are at the same place on the network")
    capacity = _line_numbers(context, graph, capacity_field)
    flow, bottleneck = _flows(graph, capacity, start, end)
    total = float(flow[graph.tails == start].sum() - flow[graph.heads == start].sum())
    if total <= 0:
        raise ToolError("Nothing can flow to the destination")
    context.log(f"The largest flow is {total:.9g}")

    def rows() -> Any:
        for edge, fid in enumerate(graph.fids.tolist()):
            shape = graph.shape(edge)
            yield (
                net.wkb([shape[::-1] if flow[edge] < 0 else shape]),
                fid,
                fid,
                float(capacity[edge]),
                abs(float(flow[edge])),
                bool(bottleneck[edge]),
            )

    return net.store(
        context,
        graph,
        [
            LINE_ID,
            ("capacity", "double precision"),
            ("flow", "double precision"),
            ("bottleneck", "boolean"),
        ],
        rows(),
        name=_name(network, "flow"),
        source=network,
    )


def _flows(
    graph: net.Network, capacity: Numbers, start: int, end: int
) -> tuple[Numbers, Any]:
    """Return the flow of each edge, negative against its direction, and the cut."""
    count, size = len(capacity), len(graph.nodes)
    tails = np.concatenate([graph.tails, graph.heads])
    heads = np.concatenate([graph.heads, graph.tails])
    room = np.concatenate(
        [
            np.where(np.isfinite(graph.forward), capacity, 0),
            np.where(np.isfinite(graph.backward), capacity, 0),
        ]
    )
    room[tails == heads] = 0
    # More than what leaves the start can never flow. SciPy only takes whole numbers;
    # a power of ten keeps decimals as they were written.
    most = float(room[tails == start].sum())
    if most <= 0:
        return np.zeros(count), np.zeros(count, bool)
    scale = 10.0 ** np.floor(np.log10(_LARGEST / most))
    whole = np.floor(np.minimum(room, most) * scale + 1e-6).astype(np.int64)
    used = np.flatnonzero(whole)
    keys, pair = np.unique(tails[used] * size + heads[used], return_inverse=True)
    pair = pair.reshape(-1)
    joined = np.bincount(pair, weights=whole[used], minlength=len(keys))
    rows, columns = np.divmod(keys, size)
    limits = np.minimum(joined, _LARGEST).astype(np.int32)
    matrix = csr_array((limits, (rows, columns)), shape=(size, size), dtype=np.int32)
    result = csgraph.maximum_flow(matrix, start, end)
    spread = csr_array(result.flow)
    flows = np.asarray(spread[rows, columns]).reshape(-1).astype(np.int64)
    # Several edges between the same nodes: fill one after the other.
    share = np.zeros(2 * count)
    order = np.argsort(pair, kind="stable")
    before = np.cumsum(whole[used][order]) - whole[used][order]
    first = np.concatenate([[True], np.diff(pair[order]) != 0])
    before -= np.maximum.accumulate(np.where(first, before, 0))
    left = np.maximum(flows, 0)[pair[order]] - before
    share[used[order]] = np.clip(left, 0, whole[used][order]) / scale
    # What can still be reached if all flows stay as they are.
    rest = csr_array(matrix.astype(np.int64) - spread.astype(np.int64))
    rest.eliminate_zeros()
    reached = _spread(rest, np.array([start]))
    cut = (reached[tails] & ~reached[heads] & (room > 0)).reshape(2, count).any(axis=0)
    return share[:count] - share[count:], cut


@tools.tool(
    "minimum_spanning_network",
    "Minimum spanning network",
    inputs=[net.NETWORK],
    outputs=[RESULT],
    params=[*net.COSTS, *net.STRUCTURE],
)
def minimum_spanning_network(
    context: RunContext, network: Vector, **settings: Any
) -> Vector:
    """Choose the lines with the lowest total cost that still join all nodes.

    For example, the shortest pipes along streets that reach every crossing. The
    result has no way around in circles. Parts of the network that are not connected
    stay separate. The pieces keep the attributes of their line, and get its id, the
    length in metres and the cost.
    """
    graph, _ = net.read(context, network, **settings)
    arcs = graph.arcs()
    # Only the order of the costs matters. With numbers from 1, free lines are not
    # mistaken for missing ones.
    order = np.empty(arcs.matrix.nnz)
    order[np.lexsort((arcs.edges, arcs.matrix.data))] = np.arange(1, len(order) + 1)
    places = csr_array(
        (order, arcs.matrix.indices, arcs.matrix.indptr), shape=arcs.matrix.shape
    )
    tree = csgraph.minimum_spanning_tree(places)
    number = np.empty(len(order) + 1, np.int64)
    number[order.astype(np.int64)] = arcs.edges
    edges = np.sort(number[np.rint(tree.data).astype(np.int64)])
    context.log(
        f"{len(edges):,} of {len(graph.low):,} edges, with a total cost of"
        f" {graph.forward[edges].sum():.6g}"
    )
    return net.store(
        context,
        graph,
        [LINE_ID, ("length", "double precision"), ("cost", "double precision")],
        net.edge_rows(
            graph,
            edges.tolist(),
            graph.fids.tolist(),
            graph.lengths.tolist(),
            graph.forward.tolist(),
        ),
        name=_name(network, "spanning network"),
        source=network,
    )


# --- importance


@tools.tool(
    "critical_links",
    "Critical links",
    inputs=[net.NETWORK],
    outputs=[RESULT],
    params=[
        Param(
            "minimum_length",
            "number",
            0,
            minimum=0,
            help="Leave out links that cut off fewer metres of lines than this; above 0"
            " leaves out dead ends",
        ),
        *net.STRUCTURE,
    ],
)
def critical_links(
    context: RunContext, network: Vector, minimum_length: float, **settings: Any
) -> Vector:
    """Find lines without a way around: if one is closed, the network falls apart.

    The pieces keep the attributes of their line. "cut_off_length" is the length in
    metres of the lines on the smaller side, which would lose their connection, and
    "cut_off_nodes" the number of nodes there. One-way lines are not looked at. The
    result is empty if there is a way around everywhere.
    """
    graph, _ = net.read(context, network, **settings)
    nodes = Nodes.of(graph)
    edges, lengths, counts = _bridges(context, nodes, graph.lengths)
    keep = lengths >= minimum_length
    edges, lengths, counts = edges[keep], lengths[keep], counts[keep]
    context.log(f"{len(edges):,} critical links")
    fids = graph.fids.tolist()
    return net.store(
        context,
        graph,
        [
            LINE_ID,
            ("length", "double precision"),
            ("cut_off_length", "double precision"),
            ("cut_off_nodes", "integer"),
        ],
        (
            (
                net.wkb([graph.shape(edge)]),
                fids[edge],
                fids[edge],
                float(graph.lengths[edge]),
                length,
                count,
            )
            for edge, length, count in zip(
                edges.tolist(), lengths.tolist(), counts.tolist(), strict=True
            )
        ),
        name=_name(network, "critical links"),
        source=network,
    )


def _bridges(
    context: RunContext, nodes: Nodes, length: Numbers
) -> tuple[Indexes, Numbers, Indexes]:
    """Return edges without a way around, with length and nodes of the smaller side.

    Takes any tree through the network (Tarjan 1974). An edge of the tree has a way
    around if another edge leaves the branch below it. The nodes are numbered so that
    each branch has a row of numbers.
    """
    count = nodes.count
    parts, part = nodes.components()
    _, first = np.unique(part, return_index=True)
    # One more node joins the parts, so that there is one tree.
    links = csr_array(
        (
            np.ones(len(nodes.tails) + parts),
            (
                np.concatenate([nodes.tails, np.full(parts, count)]),
                np.concatenate([nodes.heads, first]),
            ),
        ),
        shape=(count + 1, count + 1),
    )
    order, before = csgraph.breadth_first_order(links, count, directed=False)
    context.progress(0.4)
    keys = np.sort([nodes.tails, nodes.heads], axis=0)
    keys = keys[0] * (count + 1) + keys[1]
    sorting = np.argsort(keys, kind="stable")
    children = order[1:]
    above = before[children].astype(np.int64)
    pair = np.minimum(children, above) * (count + 1) + np.maximum(children, above)
    real = above != count
    tree = sorting[np.searchsorted(keys[sorting], pair[real])]
    others = np.ones(len(keys), bool)
    others[tree] = False

    half = np.zeros(count + 1)
    np.add.at(half, nodes.tails, length / 2)
    np.add.at(half, nodes.heads, length / 2)
    size, weight = [1] * (count + 1), half.tolist()
    ways = list(zip(children.tolist(), above.tolist(), strict=True))
    for child, parent in reversed(ways):
        size[parent] += size[child]
        weight[parent] += weight[child]
    number, following = [0] * (count + 1), [1] * (count + 1)
    for child, parent in ways:
        number[child] = following[parent]
        following[parent] += size[child]
        following[child] = number[child] + 1
    context.progress(0.6)
    numbers = np.array(number)
    lowest, highest = numbers.copy(), numbers.copy()
    for a, b in ((nodes.tails, nodes.heads), (nodes.heads, nodes.tails)):
        np.minimum.at(lowest, a[others], numbers[b[others]])
        np.maximum.at(highest, a[others], numbers[b[others]])
    low, high = lowest.tolist(), highest.tolist()
    for child, parent in reversed(ways):
        low[parent] = min(low[parent], low[child])
        high[parent] = max(high[parent], high[child])
    context.progress(0.8)
    sizes, weights = np.array(size), np.array(weight)
    own = children[real]
    closed = (np.array(low)[own] >= numbers[own]) & (
        np.array(high)[own] < numbers[own] + sizes[own]
    )
    edges, below = tree[closed], own[closed]
    whole = np.bincount(part[nodes.tails], weights=length, minlength=parts)
    amount = np.bincount(part, minlength=parts)
    one = weights[below] - length[edges] / 2
    other = whole[part[below]] - length[edges] - one
    smaller = np.where(one <= other, sizes[below], amount[part[below]] - sizes[below])
    order = np.argsort(edges)
    lost = np.maximum(np.minimum(one, other), 0)
    lost[lost < 1e-6] = 0
    return edges[order], lost[order], smaller[order]


SAMPLE = Param(
    "sample",
    "integer",
    1000,
    minimum=1,
    maximum=1_000_000,
    help="If the network has more nodes than this, routes only start at this many nodes"
    " chosen at random, and the numbers are estimates",
)
SEED = Param(
    "seed",
    "integer",
    None,
    minimum=0,
    help="Number to get the same random choice again",
)


@tools.tool(
    "betweenness_centrality",
    "Betweenness centrality",
    inputs=[net.NETWORK],
    outputs=[RESULT],
    params=[*net.SETTINGS, SAMPLE, SEED],
)
def betweenness_centrality(
    context: RunContext, network: Vector, sample: int, seed: int | None, **settings: Any
) -> Vector:
    """Find the lines that most of the cheapest routes use.

    All cheapest routes from each node to each other one are counted, both there and
    back. If several routes between two nodes cost the same, each counts as a part.
    "routes" is the number of routes over a piece of a line, and "share" the same as a
    part of all pairs of nodes, from 0 to 1. The pieces keep the attributes of their
    line. All costs must be above 0.
    """
    graph, _ = net.read(context, network, **settings)
    arcs = graph.arcs()
    if arcs.matrix.nnz and arcs.matrix.data.min() <= 0:
        raise ToolError("This tool needs costs above 0")
    nodes = np.unique(np.concatenate([graph.tails, graph.heads]))
    starts = nodes
    if sample < len(nodes):
        random = np.random.default_rng(r.random_seed(context, seed))
        starts = np.sort(random.choice(nodes, sample, replace=False))
        context.log(f"Routes from {sample:,} of {len(nodes):,} nodes were counted")
    used = np.zeros(arcs.matrix.nnz)
    rows = np.repeat(np.arange(arcs.nodes), np.diff(arcs.matrix.indptr))
    for low, costs, _ in net.search(context, arcs, starts, part=(0.2, 0.9)):
        for start, cost in zip(starts[low:].tolist(), costs, strict=False):
            context.check_cancelled()
            used += _uses(arcs, rows, start, cost)
    if not np.isfinite(used).all():
        raise ToolError("There are too many routes with the same cost")
    routes = np.bincount(arcs.edges, weights=used, minlength=len(graph.low))
    routes = routes * (len(nodes) / len(starts))
    share = routes / max(len(nodes) * (len(nodes) - 1), 1)
    return net.store(
        context,
        graph,
        [
            LINE_ID,
            ("length", "double precision"),
            ("routes", "double precision"),
            ("share", "double precision"),
        ],
        net.edge_rows(
            graph,
            range(len(graph.low)),
            graph.fids.tolist(),
            graph.lengths.tolist(),
            routes.tolist(),
            share.tolist(),
        ),
        name=_name(network, "betweenness"),
        source=network,
    )


def _uses(arcs: net.Arcs, rows: Indexes, start: int, cost: Numbers) -> Numbers:
    """Return how many cheapest routes from a node use each arc (Brandes 2001).

    The arcs on cheapest routes always lead to a node with a higher cost. If the nodes
    are sorted by it, the sums along all routes are a system of equations with a
    triangular matrix.
    """
    columns, prices = arcs.matrix.indices, arcs.matrix.data
    with np.errstate(invalid="ignore"):
        away = cost[rows] + prices - cost[columns]
        tight = (away <= 1e-9 * cost[columns]) & (cost[rows] < cost[columns])
        tight &= np.isfinite(cost[rows])
    chosen = np.flatnonzero(tight)
    result = np.zeros(len(prices))
    if not chosen.size:
        return result
    reached = np.flatnonzero(np.isfinite(cost))
    order = reached[np.argsort(cost[reached], kind="stable")]
    place = np.empty(len(cost), np.int64)
    place[order] = np.arange(len(order))
    tails, heads = place[rows[chosen]], place[columns[chosen]]
    size = len(order)
    itself = np.arange(size)
    values = np.concatenate([np.full(len(chosen), -1.0), np.ones(size)])
    down, across = np.concatenate([heads, itself]), np.concatenate([tails, itself])
    matrix = csr_array((values, (down, across)), shape=(size, size))
    first = np.zeros(size)
    first[place[start]] = 1
    ways = spsolve_triangular(matrix, first, lower=True, unit_diagonal=True)
    per_way = spsolve_triangular(
        csr_array(matrix.T), 1 / ways, lower=False, unit_diagonal=True
    )
    result[chosen] = ways[tails] * per_way[heads]
    return result


@tools.tool(
    "closeness_centrality",
    "Closeness centrality",
    inputs=[net.NETWORK],
    outputs=[RESULT],
    params=net.SETTINGS,
)
def closeness_centrality(
    context: RunContext, network: Vector, **settings: Any
) -> Vector:
    """Create a point at each node, with how near it is to all other nodes.

    "reached" is the number of other nodes that can be reached, and "mean_cost" the
    average cost of the routes to them. "closeness" is 1 divided by the mean cost,
    times the share of all other nodes that can be reached, so that nodes in small
    separate parts do not get high values. The routes start at the node, which makes a
    difference on one-way lines.
    """
    graph, _ = net.read(context, network, **settings)
    nodes = Nodes.of(graph)
    own = np.unique(np.concatenate([graph.tails, graph.heads]))
    reached = np.empty(len(own), np.int64)
    total = np.empty(len(own))
    for low, costs, _ in net.search(context, graph.arcs(), own):
        found = np.isfinite(costs)
        reached[low : low + len(costs)] = found.sum(axis=1) - 1
        total[low : low + len(costs)] = np.where(found, costs, 0).sum(axis=1)
    share = reached / max(len(own) - 1, 1)
    rows = [
        (count, cost / count if count else None, part * count / cost if cost else None)
        for count, cost, part in zip(
            reached.tolist(), total.tolist(), share.tolist(), strict=True
        )
    ]
    return net.store(
        context,
        graph,
        [
            ("node", "integer"),
            ("reached", "integer"),
            ("mean_cost", "double precision"),
            ("closeness", "double precision"),
        ],
        nodes.rows(*map(list, zip(*rows, strict=True))),
        name=_name(network, "closeness"),
    )
