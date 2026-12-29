"""Network analysis: routes between points."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
from psycopg import sql
from scipy.sparse import csgraph

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _network as net
from mapviewer.library import _relations as r
from mapviewer.library._raster import Field, store_table
from mapviewer.library._tours import best_tour
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RESULT = Port("result", "vector")
TABLE = Port("result", "table")
ORDER = Param(
    "order_field",
    "field",
    None,
    help="Field of the points with their order; the order of the ids if empty",
)
ROUTE_FIELDS: tuple[Field, ...] = (
    ("from_point", "integer"),
    ("to_point", "integer"),
    ("cost", "double precision"),
    ("length", "double precision"),
)
MAX_STOPS = 200
MAX_ROWS = 5_000_000


def _ordered(
    context: RunContext, stops: net.Stops, field: str | None, fewest: int
) -> net.Stops:
    """Return the points in the order of a field."""
    if field is None:
        chosen = list(range(len(stops.fids)))
    else:
        ws = Workspace.of(context)
        column = ws.column(stops.layer, field)
        value = r.comparable(column, net.identifier("t", field))
        rows = r.fetch(
            ws,
            sql.SQL(
                "SELECT t.fid FROM {} AS t WHERE {} IS NOT NULL ORDER BY {}, t.fid"
            ).format(ws.relation(stops.layer), value, value),
        )
        place = {fid: i for i, fid in enumerate(stops.fids)}
        chosen = [place[fid] for (fid,) in rows if fid in place]
        if left := len(place) - len(chosen):
            context.log(f'{left} points have no value in "{field}"', "warning")
    if len(chosen) < fewest:
        raise ToolError(f"At least {fewest} points are needed")
    return stops.pick(chosen)


def _single(stops: net.Stops, layer: Vector, what: str) -> net.Stops:
    """Stop if a layer has more than one point."""
    if len(stops.fids) > 1:
        raise ToolError(
            f"{r.label(layer, 'The layer')} has {len(stops.fids)} points near the"
            f" network; select the one that is the {what}"
        )
    return stops


def _store_routes(
    context: RunContext,
    network: net.Network,
    found: Iterable[tuple[int, int, net.Route | None]],
    name: str,
    source: Vector | None = None,
    use_start: bool = True,
) -> Vector:
    """Store routes; pairs of points without one are counted in the log."""
    rows, missing = [], []
    for start, end, route in found:
        if route is None:
            missing.append(f"{start} to {end}")
            continue
        rows.append(
            (
                route.shape(network),
                start if use_start else end,
                start,
                end,
                route.cost,
                route.length(network),
            )
        )
    if missing:
        context.log(
            f"There is no route for {len(missing)} pairs of points:"
            f" {net.listed(missing)}",
            "warning",
        )
    if not rows:
        raise ToolError("No destination can be reached")
    if same := sum(row[0] is None for row in rows):
        context.log(
            f"{same} routes have no line, because start and end are the same place"
        )
    return net.store(context, network, ROUTE_FIELDS, rows, name=name, source=source)


# --- routes


@tools.tool(
    "shortest_path_between_points",
    "Shortest path between points",
    inputs=[net.NETWORK, Port("points", "vector", help="Two or more points")],
    outputs=[RESULT],
    params=[ORDER, *net.SETTINGS, net.SNAP],
)
def shortest_path_between_points(
    context: RunContext,
    network: Vector,
    points: Vector,
    order_field: str | None,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find the shortest, fastest or cheapest route through points, in their order.

    The result has a line for each leg, from a point to the next, with the ids of both,
    the cost, and the length in metres. Points are moved to the nearest place on the
    network, which can be in the middle of a line; the way from the point to that place
    is not part of the route. The log says which points cannot be reached.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [stops] = net.snap(context, graph, segments, [points], snap_distance)
    stops = _ordered(context, stops, order_field, 2)
    routes = net.find_routes(context, graph, stops.nodes[:-1], stops.nodes[1:])
    return _store_routes(
        context,
        graph,
        zip(stops.fids[:-1], stops.fids[1:], routes, strict=True),
        f"{r.label(points, 'Points')} shortest path",
    )


@tools.tool(
    "shortest_path_from_layer_to_point",
    "Shortest path from layer to point",
    inputs=[
        net.NETWORK,
        Port("points", "vector", help="Points to start from"),
        Port("destination", "vector", help="Layer with one point, or one selected"),
    ],
    outputs=[RESULT],
    params=[*net.SETTINGS, net.MAXIMUM_COST, net.SNAP],
)
def shortest_path_from_layer_to_point(
    context: RunContext,
    network: Vector,
    points: Vector,
    destination: Vector,
    maximum_cost: float | None,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find the cheapest route from each point of a layer to one destination.

    Each route keeps the attributes of the point where it starts, and gets the ids of
    both points, the cost, and the length in metres. Points are moved to the nearest
    place on the network. Points without a route are left out and listed in the log.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [starts, end] = net.snap(
        context, graph, segments, [points, destination], snap_distance
    )
    end = _single(end, destination, "destination")
    routes = net.find_routes(
        context,
        graph,
        starts.nodes,
        np.repeat(end.nodes, len(starts.fids)),
        limit=maximum_cost,
    )
    return _store_routes(
        context,
        graph,
        ((fid, end.fids[0], way) for fid, way in zip(starts.fids, routes, strict=True)),
        f"{r.label(points, 'Points')} routes",
        points,
    )


@tools.tool(
    "shortest_path_from_point_to_layer",
    "Shortest path from point to layer",
    inputs=[
        net.NETWORK,
        Port("start", "vector", help="Layer with one point, or one selected"),
        Port("points", "vector", help="Points to go to"),
    ],
    outputs=[RESULT],
    params=[*net.SETTINGS, net.MAXIMUM_COST, net.SNAP],
)
def shortest_path_from_point_to_layer(
    context: RunContext,
    network: Vector,
    start: Vector,
    points: Vector,
    maximum_cost: float | None,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find the cheapest route from one point to each point of a layer.

    Each route keeps the attributes of the point where it ends, and gets the ids of
    both points, the cost, and the length in metres. Points are moved to the nearest
    place on the network. Points without a route are left out and listed in the log.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [first, ends] = net.snap(
        context, graph, segments, [start, points], snap_distance
    )
    first = _single(first, start, "start")
    routes = net.find_routes(
        context,
        graph,
        np.repeat(first.nodes, len(ends.fids)),
        ends.nodes,
        limit=maximum_cost,
    )
    return _store_routes(
        context,
        graph,
        ((first.fids[0], fid, way) for fid, way in zip(ends.fids, routes, strict=True)),
        f"{r.label(points, 'Points')} routes",
        points,
        use_start=False,
    )


@tools.tool(
    "alternative_paths",
    "Alternative paths",
    inputs=[net.NETWORK, Port("points", "vector", help="Start and destination")],
    outputs=[RESULT],
    params=[
        Param("paths", "integer", 3, minimum=1, maximum=50, help="How many routes"),
        ORDER,
        *net.SETTINGS,
        net.SNAP,
    ],
)
def alternative_paths(
    context: RunContext,
    network: Vector,
    points: Vector,
    paths: int,
    order_field: str | None,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find the best route between two points, the second best, and so on.

    No route visits a place twice, but routes can be nearly the same: a small detour
    around one block is another route. The field "rank" is 1 for the best one. The
    result has fewer routes if there are no more.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [stops] = net.snap(context, graph, segments, [points], snap_distance)
    stops = _ordered(context, stops, order_field, 2)
    if len(stops.fids) > 2:
        raise ToolError(
            f"There are {len(stops.fids)} points; select only the start and the"
            " destination"
        )
    start, end = stops.nodes.tolist()
    if start == end:
        raise ToolError("Both points are at the same place on the network")
    graph = _without_twins(graph)
    arcs = graph.arcs()
    if len(graph.nodes) * paths > net.MAX_MATRIX:
        raise ToolError("The network is too large for so many routes")
    context.progress(0.3)
    costs, before = csgraph.yen(
        arcs.matrix, start, end, paths, return_predecessors=True
    )
    if not len(costs):
        raise ToolError("The destination cannot be reached")
    if len(costs) < paths:
        context.log(f"There are only {len(costs)} different routes")
    rows = []
    for rank, (cost, way) in enumerate(zip(costs.tolist(), before, strict=True), 1):
        route = net.along(arcs, net.follow(way, end), cost)
        rows.append(
            (
                route.shape(graph),
                None,
                rank,
                *stops.fids,
                cost,
                route.length(graph),
            )
        )
    return net.store(
        context,
        graph,
        [("rank", "integer"), *ROUTE_FIELDS],
        rows,
        name=f"{r.label(points, 'Points')} alternative paths",
    )


def _without_twins(graph: net.Network) -> net.Network:
    """Cut all but one of the edges between the same nodes, so that none is hidden."""
    low, high = np.sort([graph.tails, graph.heads], axis=0)
    keys = low * len(graph.nodes) + high
    _, first = np.unique(keys, return_index=True)
    twin = np.ones(len(keys), bool)
    twin[first] = False
    twin &= low != high
    if not twin.any():
        return graph
    return graph.with_nodes_at(((graph.low + graph.high) / 2)[twin])[0]


@tools.tool(
    "origin_and_destination_matrix",
    "Origin and destination matrix",
    inputs=[
        net.NETWORK,
        Port("origins", "vector", help="Points to start from"),
        Port(
            "destinations",
            "vector",
            optional=True,
            help="Points to go to; if empty, the costs between all origins",
        ),
    ],
    outputs=[TABLE],
    params=[
        *net.SETTINGS,
        net.MAXIMUM_COST,
        Param(
            "keep_unreachable",
            "boolean",
            False,
            help="Also list pairs without a route, with an empty cost",
        ),
        net.SNAP,
    ],
)
def origin_and_destination_matrix(
    context: RunContext,
    network: Vector,
    origins: Vector,
    destinations: Vector | None,
    maximum_cost: float | None,
    keep_unreachable: bool,
    snap_distance: float,
    **settings: Any,
) -> Table:
    """Calculate the lowest cost from each origin to each destination.

    The table has a row for each pair, with the ids of both points and the cost in
    metres, minutes or the unit of the cost field. Without a layer of destinations, the
    pairs of a point with itself are left out. At most 5 million rows.
    """
    graph, segments = net.read(context, network, **settings)
    layers = [origins] if destinations is None else [origins, destinations]
    graph, stops = net.snap(context, graph, segments, layers, snap_distance)
    first, last = stops[0], stops[-1]
    if len(first.fids) * len(last.fids) > MAX_ROWS:
        raise ToolError(
            f"{len(first.fids):,} by {len(last.fids):,} points give too many pairs; at"
            f" most {MAX_ROWS:,} are possible"
        )
    costs = net.cost_matrix(context, graph, first.nodes, last.nodes, limit=maximum_cost)
    wanted = np.ones(costs.shape, bool)
    if destinations is None:
        np.fill_diagonal(wanted, False)
    reached = np.isfinite(costs)
    if missing := int((wanted & ~reached).sum()):
        context.log(f"There is no route for {missing:,} pairs of points", "warning")
    if not keep_unreachable:
        wanted &= reached
    if not wanted.any():
        raise ToolError("There are no pairs of points with a route")
    context.progress(0.85)

    def rows() -> Iterator[tuple[Any, ...]]:
        for i, fid in enumerate(first.fids):
            for j in np.flatnonzero(wanted[i]).tolist():
                yield fid, last.fids[j], float(costs[i, j]) if reached[i, j] else None

    return store_table(
        Workspace.of(context),
        ROUTE_FIELDS[:3],
        rows(),
        name=f"{r.label(origins, 'Points')} cost matrix",
    )


@tools.tool(
    "round_trip",
    "Round trip",
    inputs=[net.NETWORK, Port("points", "vector", help="Places to visit")],
    outputs=[RESULT],
    params=[
        Param(
            "return_to_start",
            "boolean",
            True,
            help="Go back to the start at the end; otherwise end at any point",
        ),
        Param(
            "start_id",
            "integer",
            None,
            minimum=1,
            help="Id of the point to start from; the lowest id if empty",
        ),
        *net.SETTINGS,
        net.SNAP,
    ],
)
def round_trip(
    context: RunContext,
    network: Vector,
    points: Vector,
    return_to_start: bool,
    start_id: int | None,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find a short trip that visits all points, and the order of the visits.

    The result has a line for each leg, with its number in "leg", the ids of both
    points, the cost and the length in metres. Up to 12 points, the trip is the best
    one. For more, a good trip is improved step by step; it is usually only a few per
    cent longer than the best one. At most 200 points.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [stops] = net.snap(context, graph, segments, [points], snap_distance)
    count = len(stops.fids)
    if count < 2:
        raise ToolError("At least 2 points are needed")
    if count > MAX_STOPS:
        raise ToolError(
            f"{count} points are too many; at most {MAX_STOPS} are possible"
        )
    if start_id is not None and start_id not in stops.fids:
        raise ToolError(f"There is no point with the id {start_id} on the network")
    start = 0 if start_id is None else stops.fids.index(start_id)
    costs = net.cost_matrix(context, graph, stops.nodes, stops.nodes, part=(0.2, 0.4))
    lost = np.argwhere(~np.isfinite(costs))
    if len(lost):
        i, j = lost[0]
        raise ToolError(
            f"There is no route from point {stops.fids[i]} to point {stops.fids[j]};"
            " leave out points in other parts of the network"
        )
    order = best_tour(costs, start, return_to_start, context.check_cancelled)
    context.progress(0.6)
    trip = [*order, order[0]] if return_to_start else order
    nodes = stops.nodes[trip]
    routes = net.find_routes(context, graph, nodes[:-1], nodes[1:], part=(0.6, 0.9))
    rows = [
        (
            route.shape(graph),
            None,
            leg,
            stops.fids[trip[leg - 1]],
            stops.fids[trip[leg]],
            route.cost,
            route.length(graph),
        )
        for leg, route in enumerate(routes, 1)
        if route is not None
    ]
    context.log(f"The whole trip costs {sum(row[5] for row in rows):.6g}")
    return net.store(
        context,
        graph,
        [("leg", "integer"), *ROUTE_FIELDS],
        rows,
        name=f"{r.label(points, 'Points')} round trip",
    )
