"""Network analysis: facilities, and which points they serve."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from psycopg import sql
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import csc_array

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _network as net
from mapviewer.library import _relations as r
from mapviewer.library._raster import Field, store_table
from mapviewer.library._raster_math import Cells
from mapviewer.library._shapes import numeric_field
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RESULT = Port("result", "vector")
TABLE = Port("result", "table")
TO_FACILITY, FROM_FACILITY = "to the facility", "from the facility"
DIRECTION = Param(
    "travel",
    "choice",
    TO_FACILITY,
    choices=(TO_FACILITY, FROM_FACILITY),
    help="Which way to go; makes a difference on one-way lines",
)
FACILITIES = Port("facilities", "vector", help="Points such as shops or hospitals")


@tools.tool(
    "closest_facility",
    "Closest facility",
    inputs=[
        net.NETWORK,
        Port("points", "vector", help="Points that need a facility"),
        FACILITIES,
    ],
    outputs=[RESULT],
    params=[
        Param(
            "count",
            "integer",
            1,
            minimum=1,
            maximum=100,
            help="How many facilities for each point",
        ),
        DIRECTION,
        *net.SETTINGS,
        net.MAXIMUM_COST,
        net.SNAP,
    ],
)
def closest_facility(
    context: RunContext,
    network: Vector,
    points: Vector,
    facilities: Vector,
    count: int,
    travel: str,
    maximum_cost: float | None,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find the nearest facility of each point along the network, and the route to it.

    Each route keeps the attributes of the point. The field "facility" is the id of the
    facility and "rank" is 1 for the nearest one; the cost and the length in metres
    are added too. Points that cannot reach a facility are left out and listed in the
    log.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [stops, places] = net.snap(
        context, graph, segments, [points, facilities], snap_distance
    )
    away = travel == FROM_FACILITY
    if away:
        costs = net.cost_matrix(
            context, graph, places.nodes, stops.nodes, limit=maximum_cost
        ).T
    else:
        costs = net.cost_matrix(
            context, graph, stops.nodes, places.nodes, limit=maximum_cost
        )
    order = np.argsort(costs, axis=1, kind="stable")[:, :count]
    chosen = np.isfinite(np.take_along_axis(costs, order, axis=1))
    lost = [stops.fids[i] for i in np.flatnonzero(~chosen[:, 0])]
    if lost:
        context.log(
            f"{len(lost)} points cannot reach a facility: {net.listed(lost)}", "warning"
        )
    point, rank = np.nonzero(chosen)
    if not point.size:
        raise ToolError("No point can reach a facility")
    place = order[point, rank]
    ends = stops.nodes[point], places.nodes[place]
    routes = net.find_routes(context, graph, *(ends[::-1] if away else ends))
    return net.store(
        context,
        graph,
        [
            ("facility", "integer"),
            ("rank", "integer"),
            ("cost", "double precision"),
            ("length", "double precision"),
        ],
        (
            (
                route.shape(graph),
                stops.fids[i],
                places.fids[j],
                k + 1,
                route.cost,
                route.length(graph),
            )
            for i, j, k, route in zip(
                point.tolist(), place.tolist(), rank.tolist(), routes, strict=True
            )
            if route is not None
        ),
        name=f"{r.label(points, 'Points')} closest facility",
        source=points,
    )


@tools.tool(
    "snap_points_to_network",
    "Snap points to network",
    inputs=[Port("points", "vector", help="Points to move"), net.NETWORK],
    outputs=[RESULT],
    params=[net.SNAP],
)
def snap_points_to_network(
    context: RunContext, points: Vector, network: Vector, snap_distance: float
) -> Vector:
    """Move points to the nearest place on the lines of a network.

    That is where the tools for routes start and end. The id of the line and the
    distance in metres are added. Points that are farther away than the snap distance,
    and features with several points, stay where they are, with empty fields.
    """
    r.require(points, r.POINTS, what="The points")
    ws = Workspace.of(context)
    graph, segments = net.read(context, network, connect=net.ENDS)
    fids, places, away = net.nearest(
        context, graph.lines, segments, points, graph.srid, snap_distance
    )
    lines = graph.lines.fids[graph.lines.line_at(places)]
    moved = net.store(
        context,
        graph,
        [("point", "integer"), ("line_id", "integer"), ("distance", "float8")],
        (
            (net.point_wkb(*place), None, *values)
            for place, *values in zip(
                graph.lines.points_at(places).tolist(),
                fids,
                lines.tolist(),
                away.tolist(),
                strict=True,
            )
        ),
        name="moved",
    )
    attributes, names = ws.attributes(points, "a")
    new = net.transformed(sql.SQL("m.geom"), network.srid, points.srid)
    return ws.create_vector(
        sql.SQL(
            # Moving the point keeps its height.
            "SELECT a.fid, CASE WHEN m.fid IS NULL THEN a.geom ELSE ST_Translate("
            "a.geom, ST_X(g.new) - ST_X(g.old), ST_Y(g.new) - ST_Y(g.old)) END AS geom"
            " {} {} FROM {} AS a LEFT JOIN {} AS m ON m.point = a.fid"
            " CROSS JOIN LATERAL (SELECT ST_GeometryN({}, 1) AS new,"
            " ST_GeometryN(a.geom, 1) AS old) AS g"
        ).format(
            attributes,
            r.new_columns(
                {"line_id": sql.SQL("m.line_id"), "distance": sql.SQL("m.distance")},
                names,
            ),
            ws.relation(points),
            ws.relation(moved),
            new,
        ),
        srid=points.srid,
        name=f"{r.label(points, 'Points')} on network",
        context=context,
        keep_empty=True,
    )


def _numbers(
    context: RunContext, stops: net.Stops, field: str | None, what: str
) -> tuple[net.Stops, Cells]:
    """Return the numbers in a field of points; 1 for all if there is no field.

    Points without a number are left out.
    """
    if field is None:
        return stops, np.ones(len(stops.fids))
    ws = Workspace.of(context)
    found = dict(
        r.fetch(
            ws,
            sql.SQL("SELECT t.fid, {} FROM {} AS t").format(
                numeric_field(ws, stops.layer, "t", field), ws.relation(stops.layer)
            ),
        )
    )
    chosen = [i for i, fid in enumerate(stops.fids) if found.get(fid) is not None]
    if left := len(stops.fids) - len(chosen):
        context.log(f"{left} points have no {what} and are not used", "warning")
    if not chosen:
        raise ToolError(f"No point has a {what}")
    stops = stops.pick(chosen)
    values = np.array([found[fid] for fid in stops.fids], float)
    if values.min() < 0:
        raise ToolError(f"The {what} must not be negative")
    return stops, values


MAX_CHOICES = 100_000
_SOLVER_SECONDS = 300.0


@tools.tool(
    "location_allocation",
    "Location-allocation",
    inputs=[
        net.NETWORK,
        Port("points", "vector", help="Points to serve, such as homes"),
        Port("candidates", "vector", help="Possible places for facilities"),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "count", "integer", 1, minimum=1, maximum=1000, help="How many to choose"
        ),
        Param(
            "weight_field",
            "field",
            None,
            help="Number field of the points: how much each one counts, such as the"
            " number of people",
        ),
        DIRECTION,
        *net.SETTINGS,
        net.MAXIMUM_COST,
        net.SNAP,
    ],
)
def location_allocation(
    context: RunContext,
    network: Vector,
    points: Vector,
    candidates: Vector,
    count: int,
    weight_field: str | None,
    travel: str,
    maximum_cost: float | None,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Choose the best places for facilities among candidates.

    First, as many points as possible get a facility that they can reach within the
    maximum cost; points count by their weight. Among all choices that do this, the one
    with the lowest total cost is taken: the cost of each point to its nearest chosen
    facility, times its weight.

    The result has the chosen candidates with the number of points they serve, the sum
    of their weights, the total cost, and the cost of the farthest point. At most
    100,000 pairs of points and candidates. The search stops after five minutes; the
    log then says how far the choice can be from the best one.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [stops, places] = net.snap(
        context, graph, segments, [points, candidates], snap_distance
    )
    stops, weights = _numbers(context, stops, weight_field, "weight")
    if count > len(places.fids):
        raise ToolError(
            f"There are only {len(places.fids)} candidates on the network, but {count}"
            " should be chosen"
        )
    if len(stops.fids) * len(places.fids) > MAX_CHOICES:
        raise ToolError(
            f"{len(stops.fids):,} points and {len(places.fids):,} candidates are too"
            f" many; at most {MAX_CHOICES:,} pairs are possible"
        )
    costs = _facility_costs(context, graph, stops, places, travel, maximum_cost)
    if not np.isfinite(costs).any():
        raise ToolError("No point can reach a candidate")
    context.progress(0.8)
    chosen = _choose(context, costs, weights, count)
    own = costs[:, chosen]
    nearest = own.argmin(axis=1)
    lowest = own.min(axis=1)
    lost = [stops.fids[i] for i in np.flatnonzero(~np.isfinite(lowest))]
    if lost:
        context.log(f"{len(lost)} points are not served: {net.listed(lost)}", "warning")
    rows = []
    for number, place in enumerate(chosen):
        mine = (nearest == number) & np.isfinite(lowest)
        rows.append(
            (
                places.fids[place],
                int(mine.sum()),
                float(weights[mine].sum()),
                float((lowest[mine] * weights[mine]).sum()),
                float(lowest[mine].max()) if mine.any() else None,
            )
        )
    total = sum(row[3] for row in rows)
    context.log(f"Total cost: {total:.6g}")
    return _chosen_places(context, candidates, rows)


def _facility_costs(
    context: RunContext,
    graph: net.Network,
    stops: net.Stops,
    places: net.Stops,
    travel: str,
    limit: float | None,
) -> Cells:
    """Return the cost between points (rows) and facilities (columns)."""
    if travel == TO_FACILITY:
        return net.cost_matrix(context, graph, stops.nodes, places.nodes, limit=limit)
    return net.cost_matrix(context, graph, places.nodes, stops.nodes, limit=limit).T


def _chosen_places(
    context: RunContext, candidates: Vector, rows: Sequence[tuple[Any, ...]]
) -> Vector:
    """Copy the chosen candidates, with new fields."""
    ws = Workspace.of(context)
    fields: list[Field] = [
        ("facility", "integer"),
        ("points", "integer"),
        ("weight", "double precision"),
        ("total_cost", "double precision"),
        ("highest_cost", "double precision"),
    ]
    table = store_table(ws, fields, rows, name="chosen")
    attributes, names = ws.attributes(candidates, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, a.geom {} {} FROM {} AS a JOIN {} AS s ON s.facility = a.fid"
        ).format(
            attributes,
            r.new_columns(
                {name: sql.Identifier("s", name) for name, _ in fields[1:]}, names
            ),
            ws.relation(candidates),
            ws.relation(table),
        ),
        srid=candidates.srid,
        name=f"{r.label(candidates, 'Candidates')} chosen",
        context=context,
    )


def _choose(context: RunContext, costs: Cells, weights: Cells, count: int) -> list[int]:
    """Return the columns to choose, so that the rows are served best.

    A variable for each candidate says whether it is chosen, and one for each pair how
    much of the point it serves. The second ones become 0 or 1 by themselves.
    """
    point, place = np.nonzero(np.isfinite(costs))
    size, pairs = costs.shape[1], len(point)
    number = np.arange(pairs)
    ones = np.ones(pairs)
    # Each point is served at most once, and only by candidates that are chosen.
    once = csc_array((ones, (point, size + number)), shape=(len(costs), size + pairs))
    only = csc_array(
        (
            np.concatenate([ones, -ones]),
            (np.tile(number, 2), np.concatenate([size + number, place])),
        ),
        shape=(pairs, size + pairs),
    )
    amount = np.concatenate([np.ones(size), np.zeros(pairs)])[None]
    rules = [
        LinearConstraint(once, -np.inf, 1),
        LinearConstraint(only, -np.inf, 0),
        LinearConstraint(amount, count, count),
    ]
    whole = np.concatenate([np.ones(size), np.zeros(pairs)])

    def solve(goal: Cells) -> Any:
        result = milp(
            goal,
            integrality=whole,
            bounds=Bounds(0, 1),
            constraints=rules,
            options={"time_limit": _SOLVER_SECONDS, "mip_rel_gap": 1e-9},
        )
        if result.x is None:
            raise ToolError("No choice was found in time; use fewer candidates")
        if result.status == 1:
            context.log(
                "The search was stopped; the choice may be up to"
                f" {100 * result.mip_gap:.2g} % from the best one",
                "warning",
            )
        return result

    share = np.where(weights > 0, weights, 0)[point] / max(weights.max(), 1e-300)
    served = np.concatenate([np.zeros(size), share])
    if pairs < costs.size:
        most = -solve(-served).fun
        rules.append(LinearConstraint(served[None], most - 1e-6 * max(most, 1), np.inf))
    else:
        rules[0] = LinearConstraint(once, 1, 1)
    context.progress(0.9)
    spent = costs[point, place]
    price = spent / max(spent.max(), 1e-300) * share
    x = solve(np.concatenate([np.zeros(size), price])).x[:size]
    chosen = np.argsort(-x, kind="stable")[:count].tolist()
    return sorted(chosen)


@tools.tool(
    "assign_points_to_facilities",
    "Assign points to facilities",
    inputs=[
        net.NETWORK,
        Port("points", "vector", help="Points that need a place"),
        FACILITIES,
    ],
    outputs=[TABLE],
    params=[
        Param(
            "capacity",
            "integer",
            1,
            minimum=0,
            maximum=1_000_000,
            help="How many points a facility can take, if there is no field for it",
        ),
        Param(
            "capacity_field",
            "field",
            None,
            help="Number field of the facilities with their capacity; decimals are cut"
            " off",
        ),
        DIRECTION,
        *net.SETTINGS,
        net.MAXIMUM_COST,
        net.SNAP,
    ],
)
def assign_points_to_facilities(
    context: RunContext,
    network: Vector,
    points: Vector,
    facilities: Vector,
    capacity: int,
    capacity_field: str | None,
    travel: str,
    maximum_cost: float | None,
    snap_distance: float,
    **settings: Any,
) -> Table:
    """Give each point a facility, with the lowest total cost, if places are limited.

    A point may not get its nearest facility, because others would then have a much
    longer way. As many points as possible get a place; for the others, the facility
    and the cost are empty. The table has the ids of points and facilities, which can
    be used to join it to the points.
    """
    graph, segments = net.read(context, network, **settings)
    graph, [stops, places] = net.snap(
        context, graph, segments, [points, facilities], snap_distance
    )
    if capacity_field is None:
        room = np.full(len(places.fids), capacity)
    else:
        places, found = _numbers(context, places, capacity_field, "capacity")
        room = np.minimum(found, len(stops.fids)).astype(np.int64)
    room = np.minimum(room, len(stops.fids))
    if not room.sum():
        raise ToolError("The facilities have no capacity")
    if int(room.sum()) * len(stops.fids) > net.MAX_MATRIX:
        raise ToolError(
            f"{len(stops.fids):,} points and {int(room.sum()):,} places are too many;"
            f" at most {net.MAX_MATRIX:,} pairs are possible"
        )
    costs = _facility_costs(context, graph, stops, places, travel, maximum_cost)
    reached = np.isfinite(costs)
    if not reached.any():
        raise ToolError("No point can reach a facility")
    context.progress(0.85)
    # Pairs without a route cost more than all others together, so that they are
    # only used if nothing else is left; they are taken out afterwards.
    scaled = np.where(reached, costs, 0)
    scaled = scaled / max(scaled.max(), 1e-300)
    scaled[~reached] = len(costs) + 1
    column = np.repeat(np.arange(len(places.fids)), room)
    point, seat = linear_sum_assignment(scaled[:, column])
    goal = {
        i: j
        for i, j in zip(point.tolist(), column[seat].tolist(), strict=True)
        if reached[i, j]
    }
    if left := len(stops.fids) - len(goal):
        context.log(f"{left} points have no facility", "warning")
    context.log(f"Total cost: {sum(costs[i, j] for i, j in goal.items()):.6g}")
    return store_table(
        Workspace.of(context),
        [
            ("point", "integer"),
            ("facility", "integer"),
            ("cost", "double precision"),
        ],
        (
            (fid, places.fids[goal[i]], float(costs[i, goal[i]]))
            if i in goal
            else (fid, None, None)
            for i, fid in enumerate(stops.fids)
        ),
        name=f"{r.label(points, 'Points')} assignment",
    )
