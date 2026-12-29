"""Network analysis: what can be reached from points within a cost."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from psycopg import sql
from scipy.sparse import csgraph

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _network as net
from mapviewer.library import _relations as r
from mapviewer.library._raster import Field
from mapviewer.library._raster_math import Cells
from mapviewer.library._shapes import number_list, transformed
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RESULT = Port("result", "vector")
LIMITS = Param(
    "limits",
    "text",
    "1000",
    help="Highest costs, separated by commas, such as 500, 1000: metres, minutes or"
    " the unit of the cost field",
)
AWAY, TOWARDS = "from the points", "to the points"
WAY = Param(
    "travel",
    "choice",
    AWAY,
    choices=(AWAY, TOWARDS),
    help="Which way to go; makes a difference on one-way lines",
)
EACH, TOGETHER = "for each point", "for all points together"
RESULTS = Param(
    "areas",
    "choice",
    EACH,
    choices=(EACH, TOGETHER),
    help="Make a result for each point, or one of what is within reach of any point",
)
AREA_FIELDS: tuple[Field, ...] = (
    ("point", "integer"),
    ("limit", "double precision"),
    ("length", "double precision"),
)


def _read_limits(text: str) -> list[float]:
    limits = sorted(set(number_list("limits", text)))
    if limits[0] <= 0:
        raise ToolError("limits: the costs must be above 0")
    if len(limits) > 20:
        raise ToolError("limits: at most 20 costs are possible")
    return limits


def _reached(
    graph: net.Network, costs: Cells, limit: float, against: bool
) -> Iterator[tuple[int, float, float]]:
    """Return the parts of edges within reach: edge, start and end from 0 to 1.

    Args:
        graph: The network.
        costs: Lowest cost of each node; infinite if it is not reached.
        limit: Highest cost.
        against: Whether the costs are those of the way to the point.
    """
    ahead, back = graph.forward, graph.backward
    if against:
        ahead, back = back, ahead

    def share(node: Cells, cost: Cells) -> Cells:
        left = limit - costs[node]
        usable = (left >= 0) & np.isfinite(cost)
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.where(cost > 0, left / cost, 1)
        return np.where(usable, np.minimum(part, 1), 0)

    first, second = share(graph.tails, ahead), share(graph.heads, back)
    whole = first + second >= 1
    for edge in np.flatnonzero((first > 0) | (second > 0)).tolist():
        if whole[edge]:
            yield edge, 0.0, 1.0
            continue
        if first[edge] > 0:
            yield edge, 0.0, float(first[edge])
        if second[edge] > 0:
            yield edge, 1.0 - float(second[edge]), 1.0


def _areas(
    context: RunContext,
    network: Vector,
    points: Vector,
    limits: str,
    travel: str,
    areas: str,
    snap_distance: float,
    settings: dict[str, Any],
) -> tuple[net.Network, Iterator[tuple[Any, ...]]]:
    """Return the network and rows for :func:`_network.store`, one for each area."""
    wanted = _read_limits(limits)
    graph, segments = net.read(context, network, **settings)
    graph, [stops] = net.snap(context, graph, segments, [points], snap_distance)
    against = travel == TOWARDS
    arcs = graph.arcs(against=against)
    lengths = graph.lengths

    def row(fid: int | None, costs: Cells, limit: float) -> tuple[Any, ...]:
        parts = list(_reached(graph, costs, limit, against))
        length = sum(lengths[edge] * (end - start) for edge, start, end in parts)
        shape = net.wkb(graph.shape(*part) for part in parts)
        return shape, fid, fid, limit, float(length)

    def rows() -> Iterator[tuple[Any, ...]]:
        if areas == TOGETHER:
            context.progress(0.3)
            costs = csgraph.dijkstra(
                arcs.matrix, indices=stops.nodes, min_only=True, limit=wanted[-1]
            )
            yield from (row(None, costs, limit) for limit in reversed(wanted))
            return
        vertices = 0
        for low, found, _ in net.search(context, arcs, stops.nodes, limit=wanted[-1]):
            for fid, costs in zip(stops.fids[low:], found, strict=True):
                context.check_cancelled()
                vertices += int(np.isfinite(costs).sum()) * len(wanted)
                if vertices > net.MAX_ROUTE_POINTS:
                    raise ToolError(
                        "The areas are too large together; use fewer points or lower"
                        " limits"
                    )
                yield from (row(fid, costs, limit) for limit in reversed(wanted))

    return graph, rows()


AREA_PARAMS = (LIMITS, WAY, RESULTS, *net.SETTINGS, net.SNAP)


@tools.tool(
    "service_area_lines",
    "Service area (lines)",
    inputs=[net.NETWORK, Port("points", "vector", help="Points to start from")],
    outputs=[RESULT],
    params=AREA_PARAMS,
)
def service_area_lines(
    context: RunContext,
    network: Vector,
    points: Vector,
    limits: str,
    travel: str,
    areas: str,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Find the parts of a network that can be reached from points within a cost.

    Lines are cut exactly where the limit is reached. Each point and limit gives one
    feature with several lines, the attributes of the point, its id in "point", the
    limit, and the length of the lines in metres. With several limits, a larger area
    includes the smaller ones.
    """
    graph, rows = _areas(
        context, network, points, limits, travel, areas, snap_distance, settings
    )
    return net.store(
        context,
        graph,
        AREA_FIELDS,
        rows,
        name=f"{r.label(points, 'Points')} service area",
        source=points if areas == EACH else None,
        shape="ST_LineMerge({})",
    )


@tools.tool(
    "service_area_polygons",
    "Service area (polygons)",
    inputs=[net.NETWORK, Port("points", "vector", help="Points to start from")],
    outputs=[RESULT],
    params=[
        LIMITS,
        Param(
            "width",
            "number",
            50,
            minimum=0.01,
            maximum=100_000,
            help="How far the area reaches beyond the lines, in metres",
        ),
        Param(
            "gap",
            "number",
            500,
            minimum=0,
            maximum=1_000_000,
            help="Ground between two lines counts too if they are not farther apart, in"
            " metres; use the size of a large block. 0 leaves strips along the lines",
        ),
        WAY,
        RESULTS,
        *net.SETTINGS,
        net.SNAP,
    ],
)
def service_area_polygons(
    context: RunContext,
    network: Vector,
    points: Vector,
    limits: str,
    width: float,
    gap: float,
    travel: str,
    areas: str,
    snap_distance: float,
    **settings: Any,
) -> Vector:
    """Draw the area that can be reached from points within a cost.

    First the lines within reach are found, as "Service area (lines)" does. The area
    is all ground up to the width from these lines, and the ground between lines that
    are close together. So it follows the lines, and keeps bays and holes where they
    are far apart, for example around a lake. It says nothing about ways off the lines.

    Each point and limit gives one feature with the attributes of the point, its id in
    "point", the limit, and the area in square metres. With several limits, a larger
    area includes the smaller ones; the largest come first, so that they are drawn
    below.
    """
    graph, rows = _areas(
        context, network, points, limits, travel, areas, snap_distance, settings
    )
    lines = net.store(
        context,
        graph,
        AREA_FIELDS,
        rows,
        name=f"{r.label(points, 'Points')} service area",
        source=points if areas == EACH else None,
    )
    ws = Workspace.of(context)
    attributes, names = ws.attributes(lines, "a", exclude=["length"])
    # Growing by more than the width and shrinking again closes the gaps.
    more = max(0, gap / 2 - width)
    [area] = r.new_names(["area"], names)
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {} AS geom {}, ST_Area(b.geom) AS {} FROM {} AS a"
            " CROSS JOIN LATERAL (SELECT"
            " ST_Buffer(ST_Buffer({}, {}, 16), {}, 16) AS geom OFFSET 0) AS b"
        ).format(
            transformed(sql.SQL("b.geom"), graph.srid, lines.srid),
            attributes,
            identifier(area),
            ws.relation(lines),
            transformed(sql.SQL("a.geom"), lines.srid, graph.srid),
            sql.Literal(width + more),
            sql.Literal(-more),
        ),
        srid=lines.srid,
        name=lines.name,
        context=context,
    )
