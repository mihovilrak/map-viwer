"""Vector proximity: distances, nearest features and joins by location."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _relations as r
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

MAX_PAIRS = 2_000_000
"""Largest result of a tool that compares every feature with every other."""

LAYER = Port("layer", "vector", help="Layer to process")
NEAR = Port("near", "vector", help="Features to look for; can be the same layer")
JOIN = Port("join", "vector", help="Layer that the values come from")
TABLE = Port("result", "table")

MAXIMUM = Param(
    "maximum_distance",
    "number",
    None,
    minimum=0,
    help="Metres; features farther away do not count. No limit if empty",
)
NEIGHBOURS = Param(
    "neighbours", "integer", 1, minimum=1, maximum=1000, help="How many for each"
)
JOIN_FIELDS = Param(
    "join_fields",
    "text",
    "",
    help=f"{r.FIELDS_HELP}, of the join layer; all if empty",
)
PREFIX = Param("prefix", "text", "", help="Put before the names of joined fields")
KEEP = Param(
    "keep_unmatched",
    "boolean",
    True,
    help="Keep features without a match, with empty fields",
)
_A: LiteralString = "a.geom"


def _nearest(
    context: RunContext,
    layer: Vector,
    near: Vector,
    *,
    neighbours: int = 1,
    maximum: float | None = None,
    keep: bool = False,
    only: int | None = None,
) -> tuple[Workspace, r.Space, Vector, sql.Composable]:
    """Pair each feature ``a`` with its nearest features ``o``.

    A feature is not compared with itself if both layers are the same.

    Args:
        context: Context of the run.
        layer: First layer.
        near: Layer to search.
        neighbours: How many features for each ``a``.
        maximum: Largest distance in metres.
        keep: Keep features ``a`` without a match.
        only: Search only features of this dimension.

    Returns:
        The workspace, the way of measuring, the layer that was searched, in
        the system for measuring, and the ``FROM`` clause.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    exclude = r.itself(layer, near)
    near = space.near(ws, context, near, only=only, what="near")
    query = sql.SQL("FROM {} AS a {} JOIN LATERAL {} AS o ON true").format(
        ws.relation(layer),
        sql.SQL("LEFT" if keep else ""),
        space.nearest(
            ws,
            near,
            sql.SQL(_A),
            neighbours=neighbours,
            maximum=maximum,
            exclude=exclude,
        ),
    )
    return ws, space, near, query


# --- distances


@tools.tool(
    "distance_to_nearest_feature",
    "Distance to nearest feature",
    inputs=[LAYER, NEAR],
    outputs=[r.RESULT],
    params=[MAXIMUM],
)
def distance_to_nearest_feature(
    context: RunContext, layer: Vector, near: Vector, maximum_distance: float | None
) -> Vector:
    """Add the distance to the nearest feature of another layer, and its id.

    The distance is in metres, between the closest points of both features; it
    is 0 where they touch or overlap. If both inputs are the same layer, a
    feature is compared with all others. Both fields are empty if there is
    nothing within the maximum distance.
    """
    ws, _, _, source = _nearest(
        context, layer, near, maximum=maximum_distance, keep=True
    )
    attributes, names = ws.attributes(layer, "a")
    added = r.new_columns(
        {"distance": sql.SQL("o._near_distance"), "nearest_id": sql.SQL("o.fid")},
        names,
    )
    return ws.create_vector(
        sql.SQL("SELECT a.fid, a.geom {} {} {}").format(attributes, added, source),
        srid=layer.srid,
        name=f"{layer.name} distances",
        context=context,
    )


@tools.tool(
    "bearing_to_nearest_feature",
    "Bearing to nearest feature",
    inputs=[LAYER, NEAR],
    outputs=[r.RESULT],
    params=[MAXIMUM],
)
def bearing_to_nearest_feature(
    context: RunContext, layer: Vector, near: Vector, maximum_distance: float | None
) -> Vector:
    """Add the direction to the nearest feature of another layer.

    The bearing is in degrees, clockwise from true north, along the shortest
    line between both features. It is empty where they touch.
    """
    ws, space, _, source = _nearest(
        context, layer, near, maximum=maximum_distance, keep=True
    )
    attributes, names = ws.attributes(layer, "a")
    ends = [
        sql.SQL("ST_Transform({}(l.geom), 4326)::geography").format(sql.SQL(end))
        for end in ("ST_StartPoint", "ST_EndPoint")
    ]
    added = r.new_columns(
        {
            "bearing": sql.SQL(
                "CASE WHEN o._near_distance > 0 THEN degrees(ST_Azimuth({}, {})) END"
            ).format(*ends),
            "distance": sql.SQL("o._near_distance"),
            "nearest_id": sql.SQL("o.fid"),
        },
        names,
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, a.geom {} {} {}"
            " LEFT JOIN LATERAL (SELECT {} AS geom OFFSET 0) AS l ON true"
        ).format(
            attributes,
            added,
            source,
            space.pair("ST_ShortestLine", sql.SQL(_A), sql.SQL("o.geom")),
        ),
        srid=layer.srid,
        name=f"{layer.name} bearings",
        context=context,
    )


@tools.tool(
    "k_nearest_neighbours",
    "K nearest neighbours",
    inputs=[LAYER, NEAR],
    outputs=[TABLE],
    params=[
        Param("neighbours", "integer", 5, minimum=1, maximum=1000, help="For each"),
        MAXIMUM,
    ],
)
def k_nearest_neighbours(
    context: RunContext,
    layer: Vector,
    near: Vector,
    neighbours: int,
    maximum_distance: float | None,
) -> Table:
    """List the closest features of another layer for each feature.

    The table has the ids of both features, the rank and the distance in
    metres. If both inputs are the same layer, a feature is not its own
    neighbour.
    """
    ws, _, _, source = _nearest(
        context, layer, near, neighbours=neighbours, maximum=maximum_distance
    )
    return ws.create_table(
        sql.SQL(
            "SELECT a.fid AS feature_id, o.fid AS near_id, o._near_rank AS rank,"
            " o._near_distance AS distance {} ORDER BY 1, 3"
        ).format(source),
        name=f"{layer.name} neighbours",
    )


def _all_pairs(
    context: RunContext, layer: Vector, near: Vector, maximum: float | None
) -> Table:
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    exclude = r.itself(layer, near)
    near = space.near(ws, context, near, what="near")
    shape, other = space.shape(sql.SQL(_A)), space.other(sql.SQL("o.geom"))
    conditions: list[sql.Composable] = [
        sql.SQL("ST_DWithin({}, {}, {})").format(other, shape, sql.Literal(maximum))
        if maximum is not None
        else sql.SQL("ST_Distance({}, {}) IS NOT NULL").format(other, shape)
    ]
    if exclude:
        conditions.append(sql.SQL("NOT ({})").format(exclude))
    return ws.create_table(
        sql.SQL(
            "SELECT a.fid AS feature_id, o.fid AS near_id,"
            " ST_Distance({}, {}) AS distance FROM {} AS a JOIN {} AS o ON {}"
            " ORDER BY 1, 3, 2"
        ).format(
            other,
            shape,
            ws.relation(layer),
            ws.relation(near),
            sql.SQL(" AND ").join(conditions),
        ),
        name=f"{layer.name} distances",
    )


@tools.tool("distance_matrix", "Distance matrix", inputs=[LAYER, NEAR], outputs=[TABLE])
def distance_matrix(context: RunContext, layer: Vector, near: Vector) -> Table:
    """List the distance between every feature and every feature of a layer.

    The table has one row for each pair, with the ids of both and the distance
    in metres. At most 2 million pairs are possible; use "Near table" or
    "K nearest neighbours" for larger layers. Use "Pivot" to turn the
    list into a matrix.
    """
    ws = Workspace.of(context)
    pairs = r.count(ws, layer) * r.count(ws, near)
    if pairs > MAX_PAIRS:
        raise ToolError(
            f"That would be {pairs:,} pairs, more than {MAX_PAIRS:,}; use"
            ' "Near table" with a distance, or select fewer features'
        )
    return _all_pairs(context, layer, near, None)


@tools.tool(
    "near_table",
    "Near table",
    inputs=[LAYER, NEAR],
    outputs=[TABLE],
    params=[Param("distance", "number", minimum=0, help="Search radius in metres")],
)
def near_table(
    context: RunContext, layer: Vector, near: Vector, distance: float
) -> Table:
    """List all pairs of features that are within a distance of each other.

    The table has the ids of both features and their distance in metres. If
    both inputs are the same layer, each pair is listed in both directions.
    """
    return _all_pairs(context, layer, near, distance)


# --- lines and points between features


def _connections(
    context: RunContext,
    layer: Vector,
    near: Vector,
    neighbours: int,
    maximum: float | None,
    *,
    all_fields: bool,
    points: bool = False,
    name: str,
) -> Vector:
    ws, space, near, source = _nearest(
        context, layer, near, neighbours=neighbours, maximum=maximum
    )
    if all_fields:
        attributes, names = r.pair_attributes(ws, layer, near)
    else:
        attributes, names = ws.attributes(layer, "a")
    added = r.new_columns(
        {
            "feature_id": sql.SQL("a.fid"),
            "nearest_id": sql.SQL("o.fid"),
            "distance": sql.SQL("o._near_distance"),
        },
        names,
    )
    line = space.pair("ST_ShortestLine", sql.SQL(_A), sql.SQL("o.geom"))
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom {} {} {} WHERE {}").format(
            sql.SQL("ST_EndPoint({})").format(line) if points else line,
            attributes,
            added,
            source,
            sql.SQL("true" if points else "o._near_distance > 0"),
        ),
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


@tools.tool(
    "shortest_lines_between_features",
    "Shortest lines between features",
    inputs=[LAYER, NEAR],
    outputs=[r.RESULT],
    params=[NEIGHBOURS, MAXIMUM],
)
def shortest_lines_between_features(
    context: RunContext,
    layer: Vector,
    near: Vector,
    neighbours: int,
    maximum_distance: float | None,
) -> Vector:
    """Draw the shortest line from each feature to the nearest ones.

    The lines have the attributes and ids of both features and the distance in
    metres. There is no line between features that touch or overlap.
    """
    return _connections(
        context,
        layer,
        near,
        neighbours,
        maximum_distance,
        all_fields=True,
        name="shortest lines",
    )


@tools.tool(
    "lines_to_nearest_hub",
    "Lines to nearest hub",
    inputs=[LAYER, Port("hubs", "vector", help="Places to connect to")],
    outputs=[r.RESULT],
    params=[MAXIMUM],
)
def lines_to_nearest_hub(
    context: RunContext, layer: Vector, hubs: Vector, maximum_distance: float | None
) -> Vector:
    """Draw a line from each feature to its nearest hub.

    The lines have the attributes of the feature, the id of the hub and the
    straight distance in metres. Features that touch their hub get no line.
    """
    return _connections(
        context,
        layer,
        hubs,
        1,
        maximum_distance,
        all_fields=False,
        name="lines to hubs",
    )


@tools.tool(
    "closest_points",
    "Closest points",
    inputs=[LAYER, NEAR],
    outputs=[r.RESULT],
    params=[MAXIMUM],
)
def closest_points(
    context: RunContext, layer: Vector, near: Vector, maximum_distance: float | None
) -> Vector:
    """Create the point on the nearest other feature that is closest to each one.

    The points have the attributes of the first layer, the id of the other
    feature and the distance in metres.
    """
    return _connections(
        context,
        layer,
        near,
        1,
        maximum_distance,
        all_fields=False,
        points=True,
        name="closest points",
    )


@tools.tool(
    "hub_lines",
    "Hub lines",
    inputs=[
        Port("layer", "vector", help="Features to connect, such as customers"),
        Port("hubs", "vector", help="Places to connect to, such as shops"),
    ],
    outputs=[r.RESULT],
    params=[
        Param("layer_field", "field", help="Field of the first layer with the hub id"),
        Param("hub_field", "field", help="Field of the hubs with their id"),
    ],
)
def hub_lines(
    context: RunContext, layer: Vector, hubs: Vector, layer_field: str, hub_field: str
) -> Vector:
    """Draw a line from each feature to the hub with the same id.

    The lines have the attributes of both and their length in metres. Lines and
    polygons are connected at a point inside them. Features whose id is empty,
    unknown, or that of a hub at the same place get no line.
    """
    ws = Workspace.of(context)
    ws.column(layer, layer_field)
    ws.column(hubs, hub_field)
    space = r.Space.of(ws, layer.srid)
    hubs = r.aligned(ws, context, hubs, layer.srid, what="hubs")
    attributes, names = r.pair_attributes(ws, layer, hubs)
    line = sql.SQL("l.geom")
    query = sql.SQL(
        "SELECT l.geom {} {} FROM {} AS a JOIN {} AS o ON {} = {}"
        " CROSS JOIN LATERAL (SELECT ST_MakeLine(ST_PointOnSurface(a.geom),"
        " ST_PointOnSurface(o.geom)) AS geom OFFSET 0) AS l"
        " WHERE ST_Length(l.geom) > 0"
    ).format(
        attributes,
        r.new_columns({"distance": space.length(line)}, names),
        ws.relation(layer),
        ws.relation(hubs),
        _as_text(ws, layer, "a", layer_field),
        _as_text(ws, hubs, "o", hub_field),
    )
    result = ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} hub lines", context=context
    )
    context.log(f"{r.count(ws, result)} lines")
    return result


def _as_text(
    ws: Workspace, data: Vector, alias: LiteralString, name: str
) -> sql.Composable:
    """Return a field as text; equal numbers of all types give the same text."""
    if ws.column(data, name).is_number:
        return sql.SQL("trim_scale({}::numeric)::text").format(identifier(alias, name))
    return sql.SQL("{}::text").format(identifier(alias, name))


# --- snapping


@tools.tool(
    "snap_to_layer",
    "Snap to layer",
    inputs=[LAYER, Port("target", "vector", help="Features to snap to")],
    outputs=[r.RESULT],
    params=[Param("distance", "number", minimum=0, help="Metres")],
)
def snap_to_layer(
    context: RunContext, layer: Vector, target: Vector, distance: float
) -> Vector:
    """Move vertices and lines onto vertices of another layer that are near.

    Only the vertices of the other layer attract, not its lines in between; for
    points use "Snap points to lines". Large distances can make polygons
    invalid: check them with "Check validity" afterwards. If both inputs are
    the same layer, features snap to each other at the same time, so gaps can
    swap sides; "Snap line ends together" is better for that. Heights are lost if
    anything is moved.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    exclude = r.itself(layer, target)
    near = space.near(ws, context, target, what="target")
    attributes, _ = ws.attributes(layer, "a")
    shape = space.shape(sql.SQL(_A))
    step = sql.SQL("ST_Snap(ST_Force2D(a.geom), u.geom, {})").format(
        sql.Literal(distance)
    )
    if not space.plane:
        # Snap in metres. The way back changes coordinates by a tiny amount, so
        # snap once more, by about a millimetre, to hit the target exactly.
        best = sql.SQL("_ST_BestSRID({s}, {s})").format(s=shape)
        step = sql.SQL(
            "ST_Snap(ST_Transform(ST_Snap(ST_Transform(ST_Force2D(a.geom), {best}),"
            " ST_Transform(u.geom, {best}), {distance}), {srid}), u.geom, {tiny})"
        ).format(
            best=best,
            distance=sql.Literal(distance),
            srid=sql.Literal(layer.srid),
            tiny=sql.Literal(1e-8 if space.degrees else 1e-3),
        )
    query = sql.SQL(
        "SELECT a.fid, CASE WHEN u.geom IS NULL THEN a.geom ELSE {step} END AS geom"
        " {attributes} FROM {layer} AS a CROSS JOIN LATERAL"
        " (SELECT ST_Force2D(ST_Collect({back})) AS geom FROM {near} AS o"
        " WHERE ST_DWithin({other}, {shape}, {distance}) AND {keep}) AS u"
    ).format(
        step=step,
        attributes=attributes,
        layer=ws.relation(layer),
        back=space.back(sql.SQL("o.geom")),
        near=ws.relation(near),
        other=space.other(sql.SQL("o.geom")),
        shape=shape,
        distance=sql.Literal(distance),
        keep=sql.SQL("NOT ({})").format(exclude) if exclude else sql.SQL("true"),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} snapped", context=context
    )


@tools.tool(
    "snap_points_to_lines",
    "Snap points to lines",
    inputs=[
        Port("layer", "vector", help="Points"),
        Port("lines", "vector", help="Lines to snap to"),
    ],
    outputs=[r.RESULT],
    params=[MAXIMUM],
)
def snap_points_to_lines(
    context: RunContext, layer: Vector, lines: Vector, maximum_distance: float | None
) -> Vector:
    """Move points to the closest place on the nearest line.

    Points that are farther from all lines than the maximum distance stay where
    they are.
    """
    ws = Workspace.of(context)
    r.require(layer, r.POINTS, what="layer")
    space = r.Space.of(ws, layer.srid)
    near = space.near(ws, context, lines, only=r.LINES, what="lines")
    attributes, _ = ws.attributes(layer, "a")
    part = sql.SQL("d.geom")
    query = sql.SQL(
        "SELECT a.fid, s.geom {attributes} FROM {layer} AS a CROSS JOIN LATERAL"
        " (SELECT ST_Collect(coalesce({point}, d.geom) ORDER BY d.path) AS geom"
        " FROM ST_Dump(a.geom) AS d LEFT JOIN LATERAL {nearest} AS o ON true) AS s"
    ).format(
        attributes=attributes,
        layer=ws.relation(layer),
        # The shortest line ends on the second geometry.
        point=sql.SQL("ST_EndPoint({})").format(
            space.pair("ST_ShortestLine", part, sql.SQL("o.geom"))
        ),
        nearest=space.nearest(ws, near, part, maximum=maximum_distance),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} snapped", context=context
    )


# --- zones


@tools.tool(
    "service_areas_by_straight_distance",
    "Service areas by straight distance",
    inputs=[Port("layer", "vector", help="Points, such as schools")],
    outputs=[r.RESULT],
    params=[Param("distance", "number", minimum=0.001, help="Metres")],
)
def service_areas_by_straight_distance(
    context: RunContext, layer: Vector, distance: float
) -> Vector:
    """Create the area that is nearest to each point, up to a distance.

    The areas do not overlap: each place belongs to its nearest point. Only
    points at exactly the same place share an area. Round borders are drawn with
    16 segments per quarter circle.
    """
    ws = Workspace.of(context)
    r.require(layer, r.POINTS, what="layer")
    metric = ws.metric_srid(layer)
    attributes, _ = ws.attributes(layer, "a")
    cells = ws.create_vector(
        sql.SQL(
            "SELECT (ST_Dump(ST_VoronoiPolygons(s.geom, 0,"
            " ST_Expand(s.geom, {})))).geom AS geom FROM"
            " (SELECT ST_Collect(ST_Transform(d.geom, {})) AS geom"
            " FROM {} AS a CROSS JOIN LATERAL ST_Dump(a.geom) AS d) AS s"
        ).format(sql.Literal(distance), sql.Literal(metric), ws.relation(layer)),
        srid=metric,
    )
    query = sql.SQL(
        "SELECT a.fid, z.geom {attributes} FROM {layer} AS a CROSS JOIN LATERAL"
        " (SELECT ST_Transform(ST_Union(CASE WHEN c.geom IS NULL THEN p.zone"
        " ELSE ST_Intersection(p.zone, c.geom) END), {srid}) AS geom FROM"
        " (SELECT ST_Transform(d.geom, {metric}) AS geom, ST_Buffer("
        "ST_Transform(d.geom, {metric}), {distance}, 'quad_segs=16') AS zone"
        " FROM ST_Dump(a.geom) AS d) AS p"
        " LEFT JOIN {cells} AS c ON ST_Intersects(c.geom, p.geom)) AS z"
    ).format(
        attributes=attributes,
        layer=ws.relation(layer),
        srid=sql.Literal(layer.srid),
        metric=sql.Literal(metric),
        distance=sql.Literal(distance),
        cells=ws.relation(cells),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} service areas", context=context
    )


# --- joins by location


def _prepared_join(
    context: RunContext, layer: Vector, join: Vector, *, only: int | None = None
) -> tuple[Workspace, sql.Composable, sql.Composable, Vector]:
    """Return the workspace, the first layer, its shape, and the other layer."""
    ws = Workspace.of(context)
    source, shape = r.usable(ws, context, layer)
    other = r.aligned(ws, context, join, layer.srid, valid=True, only=only, what="join")
    return ws, source, shape, other


@tools.tool(
    "join_by_location",
    "Join by location",
    inputs=[LAYER, JOIN],
    outputs=[r.RESULT],
    params=[
        r.relation_param(),
        Param(
            "matches",
            "choice",
            "first",
            choices=("first", "all"),
            help="With several matches: use the one with the lowest id, or make a"
            " copy of the feature for each",
        ),
        JOIN_FIELDS,
        PREFIX,
        KEEP,
    ],
)
def join_by_location(
    context: RunContext,
    layer: Vector,
    join: Vector,
    relation: str,
    matches: str,
    join_fields: str,
    prefix: str,
    keep_unmatched: bool,
) -> Vector:
    """Add the attributes of features that a feature touches, contains and so on.

    Neighbouring polygons that only share a border also intersect; use "within",
    "overlaps" or "Join by largest overlap" to avoid such matches.
    """
    ws, source, shape, other = _prepared_join(context, layer, join)
    attributes, names = ws.attributes(layer, "a")
    joined, _ = r.chosen_attributes(ws, other, "o", join_fields, names, prefix)
    exclude = r.itself(layer, join)
    query = sql.SQL(
        "SELECT a.fid, a.geom {attributes} {joined} FROM {source}"
        " {kind} JOIN LATERAL (SELECT o.* FROM {other} AS o WHERE {relation} {skip}"
        " {limit}) AS o ON true"
    ).format(
        attributes=attributes,
        joined=joined,
        source=source,
        kind=sql.SQL("LEFT" if keep_unmatched else ""),
        other=ws.relation(other),
        relation=sql.SQL(r.RELATIONS[relation]).format(a=shape, o=sql.SQL("o.geom")),
        skip=sql.SQL("AND NOT ({})").format(exclude) if exclude else sql.SQL(""),
        limit=sql.SQL("ORDER BY o.fid LIMIT 1" if matches == "first" else ""),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} joined", context=context
    )


_STATISTICS: dict[str, LiteralString] = {
    "sum": "sum({})",
    "mean": "avg({})::double precision",
    "minimum": "min({})",
    "maximum": "max({})",
    "median": "percentile_cont(0.5) WITHIN GROUP (ORDER BY ({})::double precision)",
    "standard deviation": "stddev_samp(({})::double precision)",
    "distinct": "count(DISTINCT {})",
}


@tools.tool(
    "join_by_location_summary",
    "Join by location summary",
    inputs=[LAYER, JOIN],
    outputs=[r.RESULT],
    params=[
        r.relation_param(),
        Param(
            "join_fields",
            "text",
            "",
            help=f"{r.FIELDS_HELP}, of the join layer; only counts if empty",
        ),
        Param(
            "statistics",
            "text",
            "sum, mean",
            help=f"Separated by commas; available: {', '.join(_STATISTICS)}",
        ),
        KEEP,
    ],
)
def join_by_location_summary(
    context: RunContext,
    layer: Vector,
    join: Vector,
    relation: str,
    join_fields: str,
    statistics: str,
    keep_unmatched: bool,
) -> Vector:
    """Add the number of matching features and statistics of their fields.

    The new fields are "count" and one for each field and statistic, such as
    "population_sum". Empty values are left out of the statistics.
    """
    ws, source, shape, other = _prepared_join(context, layer, join)
    exclude = r.itself(layer, join)
    wanted = [s.lower() for s in r.field_names(statistics)]
    for statistic in wanted:
        if statistic not in _STATISTICS:
            raise ToolError(
                f'Unknown statistic "{statistic}"; available: {", ".join(_STATISTICS)}'
            )
    aggregates: list[sql.Composable] = [sql.SQL("count(*) AS n")]
    values: dict[str, sql.Composable] = {"count": sql.SQL("s.n")}
    for name in r.field_names(join_fields):
        column = ws.column(other, name)
        for statistic in wanted:
            if statistic in ("minimum", "maximum"):
                if column.kind in ("boolean", "other"):
                    raise ToolError(f'"{name}" has no {statistic}')
            elif statistic != "distinct" and not column.is_number:
                raise ToolError(f'"{name}" does not hold numbers')
            alias = sql.Identifier(f"s{len(aggregates)}")
            value = r.comparable(column, identifier("o", name))
            aggregates.append(
                sql.SQL("{} AS {}").format(
                    sql.SQL(_STATISTICS[statistic]).format(value), alias
                )
            )
            values[f"{name}_{statistic.replace(' ', '_')}"] = sql.SQL("s.{}").format(
                alias
            )
    attributes, names = ws.attributes(layer, "a")
    query = sql.SQL(
        "SELECT a.fid, a.geom {attributes} {values} FROM {source}"
        " CROSS JOIN LATERAL (SELECT {aggregates} FROM {other} AS o"
        " WHERE {relation} {skip}) AS s WHERE {keep}"
    ).format(
        attributes=attributes,
        values=r.new_columns(values, names),
        source=source,
        aggregates=sql.SQL(", ").join(aggregates),
        other=ws.relation(other),
        relation=sql.SQL(r.RELATIONS[relation]).format(a=shape, o=sql.SQL("o.geom")),
        skip=sql.SQL("AND NOT ({})").format(exclude) if exclude else sql.SQL(""),
        keep=sql.SQL("true" if keep_unmatched else "s.n > 0"),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} joined", context=context
    )


@tools.tool(
    "join_by_nearest",
    "Join by nearest",
    inputs=[LAYER, JOIN],
    outputs=[r.RESULT],
    params=[NEIGHBOURS, MAXIMUM, JOIN_FIELDS, PREFIX, KEEP],
)
def join_by_nearest(
    context: RunContext,
    layer: Vector,
    join: Vector,
    neighbours: int,
    maximum_distance: float | None,
    join_fields: str,
    prefix: str,
    keep_unmatched: bool,
) -> Vector:
    """Add the attributes of the nearest feature, and the distance in metres.

    With more than one neighbour the result has a copy of the feature for each.
    If both inputs are the same layer, a feature is not its own neighbour.
    """
    ws, _, other, source = _nearest(
        context,
        layer,
        join,
        neighbours=neighbours,
        maximum=maximum_distance,
        keep=keep_unmatched,
    )
    attributes, names = ws.attributes(layer, "a")
    joined, more = r.chosen_attributes(ws, other, "o", join_fields, names, prefix)
    distance = r.new_columns({"distance": sql.SQL("o._near_distance")}, names + more)
    return ws.create_vector(
        sql.SQL("SELECT a.fid, a.geom {} {} {} {}").format(
            attributes, joined, distance, source
        ),
        srid=layer.srid,
        name=f"{layer.name} joined",
        context=context,
    )


def _shared(space: r.Space, shape: sql.Composable, dimension: int) -> sql.Composable:
    """Return the size of the part of ``o`` inside ``a``: metres, or their square."""
    part = sql.SQL("ST_CollectionExtract(ST_Intersection({}, o.geom), {})").format(
        shape, sql.Literal(dimension + 1)
    )
    return space.area(part) if dimension == r.POLYGONS else space.length(part)


@tools.tool(
    "join_by_largest_overlap",
    "Join by largest overlap",
    inputs=[
        Port("layer", "vector", help="Polygons or lines"),
        Port("join", "vector", help="Polygons that the values come from"),
    ],
    outputs=[r.RESULT],
    params=[JOIN_FIELDS, PREFIX, KEEP],
)
def join_by_largest_overlap(
    context: RunContext,
    layer: Vector,
    join: Vector,
    join_fields: str,
    prefix: str,
    keep_unmatched: bool,
) -> Vector:
    """Add the attributes of the polygon that covers most of each feature.

    The field "overlap" has the shared area in square metres, or the shared
    length in metres for lines. With equal overlaps the lower id is used.
    """
    r.require(layer, r.LINES, r.POLYGONS, what="layer")
    ws, source, shape, other = _prepared_join(context, layer, join, only=r.POLYGONS)
    space = r.Space.of(ws, layer.srid)
    attributes, names = ws.attributes(layer, "a")
    joined, more = r.chosen_attributes(ws, other, "o", join_fields, names, prefix)
    exclude = r.itself(layer, join)
    query = sql.SQL(
        "SELECT a.fid, a.geom {attributes} {joined} {overlap} FROM {source}"
        " {kind} JOIN LATERAL (SELECT c.* FROM (SELECT o.*,"
        " CASE WHEN ST_Dimension({shape}) = 2 THEN {area} ELSE {length} END"
        " AS _overlap FROM {other} AS o"
        " WHERE ST_Intersects(o.geom, {shape}) {skip}) AS c WHERE c._overlap > 0"
        " ORDER BY c._overlap DESC, c.fid LIMIT 1) AS o ON true"
    ).format(
        attributes=attributes,
        joined=joined,
        overlap=r.new_columns({"overlap": sql.SQL("o._overlap")}, names + more),
        source=source,
        kind=sql.SQL("LEFT" if keep_unmatched else ""),
        shape=shape,
        area=_shared(space, shape, r.POLYGONS),
        length=_shared(space, shape, r.LINES),
        other=ws.relation(other),
        skip=sql.SQL("AND NOT ({})").format(exclude) if exclude else sql.SQL(""),
    )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} joined", context=context
    )


# --- polygons and what is in them

POLYGONS = Port("layer", "vector", help="Polygons to add the fields to")


def _in_polygons(
    context: RunContext,
    layer: Vector,
    other: Vector,
    only: int | None,
    fields: Mapping[str, sql.Composable],
    *,
    size: sql.Composable | None = None,
    where: LiteralString = "true",
    params: Mapping[str, Any] | None = None,
) -> Vector:
    """Add statistics of the features of another layer that meet each polygon.

    The SQL can use ``p.geom`` for the polygon, ``o`` for the other feature and
    ``m.size`` for a value that is calculated once for each pair.

    Args:
        context: Context of the run.
        layer: Polygons.
        other: Layer to summarize.
        only: Dimension of its features.
        fields: Aggregates by field name.
        size: Makes ``m.size``.
        where: Further condition for a pair.
        params: Values for the query.
    """
    r.require(layer, r.POLYGONS, what="layer")
    ws = Workspace.of(context)
    source, shape = r.usable(ws, context, layer, only=r.POLYGONS)
    other = r.aligned(ws, context, other, layer.srid, valid=True, only=only)
    attributes, names = ws.attributes(layer, "a")
    aliases = [sql.Identifier(f"s{i}") for i in range(len(fields))]
    query = sql.SQL(
        "SELECT a.fid, a.geom {attributes} {values} FROM {source}"
        " CROSS JOIN LATERAL (SELECT {shape} AS geom OFFSET 0) AS p"
        " CROSS JOIN LATERAL (SELECT {aggregates} FROM {other} AS o"
        " CROSS JOIN LATERAL (SELECT {size} AS size OFFSET 0) AS m"
        " WHERE ST_Intersects(o.geom, p.geom) AND {where}) AS s"
    ).format(
        attributes=attributes,
        values=r.new_columns(
            {
                name: sql.SQL("s.{}").format(alias)
                for name, alias in zip(fields, aliases, strict=True)
            },
            names,
        ),
        source=source,
        shape=shape,
        aggregates=sql.SQL(", ").join(
            sql.SQL("{} AS {}").format(value, alias)
            for value, alias in zip(fields.values(), aliases, strict=True)
        ),
        other=ws.relation(other),
        size=size or sql.SQL("0"),
        where=sql.SQL(where),
    )
    return ws.create_vector(
        query, params, srid=layer.srid, name=f"{layer.name} summary", context=context
    )


_NOT_ON_BORDER: LiteralString = "NOT ST_Touches(o.geom, p.geom)"


@tools.tool(
    "count_points_in_polygons",
    "Count points in polygons",
    inputs=[POLYGONS, Port("points", "vector", help="Points to count")],
    outputs=[r.RESULT],
    params=[
        Param(
            "weight_field",
            "field",
            None,
            help="Number field of the points; its sum is added as well",
        )
    ],
)
def count_points_in_polygons(
    context: RunContext, layer: Vector, points: Vector, weight_field: str | None
) -> Vector:
    """Add the number of points in each polygon, and the sum of a field.

    The fields are "point_count" and "point_sum". Points exactly on a border are
    not counted. A feature with several points counts once if any of them is
    inside.
    """
    ws = Workspace.of(context)
    fields: dict[str, sql.Composable] = {"point_count": sql.SQL("count(*)")}
    if weight_field:
        r.number_column(ws, points, weight_field)
        fields["point_sum"] = sql.SQL("coalesce(sum({}), 0)").format(
            identifier("o", weight_field)
        )
    return _in_polygons(context, layer, points, r.POINTS, fields, where=_NOT_ON_BORDER)


@tools.tool(
    "sum_line_lengths_in_polygons",
    "Sum line lengths in polygons",
    inputs=[POLYGONS, Port("lines", "vector", help="Lines to measure")],
    outputs=[r.RESULT],
)
def sum_line_lengths_in_polygons(
    context: RunContext, layer: Vector, lines: Vector
) -> Vector:
    """Add the length of all lines in each polygon, and their number.

    The fields are "line_length" in metres, of the parts inside, and
    "line_count". Lines along a border count for the polygons on both sides.
    """
    space = r.Space.of(Workspace.of(context), layer.srid)
    size = space.length(
        sql.SQL("ST_CollectionExtract(ST_Intersection(o.geom, p.geom), 2)")
    )
    fields: dict[str, sql.Composable] = {
        "line_length": sql.SQL("coalesce(sum(m.size), 0)"),
        "line_count": sql.SQL("count(*) FILTER (WHERE m.size > 0)"),
    }
    return _in_polygons(context, layer, lines, r.LINES, fields, size=size)


@tools.tool(
    "sum_areas_in_polygons",
    "Sum areas in polygons",
    inputs=[POLYGONS, Port("areas", "vector", help="Polygons to measure")],
    outputs=[r.RESULT],
)
def sum_areas_in_polygons(context: RunContext, layer: Vector, areas: Vector) -> Vector:
    """Add the area of each polygon that another polygon layer covers.

    The fields are "covered_area" in square metres and "area_count", the number
    of polygons there. Where these overlap each other, the area counts once.
    """
    space = r.Space.of(Workspace.of(context), layer.srid)
    covered = space.area(
        sql.SQL("ST_CollectionExtract(ST_Intersection(ST_Union(o.geom), p.geom), 3)")
    )
    fields: dict[str, sql.Composable] = {
        "covered_area": sql.SQL("coalesce({}, 0)").format(covered),
        "area_count": sql.SQL("count(*)"),
    }
    return _in_polygons(context, layer, areas, r.POLYGONS, fields, where=_NOT_ON_BORDER)


@tools.tool(
    "collect_values_in_polygons",
    "Collect values in polygons",
    inputs=[POLYGONS, Port("features", "vector", help="Features with the values")],
    outputs=[r.RESULT],
    params=[
        Param("value_field", "field", help="Field of the second layer"),
        Param("separator", "text", ", ", help="Text between the values"),
        Param("repeat", "boolean", False, help="List equal values again"),
    ],
)
def collect_values_in_polygons(
    context: RunContext,
    layer: Vector,
    features: Vector,
    value_field: str,
    separator: str,
    repeat: bool,
) -> Vector:
    """Add a list of the values that features inside each polygon have.

    The field has the name of the value field and "_values". Values are sorted
    as text; empty ones are left out. Features that only touch the border do not
    count.
    """
    ws = Workspace.of(context)
    value = _as_text(ws, features, "o", value_field)
    listed = sql.SQL(
        "string_agg({v}, %(separator)s::text ORDER BY {v})"
        if repeat
        else "string_agg(DISTINCT {v}, %(separator)s::text ORDER BY {v})"
    ).format(v=value)
    return _in_polygons(
        context,
        layer,
        features,
        None,
        {f"{value_field}_values": listed},
        where=_NOT_ON_BORDER,
        params={"separator": separator},
    )


@tools.tool(
    "polygon_neighbours",
    "Polygon neighbours",
    inputs=[Port("layer", "vector", help="Polygons")],
    outputs=[TABLE],
    params=[
        Param(
            "name_field",
            "field",
            None,
            help="Field whose values are listed next to the ids",
        ),
        Param(
            "corners",
            "boolean",
            True,
            help="Also list polygons that only touch at a point",
        ),
    ],
)
def polygon_neighbours(
    context: RunContext, layer: Vector, name_field: str | None, corners: bool
) -> Table:
    """List the polygons that touch each other, with the length of their border.

    Each pair is listed in both directions. The length is in metres; it is 0 for
    polygons that only touch at a corner. Overlapping polygons also count as
    neighbours. Neighbours whose borders do not match exactly have a length that
    is too short: use "Clean coverage" first.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    names: sql.Composable = sql.SQL("")
    if name_field:
        ws.column(layer, name_field)
        names = sql.SQL(", {} AS feature_name, {} AS neighbour_name").format(
            identifier("a", name_field), identifier("o", name_field)
        )
    layer = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    border = sql.SQL(
        "ST_CollectionExtract("
        "ST_Intersection(ST_Boundary(a.geom), ST_Boundary(o.geom)), 2)"
    )
    return ws.create_table(
        sql.SQL(
            "SELECT a.fid AS feature_id, o.fid AS neighbour_id {names},"
            " b.size AS border_length FROM {layer} AS a"
            " JOIN {layer} AS o ON o.fid <> a.fid AND ST_Intersects(a.geom, o.geom)"
            " CROSS JOIN LATERAL (SELECT {length} AS size OFFSET 0) AS b"
            " WHERE b.size > 0 OR {other} ORDER BY 1, 2"
        ).format(
            names=names,
            layer=ws.relation(layer),
            length=space.length(border),
            other=sql.SQL(
                "true" if corners else "ST_Relate(a.geom, o.geom, 'T********')"
            ),
        ),
        name=f"{layer.name} neighbours",
    )
