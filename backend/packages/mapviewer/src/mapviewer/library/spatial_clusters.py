"""Spatial statistics: groups of features that are close together."""

from __future__ import annotations

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library._shapes import LAYER, RESULT, metric_of, transformed
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools


def _usable(ws: Workspace, layer: Vector) -> int:
    """Return how many features have a geometry.

    Raises:
        ToolError: If there are none.
    """
    [(count,)] = r.fetch(
        ws,
        sql.SQL("SELECT count(*) FROM {} AS a WHERE NOT ST_IsEmpty(a.geom)").format(
            ws.relation(layer)
        ),
    )
    if not count:
        raise ToolError(f"{r.label(layer, 'The input')} has no features")
    return count


def _add_clusters(
    context: RunContext,
    layer: Vector,
    function: sql.Composable,
    *,
    centres: bool = False,
    metric: bool = True,
) -> tuple[Table, int]:
    """Write the number and size of the cluster of each feature to new fields.

    PostGIS numbers clusters in no particular order. Here the largest one is
    number 1; of those with the same size, the one with the lowest id comes first.

    Args:
        context: Context of the run.
        layer: The layer.
        function: Window function on ``s.geom``, which is in metres.
        centres: Use the centre of features instead of their shape.
        metric: Whether the function needs metres; otherwise shapes stay as they are.

    Returns:
        The result and the number of clusters.
    """
    ws = Workspace.of(context)
    system = metric_of(context, layer) if metric else layer.srid
    shape = transformed(sql.SQL("a.geom"), layer.srid, system)
    if centres:
        shape = sql.SQL("ST_Centroid({})").format(shape)
    attributes, names = ws.attributes(layer, "a")
    fields = r.new_names(["cluster", "cluster_size"], names)
    added = r.new_columns(
        {"cluster": sql.SQL("c.cluster"), "cluster_size": sql.SQL("c.size")}, names
    )
    result = ws.create_like(
        layer,
        sql.SQL(
            "WITH found AS (SELECT s.fid, {function} OVER () AS number FROM"
            " (SELECT a.fid, {shape} AS geom FROM {layer} AS a"
            " WHERE NOT ST_IsEmpty(a.geom) ORDER BY a.fid) AS s),"
            " clusters AS (SELECT f.number, count(*)::integer AS size,"
            " row_number() OVER (ORDER BY count(*) DESC, min(f.fid))::integer"
            " AS cluster FROM found AS f WHERE f.number IS NOT NULL GROUP BY 1)"
            " SELECT a.fid, a.geom {attributes} {added} FROM {layer} AS a"
            " LEFT JOIN found AS f ON f.fid = a.fid"
            " LEFT JOIN clusters AS c ON c.number = f.number"
        ).format(
            function=function,
            shape=shape,
            layer=ws.relation(layer),
            attributes=attributes,
            added=added,
        ),
        name=f"{layer.name} clusters",
        context=context,
    )
    number = r.identifier("a", fields[0])
    [(clusters, without)] = r.fetch(
        ws,
        sql.SQL(
            "SELECT coalesce(max({}), 0), count(*) FILTER (WHERE {} IS NULL)"
            " FROM {} AS a"
        ).format(number, number, ws.relation(result)),
    )
    context.log(f"{clusters:,} clusters")
    if without:
        context.log(f"{without:,} features are in no cluster")
    return result, clusters


@tools.tool(
    "dbscan_clustering",
    "DBSCAN clustering",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "distance",
            "number",
            minimum=0,
            help="Metres; how far to look for other features",
        ),
        Param(
            "minimum_features",
            "integer",
            5,
            minimum=1,
            maximum=1_000_000,
            help="Features needed within the distance, including the feature itself",
        ),
    ],
)
def dbscan_clustering(
    context: RunContext, layer: Vector, distance: float, minimum_features: int
) -> Table:
    """Find dense groups of features of any shape, and leave out scattered ones.

    A feature with enough others within the distance is in a cluster, together with
    all of those. Clusters grow from each such feature to the next. Features that are
    not reached belong to no cluster, and their fields are empty.

    ``cluster`` is the number of the cluster, starting at 1 for the largest one, and
    ``cluster_size`` how many features it has. Lines and polygons are measured
    between their closest points. A feature at the edge of two clusters gets one of
    them.
    """
    _usable(Workspace.of(context), layer)
    result, _ = _add_clusters(
        context,
        layer,
        sql.SQL("ST_ClusterDBSCAN(s.geom, {}::double precision, {})").format(
            sql.Literal(distance), sql.Literal(minimum_features)
        ),
    )
    return result


@tools.tool(
    "k_means_clustering",
    "K-means clustering",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "clusters",
            "integer",
            5,
            minimum=1,
            maximum=1000,
            help="How many clusters to make",
        )
    ],
)
def k_means_clustering(context: RunContext, layer: Vector, clusters: int) -> Table:
    """Divide features into a set number of compact groups by their location.

    Every feature gets the cluster whose centre is closest to its own centre
    (centroid). Attributes play no part. The groups are good, but not always the best
    possible ones, and can have very different sizes.

    ``cluster`` is the number of the cluster, starting at 1 for the largest one, and
    ``cluster_size`` how many features it has. There must be at least as many
    features as clusters. If many are at the same place, there can be fewer clusters
    than asked for; the log tells.
    """
    count = _usable(Workspace.of(context), layer)
    if count < clusters:
        raise ToolError(
            f"There are only {count} features with a geometry for {clusters} clusters"
        )
    result, made = _add_clusters(
        context,
        layer,
        sql.SQL("ST_ClusterKMeans(s.geom, {})").format(sql.Literal(clusters)),
        centres=True,
    )
    if made < clusters:
        context.log(
            f"Only {made} clusters were made, because features are at the same place",
            "warning",
        )
    return result


@tools.tool(
    "cluster_within_distance",
    "Cluster within distance",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "distance",
            "number",
            minimum=0,
            help="Metres; largest gap between a feature and the next one",
        )
    ],
)
def cluster_within_distance(
    context: RunContext, layer: Vector, distance: float
) -> Table:
    """Group features that are close to each other, directly or through others.

    A feature belongs to a group if it is within the distance of any of its features,
    so a chain of features is one group, however long it is. A feature without others
    nearby is a group of its own. With a distance of 0, features that touch are
    grouped.

    ``cluster`` is the number of the group, starting at 1 for the largest one, and
    ``cluster_size`` how many features it has. Lines and polygons are measured
    between their closest points.
    """
    _usable(Workspace.of(context), layer)
    result, _ = _add_clusters(
        context,
        layer,
        sql.SQL("ST_ClusterWithinWin(s.geom, {}::double precision)").format(
            sql.Literal(distance)
        ),
    )
    return result
