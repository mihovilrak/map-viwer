"""Spatial statistics: more ways to group features, and links between them."""

from __future__ import annotations

import re

import numpy as np
from psycopg import sql
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import Delaunay, QhullError, cKDTree
from sklearn.cluster import KMeans

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _relations as r
from mapviewer.library._fields import RESULT as ROWS_RESULT
from mapviewer.library._fields import ROWS, SEED, Rows, random_seed
from mapviewer.library._models import Numbers
from mapviewer.library._raster import CRS, store_shapes
from mapviewer.library._shapes import (
    LAYER,
    RESULT,
    check_type,
    metric_of,
    transformed,
)
from mapviewer.library.data_clusters import (
    _COMPARING,
    CLUSTER_FIELDS,
    _add,
    _centres,
    _comparable,
    _log_clusters,
)
from mapviewer.library.feature_preparation import NUMBER_FIELDS, number_fields
from mapviewer.library.spatial_clusters import _add_clusters, _usable
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

# --- by their shapes

RELATIONS = {
    "share a border": "****1****",
    "borders touch only": "F***T****",
    "overlap": "T********",
}
OWN = "own pattern"


@tools.tool(
    "cluster_by_relation",
    "Cluster by relation",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "relation",
            "choice",
            "share a border",
            choices=(*RELATIONS, OWN),
            help="How two features have to lie to be in one group. Share a border:"
            " polygons with a common line, not only a corner; borders touch"
            " only: a common point is enough, but they must not overlap; overlap: with"
            " a common part inside",
        ),
        Param(
            "pattern",
            "text",
            "",
            help='For "own pattern": nine characters of the DE-9IM, such as ****1****;'
            " T for any common part, F for none, 0, 1 or 2 for its dimension, * for"
            " anything",
        ),
    ],
)
def cluster_by_relation(
    context: RunContext, layer: Vector, relation: str, pattern: str
) -> Table:
    """Group features that are connected in a certain way, directly or through others.

    For example, all countries that can be reached over land borders. A chain of
    features is one group, however long it is. A feature without such a connection is a
    group of its own.

    ``cluster`` is the number of the group, starting at 1 for the largest one, and
    ``cluster_size`` how many features it has. Tiny gaps between polygons separate them:
    repair the borders first, or use "Cluster within distance", which with a distance of
    0 also groups all features that touch or overlap in any way.
    """
    ws = Workspace.of(context)
    _usable(ws, layer)
    matrix = RELATIONS.get(relation) or pattern.strip().upper()
    if not re.fullmatch(r"[TF012*]{9}", matrix, re.ASCII):
        raise ToolError(
            "pattern: write nine characters, each of them T, F, 0, 1, 2 or *, for"
            " example ****1****"
        )
    if re.fullmatch(r"[F*]{2}.[F*]{2}....", matrix):
        raise ToolError(
            "pattern: it also fits features that are apart; use T, 0, 1 or 2 for one of"
            " the characters 1, 2, 4 and 5"
        )
    result, _ = _add_clusters(
        context,
        layer,
        sql.SQL("ST_ClusterRelateWin(s.geom, {})").format(sql.Literal(matrix)),
        metric=False,
    )
    return result


# --- links

_MOST_PLACES = 200_000


@tools.tool(
    "minimum_spanning_tree",
    "Minimum spanning tree",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=0,
            maximum=1e8,
            help="Leave out links that are longer than this, in metres, which divides"
            " the tree into groups; empty for one tree",
        )
    ],
)
def minimum_spanning_tree(
    context: RunContext, layer: Vector, maximum_distance: float | None
) -> Vector:
    """Connect all features with straight lines that are as short as possible in total.

    There is exactly one way from each feature to every other one, as in the shortest
    network of cables without extra junctions. Features are connected at their centre
    (centroid).

    The lines have the ids of both features in ``from_id`` and ``to_id``, and
    ``distance`` in metres. Features at the same place need no line; only the one with
    the lowest id gets links. Several trees can be as short; one of them is used. At
    most 200,000 features.
    """
    t, fids, xy = _centres(context, layer, _MOST_PLACES)
    places, first = np.unique(xy, axis=0, return_index=True)
    if len(places) < 2:
        raise ToolError("At least two features at different places are needed")
    if left := len(xy) - len(places):
        context.log(f"{left} features are at the same place as another one")
    context.progress(0.2)
    one, two = _tree(places)
    length = np.linalg.norm(places[one] - places[two], axis=1)
    if maximum_distance is not None:
        short = length <= maximum_distance
        one, two, length = one[short], two[short], length[short]
        if not len(one):
            raise ToolError("All links are longer than the maximum distance")
    a, b = fids[first[one]], fids[first[two]]
    a, b = np.minimum(a, b), np.maximum(a, b)
    ws = t.ws
    metric = metric_of(context, layer)
    context.log(f"{len(one):,} links with {float(length.sum()):,.6g} m in total")
    centre = transformed(sql.SQL("t.geom"), layer.srid, metric)
    points = {
        fid: [x, y]
        for fid, x, y in r.fetch(
            ws,
            sql.SQL(
                "SELECT s.fid, ST_X(s.p), ST_Y(s.p) FROM (SELECT t.fid,"
                " ST_Centroid({}) AS p FROM {} AS t WHERE NOT ST_IsEmpty(t.geom)) AS s"
            ).format(centre, ws.relation(layer)),
        )
    }
    order = np.lexsort((b, a))
    rows = [
        (
            {"type": "LineString", "coordinates": [points[p], points[q]]},
            p,
            q,
            away,
        )
        for p, q, away in zip(
            a[order].tolist(), b[order].tolist(), length[order].tolist(), strict=True
        )
    ]
    shapes = store_shapes(
        ws,
        context,
        CRS.from_epsg(metric),
        [
            ("from_id", "integer"),
            ("to_id", "integer"),
            ("distance", "double precision"),
        ],
        rows,
        name="tree",
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT s.fid, {} AS geom, s.from_id, s.to_id, s.distance FROM {} AS s"
        ).format(
            transformed(sql.SQL("s.geom"), metric, layer.srid), ws.relation(shapes)
        ),
        srid=layer.srid,
        name=f"{r.label(layer, 'Layer')} spanning tree",
        context=context,
    )


def _tree(places: Numbers) -> tuple[Numbers, Numbers]:
    """Return both ends of the links of the shortest tree between different places.

    All of them are edges of the Delaunay triangles.
    """
    count = len(places)
    middle = places - places.mean(axis=0)
    spread, axes = np.linalg.eigh(middle.T @ middle)
    order = np.argsort(middle @ axes[:, 1], kind="stable")
    row = order[:-1], order[1:]
    if count == 2 or spread[0] <= 1e-18 * spread[1]:
        return row
    try:
        triangles = Delaunay(middle)
    except QhullError:
        return row
    corners = triangles.simplices
    edges = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    if len(triangles.coplanar):
        # Points that are nearly the same as another one are in no triangle.
        edges = np.concatenate([edges, triangles.coplanar[:, [0, 2]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    length = np.linalg.norm(places[edges[:, 0]] - places[edges[:, 1]], axis=1)
    graph = coo_matrix((length, (edges[:, 0], edges[:, 1])), (count, count))
    found = csgraph.minimum_spanning_tree(graph.tocsr()).tocoo()
    return found.row, found.col


# --- groups of points and rows


def _numbered(labels: Numbers) -> tuple[Numbers, Numbers]:
    """Number groups by their size, from 1; and return the size for each row.

    Rows whose label is below 0 are in no group and get 0. Of groups with the same
    size, the one with the first row comes first.
    """
    used, first, place, counts = np.unique(
        labels, return_index=True, return_inverse=True, return_counts=True
    )
    counts = np.where(used < 0, 0, counts)
    order = np.lexsort((first, -counts))
    numbers = np.empty(len(used), np.int64)
    numbers[order] = np.arange(1, len(used) + 1)
    numbers[used < 0] = 0
    return numbers[place], counts[place]


LOCATION, VALUES = "location", "fields"
_MOST_LINKED = 10_000


@tools.tool(
    "hierarchical_clustering",
    "Hierarchical clustering",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "compare_by",
            "choice",
            LOCATION,
            choices=(LOCATION, VALUES),
            help="Group features that are close together, or that have similar values",
        ),
        NUMBER_FIELDS,
        Param(
            "method",
            "choice",
            "ward",
            choices=("ward", "average", "complete", "single"),
            help="Distance of two groups: ward, the growth of their spread, gives"
            " compact groups; average, the mean of all pairs; complete, the farthest"
            " pair; single, the nearest pair, which gives long chains",
        ),
        Param(
            "clusters",
            "integer",
            5,
            minimum=1,
            maximum=10_000,
            help="How many groups to make, if there is no distance",
        ),
        Param(
            "distance",
            "number",
            None,
            minimum=0,
            maximum=1e12,
            help="Join groups up to this distance instead of a number of groups: in"
            " metres for locations, in standard deviations for fields",
        ),
    ],
)
def hierarchical_clustering(
    context: RunContext,
    layer: Vector,
    compare_by: str,
    fields: str,
    method: str,
    clusters: int,
    distance: float | None,
) -> Table:
    """Group features step by step: the two closest ones first, then groups of them.

    This gives a tree, which is cut either where the wanted number of groups is left, or
    at a distance. Unlike k-means, the same data always give the same groups, and a
    distance can be used if the number is not known.

    - ``cluster`` is the number of the group, starting at 1 for the largest one, and
      ``cluster_size`` how many features it has.
    - Locations are those of the centres (centroids). Fields are brought to the same
      spread first; features with an empty field are left without a group.
    - With "ward", the distance of two single features is that between them, and that of
      larger groups grows with their size.
    - At most 10,000 features.
    """
    if compare_by == LOCATION:
        t, fids, x = _centres(context, layer, _MOST_LINKED)
    else:
        names = [
            f'"{name.replace(chr(34), chr(34) * 2)}"'
            for name in number_fields(Rows(context, layer), fields)
        ]
        t, fids, x = _comparable(
            context, layer, ", ".join(names), "", "leave out", _MOST_LINKED
        )
    if len(x) < 2:
        raise ToolError("At least two features are needed")
    context.progress(0.2)
    tree = linkage(x, method)
    if distance is None:
        if clusters > len(x):
            raise ToolError(f"{len(x)} features are too few for {clusters} clusters")
        # Merging the closest groups first, until enough of them are left.
        labels = _cut(tree, len(x), len(x) - clusters)
    else:
        labels = fcluster(tree, distance, "distance")
    number, size = _numbered(labels)
    _log_clusters(context, number)
    return _add(t, fids, CLUSTER_FIELDS, [number, size], "clusters")


def _cut(tree: Numbers, count: int, steps: int) -> Numbers:
    """Return the group of each row after a number of steps of a tree."""
    joined = tree[:steps, :2].astype(np.int64)
    places = np.arange(count, count + steps)
    graph = coo_matrix(
        (np.ones(2 * steps), (np.repeat(places, 2), joined.ravel())),
        (count + steps, count + steps),
    )
    _, labels = csgraph.connected_components(graph, directed=False)
    return labels[:count]


@tools.tool(
    "k_means_on_attributes",
    "K-means on attributes",
    inputs=[ROWS],
    outputs=[ROWS_RESULT],
    params=[
        Param(
            "clusters",
            "integer",
            5,
            minimum=1,
            maximum=1000,
            help="How many groups to make",
        ),
        *_COMPARING,
        SEED,
    ],
)
def k_means_on_attributes(
    context: RunContext,
    rows: Table,
    clusters: int,
    fields: str,
    category_fields: str,
    missing: str,
    seed: int | None,
) -> Table:
    """Divide rows into a set number of groups with similar values.

    Every row gets the group whose average is closest to its own values. The location of
    features plays no part. All fields are brought to the same spread first, so that
    large numbers do not count more than small ones. The best of ten starts is taken.

    ``cluster`` is the number of the group, starting at 1 for the largest one,
    ``cluster_size`` how many rows it has, and ``distance_to_centre`` how far a row is
    from the average of its group, in standard deviations: rows with high values are not
    typical.

    "Find number of clusters" helps to choose the number, "Gaussian mixture clusters"
    allows groups of other shapes, and "K-means clustering" groups by location. At most
    500,000 rows.
    """
    seed = random_seed(context, seed)
    t, fids, x = _comparable(context, rows, fields, category_fields, missing, 500_000)
    if len(x) < clusters:
        raise ToolError(f"{len(x)} rows are too few for {clusters} clusters")
    different = len(np.unique(x, axis=0))
    if different < clusters:
        context.log(
            f"There are only {different} different rows, so there are fewer clusters",
            "warning",
        )
    with m.learning("The groups cannot be found"):
        model = KMeans(
            min(clusters, different), n_init=10, random_state=seed % m.SEEDS
        ).fit(x)
    away = np.linalg.norm(x - model.cluster_centers_[model.labels_], axis=1)
    number, size = _numbered(model.labels_)
    _log_clusters(context, number)
    return _add(
        t,
        fids,
        [*CLUSTER_FIELDS, ("distance_to_centre", "double precision")],
        [number, size, away],
        "clusters",
    )


_MOST_PAIRS = 20_000_000


@tools.tool(
    "space_time_dbscan",
    "Space-time DBSCAN",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("time_field", "field", help="Field with a date, a time, or a number"),
        Param(
            "distance",
            "number",
            minimum=0,
            maximum=1e8,
            help="Metres; how far to look for other features",
        ),
        Param(
            "time_distance",
            "number",
            1,
            minimum=0,
            maximum=1e12,
            help="How far to look in time: in days, or in the unit of a number field",
        ),
        Param(
            "minimum_features",
            "integer",
            5,
            minimum=1,
            maximum=1_000_000,
            help="Features needed within both distances, including the feature itself",
        ),
    ],
)
def space_time_dbscan(
    context: RunContext,
    layer: Vector,
    time_field: str,
    distance: float,
    time_distance: float,
    minimum_features: int,
) -> Table:
    """Find dense groups of events that are close both in space and in time.

    For example, an outbreak of an illness or a series of burglaries. A feature with
    enough others that are near and happened at about the same time is in a cluster,
    together with all of those. Clusters grow from each such feature to the next, so
    they can move and last longer than the distance in time. Other features belong to no
    cluster, and their fields are empty (Birant and Kut, 2007).

    ``cluster`` is the number of the cluster, starting at 1 for the largest one, and
    ``cluster_size`` how many features it has. Lines and polygons are measured from
    their centre (centroid). Features without a time or a geometry are in no cluster. A
    feature at the edge of two clusters gets the one with the nearest dense feature.
    """
    ws = Workspace.of(context)
    kind = ws.column(layer, time_field).kind
    name = r.identifier("t", time_field)
    if kind in ("date", "datetime"):
        time = sql.SQL(
            "CASE WHEN isfinite({0}) THEN extract(epoch FROM {0}::timestamp)::double"
            " precision / 86400 END"
        ).format(name)
        if kind == "datetime":
            time = sql.SQL(
                "CASE WHEN isfinite({0}) THEN extract(epoch FROM {0})::double precision"
                " / 86400 END"
            ).format(name)
    elif kind == "number":
        time = sql.SQL(
            "CASE WHEN {0}::double precision BETWEEN -1e300 AND 1e300 THEN"
            " {0}::double precision END"
        ).format(name)
    else:
        raise ToolError(f'"{time_field}" does not hold dates, times or numbers')
    times = dict(
        r.fetch(
            ws,
            sql.SQL("SELECT t.fid, {} FROM {} AS t").format(time, ws.relation(layer)),
        )
    )
    t, fids, xy = _centres(context, layer, 1_000_000)
    known = np.array([times[fid] is not None for fid in fids.tolist()])
    if not known.any():
        raise ToolError(f'"{time_field}" has no values')
    if left := int((~known).sum()):
        context.log(f"{left} features have no time and are in no cluster", "warning")
    fids, xy = fids[known], xy[known]
    when = np.array([times[fid] for fid in fids.tolist()], float)
    labels = space_time_groups(
        xy, when, distance, time_distance, minimum_features, _MOST_PAIRS
    )
    number, size = _numbered(labels)
    _log_clusters(context, number)
    return _add(t, fids, CLUSTER_FIELDS, [number, size], "clusters")


def space_time_groups(
    xy: Numbers, when: Numbers, near: float, soon: float, least: int, most: int
) -> Numbers:
    """Return the group of each event, -1 for none.

    Args:
        xy: Places.
        when: Times.
        near: Largest distance in space.
        soon: Largest distance in time.
        least: Events within both that make an event dense, with itself.
        most: Most pairs of events that are possible.

    Raises:
        ToolError: If there are more pairs.
    """
    count = len(xy)
    tree = cKDTree(xy)
    reach = near * (1 + 1e-12)
    if (int(tree.count_neighbors(tree, reach)) - count) / 2 > most:
        raise ToolError(
            "There are too many features within the distance; choose a shorter one"
        )
    pairs = tree.query_pairs(reach, output_type="ndarray")
    pairs = pairs[np.abs(when[pairs[:, 0]] - when[pairs[:, 1]]) <= soon]
    dense = np.bincount(pairs.ravel(), minlength=count) + 1 >= least
    inner = pairs[dense[pairs].all(axis=1)]
    graph = coo_matrix(
        (np.ones(len(inner)), (inner[:, 0], inner[:, 1])), (count, count)
    )
    _, groups = csgraph.connected_components(graph, directed=False)
    labels = np.where(dense, groups, -1)
    # Events at the edge go with the nearest dense one.
    edge = pairs[dense[pairs[:, 0]] != dense[pairs[:, 1]]]
    outer = np.where(dense[edge[:, 0]], edge[:, 1], edge[:, 0])
    core = np.where(dense[edge[:, 0]], edge[:, 0], edge[:, 1])
    away = np.linalg.norm(xy[outer] - xy[core], axis=1)
    order = np.lexsort((core, away))[::-1]
    labels[outer[order]] = groups[core[order]]
    return labels


# --- places with several features


@tools.tool(
    "collect_events",
    "Collect events",
    inputs=[Port("layer", "vector", help="Point layer, such as accidents")],
    outputs=[RESULT],
    params=[
        Param(
            "distance",
            "number",
            0,
            minimum=0,
            maximum=1e6,
            help="Metres; points this close to each other, directly or through others,"
            " are the same place. 0 for exactly the same place",
        ),
        Param(
            "group_field",
            "field",
            None,
            help="Count each value of this field on its own",
        ),
    ],
)
def collect_events(
    context: RunContext, layer: Vector, distance: float, group_field: str | None
) -> Vector:
    """Turn points at the same place into one point with their number.

    The result has a point for each place with ``count``, the number of points there,
    and the value of the group. It shows places with many events, which look like one
    event if points lie on top of each other, and is a good input for "Hot spot analysis
    (Gi*)". With a distance, the new point is in the middle of those it stands for.

    Every point of a multi point counts. The other fields are left out.
    """
    check_type(layer, "point")
    ws = Workspace.of(context)
    _usable(ws, layer)
    metric = metric_of(context, layer) if distance else layer.srid
    order: sql.Composable = sql.SQL("NULL::integer")
    columns: sql.Composable = sql.SQL("")
    names: list[str] = []
    if group_field is not None:
        key = r.identifier("t", group_field)
        order = r.comparable(ws.column(layer, group_field), key)
        names = [group_field]
        columns = sql.SQL(", {} AS {}").format(key, r.identifier(group_field))
    place: sql.Composable = sql.SQL("ST_AsBinary(p.geom)")
    if distance:
        place = sql.SQL(
            "ST_ClusterWithinWin(p.geom, {}) OVER (PARTITION BY p.o)"
        ).format(sql.Literal(float(distance)))
    points = sql.SQL(
        "SELECT t.fid, {} AS o, ST_Force2D(d.geom) AS geom FROM {} AS t"
        " CROSS JOIN LATERAL ST_Dump({}) AS d WHERE ST_Dimension(d.geom) = 0"
        " AND NOT ST_IsEmpty(d.geom)"
    ).format(
        order,
        ws.relation(layer),
        transformed(sql.SQL("t.geom"), layer.srid, metric),
    )
    result = ws.create_vector(
        sql.SQL(
            "SELECT {} AS geom {} {} FROM (SELECT min(s.fid) AS first, count(*) AS n,"
            " ST_Centroid(ST_Collect(s.geom)) AS geom FROM (SELECT p.*, {} AS place"
            " FROM ({}) AS p) AS s GROUP BY s.o, s.place) AS e JOIN {} AS t"
            " ON t.fid = e.first ORDER BY e.first, e.n, e.geom"
        ).format(
            transformed(sql.SQL("e.geom"), metric, layer.srid),
            columns,
            r.new_columns({"count": sql.SQL("e.n::integer")}, names),
            place,
            points,
            ws.relation(layer),
        ),
        srid=layer.srid,
        name=f"{r.label(layer, 'Layer')} events",
        context=context,
    )
    context.log(f"{r.count(ws, result):,} places")
    return result
