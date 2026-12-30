"""Machine learning: groups, unusual rows and fewer dimensions, without examples."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from typing import Any

import numpy as np
from psycopg import sql
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN, OPTICS, KMeans
from sklearn.decomposition import NMF
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportChart, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library._fields import (
    FIELDS_HELP,
    REPORT,
    RESULT,
    ROWS,
    SEED,
    Rows,
    random_seed,
)
from mapviewer.library._models import Numbers
from mapviewer.library._raster import Field, add_fields, store_table
from mapviewer.library._shapes import LAYER, metric_of, transformed
from mapviewer.library.feature_preparation import NUMBER_FIELDS, number_fields
from mapviewer.tools import Param, Port, tools

FIELDS = Param(
    "fields",
    "text",
    "",
    help=f"Fields to compare the rows by. {FIELDS_HELP}; if empty, all fields with"
    " numbers, categories or yes and no, except those that look like an id",
)
MISSING = Param(
    "missing",
    "choice",
    "leave out",
    choices=("leave out", "fill in"),
    help="Rows with an empty field: leave them without a result, or fill in the middle"
    " value or the most common category",
)
SHARE = Param(
    "share",
    "number",
    0.05,
    minimum=0.0001,
    maximum=0.5,
    help="Share of the rows to mark as unusual",
)
_COMPARING = (FIELDS, s.CATEGORY_FIELDS, MISSING)


def _comparable(
    context: RunContext,
    rows: Table,
    fields: str,
    category_fields: str,
    missing: str,
    limit: int,
) -> tuple[Rows, Numbers, Numbers]:
    """Read rows with all fields brought to the same spread."""
    t = Rows(context, rows)
    inputs = s.choose_inputs(t, fields, category_fields)
    fids, x = s.read_table(t, inputs, missing=missing, limit=limit)
    context.progress(0.1)
    return t, fids, s.scaled(inputs, x)


def _add(
    t: Rows,
    fids: Numbers,
    fields: Sequence[Field],
    columns: Sequence[Numbers],
    name: str = "",
) -> Any:
    """Store the rows with new fields; NaN and the group 0 become empty."""

    def plain(values: Numbers) -> list[Any]:
        if values.dtype.kind == "i":
            return [v or None for v in values.tolist()]
        if values.dtype.kind == "f":
            return [v if np.isfinite(v) else None for v in values.tolist()]
        return values.tolist()

    return add_fields(
        t.ws,
        t.context,
        t.data,
        fields,
        zip(fids.tolist(), *(plain(c) for c in columns), strict=True),
        name=f"{t.data.name} {name}".strip(),
        geometry=isinstance(t.data, Vector),
    )


# --- groups


@tools.tool(
    "gaussian_mixture_clusters",
    "Gaussian mixture clusters",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "clusters",
            "integer",
            3,
            minimum=1,
            maximum=100,
            help="How many groups to find",
        ),
        *_COMPARING,
        Param(
            "shape",
            "choice",
            "any",
            choices=("any", "the same for all", "along the fields", "round"),
            help="Shape of the clouds: simpler ones need fewer rows",
        ),
        Param(
            "all_probabilities",
            "boolean",
            False,
            help="Add a field with the probability of each group",
        ),
        SEED,
    ],
)
def gaussian_mixture_clusters(
    context: RunContext,
    rows: Table,
    clusters: int,
    fields: str,
    category_fields: str,
    missing: str,
    shape: str,
    all_probabilities: bool,
    seed: int | None,
) -> Table:
    """Divide rows into groups that can overlap and be long, large or small.

    Each group is a cloud with a bell-shaped (normal) distribution in all fields. A row
    gets the group that it most likely comes from: ``cluster`` is its number, 1 for the
    largest one, and ``cluster_probability`` how certain that is, from 0 to 1. Between
    two groups it is about 0.5.

    All fields are brought to the same spread first. Use "Find number of clusters" if
    you do not know how many there are. The best of five starts is taken. At most
    200,000 rows are possible.
    """
    seed = random_seed(context, seed)
    t, fids, x = _comparable(context, rows, fields, category_fields, missing, 200_000)
    if len(x) < max(2, clusters):
        raise ToolError(f"{len(x)} rows are too few for {clusters} clusters")
    kinds = {
        "any": "full",
        "the same for all": "tied",
        "along the fields": "diag",
        "round": "spherical",
    }
    with m.learning("The groups cannot be found"):
        mixture = GaussianMixture(
            clusters,
            covariance_type=kinds[shape],
            n_init=5,
            random_state=seed % m.SEEDS,
        ).fit(x)
        shares = mixture.predict_proba(x)
    if not mixture.converged_:
        context.log("The groups are not quite stable yet", "warning")
    place = shares.argmax(axis=1)
    number = s.by_size(place)
    context.log(f"Rows in each group: {_sizes(number)}")
    new: list[Field] = [
        ("cluster", "integer"),
        ("cluster_probability", "double precision"),
    ]
    columns = [number, shares.max(axis=1)]
    if all_probabilities:
        order = [int(place[number == i][0]) for i in range(1, int(number.max()) + 1)]
        order += [i for i in range(clusters) if i not in order]
        for i, group in enumerate(order, 1):
            new.append((f"p_cluster_{i}", "double precision"))
            columns.append(shares[:, group])
    return _add(t, fids, new, columns)


def _sizes(numbers: Numbers) -> str:
    counts = np.bincount(numbers)[1:]
    text = ", ".join(f"{n:,}" for n in counts[:20])
    return f"{text}, ..." if len(counts) > 20 else text or "none"


def _centres(
    context: RunContext, layer: Vector, limit: int
) -> tuple[Rows, Numbers, Numbers]:
    """Return the ids and centres of the features of a layer, in metres."""
    t = Rows(context, layer)
    centre = sql.SQL("ST_Centroid({})").format(
        transformed(sql.SQL("t.geom"), layer.srid, metric_of(context, layer))
    )
    found = t.query(
        sql.SQL(
            "SELECT s.fid, ST_X(s.p), ST_Y(s.p) FROM (SELECT t.fid, {} AS p FROM {}"
            " AS t WHERE NOT ST_IsEmpty(t.geom)) AS s WHERE ST_X(s.p) IS NOT NULL"
            " ORDER BY s.fid LIMIT {}"
        ).format(centre, t.source, sql.Literal(limit + 1))
    )
    if not found:
        raise ToolError(f"{layer.name or 'The layer'} has no features with a geometry")
    if len(found) > limit:
        raise ToolError(f"This tool can use at most {limit:,} features")
    data = np.array(found, float)
    # Small numbers keep more digits.
    return t, data[:, 0].astype(np.int64), data[:, 1:] - data[:, 1:].mean(axis=0)


CLUSTER_FIELDS: list[Field] = [("cluster", "integer"), ("cluster_size", "integer")]


def _with_size(labels: Numbers) -> tuple[Numbers, Numbers]:
    """Return the numbers of clusters by size, and the size for each row."""
    number = s.by_size(labels)
    sizes = np.bincount(number)
    sizes[0] = 0
    return number, sizes[number]


def _log_clusters(context: RunContext, number: Numbers) -> None:
    context.log(f"{int(number.max()):,} clusters")
    if without := int((number == 0).sum()):
        context.log(f"{without:,} features are in no cluster")


@tools.tool(
    "hdbscan_clustering",
    "HDBSCAN clustering",
    inputs=[LAYER],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "smallest_cluster",
            "integer",
            5,
            minimum=2,
            maximum=10_000,
            help="Fewest features of a cluster",
        ),
        Param(
            "caution",
            "integer",
            None,
            minimum=1,
            maximum=1000,
            help="How many near features, with the feature itself, make a place dense;"
            " more leaves more features out. The same as the smallest cluster if empty",
        ),
        Param(
            "prefer",
            "choice",
            "large clusters",
            choices=("large clusters", "small clusters"),
            help="Which clusters to take if a large one consists of several small ones",
        ),
    ],
)
def hdbscan_clustering(
    context: RunContext,
    layer: Vector,
    smallest_cluster: int,
    caution: int | None,
    prefer: str,
) -> Table:
    """Find dense groups of features, also if some are much denser than others.

    Unlike DBSCAN, no distance has to be chosen: a cluster is a group that stays
    together over a wide range of distances. That finds both the houses of a city and
    those of a village. Features between the groups belong to none, and their fields are
    empty.

    ``cluster`` is the number of the cluster, 1 for the largest one, ``cluster_size``
    how many features it has, and ``cluster_strength`` how much a feature is in the
    middle of it, from 0 to 1. Distances are measured between the centres (centroids) of
    the features. If all features form one single cluster, none is found.

    At most 100,000 features are possible.
    """
    t, fids, places = _centres(context, layer, 100_000)
    if len(places) < smallest_cluster:
        raise ToolError(
            f"{len(places)} features are fewer than the smallest cluster"
            f" ({smallest_cluster})"
        )
    needed = caution or smallest_cluster
    if needed > len(places):
        raise ToolError(f"caution: there are only {len(places)} features")
    context.progress(0.1)
    with m.learning("The clusters cannot be found"):
        found = HDBSCAN(
            min_cluster_size=smallest_cluster,
            min_samples=needed,
            cluster_selection_method="eom" if prefer == "large clusters" else "leaf",
            algorithm="kd_tree",
            copy=True,
        ).fit(places)
    number, size = _with_size(found.labels_)
    _log_clusters(context, number)
    strength = np.where(number > 0, found.probabilities_, np.nan)
    return _add(
        t,
        fids,
        [*CLUSTER_FIELDS, ("cluster_strength", "double precision")],
        [number, size, strength],
        "clusters",
    )


@tools.tool(
    "optics_clustering",
    "OPTICS clustering",
    inputs=[LAYER],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "minimum_features",
            "integer",
            5,
            minimum=2,
            maximum=1000,
            help="Features that a cluster needs, and that make a place dense",
        ),
        Param(
            "method",
            "choice",
            "steep edges",
            choices=("steep edges", "distance"),
            help="Clusters are valleys with steep edges in the reachability, or all"
            " places where it is below a distance, as in DBSCAN",
        ),
        Param(
            "steepness",
            "number",
            0.05,
            minimum=0.001,
            maximum=0.999,
            help="How much the reachability has to fall and rise at the edges of a"
            " cluster, as a share; less finds more clusters",
        ),
        Param(
            "distance",
            "number",
            None,
            minimum=0.001,
            help="Metres; limit for the method with a distance, and otherwise the"
            " furthest that is looked for other features",
        ),
    ],
)
def optics_clustering(
    context: RunContext,
    layer: Vector,
    minimum_features: int,
    method: str,
    steepness: float,
    distance: float | None,
) -> Table:
    """Put features in an order in which near ones follow each other, and find clusters.

    Going from one feature to the nearest unvisited one, the ``reachability`` is the
    distance that is needed, at least the distance to enough neighbours. It is low
    inside of clusters and high between them. Sort by ``cluster_order`` and draw a chart
    of the reachability to see the clusters as valleys.

    ``cluster`` is the number of the cluster, 1 for the largest one, and
    ``cluster_size`` how many features it has; both are empty for features in no
    cluster. The reachability is empty for the first feature, and where nothing is
    within the distance. Distances are measured between the centres (centroids) of the
    features.

    This is slower than HDBSCAN; at most 10,000 features are possible.
    """
    if method == "distance" and distance is None:
        raise ToolError('Enter a distance for the method "distance"')
    t, fids, places = _centres(context, layer, 10_000)
    if len(places) < minimum_features:
        raise ToolError(
            f"{len(places)} features are too few; at least {minimum_features} are"
            " needed"
        )
    context.progress(0.1)
    with m.learning("The clusters cannot be found"):
        found = OPTICS(
            min_samples=minimum_features,
            max_eps=np.inf if distance is None else distance,
            cluster_method="xi" if method == "steep edges" else "dbscan",
            eps=distance if method == "distance" else None,
            xi=steepness,
            algorithm="kd_tree",
        ).fit(places)
    number, size = _with_size(found.labels_)
    _log_clusters(context, number)
    order = np.empty(len(places), np.int64)
    order[found.ordering_] = np.arange(1, len(places) + 1)
    return _add(
        t,
        fids,
        [
            *CLUSTER_FIELDS,
            ("cluster_order", "integer"),
            ("reachability", "double precision"),
        ],
        [number, size, order, found.reachability_],
        "clusters",
    )


@tools.tool(
    "regions_of_similar_neighbours",
    "Regions of similar neighbours",
    inputs=[LAYER],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "regions",
            "integer",
            5,
            minimum=1,
            maximum=10_000,
            help="How many regions to make",
        ),
        *_COMPARING,
        Param(
            "neighbours",
            "choice",
            "touching",
            choices=("touching", "nearest"),
            help="Which features can be in the same region directly: those that touch"
            " or overlap, or the nearest ones, for points",
        ),
        Param(
            "nearest",
            "integer",
            5,
            minimum=1,
            maximum=50,
            help='How many of the nearest features to connect, for "nearest"',
        ),
    ],
)
def regions_of_similar_neighbours(
    context: RunContext,
    layer: Vector,
    regions: int,
    fields: str,
    category_fields: str,
    missing: str,
    neighbours: str,
    nearest: int,
) -> Table:
    """Join neighbouring features with similar values into connected regions.

    Every feature starts as a region of its own. Again and again, the two neighbouring
    regions are joined that lose least: with the smallest growth of the squared
    differences from the average of the region (Ward's method). All fields are brought
    to the same spread first.

    ``region`` is the number of the region, 1 for the one with most features, and
    ``region_size`` how many features it has. Every region is connected. Islands without
    a neighbour cannot be joined, so there can be more regions than you want; the log
    tells. Features without a geometry, or with an empty field, get no region.

    Dissolve the result by ``region`` to get the outlines. At most 50,000 features are
    possible.
    """
    t, fids, x = _comparable(context, layer, fields, category_fields, missing, 50_000)
    pairs = (
        _touching(t, fids)
        if neighbours == "touching"
        else _nearest(context, layer, fids, nearest)
    )
    placed = np.isin(fids, _with_place(t))
    if not placed.any():
        raise ToolError(f"{layer.name or 'The layer'} has no features with a geometry")
    if placed.sum() < regions:
        raise ToolError(
            f"{int(placed.sum())} features are too few for that many regions"
        )
    context.progress(0.3)
    labels = join_regions(x, pairs, regions + int((~placed).sum()), context)
    labels[~placed] = -1
    number, size = _with_size(labels)
    made = int(number.max())
    context.log(f"{made:,} regions; features in each: {_sizes(number)}")
    if made > regions:
        context.log(
            f"There are {made:,} groups of features without a connection, so there"
            f" cannot be only {regions:,} regions",
            "warning",
        )
    return _add(
        t,
        fids,
        [("region", "integer"), ("region_size", "integer")],
        [number, size],
        "regions",
    )


def _with_place(t: Rows) -> list[int]:
    return [
        fid
        for (fid,) in t.query(
            sql.SQL("SELECT t.fid FROM {} AS t WHERE NOT ST_IsEmpty(t.geom)").format(
                t.source
            )
        )
    ]


def _touching(t: Rows, fids: Numbers) -> Numbers:
    """Return pairs of places in a list of features that touch each other."""
    found = t.query(
        sql.SQL(
            "SELECT a.fid, b.fid FROM {source} AS a JOIN {source} AS b"
            " ON a.fid < b.fid AND a.geom && b.geom AND ST_Intersects(a.geom, b.geom)"
            " ORDER BY 1, 2"
        ).format(source=t.source)
    )
    if not found:
        return np.empty((0, 2), np.int64)
    pairs = np.array(found, np.int64)
    pairs = pairs[np.isin(pairs, fids).all(axis=1)]
    return np.searchsorted(fids, pairs)


def _nearest(context: RunContext, layer: Vector, fids: Numbers, count: int) -> Numbers:
    _, placed, places = _centres(context, layer, 1_000_000)
    used = np.isin(placed, fids)
    placed, places = placed[used], places[used]
    if len(places) < 2:
        return np.empty((0, 2), np.int64)
    k = min(count + 1, len(places))
    near = cKDTree(places).query(places, k=k)[1]
    first = np.repeat(np.arange(len(places)), k)
    pairs = np.column_stack([first, near.ravel()])
    pairs = np.unique(np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1), axis=0)
    return np.searchsorted(fids, placed[pairs])


def join_regions(
    values: Numbers,
    pairs: Numbers,
    count: int,
    context: RunContext | None = None,
) -> Numbers:
    """Join neighbouring items until a number of groups is left (Ward's method).

    Args:
        values: Values by item and field.
        pairs: Items that are neighbours.
        count: Wanted number of groups; more are left if they are not connected.
        context: Stops the work if the run is cancelled.

    Returns:
        A number for the group of each item.
    """
    size = len(values)
    means = list(values)
    weights = [1] * size
    near: list[set[int] | None] = [set() for _ in range(size)]
    parent = list(range(size))

    def cost(a: int, b: int) -> float:
        difference = means[a] - means[b]
        share = weights[a] * weights[b] / (weights[a] + weights[b])
        return float(share * (difference @ difference))

    queue = []
    for a, b in pairs.tolist():
        near[a].add(b)  # type: ignore[union-attr]
        near[b].add(a)  # type: ignore[union-attr]
        queue.append((cost(a, b), a, b))
    heapq.heapify(queue)
    left = size
    while queue and left > count:
        _, a, b = heapq.heappop(queue)
        first, second = near[a], near[b]
        if first is None or second is None:
            continue  # one of them is a part of a larger group by now
        if context is not None and left % 1000 == 0:
            context.check_cancelled()
        new = len(means)
        total = weights[a] + weights[b]
        means.append((means[a] * weights[a] + means[b] * weights[b]) / total)
        weights.append(total)
        around = (first | second) - {a, b}
        near[a] = near[b] = None
        near.append(around)
        parent.append(new)
        parent[a] = parent[b] = new
        for other in around:
            others = near[other]
            if others is not None:
                others -= {a, b}
                others.add(new)
                heapq.heappush(queue, (cost(other, new), other, new))
        left -= 1
    # Later groups have higher numbers, so parents are known before their parts.
    top = list(range(len(parent)))
    for item in range(len(parent) - 1, -1, -1):
        if parent[item] != item:
            top[item] = top[parent[item]]
    return np.unique(np.array(top[:size]), return_inverse=True)[1].astype(np.int64)


@tools.tool(
    "find_number_of_clusters",
    "Find number of clusters",
    inputs=[Port("rows", "table", help="Table or layer with the rows to divide")],
    outputs=[REPORT],
    params=[
        *_COMPARING,
        Param(
            "most",
            "integer",
            10,
            minimum=2,
            maximum=50,
            help="Largest number of clusters to try",
        ),
        SEED,
    ],
)
def find_number_of_clusters(
    context: RunContext,
    rows: Table,
    fields: str,
    category_fields: str,
    missing: str,
    most: int,
    seed: int | None,
) -> Report:
    """Divide rows into 2, 3, 4 and more groups, and compare how good the groups are.

    The rows are divided with k-means, with all fields brought to the same spread. The
    *silhouette* compares the distance of each row to its own group with the distance to
    the next one: 1 means clear groups, and about 0 that there are none. The number with
    the highest silhouette is suggested. The *Davies-Bouldin index* is lower for better
    groups. The *spread within the groups* always falls with more groups; look for the
    point from which it hardly falls any more.

    Look at the values around the best one too: often several numbers make sense. At
    most 100,000 rows are possible, and the scores are measured with 5,000 of them.
    """
    seed = random_seed(context, seed) % m.SEEDS
    _, _, x = _comparable(context, rows, fields, category_fields, missing, 100_000)
    different = len(np.unique(x, axis=0))
    if different < 3:
        raise ToolError("At least three different rows are needed")
    highest = min(most, different - 1)
    lines: list[list[Any]] = []
    for count in range(2, highest + 1):
        context.progress(0.1 + 0.9 * (count - 2) / highest)
        with m.learning("The groups cannot be compared"):
            found = KMeans(count, n_init=5, random_state=seed).fit(x)
            chosen = _of_each(found.labels_, 5000, seed)
            lines.append(
                [
                    count,
                    round(float(silhouette_score(x[chosen], found.labels_[chosen])), 6),
                    round(
                        float(davies_bouldin_score(x[chosen], found.labels_[chosen])), 6
                    ),
                    round(float(found.inertia_), 6),
                ]
            )
    best = max(lines, key=lambda line: line[1])
    columns = [
        "clusters",
        "silhouette",
        "Davies-Bouldin index",
        "spread within the groups",
    ]
    return Report(
        {"Suggested number": best[0], "Silhouette": best[1], "Rows": len(x)},
        [ReportTable("Numbers of clusters", columns, lines)],
        [
            ReportChart(
                columns[i],
                "line",
                [line[0] for line in lines],
                {columns[i]: [line[i] for line in lines]},
            )
            for i in (1, 3)
        ],
    )


def _of_each(labels: Numbers, limit: int, seed: int) -> Numbers:
    """Choose rows at random, but at least two of each group if there are two."""
    if len(labels) <= limit:
        return np.arange(len(labels))
    order = np.random.default_rng(seed).permutation(len(labels))
    first = [order[labels[order] == i][:2] for i in np.unique(labels)]
    return np.unique(np.concatenate([order[:limit], *first]))


# --- unusual rows


def _most_unusual(scores: Numbers, share: float) -> Numbers:
    """Mark the share of the rows with the highest scores, at least one."""
    count = max(1, round(share * len(scores)))
    limit = np.sort(scores)[-count]
    # Without any difference, nothing is unusual.
    return (scores >= limit) & (scores > scores.min())


@tools.tool(
    "detect_anomalies",
    "Detect anomalies",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[*_COMPARING, SHARE, SEED],
)
def detect_anomalies(
    context: RunContext,
    rows: Table,
    fields: str,
    category_fields: str,
    missing: str,
    share: float,
    seed: int | None,
) -> Table:
    """Find rows with unusual values or combinations of values, such as typing errors.

    Many random trees divide the rows by random questions (isolation forest). A row that
    is soon alone in its branch is unusual. This looks at all fields together, and does
    not need to know what is normal.

    ``anomaly_score`` goes from 0 to 1: about 0.5 or less is normal, and near 1 is very
    unusual. ``anomaly`` marks the share of the rows with the highest scores, whether
    they are really wrong or not, so look at the scores as well. Use "Detect local
    outliers" for rows that are only unusual in their surroundings.

    At most 200,000 rows are possible.
    """
    seed = random_seed(context, seed)
    t, fids, x = _comparable(context, rows, fields, category_fields, missing, 200_000)
    if len(x) < 2:
        raise ToolError("At least two rows are needed to compare them")
    with m.learning("The rows cannot be compared"):
        forest = IsolationForest(n_estimators=200, random_state=seed % m.SEEDS).fit(x)
        scores = np.clip(-forest.score_samples(x), 0, 1)
    marked = _most_unusual(scores, share)
    context.log(f"{int(marked.sum()):,} rows are marked")
    return _add(
        t,
        fids,
        [("anomaly_score", "double precision"), ("anomaly", "boolean")],
        [scores, marked],
    )


@tools.tool(
    "detect_local_outliers",
    "Detect local outliers",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        *_COMPARING,
        Param(
            "neighbours",
            "integer",
            20,
            minimum=1,
            maximum=500,
            help="How many of the most similar rows to compare each row with; more than"
            " there are rows in a group of errors",
        ),
        SHARE,
    ],
)
def detect_local_outliers(
    context: RunContext,
    rows: Table,
    fields: str,
    category_fields: str,
    missing: str,
    neighbours: int,
    share: float,
) -> Table:
    """Find rows that are far from the rows most similar to them.

    What is normal can differ: a price that is normal in the city may be unusual among
    the villages. Each row is compared with the rows that are most similar to it (local
    outlier factor). All fields are brought to the same spread first.

    ``outlier_score`` is about 1 for normal rows; 2 means that the similar rows are
    twice as far away as they are from each other. ``outlier`` marks the share of the
    rows with the highest scores, whether they are really wrong or not. Many equal rows
    can lead to very high scores.

    At most 50,000 rows are possible.
    """
    t, fids, x = _comparable(context, rows, fields, category_fields, missing, 50_000)
    if len(x) < 3:
        raise ToolError("At least three rows are needed to compare them")
    near = min(neighbours, len(x) - 1)
    if near < neighbours:
        context.log(f"There are only {near} other rows to compare with")
    with m.learning("The rows cannot be compared"):
        found = LocalOutlierFactor(near).fit(x)
    scores = -found.negative_outlier_factor_
    marked = _most_unusual(scores, share)
    context.log(f"{int(marked.sum()):,} rows are marked")
    return _add(
        t,
        fids,
        [("outlier_score", "double precision"), ("outlier", "boolean")],
        [scores, marked],
    )


# --- fewer dimensions


@tools.tool(
    "reduce_to_two_dimensions",
    "Reduce to two dimensions",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        *_COMPARING,
        Param(
            "neighbours",
            "integer",
            30,
            minimum=2,
            maximum=500,
            help="About how many similar rows each row stays close to (perplexity)",
        ),
        SEED,
    ],
)
def reduce_to_two_dimensions(
    context: RunContext,
    rows: Table,
    fields: str,
    category_fields: str,
    missing: str,
    neighbours: int,
    seed: int | None,
) -> Table:
    """Give each row a place in a plane, so that similar rows are close together.

    With many fields nobody can see which rows are alike. Draw a scatter plot of the new
    fields ``axis_1`` and ``axis_2`` to see groups (t-SNE). Only who is next to whom has
    a meaning: the axes have no unit, and the size of groups and the distance between
    them say little. All fields are brought to the same spread first.

    At most 10,000 rows are possible, which take some minutes. There must be more rows
    than neighbours; with few rows, fewer neighbours are used.
    """
    seed = random_seed(context, seed)
    t, fids, x = _comparable(context, rows, fields, category_fields, missing, 10_000)
    if len(x) < 4:
        raise ToolError("At least four rows are needed")
    if x.shape[1] < 2:
        raise ToolError("At least two fields are needed; one field is a line already")
    near = min(neighbours, (len(x) - 1) / 3)
    if near < neighbours:
        context.log(f"Only about {near:.3g} neighbours are used for so few rows")
    with m.learning("The rows cannot be arranged"):
        places = TSNE(perplexity=near, random_state=seed % m.SEEDS).fit_transform(x)
    return _add(
        t,
        fids,
        [("axis_1", "double precision"), ("axis_2", "double precision")],
        [places[:, 0].astype(float), places[:, 1].astype(float)],
    )


@tools.tool(
    "factorize_into_parts",
    "Factorize into parts",
    inputs=[ROWS],
    outputs=[RESULT, Port("parts", "table")],
    params=[
        Param(
            "parts",
            "integer",
            3,
            minimum=1,
            maximum=50,
            help="How many parts to look for; fewer than there are fields",
        ),
        NUMBER_FIELDS,
        Param(
            "same_weight",
            "boolean",
            False,
            help="Divide each field by its highest value first, so that fields with"
            " large numbers do not count more",
        ),
        SEED,
    ],
)
def factorize_into_parts(
    context: RunContext,
    rows: Table,
    parts: int,
    fields: str,
    same_weight: bool,
    seed: int | None,
) -> dict[str, Table]:
    """Explain values that add up by a few parts, such as types of land in a mixture.

    Each row is described as a sum of parts, and each part as a typical mixture of the
    fields. Nothing is ever subtracted (non-negative matrix factorization), so the parts
    can often be named: "forest", "town", "water". It suits amounts and shares, such as
    the spending on different things, or areas of land uses.

    The rows get the fields ``part_1``, ``part_2`` and so on: how much of each part they
    have, in the unit of the fields. The second result is a table with a row for each
    part, and the share of each field in it. The first part is the largest one.

    Negative numbers are not possible, and rows with an empty field are left without
    parts. The log shows how much of the values the parts explain. At most 200,000 rows
    are possible.
    """
    seed = random_seed(context, seed)
    t = Rows(context, rows)
    names = number_fields(t, fields)
    inputs = [m.Input(name) for name in names]
    fids, x = s.read_table(t, inputs, missing="leave out", limit=200_000)
    if (x < 0).any():
        column = int(np.argmax((x < 0).any(axis=0)))
        raise ToolError(
            f'"{names[column]}" has negative numbers, which is not possible'
        )
    if parts > min(x.shape):
        raise ToolError(
            f"{len(x)} rows with {len(names)} fields can have at most {min(x.shape)}"
            " parts"
        )
    if not x.any():
        raise ToolError("All values are 0")
    if same_weight:
        highest = x.max(axis=0)
        x = x / np.where(highest > 0, highest, 1)
    context.progress(0.1)
    with m.learning("The parts cannot be found"):
        model = NMF(
            parts,
            init="nndsvda",
            max_iter=2000,
            random_state=seed % m.SEEDS,
        )
        amounts = model.fit_transform(x)
        mixture = model.components_
    whole = mixture.sum(axis=1)
    amounts, mixture = amounts * whole, mixture / np.where(whole > 0, whole, 1)[:, None]
    order = np.argsort(-amounts.sum(axis=0), kind="stable")
    amounts, mixture = amounts[:, order], mixture[order]
    rest = float(((x - amounts @ mixture) ** 2).sum() / (x**2).sum())
    context.log(f"The parts explain {1 - rest:.1%} of the values")
    result = _add(
        t,
        fids,
        [(f"part_{i}", "double precision") for i in range(1, parts + 1)],
        list(amounts.T),
    )
    table = store_table(
        t.ws,
        [("part", "integer"), *((name, "double precision") for name in names)],
        ((i, *line) for i, line in enumerate(mixture.tolist(), 1)),
        name=f"{rows.name} parts".strip(),
    )
    return {"result": result, "parts": table}
