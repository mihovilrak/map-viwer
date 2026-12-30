"""Spatial statistics: whether features and their values form patterns.

The formulas are those of Cliff and Ord (1981) for Geary's C and join counts, Getis and
Ord (1992) for the general G, and Ripley (1977) with the edge correction of Ohser and
Stoyan (translation) for the K function.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
from psycopg import sql
from scipy import stats
from scipy.spatial import cKDTree

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportChart, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _neighbours as nb
from mapviewer.library import _relations as r
from mapviewer.library._fields import SEED, TABLE, random_seed
from mapviewer.library._raster import store_table
from mapviewer.library._shapes import (
    LAYER,
    RESULT,
    metric_of,
    numeric_field,
    transformed,
)
from mapviewer.library.spatial_autocorrelation import NORMALITY, RANDOMISATION, moran
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

REPORT = Port("result", "report")
CATEGORY = Param("category_field", "field", help="Field with the categories")
ASSUMPTION = Param(
    "assumption",
    "choice",
    RANDOMISATION,
    choices=(RANDOMISATION, NORMALITY),
    help="How the variance is calculated: as if the values were shuffled between the"
    " features, or as if they came from a normal distribution",
)
PERMUTATIONS = Param(
    "permutations",
    "integer",
    999,
    minimum=99,
    maximum=99_999,
    help="How often the values are shuffled; more give a more exact p-value and take"
    " more time",
)


def _pattern(z: float, p: float, above: str, below: str) -> str:
    if p >= 0.05:
        return "No significant pattern"
    return above if z > 0 else below


def _described(found: nb.Neighbours, kind: str, count: int, distance: Any) -> str:
    if kind == nb.NEAREST:
        return f"{min(count, len(found.ids) - 1)} nearest"
    return f"within {distance:g} m" if kind == nb.WITHIN else kind


def _about(found: nb.Neighbours, *settings: Any) -> dict[str, Any]:
    """Return what the reports say about the neighbours."""
    return {
        "Neighbourhood": _described(found, *settings),
        "Neighbours on average": float(found.counts.mean()),
        "Features used": len(found.ids),
        "Features without neighbours": int((found.counts == 0).sum()),
    }


def weight_sums(
    found: nb.Neighbours, weights: nb.Numbers
) -> tuple[float, float, float]:
    """Return S0, S1 and S2 of Cliff and Ord for the weight of each pair."""
    n = len(found.ids)
    keys = found.first * n + found.second
    back = found.second * n + found.first
    at = np.minimum(np.searchsorted(keys, back), len(keys) - 1)
    reverse = np.where(keys[at] == back, weights[at], 0.0)
    out = np.bincount(found.first, weights=weights, minlength=n)
    into = np.bincount(found.second, weights=weights, minlength=n)
    return (
        float(weights.sum()),
        float((weights * (weights + reverse)).sum()),
        float(((out + into) ** 2).sum()),
    )


# --- one field


def geary(found: nb.Neighbours, assumption: str) -> tuple[float, float]:
    """Return Geary's C and its variance; it is expected to be 1.

    The weights of the neighbours of a feature add up to 1.
    """
    n = len(found.ids)
    z = found.scores()
    weights = 1 / found.counts[found.first]
    s0, s1, s2 = weight_sums(found, weights)
    apart = (z[found.first] - z[found.second]) ** 2
    index = (n - 1) / n * float((weights * apart).sum()) / (2 * s0)
    if assumption == NORMALITY:
        above = (2 * s1 + s2) * (n - 1) - 4 * s0 * s0
        return index, above / (2 * (n + 1) * s0 * s0)
    kurtosis = float((z**4).mean())
    variance = (
        (n - 1) * s1 * (n * n - 3 * n + 3 - (n - 1) * kurtosis)
        - (n - 1) * s2 * (n * n + 3 * n - 6 - (n * n - n + 2) * kurtosis) / 4
        + s0 * s0 * (n * n - 3 - (n - 1) ** 2 * kurtosis)
    ) / (n * (n - 2) * (n - 3) * s0 * s0)
    return index, variance


@tools.tool(
    "global_gearys_c",
    "Global Geary's C",
    inputs=[LAYER],
    outputs=[REPORT],
    params=[nb.FIELD, *nb.NEIGHBOUR_PARAMS, ASSUMPTION],
)
def global_gearys_c(
    context: RunContext,
    layer: Vector,
    field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    assumption: str,
) -> Report:
    """Test whether neighbours have similar values, by their differences.

    Geary's C is the mean squared difference between neighbours, compared with that
    between all features. It is 1 if the values have nothing to do with the location,
    closer to 0 if neighbours are similar, and above 1 if they are different.

    It looks at small differences between direct neighbours, while Moran's I looks at
    large areas with high or low values; both mostly agree.

    - The p-value is the probability of an index at least this far from 1, up or down,
      if the values had nothing to do with the location. It is an approximation with the
      normal distribution, which needs about 30 features or more.
    - All neighbours of a feature count the same, and their weights add up to 1.
    - Lines and polygons are measured from their centre (centroid). Features without a
      value or a geometry are left out. At most 5 million pairs of neighbours.
    """
    found = nb.find(context, layer, field, neighbourhood, neighbours, distance)
    index, variance = geary(found, assumption)
    if variance < 1e-15:
        raise ToolError(
            "With these neighbours the index is always the same; choose others"
        )
    z = (index - 1) / math.sqrt(variance)
    p = float(nb.two_sided(np.array([z]))[0])
    pattern = _pattern(z, p, "Near features are different", "Near features are similar")
    return Report(
        {
            "Pattern (5% level)": pattern,
            "Geary's C": index,
            "Expected C": 1.0,
            "Variance": variance,
            "Z": z,
            "P-value": p,
            "Assumption": f"{assumption}, two-sided",
            **_about(found, neighbourhood, neighbours, distance),
        }
    )


def general_g(found: nb.Neighbours) -> tuple[float, float, float]:
    """Return the general G, its expected value and its variance.

    Each pair of neighbours has the weight 1. The values must not be below 0.
    """
    n = len(found.ids)
    # Only their ratios matter, and large numbers would lose digits.
    x = found.values / found.values.max()
    s0, s1, s2 = weight_sums(found, np.ones(len(found.first)))
    m1, m2, m3, m4 = (float((x**power).sum()) for power in (1, 2, 3, 4))
    pairs = m1 * m1 - m2
    if pairs <= 0:
        raise ToolError("At least two features need a value above 0")
    index = float((x[found.first] * x[found.second]).sum()) / pairs
    expected = s0 / (n * (n - 1))
    b0 = (n * n - 3 * n + 3) * s1 - n * s2 + 3 * s0 * s0
    b1 = -((n * n - n) * s1 - 2 * n * s2 + 6 * s0 * s0)
    b2 = -(2 * n * s1 - (n + 3) * s2 + 6 * s0 * s0)
    b3 = 4 * (n - 1) * s1 - 2 * (n + 1) * s2 + 8 * s0 * s0
    b4 = s1 - s2 + s0 * s0
    square = (
        b0 * m2 * m2 + b1 * m4 + b2 * m1 * m1 * m2 + b3 * m1 * m3 + b4 * m1**4
    ) / (pairs * pairs * n * (n - 1) * (n - 2) * (n - 3))
    return index, expected, square - expected * expected


@tools.tool(
    "getis_ord_general_g",
    "Getis-Ord general G",
    inputs=[LAYER],
    outputs=[REPORT],
    params=[nb.FIELD, *nb.NEIGHBOUR_PARAMS],
)
def getis_ord_general_g(
    context: RunContext,
    layer: Vector,
    field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
) -> Report:
    """Test whether high values or low values are close together.

    Moran's I only says that similar values are near each other. The general G tells
    which: it is above its expected value if high values form clusters, and below it if
    low ones do. If both do, they can cancel each other out. "Hot spot analysis (Gi*)"
    shows where the clusters are.

    - The values must not be below 0, such as numbers of cases or incomes.
    - The p-value is the probability of an index at least this far from the expected
      one, up or down, if the values were shuffled between the features. It is an
      approximation with the normal distribution, which needs about 30 features or more.
    - Every pair of neighbours has the same weight.
    - Lines and polygons are measured from their centre (centroid). Features without a
      value or a geometry are left out. At most 5 million pairs of neighbours.
    """
    found = nb.find(context, layer, field, neighbourhood, neighbours, distance)
    if found.values.min() < 0:
        raise ToolError(f'"{field}" has values below 0, for which G has no meaning')
    index, expected, variance = general_g(found)
    if variance <= 1e-12 * expected * expected:
        raise ToolError(
            "With these neighbours the index is always the same; choose others"
        )
    z = (index - expected) / math.sqrt(variance)
    p = float(nb.two_sided(np.array([z]))[0])
    pattern = _pattern(
        z,
        p,
        "High values are close together",
        "Low values are close together, or high ones keep apart",
    )
    return Report(
        {
            "Pattern (5% level)": pattern,
            "General G": index,
            "Expected G": expected,
            "Variance": variance,
            "Z": z,
            "P-value": p,
            **_about(found, neighbourhood, neighbours, distance),
        }
    )


@tools.tool(
    "incremental_autocorrelation",
    "Incremental autocorrelation",
    inputs=[LAYER],
    outputs=[REPORT],
    params=[
        nb.FIELD,
        Param(
            "first_distance",
            "number",
            None,
            minimum=0.001,
            maximum=1e8,
            help="Shortest distance in metres; if empty, the one at which every feature"
            " has a neighbour",
        ),
        Param(
            "step",
            "number",
            None,
            minimum=0.001,
            maximum=1e8,
            help="How much longer each distance is, in metres; the mean distance to the"
            " nearest feature if empty",
        ),
        Param(
            "distances",
            "integer",
            10,
            minimum=2,
            maximum=30,
            help="How many distances to try",
        ),
    ],
)
def incremental_autocorrelation(
    context: RunContext,
    layer: Vector,
    field: str,
    first_distance: float | None,
    step: float | None,
    distances: int,
) -> Report:
    """Calculate Moran's I for a row of growing distances.

    All features within the distance are neighbours. The z-score tells at which distance
    the clusters are most pronounced: a peak is a good choice for the distance in "Hot
    spot analysis (Gi*)" and other tools. Often there are several peaks, one for each
    size of cluster, or none.

    P-values are those of "Global Moran's I", and only an approximation for fewer than
    about 30 features. Because several distances are tried, one of them is easily
    significant by chance. Lines and polygons are measured from their centre (centroid).
    Distances at which a feature would have more than 5 million pairs are left out.
    """
    ws = Workspace.of(context)
    if first_distance is None or step is None:
        copy = nb.places(
            ws,
            layer,
            metric_of(context, layer),
            numeric_field(ws, layer, "t", field),
            centres=True,
        )
        count = r.count(ws, copy)
        if count < nb.MIN_FEATURES:
            raise ToolError(
                f"At least {nb.MIN_FEATURES} features with a value and a geometry are"
                " needed"
            )
        nearest = nb.nearest_distances(context, copy, count)
        if first_distance is None:
            # A little more, so that rounding does not lose the farthest one.
            first_distance = float(nearest.max()) * 1.0001 or 1.0
        step = step or float(nearest.mean()) or first_distance
    rows: list[list[Any]] = []
    for number in range(distances):
        distance = first_distance + number * step
        part = context.child(
            "", lambda f, n=number: context.progress(0.1 + 0.9 * (n + f) / distances)
        )
        try:
            found = nb.find(part, layer, field, nb.WITHIN, 1, distance)
            index, expected, variance = moran(found, RANDOMISATION)
        except ToolError as exc:
            if "are the same" in str(exc) or "are needed" in str(exc):
                raise
            context.log(f"{distance:,.6g} m: {exc}", "warning")
            continue
        if variance < 1e-15:
            continue
        z = (index - expected) / math.sqrt(variance)
        p = float(nb.two_sided(np.array([z]))[0])
        rows.append([distance, index, expected, z, p, float(found.counts.mean())])
    if not rows:
        raise ToolError("No distance gives a result; choose others")
    scores = [row[3] for row in rows]
    peaks = [
        rows[i][0]
        for i in range(1, len(rows) - 1)
        if scores[i] > scores[i - 1] and scores[i] >= scores[i + 1]
    ]
    best = max(rows, key=lambda row: row[3])
    return Report(
        {
            "First peak (m)": peaks[0] if peaks else "none",
            "Distance with the highest z-score (m)": best[0],
            "Highest z-score": best[3],
        },
        [
            ReportTable(
                "Distances",
                [
                    *("Distance (m)", "Moran's I", "Expected I", "Z", "P-value"),
                    "Neighbours on average",
                ],
                rows,
            )
        ],
        [
            ReportChart(
                "Z-score by distance", "scatter", [w[0] for w in rows], {"Z": scores}
            )
        ],
    )


# --- two fields, categories


@tools.tool(
    "bivariate_morans_i",
    "Bivariate Moran's I",
    inputs=[LAYER],
    outputs=[REPORT],
    params=[
        nb.FIELD,
        Param("other_field", "field", help="Field of the neighbours"),
        *nb.NEIGHBOUR_PARAMS,
        PERMUTATIONS,
        SEED,
    ],
)
def bivariate_morans_i(
    context: RunContext,
    layer: Vector,
    field: str,
    other_field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    permutations: int,
    seed: int | None,
) -> Report:
    """Test whether a field goes with another field of the neighbours.

    For example, whether there are more cases of an illness next to areas with bad air.
    The index is above 0 if high values are surrounded by high values of the other
    field, below 0 if by low ones, and about 0 if there is no relation.

    - Values of the same feature are not compared: use "Correlation matrix" for that.
      If both fields go together in the same feature and each forms clusters, the index
      is high as well. It does not show a cause.
    - The p-value comes from shuffling the other field between the features: it is the
      share of the results that are at least as far from their mean as the real one, up
      or down, with the real one counted too. So it cannot be below 1 / (number + 1).
    - All neighbours of a feature count the same, and their weights add up to 1.
    - Features without both values or a geometry are left out. At most 5 million pairs.
    """
    ws = Workspace.of(context)

    def both(source: Vector) -> sql.Composable:
        # The first number, if there is a second one.
        return sql.SQL("CASE WHEN {} IS NOT NULL THEN {} END").format(
            numeric_field(ws, source, "t", other_field),
            numeric_field(ws, source, "t", field),
        )

    found = nb.find_by(
        context, layer, both, neighbourhood, neighbours, distance, varied=field
    )
    values = dict(
        r.fetch(
            ws,
            sql.SQL("SELECT t.fid, {} FROM {} AS t").format(
                numeric_field(ws, layer, "t", other_field), ws.relation(layer)
            ),
        )
    )
    other = np.array([values[fid] for fid in found.ids], float)
    if other.min() == other.max():
        raise ToolError(f'All values of "{other_field}" are the same')
    if len(found.first) * permutations > _MOST_SHUFFLED:
        raise ToolError(
            "This would take too long; choose fewer neighbours or permutations"
        )
    x = found.scores()
    y = nb.Neighbours(
        found.ids, other, found.first, found.second, found.counts
    ).scores()
    some = found.counts > 0
    # What each value of the other field counts, however it is shuffled.
    share = np.bincount(
        found.second,
        weights=x[found.first] / found.counts[found.first],
        minlength=len(x),
    ) / np.count_nonzero(some)
    index = float(share @ y)
    random = np.random.default_rng(random_seed(context, seed) % 2**32)
    results = np.empty(permutations)
    for number in range(permutations):
        if number % 100 == 0:
            context.progress(0.8 + 0.2 * number / permutations)
        results[number] = share @ random.permutation(y)
    mean, spread = float(results.mean()), float(results.std())
    away = np.abs(results - mean) >= abs(index - mean) * (1 - 1e-12)
    p = (int(away.sum()) + 1) / (permutations + 1)
    pattern = "No significant relation"
    if p < 0.05:
        near = "high" if index > mean else "low"
        pattern = f'High "{field}" is next to {near} "{other_field}"'
    return Report(
        {
            "Pattern (5% level)": pattern,
            "Bivariate Moran's I": index,
            "Mean of the shuffled values": mean,
            "Standard deviation of the shuffled values": spread,
            "Z": (index - mean) / spread if spread > 1e-15 else None,
            "P-value": p,
            "Permutations": permutations,
            **_about(found, neighbourhood, neighbours, distance),
        }
    )


_MOST_SHUFFLED = 50_000_000_000
_MOST_CATEGORIES = 100


def _codes(
    context: RunContext,
    layer: Vector,
    field: str,
    settings: tuple[str, int, float | None],
    *,
    everyone: bool = False,
) -> tuple[nb.Neighbours, list[str]]:
    """Find neighbours, with the number of its category as value of each feature.

    Returns:
        The neighbours, whose values count from 0, and the names of the categories.
    """
    ws = Workspace.of(context)
    ws.column(layer, field)
    name = sql.SQL("({}::text)").format(r.identifier("t", field))

    def code(source: Vector) -> sql.Composable:
        del source  # a copy with repaired shapes has the same fields
        return sql.SQL(
            "CASE WHEN {0} IS NOT NULL THEN (dense_rank() OVER"
            ' (ORDER BY {0} COLLATE "C"))::double precision END'
        ).format(name)

    found = nb.find_by(context, layer, code, *settings, everyone=everyone)
    texts = dict(
        r.fetch(
            ws,
            sql.SQL("SELECT t.fid, {} FROM {} AS t").format(name, ws.relation(layer)),
        )
    )
    names = sorted({texts[fid] for fid in found.ids}, key=lambda text: text.encode())
    if len(names) > _MOST_CATEGORIES:
        raise ToolError(
            f'"{field}" has more than {_MOST_CATEGORIES} different values; choose a'
            " field with categories"
        )
    places = {text: float(place) for place, text in enumerate(names)}
    codes = np.array([places[texts[fid]] for fid in found.ids])
    return dataclasses.replace(found, values=codes), names


def join_variance(n: int, own: int, sums: tuple[float, float, float]) -> float:
    """Return the variance of the number of joins within a category of some size."""
    s0, s1, s2 = sums

    def share(power: int) -> float:
        above = math.prod(own - k for k in range(power))
        return above / math.prod(n - k for k in range(power))

    return (
        s1 * share(2)
        + (s2 - 2 * s1) * share(3)
        + (s0 * s0 + s1 - s2) * share(4)
        - (s0 * share(2)) ** 2
    ) / 4


@tools.tool(
    "join_count_statistics",
    "Join count statistics",
    inputs=[LAYER],
    outputs=[REPORT],
    params=[CATEGORY, *nb.NEIGHBOUR_PARAMS],
)
def join_count_statistics(
    context: RunContext,
    layer: Vector,
    category_field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
) -> Report:
    """Test whether features of the same category are next to each other.

    A join is a pair of neighbours. For each category, the table compares the joins
    between two of its features with the number that is expected if the categories were
    shuffled between the features. More joins than that mean that the category forms
    clusters, fewer that its features keep away from each other.

    - The p-value is the probability of a number at least this far from the expected
      one, up or down. It is an approximation with the normal distribution, which needs
      about 30 features or more, and several of each category.
    - A pair counts one half if only one of both is a neighbour of the other, which
      happens with a number of nearest ones.
    - Lines and polygons are measured from their centre (centroid). Features without a
      category or a geometry are left out. At most 100 categories and 5 million pairs.
    """
    settings = (neighbourhood, neighbours, distance)
    found, names = _codes(context, layer, category_field, settings)
    if len(names) < 2:
        raise ToolError(f'All values of "{category_field}" are the same')
    n = len(found.ids)
    codes = found.values.astype(int)
    sums = weight_sums(found, np.ones(len(found.first)))
    size = np.bincount(codes, minlength=len(names))
    same = codes[found.first] == codes[found.second]
    joins = np.bincount(codes[found.first][same], minlength=len(names)) / 2
    rows: list[list[Any]] = []
    for place, name in enumerate(names):
        own = int(size[place])
        expected = sums[0] * own * (own - 1) / (n * (n - 1)) / 2
        variance = join_variance(n, own, sums)
        z = p = None
        pattern = "too few features"
        if variance > 1e-9:
            z = (float(joins[place]) - expected) / math.sqrt(variance)
            p = float(nb.two_sided(np.array([z]))[0])
            pattern = _pattern(z, p, "clustered", "scattered")
        rows.append([name, own, float(joins[place]), expected, z, p, pattern])
    whole = sums[0] / 2
    expected_same = float(sum(row[3] for row in rows))
    return Report(
        {
            "Joins": whole,
            "Joins within a category": float(joins.sum()),
            "Expected within a category": expected_same,
            "Joins between categories": whole - float(joins.sum()),
            "Expected between categories": whole - expected_same,
            **_about(found, *settings),
        },
        [
            ReportTable(
                "Categories",
                [
                    *("Category", "Features", "Joins", "Expected joins"),
                    *("Z", "P-value", "Pattern (5% level)"),
                ],
                rows,
            )
        ],
    )


@tools.tool(
    "local_entropy",
    "Local entropy",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        CATEGORY,
        *nb.NEIGHBOUR_PARAMS,
        Param(
            "include_itself",
            "boolean",
            True,
            help="Count the feature together with its neighbours",
        ),
    ],
)
def local_entropy(
    context: RunContext,
    layer: Vector,
    category_field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    include_itself: bool,
) -> Table:
    """Measure how mixed the categories are around each feature.

    New fields:

    - ``entropy``: 0 if all features around are of the same category, and higher the
      more categories there are and the more evenly they are spread (Shannon's index,
      with the natural logarithm: 0.69 for two halves, 1.10 for three thirds)
    - ``relative_entropy``: from 0 to 1, divided by the highest value that is possible
      with all categories of the layer
    - ``categories``: how many different ones are around

    Lines and polygons are measured from their centre (centroid). Features without a
    category or a geometry, or without anything around them, are kept with empty fields.
    At most 100 categories and 5 million pairs of neighbours.
    """
    settings = (neighbourhood, neighbours, distance)
    found, names = _codes(context, layer, category_field, settings, everyone=True)
    n, kinds = len(found.ids), len(names)
    codes = found.values.astype(int)
    if n * kinds > 100_000_000:
        raise ToolError("There are too many features; select fewer")
    counts = np.bincount(
        found.first * kinds + codes[found.second], minlength=n * kinds
    ).reshape(n, kinds)
    if include_itself:
        counts[np.arange(n), codes] += 1
    total = counts.sum(axis=1)
    alone = total == 0
    share = counts / np.where(alone, 1, total)[:, None]
    entropy = -(share * np.log(np.where(share > 0, share, 1))).sum(axis=1) + 0.0
    entropy[alone] = np.nan
    return nb.add_fields(
        context,
        layer,
        found,
        {
            "entropy": ("double precision", entropy),
            "relative_entropy": (
                "double precision",
                entropy / math.log(kinds) if kinds > 1 else entropy,
            ),
            "categories": (
                "integer",
                [v or None for v in (counts > 0).sum(axis=1).tolist()],
            ),
        },
        f"{category_field} entropy",
    )


# --- neighbours for other tools

EQUAL, ONES, INVERSE = "equal shares", "1 for each", "inverse distance"


def _always(source: Vector) -> sql.Composable:
    del source
    return sql.SQL("1::double precision")


def _distances(context: RunContext, layer: Vector, found: nb.Neighbours) -> nb.Numbers:
    """Return the metres between the centres of each pair."""
    ws = Workspace.of(context)
    centre = sql.SQL("ST_Centroid({})").format(
        transformed(sql.SQL("t.geom"), layer.srid, metric_of(context, layer))
    )
    places = {
        fid: (x, y)
        for fid, x, y in r.fetch(
            ws,
            sql.SQL("SELECT t.fid, ST_X({0}), ST_Y({0}) FROM {1} AS t").format(
                centre, ws.relation(layer)
            ),
        )
    }
    xy = np.array([places[fid] for fid in found.ids], float)
    return np.hypot(*(xy[found.first] - xy[found.second]).T)


@tools.tool(
    "spatial_weights_table",
    "Spatial weights table",
    inputs=[LAYER],
    outputs=[TABLE],
    params=[
        *nb.NEIGHBOUR_PARAMS,
        Param(
            "weights",
            "choice",
            EQUAL,
            choices=(EQUAL, ONES, INVERSE),
            help="Equal shares: the weights of the neighbours of a feature add up to 1."
            " Inverse distance: 1 divided by the metres between the centres",
        ),
    ],
)
def spatial_weights_table(
    context: RunContext,
    layer: Vector,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    weights: str,
) -> Table:
    """List which features are neighbours, for other tools and programs.

    The table has a row for each feature and each of its neighbours: ``feature_id``,
    ``neighbour_id``, ``weight`` and ``distance``, the metres between their centres
    (centroids). With a number of nearest ones, a feature can be a neighbour of another
    one without the opposite being true.

    With "inverse distance", features at the same place would have an infinite weight;
    they get that of the closest pair with a distance. Features without a geometry or
    without neighbours are not in the table. At most 5 million rows.
    """
    found = nb.find_by(
        context, layer, _always, neighbourhood, neighbours, distance, everyone=True
    )
    away = _distances(context, layer, found)
    values = np.ones(len(away))
    if weights == EQUAL:
        values = 1 / found.counts[found.first]
    elif weights == INVERSE:
        apart = away[away > 0]
        if not apart.size:
            raise ToolError("All features are at the same place")
        values = 1 / np.maximum(away, apart.min())
    ids = np.array(found.ids)
    return store_table(
        Workspace.of(context),
        [
            ("feature_id", "integer"),
            ("neighbour_id", "integer"),
            ("weight", "double precision"),
            ("distance", "double precision"),
        ],
        zip(
            ids[found.first].tolist(),
            ids[found.second].tolist(),
            values.tolist(),
            away.tolist(),
            strict=True,
        ),
        name=f"{r.label(layer, 'Layer')} weights",
    )


@tools.tool(
    "spatial_lag",
    "Spatial lag",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        nb.FIELD,
        *nb.NEIGHBOUR_PARAMS,
        Param(
            "statistic",
            "choice",
            "mean",
            choices=("mean", "sum"),
            help="Of the values of the neighbours",
        ),
    ],
)
def spatial_lag(
    context: RunContext,
    layer: Vector,
    field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    statistic: str,
) -> Table:
    """Add the average value of the neighbours of each feature.

    The new field ``spatial_lag`` has the mean or the sum of the field for all
    neighbours; the feature itself does not count. A chart of both fields is the Moran
    scatter plot: its slope is Moran's I. ``neighbours`` says how many there are.

    Lines and polygons are measured from their centre (centroid). Features without a
    value or a geometry are nobody's neighbours and are kept with empty fields, as are
    those without neighbours. "Neighbourhood features" gives more statistics, for the
    nearest features. At most 5 million pairs of neighbours.
    """
    ws = Workspace.of(context)
    found = nb.find_by(
        context,
        layer,
        lambda source: numeric_field(ws, source, "t", field),
        neighbourhood,
        neighbours,
        distance,
        everyone=True,
    )
    values = found.sums(found.values)
    values[found.counts == 0] = np.nan
    if statistic == "mean":
        values = values / np.where(found.counts == 0, 1, found.counts)
    return nb.add_fields(
        context,
        layer,
        found,
        {
            "spatial_lag": ("double precision", values),
            "neighbours": ("integer", found.counts.astype(int)),
        },
        f"{field} lag",
    )


# --- places only


def _places(context: RunContext, layer: Vector) -> nb.Numbers:
    """Return the centres of all features in metres, counted from their corner."""
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    copy = nb.places(ws, layer, metric, sql.SQL("1"), centres=True)
    rows = r.fetch(
        ws,
        sql.SQL(
            "SELECT ST_X(p.g), ST_Y(p.g) FROM (SELECT ST_GeometryN(a.geom, 1) AS g"
            " FROM {} AS a ORDER BY a.fid) AS p"
        ).format(ws.relation(copy)),
    )
    if left := r.count(ws, layer) - len(rows):
        context.log(f"{left} features without a geometry are left out", "warning")
    xy = np.array(rows, float).reshape(-1, 2)
    return xy - xy.min(axis=0) if len(xy) else xy


def _box(xy: nb.Numbers) -> nb.Numbers:
    size = xy.max(axis=0)
    if size.min() <= 1e-6:
        raise ToolError(
            "The features are at one place or on one line, so there is no area to"
            " compare them with"
        )
    return size


@tools.tool(
    "quadrat_count_test",
    "Quadrat count test",
    inputs=[LAYER],
    outputs=[REPORT],
    params=[
        Param(
            "size",
            "number",
            None,
            minimum=0.001,
            maximum=1e8,
            help="Width of the squares in metres; if empty, there are about two"
            " features for each square",
        )
    ],
)
def quadrat_count_test(
    context: RunContext, layer: Vector, size: float | None
) -> Report:
    """Test whether features are clustered or spread evenly, by counting in squares.

    The rectangle around the features is divided into equal cells, which are about
    square. If features are placed at random, the counts vary about as much as their
    mean. The variance divided by the mean is above 1 for clusters and below 1 for an
    even pattern.

    - The p-value is the probability of counts that vary at least this much more or
      less if the pattern was random (chi-square test, two-sided). It needs about 5
      features for each cell on average, or many cells.
    - The result depends on the size of the cells: patterns inside of them are not seen.
      Try several sizes.
    - Lines and polygons are counted at their centre (centroid). There can be at most 1
      million cells.
    """
    xy = _places(context, layer)
    if len(xy) < 2:
        raise ToolError("At least two features with a geometry are needed")
    box = _box(xy)
    size = size or math.sqrt(float(box.prod()) * 2 / len(xy))
    columns, rows = (max(1, round(float(side) / size)) for side in box)
    cells = columns * rows
    if cells < 2:
        raise ToolError("The squares are too large; there is only one")
    if cells > 1_000_000:
        raise ToolError(f"{cells:,} squares are too many; choose a larger size")
    place = np.minimum(
        (xy / box * (columns, rows)).astype(int), (columns - 1, rows - 1)
    )
    counts = np.bincount(place[:, 1] * columns + place[:, 0], minlength=cells)
    mean = len(xy) / cells
    chi = float(((counts - mean) ** 2).sum()) / mean
    freedom = cells - 1
    upper = float(stats.chi2.sf(chi, freedom))
    p = min(1.0, 2 * min(upper, float(stats.chi2.cdf(chi, freedom))))
    ratio = chi / freedom
    if mean < 1:
        context.log(
            "There is less than one feature for each square; the p-value may be wrong",
            "warning",
        )
    numbers = np.bincount(counts)
    listed = [[n, int(c)] for n, c in enumerate(numbers.tolist()) if c]
    return Report(
        {
            "Pattern (5% level)": "Not significantly different from random"
            if p >= 0.05
            else ("Clustered" if ratio > 1 else "Spread evenly"),
            "Variance divided by mean": ratio,
            "Chi-square": chi,
            "Degrees of freedom": freedom,
            "P-value": p,
            "Features": len(xy),
            "Squares": cells,
            "Width of the squares (m)": float(box[0]) / columns,
            "Height of the squares (m)": float(box[1]) / rows,
            "Features in a square on average": mean,
        },
        [ReportTable("Counts", ["Features in a square", "Squares"], listed)],
    )


_MOST_POINTS = 10_000


def ripley_k(xy: nb.Numbers, box: nb.Numbers, distances: nb.Numbers) -> nb.Numbers:
    """Return Ripley's K for points in a rectangle, corrected for its edges.

    Each pair counts more, the less of the rectangle would still have both points if
    the pair was moved around (translation correction).

    Args:
        xy: The points, from 0 to the size of the rectangle.
        box: Width and height of the rectangle.
        distances: Growing distances, shorter than the sides.
    """
    n = len(xy)
    pairs = cKDTree(xy).query_pairs(float(distances[-1]), output_type="ndarray")
    apart = np.abs(xy[pairs[:, 0]] - xy[pairs[:, 1]])
    weights = 1 / (box - apart).prod(axis=1)
    place = np.searchsorted(distances, np.hypot(*apart.T), side="left")
    sums = np.bincount(place, weights=weights, minlength=len(distances) + 1)
    area = float(box.prod())
    return np.cumsum(sums)[: len(distances)] * 2 * area * area / (n * (n - 1))


@tools.tool(
    "ripleys_k_function",
    "Ripley's K function",
    inputs=[LAYER],
    outputs=[REPORT],
    params=[
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=0.001,
            maximum=1e8,
            help="Longest distance in metres; a quarter of the shorter side of the area"
            " if empty",
        ),
        Param(
            "distances",
            "integer",
            10,
            minimum=1,
            maximum=100,
            help="How many distances to calculate, up to the longest one",
        ),
        Param(
            "simulations",
            "integer",
            99,
            minimum=19,
            maximum=999,
            help="How many random patterns to compare with",
        ),
        SEED,
    ],
)
def ripleys_k_function(
    context: RunContext,
    layer: Vector,
    maximum_distance: float | None,
    distances: int,
    simulations: int,
    seed: int | None,
) -> Report:
    """Find out at which distances features are clustered or keep apart.

    K counts how many other features are within a distance of a feature on average,
    divided by their density. The table and the chart show L, the root of K / pi: for a
    random pattern, L is as large as the distance itself. Above it, features are
    clustered at this scale; below it, they are spread evenly.

    - As many random points are placed in the area several times. The lowest and the
      highest L of all of them are the borders of what can be chance. With 99
      simulations, a random pattern is outside of them at a given distance with a
      probability of 2 %; for at least one of several distances it is more.
    - The area is the upright rectangle around the features. If they lie in an area of
      another shape, they look clustered at long distances.
    - Pairs close to the edge count more, because some of their neighbours would be
      outside (translation correction).
    - Lines and polygons are measured from their centre (centroid). At most 10,000
      features.
    """
    xy = _places(context, layer)
    n = len(xy)
    if n < 3:
        raise ToolError("At least three features with a geometry are needed")
    if n > _MOST_POINTS:
        raise ToolError(
            f"{n:,} features are too many; at most {_MOST_POINTS:,} are possible"
        )
    box = _box(xy)
    side = float(box.min())
    longest = maximum_distance or side / 4
    if longest > side / 2:
        raise ToolError(
            f"The distance must not be longer than half of the shorter side of the"
            f" area, {side / 2:,.6g} m"
        )
    if n * n * longest**2 * 3.2 / float(box.prod()) * simulations > 1e10:
        raise ToolError(
            "This would take too long; choose a shorter distance or fewer simulations"
        )
    steps = longest * np.arange(1, distances + 1) / distances

    def curve(points: nb.Numbers) -> nb.Numbers:
        return np.sqrt(ripley_k(points, box, steps) / math.pi)

    real = curve(xy)
    random = np.random.default_rng(random_seed(context, seed) % 2**32)
    chance = np.empty((simulations, distances))
    for number in range(simulations):
        context.progress(0.1 + 0.9 * number / simulations)
        chance[number] = curve(random.uniform(0, box, (n, 2)))
    low, high = chance.min(axis=0), chance.max(axis=0)
    patterns = np.select(
        [real > high, real < low], ["clustered", "spread evenly"], "random"
    ).tolist()
    clustered = steps[real > high]
    even = steps[real < low]
    x = steps.tolist()
    return Report(
        {
            "Clustered at (m)": _range(clustered),
            "Spread evenly at (m)": _range(even),
            "Features used": n,
            "Size of the area (m²)": float(box.prod()),
            "Simulations": simulations,
        },
        [
            ReportTable(
                "Distances",
                ["Distance (m)", "K", "L", "Lowest by chance", "Highest", "Pattern"],
                [
                    list(row)
                    for row in zip(
                        x,
                        (math.pi * real**2).tolist(),
                        real.tolist(),
                        low.tolist(),
                        high.tolist(),
                        patterns,
                        strict=True,
                    )
                ],
            )
        ],
        [
            ReportChart(
                "L by distance",
                "scatter",
                x,
                {
                    "L": real.tolist(),
                    "Random pattern": x,
                    "Lowest by chance": low.tolist(),
                    "Highest by chance": high.tolist(),
                },
            )
        ],
    )


def _range(values: nb.Numbers) -> str:
    if not len(values):
        return "none of the distances"
    if len(values) == 1:
        return f"{values[0]:,.6g}"
    return f"{values[0]:,.6g} to {values[-1]:,.6g} ({len(values)} distances)"
