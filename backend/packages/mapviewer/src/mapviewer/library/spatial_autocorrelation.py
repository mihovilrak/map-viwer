"""Spatial statistics: whether near features have similar values, and where.

The formulas are those of Cliff and Ord (1981) for the global index, Anselin (1995)
with the variance of Sokal, Oden and Thomson (1998) for the local one, and Getis and
Ord (1995) for hot spots.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Report, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _neighbours as nb
from mapviewer.library._shapes import LAYER, RESULT
from mapviewer.tools import Param, Port, tools

RANDOMISATION, NORMALITY = "randomisation", "normality"
NOT_SIGNIFICANT = "not significant"
ALONE = "no neighbours"

CORRECTION = Param(
    "correct_for_many_tests",
    "boolean",
    False,
    help="Call fewer features significant, so that only a small share of them is"
    " expected to be there by chance (false discovery rate)",
)


def moran(found: nb.Neighbours, assumption: str) -> tuple[float, float, float]:
    """Return Moran's I, its expected value and its variance.

    The weights of the neighbours of a feature add up to 1. Features without
    neighbours count as features, but add nothing to the sums of weights.

    Args:
        found: Values and neighbours.
        assumption: Whether the values are exchanged at random between the
            features, or drawn from a normal distribution.
    """
    n = len(found.ids)
    z = found.scores()
    weights = 1 / found.counts[found.first]
    s0 = float(weights.sum())
    index = float((weights * z[found.first] * z[found.second]).sum()) / s0

    # Weights of the same pairs the other way round, or 0. The pairs are sorted.
    keys = found.first * n + found.second
    back = found.second * n + found.first
    at = np.minimum(np.searchsorted(keys, back), len(keys) - 1)
    reverse = np.where(keys[at] == back, weights[at], 0.0)
    s1 = float((weights * (weights + reverse)).sum())
    out = np.bincount(found.first, weights=weights, minlength=n)
    into = np.bincount(found.second, weights=weights, minlength=n)
    s2 = float(((out + into) ** 2).sum())

    expected = -1 / (n - 1)
    if assumption == NORMALITY:
        square = (n * n * s1 - n * s2 + 3 * s0 * s0) / (s0 * s0 * (n * n - 1))
    else:
        kurtosis = float((z**4).mean())
        square = (
            n * ((n * n - 3 * n + 3) * s1 - n * s2 + 3 * s0 * s0)
            - kurtosis * ((n * n - n) * s1 - 2 * n * s2 + 6 * s0 * s0)
        ) / ((n - 1) * (n - 2) * (n - 3) * s0 * s0)
    return index, expected, square - expected * expected


@tools.tool(
    "global_morans_i",
    "Global Moran's I",
    inputs=[LAYER],
    outputs=[Port("result", "report")],
    params=[
        nb.FIELD,
        *nb.NEIGHBOUR_PARAMS,
        Param(
            "assumption",
            "choice",
            RANDOMISATION,
            choices=(RANDOMISATION, NORMALITY),
            help="How the variance is calculated: as if the values were shuffled"
            " between the features, or as if they came from a normal distribution",
        ),
    ],
)
def global_morans_i(
    context: RunContext,
    layer: Vector,
    field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    assumption: str,
) -> Report:
    """Test whether near features have similar values in a field.

    Moran's I is above its expected value, which is close to 0, if near features are
    similar, and below it if they are different, as on a chessboard.

    - The p-value is the probability of an index at least this far from the expected
      one, up or down, if the values had nothing to do with the location. It is an
      approximation with the normal distribution, which needs about 30 features or
      more.
    - All neighbours of a feature count the same, and their weights add up to 1.
    - Lines and polygons are measured from their centre (centroid). Polygons with
      tiny gaps between them do not touch.
    - Features without a value or a geometry are left out.
    - There can be at most 5 million pairs of neighbours.
    """
    found = nb.find(context, layer, field, neighbourhood, neighbours, distance)
    index, expected, variance = moran(found, assumption)
    if variance < 1e-15:
        raise ToolError(
            "With these neighbours the index is always the same; choose others"
        )
    z = (index - expected) / math.sqrt(variance)
    p = float(nb.two_sided(np.array([z]))[0])
    pattern = "No significant pattern"
    if p < 0.05:
        pattern = "Near features are " + ("similar" if z > 0 else "different")
    described = neighbourhood
    if neighbourhood == nb.NEAREST:
        described = f"{min(neighbours, len(found.ids) - 1)} nearest"
    elif neighbourhood == nb.WITHIN:
        described = f"within {distance:g} m"
    values: dict[str, Any] = {
        "Pattern (5% level)": pattern,
        "Moran's I": index,
        "Expected I": expected,
        "Variance": variance,
        "Z": z,
        "P-value": p,
        "Assumption": f"{assumption}, two-sided",
        "Neighbourhood": described,
        "Neighbours on average": float(found.counts.mean()),
        "Features used": len(found.ids),
        "Features without neighbours": int((found.counts == 0).sum()),
    }
    return Report(values=values)


def local_moran(found: nb.Neighbours) -> tuple[nb.Numbers, nb.Numbers, nb.Numbers]:
    """Return the local index, its z-score and the average of the neighbours.

    The z-score compares the neighbours of a feature with as many others, taken at
    random from all features but this one, which keeps its own value.

    Returns:
        The three values of each feature; the last one is in standard deviations
        from the average of all features. The z-score is NaN if nothing can vary.
    """
    n = len(found.ids)
    z = found.scores()
    near = found.means(z)
    mean = -z / (n - 1)
    variance = (n - z**2) / (n - 1) - mean**2
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = variance / found.counts * (n - 1 - found.counts) / (n - 2)
        spread[spread < 1e-12] = np.nan
        scores = np.sign(z) * (near - mean) / np.sqrt(spread)
    scores[z == 0] = np.nan
    return z * near, scores, near


@tools.tool(
    "local_morans_i",
    "Local Moran's I",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        nb.FIELD,
        *nb.NEIGHBOUR_PARAMS,
        Param(
            "significance",
            "number",
            0.05,
            minimum=1e-6,
            maximum=0.5,
            help="Largest p-value that counts as significant",
        ),
        CORRECTION,
    ],
)
def local_morans_i(
    context: RunContext,
    layer: Vector,
    field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    significance: float,
    correct_for_many_tests: bool,
) -> Table:
    """Find clusters of similar values, and features that differ from their neighbours.

    New fields:

    - ``local_i``: above 0 if the feature and its neighbours are on the same side of
      the average, below 0 if they are not.
    - ``z_score`` and ``p_value``: how unusual this is. The p-value is the
      probability of neighbours that are at least this similar or different if the
      other values were shuffled between the other features. It is an approximation
      with the normal distribution; use 8 neighbours or more if the field has a few
      very high values.
    - ``cluster_type``: "high-high" and "low-low" are clusters; "high-low" is a high
      value among low ones, and "low-high" the opposite. Others are "not
      significant" or have "no neighbours".
    - ``neighbours``: how many were found.

    With 1,000 features and a significance of 0.05, about 50 are significant by
    chance alone. Turn on the correction to avoid this; it changes ``cluster_type``
    and not ``p_value``.

    Lines and polygons are measured from their centre (centroid). Features without a
    value or a geometry are kept, with empty fields. There can be at most 5 million
    pairs of neighbours.
    """
    found = nb.find(context, layer, field, neighbourhood, neighbours, distance)
    index, z, near = local_moran(found)
    p = nb.two_sided(z)
    sure = (nb.corrected(p) if correct_for_many_tests else p) <= significance
    high = found.scores() > 0
    types = np.select(
        [found.counts == 0, ~sure, high & (near > 0), high, near > 0],
        [ALONE, NOT_SIGNIFICANT, "high-high", "high-low", "low-high"],
        "low-low",
    )
    context.log(f"{int(sure.sum()):,} features are significant")
    return nb.add_fields(
        context,
        layer,
        found,
        {
            "local_i": ("double precision", index),
            "z_score": ("double precision", z),
            "p_value": ("double precision", p),
            "cluster_type": ("text", types),
            "neighbours": ("integer", found.counts.astype(int)),
        },
        f"{field} clusters",
    )


def gi_star(found: nb.Neighbours) -> nb.Numbers:
    """Return Gi* of each feature, which is a z-score; NaN without neighbours."""
    n = len(found.ids)
    z = found.scores()
    size = found.counts + 1
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (found.sums(z) + z) / np.sqrt((n * size - size**2) / (n - 1))
    result[(found.counts == 0) | (size == n)] = np.nan
    return result


@tools.tool(
    "hot_spot_analysis_gi_star",
    "Hot spot analysis (Gi*)",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[nb.FIELD, *nb.NEIGHBOUR_PARAMS, CORRECTION],
)
def hot_spot_analysis_gi_star(
    context: RunContext,
    layer: Vector,
    field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    correct_for_many_tests: bool,
) -> Table:
    """Find places where high or low values are close together (Getis-Ord Gi*).

    The sum of a feature and its neighbours is compared with the sum that is expected
    from the average of all features. New fields:

    - ``gi_z_score``: above 0 for high values, below 0 for low ones.
    - ``p_value``: the probability of a sum at least this far from the expected one,
      up or down, if the values were shuffled between all features. It is an
      approximation with the normal distribution; use 8 neighbours or more if the
      field has a few very high values.
    - ``hot_spot``: "hot spot" or "cold spot" with a confidence of 90%, 95% or 99%,
      "not significant" or "no neighbours".
    - ``neighbours``: how many were found, without the feature itself.

    With 1,000 features, about 100 reach 90% confidence by chance alone. Turn on the
    correction to avoid this; it changes ``hot_spot`` and not ``p_value``.

    Lines and polygons are measured from their centre (centroid). Features without a
    value or a geometry are kept, with empty fields. There can be at most 5 million
    pairs of neighbours.
    """
    found = nb.find(context, layer, field, neighbourhood, neighbours, distance)
    z = gi_star(found)
    p = nb.two_sided(z)
    limit = nb.corrected(p) if correct_for_many_tests else p
    side = np.where(z > 0, "hot spot ", "cold spot ")
    classes = np.select(
        [found.counts == 0, limit <= 0.01, limit <= 0.05, limit <= 0.1],
        [
            np.full(len(z), ALONE),
            np.char.add(side, "99%"),
            np.char.add(side, "95%"),
            np.char.add(side, "90%"),
        ],
        NOT_SIGNIFICANT,
    )
    hot, cold = (int(((limit <= 0.1) & (s * z > 0)).sum()) for s in (1, -1))
    context.log(f"{hot:,} features are in hot spots and {cold:,} in cold spots")
    return nb.add_fields(
        context,
        layer,
        found,
        {
            "gi_z_score": ("double precision", z),
            "p_value": ("double precision", p),
            "hot_spot": ("text", classes),
            "neighbours": ("integer", found.counts.astype(int)),
        },
        f"{field} hot spots",
    )
