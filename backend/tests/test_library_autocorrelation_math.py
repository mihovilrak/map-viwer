"""Formulas for spatial autocorrelation, compared with all possible permutations.

The expected values and variances in the tools come from published formulas. With
few features every order of the values can be tried, which gives the same numbers
without any formula.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest
from mapviewer.library import _neighbours as nb
from mapviewer.library import spatial_autocorrelation as sa

VALUES = [3.0, 1.0, 4.0, 1.5, 9.0, 2.6, 5.3]
PAIRS = [
    *[(0, 1), (0, 2), (1, 0), (1, 2), (1, 3), (2, 4), (3, 1), (3, 4), (3, 5)],
    *[(3, 0), (4, 5), (5, 4), (5, 0), (5, 3), (0, 6)],
]
"""Not symmetric, with 1 to 4 neighbours; the last feature has none."""


def make(values: list[float], pairs: list[tuple[int, int]]) -> nb.Neighbours:
    first, second = np.array(sorted(pairs), np.int64).T
    counts = np.bincount(first, minlength=len(values)).astype(float)
    ids = list(range(1, len(values) + 1))
    return nb.Neighbours(ids, np.array(values), first, second, counts)


def dense(found: nb.Neighbours) -> np.ndarray[Any, Any]:
    """Return the weights as a full matrix, each row with a sum of 1 or 0."""
    n = len(found.ids)
    weights = np.zeros((n, n))
    for i, j in zip(found.first, found.second, strict=True):
        weights[i, j] = 1 / found.counts[i]
    return weights


def index_of(weights: np.ndarray[Any, Any], x: np.ndarray[Any, Any]) -> float:
    """Moran's I as it is usually written."""
    away = x - x.mean()
    return len(x) / weights.sum() * (away @ weights @ away) / (away @ away)


def test_global_index_against_all_permutations() -> None:
    found = make(VALUES, PAIRS)
    weights = dense(found)
    index, expected, variance = sa.moran(found, sa.RANDOMISATION)
    every = [
        index_of(weights, np.array(order)) for order in itertools.permutations(VALUES)
    ]
    assert index == pytest.approx(index_of(weights, found.values))
    assert expected == pytest.approx(np.mean(every))
    assert variance == pytest.approx(np.var(every))


def test_global_index_of_normal_values() -> None:
    """The moments of quadratic forms of normal values, from traces of matrices."""
    found = make(VALUES, PAIRS)
    n = len(VALUES)
    weights = dense(found)
    centre = np.eye(n) - 1 / n
    form = centre @ (weights + weights.T) @ centre / 2 * n / weights.sum()
    mean = np.trace(form) / (n - 1)
    square = (np.trace(form) ** 2 + 2 * np.trace(form @ form)) / ((n - 1) * (n + 1))
    _, expected, variance = sa.moran(found, sa.NORMALITY)
    assert expected == pytest.approx(mean)
    assert variance == pytest.approx(square - mean**2)


def test_local_index_against_all_permutations() -> None:
    """The feature keeps its value; the others are shuffled."""
    found = make(VALUES, PAIRS)
    weights = dense(found)
    away = found.values - found.values.mean()
    scale = (away**2).mean()
    index, z, near = sa.local_moran(found)
    for i in range(6):
        others = np.delete(np.arange(7), i)
        every = [
            away[i] * (weights[i, others] @ np.array(order)) / scale
            for order in itertools.permutations(away[others])
        ]
        exact = away[i] * (weights[i] @ away) / scale
        assert index[i] == pytest.approx(exact)
        assert z[i] == pytest.approx((exact - np.mean(every)) / np.std(every))
        assert near[i] == pytest.approx(weights[i] @ away / math.sqrt(scale))
    assert np.isnan([index[6], z[6]]).all()
    total = np.nansum(index) / weights.sum()
    assert total == pytest.approx(sa.moran(found, sa.NORMALITY)[0])


def test_hot_spots_against_all_permutations() -> None:
    found = make(VALUES, PAIRS)
    weights = (dense(found) > 0) + np.eye(7)
    z = sa.gi_star(found)
    every = np.array(list(itertools.permutations(VALUES)))
    for i in range(6):
        sums = every @ weights[i]
        exact = weights[i] @ found.values
        assert z[i] == pytest.approx((exact - sums.mean()) / sums.std())
    assert np.isnan(z[6])


@pytest.mark.parametrize("factor", [1e-200, 1.0, 1e200])
def test_the_unit_of_the_values_does_not_matter(factor: float) -> None:
    found = make(VALUES, PAIRS)
    scaled = make([v * factor for v in VALUES], PAIRS)
    assert sa.moran(scaled, sa.RANDOMISATION) == pytest.approx(
        sa.moran(found, sa.RANDOMISATION)
    )
    assert sa.gi_star(scaled)[:6] == pytest.approx(sa.gi_star(found)[:6])


def test_no_score_if_nothing_can_vary() -> None:
    # Feature 1 is next to all others; feature 0 is the only one that differs.
    found = make([5, 1, 1, 1], [(0, 1), (1, 0), (1, 2), (1, 3), (2, 3), (3, 2)])
    _, z, _ = sa.local_moran(found)
    assert np.isnan(z).tolist() == [True, True, False, False]
    assert np.isnan(sa.gi_star(found)).tolist() == [False, True, False, False]
    # A value equal to the average has an index of 0, whatever is around it.
    index, z, _ = sa.local_moran(make([2, 1, 3, 1, 3], [(0, 1), (1, 0), (2, 0)]))
    assert index[0] == 0
    assert np.isnan(z[0])


def test_probabilities() -> None:
    p = nb.two_sided(np.array([0, 1.959963984540054, -2.5758293035489004, np.nan]))
    assert p == pytest.approx([1, 0.05, 0.01, math.nan], nan_ok=True)


def test_correction_for_many_tests() -> None:
    """The example of Benjamini and Hochberg (1995), in which four are significant."""
    p = [
        *[0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344],
        *[0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0],
    ]
    mixed = np.array([*p[::-1], np.nan])
    result = nb.corrected(mixed)
    assert (result <= 0.05).sum() == 4
    assert result[14] == pytest.approx(0.0015)
    assert result[11] == pytest.approx(0.0095 * 15 / 4)
    assert result[0] == 1
    assert np.isnan(result[15])
    assert np.isnan(nb.corrected(np.array([np.nan]))).all()
