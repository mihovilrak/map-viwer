"""Variograms and kriging.

A variogram says how different values are at a distance: half of the mean square of
their differences. Kriging uses it to find the weights with the smallest expected
error. All functions work with plain arrays.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist

from mapviewer.errors import ToolError

SPHERICAL, EXPONENTIAL, GAUSSIAN = "spherical", "exponential", "gaussian"
MODELS = (SPHERICAL, EXPONENTIAL, GAUSSIAN)
MAX_SAMPLE = 2000
"""Most points whose pairs are compared for a variogram."""

_SAME = 1e-6
"""Metres: rounding can move a place that is exactly on a point."""

Numbers = np.ndarray[Any, np.dtype[np.float64]]
Drift = Callable[[Numbers], Numbers]
"""Returns the terms of a trend at places, a column for each."""


@dataclasses.dataclass(slots=True, frozen=True)
class Variogram:
    """A model of a variogram.

    Attributes:
        model: One of :data:`MODELS`.
        nugget: Difference between values at nearly the same place.
        sill: Difference between values far apart, with the nugget.
        reach: Distance from which values have nothing to do with each other. The
            exponential and Gaussian model only get close to the sill; there it is
            the distance at 95 % of the way.
    """

    model: str
    nugget: float
    sill: float
    reach: float

    def __call__(self, distance: Numbers) -> Numbers:
        """Return the difference at distances; 0 at the same place."""
        rise = _rise(self.model, distance / self.reach)
        value = self.nugget + (self.sill - self.nugget) * rise
        return np.where(distance > _SAME, value, 0.0)


def _rise(model: str, distance: Numbers) -> Numbers:
    """Return the shape of a model, from 0 to 1; distances as parts of the range."""
    if model == SPHERICAL:
        near = np.minimum(distance, 1)
        return 1.5 * near - 0.5 * near**3
    if model == EXPONENTIAL:
        return 1 - np.exp(-3 * distance)
    return 1 - np.exp(-3 * distance**2)


@dataclasses.dataclass(slots=True, frozen=True)
class Lags:
    """Differences between pairs of points, in classes by distance.

    Attributes:
        distance: Mean distance of the pairs of each class.
        difference: Half of the mean square of the differences.
        pairs: Number of pairs.
    """

    distance: Numbers
    difference: Numbers
    pairs: Numbers


def measure(
    places: Numbers,
    values: Numbers,
    classes: int = 15,
    farthest: float | None = None,
) -> Lags:
    """Compare all pairs of points up to a distance.

    Args:
        places: x and y of the points.
        values: Their values.
        classes: Number of classes.
        farthest: Largest distance; half of the largest one there is if ``None``.

    Raises:
        ToolError: If no two points are that close.
    """
    if len(values) > MAX_SAMPLE:
        chosen = np.random.default_rng(0).choice(len(values), MAX_SAMPLE, replace=False)
        places, values = places[chosen], values[chosen]
    distance = pdist(places)
    difference = pdist(values[:, None], "sqeuclidean") / 2
    if farthest is None:
        farthest = float(distance.max()) / 2 if len(values) > 3 else distance.max()
        farthest = max(farthest, float(distance.min()) * (1 + 1e-9))
    near = distance <= farthest
    if not near.any():
        raise ToolError(
            f"No two points are within {farthest:g} m; choose a larger distance"
        )
    place = np.minimum((distance[near] / farthest * classes).astype(int), classes - 1)
    pairs = np.bincount(place, minlength=classes).astype(float)
    used = pairs > 0
    return Lags(
        np.bincount(place, distance[near], classes)[used] / pairs[used],
        np.bincount(place, difference[near], classes)[used] / pairs[used],
        pairs[used],
    )


def fit(
    lags: Lags,
    model: str | None = None,
    nugget: float | None = None,
    sill: float | None = None,
    reach: float | None = None,
) -> Variogram:
    """Find the model that is closest to the measured differences.

    Classes with many pairs and short distances count more. Values that are given are
    not changed.

    Args:
        lags: The measured differences.
        model: One of :data:`MODELS`; the best of all if ``None``.
        nugget: Given nugget.
        sill: Given sill.
        reach: Given range.

    Raises:
        ToolError: If the given values contradict each other.
    """
    if nugget is not None and sill is not None and nugget > sill:
        raise ToolError("The nugget must not be above the sill")
    found = [
        _fit_one(lags, name, nugget, sill, reach)
        for name in (MODELS if model is None else (model,))
    ]
    return min(found, key=lambda pair: pair[0])[1]


def _fit_one(
    lags: Lags,
    model: str,
    nugget: float | None,
    sill: float | None,
    reach: float | None,
) -> tuple[float, Variogram]:
    top = max(float(lags.difference.max()), 1e-300)
    far = float(lags.distance.max())
    weights = np.sqrt(lags.pairs) / lags.distance
    weights = weights / weights.max()

    def variogram(x: Numbers) -> Variogram:
        # The nugget is searched as a part of the sill, so it never gets above it.
        level = sill if sill is not None else float(x[1]) * top
        if nugget is not None:
            low = nugget
            level = max(level, nugget)
        else:
            low = float(x[0]) * level
        return Variogram(
            model, low, level, reach if reach is not None else float(x[2]) * far
        )

    def error(x: Numbers) -> Numbers:
        return (variogram(x)(lags.distance) - lags.difference) / top * weights

    limits = ([0.0, 1e-6, 1e-3], [1.0, 10.0, 10.0])
    tries = [
        least_squares(error, start, bounds=limits)
        for start in ([0.05, 0.9, 0.3], [0.05, 1.0, 0.9], [0.6, 1.0, 0.6])
    ]
    best = min(tries, key=lambda t: t.cost)
    return float(best.cost), variogram(best.x)


class Kriging:
    """Kriging with a given variogram.

    The weights of the nearest points add up to 1, and their expected error is as
    small as possible. With a trend, the weights also keep its terms.
    """

    def __init__(
        self,
        places: Numbers,
        values: Numbers,
        variogram: Variogram,
        neighbours: int,
        drift: Drift | None = None,
    ) -> None:
        """Prepare the calculation.

        Args:
            places: x and y of the points; all different.
            values: Their values.
            variogram: The model.
            neighbours: How many of the nearest points are used for each place.
            drift: The terms of a trend, without the constant one.

        Raises:
            ToolError: If there are too few points for the trend, or the variogram
                is flat.
        """
        if not variogram.sill > 0:
            raise ToolError("The sill must be above 0")
        self.places, self.values, self.variogram = places, values, variogram
        self.count = min(neighbours, len(values))
        self.tree = KDTree(places)
        self.terms = np.ones((len(values), 1))
        self.drift = drift
        if drift is not None:
            self.terms = np.column_stack([self.terms, drift(places)])
            if self.count < self.terms.shape[1] + 1:
                raise ToolError(
                    f"At least {self.terms.shape[1] + 1} points and neighbours are"
                    " needed for this trend"
                )

    def weights(self, places: Numbers) -> tuple[Any, Numbers, Numbers]:
        """Return the points used for each place, their weights and the variance."""
        if self.count == len(self.values):
            chosen = np.broadcast_to(np.arange(self.count), (len(places), self.count))
            matrix = self._matrix(chosen[:1])
        else:
            _, chosen = self.tree.query(places, k=self.count)
            chosen = chosen.reshape(len(places), self.count)
            matrix = self._matrix(chosen)
        away = np.hypot(*np.moveaxis(self.places[chosen] - places[:, None], 2, 0))
        size = self.count
        right = np.ones((len(places), size + self.terms.shape[1]))
        # Differences are divided by the sill, so that all numbers are about 1.
        right[:, :size] = 1 - self.variogram(away) / self.variogram.sill
        if self.drift is not None:
            right[:, size + 1 :] = self.drift(places)
        found = _solve(matrix, right)
        weights = found[:, :size]
        variance = self.variogram.sill * (1 - (found * right).sum(axis=1))
        return chosen, weights, np.maximum(variance, 0)

    def _matrix(self, chosen: Any) -> Numbers:
        """Return the system of equations for sets of points."""
        size, terms = self.count, self.terms.shape[1]
        spots = self.places[chosen]
        away = np.hypot(*np.moveaxis(spots[:, :, None] - spots[:, None], 3, 0))
        matrix = np.zeros((len(chosen), size + terms, size + terms))
        matrix[:, :size, :size] = 1 - self.variogram(away) / self.variogram.sill
        # Makes nearly singular systems solvable; far below any real nugget.
        matrix[:, np.arange(size), np.arange(size)] += 1e-10
        matrix[:, :size, size:] = self.terms[chosen]
        matrix[:, size:, :size] = np.moveaxis(self.terms[chosen], 1, 2)
        return matrix

    def __call__(self, places: Numbers) -> tuple[Numbers, Numbers]:
        """Return the estimates at places and their standard errors."""
        chosen, weights, variance = self.weights(places)
        middle = self.values.mean()
        return (
            middle + ((self.values[chosen] - middle) * weights).sum(axis=1),
            np.sqrt(variance),
        )


def _solve(matrix: Numbers, right: Numbers) -> Numbers:
    """Solve one system of equations for each place, or the same one for all."""
    try:
        if len(matrix) == 1:
            return np.linalg.solve(matrix[0], right.T).T
        return np.linalg.solve(matrix, right[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        raise ToolError(
            "The nearest points do not fix the trend, for example because they are on"
            " one line; use more neighbours or a simpler trend"
        ) from None


def trend(order: int, scale: float) -> Drift:
    """Return the terms of a plane or a curved surface.

    Args:
        order: 1 for a plane, 2 for a curved surface.
        scale: Size of the area, so that all terms are about 1.
    """

    def terms(places: Numbers) -> Numbers:
        x, y = (places / scale).T
        columns = [x, y]
        if order == 2:
            columns += [x * x, x * y, y * y]
        return np.column_stack(columns)

    return terms
