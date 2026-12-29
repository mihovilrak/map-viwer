"""The order of stops on a trip, compared with looking at every order."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from mapviewer.library import _tours
from mapviewer.library._tours import best_tour, improve, tour_cost


def _nothing() -> None:
    return None


def _lowest(costs: np.ndarray, start: int, closed: bool) -> float:
    others = [i for i in range(len(costs)) if i != start]
    return min(
        sum(costs[a, b] for a, b in itertools.pairwise([start, *order]))
        + (costs[order[-1], start] if closed else 0)
        for order in itertools.permutations(others)
    )


def _cost(costs: np.ndarray, tour: list[int], closed: bool) -> float:
    way = [*tour, tour[0]] if closed else tour
    return sum(costs[a, b] for a, b in itertools.pairwise(way))


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("count", [2, 3, 4, 7])
@pytest.mark.parametrize("seed", range(4))
def test_exact(count: int, closed: bool, seed: int) -> None:
    # Costs differ by direction, as with one-way streets.
    costs = np.random.default_rng(seed).uniform(1, 100, (count, count))
    start = seed % count
    tour = best_tour(costs, start, closed, _nothing)
    assert tour[0] == start
    assert sorted(tour) == list(range(count))
    assert _cost(costs, tour, closed) == pytest.approx(_lowest(costs, start, closed))


@pytest.mark.parametrize("closed", [True, False])
def test_improving_is_close_to_the_best(
    closed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    total = best = 0.0
    for seed in range(10):
        costs = np.random.default_rng(seed).uniform(1, 100, (9, 9))
        with monkeypatch.context() as patch:
            patch.setattr(_tours, "EXACT", 2)
            tour = best_tour(costs, 3, closed, _nothing)
        assert tour[0] == 3
        assert sorted(tour) == list(range(9))
        total += _cost(costs, tour, closed)
        best += _cost(costs, best_tour(costs, 3, closed, _nothing), closed)
    assert best <= total <= 1.1 * best


@pytest.mark.parametrize("closed", [True, False])
def test_points_on_a_circle(closed: bool) -> None:
    order = np.random.default_rng(1).permutation(40)
    angle = order / 40 * 2 * np.pi
    x, y = np.cos(angle), np.sin(angle)
    costs = np.hypot(x[:, None] - x, y[:, None] - y)
    tour = best_tour(costs, 5, closed, _nothing)
    side = 2 * np.sin(np.pi / 40)
    assert _cost(costs, tour, closed) == pytest.approx(side * (40 if closed else 39))


def test_improve_never_makes_it_worse() -> None:
    for seed in range(20):
        random = np.random.default_rng(seed)
        costs = random.uniform(0, 10, (15, 15))
        np.fill_diagonal(costs, 0)
        first = random.permutation(15).tolist()
        better = improve(costs, first)
        assert sorted(better) == list(range(15))
        assert tour_cost(costs, better) <= tour_cost(costs, first)


def test_free_ways() -> None:
    assert sorted(best_tour(np.zeros((20, 20)), 0, True, _nothing)) == list(range(20))


def test_it_can_be_stopped() -> None:
    def stop() -> None:
        raise InterruptedError

    for count in (10, 20):
        with pytest.raises(InterruptedError):
            best_tour(np.ones((count, count)), 0, True, stop)
