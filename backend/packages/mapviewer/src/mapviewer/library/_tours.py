"""The order of stops on a trip. Works on a matrix of costs only."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

EXACT = 12
"""Most stops for which all orders are looked at."""
_STARTS = 24

Matrix = np.ndarray[Any, np.dtype[np.float64]]


def tour_cost(costs: Matrix, tour: list[int]) -> float:
    """Return the cost of a tour, with the way back to its first stop."""
    return float(costs[tour, [*tour[1:], tour[0]]].sum())


def best_tour(
    costs: Matrix, start: int, closed: bool, tick: Callable[[], None]
) -> list[int]:
    """Return an order of all stops with a low total cost.

    Args:
        costs: Cost from each stop (row) to each other; they can differ by direction.
        start: Number of the first stop.
        closed: Whether the way back to the start counts.
        tick: Called now and then; it raises to stop the work.
    """
    count = len(costs)
    costs = costs.copy()
    np.fill_diagonal(costs, 0)
    if not closed:
        costs[:, start] = 0
    if count <= 2:
        return [start, *(i for i in range(count) if i != start)]
    if count <= EXACT:
        return _exact(costs, start, tick)
    best: list[int] = []
    lowest = np.inf
    firsts = np.unique(np.linspace(0, count - 1, _STARTS).astype(int)).tolist()
    for first in firsts:
        tick()
        tour = improve(costs, _nearest_next(costs, first))
        cost = tour_cost(costs, tour)
        if cost < lowest - 1e-9 * abs(cost):
            best, lowest = tour, cost
    place = best.index(start)
    return best[place:] + best[:place]


def _exact(costs: Matrix, start: int, tick: Callable[[], None]) -> list[int]:
    """Look at all sets of stops visited so far (Held and Karp)."""
    others = [i for i in range(len(costs)) if i != start]
    count = len(others)
    between = costs[np.ix_(others, others)]
    size = 1 << count
    lowest = np.full((size, count), np.inf)
    before = np.zeros((size, count), np.int64)
    lowest[1 << np.arange(count), np.arange(count)] = costs[start, others]
    for visited in range(1, size):
        if visited % 256 == 0:
            tick()
        for last in range(count):
            if not visited >> last & 1 or visited == 1 << last:
                continue
            ways = lowest[visited ^ (1 << last)] + between[:, last]
            before[visited, last] = ways.argmin()
            lowest[visited, last] = ways.min()
    visited = size - 1
    last = int((lowest[visited] + costs[others, start]).argmin())
    tour = []
    while visited:
        tour.append(others[last])
        visited, last = visited ^ (1 << last), int(before[visited, last])
    return [start, *tour[::-1]]


def _nearest_next(costs: Matrix, first: int) -> list[int]:
    """Go to the nearest stop that was not visited yet, again and again."""
    left = np.ones(len(costs), bool)
    tour = [first]
    left[first] = False
    while left.any():
        ways = np.where(left, costs[tour[-1]], np.inf)
        tour.append(int(ways.argmin()))
        left[tour[-1]] = False
    return tour


def improve(costs: Matrix, tour: list[int]) -> list[int]:
    """Turn parts of a tour around and move them, as long as that saves something."""
    count = len(tour)
    least = 1e-9 * max(tour_cost(costs, tour), 1e-300)
    for _ in range(50 * count):
        order = np.array(tour)
        saved, change = _best_turn(costs, order)
        for length in range(1, min(4, count - 2)):
            other = _best_move(costs, order, length)
            if other[0] > saved:
                saved, change = other
        if saved <= least:
            break
        tour = change.tolist()
    return tour


def _best_turn(costs: Matrix, order: Any) -> tuple[float, Any]:
    """Return what turning around the best part saves, and the new order."""
    count = len(order)
    following = np.roll(order, -1)
    ahead = np.concatenate([[0], np.cumsum(costs[order[:-1], order[1:]])])
    back = np.concatenate([[0], np.cumsum(costs[order[1:], order[:-1]])])
    # The part goes from position i + 1 to j; the first stop stays in its place.
    i, j = np.triu_indices(count, 1)
    a, b, c, d = order[i], order[i + 1], order[j], following[j]
    saved = (
        costs[a, b]
        + costs[c, d]
        - costs[a, c]
        - costs[b, d]
        + (ahead[j] - ahead[i + 1])
        - (back[j] - back[i + 1])
    )
    best = int(saved.argmax())
    low, high = int(i[best]) + 1, int(j[best]) + 1
    new = np.concatenate([order[:low], order[low:high][::-1], order[high:]])
    return float(saved[best]), new


def _best_move(costs: Matrix, order: Any, length: int) -> tuple[float, Any]:
    """Return what moving the best part of some stops saves, and the new order."""
    count = len(order)
    best, change = 0.0, order
    for first in range(count):
        turned = np.roll(order, -first)
        part, rest = turned[:length], turned[length:]
        gap = costs[rest[-1], part[0]] + costs[part[-1], rest[0]]
        gap -= costs[rest[-1], rest[0]]
        added = (
            costs[rest[:-1], part[0]]
            + costs[part[-1], rest[1:]]
            - costs[rest[:-1], rest[1:]]
        )
        place = int(added.argmin())
        saved = float(gap - added[place])
        if saved > best:
            best = saved
            change = np.concatenate([rest[: place + 1], part, rest[place + 1 :]])
    return best, change
