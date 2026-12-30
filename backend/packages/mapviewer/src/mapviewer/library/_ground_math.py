"""Published methods that find the ground among the points of a cloud.

All take positions in metres, one row of x, y and z for each point, and return whether
each point belongs to the ground.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from mapviewer.library._point_math import (
    Numbers,
    Progress,
    Raster,
    bilinear,
    cell_numbers,
    disk,
    fill_gaps,
    keys_of,
    opening,
)

MOST_CELLS = 25_000_000
"""Most cells of the surfaces that the filters use."""
CLOTH_CELLS = 4_000_000

_LOW_SLOPE = 5.0
"""Slope of a hole that cannot be real, as in the paper about SMRF: 500 %."""


def _lowest_surface(raster: Raster, heights: Numbers) -> Numbers:
    """Return the lowest height in each cell, without holes and single deep points."""
    cells = fill_gaps(raster.lowest(heights))
    deep = opening(-cells, disk(1)) < -cells - _LOW_SLOPE * raster.size
    if deep.any() and not deep.all():
        cells = fill_gaps(np.where(deep, np.nan, cells))
    return cells


def smrf(
    points: Numbers,
    cell: float,
    window: float,
    slope: float,
    distance: float,
    scaling: float,
    progress: Progress,
) -> Numbers:
    """Find the ground with the simple morphological filter of Pingel et al. (2013).

    Args:
        points: The points.
        cell: Side of a cell.
        window: Largest object to remove, as a radius.
        slope: Steepest rise of the ground, as a ratio.
        distance: How far from the surface ground points can be.
        scaling: Added to the distance for each unit of slope.
        progress: Called with the progress.
    """
    raster = Raster.over(points, cell, MOST_CELLS)
    heights = points[:, 2]
    first = _lowest_surface(raster, heights)
    objects = np.isnan(raster.lowest(heights))
    current = first
    steps = max(1, math.ceil(window / cell - 1e-9))
    for radius in range(1, steps + 1):
        progress(0.7 * radius / steps)
        opened = opening(current, disk(radius))
        objects |= current - opened > slope * radius * cell
        current = opened
    if objects.all():
        objects = np.zeros_like(objects)
    ground = fill_gaps(np.where(objects, np.nan, first))
    progress(0.9)
    steepness = _steepness(ground, cell)
    height = bilinear(ground, raster.y, raster.x)
    allowed = distance + scaling * bilinear(steepness, raster.y, raster.x)
    return np.abs(heights - height) <= allowed


def _steepness(cells: Numbers, size: float) -> Numbers:
    """Return the slope of a surface as a ratio."""
    total = np.zeros(cells.shape)
    for axis in (0, 1):
        if cells.shape[axis] > 1:
            total += np.gradient(cells, size, axis=axis) ** 2
    return np.sqrt(total)


def pmf(
    points: Numbers,
    cell: float,
    window: float,
    slope: float,
    initial: float,
    most: float,
    progress: Progress,
) -> Numbers:
    """Find the ground with the progressive morphological filter, Zhang et al. (2003).

    Args:
        points: The points.
        cell: Side of a cell.
        window: Widest object to remove.
        slope: Steepest rise of the ground, as a ratio.
        initial: How far above the surface points can be with the smallest window.
        most: The same for the largest windows.
        progress: Called with the progress.
    """
    raster = Raster.over(points, cell, MOST_CELLS)
    heights = points[:, 2]
    current = _lowest_surface(raster, heights)
    first = bilinear(current, raster.y, raster.x)
    ground = heights - first >= -most
    radii = [1]
    while (2 * radii[-1] + 1) * cell < window:
        radii.append(radii[-1] * 2)
    before = 1
    for number, radius in enumerate(radii):
        progress(number / len(radii))
        width = 2 * radius + 1
        allowed = initial
        if width > 3:
            allowed = min(most, slope * (width - before) * cell + initial)
        current = opening(current, disk(radius))
        ground &= heights - bilinear(current, raster.y, raster.x) <= allowed
        before = width
    return ground


_SINGLE = (0.0, 0.3, 0.51, 0.657)
_DOUBLE = (0.0, 0.3, 0.42, 0.468)
"""Share of a difference that is evened out at once, for each number of repetitions."""


def cloth(
    points: Numbers,
    cell: float,
    rigidness: int,
    distance: float,
    steep: bool,
    iterations: int,
    progress: Progress,
) -> Numbers:
    """Find the ground by letting a cloth fall on the upside-down points.

    This is the cloth simulation of Zhang et al. (2016).

    Args:
        points: The points.
        cell: Distance between two knots of the cloth.
        rigidness: 1 for mountains to 3 for flat land.
        distance: How far from the cloth ground points can be.
        steep: Press the cloth to the ground near places where it touches it.
        iterations: Most steps of the simulation.
        progress: Called with the progress.
    """
    raster = Raster.over(points, cell, CLOTH_CELLS)
    floor = -_lowest_surface(raster, points[:, 2])
    height = np.full(floor.shape, floor.max() + 0.05)
    before = height.copy()
    free = np.ones(floor.shape, bool)
    fall = 0.2 * 0.65**2
    for number in range(iterations):
        if number % 10 == 0:
            progress(0.9 * number / iterations)
        speed = (height - before) * 0.99
        before = height.copy()
        height = np.where(free, height + speed - fall, height)
        for step in (1, 2):
            _even_out(height, free, step, rigidness)
        touching = height < floor
        height[touching] = floor[touching]
        free &= ~touching
        if not free.any() or np.abs(height - before)[free].max() < 0.005:
            break
    if steep:
        _press(height, floor, free)
    return np.abs(points[:, 2] + bilinear(height, raster.y, raster.x)) <= distance


def _even_out(height: Numbers, free: Numbers, step: int, rigidness: int) -> None:
    """Pull neighbours in the cloth to the same height."""
    rows, columns = height.shape
    for down, right in ((0, 1), (1, 0), (1, 1), (1, -1)):
        down, right = down * step, right * step
        if down >= rows or abs(right) >= columns:
            continue
        a = (slice(0, rows - down), slice(max(0, -right), columns - max(0, right)))
        b = (slice(down, rows), slice(max(0, right), columns - max(0, -right)))
        difference = height[b] - height[a]
        both = free[a] & free[b]
        # All pairs in one direction move at once, and each knot is in two of them.
        share = np.where(both, _DOUBLE[rigidness], _SINGLE[rigidness]) / 2
        move = difference * share
        change = np.zeros(height.shape)
        change[a] += move
        change[b] -= move
        height += np.where(free, change, 0)


def _press(height: Numbers, floor: Numbers, free: Numbers) -> None:
    """Lay the free parts of the cloth on the ground where it goes on evenly."""
    cross = ndimage.generate_binary_structure(2, 1)
    while True:
        fixed = ~free
        # Height of the fixed neighbour that is closest to the floor of a free knot.
        best = np.full(floor.shape, np.inf)
        for axis in (0, 1):
            for shift in (1, -1):
                near = np.roll(np.where(fixed, floor, np.inf), shift, axis)
                edge = [slice(None)] * 2
                edge[axis] = slice(0, 1) if shift == 1 else slice(-1, None)
                near[tuple(edge)] = np.inf
                best = np.minimum(best, np.abs(near - floor))
        found = free & ndimage.binary_dilation(fixed, cross)
        found &= (best < 0.3) & (height - floor < 0.3)
        if not found.any():
            return
        height[found] = floor[found]
        free &= ~found


def skewness(heights: Numbers) -> Numbers:
    """Find the ground by skewness balancing, Bartels et al. (2006).

    Heights of bare ground are spread evenly around their mean. Objects on it make the
    distribution lean to one side, so the highest points are removed until it does not.
    """
    order = np.argsort(heights, kind="stable")
    ordered = heights[order] - heights.mean()
    count = np.arange(1, len(heights) + 1)
    mean = np.cumsum(ordered) / count
    square = np.cumsum(ordered**2) / count
    cube = np.cumsum(ordered**3) / count
    # The third moment has the sign of the skewness.
    third = cube - 3 * mean * square + 2 * mean**3
    small = 1e-12 * np.maximum(np.abs(ordered).max(), 1e-300) ** 3
    kept = int(np.flatnonzero(third <= small)[-1])
    return heights <= heights[order[kept]]


def low_noise(points: Numbers, cell: float, gap: float) -> Numbers:
    """Find points far below all others: the extended local minimum, Chen et al. (2012).

    In each cell, the lowest point is noise if the next one is much higher; then the
    second lowest is looked at, and so on.
    """
    heights = points[:, 2]
    keys = keys_of(cell_numbers(points[:, :2], cell))
    order = np.lexsort((heights, keys))
    same = keys[order[1:]] == keys[order[:-1]]
    alone = np.append(same & (np.diff(heights[order]) >= gap), False)
    # Number of points of the cell, up to this one, that are not alone.
    others = np.cumsum(~alone)
    starts = np.flatnonzero(np.diff(keys[order], prepend=keys.min() - 1))
    before = np.repeat(
        others[starts] - ~alone[starts], np.diff(np.append(starts, len(order)))
    )
    result = np.zeros(len(points), bool)
    result[order] = alone & (others == before)
    return result


def trees(
    raster: Raster, canopy: Numbers, minimum: float, spacing: float
) -> tuple[Numbers, Numbers]:
    """Divide a canopy into trees by climbing from each cell to a top.

    This is a watershed of the upside-down canopy: water that falls on a cell would run
    to the top of its tree. Tops with a higher cell within the spacing are no trees of
    their own and join the one there.

    Args:
        raster: The cells.
        canopy: Height above the ground of each cell, without empty ones.
        minimum: Lowest height of a tree.
        spacing: Smallest distance between two tops.

    Returns:
        The number of the tree of each cell, from 1 for the highest; 0 without a tree.
        And the cell of the top of each tree.
    """
    # Tiny differences decide between cells with the same height.
    size = canopy.size
    rank = np.empty(size, np.int64)
    rank[np.lexsort((-np.arange(size), canopy.ravel()))] = np.arange(size)
    ranks = rank.reshape(canopy.shape)
    cell_of = np.argsort(rank)

    def climb(shape: Numbers) -> Numbers:
        best = ndimage.maximum_filter(ranks, footprint=shape, mode="constant", cval=-1)
        return cell_of[best.ravel()]

    def follow(goal: Numbers) -> Numbers:
        while True:
            further = goal[goal]
            if (further == goal).all():
                return goal
            goal = further

    near = follow(climb(np.ones((3, 3), bool)))
    radius = max(1, round(spacing / raster.size))
    top = np.arange(size)
    tops = np.unique(near)
    # The highest cell near a top belongs to another tree, or is the top itself.
    top[tops] = near[climb(disk(radius).astype(bool))[tops]]
    top = follow(top)
    owner = top[near]
    heights = canopy.ravel()
    high = np.unique(owner)
    high = high[heights[high] >= minimum]
    high = high[np.argsort(-rank[high])]
    numbers = np.zeros(size, np.int64)
    numbers[high] = np.arange(1, len(high) + 1)
    found = numbers[owner]
    found[heights < minimum] = 0
    return found, high
