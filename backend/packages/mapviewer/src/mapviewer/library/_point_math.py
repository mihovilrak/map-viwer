"""Calculations with points: cells, neighbours, groups and ground filters.

Everything here works with NumPy arrays only; positions are in metres, one row of x, y
and z for each point.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from mapviewer.errors import ToolError

Numbers = np.ndarray[Any, np.dtype[Any]]
Progress = Callable[[float], None]
"""Gets the share of the work that is done, and stops it if the run is cancelled."""

_TINY = 1e-6
"""Share of a cell by which a point can be beside a border and still count as on it."""
_PART = 100_000
MOST_CORNERS = 1_000_000
"""Most points that are joined with triangles; this many need about 1 GB."""
_MOST_PAIRS = 3_000_000_000


def cell_numbers(values: Numbers, size: float) -> Numbers:
    """Return the number of the cell of each coordinate, counted from 0.

    A cell has its lower border, but not its upper one. Coordinates that are on a
    border but for a rounding error are taken as on it.
    """
    return np.floor(values / size + _TINY).astype(np.int64)


def small_cells(points: Numbers, reach: float) -> Numbers:
    """Return a key for cubes in which no two points are farther apart than a reach."""
    size = reach / math.sqrt(3) * (1 - 1e-9)
    return keys_of(np.floor(points / size).astype(np.int64))


def parts(count: int, progress: Progress | None = None) -> Iterator[slice]:
    """Divide the work for many points."""
    for start in range(0, count, _PART):
        if progress is not None:
            progress(start / count)
        yield slice(start, min(count, start + _PART))


def keys_of(cells: Numbers) -> Numbers:
    """Return a number for each row of whole numbers, the same for equal rows only.

    Raises:
        ToolError: If the cells reach too far.
    """
    low = cells.min(axis=0)
    spans = (cells.max(axis=0) - low + 1).tolist()
    if math.prod(spans) >= 2**62:
        raise ToolError(
            "The cells are too small for the extent of the points; choose larger ones"
        )
    keys = np.zeros(len(cells), np.int64)
    for axis, span in enumerate(spans):
        keys = keys * span + (cells[:, axis] - low[axis])
    return keys


def first_of_each(keys: Numbers, order: Numbers | None = None) -> Numbers:
    """Return the position of the first row with each key, in ascending order.

    Args:
        keys: The keys.
        order: Smallest counts first; the position in the file breaks ties.
    """
    sorting = (
        np.argsort(keys, kind="stable") if order is None else np.lexsort((order, keys))
    )
    starts = np.flatnonzero(np.diff(keys[sorting], prepend=keys.min() - 1))
    return np.sort(sorting[starts])


# --- surfaces


def fill_gaps(cells: Numbers) -> Numbers:
    """Fill cells without a value (NaN) from those around them.

    Gaps are joined with triangles between the cells at their edges, so that an even
    slope goes on; beyond the outermost cells, the nearest one counts.
    """
    empty = np.isnan(cells)
    if not empty.any() or empty.all():
        return cells
    filled = cells.copy()
    near = ndimage.binary_dilation(empty, np.ones((3, 3), bool)) & ~empty
    known = np.argwhere(near).astype(float)
    wanted = np.argwhere(empty).astype(float)
    values = surface(known, cells[near], wanted)
    filled[empty] = values
    return filled


def surface(known: Numbers, values: Numbers, wanted: Numbers) -> Numbers:
    """Interpolate between points with triangles; beyond them, the nearest counts.

    Args:
        known: Positions with a value, one row for each.
        values: Their values.
        wanted: Positions to find the value of.
    """
    result = triangles(known, values, wanted)
    outside = np.isnan(result)
    if outside.any():
        result[outside] = values[cKDTree(known).query(wanted[outside])[1]]
    return result


def corners(known: Numbers) -> Numbers:
    """Return which positions to join with triangles: all, or an even choice of them."""
    count = len(known)
    if count <= MOST_CORNERS:
        return np.arange(count)
    low, high = known.min(axis=0), known.max(axis=0)
    size = math.sqrt(max(1e-12, float(np.prod(high - low))) / MOST_CORNERS)
    chosen = np.arange(count)
    while len(chosen) > MOST_CORNERS:
        chosen = first_of_each(keys_of(np.floor((known - low) / size).astype(np.int64)))
        size *= 1.2
    return chosen


def triangles(known: Numbers, values: Numbers, wanted: Numbers) -> Numbers:
    """Interpolate between points with triangles; NaN outside of all of them."""
    mesh = mesh_of(known)
    if mesh is None:
        return np.full(len(wanted), np.nan)
    chosen, middle, triangulation = mesh
    find = LinearNDInterpolator(triangulation, values[chosen])
    wanted = wanted - middle
    result = np.empty(len(wanted))
    # The search for a triangle starts at the last one, so near positions come together.
    for part in np.array_split(_snake(wanted), max(1, len(wanted) // 1_000_000)):
        result[part] = find(wanted[part])
    return result


def mesh_of(known: Numbers) -> tuple[Numbers, Numbers, Delaunay] | None:
    """Join positions with triangles.

    Returns:
        The positions that are used, their middle, which was subtracted, and the
        triangles; ``None`` if all are on one line.
    """
    if len(known) < 3:
        return None
    chosen = corners(known)
    middle = known.mean(axis=0)
    try:
        return chosen, middle, Delaunay(known[chosen] - middle)
    except (QhullError, ValueError):
        return None


def _snake(places: Numbers) -> Numbers:
    """Return an order that goes along strips, one to the east and the next back."""
    if not len(places):
        return np.arange(0)
    low = places.min(axis=0)
    height = max(1e-12, float(np.ptp(places[:, 1]))) / math.sqrt(len(places)) * 2
    strip = np.floor((places[:, 1] - low[1]) / height).astype(np.int64)
    along = np.where(strip % 2, -places[:, 0], places[:, 0])
    return np.lexsort((along, strip))


def disk(radius: int) -> Numbers:
    """Return the cells within a radius around a cell."""
    steps = np.arange(-radius, radius + 1)
    return (steps**2 + steps[:, None] ** 2 <= radius**2).astype(np.uint8)


def opening(heights: Numbers, shape: Numbers) -> Numbers:
    """Remove everything from a surface that is narrower than a shape."""
    base = float(heights.mean())
    moved = (heights - base).astype(np.float32)
    # Beyond the edge there is nothing, neither high nor low.
    return cv2.morphologyEx(moved, cv2.MORPH_OPEN, shape).astype(float) + base


def bilinear(cells: Numbers, rows: Numbers, columns: Numbers) -> Numbers:
    """Return values between cell centres; 0 is the centre of the first cell."""
    return ndimage.map_coordinates(cells, [rows, columns], order=1, mode="nearest")


@dataclasses.dataclass(slots=True, frozen=True)
class Raster:
    """Square cells over points, rows from south to north.

    Attributes:
        size: Side of a cell in metres.
        row: Row of each point.
        column: Column of each point.
        rows: Number of rows.
        columns: Number of columns.
        y: Position of each point in rows; 0 is the centre of the first.
        x: Position in columns.
    """

    size: float
    row: Numbers
    column: Numbers
    rows: int
    columns: int
    y: Numbers
    x: Numbers

    @classmethod
    def over(cls, points: Numbers, size: float, most: int) -> Raster:
        """Lay cells over points.

        Raises:
            ToolError: If there would be too many.
        """
        x, y = points[:, 0] / size, points[:, 1] / size
        row, column = cell_numbers(points[:, 1], size), cell_numbers(points[:, 0], size)
        south, west = int(row.min()), int(column.min())
        rows, columns = int(row.max()) - south + 1, int(column.max()) - west + 1
        if rows * columns > most:
            raise ToolError(
                f"{rows * columns:,} cells are too many, this tool can use {most:,}."
                " Choose larger cells, or divide the cloud into tiles. Single points"
                " far from all others also make many cells"
            )
        return cls(
            size,
            row - south,
            column - west,
            rows,
            columns,
            y - south - 0.5,
            x - west - 0.5,
        )

    @property
    def cell(self) -> Numbers:
        """Number of the cell of each point."""
        return self.row * self.columns + self.column

    def lowest(self, heights: Numbers, chosen: Numbers | None = None) -> Numbers:
        """Return the lowest height in each cell, NaN without points."""
        cells = np.full(self.rows * self.columns, np.inf)
        cell = self.cell
        if chosen is not None:
            cell, heights = cell[chosen], heights[chosen]
        np.minimum.at(cells, cell, heights)
        cells[np.isinf(cells)] = np.nan
        return cells.reshape(self.rows, self.columns)


# --- neighbours


def nearest(
    points: Numbers, count: int, progress: Progress, tree: cKDTree | None = None
) -> Iterator[tuple[slice, Numbers, Numbers]]:
    """Find the nearest points of each point, the point itself among them.

    Yields:
        A part of the points, the distances and the numbers of the neighbours.
    """
    tree = tree or cKDTree(points)
    for part in parts(len(points), progress):
        distances, found = tree.query(points[part], k=[*range(1, count + 1)])
        yield part, distances, found


def check_neighbours(count: int, neighbours: int) -> None:
    """Raise :class:`ToolError` if there are not enough points."""
    if count <= neighbours:
        raise ToolError(
            f"{neighbours} neighbours need more than {neighbours} points, but there are"
            f" only {count}"
        )


def count_within(points: Numbers, radius: float, progress: Progress) -> Numbers:
    """Count the points within a distance of each point, itself included.

    Raises:
        ToolError: If this would take too long.
    """
    tree = cKDTree(points)
    sample = points[:: max(1, len(points) // 500)]
    usual = tree.query_ball_point(sample, radius, return_length=True).mean()
    if usual * len(points) > _MOST_PAIRS:
        raise ToolError(
            f"About {usual:,.0f} points are within {radius:g} m of each point, which"
            " would take too long; choose a smaller distance or thin the points first"
        )
    counts = np.empty(len(points), np.int64)
    for part in parts(len(points), progress):
        counts[part] = tree.query_ball_point(points[part], radius, return_length=True)
    return counts


@dataclasses.dataclass(slots=True)
class Shape:
    """How the neighbours of some points are spread.

    Attributes:
        sizes: Three variances, the smallest first.
        axes: Their directions, as columns; the first is at right angles to a surface.
        offset: Distance of the point from the plane through its neighbours, along the
            first direction.
    """

    sizes: Numbers
    axes: Numbers
    offset: Numbers


def shapes(points: Numbers, found: Numbers, part: slice) -> Shape:
    """Describe the neighbours of points by their covariance matrix."""
    around = points[found]
    middle = around.mean(axis=1, keepdims=True)
    around = around - middle
    matrix = np.einsum("nki,nkj->nij", around, around) / found.shape[1]
    sizes, axes = np.linalg.eigh(matrix)
    # Tiny negative values are rounding errors.
    sizes = np.maximum(sizes, 0)
    offset = np.einsum("ni,ni->n", points[part] - middle[:, 0], axes[:, :, 0])
    return Shape(sizes, axes, offset)


# --- thinning


def thin_by_distance(points: Numbers, spacing: float, progress: Progress) -> Numbers:
    """Choose points so that no two are closer than a distance.

    Every other point is closer than that to one of the chosen ones. Points at the
    start of the file are preferred.

    Returns:
        Whether each point is chosen.
    """
    chosen = np.zeros(len(points), bool)
    left = np.arange(len(points))
    # Coordinates are rounded, so points at just this distance can seem closer.
    reach = spacing * (1 - 1e-6)
    keys = small_cells(points, reach)
    while len(left):
        progress(1 - len(left) / len(points))
        candidates = left[first_of_each(keys[left])]
        pairs = cKDTree(points[candidates]).query_pairs(reach, output_type="ndarray")
        good = np.ones(len(candidates), bool)
        good[pairs.max(axis=1)] = False
        new = candidates[good]
        chosen[new] = True
        tree = cKDTree(points[new])
        free = np.empty(len(left), bool)
        for part in parts(len(left)):
            distance, _ = tree.query(points[left[part]])
            free[part] = distance > reach
        left = left[free]
    return chosen


def farthest(points: Numbers, count: int, progress: Progress) -> Numbers:
    """Choose points one by one, each as far as possible from those before.

    The first is the one farthest from the middle of all.
    """
    apart = ((points - points.mean(axis=0)) ** 2).sum(axis=1)
    chosen = [int(np.argmax(apart))]
    apart = ((points - points[chosen[0]]) ** 2).sum(axis=1)
    while len(chosen) < count:
        if len(chosen) % 50 == 0:
            progress(len(chosen) / count)
        new = int(np.argmax(apart))
        if apart[new] <= 0:
            # Only copies of chosen points are left.
            rest = np.setdiff1d(np.arange(len(points)), chosen)
            chosen.extend(rest[: count - len(chosen)].tolist())
            break
        chosen.append(new)
        np.minimum(apart, ((points - points[new]) ** 2).sum(axis=1), out=apart)
    result = np.zeros(len(points), bool)
    result[chosen] = True
    return result


# --- groups


def groups(
    points: Numbers, distance: float, minimum: int, progress: Progress
) -> Numbers:
    """Group points by density, as DBSCAN does.

    A point with at least ``minimum`` points within the distance, itself included, is a
    core point. Core points within the distance of each other are in the same group;
    other points join the nearest core point within the distance.

    Returns:
        The number of the group of each point, from 0; -1 without a group.
    """
    labels = np.full(len(points), -1, np.int64)
    if len(points) < minimum:
        return labels
    tree = cKDTree(points)
    core = np.ones(len(points), bool)
    if minimum > 1:
        for part in parts(len(points), lambda f: progress(0.3 * f)):
            apart, _ = tree.query(points[part], k=[minimum])
            core[part] = apart[:, 0] <= distance
    if not core.any():
        return labels
    inner = points[core]
    joined = _joined(inner, distance, lambda f: progress(0.3 + 0.5 * f))
    labels[core] = joined
    outer = np.flatnonzero(~core)
    if len(outer):
        inner_tree = cKDTree(inner)
        for part in parts(len(outer), lambda f: progress(0.8 + 0.2 * f)):
            apart, found = inner_tree.query(points[outer[part]])
            near = apart <= distance
            labels[outer[part][near]] = joined[found[near]]
    return labels


def _joined(points: Numbers, distance: float, progress: Progress) -> Numbers:
    """Number the points so that chains with steps up to a distance are together."""
    count = len(points)
    known = min(16, count)
    tree = cKDTree(points)
    _, cells = np.unique(small_cells(points, distance), return_inverse=True)
    cell_count = int(cells.max()) + 1
    full = np.zeros(count, bool)
    links = [np.empty((0, 2), np.int64)]
    for part in parts(count, lambda f: progress(0.8 * f)):
        apart, found = tree.query(points[part], k=[*range(1, known + 1)])
        near = apart <= distance
        full[part] = near[:, -1] & (known < count)
        one = np.repeat(cells[part], near.sum(axis=1))
        links.append(np.unique(np.column_stack([one, cells[found[near]]]), axis=0))
    labels = _components(np.concatenate(links), cell_count)
    # Only pairs of points that both have more neighbours can still be missing.
    open_ = np.flatnonzero(full)
    if len(open_):
        extra = _missing_links(points[open_], labels[cells[open_]], distance, progress)
        labels = _components(extra, int(labels.max()) + 1)[labels]
    return _in_order(labels[cells])


def _missing_links(
    points: Numbers, labels: Numbers, distance: float, progress: Progress
) -> Numbers:
    """Find pairs of different groups with points within the distance."""
    found = []
    order = np.argsort(labels, kind="stable")
    names, starts = np.unique(labels[order], return_index=True)
    if len(names) < 2:
        return np.empty((0, 2), np.int64)
    members = np.split(order, starts[1:])
    low = np.array([points[m].min(axis=0) for m in members]) - distance
    high = np.array([points[m].max(axis=0) for m in members])
    trees: dict[int, cKDTree] = {}
    for one in range(len(members) - 1):
        progress(0.8 + 0.2 * one / len(members))
        others = np.flatnonzero(
            (low[one + 1 :] <= high[one]).all(axis=1)
            & (high[one + 1 :] >= low[one]).all(axis=1)
        )
        for other in (others + one + 1).tolist():
            small, large = sorted((one, other), key=lambda n: len(members[n]))
            if large not in trees:
                trees[large] = cKDTree(points[members[large]])
            apart, _ = trees[large].query(
                points[members[small]], distance_upper_bound=distance * (1 + 1e-12)
            )
            if (apart <= distance).any():
                found.append((int(names[one]), int(names[other])))
    return np.array(found, np.int64).reshape(-1, 2)


def _components(links: Numbers, count: int) -> Numbers:
    ones = np.ones(len(links), np.int8)
    graph = coo_matrix((ones, (links[:, 0], links[:, 1])), shape=(count, count))
    return connected_components(graph, directed=False)[1].astype(np.int64)


def _in_order(labels: Numbers) -> Numbers:
    """Number groups from 0 in the order of their first points."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse]


def drop_small_groups(labels: Numbers, minimum: int, maximum: int | None) -> Numbers:
    """Number groups with a wanted size again from 1; all others get 0."""
    if not (labels >= 0).any():
        return np.zeros(len(labels), np.int64)
    sizes = np.bincount(labels[labels >= 0])
    good = sizes >= minimum
    if maximum is not None:
        good &= sizes <= maximum
    numbers = np.where(good, np.cumsum(good), 0)
    return np.where(labels >= 0, numbers[labels], 0)


# --- moves


def best_move(source: Numbers, target: Numbers, weights: Numbers | None = None) -> Any:
    """Return the turn and shift that bring points closest to their partners.

    Returns:
        A matrix of 4 rows and columns; the turn has no mirroring.
    """
    weights = np.ones(len(source)) if weights is None else weights
    share = weights / weights.sum()
    middle, goal = share @ source, share @ target
    left, _, right = np.linalg.svd(
        ((source - middle) * share[:, None]).T @ (target - goal)
    )
    sign = np.sign(np.linalg.det(right.T @ left.T)) or 1.0
    turn = right.T @ np.diag([1, 1, sign]) @ left.T
    matrix = np.eye(4)
    matrix[:3, :3] = turn
    matrix[:3, 3] = goal - turn @ middle
    return matrix


def moved(points: Numbers, matrix: Numbers) -> Numbers:
    """Return points after a turn and shift."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def rms(values: Sequence[float] | Numbers) -> float:
    """Return the root of the mean square."""
    return math.sqrt(float(np.mean(np.square(values))))


# --- polygons


def inside(rings: Sequence[Numbers], x: Numbers, y: Numbers) -> Numbers:
    """Return which positions are in a polygon.

    A position is inside if a line from it to the east crosses the borders an odd number
    of times, so holes and several parts need no special care. Of two polygons that
    share a border, a position on it is in one only.

    Args:
        rings: Closed borders and holes, one row for each corner.
        x: East coordinates.
        y: North coordinates.
    """
    result = np.zeros(len(x), bool)
    starts = np.concatenate([ring[:-1, :2] for ring in rings])
    ends = np.concatenate([ring[1:, :2] for ring in rings])
    slanted = starts[:, 1] != ends[:, 1]
    starts, ends = starts[slanted], ends[slanted]
    if not len(starts):
        return result
    # Every crossing of a shared border is calculated in the same direction.
    down = starts[:, 1] > ends[:, 1]
    starts[down], ends[down] = ends[down], starts[down]
    south, north = starts[:, 1].min(), ends[:, 1].max()
    near = np.flatnonzero(
        (y >= south) & (y < north) & (x <= starts[:, 0].max(initial=ends[:, 0].max()))
    )
    count = int(np.clip(len(starts) // 4, 1, 5000))
    height = (north - south) / count
    strip = ((y[near] - south) / height).astype(np.int64).clip(0, count - 1)
    order = np.argsort(strip, kind="stable")
    near, strip = near[order], strip[order]
    first = ((starts[:, 1] - south) / height).astype(np.int64).clip(0, count - 1)
    last = ((ends[:, 1] - south) / height).astype(np.int64).clip(0, count - 1)
    limits = np.searchsorted(strip, np.arange(count + 1))
    for number in np.unique(strip).tolist():
        members = near[limits[number] : limits[number + 1]]
        edges = (first <= number) & (last >= number)
        a, b = starts[edges], ends[edges]
        slope = (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        step = max(1, 2_000_000 // max(1, len(a)))
        for part in range(0, len(members), step):
            chosen = members[part : part + step]
            height_ = y[chosen, None]
            crossed = (a[:, 1] <= height_) & (height_ < b[:, 1])
            crossed &= x[chosen, None] < a[:, 0] + (height_ - a[:, 1]) * slope
            result[chosen] = crossed.sum(axis=1) % 2 == 1
    return result
