"""Ways of water along flow directions: channels, sections, lengths. Needs only NumPy.

See ``_flow_math`` for the codes of the directions.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from mapviewer.library._flow_math import (
    CODES,
    NO_FLOW,
    _downstream,
    flood,
    flow_directions,
    flow_targets,
)
from mapviewer.library._raster_math import NEIGHBOURS, Cells

Tick = Callable[[float], None]


def breach(
    heights: Cells, deepest: float, longest: float, tick: Tick
) -> tuple[Cells, int, int]:
    """Cut channels from hollows to lower ground.

    Args:
        heights: Cells; NaN where there is no data.
        deepest: Largest depth of a cut.
        longest: Largest number of cells of a channel.
        tick: Called with the progress.

    Returns:
        The new heights, and how many hollows were drained and left.
    """
    filled, origin = flood(heights, lambda share: tick(0.7 * share))
    rows, columns = heights.shape
    level = heights.astype(np.float64).ravel().tolist()
    way = origin.ravel().tolist()
    steps = [down * columns + right for down, right in NEIGHBOURS]
    hollow = filled > heights  # never true for NaN
    padded = np.pad(np.where(np.isnan(heights), np.inf, heights), 1, mode="edge")
    lowest = np.ones(heights.shape, bool)
    for down, right in NEIGHBOURS:
        near = padded[1 + down : 1 + down + rows, 1 + right : 1 + right + columns]
        lowest &= ~(near < heights)
    pits = np.flatnonzero(hollow & lowest)
    # The lowest first: channels of others can end in theirs.
    pits = pits[np.argsort(heights.ravel()[pits], kind="stable")]
    done = bytearray(rows * columns)
    made = left = 0
    for number, pit in enumerate(pits.tolist()):
        if number % 1000 == 0:
            tick(0.7 + 0.3 * number / len(pits))
        if done[pit]:
            continue
        low = level[pit]
        path = [pit]
        cell, depth = pit, 0.0
        while way[cell] >= 0:
            cell += steps[way[cell]]
            if level[cell] < low or (level[cell] == low and done[cell]):
                break
            depth = max(depth, level[cell] - low)
            path.append(cell)
            if depth > deepest or len(path) - 1 > longest:
                break
        if depth > deepest or len(path) - 1 > longest:
            left += 1
            continue
        for cell in path:
            level[cell] = low
            done[cell] = 1
        made += 1
    return np.array(level).reshape(heights.shape), made, left


def any_direction(
    heights: Cells, height: float, width: float, tick: Tick
) -> tuple[Cells, Cells]:
    """Return the steepest way down at any angle (D-infinity, Tarboton 1997).

    Eight triangles meet in each cell. The way goes down the steepest one, or along one
    of its edges. Hollows and level areas drain as in ``flow_directions``.

    Args:
        heights: Cells.
        height: Metres from north to south.
        width: Metres from west to east.
        tick: Called with the progress.

    Returns:
        Degrees clockwise from the north, NaN where water leaves the raster; and the
        slope as a tangent.
    """
    codes = flow_directions(heights, height, width, lambda share: tick(0.45 * share))
    filled, _ = flood(heights, lambda share: tick(0.45 + 0.45 * share))
    rows, columns = filled.shape
    padded = np.pad(filled, 1, constant_values=np.nan)

    def near(down: int, right: int) -> Cells:
        return padded[1 + down : 1 + down + rows, 1 + right : 1 + right + columns]

    steepest = np.zeros(filled.shape)
    angle = np.full(filled.shape, np.nan)
    diagonal = math.hypot(height, width)
    for side, corner in (
        ((d, r), (d or v, r or v)) for d, r in NEIGHBOURS[::2] for v in (-1, 1)
    ):
        first, second = (height, width) if side[0] else (width, height)
        along = (filled - near(*side)) / first
        across = (near(*side) - near(*corner)) / second
        turn = np.arctan2(across, along)
        edge = math.atan2(second, first)
        # Beyond an edge of the triangle, the edge itself is the steepest way.
        inside = (turn > 0) & (turn < edge)
        to_corner = (filled - near(*corner)) / diagonal
        start = _bearing(side, height, width)
        end = _bearing(corner, height, width)
        turned = (end - start + 180) % 360 - 180
        for steep, share in (
            (np.where(inside, np.hypot(along, across), -np.inf), turn / edge),
            (along, 0.0),
            (to_corner, 1.0),
        ):
            better = steep > steepest * (1 + 1e-12)  # never true for NaN
            steepest = np.where(better, steep, steepest)
            angle = np.where(better, (start + turned * share) % 360, angle)
    level = np.isnan(angle)
    for code, step in zip(CODES, NEIGHBOURS, strict=True):
        angle[level & (codes == code)] = _bearing(step, height, width)
    steepest[np.isnan(heights)] = np.nan
    return angle, steepest


def _bearing(step: tuple[int, int], height: float, width: float) -> float:
    down, right = step
    return math.degrees(math.atan2(right * width, -down * height)) % 360


def shreve(codes: Cells, streams: Cells, tick: Tick) -> Cells:
    """Return how many sources each stream cell has upstream, 0 elsewhere."""
    targets = flow_targets(codes)
    use = (streams & (codes != NO_FLOW)).ravel()
    count = np.zeros(codes.size, np.int64)
    for cells, others in _downstream(targets, use, tick):
        count[cells] = np.maximum(count[cells], 1)
        there = others >= 0
        np.add.at(count, others[there], count[cells[there]])
    return count.reshape(codes.shape)


def sections(codes: Cells, streams: Cells, tick: Tick) -> tuple[Cells, Cells]:
    """Number the sections of streams between sources, junctions and ends.

    A cell where streams meet belongs to the section below.

    Returns:
        The number of each stream cell from 1, 0 elsewhere; and for each section the
        number of the next one downstream, 0 for none. Place 0 stands for no section.
    """
    targets = flow_targets(codes)
    use = (streams & (codes != NO_FLOW)).ravel()
    links = np.where(use & (targets >= 0) & use[targets], targets, -1)
    inflows = np.bincount(links[links >= 0], minlength=codes.size)
    starts = np.flatnonzero(use & (inflows != 1))
    number = np.zeros(codes.size, np.int32)
    number[starts] = np.arange(1, starts.size + 1)
    following = np.zeros(starts.size + 1, np.int32)
    for cells, others in _downstream(targets, use, tick):
        there = others >= 0
        cells, others = cells[there], others[there]
        same = inflows[others] == 1
        number[others[same]] = number[cells[same]]
        following[number[cells[~same]]] = number[others[~same]]
    return number.reshape(codes.shape), following


def step_lengths(codes: Cells, height: float, width: float) -> Cells:
    """Return the metres from each cell to the one it flows to, in a flat array."""
    length = np.zeros(256)
    for code, (down, right) in zip(CODES, NEIGHBOURS, strict=True):
        length[code] = math.hypot(down * height, right * width)
    return length[codes.ravel()]


def length_upstream(codes: Cells, height: float, width: float, tick: Tick) -> Cells:
    """Return the longest way of water to each cell, in metres."""
    targets = flow_targets(codes)
    steps = step_lengths(codes, height, width)
    use = codes.ravel() != NO_FLOW
    longest = np.zeros(codes.size)
    for cells, others in _downstream(targets, use, tick):
        there = others >= 0
        cells = cells[there]
        np.maximum.at(longest, others[there], longest[cells] + steps[cells])
    result = longest.reshape(codes.shape)
    result[codes == NO_FLOW] = np.nan
    return result


def length_downstream(codes: Cells, height: float, width: float, tick: Tick) -> Cells:
    """Return the way of water from each cell to where it leaves, in metres."""
    targets = flow_targets(codes)
    steps = step_lengths(codes, height, width)
    use = codes.ravel() != NO_FLOW
    groups = list(_downstream(targets, use, tick))
    length = np.zeros(codes.size)
    for cells, others in reversed(groups):
        there = others >= 0
        length[cells[there]] = length[others[there]] + steps[cells[there]]
    result = length.reshape(codes.shape)
    result[codes == NO_FLOW] = np.nan
    return result


def follow(targets: Cells, cell: int) -> list[int]:
    """Return the cells on the way of water, from a cell to where it leaves."""
    path = [cell]
    while (cell := int(targets[cell])) >= 0:
        path.append(cell)
    return path


def longest_way(codes: Cells, upstream: Cells, steps: Cells, cell: int) -> list[int]:
    """Return the cells of the longest way of water to a cell, downstream.

    Args:
        codes: Flow directions.
        upstream: From :func:`length_upstream`.
        steps: From :func:`step_lengths`.
        cell: Flat index of the end.
    """
    rows, columns = codes.shape
    flat, length = codes.ravel(), upstream.ravel()
    path = [cell]
    while True:
        row, column = divmod(cell, columns)
        best, found = -1.0, -1
        for number, (down, right) in enumerate(NEIGHBOURS):
            r, c = row + down, column + right
            if 0 <= r < rows and 0 <= c < columns:
                other = r * columns + c
                # It flows here if its code points the opposite way.
                if flat[other] == CODES[(number + 4) % 8]:
                    whole = float(length[other] + steps[other])
                    if whole > best:
                        best, found = whole, other
        if found < 0:
            return path[::-1]
        path.append(found)
        cell = found
