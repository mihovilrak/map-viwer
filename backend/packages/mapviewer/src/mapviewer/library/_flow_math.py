"""Water flow and least cost on raster cells. Needs only NumPy.

Some of this visits cells one by one in Python, hence the limits of the tools.
Flow directions are the usual D8 codes: 1 east, 2 south-east, 4 south, 8
south-west, 16 west, 32 north-west, 64 north, 128 north-east; 0 where water leaves
the raster and :data:`NO_FLOW` where there is no data.
"""

from __future__ import annotations

import collections
import heapq
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from mapviewer.errors import ToolError
from mapviewer.library._raster_math import NEIGHBOURS, Cells

CODES = (1, 2, 4, 8, 16, 32, 64, 128)
"""D8 codes in the order of ``NEIGHBOURS``."""

NO_FLOW = 255
_EVERY = 100_000


def _steps(columns: int) -> list[int]:
    """Return the distance to each neighbour in a flat array."""
    return [row * columns + column for row, column in NEIGHBOURS]


def flood(
    heights: Cells, tick: Callable[[float], None], rise: float = 0.0
) -> tuple[Cells, Cells]:
    """Fill hollows from the outside in (priority flood).

    Water leaves at the edge of the raster and at empty cells.

    Args:
        heights: Cells; NaN where there is no data.
        tick: Called with the progress, from 0 to 1.
        rise: Smallest rise from a cell to the next one upstream, so that filled
            areas are not level.

    Returns:
        The filled heights; and for each cell the neighbour, as an index of
        ``NEIGHBOURS``, over which the water got there: -1 for the outer cells
        and those without data.
    """
    rows, columns = heights.shape
    padded = np.pad(heights.astype(np.float64), 1, constant_values=np.nan)
    empty = np.isnan(padded)
    beside = np.zeros(padded.shape, bool)
    for down, right in NEIGHBOURS:
        beside |= np.roll(empty, (-down, -right), (0, 1))
    seeds = np.flatnonzero(~empty & beside).tolist()
    total = max(1, rows * columns - int(np.count_nonzero(empty[1:-1, 1:-1])))
    level = padded.ravel().tolist()
    done = bytearray(empty.ravel().astype(np.uint8).tobytes())
    origin = np.full(padded.size, -1, np.int8)
    # Neighbour k reaches the cell from the opposite side, k + 4.
    steps = list(zip(_steps(columns + 2), (4, 5, 6, 7, 0, 1, 2, 3), strict=True))
    heap = [(level[cell], cell) for cell in seeds]
    heapq.heapify(heap)
    for cell in seeds:
        done[cell] = 1
    queue: collections.deque[int] = collections.deque()
    visited = 0
    push, pop = heapq.heappush, heapq.heappop
    while heap or queue:
        cell = queue.popleft() if queue else pop(heap)[1]
        visited += 1
        if visited % _EVERY == 0:
            tick(visited / total)
        low = level[cell] + rise
        for step, back in steps:
            other = cell + step
            if done[other]:
                continue
            done[other] = 1
            origin[other] = back
            if level[other] <= low:
                level[other] = low
                if not rise:
                    queue.append(other)
                    continue
            push(heap, (level[other], other))
    filled = np.array(level).reshape(padded.shape)[1:-1, 1:-1]
    return filled, origin.reshape(padded.shape)[1:-1, 1:-1]


def flow_directions(
    heights: Cells, height: float, width: float, tick: Callable[[float], None]
) -> Cells:
    """Return the D8 code of the steepest way down for each cell.

    Hollows and level areas drain along the way over which they would fill, so
    all water reaches the edge and there are no loops.

    Args:
        heights: Cells.
        height: Metres from north to south.
        width: Metres from west to east.
        tick: Called with the progress.
    """
    filled, origin = flood(heights, tick)
    rows, columns = filled.shape
    padded = np.pad(filled, 1, constant_values=np.nan)
    steepest = np.zeros(filled.shape)
    choice = origin.astype(np.int64)
    for number, (down, right) in enumerate(NEIGHBOURS):
        other = padded[1 + down : 1 + down + rows, 1 + right : 1 + right + columns]
        slope = (filled - other) / math.hypot(down * height, right * width)
        better = slope > steepest  # never true for NaN
        steepest[better] = slope[better]
        choice[better] = number
    codes = np.array([*CODES, 0], np.uint8)[choice]
    codes[np.isnan(heights)] = NO_FLOW
    return codes


def flow_targets(codes: Cells) -> Cells:
    """Return the flat index of the cell each cell flows to; -1 for none.

    Raises:
        ToolError: If there are other values than D8 codes.
    """
    rows, columns = codes.shape
    if not np.isin(codes, (0, NO_FLOW, *CODES)).all():
        raise ToolError(
            'The raster has no flow directions; make them with "Flow direction (D8)"'
        )
    target = np.full(codes.size, -1, np.int64)
    flat = codes.ravel()
    for code, (down, right) in zip(CODES, NEIGHBOURS, strict=True):
        cells = np.flatnonzero(flat == code)
        row = cells // columns + down
        column = cells % columns + right
        inside = (row >= 0) & (row < rows) & (column >= 0) & (column < columns)
        cells, other = cells[inside], (row * columns + column)[inside]
        inside = flat[other] != NO_FLOW
        target[cells[inside]] = other[inside]
    return target


def _downstream(targets: Cells, use: Cells, tick: Callable[[float], None]) -> Any:
    """Yield groups of cells so that each comes after all that flow into it."""
    links = np.where(use & (targets >= 0) & use[targets], targets, -1)
    waiting = np.bincount(links[links >= 0], minlength=len(targets))
    group = np.flatnonzero(use & (waiting == 0))
    total, done = max(1, int(np.count_nonzero(use))), 0
    step = 0
    while group.size:
        yield group, links[group]
        done += group.size
        step += 1
        if step % 200 == 0:
            tick(done / total)
        reached = links[group]
        reached = reached[reached >= 0]
        np.subtract.at(waiting, reached, 1)
        reached = np.unique(reached)
        group = reached[waiting[reached] == 0]
    if done < total:
        raise ToolError("The flow directions run in circles")


def accumulate(codes: Cells, tick: Callable[[float], None]) -> Cells:
    """Count the cells that drain through each cell, including itself."""
    targets = flow_targets(codes)
    use = codes.ravel() != NO_FLOW
    count = use.astype(np.float64)
    for cells, others in _downstream(targets, use, tick):
        there = others >= 0
        np.add.at(count, others[there], count[cells[there]])
    result = count.reshape(codes.shape)
    result[codes == NO_FLOW] = np.nan
    return result


def strahler(codes: Cells, streams: Cells, tick: Callable[[float], None]) -> Cells:
    """Return the Strahler order of stream cells, 0 elsewhere.

    Args:
        codes: Flow directions.
        streams: Which cells are streams.
        tick: Called with the progress.
    """
    targets = flow_targets(codes)
    use = (streams & (codes != NO_FLOW)).ravel()
    order = np.zeros(codes.size, np.int32)
    highest = np.zeros(codes.size, np.int32)
    second = np.zeros(codes.size, np.int32)
    flat = codes.ravel()
    for cells, others in _downstream(targets, use, tick):
        # Two streams of the highest order make the next order.
        order[cells] = np.maximum(
            1,
            highest[cells] + ((second[cells] == highest[cells]) & (highest[cells] > 0)),
        )
        for code in CODES:  # the targets of one direction are all different
            chosen = (flat[cells] == code) & (others >= 0)
            into, value = others[chosen], order[cells[chosen]]
            second[into] = np.maximum(second[into], np.minimum(highest[into], value))
            highest[into] = np.maximum(highest[into], value)
    return order.reshape(codes.shape)


def outlets(codes: Cells, points: Sequence[int] = ()) -> Cells:
    """Return for each cell where its water ends up.

    Args:
        codes: Flow directions.
        points: Flat indexes of cells where the water stops on its way.

    Returns:
        Flat index of the last cell; -1 without data.
    """
    targets = flow_targets(codes)
    stop = targets < 0
    stop[np.asarray(points, np.int64)] = True
    ends = np.where(stop, np.arange(codes.size), targets)
    for _step in range(codes.size.bit_length() + 1):
        ends = ends[ends]
    if not stop[ends].all():
        raise ToolError("The flow directions run in circles")
    ends[codes.ravel() == NO_FLOW] = -1
    return ends.reshape(codes.shape)


def stream_lines(codes: Cells, streams: Cells) -> list[list[int]]:
    """Trace streams from each source or junction to the next junction.

    Returns:
        Flat indexes of the cells of each line, downstream.
    """
    targets = flow_targets(codes)
    use = (streams & (codes != NO_FLOW)).ravel()
    links = np.where(use & (targets >= 0) & use[targets], targets, -1)
    inflows = np.bincount(links[links >= 0], minlength=len(links))
    lines = []
    for start in np.flatnonzero(use & (inflows != 1)).tolist():
        line = [start]
        cell = int(links[start])
        while cell >= 0:
            line.append(cell)
            if inflows[cell] != 1:
                break
            if len(line) > codes.size:
                raise ToolError("The flow directions run in circles")
            cell = int(links[cell])
        if len(line) > 1:
            lines.append(line)
    return lines


def cost_distance(
    cost: Cells,
    sources: Sequence[int],
    height: float,
    width: float,
    tick: Callable[[float], None],
    targets: Sequence[int] | None = None,
) -> tuple[Cells, Cells]:
    """Find the least cost from the sources to each cell (Dijkstra).

    A step costs its length times the mean of both cells.

    Args:
        cost: Cost per metre, more than 0; NaN cannot be crossed.
        sources: Flat indexes of the cells to start from.
        height: Metres from north to south.
        width: Metres from west to east.
        tick: Called with the progress.
        targets: Stop when all of these are reached.

    Returns:
        The cost, infinite where it cannot be reached; and the flat index of the
        cell before, -1 for sources and cells that were not reached.
    """
    rows, columns = cost.shape
    wide = columns + 2
    padded = np.pad(cost.astype(np.float64), 1, constant_values=np.nan)
    price = padded.ravel().tolist()
    done = bytearray(np.isnan(padded).ravel().astype(np.uint8).tobytes())
    total = max(1, rows * columns)
    best = [math.inf] * padded.size
    before = [-1] * padded.size

    def inner(cell: int) -> int:
        return (cell // columns + 1) * wide + cell % columns + 1

    heap = []
    for cell in {inner(source) for source in sources}:
        if not done[cell]:
            best[cell] = 0.0
            heap.append((0.0, cell))
    heapq.heapify(heap)
    left = None if targets is None else {inner(target) for target in targets}
    steps = [
        (step, math.hypot(down * height, right * width) / 2)
        for step, (down, right) in zip(_steps(wide), NEIGHBOURS, strict=True)
    ]
    visited = 0
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        spent, cell = pop(heap)
        if done[cell]:
            continue
        done[cell] = 1
        visited += 1
        if visited % _EVERY == 0:
            tick(visited / total)
        if left is not None:
            left.discard(cell)
            if not left:
                break
        here = price[cell]
        for step, half in steps:
            other = cell + step
            if done[other]:
                continue
            there = spent + half * (here + price[other])
            if there < best[other]:
                best[other] = there
                before[other] = cell
                push(heap, (there, other))
    result = np.array(best).reshape(padded.shape)[1:-1, 1:-1]
    link = np.array(before, np.int64).reshape(padded.shape)[1:-1, 1:-1]
    link = np.where(link < 0, -1, (link // wide - 1) * columns + link % wide - 1)
    return result, link


def trace(link: Cells, cell: int) -> list[int]:
    """Follow the links of :func:`cost_distance` back to the source."""
    flat = link.ravel()
    path = [cell]
    while (cell := int(flat[cell])) >= 0:
        path.append(cell)
    return path
