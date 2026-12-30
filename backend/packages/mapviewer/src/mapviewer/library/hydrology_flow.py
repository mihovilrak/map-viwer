"""Hydrology: ways of the water, sections of streams and their catchments."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _flow_math as flow
from mapviewer.library import _flow_paths as paths
from mapviewer.library._raster import (
    BAND,
    Grid,
    Layout,
    cell_areas,
    is_metric,
    named,
    part_of,
    read_points,
    store_shapes,
    write_array,
)
from mapviewer.library._raster_math import Cells
from mapviewer.library._terrain import open_heights
from mapviewer.library.hydrology import (
    DIRECTION,
    FLOW_CELLS,
    HEIGHTS,
    RESULT,
    STREAMS,
    _read_directions,
    _read_same,
)
from mapviewer.library.hydrology_terrain import store_labels
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


def _metric(direction: Raster) -> tuple[Grid, Cells]:
    """Read flow directions whose cells have a size in metres."""
    grid, codes = _read_directions(direction)
    if not is_metric(grid.crs):
        raise ToolError("Lengths need a flow direction in a system in metres")
    return grid, codes


def _read_streams(streams: Raster, grid: Grid) -> Cells:
    return np.nan_to_num(_read_same(streams, grid, "streams")) > 0


# --- direction


@tools.tool(
    "flow_direction_d_infinity",
    "Flow direction (D-infinity)",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[BAND],
)
def flow_direction_d_infinity(
    context: RunContext, heights: Raster, band: int
) -> Raster:
    """Find the exact direction in which water flows, at any angle.

    The first band has the direction in degrees clockwise from north, the second the
    slope in degrees. The ground around each cell is divided into eight triangles, and
    the water goes down the steepest of them (Tarboton, 1997). This suits hillsides,
    where the 8 directions of "Flow direction (D8)" give parallel lines; the other
    hydrology tools need those, though.

    - Hollows drain over their lowest edge, as if they were filled. There and on level
      ground, the direction is one of 8 and the slope 0.
    - The direction is empty where water leaves the raster.
    - Height models in degrees or Web Mercator are converted to the UTM zone in their
      middle. At most 9 million cells.
    """
    with open_heights(context, heights, band) as ground:
        grid = ground.grid
        grid.limit(FLOW_CELLS)
        cells = ground.read_all()
    dx, dy = grid.size
    angle, slope = paths.any_direction(cells, dy, dx, part_of(context, 0.1, 0.9))
    return write_array(
        Workspace.of(context),
        context,
        grid,
        Layout(descriptions=("direction", "slope")),
        np.stack([angle, np.degrees(np.arctan(slope))]),
        named(heights, "flow direction"),
    )


# --- streams


@tools.tool(
    "stream_order_shreve",
    "Stream order (Shreve)",
    inputs=[STREAMS, DIRECTION],
    outputs=[RESULT],
)
def stream_order_shreve(
    context: RunContext, streams: Raster, direction: Raster
) -> Raster:
    """Number streams by how many sources they have.

    Streams without tributaries have the order 1. Where streams meet, their orders are
    added up, so the order goes with the amount of water better than that of Strahler.
    Cells without a stream are empty. Both rasters must come from the same height model.
    """
    grid, codes = _read_directions(direction)
    order = paths.shreve(
        codes, _read_streams(streams, grid), part_of(context, 0.1, 0.8)
    )
    if not order.any():
        raise ToolError("The raster has no streams")
    context.log(f"Highest order: {order.max():,}")
    return write_array(
        Workspace.of(context),
        context,
        grid,
        Layout("int32", 0),
        (order, order > 0),
        named(streams, "order"),
    )


@tools.tool(
    "stream_links",
    "Stream links",
    inputs=[STREAMS, DIRECTION],
    outputs=[RESULT],
)
def stream_links(context: RunContext, streams: Raster, direction: Raster) -> Raster:
    """Give each section of a stream its own number.

    A section goes from a source or junction to the next junction or to the end. The
    cell in which streams meet belongs to the section below it. Cells without a stream
    are empty. "Sub-basins" finds the area that drains to each section, with the same
    numbers. Both rasters must come from the same height model.
    """
    grid, codes = _read_directions(direction)
    number, following = paths.sections(
        codes, _read_streams(streams, grid), part_of(context, 0.1, 0.8)
    )
    if not number.any():
        raise ToolError("The raster has no streams")
    context.log(f"{len(following) - 1:,} sections")
    return write_array(
        Workspace.of(context),
        context,
        grid,
        Layout("int32", 0),
        (number, number > 0),
        named(streams, "sections"),
    )


@tools.tool(
    "sub_basins",
    "Sub-basins",
    inputs=[STREAMS, DIRECTION],
    outputs=[Port("result", "vector")],
)
def sub_basins(context: RunContext, streams: Raster, direction: Raster) -> Vector:
    """Find the area that drains directly to each section of the streams.

    The polygons have these fields:

    - ``section``: number of the section, as in "Stream links"
    - ``next_section``: the section it flows into; empty where the stream ends
    - ``cells`` and ``area``: size, the area in square metres

    Water that leaves the raster without reaching a stream belongs to no basin. Both
    rasters must come from the same height model.
    """
    grid, codes = _read_directions(direction)
    number, following = paths.sections(
        codes, _read_streams(streams, grid), part_of(context, 0.1, 0.5)
    )
    if not number.any():
        raise ToolError("The raster has no streams")
    ends = flow.outlets(codes, np.flatnonzero(number).tolist())
    labels = np.where(ends >= 0, number.ravel()[ends], 0)
    count = len(following)
    size = np.bincount(labels.ravel(), minlength=count)
    areas = np.broadcast_to(cell_areas(grid)[:, None], labels.shape)
    area = np.bincount(labels.ravel(), weights=areas.ravel(), minlength=count)
    context.progress(0.7)
    return store_labels(
        context,
        grid,
        labels,
        [
            ("section", "integer"),
            ("next_section", "integer"),
            ("cells", "integer"),
            ("area", "double precision"),
        ],
        [
            (place, int(following[place]) or None, int(size[place]), float(area[place]))
            for place in range(1, count)
        ],
        named(streams, "sub-basins"),
    )


# --- lengths

DOWN, UP = "downstream", "upstream"


@tools.tool(
    "flow_length",
    "Flow length",
    inputs=[DIRECTION],
    outputs=[RESULT],
    params=[
        Param(
            "direction_of_length",
            "choice",
            DOWN,
            choices=(DOWN, UP),
            help="Downstream: way of the water from the cell to where it leaves the"
            " raster. Upstream: longest way of water that comes to the cell",
        )
    ],
)
def flow_length(
    context: RunContext, direction: Raster, direction_of_length: str
) -> Raster:
    """Measure how far water flows, in metres.

    The length goes along the flow directions from centre to centre. Heights are not
    considered. The longest way upstream is needed to estimate how long rain takes to
    reach a place.
    """
    grid, codes = _metric(direction)
    dx, dy = grid.size
    measure = (
        paths.length_downstream
        if direction_of_length == DOWN
        else paths.length_upstream
    )
    return write_array(
        Workspace.of(context),
        context,
        grid,
        Layout(),
        measure(codes, dy, dx, part_of(context, 0.1, 0.8)),
        named(direction, f"length {direction_of_length}"),
    )


def _line(grid: Grid, cells: list[int]) -> tuple[dict[str, Any], float]:
    """Return a line through the centres of cells, and its length."""
    rows, columns = np.divmod(np.array(cells), grid.width)
    points = np.column_stack(grid.centres(rows, columns))
    length = float(np.hypot(*np.diff(points, axis=0).T).sum())
    return {"type": "LineString", "coordinates": points.tolist()}, length


def _starts(
    context: RunContext, points: Vector, grid: Grid, codes: Cells
) -> Iterator[tuple[int, int]]:
    """Return id and cell of the points that are on a cell with a direction."""
    found = read_points(Workspace.of(context), context, points, grid.crs)
    places = found.cells(grid).tolist()
    flat = codes.ravel()
    for number, (fid, cell) in enumerate(zip(found.fids, places, strict=True)):
        context.progress(0.4 + 0.5 * number / len(places))
        if cell < 0 or flat[cell] == flow.NO_FLOW:
            context.log(f"Point {fid} is not on a cell with a direction", "warning")
        else:
            yield fid, cell


_MOST_CORNERS = 5_000_000


def _store_ways(
    context: RunContext,
    grid: Grid,
    ways: Iterator[tuple[int, list[int]]],
    name: str,
    short: str,
) -> Vector:
    rows = []
    corners = 0
    for fid, cells in ways:
        if len(cells) < 2:
            context.log(f"Point {fid} {short}", "warning")
            continue
        corners += len(cells)
        if corners > _MOST_CORNERS:
            raise ToolError("The lines are too long together; select fewer points")
        geometry, length = _line(grid, cells)
        rows.append((geometry, fid, length))
    if not rows:
        raise ToolError("No point is at a place with such a way of water")
    return store_shapes(
        Workspace.of(context),
        context,
        grid.crs,
        [("point", "integer"), ("length", "double precision")],
        rows,
        name=name,
    )


@tools.tool(
    "trace_downstream",
    "Trace downstream",
    inputs=[
        DIRECTION,
        Port("points", "vector", help="Points where the water starts"),
    ],
    outputs=[Port("result", "vector")],
)
def trace_downstream(context: RunContext, direction: Raster, points: Vector) -> Vector:
    """Draw the way of a raindrop from each point to where it leaves the raster.

    The lines go through the centres of cells, beginning with the cell of the point.
    ``point`` is the id of the point, and ``length`` the length of the way in metres.
    """
    grid, codes = _metric(direction)
    targets = flow.flow_targets(codes)
    # Without this check, a wrong raster could have ways that never end.
    flow.outlets(codes)
    context.progress(0.4)
    return _store_ways(
        context,
        grid,
        (
            (fid, paths.follow(targets, cell))
            for fid, cell in _starts(context, points, grid, codes)
        ),
        f"{points.name or 'Points'} downstream",
        "is where the water leaves the raster",
    )


@tools.tool(
    "longest_flow_path",
    "Longest flow path",
    inputs=[DIRECTION, Port("points", "vector", help="Outlets, on streams")],
    outputs=[Port("result", "vector")],
)
def longest_flow_path(context: RunContext, direction: Raster, points: Vector) -> Vector:
    """Find the longest way that water takes to each outlet.

    It begins at the farthest point of the catchment, measured along the flow
    directions, and ends at the outlet. If several ways are as long, one of them is
    used. ``point`` is the id of the outlet, and ``length`` the length in metres, which
    formulas for the time of concentration need.

    Outlets have to be exactly on a stream cell: use "Snap pour points" first. Unlike in
    "Watershed from points", other outlets further up do not divide the catchment.
    """
    grid, codes = _metric(direction)
    dx, dy = grid.size
    upstream = paths.length_upstream(codes, dy, dx, part_of(context, 0.1, 0.4))
    steps = paths.step_lengths(codes, dy, dx)
    return _store_ways(
        context,
        grid,
        (
            (fid, paths.longest_way(codes, upstream, steps, cell))
            for fid, cell in _starts(context, points, grid, codes)
        ),
        f"{points.name or 'Points'} longest flow path",
        "gets no water from other cells",
    )


# --- height above streams


@tools.tool(
    "height_above_nearest_drainage",
    "Height above nearest drainage",
    inputs=[HEIGHTS, DIRECTION, STREAMS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "negative_to_zero",
            "boolean",
            True,
            help="Set cells that are lower than their stream to 0; they are in hollows"
            " that were filled to find the flow directions",
        ),
    ],
)
def height_above_nearest_drainage(
    context: RunContext,
    heights: Raster,
    direction: Raster,
    streams: Raster,
    band: int,
    negative_to_zero: bool,
) -> Raster:
    """Subtract from each cell the height of the stream that its water reaches (HAND).

    Low values are areas that a flood reaches first: with a water level of 2 m in all
    streams, about the cells below 2 are under water (Rennó and others, 2008). "Nearest"
    means along the way of the water, not in a straight line. Cells whose water leaves
    the raster without reaching a stream are empty.

    The flow direction and the streams must come from the same height model as given
    here. The result has the cells of the flow direction.
    """
    grid, codes = _read_directions(direction)
    marks = _read_streams(streams, grid) & (codes != flow.NO_FLOW)
    if not marks.any():
        raise ToolError("The raster has no streams")
    with open_heights(context, heights, band, grid=grid) as ground:
        cells = ground.read_all().ravel()
    context.progress(0.3)
    ends = flow.outlets(codes, np.flatnonzero(marks).tolist()).ravel()
    reached = (ends >= 0) & marks.ravel()[ends]
    result = np.where(reached, cells - cells[ends], math.nan)
    if negative_to_zero:
        result = np.where(result < 0, 0, result)
    return write_array(
        Workspace.of(context),
        context,
        grid,
        Layout(),
        result.reshape(codes.shape),
        named(heights, "above drainage"),
    )
