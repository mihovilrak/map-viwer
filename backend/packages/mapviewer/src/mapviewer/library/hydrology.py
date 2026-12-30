"""Hydrology: where water flows on a height model.

The tools build on each other: height model, flow direction, flow accumulation,
streams. All of them keep the cells of the flow direction raster.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import rasterio.features
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _flow_math as flow
from mapviewer.library._raster import (
    BAND,
    IN_MEMORY,
    Grid,
    Layout,
    add_fields,
    burn,
    cell_areas,
    is_metric,
    layer_crs,
    metres_per_unit,
    metric_grid,
    move_points,
    named,
    open_all,
    open_raster,
    part_of,
    read_points,
    read_shapes,
    store_shapes,
    write,
    write_array,
)
from mapviewer.library._raster_math import Cells, Window, label_regions
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RESULT = Port("result", "raster")
HEIGHTS = Port("heights", "raster", help="Height model")
DIRECTION = Port("direction", "raster", help='Result of "Flow direction (D8)"')
ACCUMULATION = Port("accumulation", "raster", help='Result of "Flow accumulation"')
STREAMS = Port(
    "streams", "raster", help='Result of "Stream network": cells above 0 are streams'
)
FLOW_CELLS = 9_000_000
"""Most cells of the tools that follow the water cell by cell in Python."""


@tools.tool(
    "fill_sinks",
    "Fill sinks",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "rise",
            "number",
            0,
            minimum=0,
            maximum=1,
            help="Smallest height difference between a cell and the next one"
            " downstream, in the unit of the heights; 0 makes filled areas level",
        ),
    ],
)
def fill_sinks(context: RunContext, heights: Raster, band: int, rise: float) -> Raster:
    """Raise hollows until the water in them can flow out over the lowest edge.

    Water can leave at the edge of the raster and at empty cells. Real lakes and pits
    are filled as well. "Flow direction (D8)" does not need this step: it drains
    hollows by itself. At most 9 million cells.
    """
    ws = Workspace.of(context)
    with open_raster(heights) as reader:
        reader.check_band(band)
        reader.grid.limit(FLOW_CELLS)
        cells = reader.read_all(band).astype(np.float64)
        _check_heights(cells)
        filled, _ = flow.flood(cells, part_of(context, 0.05, 0.95), rise)
        raised = filled - cells
        higher = np.nan_to_num(raised) > 0
        context.log(
            f"{np.count_nonzero(higher):,} cells were raised, by up to"
            f" {np.nanmax(raised):g}"
        )
        # A small rise would be lost in 32 bit.
        dtype = "float64" if rise else str(reader.float_type)
        return write_array(
            ws, context, reader.grid, Layout(dtype), filled, named(heights, "filled")
        )


def _check_heights(cells: Cells) -> None:
    if np.isnan(cells).all():
        raise ToolError("The height model has no cells with data")


@tools.tool(
    "flow_direction_d8",
    "Flow direction (D8)",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[BAND],
)
def flow_direction_d8(context: RunContext, heights: Raster, band: int) -> Raster:
    """Find to which of its 8 neighbours the water of each cell flows.

    - 1 is east, 2 south-east, 4 south, 8 south-west, 16 west, 32 north-west, 64 north,
      128 north-east. 0 is a cell where water leaves the raster.
    - Hollows drain over their lowest edge, as if they were filled. So all water reaches
      the edge of the raster or an empty cell.
    - Height models in degrees or Web Mercator are converted to the UTM zone in their
      middle; the result stays in it. At most 9 million cells.
    """
    ws = Workspace.of(context)
    with open_raster(heights) as reader:
        reader.check_band(band)
        reader.grid.limit(FLOW_CELLS)
        grid = metric_grid(reader.grid, context)
    with open_raster(heights, grid, "bilinear") as reader:
        cells = reader.read_all(band).astype(np.float64)
    _check_heights(cells)
    dx, dy = grid.size
    codes = flow.flow_directions(cells, dy, dx, part_of(context, 0.1, 0.9))
    return write_array(
        ws,
        context,
        grid,
        Layout("uint8", flow.NO_FLOW),
        (codes, codes != flow.NO_FLOW),
        named(heights, "flow direction"),
    )


def _read_directions(raster: Raster) -> tuple[Grid, Cells]:
    with open_raster(raster) as reader:
        reader.grid.limit(IN_MEMORY)
        data, valid = reader.raw(reader.grid.window, reader.bands[:1])
        if len(reader.bands) != 1 or not np.isin(data[valid], (0, *flow.CODES)).all():
            raise ToolError(
                f"{reader.name} has no flow directions; make them with"
                ' "Flow direction (D8)"'
            )
        codes = np.where(valid[0], data[0], flow.NO_FLOW).astype(np.uint8)
        return reader.grid, codes


def _read_same(raster: Raster, grid: Grid, what: str) -> Cells:
    """Read the first band of a raster that must have the same cells."""
    with open_raster(raster) as reader:
        if not reader.grid.matches(grid):
            raise ToolError(
                f"The {what} and the flow direction have different cells; make both"
                " from the same height model"
            )
        return reader.read_all(reader.bands[0])


@tools.tool(
    "flow_accumulation",
    "Flow accumulation",
    inputs=[DIRECTION],
    outputs=[RESULT],
    params=[
        Param(
            "unit",
            "choice",
            "cells",
            choices=("cells", "square metres"),
            help="Number or true area of the cells",
        )
    ],
)
def flow_accumulation(context: RunContext, direction: Raster, unit: str) -> Raster:
    """Count the cells whose water flows through each cell, including the cell itself.

    High values are valleys and streams. Water from outside of the raster is missing, so
    the raster should cover the whole catchment.
    """
    ws = Workspace.of(context)
    grid, codes = _read_directions(direction)
    count = flow.accumulate(codes, part_of(context, 0.1, 0.8))
    if unit == "square metres":
        if not is_metric(grid.crs):
            raise ToolError("Areas need a flow direction in a system in metres")
        count *= grid.size[0] * grid.size[1]
        layout = Layout("float64")
    else:
        layout = Layout("int32", -1)
    return write_array(
        ws, context, grid, layout, count, named(direction, "accumulation")
    )


@tools.tool(
    "stream_network",
    "Stream network",
    inputs=[ACCUMULATION],
    outputs=[RESULT],
    params=[
        Param(
            "limit",
            "number",
            1000,
            minimum=0,
            help="A stream starts where the accumulation reaches this value, in the"
            " unit of the accumulation raster",
        )
    ],
)
def stream_network(context: RunContext, accumulation: Raster, limit: float) -> Raster:
    """Mark cells as streams (1) where enough water comes together; others are 0.

    A lower limit gives more and longer streams. Compare the result with a map to find
    a limit that suits the area.
    """
    ws = Workspace.of(context)
    with open_raster(accumulation) as reader:
        band = reader.bands[0]
        found = 0

        def part(window: Window) -> tuple[Cells, Cells]:
            nonlocal found
            values = reader.read(band, window)
            streams = values >= limit
            found += int(np.count_nonzero(streams))
            return streams, ~np.isnan(values)

        result = write(
            ws,
            context,
            reader.grid,
            Layout("uint8", 255),
            part,
            name=named(accumulation, "streams"),
        )
    if not found:
        raise ToolError("No cell reaches the limit; choose a lower one")
    context.log(f"{found:,} stream cells")
    return result


@tools.tool(
    "stream_order_strahler",
    "Stream order (Strahler)",
    inputs=[STREAMS, DIRECTION],
    outputs=[RESULT],
)
def stream_order_strahler(
    context: RunContext, streams: Raster, direction: Raster
) -> Raster:
    """Number streams by their place in the network.

    Streams without tributaries have the order 1. Where two streams of the same order
    meet, the order increases by one. Cells without a stream are empty. Both rasters
    must come from the same height model.
    """
    ws = Workspace.of(context)
    grid, codes = _read_directions(direction)
    marks = np.nan_to_num(_read_same(streams, grid, "streams")) > 0
    order = flow.strahler(codes, marks, part_of(context, 0.1, 0.8))
    if not order.any():
        raise ToolError("The raster has no streams")
    context.log(f"Highest order: {order.max()}")
    return write_array(
        ws,
        context,
        grid,
        Layout("uint8", 0),
        (order, order > 0),
        named(streams, "order"),
    )


@tools.tool(
    "streams_to_lines",
    "Streams to lines",
    inputs=[STREAMS, DIRECTION],
    outputs=[Port("result", "vector")],
)
def streams_to_lines(context: RunContext, streams: Raster, direction: Raster) -> Vector:
    """Turn a stream raster into lines that point downstream.

    A line goes from a source or junction to the next junction. The field "value" is
    that of the stream raster at its start, for example the order from "Stream order
    (Strahler)"; "length" is in metres. Both rasters must come from the same height
    model.
    """
    ws = Workspace.of(context)
    grid, codes = _read_directions(direction)
    values = np.nan_to_num(_read_same(streams, grid, "streams"))
    marks = values > 0
    if np.count_nonzero(marks) > 5_000_000:
        raise ToolError(
            "There are more than 5 million stream cells; use a higher limit"
        )
    lines = flow.stream_lines(codes, marks)
    if not lines:
        raise ToolError("The raster has no streams")
    if not is_metric(grid.crs):
        raise ToolError("Lengths need a flow direction in a system in metres")
    context.progress(0.4)
    flat = values.ravel()

    def rows() -> Iterator[tuple[Any, ...]]:
        for number, line in enumerate(lines):
            if number % 1000 == 0:
                context.progress(0.4 + 0.5 * number / len(lines))
            row, column = np.divmod(np.array(line), grid.width)
            points = np.column_stack(grid.centres(row, column))
            length = float(np.hypot(*np.diff(points, axis=0).T).sum())
            yield (
                {"type": "LineString", "coordinates": points.tolist()},
                float(flat[line[0]]),
                length,
            )

    return store_shapes(
        ws,
        context,
        grid.crs,
        [("value", "double precision"), ("length", "double precision")],
        rows(),
        name=named(streams, "lines"),
    )


@tools.tool(
    "watershed_from_points",
    "Watershed from points",
    inputs=[DIRECTION, Port("points", "vector", help="Outlets, on streams")],
    outputs=[RESULT],
)
def watershed_from_points(
    context: RunContext, direction: Raster, points: Vector
) -> Raster:
    """Find the area whose water flows through each outlet.

    The cells get the id (fid) of the first outlet that their water reaches, so the area
    of an outlet does not include that of outlets further up. All other cells are empty.
    Outlets have to be exactly on a stream cell: use "Snap pour points" first.
    """
    ws = Workspace.of(context)
    grid, codes = _read_directions(direction)
    found = read_points(ws, context, points, grid.crs)
    number = {}
    for fid, cell in zip(found.fids, found.cells(grid).tolist(), strict=True):
        if cell < 0 or codes.ravel()[cell] == flow.NO_FLOW:
            context.log(f"Point {fid} is not on a cell with a direction", "warning")
        elif cell in number:
            context.log(f"Point {fid} is in the same cell as {number[cell]}", "warning")
        else:
            number[cell] = fid
    if not number:
        raise ToolError("No point is on the raster")
    ends = flow.outlets(codes, list(number))
    context.progress(0.5)
    owner = np.full(codes.size, -1, np.int32)
    owner[list(number)] = list(number.values())
    result = np.where(ends >= 0, owner[ends], -1)
    size = grid.size[0] * grid.size[1]
    if is_metric(grid.crs):
        for fid in list(number.values())[:50]:
            area = np.count_nonzero(result == fid) * size / 1e6
            context.log(f"Point {fid}: {area:,.4g} km²")
    return write_array(
        ws,
        context,
        grid,
        Layout("int32", -1),
        (result, result >= 0),
        f"Watersheds of {points.name or 'points'}",
    )


@tools.tool(
    "basins",
    "Basins",
    inputs=[DIRECTION],
    outputs=[RESULT],
    params=[
        Param(
            "minimum_size",
            "integer",
            1,
            minimum=1,
            help="Leave out basins with fewer cells",
        )
    ],
)
def basins(context: RunContext, direction: Raster, minimum_size: int) -> Raster:
    """Divide the raster into areas whose water leaves at the same cell.

    The basins are numbered from 1. There are many small ones along the edge, which
    can be left out.
    """
    ws = Workspace.of(context)
    grid, codes = _read_directions(direction)
    ends = flow.outlets(codes)
    context.progress(0.4)
    valid = ends >= 0
    if not valid.any():
        raise ToolError("The raster has no cells with data")
    size = np.bincount(ends[valid], minlength=codes.size)
    chosen = np.flatnonzero(size >= minimum_size)
    if not chosen.size:
        raise ToolError(f"The largest basin has only {size.max():,} cells")
    numbers = np.zeros(codes.size, np.int32)
    numbers[chosen] = np.arange(1, chosen.size + 1)
    result = np.where(valid, numbers[ends], 0)
    context.log(f"{chosen.size:,} basins")
    return write_array(
        ws,
        context,
        grid,
        Layout("int32", 0),
        (result, result > 0),
        named(direction, "basins"),
    )


@tools.tool(
    "snap_pour_points",
    "Snap pour points",
    inputs=[Port("points", "vector", help="Outlets"), ACCUMULATION],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "distance",
            "number",
            100,
            minimum=0,
            help="How far a point may be moved, in metres",
        )
    ],
)
def snap_pour_points(
    context: RunContext, points: Vector, accumulation: Raster, distance: float
) -> Vector:
    """Move outlets to the cell with the most water nearby.

    Each point goes to the centre of the cell with the highest accumulation within the
    distance; the nearest one if several are equal. The fields "moved" (metres) and
    "accumulation" are added. Points without data nearby stay where they are.
    """
    ws = Workspace.of(context)
    rows = []
    with open_raster(accumulation) as reader:
        grid = reader.grid
        band = reader.bands[0]
        found = read_points(ws, context, points, grid.crs)
        across, along = metres_per_unit(grid)
        dx, dy = grid.size
        reach = distance / across, distance / along
        if reach[0] * reach[1] / (dx * dy) > 25_000_000:
            raise ToolError("The distance is too large for the cells of this raster")
        for fid, x, y in zip(
            found.fids, found.xs.tolist(), found.ys.tolist(), strict=True
        ):
            window = grid.window_of(
                (x - reach[0], y - reach[1], x + reach[0], y + reach[1]), margin=1
            )
            if window is None:
                context.log(f"Point {fid} is outside of the raster", "warning")
                continue
            values = reader.read(band, window)
            xs, ys = grid.centres(
                np.arange(window[0], window[1]), np.arange(window[2], window[3])
            )
            east = (xs - x) * across
            north = (ys - y) * along
            away = np.hypot(north[:, None], east[None, :])
            # The cell that the point is in is always allowed.
            half = np.abs(north[:, None]) <= dy * along / 2 * (1 + 1e-9)
            own = half & (np.abs(east[None, :]) <= dx * across / 2 * (1 + 1e-9))
            allowed = ((away <= distance) | own) & ~np.isnan(values)
            if not allowed.any():
                context.log(f"There is no data near point {fid}", "warning")
                continue
            best = values[allowed].max()
            rank = np.where(allowed & (values == best), away, np.inf)
            row, column = np.unravel_index(int(rank.argmin()), rank.shape)
            rows.append(
                (
                    fid,
                    float(xs[column]),
                    float(ys[row]),
                    float(away[row, column]),
                    float(best),
                )
            )
    if not rows:
        raise ToolError("No point is on the raster")
    return _move_points(ws, context, points, grid, rows)


def _move_points(
    ws: Workspace,
    context: RunContext,
    points: Vector,
    grid: Grid,
    rows: list[tuple[int, float, float, float, float]],
) -> Vector:
    """Return the layer with new positions; other points stay in place."""
    xs, ys = move_points(
        grid.crs,
        layer_crs(points),
        np.array([row[1] for row in rows]),
        np.array([row[2] for row in rows]),
    )
    moved = add_fields(
        ws,
        context,
        points,
        [
            ("moved", "double precision"),
            ("accumulation", "double precision"),
            ("new_x", "double precision"),
            ("new_y", "double precision"),
        ],
        [
            (row[0], row[3], row[4], x, y)
            for row, x, y in zip(rows, xs.tolist(), ys.tolist(), strict=True)
        ],
        name="moved",
    )
    new = ws.columns(moved)[-2:]
    attributes, _ = ws.attributes(moved, "t", exclude=[c.name for c in new])
    return ws.create_vector(
        sql.SQL(
            "SELECT t.fid, coalesce(ST_SetSRID(ST_MakePoint(t.{}, t.{}), {}), t.geom)"
            " AS geom {} FROM {} AS t"
        ).format(
            sql.Identifier(new[0].name),
            sql.Identifier(new[1].name),
            sql.Literal(points.srid),
            attributes,
            ws.relation(moved),
        ),
        srid=points.srid,
        name=f"{points.name or 'Points'} snapped",
        context=context,
    )


@tools.tool(
    "topographic_wetness_index",
    "Topographic wetness index",
    inputs=[
        Port(
            "accumulation",
            "raster",
            help='Result of "Flow accumulation" with the unit cells',
        ),
        Port("slope", "raster", help='Result of "Slope" in degrees'),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "least_slope",
            "number",
            0.1,
            minimum=0.0001,
            maximum=10,
            help="Slope in degrees to use for cells that are flatter than this",
        )
    ],
)
def topographic_wetness_index(
    context: RunContext, accumulation: Raster, slope: Raster, least_slope: float
) -> Raster:
    """Estimate where water collects: high values are wet, low ones dry.

    The index is ln(a / tan(slope)), where a is the area that drains through a cell,
    divided by the cell width in metres. Make both inputs from the same height model.
    """
    ws = Workspace.of(context)
    with open_all([accumulation, slope], context, "bilinear") as (water, steep):
        if not is_metric(water.grid.crs):
            raise ToolError("The accumulation must be in a system in metres")
        dx, dy = water.grid.size
        width = math.sqrt(dx * dy)

        def part(window: Window) -> Cells:
            cells = water.read(water.bands[0], window).astype(np.float64)
            degrees = steep.read(steep.bands[0], window).astype(np.float64)
            tangent = np.tan(np.radians(np.clip(degrees, least_slope, 89.9)))
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log(cells * width / tangent)

        return write(
            ws,
            context,
            water.grid,
            Layout(),
            part,
            name="Topographic wetness index",
        )


@tools.tool(
    "flood_extent_by_water_level",
    "Flood extent by water level",
    inputs=[
        HEIGHTS,
        Port("source", "vector", help="Where the water comes from: river, lake, point"),
    ],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param(
            "level",
            "number",
            minimum=-1e9,
            maximum=1e9,
            help="Water level, in the unit of the heights",
        ),
        Param(
            "diagonal",
            "boolean",
            False,
            help="Let water pass between cells that only touch at a corner",
        ),
    ],
)
def flood_extent_by_water_level(
    context: RunContext,
    heights: Raster,
    source: Vector,
    band: int,
    level: float,
    diagonal: bool,
) -> Vector:
    """Find the area that lies below a water level and is connected with the source.

    Low areas behind a dam or ridge stay dry. The result is one feature with the true
    area in square metres, the volume in cubic metres (for heights in metres) and the
    greatest depth. The time the water needs is not considered.
    """
    ws = Workspace.of(context)
    with open_raster(heights) as reader:
        reader.check_band(band)
        reader.grid.limit(IN_MEMORY)
        grid = reader.grid
        cells = reader.read_all(band)
    shapes = list(read_shapes(ws, source, grid.crs, grid=grid))
    if not shapes:
        raise ToolError("The source has no features")
    context.progress(0.2)
    low = cells <= level
    labels, _ = label_regions(low, low, diagonal)
    context.progress(0.5)
    wet = burn([(shape, 1) for shape in shapes], grid, all_touched=True) == 1
    chosen = np.unique(labels[wet & low])
    if not chosen.size:
        raise ToolError("The source does not touch any cell below the water level")
    flooded = np.isin(labels, chosen)
    del labels, wet, low
    depth = np.where(flooded, level - cells.astype(np.float64), 0)
    size = cell_areas(grid)
    area = float(np.count_nonzero(flooded, axis=1) @ size)
    volume = float(depth.sum(axis=1) @ size)
    parts = rasterio.features.shapes(
        flooded.astype(np.uint8), mask=flooded, transform=grid.transform
    )
    polygons = store_shapes(
        ws,
        context,
        grid.crs,
        [],
        ((geometry,) for geometry, _ in parts),
        name="parts",
        shape="ST_MakeValid({})",
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT ST_Union(t.geom) AS geom, %(level)s::double precision AS level,"
            " %(area)s::double precision AS area,"
            " %(volume)s::double precision AS volume,"
            " %(depth)s::double precision AS greatest_depth FROM {} AS t"
        ).format(ws.relation(polygons)),
        {"level": level, "area": area, "volume": volume, "depth": float(depth.max())},
        srid=polygons.srid,
        name=f"Flood at {level:g}",
        context=context,
    )
