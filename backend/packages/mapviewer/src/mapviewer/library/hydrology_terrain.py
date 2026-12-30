"""Hydrology: hollows, channels and streams in height models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import rasterio.features
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _flow_math as flow
from mapviewer.library import _flow_paths as paths
from mapviewer.library._raster import (
    BAND,
    Field,
    Grid,
    Layout,
    burn,
    cell_areas,
    metres_per_unit,
    named,
    open_raster,
    part_of,
    read_shapes,
    stage,
    store_shapes,
    write_array,
)
from mapviewer.library._raster_math import Cells, distance_transform, label_regions
from mapviewer.library._terrain import open_heights
from mapviewer.library.hydrology import FLOW_CELLS, HEIGHTS, RESULT
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


def store_labels(
    context: RunContext,
    grid: Grid,
    labels: Cells,
    fields: Sequence[Field],
    values: Sequence[Sequence[Any]],
    name: str,
) -> Vector:
    """Turn numbered cells into a layer with one feature for each number.

    Args:
        context: The run.
        grid: The cells.
        labels: Numbers from 1; 0 for cells that do not belong to a feature.
        fields: Fields of the layer.
        values: Values of each feature, in the order of the numbers.
        name: Name for the user.
    """
    ws = Workspace.of(context)
    shapes = rasterio.features.shapes(
        labels.astype(np.int32), mask=labels > 0, transform=grid.transform
    )
    parts = store_shapes(
        ws,
        context,
        grid.crs,
        [("label", "integer")],
        ((geometry, int(value)) for geometry, value in shapes),
        name="parts",
        shape="ST_MakeValid({})",
    )
    table, _ = stage(
        ws,
        ["integer", *(kind for _, kind in fields)],
        ((number, *row) for number, row in enumerate(values, 1)),
    )
    columns = [
        sql.SQL(", s.{} AS {}").format(sql.Identifier(f"c{i}"), identifier(field))
        for i, (field, _) in enumerate(fields, 1)
    ]
    return ws.create_vector(
        sql.SQL(
            "SELECT p.label AS fid, p.geom {} FROM (SELECT t.label,"
            " ST_Union(t.geom) AS geom FROM {} AS t GROUP BY t.label) AS p"
            " JOIN {} AS s ON s.c0 = p.label ORDER BY p.label"
        ).format(sql.Composed(columns), ws.relation(parts), table),
        srid=parts.srid,
        name=name,
        context=context,
    )


# --- hollows


@tools.tool(
    "breach_depressions",
    "Breach depressions",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "maximum_depth",
            "number",
            None,
            minimum=0,
            maximum=1e12,
            help="Deepest cut that is allowed, in the unit of the heights; empty for"
            " any depth",
        ),
        Param(
            "maximum_length",
            "integer",
            None,
            minimum=1,
            maximum=1_000_000,
            help="Longest channel that is allowed, in cells; empty for any length",
        ),
    ],
)
def breach_depressions(
    context: RunContext,
    heights: Raster,
    band: int,
    maximum_depth: float | None,
    maximum_length: int | None,
) -> Raster:
    """Drain hollows by cutting channels through what blocks the water.

    In height models, bridges, roads and trees often dam streams that flow on in
    reality. From the bottom of each hollow, a channel one cell wide is cut over the
    lowest edge to lower ground; it is as deep as the bottom. This changes fewer cells
    than "Fill sinks", which raises the whole hollow, and keeps the ground behind a
    dam.

    Hollows whose channel would be too deep or too long stay as they are; fill them
    afterwards. Water can leave at the edge of the raster and at empty cells. At most
    9 million cells.
    """
    with open_raster(heights) as reader:
        dtype = str(reader.float_type)
    with open_heights(context, heights, band, metric=False) as ground:
        grid = ground.grid
        grid.limit(FLOW_CELLS)
        cells = ground.read_all()
    found, made, left = paths.breach(
        cells,
        math.inf if maximum_depth is None else maximum_depth,
        math.inf if maximum_length is None else maximum_length,
        part_of(context, 0.05, 0.95),
    )
    lowered = cells - found
    context.log(
        f"{made:,} channels were cut through {np.count_nonzero(lowered > 0):,} cells,"
        f" up to {np.nanmax(lowered):g} deep"
    )
    if left:
        context.log(f"{left:,} hollows were left as they are", "warning")
    return write_array(
        Workspace.of(context),
        context,
        grid,
        Layout(dtype),
        found,
        named(heights, "breached"),
    )


@tools.tool(
    "identify_sinks",
    "Identify sinks",
    inputs=[HEIGHTS],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param(
            "minimum_depth",
            "number",
            0,
            minimum=0,
            maximum=1e12,
            help="Leave out hollows that are not deeper than this, in the unit of the"
            " heights; most very shallow ones are errors in the data",
        ),
        Param(
            "minimum_cells",
            "integer",
            1,
            minimum=1,
            help="Leave out hollows with fewer cells",
        ),
    ],
)
def identify_sinks(
    context: RunContext,
    heights: Raster,
    band: int,
    minimum_depth: float,
    minimum_cells: int,
) -> Vector:
    """Find hollows from which water cannot flow out, such as sinkholes and ponds.

    The result has a polygon for the area that would be under water if the hollow was
    full, with these fields:

    - ``level``: height at which the water flows over the lowest edge
    - ``depth``: from this level to the deepest cell, in the unit of the heights
    - ``area``: true area in square metres
    - ``volume``: in cubic metres, for heights in metres

    Water can leave at the edge of the raster and at empty cells, so there are no
    hollows there. A hollow with smaller ones inside is one feature. At most 9 million
    cells.
    """
    with open_heights(context, heights, band, metric=False) as ground:
        grid = ground.grid
        grid.limit(FLOW_CELLS)
        cells = ground.read_all()
    filled, _ = flow.flood(cells, part_of(context, 0.05, 0.6))
    depth = np.nan_to_num(filled - cells)
    labels, count = label_regions(filled, depth > 0, diagonal=True)
    flat = labels.ravel()
    deepest = np.zeros(count + 1)
    np.maximum.at(deepest, flat, depth.ravel())
    size = np.bincount(flat, minlength=count + 1)
    chosen = (deepest > minimum_depth) & (size >= minimum_cells)
    chosen[0] = False
    if not chosen.any():
        raise ToolError("There are no such hollows")
    numbers = np.zeros(count + 1, np.int32)
    numbers[chosen] = np.arange(1, np.count_nonzero(chosen) + 1)
    areas = np.broadcast_to(cell_areas(grid)[:, None], cells.shape)
    area = np.bincount(flat, weights=areas.ravel(), minlength=count + 1)
    volume = np.bincount(flat, weights=(areas * depth).ravel(), minlength=count + 1)
    level = np.zeros(count + 1)
    level[flat] = filled.ravel()
    context.log(f"{np.count_nonzero(chosen):,} hollows")
    return store_labels(
        context,
        grid,
        numbers[labels],
        [
            ("level", "double precision"),
            ("depth", "double precision"),
            ("area", "double precision"),
            ("volume", "double precision"),
        ],
        np.column_stack([level, deepest, area, volume])[chosen].tolist(),
        named(heights, "sinks"),
    )


# --- known streams


@tools.tool(
    "burn_streams",
    "Burn streams",
    inputs=[
        HEIGHTS,
        Port("streams", "vector", help="Known streams as lines, or lakes as polygons"),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "depth",
            "number",
            10,
            minimum=0,
            maximum=1e6,
            help="How much lower the streams get, in the unit of the heights",
        ),
        Param(
            "distance",
            "number",
            0,
            minimum=0,
            maximum=1e6,
            help="Lower the ground on both sides as well, up to this many metres from"
            " the stream and less and less, so that water nearby finds it",
        ),
    ],
)
def burn_streams(
    context: RunContext,
    heights: Raster,
    streams: Vector,
    band: int,
    depth: float,
    distance: float,
) -> Raster:
    """Lower a height model along known streams, so that water follows them.

    Every cell that a stream touches gets lower by the depth. With a distance, the
    ground beside it does too: by half of the depth in the middle between the stream
    and the distance. Use the result only to find flow directions; its heights are not
    real. At most 50 million cells.
    """
    ws = Workspace.of(context)
    with open_heights(context, heights, band, metric=False) as ground:
        grid = ground.grid
        grid.limit(50_000_000)
        cells = ground.read_all()
        dtype = str(ground.reader.float_type)
    shapes = ((shape, 1) for shape in read_shapes(ws, streams, grid.crs, grid=grid))
    wet = burn(shapes, grid, all_touched=True) == 1
    if not wet.any():
        raise ToolError("No stream is on the height model")
    share = wet.astype(np.float64)
    if distance:
        across, along = metres_per_unit(grid)
        dx, dy = grid.size
        away, _ = distance_transform(
            wet, dy * along, dx * across, part_of(context, 0.3, 0.8)
        )
        share = np.clip(1 - away / distance, 0, 1).astype(np.float64)
    context.log(f"{np.count_nonzero(wet & ~np.isnan(cells)):,} cells are streams")
    return write_array(
        ws,
        context,
        grid,
        Layout(dtype),
        cells - depth * share,
        named(heights, "with streams"),
    )
