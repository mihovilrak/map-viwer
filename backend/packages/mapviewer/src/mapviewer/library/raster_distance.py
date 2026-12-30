"""Raster analysis: distance and cost."""

from __future__ import annotations

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library._flow_math import cost_distance as spread
from mapviewer.library._flow_math import trace
from mapviewer.library._raster import (
    BAND,
    IN_MEMORY,
    Grid,
    Layout,
    burn,
    metric_grid,
    move_edges,
    named,
    open_raster,
    part_of,
    read_points,
    read_shapes,
    store_shapes,
    write_array,
)
from mapviewer.library._raster_math import (
    Cells,
    distance_transform,
    parse_numbers,
)
from mapviewer.library.raster_management import grid_for
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RESULT = Port("result", "raster")
FEATURES = Port("layer", "vector", help="Points, lines or polygons")
COST = Port("cost", "raster", help="Cost of crossing one metre in each cell, above 0")
COST_CELLS = 9_000_000
"""Most cells of the cost tools: about half a minute."""

FAR = Param(
    "maximum_distance",
    "number",
    None,
    minimum=0,
    maximum=1e8,
    help="Metres; cells further away become empty. Leave empty for no limit",
)
CELL_SIZE = Param("cell_size", "number", 10, minimum=1e-6, maximum=1e7, help="Metres")
MARGIN = Param(
    "margin",
    "number",
    1000,
    minimum=0,
    help="How far the raster reaches beyond the features, in metres",
)


@tools.tool(
    "proximity",
    "Proximity",
    inputs=[Port("raster", "raster", help="Raster with the target cells")],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "targets",
            "text",
            "",
            help="Values of the target cells, separated by commas; empty for all"
            " values except 0",
        ),
        FAR,
    ],
)
def proximity(
    context: RunContext,
    raster: Raster,
    band: int,
    targets: str,
    maximum_distance: float | None,
) -> Raster:
    """Calculate the distance from each cell to the nearest target cell, in metres.

    Distances are straight lines between the centres of cells. Rasters in degrees or
    Web Mercator are converted to the UTM zone in their middle first, and the result
    stays in it. Cells without data get a distance too.
    """
    ws = Workspace.of(context)
    wanted = parse_numbers(targets, "targets")
    with open_raster(raster) as reader:
        reader.check_band(band)
        reader.grid.limit(IN_MEMORY)
        own = reader.grid
        grid = metric_grid(own, context)
        found = _targets(reader.read_all(band), wanted)
    if not found.any():
        raise ToolError("The raster has no target cells")
    if not grid.matches(own):
        edges = move_edges(found, own, grid)
        with open_raster(raster, grid) as reader:
            found = _targets(reader.read_all(band), wanted) | edges
    return _write_distance(
        ws, context, grid, found, maximum_distance, named(raster, "proximity")
    )


def _targets(values: Cells, wanted: list[float]) -> Cells:
    found = np.isin(values, np.array(wanted, values.dtype)) if wanted else values != 0
    return found & ~np.isnan(values)


def _write_distance(
    ws: Workspace,
    context: RunContext,
    grid: Grid,
    found: Cells,
    maximum: float | None,
    name: str,
) -> Raster:
    dx, dy = grid.size
    distance, _ = distance_transform(found, dy, dx, part_of(context, 0.1, 0.8))
    if maximum is not None:
        distance[distance > maximum] = np.nan
    return write_array(ws, context, grid, Layout("float32"), distance, name)


def _source_cells(
    ws: Workspace, context: RunContext, layer: Vector, grid: Grid
) -> tuple[Cells, list[int]]:
    """Return the number of the feature on each cell, from 1, and their ids."""
    shapes = list(read_shapes(ws, layer, grid.crs))
    if not shapes:
        raise ToolError(f"{layer.name or 'The layer'} has no features")
    context.progress(0.05)
    cells = burn(
        [(shape, number) for number, shape in enumerate(shapes, 1)],
        grid,
        dtype="int32",
        all_touched=True,
    )
    return cells, [shape.fid for shape in shapes]


@tools.tool(
    "euclidean_distance",
    "Euclidean distance",
    inputs=[FEATURES],
    outputs=[RESULT],
    params=[CELL_SIZE, MARGIN, FAR],
)
def euclidean_distance(
    context: RunContext,
    layer: Vector,
    cell_size: float,
    margin: float,
    maximum_distance: float | None,
) -> Raster:
    """Calculate the straight distance from each cell to the nearest feature, in metres.

    The features are drawn into cells first, so distances are exact to about one cell.
    Cells that a feature touches have the distance 0. The raster is in the system of the
    layer if that is projected in metres, otherwise in the UTM zone in its middle.
    """
    ws = Workspace.of(context)
    grid = grid_for(ws, context, layer, cell_size, margin, IN_MEMORY)
    cells, _ = _source_cells(ws, context, layer, grid)
    return _write_distance(
        ws,
        context,
        grid,
        cells > 0,
        maximum_distance,
        f"Distance to {layer.name or 'features'}",
    )


@tools.tool(
    "euclidean_allocation",
    "Euclidean allocation",
    inputs=[FEATURES],
    outputs=[RESULT],
    params=[
        CELL_SIZE,
        MARGIN,
        Param(
            "field",
            "field",
            None,
            help="Number field of the layer to write; empty for the id (fid)",
        ),
        FAR,
    ],
)
def euclidean_allocation(
    context: RunContext,
    layer: Vector,
    cell_size: float,
    margin: float,
    field: str | None,
    maximum_distance: float | None,
) -> Raster:
    """Give each cell the id, or another number, of the nearest feature.

    The features are drawn into cells first, so borders are exact to about one cell.
    Where features overlap, the one with the highest id is used. Cells whose feature
    has no value in the field are empty.
    """
    ws = Workspace.of(context)
    grid = grid_for(ws, context, layer, cell_size, margin, IN_MEMORY)
    cells, fids = _source_cells(ws, context, layer, grid)
    dx, dy = grid.size
    distance, nearest = distance_transform(
        cells > 0, dy, dx, part_of(context, 0.1, 0.8)
    )
    number = cells.ravel()[nearest] - 1
    valid = np.ones(number.shape, bool)
    if maximum_distance is not None:
        valid = distance <= maximum_distance
    del distance, nearest
    name = f"{layer.name or 'Features'} allocation"
    result, known, layout = _values_of(ws, layer, grid, field, fids)
    return write_array(
        ws, context, grid, layout, (result[number], valid & known[number]), name
    )


def _values_of(
    ws: Workspace, layer: Vector, grid: Grid, field: str | None, fids: list[int]
) -> tuple[Cells, Cells, Layout]:
    """Return the number to write for each feature, whether it has one, and how."""
    if field is None:
        result = np.array(fids, np.int32)
        return result, np.ones(len(fids), bool), Layout("int32", -(2**31))
    shapes = read_shapes(ws, layer, grid.crs, field)
    values = np.array(
        [np.nan if s.value is None else s.value for s in shapes], np.float64
    )
    whole = bool(np.all(np.isnan(values) | (values == np.rint(values))))
    small = bool(np.nanmax(np.abs(values), initial=0) < 2**31)
    layout = Layout("int32", -(2**31)) if whole and small else Layout("float64")
    return values, ~np.isnan(values), layout


@tools.tool(
    "euclidean_direction",
    "Euclidean direction",
    inputs=[FEATURES],
    outputs=[RESULT],
    params=[CELL_SIZE, MARGIN, FAR],
)
def euclidean_direction(
    context: RunContext,
    layer: Vector,
    cell_size: float,
    margin: float,
    maximum_distance: float | None,
) -> Raster:
    """Calculate the direction from each cell to the nearest feature, in degrees.

    The direction is counted clockwise from the north of the raster: 90 is east, 180
    south, 270 west and 360 north. Cells that a feature touches have the value 0. The
    features are drawn into cells first, so directions to near features are not exact.

    The raster is in the system of the layer if that is projected in metres, otherwise
    in the UTM zone in its middle.
    """
    ws = Workspace.of(context)
    grid = grid_for(ws, context, layer, cell_size, margin, IN_MEMORY)
    cells, _ = _source_cells(ws, context, layer, grid)
    dx, dy = grid.size
    distance, nearest = distance_transform(
        cells > 0, dy, dx, part_of(context, 0.1, 0.8)
    )
    row, column = np.divmod(nearest, grid.width)
    down = (row - np.arange(grid.height)[:, None]) * dy
    right = (column - np.arange(grid.width)) * dx
    angle = np.degrees(np.arctan2(right, -down)).astype(np.float32)
    angle = np.where(angle <= 0, angle + 360, angle)
    angle[distance == 0] = 0
    if maximum_distance is not None:
        angle[distance > maximum_distance] = np.nan
    return write_array(
        ws,
        context,
        grid,
        Layout("float32"),
        angle,
        f"Direction to {layer.name or 'features'}",
    )


# --- cost


def _read_cost(context: RunContext, cost: Raster, band: int) -> tuple[Grid, Cells]:
    with open_raster(cost) as reader:
        reader.check_band(band)
        reader.grid.limit(COST_CELLS)
        own = reader.grid
        grid = metric_grid(own, context)
        values = reader.read_all(band)
    if not grid.matches(own):
        walls = move_edges(np.isnan(values), own, grid)
        with open_raster(cost, grid) as reader:
            values = reader.read_all(band)
        values[walls] = np.nan
    if np.isnan(values).all():
        raise ToolError("The cost raster has no cells with data")
    lowest = float(np.nanmin(values))
    if lowest <= 0:
        raise ToolError(
            f"Costs must be above 0, but the raster has the value {lowest:g}; empty"
            " cells that cannot be crossed instead"
        )
    return grid, values


@tools.tool(
    "cost_distance",
    "Cost distance",
    inputs=[
        Port("sources", "vector", help="Features to start from"),
        COST,
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "maximum_cost",
            "number",
            None,
            minimum=0,
            help="Cells that cost more become empty; leave empty for no limit",
        ),
    ],
)
def cost_distance(
    context: RunContext,
    sources: Vector,
    cost: Raster,
    band: int,
    maximum_cost: float | None,
) -> Raster:
    """Calculate the least total cost to reach each cell from the nearest source.

    A step between two cells costs its length in metres times the mean cost of both,
    in 8 directions. Empty cells cannot be crossed. Rasters in degrees or Web Mercator
    are converted to the UTM zone in their middle. At most 9 million cells.
    """
    ws = Workspace.of(context)
    grid, values = _read_cost(context, cost, band)
    cells, _ = _source_cells(ws, context, sources, grid)
    starts = np.flatnonzero((cells > 0) & ~np.isnan(values))
    if not starts.size:
        raise ToolError("No source is on a cell with a cost")
    dx, dy = grid.size
    spent, _ = spread(values, starts.tolist(), dy, dx, part_of(context, 0.1, 0.9))
    valid = np.isfinite(spent)
    if maximum_cost is not None:
        valid &= spent <= maximum_cost
    context.log(f"{np.count_nonzero(valid):,} cells can be reached")
    return write_array(
        ws,
        context,
        grid,
        Layout("float32"),
        (spent, valid),
        f"Cost distance to {sources.name or 'sources'}",
    )


@tools.tool(
    "least_cost_path",
    "Least cost path",
    inputs=[
        Port("points", "vector", help="The start and one or more destinations"),
        COST,
    ],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param(
            "start",
            "integer",
            None,
            help="Id (fid) of the point to start from; empty for the first one",
        ),
    ],
)
def least_cost_path(
    context: RunContext, points: Vector, cost: Raster, band: int, start: int | None
) -> Vector:
    """Find the cheapest route from one point to each of the others.

    A step between two cells costs its length in metres times the mean cost of both,
    in 8 directions. The lines run through the centres of cells. Their fields are the
    total cost, the length in metres and the ids of both points. Empty cells cannot be
    crossed. At most 9 million cells.
    """
    ws = Workspace.of(context)
    grid, values = _read_cost(context, cost, band)
    found = read_points(ws, context, points, grid.crs)
    cells = found.cells(grid).tolist()
    place = dict(zip(found.fids, cells, strict=True))
    if start is None:
        start = found.fids[0]
    if start not in place:
        raise ToolError(f"There is no point with the id {start}")
    if len(place) < 2:
        raise ToolError("At least two points are needed: a start and a destination")
    flat = values.ravel()
    if place[start] < 0 or np.isnan(flat[place[start]]):
        raise ToolError("The start is not on a cell with a cost")
    goals = {}
    for fid, cell in place.items():
        if fid == start:
            continue
        if cell < 0 or np.isnan(flat[cell]):
            context.log(f"Point {fid} is not on a cell with a cost", "warning")
        else:
            goals[fid] = cell
    dx, dy = grid.size
    spent, link = spread(
        values,
        [place[start]],
        dy,
        dx,
        part_of(context, 0.1, 0.9),
        targets=list(goals.values()),
    )
    rows = []
    for fid, cell in goals.items():
        total = float(spent.ravel()[cell])
        if cell == place[start]:
            context.log(f"Point {fid} is in the same cell as the start", "warning")
            continue
        if not np.isfinite(total):
            context.log(f"There is no way to point {fid}", "warning")
            continue
        path = np.array(trace(link, cell)[::-1])
        row, column = np.divmod(path, grid.width)
        xs, ys = grid.centres(row, column)
        line = np.column_stack([xs, ys])
        length = float(np.hypot(*np.diff(line, axis=0).T).sum())
        geometry = {"type": "LineString", "coordinates": line.tolist()}
        rows.append((geometry, start, fid, total, length))
    if not rows:
        raise ToolError("No destination can be reached")
    return store_shapes(
        ws,
        context,
        grid.crs,
        [
            ("from_point", "integer"),
            ("to_point", "integer"),
            ("cost", "double precision"),
            ("length", "double precision"),
        ],
        rows,
        name=f"Least cost paths from {points.name or 'points'}",
    )


@tools.tool(
    "cost_allocation",
    "Cost allocation",
    inputs=[Port("sources", "vector", help="Features to start from"), COST],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "field",
            "field",
            None,
            help="Number field of the sources to write; empty for the id (fid)",
        ),
        Param(
            "maximum_cost",
            "number",
            None,
            minimum=0,
            help="Cells that cost more become empty; leave empty for no limit",
        ),
    ],
)
def cost_allocation(
    context: RunContext,
    sources: Vector,
    cost: Raster,
    band: int,
    field: str | None,
    maximum_cost: float | None,
) -> Raster:
    """Give each cell the id, or another number, of the cheapest source to reach.

    For example, which fire station reaches each place first. A step between two cells
    costs its length in metres times the mean cost of both, in 8 directions. Empty cells
    cannot be crossed, and cells that no source can reach are empty. Where sources
    overlap, the one with the highest id is used. At most 9 million cells.
    """
    ws = Workspace.of(context)
    grid, values = _read_cost(context, cost, band)
    cells, fids = _source_cells(ws, context, sources, grid)
    starts = np.flatnonzero((cells > 0) & ~np.isnan(values))
    if not starts.size:
        raise ToolError("No source is on a cell with a cost")
    dx, dy = grid.size
    spent, link = spread(values, starts.tolist(), dy, dx, part_of(context, 0.1, 0.8))
    origin = link.ravel()
    origin = np.where(origin < 0, np.arange(origin.size), origin)
    while True:
        # Each round doubles the length of the way back that is covered.
        further = origin[origin]
        if np.array_equal(further, origin):
            break
        origin = further
    valid = np.isfinite(spent)
    if maximum_cost is not None:
        valid &= spent <= maximum_cost
    number = np.maximum(cells.ravel()[origin].reshape(cells.shape) - 1, 0)
    result, known, layout = _values_of(ws, sources, grid, field, fids)
    context.log(f"{np.count_nonzero(valid):,} cells can be reached")
    return write_array(
        ws,
        context,
        grid,
        layout,
        (result[number], valid & known[number]),
        f"Cost allocation of {sources.name or 'sources'}",
    )


@tools.tool(
    "least_cost_corridor",
    "Least cost corridor",
    inputs=[
        Port("starts", "vector", help="Features on one side"),
        Port("ends", "vector", help="Features on the other side"),
        COST,
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "tolerance",
            "number",
            10,
            minimum=0,
            help="Percent that a route may cost more than the cheapest one",
        ),
        Param(
            "output",
            "choice",
            "extra cost in percent",
            choices=("extra cost in percent", "total cost"),
            help="Value of each cell: how much more than the cheapest route the best"
            " route through this cell costs, or its cost",
        ),
    ],
)
def least_cost_corridor(
    context: RunContext,
    starts: Vector,
    ends: Vector,
    cost: Raster,
    band: int,
    tolerance: float,
    output: str,
) -> Raster:
    """Find the zone in which nearly cheapest routes between two sides run.

    A single route hides that others may be nearly as good. This shows all cells that a
    route can use without costing much more than the cheapest one, for example for a
    road or for wild animals between two forests. All other cells are empty.

    A step between two cells costs its length in metres times the mean cost of both, in
    8 directions. Empty cells cannot be crossed. At most 9 million cells.
    """
    ws = Workspace.of(context)
    grid, values = _read_cost(context, cost, band)
    dx, dy = grid.size
    total = np.zeros(values.shape)
    for number, layer in enumerate((starts, ends)):
        cells, _ = _source_cells(ws, context, layer, grid)
        used = np.flatnonzero((cells > 0) & ~np.isnan(values))
        if not used.size:
            raise ToolError(
                f"No feature of {layer.name or 'the layer'} is on a cell with a cost"
            )
        part = part_of(context, 0.1 + 0.4 * number, 0.5 + 0.4 * number)
        total += spread(values, used.tolist(), dy, dx, part)[0]
    least = float(total.min())
    if not np.isfinite(least):
        raise ToolError("There is no way between the two layers")
    context.log(f"The cheapest route costs {least:g}")
    # The two sums are added in another order for each cell.
    valid = total <= least * (1 + tolerance / 100) * (1 + 1e-9)
    if output != "total cost":
        if least == 0:
            raise ToolError(
                "The two layers touch, so the cheapest route costs nothing; choose the"
                " total cost"
            )
        total = np.maximum(total / least - 1, 0) * 100
    return write_array(
        ws,
        context,
        grid,
        Layout("float32"),
        (total, valid),
        f"Corridor from {starts.name or 'layer'} to {ends.name or 'layer'}",
    )
