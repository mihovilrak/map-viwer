"""Interpolation and density: rasters from the values or positions of points."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from psycopg import sql
from rasterio.errors import RasterioError

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ProgramError, ToolError
from mapviewer.library._raster import (
    Grid,
    Layout,
    Points,
    part_of,
    read_points,
    write_array,
)
from mapviewer.library._raster_math import (
    Cells,
    add_kernels,
    footprint,
    window_sum,
)
from mapviewer.library.raster_management import grid_for
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

POINTS = Port("points", "vector", help="Points with a measured value")
RESULT = Port("result", "raster")
FIELD = Param("field", "field", help="Number field of the points to interpolate")
CELL_SIZE = Param("cell_size", "number", 10, minimum=1e-6, maximum=1e7, help="Metres")
MARGIN = Param(
    "margin",
    "number",
    0,
    minimum=0,
    help="How far the raster reaches beyond the points, in metres",
)
POWER = Param(
    "power",
    "number",
    2,
    minimum=0.1,
    maximum=10,
    help="Higher values give near points more weight",
)
_CELLS = 25_000_000
_EMPTY = -1.7e38


def _grid(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    algorithm: str,
    name: str,
    work: float = 0,
) -> Raster:
    """Interpolate with ``gdal_grid``.

    Args:
        context: The run.
        points: The points.
        field: Field with their values.
        cell_size: Metres.
        margin: Metres.
        algorithm: Algorithm and its options, without the value for no data.
        name: What was done.
        work: Most points times cells, for algorithms that use all points for
            each cell.
    """
    ws = Workspace.of(context)
    grid = grid_for(ws, context, points, cell_size, margin, _CELLS)
    found = read_points(ws, context, points, grid.crs, field)
    if work and len(found.fids) * grid.cells > work:
        raise ToolError(
            f"{len(found.fids):,} points and {grid.cells:,} cells would take too long;"
            ' choose larger cells or use "IDW with search radius"'
        )
    source = _point_file(ws, found, grid)
    raw = ws.new_file(".tif")
    west, south, east, north = grid.bounds
    context.progress(0.1)
    ws.run_program(
        [
            "gdal_grid",
            "-q",
            "-l",
            "points",
            "-txe",
            repr(west),
            repr(east),
            "-tye",
            repr(south),
            repr(north),
            "-outsize",
            str(grid.width),
            str(grid.height),
            "-ot",
            "Float64",
            "-of",
            "GTiff",
            "-a",
            f"{algorithm}:nodata={_EMPTY!r}",
            str(source),
            str(raw),
        ],
        context,
    )
    context.progress(0.8)
    try:
        with rasterio.open(raw) as result:
            cells = result.read(1)
            # Rows can go from south to north.
            if result.transform.e > 0:
                cells = cells[::-1]
    except RasterioError as exc:
        raise ToolError(f"The interpolation gave no raster: {exc}") from exc
    cells[cells <= _EMPTY * 0.99] = np.nan
    if np.isnan(cells).all():
        raise ToolError("No cell got a value; check the settings and the points")
    return write_array(
        ws,
        context,
        grid,
        Layout("float32"),
        cells,
        f"{points.name or 'Points'} {field} {name}",
    )


def _point_file(ws: Workspace, points: Points, grid: Grid) -> Path:
    """Write points as a file for GDAL, with their value as height."""
    table = ws.new_file(".csv")
    rows = zip(
        points.xs.tolist(), points.ys.tolist(), points.values.tolist(), strict=True
    )
    with table.open("w", encoding="ascii") as file:
        file.write("x,y,z\n")
        for x, y, z in rows:
            file.write(f"{x!r},{y!r},{z!r}\n")
    layer = ws.new_file(".vrt")
    system = grid.crs.to_epsg()
    layer.write_text(
        '<OGRVRTDataSource><OGRVRTLayer name="points">'
        f'<SrcDataSource relativeToVRT="1">{table.name}</SrcDataSource>'
        f"<SrcLayer>{table.stem}</SrcLayer>"
        "<GeometryType>wkbPoint25D</GeometryType>"
        f"<LayerSRS>EPSG:{system}</LayerSRS>"
        '<GeometryField encoding="PointFromColumns" x="x" y="y" z="z"/>'
        "</OGRVRTLayer></OGRVRTDataSource>",
        encoding="ascii",
    )
    return layer


@tools.tool(
    "inverse_distance_weighting",
    "Inverse distance weighting",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[FIELD, CELL_SIZE, MARGIN, POWER],
)
def inverse_distance_weighting(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    power: float,
) -> Raster:
    """Calculate a surface from the values of all points; near points count more.

    The surface goes through the points and never gets higher or lower than their
    values. Use "IDW with search radius" for many points. The raster is in the system
    of the points if that is projected in metres, otherwise in the UTM zone in their
    middle. Points without a value are left out.
    """
    return _grid(
        context,
        points,
        field,
        cell_size,
        margin,
        f"invdist:power={power!r}:smoothing=0.0",
        "IDW",
        work=5e10,
    )


@tools.tool(
    "idw_with_search_radius",
    "IDW with search radius",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        FIELD,
        CELL_SIZE,
        MARGIN,
        POWER,
        Param("radius", "number", 1000, minimum=1e-6, help="Metres"),
        Param(
            "maximum_points",
            "integer",
            12,
            minimum=1,
            maximum=1000,
            help="Use only this many of the nearest points",
        ),
        Param(
            "minimum_points",
            "integer",
            1,
            minimum=1,
            maximum=1000,
            help="Leave cells empty that have fewer points within the radius",
        ),
    ],
)
def idw_with_search_radius(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    power: float,
    radius: float,
    maximum_points: int,
    minimum_points: int,
) -> Raster:
    """Calculate a surface from the nearest points of each cell; near ones count more.

    Cells without enough points within the radius stay empty. The raster is in the
    system of the points if that is projected in metres, otherwise in the UTM zone in
    their middle.
    """
    if minimum_points > maximum_points:
        raise ToolError("The minimum of points is above the maximum")
    return _grid(
        context,
        points,
        field,
        cell_size,
        margin,
        f"invdistnn:power={power!r}:smoothing=0.0:radius={radius!r}"
        f":max_points={maximum_points}:min_points={minimum_points}",
        "IDW",
    )


@tools.tool(
    "nearest_neighbour_interpolation",
    "Nearest neighbour interpolation",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        FIELD,
        CELL_SIZE,
        MARGIN,
        Param(
            "radius",
            "number",
            None,
            minimum=1e-6,
            help="Metres; cells without a point within it stay empty. Leave empty for"
            " no limit",
        ),
    ],
)
def nearest_neighbour_interpolation(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    radius: float | None,
) -> Raster:
    """Give each cell the value of the closest point.

    Suits classes and values that must not be mixed. The raster is in the system of
    the points if that is projected in metres, otherwise in the UTM zone in their
    middle.
    """
    reach = 0.0 if radius is None else radius
    return _grid(
        context,
        points,
        field,
        cell_size,
        margin,
        f"nearest:radius1={reach!r}:radius2={reach!r}:angle=0.0",
        "nearest",
    )


@tools.tool(
    "linear_interpolation_tin",
    "Linear interpolation (TIN)",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[FIELD, CELL_SIZE],
)
def linear_interpolation_tin(
    context: RunContext, points: Vector, field: str, cell_size: float
) -> Raster:
    """Join the points to triangles, and interpolate evenly within each.

    The surface goes through the points. Cells outside of all triangles stay empty. At
    least three points that are not on one line are needed. The raster is in the
    system of the points if that is projected in metres, otherwise in the UTM zone in
    their middle.
    """
    try:
        return _grid(
            context, points, field, cell_size, 0, "linear:radius=0.0", "triangles"
        )
    except ProgramError as exc:
        if "Delaunay" not in str(exc):
            raise
        raise ToolError(
            "The points do not form a triangle; at least three points that are not on"
            " one line are needed"
        ) from exc


ELLIPSE = (
    Param(
        "radius",
        "number",
        1000,
        minimum=1e-6,
        help="Points within this distance of a cell count, in metres",
    ),
    Param(
        "second_radius",
        "number",
        None,
        minimum=1e-6,
        help="For an ellipse instead of a circle: its other half axis, in metres. The"
        " first one points east, unless there is an angle",
    ),
    Param(
        "angle",
        "number",
        0,
        minimum=0,
        maximum=360,
        help="Turns the ellipse against the clock, in degrees",
    ),
)
MINIMUM_POINTS = Param(
    "minimum_points",
    "integer",
    1,
    minimum=1,
    maximum=1_000_000,
    help="Leave cells empty that have fewer points around them",
)


def _ellipse(radius: float, second: float | None, angle: float, points: int) -> str:
    """Return the options of ``gdal_grid`` for the points around a cell."""
    second = radius if second is None else second
    return f"radius1={radius!r}:radius2={second!r}:angle={angle!r}:min_points={points}"


@tools.tool(
    "moving_average_interpolation",
    "Moving average interpolation",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[FIELD, CELL_SIZE, MARGIN, *ELLIPSE, MINIMUM_POINTS],
)
def moving_average_interpolation(
    context: RunContext,
    points: Vector,
    field: str,
    cell_size: float,
    margin: float,
    radius: float,
    second_radius: float | None,
    angle: float,
    minimum_points: int,
) -> Raster:
    """Give each cell the average of the points around it.

    All points in the circle or ellipse count the same, so the surface does not go
    through the points and has small steps. Cells without enough points stay empty. The
    raster is in the system of the points if that is projected in metres, otherwise in
    the UTM zone in their middle.
    """
    return _grid(
        context,
        points,
        field,
        cell_size,
        margin,
        "average:" + _ellipse(radius, second_radius, angle, minimum_points),
        "moving average",
        work=5e10,
    )


METRICS = {
    "count": "count",
    "minimum": "minimum",
    "maximum": "maximum",
    "range": "range",
    "mean distance": "average_distance",
    "mean distance between points": "average_distance_pts",
}


@tools.tool(
    "data_metrics_grid",
    "Data metrics grid",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "metric",
            "choice",
            "count",
            choices=tuple(METRICS),
            help="Number of points, lowest or highest value, their difference, the mean"
            " distance from the cell to the points, or that between the points",
        ),
        CELL_SIZE,
        MARGIN,
        *ELLIPSE,
        MINIMUM_POINTS,
    ],
)
def data_metrics_grid(
    context: RunContext,
    points: Vector,
    field: str,
    metric: str,
    cell_size: float,
    margin: float,
    radius: float,
    second_radius: float | None,
    angle: float,
    minimum_points: int,
) -> Raster:
    """Describe the points around each cell, for example to judge an interpolation.

    Few points, a large distance or a large range mean that interpolated values are
    uncertain there. Distances are in metres. Cells without enough points stay empty;
    the distance between points needs at least two. The raster is in the system of the
    points if that is projected in metres, otherwise in the UTM zone in their middle.
    """
    if metric == "mean distance between points":
        minimum_points = max(minimum_points, 2)
    return _grid(
        context,
        points,
        field,
        cell_size,
        margin,
        f"{METRICS[metric]}:" + _ellipse(radius, second_radius, angle, minimum_points),
        metric,
        work=5e10 if metric != "mean distance between points" else 5e9,
    )


# --- density


@tools.tool(
    "kernel_density_heatmap",
    "Kernel density (heatmap)",
    inputs=[Port("points", "vector", help="Points to count")],
    outputs=[RESULT],
    params=[
        Param(
            "radius",
            "number",
            500,
            minimum=1e-6,
            help="How far a point spreads, in metres; larger values are smoother",
        ),
        CELL_SIZE,
        Param(
            "weight_field",
            "field",
            None,
            help="Number field of the points: how much each one counts",
        ),
    ],
)
def kernel_density_heatmap(
    context: RunContext,
    points: Vector,
    radius: float,
    cell_size: float,
    weight_field: str | None,
) -> Raster:
    """Show where points are dense, as a smooth surface.

    The values are points per square kilometre, or the sum of the weights. Each point
    is spread over the radius with a quartic (biweight) kernel. The raster is in the
    system of the points if that is projected in metres, otherwise in the UTM zone in
    their middle. Cells without a point within the radius are 0.
    """
    ws = Workspace.of(context)
    if radius < cell_size:
        raise ToolError("The radius must be at least as large as the cells")
    grid = grid_for(ws, context, points, cell_size, radius, _CELLS)
    found = read_points(ws, context, points, grid.crs, weight_field)
    if len(found.fids) * (2 * radius / cell_size + 1) ** 2 > 2e10:
        raise ToolError(
            "This would take too long; choose larger cells or a smaller radius"
        )
    if weight_field is not None and found.values.min() < 0:
        raise ToolError("The weights must not be negative")
    rows, columns = grid.positions(found.xs, found.ys)
    density = np.zeros((grid.height, grid.width))
    add_kernels(
        density,
        rows,
        columns,
        found.values * 1e6,
        radius,
        cell_size,
        part_of(context, 0.1, 0.9),
    )
    return write_array(
        ws,
        context,
        grid,
        Layout("float32"),
        density,
        f"{points.name or 'Points'} density",
    )


@tools.tool(
    "line_density",
    "Line density",
    inputs=[Port("lines", "vector", help="Lines to measure")],
    outputs=[RESULT],
    params=[
        Param(
            "radius",
            "number",
            500,
            minimum=1e-6,
            help="Size of the circle around each cell in which lines count, in metres",
        ),
        CELL_SIZE,
    ],
)
def line_density(
    context: RunContext, lines: Vector, radius: float, cell_size: float
) -> Raster:
    """Calculate the length of lines per area, for example the density of roads.

    The values are kilometres of line per square kilometre, in a circle around each
    cell. The lines are added up per cell first, so results are exact to about one
    cell at the edge of the circle: use cells much smaller than the radius. The raster
    is in the system of the lines if that is projected in metres, otherwise in the UTM
    zone in their middle.
    """
    ws = Workspace.of(context)
    reach = int(radius / cell_size)
    if reach < 2:
        raise ToolError("The radius must be at least twice as large as the cells")
    if reach > 1000:
        raise ToolError("The radius must be at most 1000 cells; choose larger cells")
    grid = grid_for(ws, context, lines, cell_size, radius, _CELLS)
    length = np.zeros(grid.cells)
    step = cell_size / 2
    query = sql.SQL(
        "SELECT floor(({north} - ST_Y(m)) / {size})::integer AS r,"
        " floor((ST_X(m) - {west}) / {size})::integer AS c, sum(d) FROM (SELECT"
        " ST_LineInterpolatePoint(g, 0.5) AS m, ST_Length(g) AS d FROM (SELECT"
        " (ST_DumpSegments(ST_Segmentize(ST_Force2D(ST_Transform(t.geom, {srid})),"
        " {step}))).geom AS g FROM {rows} AS t WHERE ST_Dimension(t.geom) = 1) AS a"
        " WHERE ST_Length(g) > 0) AS b GROUP BY 1, 2"
    ).format(
        north=sql.Literal(grid.bounds[3]),
        west=sql.Literal(grid.bounds[0]),
        size=sql.Literal(cell_size),
        srid=sql.Literal(grid.crs.to_epsg()),
        step=sql.Literal(step),
        rows=ws.relation(lines),
    )
    with ws.connection() as conn:
        found = conn.execute(query, {}).fetchall()
    if not found:
        raise ToolError(f"{lines.name or 'The layer'} has no lines")
    context.progress(0.4)
    row = np.array([r[0] for r in found]).clip(0, grid.height - 1)
    column = np.array([r[1] for r in found]).clip(0, grid.width - 1)
    np.add.at(length, row * grid.width + column, np.array([r[2] for r in found], float))
    halves = footprint(reach, "circle")
    area = sum(2 * half + 1 for half in halves) * cell_size**2
    total: Cells = window_sum(length.reshape(grid.height, grid.width), halves)
    # Metres per square metre, times 1000, is kilometres per square kilometre.
    return write_array(
        ws,
        context,
        grid,
        Layout("float32"),
        np.maximum(total, 0) / area * 1000,
        f"{lines.name or 'Lines'} density",
    )
