"""Interpolation and density: how dense points are, and the range of animals."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _relations as r
from mapviewer.library._raster import (
    Grid,
    Layout,
    layer_crs,
    open_raster,
    part_of,
    read_points,
    store_shapes,
    write_array,
)
from mapviewer.library._raster_math import Cells
from mapviewer.library._shapes import in_system, number_list, transformed
from mapviewer.library.interpolation import CELL_SIZE, RESULT, kernel_density_heatmap
from mapviewer.library.raster_management import grid_for
from mapviewer.library.terrain import contour_bands, contours
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

VECTOR = Port("result", "vector")
POINTS = Port("points", "vector", help="Points to count")
WEIGHT = Param(
    "weight_field",
    "field",
    None,
    help="Number field of the points: how much each one counts",
)
_CELLS = 25_000_000
_BLOCK = 2000
"""Points that are added up at once."""


def _weights(found: Cells) -> None:
    if found.min() < 0:
        raise ToolError("The weights must not be negative")
    if not found.sum() > 0:
        raise ToolError("All weights are 0")


@tools.tool(
    "point_density",
    "Point density",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param(
            "radius",
            "number",
            500,
            minimum=1e-6,
            help="Size of the window around each cell: radius of the circle, or half of"
            " the side of the square, in metres",
        ),
        Param(
            "window",
            "choice",
            "circle",
            choices=("circle", "square"),
            help="Shape of the window",
        ),
        CELL_SIZE,
        WEIGHT,
    ],
)
def point_density(
    context: RunContext,
    points: Vector,
    radius: float,
    window: str,
    cell_size: float,
    weight_field: str | None,
) -> Raster:
    """Count the points in a window around each cell, per square kilometre.

    All points in the window count the same, so the surface has steps; "Kernel density
    (heatmap)" makes a smooth one. With a weight field, the weights are added instead.
    The raster is in the system of the points if that is projected in metres, otherwise
    in the UTM zone in their middle. Cells without a point in the window are 0.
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
    _weights(found.values)
    rows, columns = grid.positions(found.xs, found.ys)
    # Positions of cell centres are whole numbers from here on.
    total = _count(
        context,
        np.zeros((grid.height, grid.width)),
        rows - 0.5,
        columns - 0.5,
        found.values,
        radius / cell_size,
        window == "circle",
    )
    area = math.pi * radius**2 if window == "circle" else (2 * radius) ** 2
    return write_array(
        ws,
        context,
        grid,
        Layout("float32"),
        total / area * 1e6,
        f"{r.label(points, 'Points')} density",
    )


def _count(
    context: RunContext,
    total: Cells,
    rows: Cells,
    columns: Cells,
    weights: Cells,
    reach: float,
    circle: bool,
) -> Cells:
    """Add the weight of each point to all cells whose window holds it."""
    tick = part_of(context, 0.1, 0.9)
    height, width = total.shape
    for number, (row, column, weight) in enumerate(
        zip(rows.tolist(), columns.tolist(), weights.tolist(), strict=True)
    ):
        if number % 1000 == 0:
            tick(number / len(rows))
        # Rounding must not decide about cells exactly on the edge.
        tiny = 1e-9
        top = max(0, math.ceil(row - reach - tiny))
        bottom = min(height, math.floor(row + reach + tiny) + 1)
        left = max(0, math.ceil(column - reach - tiny))
        right = min(width, math.floor(column + reach + tiny) + 1)
        if top >= bottom or left >= right:
            continue
        if not circle:
            total[top:bottom, left:right] += weight
            continue
        down = np.arange(top, bottom) - row
        across = np.arange(left, right) - column
        inside = (down * down)[:, None] + across * across <= (reach + tiny) ** 2
        total[top:bottom, left:right] += weight * inside
    return total


def _metric_crs(context: RunContext, points: Vector) -> CRS:
    srid = Workspace.of(context).metric_srid(points)
    if srid != points.srid:
        context.log(f"Measuring in EPSG:{srid}")
    return layer_crs(dataclasses.replace(points, srid=srid))


def _grid_around(crs: CRS, places: Cells, cell_size: float, margin: Any) -> Grid:
    """Return a grid that covers places, with a margin to the east and north."""
    low = np.floor((places.min(axis=0) - margin) / cell_size)
    high = np.ceil((places.max(axis=0) + margin) / cell_size)
    width, height = np.maximum(high - low, 1)
    if not width * height <= _CELLS:
        raise ToolError(
            f"{width * height:,.0f} cells are too many for this tool; it can handle"
            f" {_CELLS:,}. Choose larger cells"
        )
    west, north = float(low[0] * cell_size), float(high[1] * cell_size)
    return Grid(
        crs,
        Affine(cell_size, 0, west, 0, -cell_size, north),
        int(width),
        int(height),
    )


@tools.tool(
    "kernel_density_estimate",
    "Kernel density estimate",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param(
            "factor",
            "number",
            1,
            minimum=0.01,
            maximum=100,
            help="Multiply the width by this: below 1 shows more details, above 1 is"
            " smoother",
        ),
        CELL_SIZE,
        WEIGHT,
    ],
)
def kernel_density_estimate(
    context: RunContext,
    points: Vector,
    factor: float,
    cell_size: float,
    weight_field: str | None,
) -> Raster:
    """Show where points are dense, with a width that follows from the points.

    Each point is spread as a bell curve with the shape of the whole cloud of points:
    wider in the direction in which the points spread more. Its size follows from the
    number of points (Scott's rule, which in two dimensions is the same as Silverman's);
    the log shows the width in metres. The rule suits a single cloud: if there are
    several, a factor of 0.5 or less is better. The values are points per square
    kilometre, or the sum of the weights. The raster is in the system of the points if
    that is projected in metres, otherwise in the UTM zone in their middle.
    """
    ws = Workspace.of(context)
    crs = _metric_crs(context, points)
    found = read_points(ws, context, points, crs, weight_field)
    _weights(found.values)
    places = np.column_stack([found.xs, found.ys])
    share = found.values / found.values.sum()
    middle = share @ places
    away = places - middle
    # Points with different weights count like fewer points with the same weight.
    alike = float((share**2).sum())
    spread = (away * share[:, None]).T @ away
    sizes = np.linalg.eigvalsh(spread)
    if not sizes[0] > 1e-12 * sizes[1]:
        raise ToolError("At least 3 points that are not on one line are needed")
    kernel = spread / (1 - alike) * (factor * alike ** (1 / 6)) ** 2
    widths = np.sqrt(np.diag(kernel))
    context.log(
        f"Width of the bell curve: {widths[0]:.4g} m to the east and"
        f" {widths[1]:.4g} m to the north"
    )
    grid = _grid_around(crs, places, cell_size, 3 * widths)
    if grid.cells * len(places) > 5e9:
        raise ToolError("This would take too long; choose larger cells")
    a, b, c = (np.linalg.inv(kernel)[[0, 0, 1], [0, 1, 1]] / 2).tolist()
    xs, _ = grid.centres(np.zeros(grid.width), np.arange(grid.width))
    _, ys = grid.centres(np.arange(grid.height), np.zeros(grid.height))
    density = np.zeros((grid.height, grid.width))
    tick = part_of(context, 0.1, 0.9)
    for low in range(0, len(places), _BLOCK):
        block, weights = places[low : low + _BLOCK], found.values[low : low + _BLOCK]
        across = xs[:, None] - block[:, 0]
        first = a * across**2
        for row, y in enumerate(ys.tolist()):
            if row % 50 == 0:
                tick((low + len(block) * row / grid.height) / len(places))
            down = y - block[:, 1]
            density[row] += (
                np.exp(-(first + (2 * b * down) * across + c * down**2)) @ weights
            )
    density *= 1e6 / (2 * math.pi * math.sqrt(np.linalg.det(kernel)))
    return write_array(
        ws,
        context,
        grid,
        Layout("float32"),
        density,
        f"{r.label(points, 'Points')} density estimate",
    )


@tools.tool(
    "density_contours",
    "Density contours",
    inputs=[POINTS],
    outputs=[VECTOR],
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
            "levels",
            "integer",
            5,
            minimum=1,
            maximum=100,
            help="Number of different densities to draw lines for",
        ),
        WEIGHT,
    ],
)
def density_contours(
    context: RunContext,
    points: Vector,
    radius: float,
    cell_size: float,
    levels: int,
    weight_field: str | None,
) -> Vector:
    """Draw lines of equal density around the areas where points are dense.

    The density is that of "Kernel density (heatmap)". The lines divide the way from 0
    to the highest density evenly: with 4 levels, they are at 20, 40, 60 and 80 % of
    it. The field "density" has the points per square kilometre, or the sum of the
    weights.
    """
    surface = kernel_density_heatmap.function(
        context, points, radius, cell_size, weight_field
    )
    with open_raster(surface) as reader:
        highest = reader.totals(1, context).maximum
    if not highest > 0:
        raise ToolError("The density is 0 everywhere")
    # Rounding could give one more line, at the top itself.
    ends = (0, highest * (1 - 1e-6))
    interval = highest / (levels + 1)
    lines = contours(context, surface, 1, interval, 0, "density", between=ends)
    return in_system(Workspace.of(context), lines, points.srid)


# --- home ranges

ANIMAL = Param(
    "group_field",
    "field",
    None,
    help="Field with the name of the animal: one range for each. Empty: one for all",
)


@tools.tool(
    "home_range_convex_polygon",
    "Home range (convex polygon)",
    inputs=[Port("points", "vector", help="Places where animals were seen")],
    outputs=[VECTOR],
    params=[
        ANIMAL,
        Param(
            "share",
            "number",
            95,
            minimum=1,
            maximum=100,
            help="Per cent of the points to use: those nearest to the middle",
        ),
    ],
)
def home_range_convex_polygon(
    context: RunContext, points: Vector, group_field: str | None, share: float
) -> Vector:
    """Draw the smallest polygon without bays around most places of an animal.

    The points farthest from the middle, the average of all places, are left out first,
    because single trips would make the range much too large. The result has the number
    of points of each animal, how many were used, and the area in square metres.
    Animals with fewer than three used points, or all on one line, have no range.
    """
    ws = Workspace.of(context)
    r.require(points, r.POINTS, what="The points")
    srid = ws.metric_srid(points)
    if srid != points.srid:
        context.log(f"Measuring in EPSG:{srid}")
    key: sql.Composable = sql.SQL("NULL::text")
    if group_field is not None:
        column = ws.column(points, group_field)
        key = r.comparable(column, identifier("t", group_field))
    query = sql.SQL(
        "SELECT p.k, p.total::integer AS total, count(*)::integer AS used,"
        " ST_ConvexHull(ST_Collect(p.g)) AS hull FROM (SELECT m.*,"
        " row_number() OVER (PARTITION BY k ORDER BY d, fid, path) AS place FROM"
        " (SELECT a.*, count(*) OVER w AS total,"
        " (ST_X(g) - avg(ST_X(g)) OVER w) ^ 2 + (ST_Y(g) - avg(ST_Y(g)) OVER w) ^ 2"
        " AS d FROM (SELECT t.fid, d.path, {key} AS k, ST_Force2D(d.geom) AS g"
        " FROM {rows} AS t CROSS JOIN LATERAL ST_Dump({shape}) AS d"
        " WHERE ST_GeometryType(d.geom) = 'ST_Point' AND NOT ST_IsEmpty(d.geom)) AS a"
        " WINDOW w AS (PARTITION BY k)) AS m) AS p"
        " WHERE p.place <= ceil(p.total * {share} / 100.0 - 1e-9)"
        " GROUP BY p.k, p.total ORDER BY p.k"
    ).format(
        key=key,
        rows=ws.relation(points),
        shape=transformed(sql.SQL("t.geom"), points.srid, srid),
        share=sql.Literal(share),
    )
    names = [] if group_field is None else [group_field]
    fields = r.new_names(["points", "used", "area"], names)
    [(missing, groups)] = r.fetch(
        ws,
        sql.SQL(
            "SELECT count(*) FILTER (WHERE ST_Dimension(h.hull) < 2), count(*)"
            " FROM ({}) AS h"
        ).format(query),
    )
    if missing == groups:
        raise ToolError("At least three points that are not on one line are needed")
    if missing:
        context.log(f"{missing} animals have too few points", "warning")
    own: sql.Composable = sql.SQL("")
    if group_field is not None:
        own = sql.SQL(", h.k AS {}").format(identifier(group_field))
    return ws.create_vector(
        sql.SQL(
            "SELECT {} AS geom {}, h.total AS {}, h.used AS {}, ST_Area(h.hull) AS {}"
            " FROM ({}) AS h WHERE ST_Dimension(h.hull) = 2"
        ).format(
            transformed(sql.SQL("h.hull"), srid, points.srid),
            own,
            *map(identifier, fields),
            query,
        ),
        srid=points.srid,
        name=f"{r.label(points, 'Points')} home range",
        context=context,
    )


_GROUPS = 500


@tools.tool(
    "home_range_kernel",
    "Home range (kernel)",
    inputs=[Port("points", "vector", help="Places where animals were seen")],
    outputs=[VECTOR],
    params=[
        ANIMAL,
        Param(
            "shares",
            "text",
            "95, 50",
            help="Per cent of the time that the animal is inside, separated by commas;"
            " often 95 for the range and 50 for its core",
        ),
        Param(
            "width",
            "number",
            None,
            minimum=1e-6,
            help="How far a place spreads (standard deviation), in metres. If empty, it"
            " follows from the number and spread of the points of each animal",
        ),
        CELL_SIZE,
    ],
)
def home_range_kernel(
    context: RunContext,
    points: Vector,
    group_field: str | None,
    shares: str,
    width: float | None,
    cell_size: float,
) -> Vector:
    """Draw the smallest area where an animal spends most of its time.

    Each place where it was seen is spread as a bell curve, and the sum says how likely
    the animal is at each place. The area with the highest values that add up to the
    share is its range; it can have several parts and holes. The automatic width is the
    usual one for home ranges (the reference width); it is too large if an animal has
    several centres. The result has the share, the number of points, the width and the
    area in square metres. Animals whose points are all at one place need a width.
    """
    wanted = sorted(set(number_list("shares", shares)), reverse=True)
    if not 0 < wanted[-1] <= wanted[0] < 100:
        raise ToolError("shares: use numbers above 0 and below 100")
    ws = Workspace.of(context)
    crs = _metric_crs(context, points)
    found = read_points(ws, context, points, crs)
    places = np.column_stack([found.xs, found.ys])
    groups = _groups(ws, points, group_field, found.fids)
    rows: list[tuple[Any, ...]] = []
    skipped = []
    for number, (name, chosen) in enumerate(groups.items()):
        context.progress(0.9 * number / len(groups))
        own = places[chosen]
        size = width
        if size is None:
            # The spread of two directions; one point has none.
            spread = own.var(axis=0, ddof=1).mean() if len(own) > 1 else 0.0
            size = float(np.sqrt(spread)) * len(own) ** (-1 / 6)
        if not size > 0:
            skipped.append("(empty)" if name is None else name)
            continue
        if size < cell_size:
            raise ToolError(
                f"The width of {size:.4g} m is less than a cell; choose smaller cells"
            )
        for share, shape in _ranges(context, crs, own, size, cell_size, wanted):
            rows.append((shape, name, share, len(own), size))
    if skipped:
        context.log(
            f"No range for {', '.join(map(str, skipped[:10]))}: all points are at the"
            " same place",
            "warning",
        )
    if not rows:
        raise ToolError("All points of an animal are at the same place; give a width")
    fields = r.new_names(
        ["share", "points", "width", "area"], [group_field or "animal"]
    )
    layer = store_shapes(
        ws,
        context,
        crs,
        [
            (group_field or "animal", "text"),
            (fields[0], "double precision"),
            (fields[1], "integer"),
            (fields[2], "double precision"),
        ],
        rows,
        name=f"{r.label(points, 'Points')} home range",
        shape="ST_MakeValid({})",
    )
    attributes, _ = ws.attributes(layer, "a", exclude=[] if group_field else ["animal"])
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {} AS geom {}, ST_Area(a.geom) AS {} FROM {} AS a"
        ).format(
            transformed(sql.SQL("a.geom"), layer.srid, points.srid),
            attributes,
            identifier(fields[3]),
            ws.relation(layer),
        ),
        srid=points.srid,
        name=layer.name,
        context=context,
    )


def _groups(
    ws: Workspace, points: Vector, field: str | None, fids: list[int]
) -> dict[str | None, list[int]]:
    """Return the positions of the points of each value of a field, as text."""
    if field is None:
        return {None: list(range(len(fids)))}
    ws.column(points, field)
    names = dict(
        r.fetch(
            ws,
            sql.SQL("SELECT t.fid, {}::text FROM {} AS t").format(
                identifier("t", field), ws.relation(points)
            ),
        )
    )
    groups: dict[str | None, list[int]] = {}
    for position, fid in enumerate(fids):
        groups.setdefault(names[fid], []).append(position)
    if len(groups) > _GROUPS:
        raise ToolError(
            f'"{field}" has {len(groups):,} different values; at most {_GROUPS} are'
            " possible"
        )
    return dict(sorted(groups.items(), key=lambda item: (item[0] is None, item[0])))


def _ranges(
    context: RunContext,
    crs: CRS,
    places: Cells,
    width: float,
    cell_size: float,
    shares: list[float],
) -> list[tuple[float, str]]:
    """Return the area for each share as WKT."""
    grid = _grid_around(crs, places, cell_size, 4 * width)
    xs, _ = grid.centres(np.zeros(grid.width), np.arange(grid.width))
    _, ys = grid.centres(np.arange(grid.height), np.zeros(grid.height))
    density = np.zeros((grid.height, grid.width))
    for low in range(0, len(places), _BLOCK):
        context.check_cancelled()
        block = places[low : low + _BLOCK]
        # A bell curve is the product of one along x and one along y.
        across = np.exp(-(((xs[:, None] - block[:, 0]) / width) ** 2) / 2)
        down = np.exp(-(((ys[:, None] - block[:, 1]) / width) ** 2) / 2)
        density += down @ across.T
    ordered = np.sort(density, axis=None)[::-1]
    inside = np.cumsum(ordered)
    inside /= inside[-1]
    found = []
    quiet = RunContext(resources=context.resources)
    for share in shares:
        level = ordered[min(np.searchsorted(inside, share / 100), len(ordered) - 1)]
        # Values are divided by the level, so the area is where they are above 1.
        surface = write_array(
            Workspace.of(context),
            quiet,
            grid,
            Layout("float64"),
            density / level,
            "range",
        )
        top = float(density.max() / level) + 1
        found += [
            (share, row["WKT"])
            for row in contour_bands(quiet, surface, 1, [0.0, 1.0, top])
            if float(row["lower"]) >= 1 and row["WKT"]
        ]
    return found
