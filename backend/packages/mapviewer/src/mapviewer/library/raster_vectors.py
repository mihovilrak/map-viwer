"""Raster management: squares, centre lines and borders from rasters, and shares."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from psycopg import sql
from rasterio import Affine

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._images import WHOLE, read_mask
from mapviewer.library._raster import (
    BAND,
    Grid,
    Layout,
    burn,
    named,
    open_raster,
    read_shapes,
    store_shapes,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._stacks import BLOCK, RASTER, RESULT, block_size
from mapviewer.library.image_morphology import skeletonize
from mapviewer.library.raster_filters import SKIP_ZERO
from mapviewer.library.raster_landscape import COUNT_BORDER, side_lengths
from mapviewer.library.raster_management import grid_for
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

SHAPES = Port("result", "vector")
MANY = 1_000_000
"""Most features or parts that a raster is turned into."""


# --- squares


@tools.tool(
    "raster_to_pixel_polygons",
    "Raster to pixel polygons",
    inputs=[RASTER],
    outputs=[SHAPES],
)
def raster_to_pixel_polygons(context: RunContext, raster: Raster) -> Vector:
    """Create a square for each cell, with a field for each band.

    Unlike in "Raster to polygons", neighbours with the same value are not combined, so
    each square can be selected and edited on its own. Cells without data in all bands
    are left out. At most one million squares are created; aggregate or clip larger
    rasters first.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        size = block_size(4 * len(reader.bands))
        count = 0
        for window in reader.blocks(size):
            context.check_cancelled()
            count += int(np.count_nonzero(reader.raw(window)[1].any(axis=0)))
        if count > MANY:
            raise ToolError(
                f"This would give {count:,} squares, more than {MANY:,}; aggregate or"
                " clip the raster first"
            )
        if not count:
            raise ToolError("The raster has no cells with data")

        def rows() -> Iterator[tuple[Any, ...]]:
            for window in reader.blocks(size):
                context.progress(0.9 * window[0] / reader.grid.height)
                bands = np.stack([reader.read(b, window) for b in reader.bands])
                row, column = np.nonzero(~np.isnan(bands).all(axis=0))
                values = bands[:, row, column].T.tolist()
                west, north = _corners(reader.grid, row + window[0], column + window[2])
                east, south = _corners(
                    reader.grid, row + window[0] + 1, column + window[2] + 1
                )
                sides = np.stack([west, south, east, north], axis=1).tolist()
                for (w, s, e, n), cell in zip(sides, values, strict=True):
                    ring = [(w, n), (e, n), (e, s), (w, s), (w, n)]
                    yield (
                        {"type": "Polygon", "coordinates": [ring]},
                        *(None if v != v else v for v in cell),
                    )

        names = (
            ["value"]
            if len(reader.bands) == 1
            else [f"value_{n}" for n in range(1, len(reader.bands) + 1)]
        )
        return store_shapes(
            ws,
            context,
            reader.grid.crs,
            [(name, "double precision") for name in names],
            rows(),
            name=named(raster, "squares"),
        )


def _corners(grid: Grid, rows: Cells, columns: Cells) -> tuple[Cells, Cells]:
    """Return the upper left corners of cells."""
    return grid.centres(rows - 0.5, columns - 0.5)


# --- centre lines


def link_cells(lines: Cells) -> Cells:
    """Connect neighbouring cells of thin lines.

    Two cells that touch at a corner are only connected if there is no way around that
    corner, so that no small triangles appear.

    Args:
        lines: Which cells belong to lines.

    Returns:
        Pairs of flat indexes.
    """
    wide = np.pad(lines, 1)
    middle = wide[1:-1, 1:-1]
    index = np.arange(lines.size).reshape(lines.shape)
    east, south = wide[1:-1, 2:], wide[2:, 1:-1]
    west = wide[1:-1, :-2]
    width = lines.shape[1]
    pairs = []
    for found, step in (
        (middle & east, 1),
        (middle & south, width),
        (middle & wide[2:, 2:] & ~east & ~south, width + 1),
        (middle & wide[2:, :-2] & ~west & ~south, width - 1),
    ):
        start = index[found]
        pairs.append(np.stack([start, start + step], axis=1))
    return np.concatenate(pairs)


def trace_lines(links: Cells) -> list[list[int]]:
    """Follow connected cells from each end or crossing to the next one.

    Args:
        links: Pairs of cells, each once.

    Returns:
        The cells of each line; a ring ends with the cell it starts with.
    """
    near: dict[int, list[int]] = {}
    for one, other in links.tolist():
        near.setdefault(one, []).append(other)
        near.setdefault(other, []).append(one)
    result = []
    used: set[tuple[int, int]] = set()

    def follow(start: int, following: int) -> list[int]:
        path = [start, following]
        used.add((start, following))
        used.add((following, start))
        while len(near[path[-1]]) == 2 and path[-1] != start:
            before, here = path[-2:]
            first, second = near[here]
            after = second if first == before else first
            used.add((here, after))
            used.add((after, here))
            path.append(after)
        return path

    for cell in sorted(near):
        if len(near[cell]) != 2:
            result += [
                follow(cell, other)
                for other in sorted(near[cell])
                if (cell, other) not in used
            ]
    for cell in sorted(near):
        # Only rings without any crossing are left.
        other = min(near[cell])
        if (cell, other) not in used:
            result.append(follow(cell, other))
    return result


@tools.tool(
    "raster_to_lines",
    "Raster to lines",
    inputs=[
        Port(
            "raster",
            "raster",
            help="Mask: cells with another value than 0 belong to roads, rivers or"
            " other thin shapes",
        )
    ],
    outputs=[SHAPES],
    params=[
        BAND,
        Param(
            "shortest_branch",
            "number",
            0,
            minimum=0,
            help="Leave out lines with a free end that are shorter than this, in"
            " metres; rough outlines give many of them",
        ),
    ],
)
def raster_to_lines(
    context: RunContext, raster: Raster, band: int, shortest_branch: float
) -> Vector:
    """Draw lines in the middle of thin shapes, for example roads on a scanned map.

    The shapes are thinned to one cell first, as in "Skeletonize". The lines run through
    the middle of cells from each end or crossing to the next one; the field "length" is
    their true length in metres. Single cells give no line. Use a "Simplify" or "Smooth"
    tool for lines without steps.

    At most 25 million cells, and one million cells on lines.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)
        reader.grid.limit(WHOLE)
        grid = reader.grid
    thin = skeletonize.function(context, raster, band, "Zhang-Suen")
    with open_raster(thin) as reader:
        lines, _ = read_mask(reader, 1)
    links = link_cells(lines)
    if len(links) > MANY:
        raise ToolError(
            f"The lines have {len(links):,} cells, more than {MANY:,}; clip the raster"
        )
    context.progress(0.5)
    across, along = side_lengths(grid)
    paths = trace_lines(links)
    lengths = [_length(path, grid, across, along) for path in paths]
    if shortest_branch > 0:
        degree = np.bincount(links.ravel(), minlength=1)
        short = [
            path
            for path, length in zip(paths, lengths, strict=True)
            if length < shortest_branch
            and path[0] != path[-1]
            and min(degree[path[0]], degree[path[-1]]) == 1
        ]
        if short:
            context.log(f"{len(short)} short branches were left out")
            gone = np.concatenate(
                [np.sort(np.stack([path[:-1], path[1:]], axis=1)) for path in short]
            )
            factors = np.array([grid.cells, 1])
            links = links[~np.isin(links @ factors, gone @ factors)]
            # Lines that met at a branch become one.
            paths = trace_lines(links)
            lengths = [_length(path, grid, across, along) for path in paths]
    if not paths:
        raise ToolError("There are no lines; all shapes are single cells or too short")
    context.progress(0.7)

    def rows() -> Iterator[tuple[Any, ...]]:
        for path, length in zip(paths, lengths, strict=True):
            row, column = np.divmod(np.array(path), grid.width)
            keep = np.ones(len(path), bool)
            # Points in the middle of a straight part are not needed.
            keep[1:-1] = (np.diff(row, 2) != 0) | (np.diff(column, 2) != 0)
            xs, ys = grid.centres(row[keep], column[keep])
            points = np.column_stack([xs, ys]).tolist()
            yield {"type": "LineString", "coordinates": points}, length

    return store_shapes(
        ws,
        context,
        grid.crs,
        [("length", "double precision")],
        rows(),
        name=named(raster, "lines"),
    )


def _length(path: Sequence[int], grid: Grid, across: Cells, along: Cells) -> float:
    """Return the metres along the middle of cells."""
    row, column = np.divmod(np.array(path), grid.width)
    down, right = np.diff(row), np.diff(column)
    # The width of a cell is known along its upper and lower side.
    lower = np.maximum(row[:-1], row[1:])
    width = np.where(down == 0, (across[lower] + across[lower + 1]) / 2, across[lower])
    height = (along[row[:-1]] + along[row[1:]]) / 2
    return float(np.hypot(down * height, right * width).sum())


# --- borders


def _runs(first: Cells, second: Cells, border: bool) -> tuple[Cells, ...]:
    """Find straight borders between two rows of neighbours.

    Args:
        first: Classes on one side by line and position along it; 0 is empty.
        second: Classes on the other side.
        border: Whether borders with 0 count.

    Returns:
        The line, start and end of each run, and the lower and higher class.
    """
    low, high = np.minimum(first, second), np.maximum(first, second)
    counts = (low != high) & (border | (low > 0))
    code = np.where(counts, low * (high.max() + 1) + high, 0)
    wide = np.pad(code, ((0, 0), (1, 1)))
    change = wide[:, 1:] != wide[:, :-1]
    line, start = np.nonzero(change[:, :-1] & (code != 0))
    _, end = np.nonzero(change[:, 1:] & (code != 0))
    return line, start, end + 1, low[line, start], high[line, start]


@tools.tool(
    "raster_boundary_lines",
    "Raster boundary lines",
    inputs=[Port("raster", "raster", help="Raster with classes")],
    outputs=[SHAPES],
    params=[
        BAND,
        COUNT_BORDER,
        dataclasses.replace(
            SKIP_ZERO, default=False, help="Treat cells with the value 0 as empty"
        ),
    ],
)
def raster_boundary_lines(
    context: RunContext, raster: Raster, band: int, count_border: bool, skip_zero: bool
) -> Vector:
    """Draw lines between classes, along the sides of the cells.

    Unlike the outlines of "Raster to polygons", each border is there only once. The
    fields "value_1" and "value_2" are the lower and the higher class; value_1 is empty
    at the edge of the raster and next to empty cells. The lines end where three or more
    classes meet.

    At most 25 million cells and one million straight parts: classify decimal numbers
    first.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)
        reader.grid.limit(WHOLE)
        grid = reader.grid
        values = reader.read_all(band)
    empty = np.isnan(values)
    if skip_zero:
        empty |= values == 0
    if empty.all():
        raise ToolError("The band has no cells with data")
    classes, place = np.unique(values[~empty], return_inverse=True)
    codes = np.zeros(values.shape, np.int64)
    codes[~empty] = place + 1
    del values, empty
    wide = np.pad(codes, 1)
    context.progress(0.3)
    flat = _runs(wide[:-1, 1:-1], wide[1:, 1:-1], count_border)
    upright = _runs(wide[1:-1, :-1].T, wide[1:-1, 1:].T, count_border)
    count = len(flat[0]) + len(upright[0])
    if count > MANY:
        raise ToolError(
            f"The borders have {count:,} straight parts, more than {MANY:,}; classify"
            " the raster or remove small patches first"
        )
    if not count:
        raise ToolError("There are no borders: all cells have the same class")
    known = [None, *classes.tolist()]

    def rows() -> Iterator[tuple[Any, ...]]:
        for runs, turned in ((flat, False), (upright, True)):
            line, start, end, low, high = runs
            ends = [(line, start), (line, end)]
            if turned:
                ends = [(start, line), (end, line)]
            (x1, y1), (x2, y2) = (_corners(grid, r, c) for r, c in ends)
            points = np.stack([x1, y1, x2, y2], axis=1).tolist()
            for (a, b, c, d), one, two in zip(
                points, low.tolist(), high.tolist(), strict=True
            ):
                yield (
                    {"type": "LineString", "coordinates": [(a, b), (c, d)]},
                    known[one],
                    known[two],
                )

    parts = store_shapes(
        ws,
        context,
        grid.crs,
        [("value_1", "double precision"), ("value_2", "double precision")],
        rows(),
        name="parts",
    )
    context.progress(0.7)
    one, two = identifier("t", "value_1"), identifier("t", "value_2")
    return ws.create_vector(
        sql.SQL(
            "SELECT m.geom, s.value_1, s.value_2 FROM (SELECT {one} AS value_1,"
            " {two} AS value_2, ST_LineMerge(ST_Collect(d.geom)) AS geom FROM {parts}"
            " AS t, ST_Dump(t.geom) AS d GROUP BY {one}, {two}) AS s,"
            " ST_Dump(s.geom) AS m ORDER BY s.value_1, s.value_2, m.path"
        ).format(one=one, two=two, parts=ws.relation(parts)),
        {},
        srid=parts.srid,
        name=named(raster, "borders"),
        context=context,
    )


# --- shares


@tools.tool(
    "rasterize_coverage_share",
    "Rasterize coverage share",
    inputs=[Port("polygons", "vector", help="Polygons to draw")],
    outputs=[RESULT],
    params=[
        Param("cell_size", "number", 10, minimum=1e-6, help="Metres"),
        Param(
            "unit",
            "choice",
            "share",
            choices=("share", "percent"),
            help="Share goes from 0 to 1",
        ),
        Param(
            "detail",
            "integer",
            10,
            minimum=2,
            maximum=50,
            help="Each cell is divided into this many parts on each side: 10 gives"
            " results in steps of one percent; higher numbers are slower",
        ),
    ],
)
def rasterize_coverage_share(
    context: RunContext, polygons: Vector, cell_size: float, unit: str, detail: int
) -> Raster:
    """Show how much of each cell is covered by polygons, for example by buildings.

    "Rasterize vector" only says whether the centre of a cell is covered. Here each cell
    gets the covered part of its area; it is 0 where there is no polygon. Where polygons
    overlap, the area counts once.

    The raster is in the system of the layer if that is projected in metres, otherwise
    in the UTM zone in its middle.
    """
    ws = Workspace.of(context)
    grid = grid_for(ws, context, polygons, cell_size, limit=100_000_000)
    shapes = []
    others = 0
    for shape in read_shapes(ws, polygons, grid.crs):
        if shape.geometry["type"] in ("Polygon", "MultiPolygon"):
            shapes.append((shape, 1))
        else:
            others += 1
    if others:
        context.log(f"{others} features are no polygons", "warning")
    if not shapes:
        raise ToolError("The layer has no polygons")
    factor = 100 if unit == "percent" else 1

    def part(window: Window) -> Cells:
        area = grid.part(window)
        dx, dy = area.size
        west, _, _, north = area.bounds
        fine = Grid(
            grid.crs,
            Affine(dx / detail, 0, west, 0, -dy / detail, north),
            area.width * detail,
            area.height * detail,
        )
        drawn = burn(shapes, fine)
        shape = area.height, detail, area.width, detail
        return drawn.reshape(shape).mean(axis=(1, 3)) * factor

    return write(
        ws,
        context,
        grid,
        Layout("float32"),
        part,
        name=f"{polygons.name or 'Polygons'} coverage",
        size=max(1, BLOCK // detail),
    )
