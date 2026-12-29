"""Raster management: tiles, mosaics without seams, borders and canvas."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS
from scipy import ndimage

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _systems as systems
from mapviewer.library._images import WHOLE, components, settle
from mapviewer.library._raster import (
    IN_MEMORY,
    RESAMPLING,
    Grid,
    Layout,
    Reader,
    burn,
    crs_name,
    keep_layout,
    named,
    open_all,
    open_raster,
    read_shapes,
    store_shapes,
    write,
    write_array,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._stacks import RASTER, RESULT, block_size
from mapviewer.library.raster_management import common_grid
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

MANY = Port("result", "raster", many=True)
_MOST_RESULTS = 200
"""Most rasters that a tool returns."""


def _cut(
    context: RunContext,
    reader: Reader,
    window: Window,
    layout: Layout,
    name: str,
    keep: Callable[[Window], Cells] | None = None,
) -> Raster:
    """Copy a part of a raster with all bands, stored in a given way.

    Args:
        context: The run.
        reader: The raster.
        window: The part, which can reach beyond the raster.
        layout: How to store it.
        name: Name of the result.
        keep: Returns which cells of a window of the result are kept.
    """
    top, _, left, _ = window
    height, width = reader.grid.height, reader.grid.width

    def part(area: Window) -> tuple[Cells, Cells]:
        rows = np.clip([area[0] + top, area[1] + top], 0, height).tolist()
        columns = np.clip([area[2] + left, area[3] + left], 0, width).tolist()
        shape = len(reader.bands), area[1] - area[0], area[3] - area[2]
        data = np.zeros(shape, reader.dtype)
        valid = np.zeros(shape, bool)
        if rows[0] < rows[1] and columns[0] < columns[1]:
            place = (
                slice(None),
                slice(rows[0] - top - area[0], rows[1] - top - area[0]),
                slice(columns[0] - left - area[2], columns[1] - left - area[2]),
            )
            data[place], valid[place] = reader.raw((*rows, *columns))
        if keep is not None:
            valid &= keep(area)
        return data, valid

    return write(
        Workspace.of(context),
        context,
        reader.grid.part(window),
        layout,
        part,
        name=name,
        size=block_size(2 * len(reader.bands)),
    )


# --- split


@tools.tool(
    "split_raster_into_tiles",
    "Split raster into tiles",
    inputs=[RASTER],
    outputs=[MANY],
    params=[
        Param(
            "tile_size",
            "integer",
            1024,
            minimum=16,
            help="Cells on each side of a tile",
        ),
        Param(
            "overlap",
            "integer",
            0,
            minimum=0,
            help="Cells that neighbouring tiles share, for example for moving windows",
        ),
        Param(
            "skip_empty",
            "boolean",
            True,
            help="Leave out tiles without any data",
        ),
    ],
)
def split_raster_into_tiles(
    context: RunContext, raster: Raster, tile_size: int, overlap: int, skip_empty: bool
) -> list[Raster]:
    """Cut a raster into squares of the same size.

    The tiles start in the north-west; those on the right and lower edge can be smaller.
    Their names end with the number of the row and column, from 1. Cells do not change,
    and "Merge rasters" puts the tiles together again. At most 200 tiles are created.
    """
    if overlap >= tile_size:
        raise ToolError("The overlap must be smaller than the tiles")
    step = tile_size - overlap
    with open_raster(raster) as reader:
        height, width = reader.grid.height, reader.grid.width

        def starts(length: int) -> list[int]:
            """Return where tiles begin; none that only repeats an overlap."""
            count = max(1, math.ceil((length - overlap) / step))
            return [number * step for number in range(count)]

        rows, columns = starts(height), starts(width)
        if len(rows) * len(columns) > _MOST_RESULTS:
            raise ToolError(
                f"This would give {len(rows) * len(columns):,} tiles, more than"
                f" {_MOST_RESULTS}; choose larger ones"
            )
        layout = keep_layout([reader], context, gaps=False)
        results = []
        empty = 0
        places = itertools.product(enumerate(rows, 1), enumerate(columns, 1))
        for number, ((row, top), (column, left)) in enumerate(places):
            context.progress(number / (len(rows) * len(columns)))
            window = (
                top,
                min(height, top + tile_size),
                left,
                min(width, left + tile_size),
            )
            if skip_empty and reader.has_gaps and not _has_data(reader, window):
                empty += 1
                continue
            name = named(raster, f"{row} {column}")
            results.append(_cut(context.child(name), reader, window, layout, name))
    if empty:
        context.log(f"{empty} tiles without data were left out")
    if not results:
        raise ToolError(f"{raster.name or 'The raster'} has no cells with data")
    return results


def _has_data(reader: Reader, window: Window) -> bool:
    top, bottom, left, right = window
    size = block_size(2 * len(reader.bands))
    return any(
        reader.raw((row, min(bottom, row + size), column, min(right, column + size)))[
            1
        ].any()
        for row in range(top, bottom, size)
        for column in range(left, right, size)
    )


@tools.tool(
    "split_raster_by_polygons",
    "Split raster by polygons",
    inputs=[RASTER, Port("polygons", "vector", help="A raster is made for each")],
    outputs=[MANY],
    params=[
        Param(
            "name_field",
            "field",
            None,
            help="Field with names for the results; empty for the id (fid)",
        ),
        Param(
            "all_touched",
            "boolean",
            False,
            help="Keep all cells that a polygon touches, not only those whose centre is"
            " inside",
        ),
    ],
)
def split_raster_by_polygons(
    context: RunContext,
    raster: Raster,
    polygons: Vector,
    name_field: str | None,
    all_touched: bool,
) -> list[Raster]:
    """Cut out a raster for each polygon, such as one for each municipality.

    Each result is as large as its polygon, and empty outside of it. Images get an alpha
    band, other rasters a nodata value. Polygons without any data are left out. At most
    200 rasters are created.
    """
    ws = Workspace.of(context)
    names = {} if name_field is None else _names(ws, polygons, name_field)
    results: list[Raster] = []
    without = 0
    with open_raster(raster) as reader:
        layout = keep_layout([reader], context, gaps=True)
        for shape in read_shapes(ws, polygons, reader.grid.crs):
            context.check_cancelled()
            if shape.geometry["type"] not in ("Polygon", "MultiPolygon"):
                raise ToolError(f"Feature {shape.fid} is not a polygon")
            window = reader.grid.window_of(shape.bounds)
            if window is None:
                without += 1
                continue
            grid = reader.grid.part(window)
            found = False

            def keep(area: Window, shape: Any = shape, grid: Grid = grid) -> Cells:
                drawn = burn([(shape, 1)], grid.part(area), all_touched=all_touched)
                return drawn == 1

            size = block_size(2 * len(reader.bands))
            for top in range(0, grid.height, size):
                for left in range(0, grid.width, size):
                    area = (
                        top,
                        min(grid.height, top + size),
                        left,
                        min(grid.width, left + size),
                    )
                    inside = keep(area)
                    own = (
                        window[0] + area[0],
                        window[0] + area[1],
                        window[2] + area[2],
                        window[2] + area[3],
                    )
                    found = bool((reader.raw(own)[1] & inside).any())
                    if found:
                        break
                if found:
                    break
            if not found:
                without += 1
                continue
            if len(results) >= _MOST_RESULTS:
                raise ToolError(
                    f"There are more than {_MOST_RESULTS} polygons; select some of them"
                )
            name = names.get(shape.fid) or named(raster, str(shape.fid))
            results.append(
                _cut(context.child(name), reader, window, layout, name, keep)
            )
    if without:
        context.log(f"{without} polygons without data were left out", "warning")
    if not results:
        raise ToolError("The raster has no data in any polygon")
    return results


def _names(ws: Workspace, layer: Vector, field: str) -> dict[int, str]:
    ws.column(layer, field)
    with ws.connection() as conn:
        rows = conn.execute(
            sql.SQL("SELECT t.fid, {}::text FROM {} AS t").format(
                identifier("t", field), ws.relation(layer)
            ),
            {},
        ).fetchall()
    return {fid: text.strip() for fid, text in rows if text and text.strip()}


# --- index


def _outline(grid: Grid, crs: CRS) -> dict[str, Any]:
    """Return the box around a raster as a polygon in another system.

    Its sides get more points, because they are bent in the other system.
    """
    west, south, east, north = grid.bounds
    corners = [(west, south), (west, north), (east, north), (east, south)]
    steps = 1 if crs == grid.crs else 20
    ring = []
    for (x, y), (to_x, to_y) in itertools.pairwise([*corners, corners[0]]):
        ring += [
            (x + (to_x - x) * n / steps, y + (to_y - y) * n / steps)
            for n in range(steps)
        ]
    if crs != grid.crs:
        old, new = (
            systems.read_system(c.to_epsg() or c.to_wkt()) for c in (grid.crs, crs)
        )
        xs, ys = systems.move(old, new, *np.array(ring, float).T)
        ring = list(zip(xs.tolist(), ys.tolist(), strict=True))
    if not np.isfinite(np.array(ring)).all():
        raise ToolError(
            f"A raster is outside of the area of {crs_name(crs)}, the system of the"
            " first raster"
        )
    return {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}


@tools.tool(
    "raster_tile_index",
    "Raster tile index",
    inputs=[
        Port(
            "rasters",
            "raster",
            many=True,
            help="The first one sets the coordinate system of the result",
        )
    ],
    outputs=[Port("result", "vector")],
)
def raster_tile_index(context: RunContext, rasters: list[Raster]) -> Vector:
    """Create a layer with the outline of each raster, to see which one covers what.

    There is a rectangle for each raster, with its name, number in the list, columns,
    rows, bands, cell size in its own units, type of numbers and coordinate system.
    Empty cells on the edges are included.
    """
    ws = Workspace.of(context)
    rows: list[tuple[Any, ...]] = []
    crs: CRS | None = None
    for number, raster in enumerate(rasters, 1):
        context.progress(number / len(rasters))
        with open_raster(raster) as reader:
            grid = reader.grid
            crs = crs or grid.crs
            rows.append(
                (
                    _outline(grid, crs),
                    number,
                    raster.name,
                    grid.width,
                    grid.height,
                    len(reader.bands),
                    *grid.size,
                    reader.dtype,
                    crs_name(grid.crs),
                )
            )
    if crs is None:
        raise ToolError("At least one raster is needed")
    return store_shapes(
        ws,
        context,
        crs,
        [
            ("number", "integer"),
            ("name", "text"),
            ("columns", "integer"),
            ("rows", "integer"),
            ("bands", "integer"),
            ("cell_width", "double precision"),
            ("cell_height", "double precision"),
            ("type", "text"),
            ("system", "text"),
        ],
        rows,
        name="Raster index",
    )


# --- mosaic


@tools.tool(
    "seamless_mosaic",
    "Seamless mosaic",
    inputs=[
        Port(
            "rasters",
            "raster",
            many=True,
            help="Two or more overlapping rasters; the first one sets the cells",
        )
    ],
    outputs=[RESULT],
    params=[
        Param(
            "blend",
            "integer",
            None,
            minimum=1,
            help="Width of the transition in cells, from the edge of a raster; empty"
            " for all of the overlap",
        ),
        Param(
            "match_brightness",
            "boolean",
            False,
            help="First make each raster brighter or darker, so that its mean in the"
            " overlap with those before it is the same",
        ),
        RESAMPLING,
    ],
)
def seamless_mosaic(
    context: RunContext,
    rasters: list[Raster],
    blend: int | None,
    match_brightness: bool,
    resampling: str,
) -> Raster:
    """Combine overlapping rasters so that no edges are visible.

    Where rasters overlap, their values are mixed. Each counts less towards its own
    edge, so that one changes smoothly into the other. Cells that only one raster covers
    keep their value. All rasters need the same number of bands.

    Not for classes: use "Merge rasters" for them. At most 25 million cells, of all
    bands together.
    """
    ws = Workspace.of(context)
    if len(rasters) < 2:
        raise ToolError("At least two rasters are needed")
    grid = common_grid(rasters)
    with open_all(rasters, context, resampling, grid) as readers:
        bands = len(readers[0].bands)
        grid.limit(WHOLE // bands)
        for reader in readers:
            if reader.colormap:
                raise ToolError(
                    f'{reader.name} holds classes; use "Merge rasters" instead'
                )
            if len(reader.bands) != bands:
                raise ToolError(
                    "The rasters have different numbers of bands:"
                    f" {readers[0].name} {bands}, {reader.name} {len(reader.bands)}"
                )
        shape = grid.height, grid.width
        total = np.zeros((bands, *shape))
        weights = np.zeros(shape)
        for number, reader in enumerate(readers):
            context.progress(0.9 * number / len(readers))
            values = np.stack([reader.read_all(band) for band in reader.bands]).astype(
                np.float64
            )
            valid = ~np.isnan(values).any(axis=0)
            if not valid.any():
                context.log(f"{reader.name} has no cells with data", "warning")
                continue
            if match_brightness and number:
                both = valid & (weights > 0)
                if both.any():
                    before = (total[:, both] / weights[both]).mean(axis=1)
                    change = before - values[:, both].mean(axis=1)
                    values += change[:, None, None]
                    text = ", ".join(f"{step:+.4g}" for step in change)
                    context.log(f"{reader.name}: {text}")
                else:
                    context.log(f"{reader.name} has no overlap with the ones before")
            # Cells outside of the mosaic are no edge of the raster.
            weight = ndimage.distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
            if blend is not None:
                weight = np.minimum(weight, blend)
            total += np.where(valid, values, 0) * weight
            weights += weight
        valid = weights > 0
        if not valid.any():
            raise ToolError("The rasters have no cells with data")
        with np.errstate(invalid="ignore"):
            result = np.where(valid, total / np.where(valid, weights, 1), np.nan)
        if any(reader.scaled for reader in readers):
            layout = Layout(
                str(np.result_type(*(r.float_type for r in readers))),
                descriptions=readers[0].descriptions,
            )
        else:
            layout = keep_layout(readers, context, gaps=True)
        return write_array(
            ws, context, grid, layout, settle(result, layout), "Seamless mosaic"
        )


# --- edges


@tools.tool(
    "clean_near_black_collar",
    "Clean near-black collar",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "colour",
            "choice",
            "black",
            choices=("black", "white"),
            help="Colour of the border",
        ),
        Param(
            "tolerance",
            "number",
            15,
            minimum=0,
            help="How far each band may be from pure black or white",
        ),
    ],
)
def clean_near_black_collar(
    context: RunContext, raster: Raster, colour: str, tolerance: float
) -> Raster:
    """Empty the dark or white border around a scanned map or an aerial image.

    Cells are removed if they are nearly black or white in all bands and connected to
    the edge of the raster by such cells, also at corners. Dark areas inside of the
    image stay. Images get an alpha band. White means the highest number that 8 or 16
    bit can hold.

    At most 50 million cells.
    """
    with open_raster(raster) as reader:
        reader.grid.limit(IN_MEMORY)
        if colour == "white" and (
            reader.dtype not in ("uint8", "uint16") or reader.scaled
        ):
            raise ToolError("White needs an image with 8 or 16 bit per band")
        target = np.iinfo(reader.dtype).max if colour == "white" else 0
        plain = np.zeros((reader.grid.height, reader.grid.width), bool)
        size = block_size(2 * len(reader.bands))
        for window in reader.blocks(size):
            context.progress(0.4 * window[0] / reader.grid.height)
            data, valid = reader.raw(window)
            near = np.abs(data.astype(np.float64) - target) <= tolerance
            # Empty cells do not stop the search for the border.
            plain[window[0] : window[1], window[2] : window[3]] = (near | ~valid).all(
                axis=0
            )
        # One line of cells around the raster connects all parts of the border.
        labels, _ = components(np.pad(plain, 1, constant_values=True), True)
        collar = labels[1:-1, 1:-1] == labels[0, 0]
        context.progress(0.6)
        if collar.all():
            raise ToolError(
                "Nothing would be left; choose a smaller tolerance or another colour"
            )
        context.log(f"{np.count_nonzero(collar):,} cells are empty at the border now")
        layout = keep_layout([reader], context, gaps=True)
        return _cut(
            context,
            reader,
            reader.grid.window,
            layout,
            named(raster, "without border"),
            lambda area: ~collar[area[0] : area[1], area[2] : area[3]],
        )


def _side(name: str) -> Param:
    return Param(
        name,
        "integer",
        0,
        minimum=-1_000_000,
        maximum=1_000_000,
        help=f"Cells to add on the {name} side; negative numbers cut cells off",
    )


@tools.tool(
    "expand_raster_canvas",
    "Expand raster canvas",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        _side("north"),
        _side("south"),
        _side("west"),
        _side("east"),
        Param(
            "fill",
            "number",
            None,
            help="Value of the new cells; empty for no data",
        ),
    ],
)
def expand_raster_canvas(
    context: RunContext,
    raster: Raster,
    north: int,
    south: int,
    west: int,
    east: int,
    fill: float | None,
) -> Raster:
    """Add rows and columns around a raster.

    The cells of the raster do not change or move. The new ones are empty or get a
    value. Images get an alpha band for empty cells, other rasters a nodata value.
    """
    if not any((north, south, west, east)):
        raise ToolError("Enter how many cells to add on at least one side")
    with open_raster(raster) as reader:
        grid = reader.grid
        window = -north, grid.height + south, -west, grid.width + east
        height, width = window[1] - window[0], window[3] - window[2]
        if height < 1 or width < 1:
            raise ToolError("Nothing of the raster would be left")
        if height * width > 4_000_000_000:
            raise ToolError("The result would be too large")
        gaps = fill is None and max(north, south, west, east) > 0
        if fill is None:
            layout = keep_layout([reader], context, gaps=gaps)
            return _cut(context, reader, window, layout, named(raster, "canvas"))
        if reader.scaled:
            raise ToolError(
                f"{reader.name} stores scaled values; convert it with"
                ' "Change data type" first'
            )
        layout = keep_layout([reader], context, gaps=False, values=[fill])

        def part(area: Window) -> tuple[Cells, Cells]:
            rows = np.arange(area[0], area[1]) - north
            columns = np.arange(area[2], area[3]) - west
            inside_rows = (rows >= 0) & (rows < grid.height)
            inside_columns = (columns >= 0) & (columns < grid.width)
            shape = len(reader.bands), len(rows), len(columns)
            dtype = np.result_type(reader.dtype, layout.dtype)
            data = np.full(shape, fill, np.float64).astype(dtype)
            valid = np.ones(shape, bool)
            if inside_rows.any() and inside_columns.any():
                own = rows[inside_rows], columns[inside_columns]
                place = np.ix_(range(shape[0]), inside_rows, inside_columns)
                data[place], valid[place] = reader.raw(
                    (
                        int(own[0][0]),
                        int(own[0][-1]) + 1,
                        int(own[1][0]),
                        int(own[1][-1]) + 1,
                    )
                )
            return data, valid

        dx, dy = grid.size
        x, _, _, y = grid.bounds
        return write(
            Workspace.of(context),
            context,
            Grid(
                grid.crs,
                Affine(dx, 0, x - west * dx, 0, -dy, y + north * dy),
                width,
                height,
            ),
            layout,
            part,
            name=named(raster, "canvas"),
            size=block_size(2 * len(reader.bands)),
        )
