"""Raster management: cut, combine, resample, bands, cell values and nodata."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import rasterio.features
import rasterio.fill
import rasterio.warp
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.errors import RasterioError

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    IN_MEMORY,
    NAN,
    RESAMPLING,
    Grid,
    Layout,
    Reader,
    Shape,
    burn,
    keep_layout,
    layer_crs,
    metres_per_unit,
    named,
    open_all,
    open_raster,
    read_shapes,
    store_shapes,
    turn_of,
    write,
    write_array,
)
from mapviewer.library._raster import (
    overlap as overlaps,
)
from mapviewer.library._raster_math import (
    Cells,
    Window,
    aggregate,
    fits,
    parse_numbers,
    split_list,
    to_type,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTER = Port("raster", "raster", help="Raster to process")
RASTERS = Port("rasters", "raster", many=True, help="Two or more rasters")
RESULT = Port("result", "raster")
SHAPES = Port("result", "vector")

TYPES = {
    "whole numbers, 8 bit (0 to 255)": "uint8",
    "whole numbers, 16 bit (0 to 65535)": "uint16",
    "whole numbers, 16 bit with sign": "int16",
    "whole numbers, 32 bit": "int32",
    "decimal numbers, 32 bit": "float32",
    "decimal numbers, 64 bit": "float64",
}


def copy_part(
    ws: Workspace,
    context: RunContext,
    reader: Reader,
    window: Window,
    name: str,
    *,
    gaps: bool = False,
    keep: Callable[[Window], Cells] | None = None,
) -> Raster:
    """Copy a part of a raster, with all bands.

    Args:
        ws: Where to store it.
        context: For the log.
        reader: The raster.
        window: Part to copy.
        name: Name of the result.
        gaps: Whether cells are emptied.
        keep: Returns which cells of a window of the result are kept.
    """
    grid = reader.grid.part(window)

    def part(area: Window) -> tuple[Cells, Cells]:
        data, valid = reader.raw(
            (
                window[0] + area[0],
                window[0] + area[1],
                window[2] + area[2],
                window[2] + area[3],
            )
        )
        if keep is not None:
            valid = valid & keep(area)
        return data, valid

    return write(
        ws, context, grid, keep_layout([reader], context, gaps=gaps), part, name=name
    )


# --- clip, merge and tile


@tools.tool(
    "clip_raster_by_extent",
    "Clip raster by extent",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "extent",
            "extent",
            help="West, south, east and north in the system of the map (EPSG:3857)",
        )
    ],
)
def clip_raster_by_extent(
    context: RunContext, raster: Raster, extent: tuple[float, float, float, float]
) -> Raster:
    """Cut a raster to a rectangle.

    Cells are not changed: all cells that touch the rectangle are kept, so the result
    can be up to one cell larger on each side.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        window = _window_of_extent(reader.grid, extent)
        return copy_part(ws, context, reader, window, named(raster, "clipped"))


def _window_of_extent(grid: Grid, extent: Sequence[float]) -> Window:
    """Return the cells in an extent of the map."""
    web = CRS.from_epsg(3857)
    turn = turn_of(grid.crs)
    if turn is not None:
        # Longitudes are not converted but calculated, as the raster and the map can go
        # beyond 180 degrees.
        width, height = turn_of(web) or 0, 20_037_508.0
        west, south, east, north = extent
        limits = [min(max(y, -height), height) for y in (south, north)]
        if grid.crs != web:
            _, (south, north) = rasterio.warp.transform(web, grid.crs, [0, 0], limits)
        found = grid.window_of((west * turn / width, south, east * turn / width, north))
        if found is None:
            raise ToolError("The extent is outside of the raster")
        return found
    try:
        # Only the shared part: the whole world does not fit into every system.
        own = rasterio.warp.transform_bounds(grid.crs, web, *grid.bounds)
        pick = (max, max, min, min)
        shared = [
            choose(a, b) if math.isfinite(b) else a
            for choose, a, b in zip(pick, extent, own, strict=True)
        ]
        window = None
        if shared[0] < shared[2] and shared[1] < shared[3]:
            window = grid.window_of(
                rasterio.warp.transform_bounds(web, grid.crs, *shared)
            )
    except RasterioError as exc:
        raise ToolError(f"The extent does not fit the raster: {exc}") from exc
    if window is None:
        raise ToolError("The extent is outside of the raster")
    return window


def _bounds(shapes: Sequence[Shape]) -> tuple[float, float, float, float]:
    boxes = np.array([shape.bounds for shape in shapes])
    west, south = boxes[:, :2].min(axis=0).tolist()
    east, north = boxes[:, 2:].max(axis=0).tolist()
    return west, south, east, north


@tools.tool(
    "clip_raster_by_mask_layer",
    "Clip raster by mask layer",
    inputs=[RASTER, Port("mask", "vector", help="Layer with the polygons to keep")],
    outputs=[RESULT],
    params=[
        Param("crop", "boolean", True, help="Cut the result to the extent of the mask"),
        Param(
            "all_touched",
            "boolean",
            False,
            help="Keep all cells that touch the mask, not only those whose centre"
            " is inside",
        ),
        Param("invert", "boolean", False, help="Keep the cells outside of the mask"),
    ],
)
def clip_raster_by_mask_layer(
    context: RunContext,
    raster: Raster,
    mask: Vector,
    crop: bool,
    all_touched: bool,
    invert: bool,
) -> Raster:
    """Cut a raster to polygons; cells outside of them become empty.

    Images get an alpha band, other rasters a nodata value. Whole numbers are stored
    in a larger type if no value is left to mark empty cells.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        shapes = list(read_shapes(ws, mask, reader.grid.crs, grid=reader.grid))
        if not shapes:
            raise ToolError("The mask layer has no features")
        window: Window | None = reader.grid.window
        if not invert:
            inside = reader.grid.window_of(_bounds(shapes))
            if inside is None:
                raise ToolError("The mask is outside of the raster")
            window = inside if crop else window
        assert window is not None  # noqa: S101 - set above
        grid = reader.grid.part(window)

        def keep(area: Window) -> Cells:
            covered = burn(
                [(shape, 1) for shape in shapes],
                grid.part(area),
                all_touched=all_touched,
            )
            return (covered == 1) != invert

        return copy_part(
            ws,
            context,
            reader,
            window,
            named(raster, "clipped"),
            gaps=True,
            keep=keep,
        )


@tools.tool(
    "merge_rasters",
    "Merge rasters",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[
        Param(
            "overlap",
            "choice",
            "first",
            choices=("first", "last", "mean", "minimum", "maximum"),
            help="Which value to use where rasters overlap; first and last follow the"
            " order of the inputs",
        ),
        RESAMPLING,
    ],
)
def merge_rasters(
    context: RunContext, rasters: list[Raster], overlap: str, resampling: str
) -> Raster:
    """Combine several rasters to one that covers all of them.

    The result has the coordinate system and cell size of the first raster. The
    others are resampled if their cells do not match. All need the same number of
    bands.
    """
    ws = Workspace.of(context)
    grid = common_grid(rasters)
    with open_all(rasters, context, resampling, grid) as readers:
        for reader in readers:
            if len(reader.bands) != len(readers[0].bands):
                raise ToolError(
                    "The rasters have different numbers of bands:"
                    f" {readers[0].name} {len(readers[0].bands)},"
                    f" {reader.name} {len(reader.bands)}"
                )
            if reader.scaled:
                raise ToolError(
                    f"{reader.name} stores scaled values; convert it with"
                    ' "Change data type" first'
                )
        ordered = readers[::-1] if overlap == "last" else readers
        layout = keep_layout(readers, context, gaps=True)
        if (
            overlap == "mean"
            and np.dtype(layout.dtype).kind != "f"
            and not layout.alpha
        ):
            # A rounded mean could be the value that marks empty cells.
            kind = np.result_type(*(reader.float_type for reader in readers))
            layout = Layout(str(kind), NAN, False, layout.descriptions)
        boxes = [reader.covers for reader in ordered]

        def part(window: Window) -> tuple[Cells, Cells]:
            near = [
                reader
                for reader, box in zip(ordered, boxes, strict=True)
                if overlaps(box, window)
            ]
            return _merge([reader.raw(window) for reader in near], overlap, window)

        def full(window: Window) -> tuple[Cells, Cells]:
            data, valid = part(window)
            if data.ndim == 3 and data.shape[0] == len(readers[0].bands):
                return data, valid
            shape = (
                len(readers[0].bands),
                window[1] - window[0],
                window[3] - window[2],
            )
            return np.zeros(shape, layout.dtype), np.zeros(shape, bool)

        return write(ws, context, grid, layout, full, name=named(rasters[0], "merged"))


def common_grid(rasters: Sequence[Raster]) -> Grid:
    """Return a grid with the cells of the first raster that covers all of them.

    Raises:
        ToolError: If they are so far apart that nearly all of it would be empty.
    """
    with open_raster(rasters[0]) as first:
        base = first.grid
    dx, dy = base.size
    west, south, east, north = base.bounds
    for raster in rasters[1:]:
        with open_raster(raster) as reader:
            box = reader.grid.bounds
            if reader.grid.crs != base.crs:
                box = rasterio.warp.transform_bounds(reader.grid.crs, base.crs, *box)
        west, south = min(west, box[0]), min(south, box[1])
        east, north = max(east, box[2]), max(north, box[3])
    x, _, _, y = base.bounds
    left = math.floor((west - x) / dx + 1e-6)
    top = math.floor((y - north) / dy + 1e-6)
    right = math.ceil((east - x) / dx - 1e-6)
    bottom = math.ceil((y - south) / dy - 1e-6)
    grid = Grid(
        base.crs,
        Affine(dx, 0, x + left * dx, 0, -dy, y - top * dy),
        right - left,
        bottom - top,
    )
    covered = sum(_cells(raster) for raster in rasters)
    if grid.cells > max(100 * covered, 100_000_000):
        raise ToolError(
            "The rasters are too far apart: nearly all of the result would be empty"
        )
    return grid


def _cells(raster: Raster) -> int:
    with open_raster(raster) as reader:
        return reader.grid.cells


def _merge(
    parts: list[tuple[Cells, Cells]], overlap: str, window: Window
) -> tuple[Cells, Cells]:
    if not parts:
        shape = (window[1] - window[0], window[3] - window[2])
        return np.zeros(shape), np.zeros(shape, bool)
    data, valid = parts[0]
    if overlap in ("first", "last"):
        dtype = np.result_type(*(part[0].dtype for part in parts))
        data = data.astype(dtype)
        for other, found in parts[1:]:
            data = np.where(valid, data, other)
            valid = valid | found
        return data, valid
    if overlap == "mean":
        total = np.where(valid, data, 0).astype(np.float64)
        count = valid.astype(np.int64)
        for other, found in parts[1:]:
            total += np.where(found, other, 0)
            count += found
        return total / np.maximum(count, 1), count > 0
    pick = np.minimum if overlap == "minimum" else np.maximum
    for other, found in parts[1:]:
        both = pick(data, other)
        data = np.where(valid & found, both, np.where(valid, data, other))
        valid = valid | found
    return data, valid


@tools.tool(
    "raster_footprint",
    "Raster footprint",
    inputs=[RASTER],
    outputs=[SHAPES],
)
def raster_footprint(context: RunContext, raster: Raster) -> Vector:
    """Create the outline of all cells with data, as one feature.

    A cell counts if any of its bands has data. Very large rasters are read with
    larger cells, so that the outline is less exact; the log then says so.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        grid = reader.grid
        factor = max(1, math.ceil(math.sqrt(grid.cells / IN_MEMORY)))
        if factor > 1:
            context.log(f"The outline is exact to {factor} cells")
        rows, columns = -(-grid.height // factor), -(-grid.width // factor)
        found = np.zeros((rows, columns), np.uint8)
        size = 2048 // factor * factor or factor
        for window in reader.blocks(size):
            context.progress(0.7 * window[0] / grid.height)
            valid = reader.raw(window)[1].any(axis=0)
            top, left = window[0] // factor, window[2] // factor
            small = np.nan_to_num(
                aggregate(np.where(valid, 1.0, np.nan), factor, "count")
            )
            found[top : top + small.shape[0], left : left + small.shape[1]] = small > 0
        if not found.any():
            raise ToolError(f"{reader.name} has no cells with data")
        dx, dy = grid.size
        west, _, _, north = grid.bounds
        shapes = rasterio.features.shapes(
            found,
            mask=found != 0,
            transform=Affine(dx * factor, 0, west, 0, -dy * factor, north),
        )
        parts = store_shapes(
            ws,
            context,
            grid.crs,
            [],
            ((geometry,) for geometry, _ in shapes),
            name="parts",
        )
    return ws.create_vector(
        sql.SQL(
            "SELECT ST_Union(t.geom) AS geom, %(name)s::text AS name FROM {} AS t"
        ).format(ws.relation(parts)),
        {"name": raster.name},
        srid=parts.srid,
        name=named(raster, "footprint"),
        context=context,
    )


@tools.tool(
    "raster_extent_to_polygon",
    "Raster extent to polygon",
    inputs=[RASTER],
    outputs=[SHAPES],
)
def raster_extent_to_polygon(context: RunContext, raster: Raster) -> Vector:
    """Create a rectangle around a raster, in its coordinate system.

    Empty cells on the edges are included; use "Raster footprint" for the outline of
    the cells with data.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        grid = reader.grid
    west, south, east, north = grid.bounds
    ring = [(west, south), (west, north), (east, north), (east, south), (west, south)]
    return store_shapes(
        ws,
        context,
        grid.crs,
        [
            ("name", "text"),
            ("columns", "integer"),
            ("rows", "integer"),
            ("cell_width", "double precision"),
            ("cell_height", "double precision"),
        ],
        [
            (
                {"type": "Polygon", "coordinates": [ring]},
                raster.name,
                grid.width,
                grid.height,
                *grid.size,
            )
        ],
        name=named(raster, "extent"),
    )


@tools.tool(
    "trim_empty_borders", "Trim empty borders", inputs=[RASTER], outputs=[RESULT]
)
def trim_empty_borders(context: RunContext, raster: Raster) -> Raster:
    """Remove rows and columns on the edges that have no data in any band."""
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        rows = np.zeros(reader.grid.height, bool)
        columns = np.zeros(reader.grid.width, bool)
        for window in reader.blocks():
            context.progress(0.5 * window[0] / reader.grid.height)
            valid = reader.raw(window)[1].any(axis=0)
            rows[window[0] : window[1]] |= valid.any(axis=1)
            columns[window[2] : window[3]] |= valid.any(axis=0)
        if not rows.any():
            raise ToolError(f"{reader.name} has no cells with data")
        used_rows, used_columns = np.flatnonzero(rows), np.flatnonzero(columns)
        part = (
            int(used_rows[0]),
            int(used_rows[-1]) + 1,
            int(used_columns[0]),
            int(used_columns[-1]) + 1,
        )
        context.log(
            f"{reader.grid.height - (part[1] - part[0])} rows and"
            f" {reader.grid.width - (part[3] - part[2])} columns were removed"
        )
        return copy_part(ws, context, reader, part, named(raster, "trimmed"))


@tools.tool(
    "align_rasters",
    "Align rasters",
    inputs=[Port("rasters", "raster", many=True, help="The first one sets the grid")],
    outputs=[Port("result", "raster", many=True)],
    params=[RESAMPLING],
)
def align_rasters(
    context: RunContext, rasters: list[Raster], resampling: str
) -> list[Raster]:
    """Give rasters the coordinate system, cells and extent of the first one.

    Cells outside of a raster are empty in its result. The first raster is copied.
    """
    ws = Workspace.of(context)
    results = []
    with open_all(rasters, context, resampling) as readers:
        for number, reader in enumerate(readers):
            context.progress(number / len(readers))
            part = context.child(reader.name)
            results.append(
                copy_part(
                    ws,
                    part,
                    reader,
                    reader.grid.window,
                    named(rasters[number], "aligned"),
                    gaps=number > 0 and reader.nodata is None,
                )
            )
    return results


# --- resolution and grid


@tools.tool(
    "resample_raster",
    "Resample raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param("cell_size", "number", minimum=1e-6, help="New cell size in metres"),
        Param(
            "method",
            "choice",
            "bilinear",
            choices=(
                "nearest",
                "bilinear",
                "cubic",
                "cubic_spline",
                "lanczos",
                "average",
                "mode",
            ),
            help="Use nearest or mode for classes, average for much larger cells",
        ),
    ],
)
def resample_raster(
    context: RunContext, raster: Raster, cell_size: float, method: str
) -> Raster:
    """Change the cell size; the coordinate system stays the same.

    The size is in true metres in the middle of the raster, also for rasters in degrees
    or Web Mercator. Rasters with a colour table are always read with the nearest
    cell, unless the method is mode.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        old = reader.grid
        paletted = reader.colormap is not None
    if paletted and method not in ("nearest", "mode"):
        context.log("The raster holds classes, so the nearest cell is used", "warning")
        method = "nearest"
    east, north = metres_per_unit(old)
    dx, dy = cell_size / east, cell_size / north
    west, south, right, top = old.bounds
    grid = Grid(
        old.crs,
        Affine(dx, 0, west, 0, -dy, top),
        max(1, math.ceil((right - west) / dx - 1e-6)),
        max(1, math.ceil((top - south) / dy - 1e-6)),
    )
    if grid.cells > 4_000_000_000:
        raise ToolError("The cells are too small: the result would be too large")
    context.log(f"{old.width} x {old.height} cells become {grid.width} x {grid.height}")
    with open_raster(raster, grid, method) as reader:
        return copy_part(
            ws,
            context,
            reader,
            grid.window,
            named(raster, "resampled"),
        )


@tools.tool(
    "aggregate_cells",
    "Aggregate cells",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "factor",
            "integer",
            2,
            minimum=2,
            maximum=1000,
            help="Cells on each side that become one",
        ),
        Param(
            "statistic",
            "choice",
            "mean",
            choices=(
                "mean",
                "sum",
                "minimum",
                "maximum",
                "median",
                "standard deviation",
                "most common",
                "count",
            ),
            help="Count is the number of cells with data",
        ),
    ],
)
def aggregate_cells(
    context: RunContext, raster: Raster, factor: int, statistic: str
) -> Raster:
    """Combine squares of cells to larger cells.

    Empty cells are left out of the statistic. Squares on the right and lower edge can
    have fewer cells; the result can therefore be a little larger than the raster.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        old = reader.grid
        dx, dy = old.size
        west, _, _, north = old.bounds
        grid = Grid(
            old.crs,
            Affine(dx * factor, 0, west, 0, -dy * factor, north),
            -(-old.width // factor),
            -(-old.height // factor),
        )
        if statistic in ("most common", "minimum", "maximum"):
            layout = keep_layout([reader], context, gaps=False)
        else:
            layout = Layout(str(reader.float_type), NAN, False, reader.descriptions)

        def part(window: Window) -> Cells:
            area = (
                window[0] * factor,
                min(old.height, window[1] * factor),
                window[2] * factor,
                min(old.width, window[3] * factor),
            )
            bands = [
                aggregate(_stored(reader, band, area, layout), factor, statistic)
                for band in reader.bands
            ]
            return np.stack(bands)

        return write(
            ws,
            context,
            grid,
            layout,
            part,
            name=named(raster, "aggregated"),
            size=max(1, 2048 // factor),
        )


def _stored(reader: Reader, band: int, window: Window, layout: Layout) -> Cells:
    """Read values to write with a layout: not scaled if the layout has scales."""
    if layout.scales is None:
        return reader.read(band, window)
    data, valid = reader.raw(window, [band])
    return np.where(valid[0], data[0].astype(np.float64), np.nan)


# --- bands


def _band_numbers(text: str, reader: Reader) -> list[int]:
    numbers = []
    for part in split_list(text):
        if not part.isdigit():
            raise ToolError(f'"{part}" is not the number of a band')
        numbers.append(reader.check_band(int(part)))
    if not numbers:
        raise ToolError("Enter at least one band")
    return numbers


def choose_bands(
    context: RunContext, raster: Raster, reader: Reader, bands: list[int], name: str
) -> Raster:
    names = [reader.descriptions[reader.bands.index(b)] for b in bands]
    layout = keep_layout([reader], context, gaps=False, descriptions=names)
    if reader.scaled:
        scales, offsets = reader.scales
        chosen = [reader.bands.index(b) for b in bands]
        layout = dataclasses.replace(
            layout, scales=([scales[i] for i in chosen], [offsets[i] for i in chosen])
        )
    if bands != [1]:
        layout = dataclasses.replace(layout, colormap=None)
    return write(
        Workspace.of(context),
        context,
        reader.grid,
        layout,
        lambda window: reader.raw(window, bands),
        name=named(raster, name),
    )


@tools.tool(
    "extract_bands",
    "Extract bands",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[Param("bands", "text", "1", help="Band numbers, separated by commas")],
)
def extract_bands(context: RunContext, raster: Raster, bands: str) -> Raster:
    """Keep only some bands, in the order you enter them.

    Cells marked as empty by an alpha band stay empty.
    """
    with open_raster(raster) as reader:
        numbers = _band_numbers(bands, reader)
        return choose_bands(context, raster, reader, numbers, "bands")


@tools.tool(
    "rearrange_bands",
    "Rearrange bands",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "order",
            "text",
            help="All band numbers in their new order, for example 3, 2, 1",
        )
    ],
)
def rearrange_bands(context: RunContext, raster: Raster, order: str) -> Raster:
    """Change the order of the bands. Every band has to be listed once."""
    with open_raster(raster) as reader:
        numbers = _band_numbers(order, reader)
        if sorted(numbers) != sorted(reader.bands):
            raise ToolError(
                f"List each of the bands 1 to {len(reader.bands)} once; use"
                ' "Extract bands" to leave some out'
            )
        return choose_bands(context, raster, reader, numbers, "rearranged")


@tools.tool(
    "stack_bands",
    "Stack bands",
    inputs=[RASTERS],
    outputs=[RESULT],
    params=[RESAMPLING],
)
def stack_bands(context: RunContext, rasters: list[Raster], resampling: str) -> Raster:
    """Put the bands of several rasters into one raster.

    The result has the cells of the first raster; the others are resampled if they
    differ. If the types differ, the type that holds all values is used.
    """
    ws = Workspace.of(context)
    with open_all(rasters, context, resampling) as readers:
        names = []
        for reader in readers:
            if reader.scaled:
                raise ToolError(
                    f"{reader.name} stores scaled values; convert it with"
                    ' "Change data type" first'
                )
            for number, text in enumerate(reader.descriptions, 1):
                many = len(reader.bands) > 1
                names.append(text or reader.name + (f" {number}" if many else ""))
        gaps = any(r.has_gaps for r in readers)
        layout = keep_layout(readers, context, gaps=gaps, descriptions=names)
        if layout.alpha:
            # Bands can have different gaps, which one alpha band cannot show.
            wider = "int32" if layout.dtype == "uint16" else "int16"
            layout = Layout(wider, int(np.iinfo(wider).min), False, names)

        def part(window: Window) -> tuple[Cells, Cells]:
            parts = [reader.raw(window) for reader in readers]
            return (
                np.concatenate([data for data, _ in parts]),
                np.concatenate([valid for _, valid in parts]),
            )

        return write(
            ws, context, readers[0].grid, layout, part, name=named(rasters[0], "stack")
        )


# --- values and nodata


def _change(
    context: RunContext,
    raster: Raster,
    name: str,
    change: Callable[[Cells, Cells], tuple[Cells, Cells]],
    **options: Any,
) -> Raster:
    """Change all bands cell by cell, and keep how they are stored."""
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        layout = keep_layout([reader], context, **options)
        return write(
            ws,
            context,
            reader.grid,
            layout,
            lambda window: change(*reader.raw(window)),
            name=named(raster, name),
        )


def _plain(raster: Raster) -> None:
    """Refuse values that are stored with a scale, where typed values are compared."""
    with open_raster(raster) as reader:
        if reader.scaled:
            raise ToolError(
                f"{reader.name} stores scaled values; convert it with"
                ' "Change data type" first'
            )


@tools.tool(
    "set_nodata_value",
    "Set nodata value",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[Param("value", "number", help="Cells with this value become empty")],
)
def set_nodata_value(context: RunContext, raster: Raster, value: float) -> Raster:
    """Mark a value as "no data" in all bands.

    Cells that were empty before stay empty: they get the new value too. An alpha band
    is replaced by the value.
    """
    _plain(raster)
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        if not fits(value, reader.dtype):
            raise ToolError(
                f"The raster has the type {reader.dtype}, which cannot hold {value:g}"
            )
        # Compare in the type of the cells: 0.1 is another number in 32 bit.
        stored = np.array(value).astype(reader.dtype)
        layout = Layout(
            reader.dtype,
            stored.item(),
            False,
            reader.descriptions,
            reader.colormap if len(reader.bands) == 1 else None,
        )

        def part(window: Window) -> tuple[Cells, Cells]:
            data, valid = reader.raw(window)
            return data, valid & (data != stored)

        return write(
            ws, context, reader.grid, layout, part, name=raster.name or "Raster"
        )


@tools.tool(
    "fill_nodata",
    "Fill nodata",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "distance",
            "integer",
            100,
            minimum=1,
            maximum=10_000,
            help="How far to look for values, in cells",
        ),
        Param(
            "smoothing",
            "integer",
            0,
            minimum=0,
            maximum=20,
            help="How often to smooth the filled cells",
        ),
    ],
)
def fill_nodata(
    context: RunContext, raster: Raster, distance: int, smoothing: int
) -> Raster:
    """Fill empty cells with values interpolated from the cells around them.

    Cells further away from data than the distance stay empty. Not suitable for classes:
    values between two classes would mean nothing.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        if reader.colormap:
            raise ToolError(
                "The raster holds classes, between which nothing can be interpolated"
            )
        reader.grid.limit(IN_MEMORY)
        layout = keep_layout([reader], context, gaps=False)
        results, masks = [], []
        for number, band in enumerate(reader.bands):
            context.progress(0.8 * number / len(reader.bands))
            data, valid = reader.raw(reader.grid.window, [band])
            if not valid.any():
                raise ToolError(f"Band {band} has no cells with data")
            values = np.where(valid[0], data[0], 0).astype(np.float32)
            filled = rasterio.fill.fillnodata(
                values,
                mask=valid[0].astype(np.uint8),
                max_search_distance=distance,
                smoothing_iterations=smoothing,
            )
            reach = _within(valid[0], distance)
            new = np.where(valid[0], data[0], filled)
            if np.dtype(reader.dtype).kind in "iu":
                new = np.where(valid[0], data[0], np.rint(filled))
            results.append(new)
            masks.append(valid[0] | (reach & np.isfinite(filled)))
        still = sum(int(np.count_nonzero(~mask)) for mask in masks)
        if still:
            context.log(f"{still} cells are too far away from data and stay empty")
        return write_array(
            ws,
            context,
            reader.grid,
            layout,
            (np.stack(results), np.stack(masks)),
            named(raster, "filled"),
        )


def _within(valid: Cells, distance: int) -> Cells:
    """Return the cells for which GDAL finds a value in one of 8 directions.

    Cells that it does not reach keep the value they had; this finds them.
    """
    filled = rasterio.fill.fillnodata(
        np.where(valid, 1.0, 0.0).astype(np.float32),
        mask=valid.astype(np.uint8),
        max_search_distance=distance,
        smoothing_iterations=0,
    )
    return filled > 0.5


@tools.tool(
    "fill_nodata_with_constant",
    "Fill nodata with constant",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[Param("value", "number", 0, help="Value for the empty cells")],
)
def fill_nodata_with_constant(
    context: RunContext, raster: Raster, value: float
) -> Raster:
    """Give all empty cells the same value. The result has no empty cells.

    Whole numbers become decimal numbers if the value has decimals.
    """
    _plain(raster)
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        layout = keep_layout([reader], context, gaps=False, values=[value])
        dtype = np.result_type(reader.dtype, layout.dtype)
        if not fits(value, dtype):
            dtype = np.dtype(np.float64)
        smallest = reader.dtype if fits(value, reader.dtype) else str(dtype)
        layout = Layout(
            smallest,
            None,
            False,
            reader.descriptions,
            reader.colormap if len(reader.bands) == 1 else None,
        )

        def part(window: Window) -> tuple[Cells, Cells]:
            data, valid = reader.raw(window)
            filled = np.where(valid, data.astype(smallest), np.array(value, smallest))
            return filled, np.ones(filled.shape, bool)

        return write(
            ws, context, reader.grid, layout, part, name=named(raster, "filled")
        )


@tools.tool(
    "values_to_nodata",
    "Values to nodata",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param("values", "text", "", help="Single values, separated by commas"),
        Param("minimum", "number", None, help="Empty all cells below this"),
        Param("maximum", "number", None, help="Empty all cells above this"),
    ],
)
def values_to_nodata(
    context: RunContext,
    raster: Raster,
    values: str,
    minimum: float | None,
    maximum: float | None,
) -> Raster:
    """Empty cells that have certain values, or are outside of a range.

    Each band is checked on its own. Images with an alpha band have empty pixels, not
    empty bands: there a pixel is emptied if this applies to all of its bands.
    """
    _plain(raster)
    single = parse_numbers(values, "values")
    if not single and minimum is None and maximum is None:
        raise ToolError("Enter values, a minimum or a maximum")

    def change(data: Cells, valid: Cells) -> tuple[Cells, Cells]:
        # Limits that are too large for the type become infinite, which is right here.
        with np.errstate(over="ignore"):
            if single:
                wanted = np.array(single)
                if data.dtype.kind == "f":
                    wanted = wanted.astype(data.dtype)
                valid = valid & ~np.isin(data, wanted)
            if minimum is not None:
                valid = valid & (data >= minimum)
            if maximum is not None:
                valid = valid & (data <= maximum)
        return data, valid

    return _change(context, raster, "without values", change, gaps=True)


@tools.tool(
    "change_data_type",
    "Change data type",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param("type", "choice", choices=tuple(TYPES), help="Type of the new cells"),
        Param(
            "too_large",
            "choice",
            "nearest value that fits",
            choices=("nearest value that fits", "nodata"),
            help="What to do with values that the type cannot hold",
        ),
    ],
)
def change_data_type(
    context: RunContext, raster: Raster, type: str, too_large: str
) -> Raster:
    """Convert the cells to another type of number.

    Decimals are rounded for whole number types. Values stored with a scale and offset
    are converted to real values. Use "Rescale raster" to fit a large range into a small
    type.
    """
    ws = Workspace.of(context)
    dtype = TYPES[type]
    small = dtype in ("uint8", "uint16")
    with open_raster(raster) as reader:
        limited = 0

        def convert(window: Window) -> tuple[Cells, Cells]:
            nonlocal limited
            if reader.scaled:
                data = np.stack([reader.read(b, window) for b in reader.bands])
                valid = ~np.isnan(data)
            else:
                data, valid = reader.raw(window)
            values, outside = to_type(np.where(valid, data, 0), dtype)
            limited += int(np.count_nonzero(outside))
            return values, valid & ~outside if too_large == "nodata" else valid

        layout = Layout(
            dtype,
            NAN if dtype.startswith("float") else None,
            False,
            reader.descriptions,
            reader.colormap if small and len(reader.bands) == 1 else None,
        )
        if layout.nodata is None and (reader.has_gaps or too_large == "nodata"):
            layout = _spare(context, reader, layout, convert)
            limited = 0
        result = write(
            ws, context, reader.grid, layout, convert, name=named(raster, dtype)
        )
        if limited:
            context.log(
                f"{limited} values were too large or small for the type", "warning"
            )
        return result


def _spare(
    context: RunContext,
    reader: Reader,
    layout: Layout,
    convert: Callable[[Window], tuple[Cells, Cells]],
) -> Layout:
    """Find a value for empty cells that the converted cells do not use."""
    info = np.iinfo(layout.dtype)
    small = info.bits <= 16
    used = np.zeros(info.max - info.min + 1 if small else 0, bool)
    options = [v for v in (info.max, info.min) if v != 0] + [0]
    seen: set[int] = set()
    for window in reader.blocks():
        context.check_cancelled()
        data, valid = convert(window)
        found = data[valid]
        if small:
            used[found.astype(np.int64) - info.min] = True
        else:
            seen |= {v for v in options if (found == v).any()}
    if small:
        seen = set((np.flatnonzero(used) + info.min).tolist())
        options += (np.flatnonzero(~used)[::-1] + info.min).tolist()[:1]
    free = next((v for v in options if v not in seen), None)
    if free is not None:
        context.log(f"The value {free} marks cells without data")
        return dataclasses.replace(layout, nodata=int(free))
    if layout.dtype in ("uint8", "uint16"):
        context.log("All values are used, so an alpha band marks cells without data")
        return dataclasses.replace(layout, alpha=True, colormap=None)
    raise ToolError("No value is left to mark empty cells; choose a larger type")


@tools.tool(
    "rescale_raster",
    "Rescale raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param("new_minimum", "number", 0, help="Value for the old minimum"),
        Param("new_maximum", "number", 255, help="Value for the old maximum"),
        Param(
            "old_minimum",
            "number",
            None,
            help="Lower values are treated as this one; empty for the lowest value of"
            " each band",
        ),
        Param(
            "old_maximum",
            "number",
            None,
            help="Higher values are treated as this one; empty for the highest value"
            " of each band",
        ),
        Param(
            "type",
            "choice",
            "decimal numbers, 32 bit",
            choices=tuple(TYPES),
            help="Type of the new cells; whole numbers are rounded",
        ),
    ],
)
def rescale_raster(
    context: RunContext,
    raster: Raster,
    new_minimum: float,
    new_maximum: float,
    old_minimum: float | None,
    old_maximum: float | None,
    type: str,
) -> Raster:
    """Stretch the values to a new range, in a straight line.

    Choose "whole numbers, 8 bit" and 0 to 255 to make an image. If the new minimum is
    higher than the new maximum, the values are reversed.
    """
    ws = Workspace.of(context)
    dtype = TYPES[type]
    if new_minimum == new_maximum:
        raise ToolError("The new minimum and maximum are the same")
    for value in (new_minimum, new_maximum):
        if to_type(np.array([value]), dtype)[1].any():
            raise ToolError(f"The type cannot hold {value:g}")
    with open_raster(raster) as reader:
        limits: dict[int, tuple[float, float]] = {}
        for band in reader.bands:
            low, high = old_minimum, old_maximum
            if low is None or high is None:
                totals = reader.totals(band, context)
                if not totals.count:
                    raise ToolError(f"Band {band} has no cells with data")
                low = totals.minimum if low is None else low
                high = totals.maximum if high is None else high
            if low >= high:
                raise ToolError(
                    f"Band {band}: the old minimum {low:g} is not below the old"
                    f" maximum {high:g}"
                )
            context.log(f"Band {band}: {low:g} to {high:g}")
            limits[band] = low, high

        def stretch(window: Window) -> Cells:
            parts = []
            for band, (low, high) in limits.items():
                share = (reader.read(band, window).astype(float) - low) / (high - low)
                parts.append(
                    new_minimum + share.clip(0, 1) * (new_maximum - new_minimum)
                )
            return np.stack(parts)

        def convert(window: Window) -> tuple[Cells, Cells]:
            data = stretch(window)
            valid = ~np.isnan(data)
            return to_type(np.where(valid, data, 0), dtype)[0], valid

        decimal = dtype.startswith("float")
        layout = Layout(dtype, NAN if decimal else None, False, reader.descriptions)
        if not decimal and reader.has_gaps:
            layout = _spare(context, reader, layout, convert)
        return write(
            ws, context, reader.grid, layout, convert, name=named(raster, "rescaled")
        )


@tools.tool(
    "remove_small_patches",
    "Remove small patches",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "size",
            "integer",
            10,
            minimum=2,
            help="Patches with fewer cells than this are removed",
        ),
        Param(
            "diagonal",
            "boolean",
            False,
            help="Cells that touch at a corner belong to the same patch",
        ),
    ],
)
def remove_small_patches(
    context: RunContext, raster: Raster, band: int, size: int, diagonal: bool
) -> Raster:
    """Merge small groups of cells of equal value into their largest neighbour.

    For classes, such as land cover: only whole numbers up to 32 bit. Empty cells stay
    empty, and groups surrounded by empty cells stay as they are.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)
        reader.grid.limit(IN_MEMORY)
        if np.dtype(reader.dtype).kind == "f":
            raise ToolError(
                "The raster has decimal numbers; make classes of them first, for"
                ' example with "Reclassify by table"'
            )
        if not fits(np.iinfo(reader.dtype).max, "int32"):
            raise ToolError(f"The type {reader.dtype} is not supported")
        data, valid = reader.raw(reader.grid.window, [band])
        context.progress(0.3)
        values = data[0].astype(np.int32)
        result = rasterio.features.sieve(
            values,
            size=min(size, values.size),
            mask=valid[0].astype(np.uint8),
            connectivity=8 if diagonal else 4,
        ).reshape(values.shape)
        changed = int(np.count_nonzero((result != values) & valid[0]))
        context.log(f"{changed} cells were changed")
        name = reader.descriptions[reader.bands.index(band)]
        layout = keep_layout([reader], context, gaps=False, descriptions=[name])
        return write_array(
            ws,
            context,
            reader.grid,
            dataclasses.replace(layout, scales=None),
            (result, valid[0]),
            named(raster, "without small patches"),
        )


@tools.tool(
    "mask_raster",
    "Mask raster",
    inputs=[
        RASTER,
        Port("mask", "raster", help="Cells to keep have a value other than 0"),
    ],
    outputs=[RESULT],
    params=[
        Param("mask_band", "integer", 1, minimum=1, help="Band of the mask, from 1"),
        Param("invert", "boolean", False, help="Keep the other cells instead"),
    ],
)
def mask_raster(
    context: RunContext, raster: Raster, mask: Raster, mask_band: int, invert: bool
) -> Raster:
    """Keep cells where another raster is set, and empty all others.

    Cells of the mask that are 0 or empty are not set. If the cells differ, the nearest
    cell of the mask is used.
    """
    ws = Workspace.of(context)
    with open_all([raster, mask], context) as (reader, other):
        other.check_band(mask_band)

        def keep(window: Window) -> Cells:
            data, valid = other.raw(window, [mask_band])
            return (valid[0] & (data[0] != 0)) != invert

        return copy_part(
            ws,
            context,
            reader,
            reader.grid.window,
            named(raster, "masked"),
            gaps=True,
            keep=keep,
        )


@tools.tool(
    "burn_features_into_raster",
    "Burn features into raster",
    inputs=[RASTER, Port("layer", "vector", help="Features to draw")],
    outputs=[RESULT],
    params=[
        BAND,
        Param("value", "number", 1, help="Value to write, if no field is chosen"),
        Param(
            "field",
            "field",
            None,
            help="Number field of the layer with the value of each feature",
        ),
        Param(
            "all_touched",
            "boolean",
            False,
            help="Change all cells that a feature touches, not only those whose centre"
            " is inside",
        ),
    ],
)
def burn_features_into_raster(
    context: RunContext,
    raster: Raster,
    layer: Vector,
    band: int,
    value: float,
    field: str | None,
    all_touched: bool,
) -> Raster:
    """Write values into the cells under features; all other cells stay.

    Features with a higher id cover those with a lower one. Empty cells under a feature
    get a value too, features without a value in the field are left out. Whole numbers
    get a larger type if a value does not fit.
    """
    _plain(raster)
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)
        shapes = [
            (shape, value if field is None else shape.value)
            for shape in read_shapes(ws, layer, reader.grid.crs, field, reader.grid)
        ]
        used = [(shape, number) for shape, number in shapes if number is not None]
        if not used:
            raise ToolError("The layer has no features with a value")
        if len(used) < len(shapes):
            context.log(f"{len(shapes) - len(used)} features have no value", "warning")
        place = reader.bands.index(band)
        numbers = {number for _, number in used}
        layout = keep_layout([reader], context, gaps=False, values=numbers)
        ordered = np.array(sorted(numbers))
        index = {number: i + 1 for i, number in enumerate(ordered.tolist())}
        marks = [(shape, index[number]) for shape, number in used]

        def part(window: Window) -> tuple[Cells, Cells]:
            data, valid = reader.raw(window)
            drawn = burn(
                marks,
                reader.grid.part(window),
                dtype="int32",
                all_touched=all_touched,
            )
            under = drawn > 0
            dtype = np.result_type(data.dtype, layout.dtype)
            data = data.astype(dtype)
            data[place][under] = ordered[drawn[under] - 1].astype(dtype)
            valid[place][under] = True
            return data, valid

        return write(
            ws, context, reader.grid, layout, part, name=named(raster, "with features")
        )


# --- create rasters


@tools.tool(
    "constant_raster",
    "Constant raster",
    inputs=[Port("layer", "vector", help="The raster covers its extent")],
    outputs=[RESULT],
    params=[
        Param("value", "number", 1, help="Value of all cells"),
        Param("cell_size", "number", 10, minimum=1e-6, maximum=1e7, help="Metres"),
    ],
)
def constant_raster(
    context: RunContext, layer: Vector, value: float, cell_size: float
) -> Raster:
    """Create a raster with the same value everywhere, over the extent of a layer.

    The raster is in the system of the layer if that is projected in metres, otherwise
    in the UTM zone in its middle.
    """
    ws = Workspace.of(context)
    grid = grid_for(ws, context, layer, cell_size)
    dtype = "float64"
    for kind in ("uint8", "int16", "int32", "float32"):
        if fits(value, kind) and np.array(value).astype(kind).item() == value:
            dtype = kind
            break

    def part(window: Window) -> tuple[Cells, Cells]:
        shape = (window[1] - window[0], window[3] - window[2])
        return np.full(shape, value, dtype), np.ones(shape, bool)

    return write(
        ws,
        context,
        grid,
        Layout(dtype, None),
        part,
        name=f"{layer.name or 'Raster'} {value:g}",
    )


def grid_for(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    cell_size: float,
    margin: float = 0,
    limit: int = 400_000_000,
) -> Grid:
    """Return a grid in true metres that covers a layer.

    Args:
        ws: Where the layer is.
        context: For the log.
        layer: The layer.
        cell_size: Metres.
        margin: Metres to add on each side.
        limit: Most cells.

    Raises:
        ToolError: If there would be too many cells.
    """
    srid = ws.metric_srid(layer)
    if srid != layer.srid:
        context.log(f"Measuring in EPSG:{srid}")
    with ws.connection() as conn:
        box = conn.execute(
            sql.SQL(
                "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM (SELECT"
                " ST_Extent(ST_Transform(t.geom, {})) AS e FROM {} AS t) AS s"
            ).format(sql.Literal(srid), ws.relation(layer)),
            {},
        ).fetchone()
    if box is None or box[0] is None:
        raise ToolError(f"{layer.name or 'The layer'} has no features")
    # Borders on whole multiples of the cell size make rasters fit together.
    west = math.floor((box[0] - margin) / cell_size + 1e-6)
    south = math.floor((box[1] - margin) / cell_size + 1e-6)
    east = math.ceil((box[2] + margin) / cell_size - 1e-6)
    north = math.ceil((box[3] + margin) / cell_size - 1e-6)
    grid = Grid(
        layer_crs(dataclasses.replace(layer, srid=srid)),
        Affine(cell_size, 0, west * cell_size, 0, -cell_size, north * cell_size),
        max(1, east - west),
        max(1, north - south),
    )
    grid.limit(limit, "Choose larger cells")
    context.log(f"{grid.width} x {grid.height} cells of {cell_size:g} m")
    return grid
