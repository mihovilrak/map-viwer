"""Raster management: file formats, information, and rasters from and to vectors."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.features
import rasterio.warp
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.errors import RasterioError

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Report, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import check_name
from mapviewer.library._raster import (
    BAND,
    IN_MEMORY,
    NAN,
    Layout,
    Reader,
    add_fields,
    burn,
    crs_name,
    metres_per_unit,
    named,
    open_raster,
    read_points,
    read_shapes,
    read_tracks,
    store_shapes,
    store_table,
    write,
)
from mapviewer.library._raster_math import Cells, Window, fits, label_regions
from mapviewer.library.raster_management import grid_for
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTER = Port("raster", "raster", help="Raster to process")
POINTS = Port("points", "vector", help="Point layer")
MANY = 1_000_000
"""Most features that a raster is turned into."""

METHOD = Param(
    "method",
    "choice",
    "nearest",
    choices=("nearest", "bilinear"),
    help="Take the cell at the point, or interpolate between the four around it (not"
    " for classes)",
)

# --- files

FORMATS = {
    "GeoTIFF": ("GTiff", ".tif"),
    "PNG": ("PNG", ".png"),
    "JPEG": ("JPEG", ".jpg"),
    "WebP": ("WEBP", ".webp"),
    "JPEG 2000": ("JP2OpenJPEG", ".jp2"),
    "Erdas Imagine (.img)": ("HFA", ".img"),
    "Esri ASCII grid": ("AAIGrid", ".asc"),
    "GeoPackage": ("GPKG", ".gpkg"),
}
_EIGHT_BIT = ("JPEG", "WEBP", "GPKG")


def _file_name(raster: Raster, suffix: str) -> str:
    base = raster.name or "raster"
    for old in (".tif", ".tiff", ".png", ".jpg", ".jp2", ".img", ".asc"):
        if base.lower().endswith(old):
            base = base[: -len(old)]
    safe = "".join(c if c.isalnum() or c in " -_.()" else "_" for c in base)
    return (safe.strip(" .") or "raster") + suffix


def _stretch(reader: Reader, bands: list[int], context: RunContext) -> list[str]:
    """Return options that turn the values of the chosen bands to 8 bit."""
    options = ["-ot", "Byte"]
    for number, band in enumerate(bands, 1):
        totals = reader.totals(band, context)
        if not totals.count:
            raise ToolError(f"Band {band} has no cells with data")
        high = totals.maximum if totals.maximum > totals.minimum else totals.minimum + 1
        context.log(
            f"Band {band}: {totals.minimum:g} to {high:g} was stretched to 0 to 255",
            "warning",
        )
        options += [f"-scale_{number}", repr(totals.minimum), repr(high), "0", "255"]
    return options


def _picture_bands(reader: Reader) -> list[int]:
    return reader.bands[:3] if len(reader.bands) >= 3 else reader.bands[:1]


@tools.tool(
    "convert_raster_format",
    "Convert raster format",
    inputs=[RASTER],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "format",
            "choice",
            "GeoTIFF",
            choices=tuple(FORMATS),
            help="Format of the new file",
        ),
        Param(
            "quality",
            "integer",
            85,
            minimum=1,
            maximum=100,
            help="Percent; only for JPEG, WebP and JPEG 2000",
        ),
    ],
)
def convert_raster_format(
    context: RunContext, raster: Raster, format: str, quality: int
) -> File:
    """Save a raster in another file format.

    PNG, JPEG, WebP and GeoPackage are for pictures: the first three bands, or the first
    one, are used, and values other than 8 bit are stretched from their lowest and
    highest value to 0 to 255 (PNG keeps 16 bit). JPEG cannot mark empty
    cells. An Esri ASCII grid holds the first band only. If a format needs a second
    file for the position, you get a zip file with both.
    """
    ws = Workspace.of(context)
    driver, suffix = FORMATS[format]
    folder = ws.new_file("")
    folder.mkdir()
    target = folder / _file_name(raster, suffix)
    command = ["gdal_translate", "-q", "-of", driver]
    with open_raster(raster) as reader:
        types = {"PNG": ("uint8", "uint16")}.get(driver, ("uint8",))
        picture = driver == "PNG" or driver in _EIGHT_BIT
        palette = reader.colormap is not None
        if picture:
            chosen = _picture_bands(reader)
            if driver == "WEBP" and len(chosen) == 1 and not palette:
                chosen *= 3  # the format has no grey pictures
            for band in chosen:
                command += ["-b", str(band)]
            if palette and driver != "PNG":
                command += ["-expand", "rgb"]
            elif reader.dtype not in types or reader.scaled:
                command += _stretch(reader, chosen, context)
            if reader.alpha and driver != "JPEG":
                command += ["-b", str(reader.alpha)]
            elif reader.has_gaps and (driver != "PNG" or "-scale_1" in command):
                context.log("Empty cells are not marked in this format", "warning")
        elif driver == "AAIGrid":
            command += ["-b", "1"]
            if len(reader.bands) > 1:
                context.log("Only the first band is saved", "warning")
            if abs(reader.grid.size[0] / reader.grid.size[1] - 1) > 1e-6:
                context.log("The cells are not square; not all programs accept that")
        elif driver == "JP2OpenJPEG" and reader.dtype not in (
            "uint8",
            "int16",
            "uint16",
            "int32",
            "uint32",
        ):
            raise ToolError(
                "JPEG 2000 only holds whole numbers; convert the raster with"
                ' "Change data type" first'
            )
    if driver == "GTiff":
        command += ["-co", "COMPRESS=DEFLATE", "-co", "TILED=YES"]
        command += ["-co", "BIGTIFF=IF_SAFER"]
    elif driver in ("JPEG", "WEBP", "JP2OpenJPEG"):
        command += ["-co", f"QUALITY={quality}"]
    if driver in ("PNG", "JPEG", "WEBP"):
        command += ["-co", "WORLDFILE=YES"]
    ws.run_program([*command, str(raster.path), str(target)], context)
    return _collect(ws, folder, target, context)


def _collect(ws: Workspace, folder: Path, main: Path, context: RunContext) -> File:
    """Return a file, or a zip file if there are others next to it."""
    files = sorted(folder.iterdir())
    if files == [main]:
        return File(main, main.name)
    path = ws.new_file(".zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.name)
    context.log(f"{len(files)} files were put into a zip file")
    return File(path, main.stem + ".zip")


@tools.tool(
    "create_cloud_optimized_geotiff",
    "Create cloud optimized GeoTIFF",
    inputs=[RASTER],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "compression",
            "choice",
            "DEFLATE",
            choices=("DEFLATE", "ZSTD", "LZW", "NONE"),
            help="All of them keep the exact values",
        ),
        Param(
            "overviews",
            "choice",
            "average",
            choices=("average", "nearest", "bilinear", "cubic", "mode"),
            help="How the smaller copies are made; use nearest or mode for classes",
        ),
    ],
)
def create_cloud_optimized_geotiff(
    context: RunContext, raster: Raster, compression: str, overviews: str
) -> File:
    """Save a raster so that programs can read parts of it over the web.

    The file has tiles and smaller copies for viewing from afar. Values, cells and
    coordinate system stay the same.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        if reader.colormap and overviews not in ("nearest", "mode"):
            context.log("The raster holds classes, so overviews use nearest")
            overviews = "nearest"
    path = ws.new_file(".tif")
    ws.run_program(
        [
            "gdal_translate",
            "-q",
            "-of",
            "COG",
            "-co",
            f"COMPRESS={compression}",
            "-co",
            "BIGTIFF=IF_SAFER",
            "-co",
            "OVERVIEWS=IGNORE_EXISTING",
            "-co",
            f"OVERVIEW_RESAMPLING={overviews.upper()}",
            str(raster.path),
            str(path),
        ],
        context,
    )
    return File(path, _file_name(raster, ".tif"))


@tools.tool(
    "compress_raster",
    "Compress raster",
    inputs=[RASTER],
    outputs=[Port("result", "raster")],
    params=[
        Param(
            "method",
            "choice",
            "DEFLATE",
            choices=("DEFLATE", "ZSTD", "LZW", "JPEG"),
            help="JPEG changes the values, the others do not",
        ),
        Param(
            "quality",
            "integer",
            85,
            minimum=1,
            maximum=100,
            help="Percent; only for JPEG",
        ),
    ],
)
def compress_raster(
    context: RunContext, raster: Raster, method: str, quality: int
) -> Raster:
    """Store a raster in a smaller file.

    JPEG is for photographs: 8 bit with one or three bands, and an alpha band if there
    is one. Layers saved on the server are stored with DEFLATE in any case; export the
    result to use another method.
    """
    ws = Workspace.of(context)
    path = ws.new_file(".tif")
    command = ["gdal_translate", "-q", "-of", "GTiff", "-co", f"COMPRESS={method}"]
    command += ["-co", "TILED=YES", "-co", "BIGTIFF=IF_SAFER"]
    with open_raster(raster) as reader:
        decimal = reader.dtype.startswith("float")
        if method == "JPEG":
            if reader.dtype != "uint8" or reader.colormap:
                raise ToolError("JPEG needs an image with 8 bit per band")
            if len(reader.bands) not in (1, 3):
                raise ToolError("JPEG needs one or three bands")
            for band in reader.bands:
                command += ["-b", str(band)]
            if reader.alpha:
                command += ["-mask", str(reader.alpha)]
                command += ["--config", "GDAL_TIFF_INTERNAL_MASK", "YES"]
            elif reader.nodata is not None:
                context.log(
                    "JPEG changes values slightly, so some empty cells can get data",
                    "warning",
                )
            command += ["-co", f"JPEG_QUALITY={quality}"]
            if len(reader.bands) == 3:
                command += ["-co", "PHOTOMETRIC=YCBCR"]
        elif reader.dtype not in ("int64", "uint64"):
            command += ["-co", f"PREDICTOR={3 if decimal else 2}"]
    ws.run_program([*command, str(raster.path), str(path)], context)
    before, after = raster.path.stat().st_size, path.stat().st_size
    context.log(
        f"{before / 1e6:.2f} MB became {after / 1e6:.2f} MB; smaller copies for"
        " viewing are not part of the new file"
    )
    return Raster(path, named(raster, "compressed"))


@tools.tool(
    "build_overviews",
    "Build overviews",
    inputs=[RASTER],
    outputs=[Port("result", "raster")],
    params=[
        Param(
            "method",
            "choice",
            "average",
            choices=("average", "nearest", "bilinear", "cubic", "gauss", "mode"),
            help="How cells are combined; use nearest or mode for classes",
        )
    ],
)
def build_overviews(context: RunContext, raster: Raster, method: str) -> Raster:
    """Make new smaller copies of a raster, which are drawn when zoomed out.

    The values of the raster itself do not change. Layers get overviews when they are
    uploaded; use this to choose another method.
    """
    ws = Workspace.of(context)
    path = ws.new_file(".tif")
    with open_raster(raster) as reader:
        size = max(reader.grid.width, reader.grid.height)
        if reader.colormap and method not in ("nearest", "mode"):
            context.log("The raster holds classes, so the nearest cell is used")
            method = "nearest"
    levels = []
    factor = 2
    while size / factor >= 256:
        levels.append(str(factor))
        factor *= 2
    ws.run_program(
        [
            "gdal_translate",
            "-q",
            "-of",
            "GTiff",
            "-co",
            "COMPRESS=DEFLATE",
            "-co",
            "TILED=YES",
            "-co",
            "BIGTIFF=IF_SAFER",
            str(raster.path),
            str(path),
        ],
        context,
    )
    if not levels:
        context.log("The raster is so small that it needs no overviews")
        return Raster(path, raster.name)
    context.progress(0.5)
    ws.run_program(
        [
            "gdaladdo",
            "-q",
            "-r",
            method,
            "--config",
            "COMPRESS_OVERVIEW",
            "DEFLATE",
            str(path),
            *levels,
        ],
        context,
    )
    context.log(f"Overviews: 1/{', 1/'.join(levels)}")
    return Raster(path, raster.name)


@tools.tool(
    "raster_information",
    "Raster information",
    inputs=[RASTER],
    outputs=[Port("result", "report")],
)
def raster_information(context: RunContext, raster: Raster) -> Report:
    """Show size, coordinate system, bands and metadata of a raster.

    Use "Raster statistics" for the values.
    """
    try:
        with rasterio.open(raster.path) as source:
            tags = source.tags()
            driver = source.driver
            compression = source.compression
            kinds = list(source.colorinterp)
            tiled = source.block_shapes[0][1] != source.width
            overviews = source.overviews(1)
            types, nodata = source.dtypes, source.nodata
            names, units = source.descriptions, source.units
    except RasterioError as exc:
        raise ToolError(f"The raster cannot be read: {exc}") from exc
    with open_raster(raster) as reader:
        grid = reader.grid
    west, south, east, north = grid.bounds
    dx, dy = grid.size
    values: dict[str, Any] = {
        "Name": raster.name,
        "Format": driver,
        "File size (MB)": round(raster.path.stat().st_size / 1e6, 3),
        "Columns": grid.width,
        "Rows": grid.height,
        "Bands": len(kinds),
        "Coordinate system": crs_name(grid.crs),
        "Cell width": dx,
        "Cell height": dy,
    }
    try:
        across, along = metres_per_unit(grid)
        values["Cell size in the middle (m)"] = f"{dx * across:.6g} x {dy * along:.6g}"
        box = rasterio.warp.transform_bounds(
            grid.crs, CRS.from_epsg(4326), *grid.bounds
        )
        values["Extent in degrees"] = ", ".join(f"{v:.6f}" for v in box)
    except (RasterioError, ToolError):
        context.log("The position on the earth is not clear", "warning")
    values |= {
        "West": west,
        "South": south,
        "East": east,
        "North": north,
        "Nodata value": "none" if nodata is None else str(nodata),
        "Compression": compression.value if compression else "none",
        "Tiled": tiled,
        "Overviews": ", ".join(f"1/{factor}" for factor in overviews) or "none",
    }
    bands = [
        [
            number,
            names[number - 1] or "",
            types[number - 1],
            ""
            if kinds[number - 1] == ColorInterp.undefined
            else kinds[number - 1].name,
            units[number - 1] or "",
        ]
        for number in range(1, len(kinds) + 1)
    ]
    tables = [ReportTable("Bands", ["Band", "Name", "Type", "Colour", "Unit"], bands)]
    if tags:
        rows = [[key, str(value)] for key, value in sorted(tags.items())]
        tables.append(ReportTable("Metadata", ["Name", "Value"], rows))
    return Report(values, tables)


# --- rasters and vectors


@tools.tool(
    "raster_to_polygons",
    "Raster to polygons",
    inputs=[RASTER],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param("field", "text", "value", help="Name of the field with the cell value"),
        Param("skip_zero", "boolean", False, help="Leave out cells with the value 0"),
    ],
)
def raster_to_polygons(
    context: RunContext, raster: Raster, band: int, field: str, skip_zero: bool
) -> Vector:
    """Create a polygon for each group of connected cells of equal value.

    Made for classes. Rasters with decimal numbers would give a polygon for nearly
    every cell: classify them first. At most one million polygons are created.
    """
    ws = Workspace.of(context)
    check_name(field)
    with open_raster(raster) as reader:
        reader.check_band(band)
        reader.grid.limit(IN_MEMORY)
        values = reader.read_all(band)
        valid = ~np.isnan(values)
        if skip_zero:
            valid &= values != 0
        if not valid.any():
            raise ToolError("The band has no cells to convert")
        context.progress(0.2)
        labels, count = label_regions(values, valid, diagonal=False)
        if count > MANY:
            raise ToolError(
                f"This would give {count:,} polygons, more than {MANY:,}; classify"
                " the raster or remove small patches first"
            )
        context.progress(0.4)
        # The number of the group stands for the value, so every type is exact.
        first = np.zeros(count + 1)
        first[labels[valid]] = values[valid]
        whole = bool((first == np.rint(first)).all() and np.abs(first).max() < 2**53)
        del values

        def rows() -> Iterator[tuple[Any, ...]]:
            shapes = rasterio.features.shapes(
                labels, mask=valid, connectivity=4, transform=reader.grid.transform
            )
            for number, (geometry, label) in enumerate(shapes):
                if number % 10_000 == 0:
                    context.progress(0.5 + 0.4 * number / count)
                value = float(first[int(label)])
                yield geometry, int(value) if whole else value

        return store_shapes(
            ws,
            context,
            reader.grid.crs,
            [(field.strip() or "value", "bigint" if whole else "double precision")],
            rows(),
            name=named(raster, "polygons"),
            shape="ST_MakeValid({})",
        )


@tools.tool(
    "rasterize_vector",
    "Rasterize vector",
    inputs=[Port("layer", "vector", help="Features to draw")],
    outputs=[Port("result", "raster")],
    params=[
        Param("cell_size", "number", 10, minimum=1e-6, maximum=1e7, help="Metres"),
        Param(
            "field",
            "field",
            None,
            help="Number field of the layer with the value of each feature",
        ),
        Param("value", "number", 1, help="Value to write, if no field is chosen"),
        Param(
            "all_touched",
            "boolean",
            False,
            help="Fill all cells that a feature touches, not only those whose centre is"
            " inside",
        ),
        Param(
            "fill", "number", None, help="Value of the other cells; empty for nodata"
        ),
    ],
)
def rasterize_vector(
    context: RunContext,
    layer: Vector,
    cell_size: float,
    field: str | None,
    value: float,
    all_touched: bool,
    fill: float | None,
) -> Raster:
    """Draw features into a new raster.

    The raster is in the system of the layer if that is projected in metres, otherwise
    in the UTM zone in its middle. Features with a higher id cover those with a lower
    one. Polygons smaller than a cell can disappear, unless all touched cells are
    filled.
    """
    ws = Workspace.of(context)
    grid = grid_for(ws, context, layer, cell_size)
    shapes = [
        (shape, value if field is None else shape.value)
        for shape in read_shapes(ws, layer, grid.crs, field)
    ]
    used = [(shape, number) for shape, number in shapes if number is not None]
    if not used:
        raise ToolError("The layer has no features with a value")
    if len(used) < len(shapes):
        context.log(f"{len(shapes) - len(used)} features have no value", "warning")
    numbers = np.array(sorted({number for _, number in used}))
    index = {number: i + 1 for i, number in enumerate(numbers.tolist())}
    marks = [(shape, index[number]) for shape, number in used]
    every = [*numbers.tolist(), *([] if fill is None else [fill])]
    dtype, nodata = "float64", NAN
    for kind, spare in (("uint8", 255), ("int16", -32768), ("int32", -(2**31))):
        if all(fits(v, kind) and v != spare for v in every):
            dtype, nodata = kind, spare
            break
    else:
        # Numbers that are too large become infinite, which is not the same number.
        with np.errstate(over="ignore"):
            if all(float(np.float32(v)) == v for v in every):
                dtype = "float32"

    def part(window: Window) -> Cells:
        drawn = burn(marks, grid.part(window), dtype="int32", all_touched=all_touched)
        return np.append(numbers, NAN if fill is None else fill)[drawn - 1]

    return write(
        ws,
        context,
        grid,
        Layout(dtype, nodata),
        part,
        name=f"{layer.name or 'Layer'} raster",
    )


@tools.tool(
    "raster_to_points",
    "Raster to points",
    inputs=[RASTER],
    outputs=[Port("result", "vector")],
)
def raster_to_points(context: RunContext, raster: Raster) -> Vector:
    """Create a point in the middle of each cell, with a field for each band.

    Cells without data in all bands are left out. At most one million points are
    created; aggregate or clip larger rasters first.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        count = 0
        for window in reader.blocks():
            context.check_cancelled()
            count += int(np.count_nonzero(reader.raw(window)[1].any(axis=0)))
        if count > MANY:
            raise ToolError(
                f"This would give {count:,} points, more than {MANY:,}; aggregate or"
                " clip the raster first"
            )
        if not count:
            raise ToolError("The raster has no cells with data")

        def rows() -> Iterator[tuple[Any, ...]]:
            for window in reader.blocks():
                context.progress(0.9 * window[0] / reader.grid.height)
                bands = np.stack([reader.read(b, window) for b in reader.bands])
                row, column = np.nonzero(~np.isnan(bands).all(axis=0))
                xs, ys = reader.grid.centres(row + window[0], column + window[2])
                cells = bands[:, row, column].T.tolist()
                for x, y, values in zip(xs.tolist(), ys.tolist(), cells, strict=True):
                    yield (x, y), *(_number(v) for v in values)

        fields = [(name, "double precision") for name in _names(reader, "value")]
        return store_shapes(
            ws,
            context,
            reader.grid.crs,
            fields,
            rows(),
            name=named(raster, "points"),
        )


def _number(value: float) -> float | None:
    """Return a value for the database: ``None`` instead of NaN."""
    return None if value != value else value


def _names(reader: Reader, prefix: str) -> list[str]:
    if len(reader.bands) == 1:
        return [prefix]
    return [f"{prefix}_{number}" for number in range(1, len(reader.bands) + 1)]


@tools.tool(
    "extract_values_to_points",
    "Extract values to points",
    inputs=[POINTS, RASTER],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "field",
            "text",
            "value",
            help="Name of the new field; with several bands, their number is added",
        ),
        METHOD,
    ],
)
def extract_values_to_points(
    context: RunContext, points: Vector, raster: Raster, field: str, method: str
) -> Vector:
    """Add the values of a raster at each point as new fields.

    Points outside of the raster or on empty cells get empty fields.
    """
    return _extract(context, points, [raster], [field.strip() or "value"], method)


@tools.tool(
    "extract_values_from_several_rasters",
    "Extract values from several rasters",
    inputs=[POINTS, Port("rasters", "raster", many=True, help="Rasters to read")],
    outputs=[Port("result", "vector")],
    params=[METHOD],
)
def extract_values_from_several_rasters(
    context: RunContext, points: Vector, rasters: list[Raster], method: str
) -> Vector:
    """Add the values of several rasters at each point, one field for each raster.

    The fields get the names of the rasters. Points outside of a raster or on empty
    cells get empty fields. Rasters with several bands get a field for each band.
    """
    names = [raster.name or f"raster_{i}" for i, raster in enumerate(rasters, 1)]
    return _extract(context, points, rasters, names, method)


def _extract(
    context: RunContext,
    points: Vector,
    rasters: list[Raster],
    names: list[str],
    method: str,
) -> Vector:
    ws = Workspace.of(context)
    fields: list[str] = []
    columns: list[list[Any]] = []
    fids: list[int] = []
    for number, (raster, name) in enumerate(zip(rasters, names, strict=True)):
        context.progress(number / len(rasters))
        with open_raster(raster) as reader:
            found = read_points(ws, context, points, reader.grid.crs)
            fids = found.fids
            fields += _names(reader, name)
            for band in reader.bands:
                values = reader.at(band, found.xs, found.ys, method == "bilinear")
                if np.isnan(values).all():
                    context.log(f"No point has a value of {reader.name}", "warning")
                columns.append([_number(v) for v in values.tolist()])
    return add_fields(
        ws,
        context,
        points,
        [(name, "double precision") for name in fields],
        zip(fids, *columns, strict=True),
        name=f"{points.name or 'Points'} with values",
    )


@tools.tool(
    "raster_value_profile",
    "Raster value profile",
    inputs=[Port("lines", "vector", help="Line layer"), RASTER],
    outputs=[Port("result", "table")],
    params=[
        BAND,
        Param(
            "step",
            "number",
            None,
            minimum=0.001,
            help="Metres between two points; empty for the cell size",
        ),
        METHOD,
    ],
)
def raster_value_profile(
    context: RunContext,
    lines: Vector,
    raster: Raster,
    band: int,
    step: float | None,
    method: str,
) -> Table:
    """List the values of a raster along lines, as a table.

    There is a row at least every step and at each corner of a line, with the true
    distance from its start in metres and the position in the system of the layer. The
    value is empty outside of the raster.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)
        tracks = read_tracks(ws, context, lines, step or cell_metres(reader))
        if sum(len(track.distance) for track in tracks) > MANY:
            raise ToolError(f"More than {MANY:,} points; choose a larger step")

        def rows() -> Iterator[tuple[Any, ...]]:
            for number, track in enumerate(tracks):
                context.progress(number / len(tracks))
                xs, ys = track.in_crs(reader.grid.crs)
                values = reader.at(band, xs, ys, method == "bilinear")
                for distance, x, y, value in zip(
                    track.distance.tolist(),
                    track.xs.tolist(),
                    track.ys.tolist(),
                    values.tolist(),
                    strict=True,
                ):
                    yield track.fid, distance, x, y, _number(value)

        return store_table(
            ws,
            [
                ("line", "integer"),
                ("distance", "double precision"),
                ("x", "double precision"),
                ("y", "double precision"),
                ("value", "double precision"),
            ],
            rows(),
            name=f"{lines.name or 'Lines'} profile",
        )


def cell_metres(reader: Reader) -> float:
    """Return the smaller side of a cell in the middle of a raster, in metres."""
    across, along = metres_per_unit(reader.grid)
    dx, dy = reader.grid.size
    return min(dx * across, dy * along)
