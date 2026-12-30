"""Raster management: metadata, comparing files, and text files."""

from __future__ import annotations

import itertools
import math
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.errors import RasterioError

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Report, ReportTable
from mapviewer.errors import ToolError
from mapviewer.library._exports import file_stem
from mapviewer.library._files import local_path
from mapviewer.library._raster import (
    IN_MEMORY,
    Grid,
    Layout,
    Reader,
    crs_name,
    keep_layout,
    open_all,
    open_raster,
    read_crs,
    write,
    write_array,
)
from mapviewer.library._raster_math import Cells
from mapviewer.library._stacks import RASTER, RESULT, block_size
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

REPORT = Port("result", "report")
_MOST_ROWS = 10_000_000
"""Most lines of a text file with coordinates."""
DELIMITERS = {"space": " ", "comma": ",", "semicolon": ";", "tab": "\t"}


# --- metadata


@tools.tool(
    "edit_raster_metadata",
    "Edit raster metadata",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "changes",
            "text",
            help="One entry in each line: name = text, such as SOURCE = Survey 2024."
            " Leave the text empty to remove an entry",
        ),
        Param(
            "remove_others",
            "boolean",
            False,
            help="Remove all entries that are not in the list",
        ),
    ],
)
def edit_raster_metadata(
    context: RunContext, raster: Raster, changes: str, remove_others: bool
) -> Raster:
    """Add, change or remove notes in a raster, such as its source or date.

    The notes are saved in the file and shown by "Raster information". Cells, bands and
    position do not change.
    """
    wanted: dict[str, str] = {}
    for line in changes.splitlines():
        if not line.strip():
            continue
        name, equals, text = (part.strip() for part in line.partition("="))
        if not equals or not name:
            raise ToolError(f'"{line.strip()}" is not an entry such as SOURCE = Survey')
        if not name.isprintable() or len(line) > 10_000:
            raise ToolError("changes: an entry is too long or cannot be printed")
        if name in wanted:
            raise ToolError(f'changes: "{name}" is listed twice')
        wanted[name] = text
    if not wanted and not remove_others:
        raise ToolError("changes: enter at least one entry")
    with open_raster(raster) as reader:
        with rasterio.open(raster.path) as source:
            # Not notes, but part of how the file is stored.
            tags = {
                key: value
                for key, value in source.tags().items()
                if key not in ("AREA_OR_POINT", "OVR_RESAMPLING_ALG")
            }
        if missing := [n for n, text in wanted.items() if not text and n not in tags]:
            context.log(f'There was no entry "{missing[0]}"', "warning")
        kept = {} if remove_others else tags
        kept = {k: v for k, v in (kept | wanted).items() if v}
        result = write(
            Workspace.of(context),
            context,
            reader.grid,
            keep_layout([reader], context, gaps=False),
            reader.raw,
            name=raster.name or "Raster",
            size=block_size(2 * len(reader.bands)),
        )
    try:
        with rasterio.open(result.path, "r+") as file:
            file.update_tags(**kept)
    except RasterioError as exc:
        raise ToolError(f"The entries cannot be written: {exc}") from exc
    context.log(f"The raster has {len(kept)} entries")
    return result


# --- compare


def _describe(reader: Reader) -> dict[str, Any]:
    grid = reader.grid
    west, _, _, north = grid.bounds
    return {
        "Coordinate system": crs_name(grid.crs),
        "Columns": grid.width,
        "Rows": grid.height,
        "Cell width": grid.size[0],
        "Cell height": grid.size[1],
        "West": west,
        "North": north,
        "Bands": len(reader.bands),
        "Type": reader.dtype,
        "Nodata value": "none" if reader.nodata is None else str(reader.nodata),
        "Alpha band": "yes" if reader.is_image else "no",
        "Names of the bands": ", ".join(filter(None, reader.descriptions)) or "none",
    }


@tools.tool(
    "compare_rasters",
    "Compare rasters",
    inputs=[
        Port("raster", "raster", help="First raster; sets the cells"),
        Port("other", "raster", help="Raster to compare it with"),
    ],
    outputs=[REPORT],
    params=[
        Param(
            "tolerance",
            "number",
            0,
            minimum=0,
            help="Differences up to this do not count",
        )
    ],
)
def compare_rasters(
    context: RunContext, raster: Raster, other: Raster, tolerance: float
) -> Report:
    """Find out whether two rasters are equal, and how they differ.

    The report lists differences in position, size, type and names, and for each band
    the number of cells that differ, the largest and the mean difference (second minus
    first) and its root mean square. Cells that are empty in only one raster also count
    as different. If the cells do not match, the nearest cell of the second raster is
    used.
    """
    with open_raster(raster) as first, open_raster(other) as second:
        one, two = _describe(first), _describe(second)
        same_grid = first.grid.matches(second.grid)
    properties = [[key, one[key], two[key]] for key in one if one[key] != two[key]]
    rows = []
    different = 0
    with open_all([raster, other], context) as (first, second):
        bands = list(zip(first.bands, second.bands, strict=False))
        for number, (band, second_band) in enumerate(bands):
            cells = only_first = only_second = both = 0
            largest = total = squares = 0.0
            for window in first.blocks(block_size(4)):
                context.progress((number + window[0] / first.grid.height) / len(bands))
                a = first.read(band, window).astype(np.float64)
                b = second.read(second_band, window).astype(np.float64)
                only_first += int(np.count_nonzero(~np.isnan(a) & np.isnan(b)))
                only_second += int(np.count_nonzero(np.isnan(a) & ~np.isnan(b)))
                step = (b - a)[~np.isnan(a) & ~np.isnan(b)]
                both += step.size
                cells += int(np.count_nonzero(np.abs(step) > tolerance))
                largest = max(largest, float(np.abs(step).max(initial=0)))
                total += float(step.sum())
                squares += float((step * step).sum())
            different += cells + only_first + only_second
            rows.append(
                [
                    band,
                    cells,
                    only_first,
                    only_second,
                    largest if both else None,
                    total / both if both else None,
                    math.sqrt(squares / both) if both else None,
                ]
            )
    equal = same_grid and not different and one["Bands"] == two["Bands"]
    tables = [
        ReportTable(
            "Bands",
            [
                "Band",
                "Different cells",
                "Only in the first",
                "Only in the second",
                "Largest difference",
                "Mean difference",
                "Root mean square",
            ],
            rows,
        )
    ]
    if properties:
        columns = ["Property", "First", "Second"]
        tables.insert(0, ReportTable("Other properties", columns, properties))
    return Report(
        {
            "First": raster.name,
            "Second": other.name,
            "Same cells and values": "yes" if equal else "no",
            "Different values": different,
        },
        tables,
    )


# --- text files with coordinates


def _text(value: float) -> str:
    """Return the shortest text of a number that is still exact."""
    return str(int(value)) if value == int(value) and abs(value) < 1e15 else repr(value)


@tools.tool(
    "raster_to_xyz",
    "Raster to XYZ",
    inputs=[RASTER],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "delimiter",
            "choice",
            "space",
            choices=tuple(DELIMITERS),
            help="Sign between the numbers",
        ),
        Param("header", "boolean", False, help="Write names in the first line"),
        Param(
            "skip_empty",
            "boolean",
            True,
            help="Leave out cells without data in all bands",
        ),
        Param(
            "empty_value",
            "text",
            "",
            help="What to write for an empty band, such as -9999; nothing or, with"
            " spaces between, nan if not given",
        ),
    ],
)
def raster_to_xyz(
    context: RunContext,
    raster: Raster,
    delimiter: str,
    header: bool,
    skip_empty: bool,
    empty_value: str,
) -> File:
    """Write a text file with a line for each cell: x, y and the value of each band.

    The coordinates are those of the middle of the cell, in the system of the raster.
    The lines go from west to east and from north to south. At most 10 million cells.
    """
    ws = Workspace.of(context)
    sign = DELIMITERS[delimiter]
    nothing = empty_value.strip() or ("nan" if delimiter == "space" else "")
    if sign in nothing or "\n" in nothing:
        raise ToolError("empty_value: it cannot contain the delimiter")
    path = ws.new_file(".csv" if delimiter in ("comma", "semicolon") else ".xyz")
    written = 0
    with open_raster(raster) as reader:
        grid = reader.grid
        grid.limit(_MOST_ROWS)
        single = reader.float_type == np.float32
        columns = [_text(x) for x in _centres(grid)[0].tolist()]
        rows = [_text(y) for y in _centres(grid)[1].tolist()]
        high = max(1, block_size(len(reader.bands)) ** 2 // grid.width)
        with path.open("w", encoding="utf-8", newline="\n") as file:
            if header:
                names = [
                    text or (f"band_{band}" if len(reader.bands) > 1 else "z")
                    for band, text in zip(
                        reader.bands, reader.descriptions, strict=True
                    )
                ]
                file.write(sign.join(["x", "y", *(_plain(n, sign) for n in names)]))
                file.write("\n")
            for top in range(0, grid.height, high):
                context.progress(top / grid.height)
                bottom = min(grid.height, top + high)
                window = top, bottom, 0, grid.width
                values = np.stack([reader.read(b, window) for b in reader.bands])
                for row in range(bottom - top):
                    lines = []
                    for column, cell in enumerate(values[:, row].T):
                        if skip_empty and np.isnan(cell).all():
                            continue
                        # str() of a 32 bit number is as short as possible.
                        numbers = [
                            nothing
                            if value != value
                            else (_short(value) if single else _text(float(value)))
                            for value in cell
                        ]
                        lines.append(
                            sign.join([columns[column], rows[top + row], *numbers])
                        )
                    written += len(lines)
                    if lines:
                        file.write("\n".join(lines) + "\n")
    if not written:
        raise ToolError(f"{raster.name or 'The raster'} has no cells with data")
    context.log(f"{written:,} lines")
    return File(path, file_stem(raster.name or "raster") + path.suffix)


def _centres(grid: Grid) -> tuple[Cells, Cells]:
    xs, _ = grid.centres(np.zeros(grid.width), np.arange(grid.width))
    _, ys = grid.centres(np.arange(grid.height), np.zeros(grid.height))
    return xs, ys


def _short(value: np.floating[Any]) -> str:
    whole = float(value)
    return _text(whole) if whole == int(whole) else str(value)


def _plain(name: str, sign: str) -> str:
    """Return a name that does not break the line."""
    for old in (sign, "\n", '"'):
        name = name.replace(old, "_")
    return name.strip() or "z"


def _sniff(path: Path) -> tuple[str | None, int]:
    """Return the delimiter of a text file and how many lines come before numbers."""
    with path.open(encoding="utf-8-sig", errors="replace") as file:
        for number, line in enumerate(file):
            if number > 100:
                break
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            sign = next((s for s in (";", "\t", ",") if s in text), None)
            parts = [p for p in text.split(sign) if p.strip()]
            try:
                [float(p.replace(",", ".") if sign != "," else p) for p in parts[:3]]
            except ValueError:
                continue  # names of the columns
            if len(parts) < 3:
                raise ToolError(
                    f"Line {number + 1} has {len(parts)} numbers; x, y and a value are"
                    " needed"
                )
            return sign, number
    raise ToolError("The file has no lines with numbers")


def _lines(
    path: Path, skip: int, sign: str | None, context: RunContext
) -> Iterator[str]:
    with path.open(encoding="utf-8-sig", errors="replace") as file:
        for number, line in enumerate(file):
            if number % 100_000 == 0:
                context.check_cancelled()
            if number >= skip and line.strip():
                yield line.replace(",", ".") if sign != "," else line


def _axis(values: Cells, size: float | None, name: str) -> tuple[float, float, Cells]:
    """Find the regular steps of coordinates.

    Returns:
        The lowest coordinate, the step, and the number of steps to each value.

    Raises:
        ToolError: If they are not regular.
    """
    low = float(values.min())
    if size is None:
        found = np.unique(values)
        # Rounded coordinates can differ a little.
        steps = np.diff(found)
        steps = steps[steps > 1e-3 * steps.max(initial=0)]
        if not steps.size:
            return low, math.nan, np.zeros(len(values), np.int64)
        size = float(np.median(steps[steps < 1.5 * steps.min()]))
        # The whole length gives a more exact step than two neighbours.
        count = round((float(found[-1]) - low) / size)
        size = (float(found[-1]) - low) / count
    place = (values - low) / size
    number = np.rint(place)
    if np.abs(place - number).max() > 0.1:
        raise ToolError(
            f"The {name} coordinates are not regular; use an interpolation, such as"
            ' "Inverse distance weighting", for points'
        )
    return low, size, number.astype(np.int64)


@tools.tool(
    "xyz_to_raster",
    "XYZ to raster",
    inputs=[
        Port(
            "file",
            "file",
            help="Text file (.xyz, .txt, .csv, .asc or .dat) with x, y and a value in"
            " each line",
        )
    ],
    outputs=[RESULT],
    params=[
        Param("crs", "crs", help="Coordinate system of the coordinates"),
        Param(
            "cell_size",
            "number",
            None,
            minimum=0,
            help="Distance between the points, in units of the coordinate system; found"
            " out if empty",
        ),
        Param(
            "empty_value",
            "number",
            None,
            help="Value that means no data in the file",
        ),
    ],
)
def xyz_to_raster(
    context: RunContext,
    file: File,
    crs: int | str,
    cell_size: float | None,
    empty_value: float | None,
) -> Raster:
    """Turn a text file with a regular grid of points into a raster.

    The first three numbers of each line are x, y and the value; there can be a line
    with names before. Numbers are separated by spaces, tabs, commas or semicolons; with
    semicolons or tabs, decimals can have a comma. The order of the lines does not
    matter, and places without a line are empty.

    The points are the middle of the cells. They must be regular: use an interpolation
    for others. At most 10 million lines.
    """
    path = local_path(file, (".xyz", ".txt", ".csv", ".asc", ".dat"))
    system = read_crs(crs)
    if cell_size == 0:
        raise ToolError("cell_size: must be above 0")
    sign, skip = _sniff(path)
    try:
        table = np.loadtxt(
            _lines(path, skip, sign, context),
            delimiter=sign,
            usecols=(0, 1, 2),
            max_rows=_MOST_ROWS + 1,
            ndmin=2,
        )
    except (ValueError, IndexError) as exc:
        reason = " ".join(str(exc).split())
        raise ToolError(f"The file cannot be read: {reason}") from exc
    if len(table) > _MOST_ROWS:
        raise ToolError(f"The file has more than {_MOST_ROWS:,} lines")
    context.progress(0.4)
    xs, ys, values = table.T
    if not np.isfinite(table[:, :2]).all():
        raise ToolError("The file has lines without coordinates")
    west, dx, column = _axis(xs, cell_size, "x")
    south, dy, up = _axis(ys, cell_size, "y")
    # One row or column has no step of its own.
    dx = dy if math.isnan(dx) else dx
    dy = dx if math.isnan(dy) else dy
    if math.isnan(dx):
        raise ToolError("The file has only one place; enter the cell size")
    width, height = int(column.max()) + 1, int(up.max()) + 1
    grid = Grid(
        system,
        Affine(dx, 0, west - dx / 2, 0, -dy, south + (height - 0.5) * dy),
        width,
        height,
    )
    grid.limit(IN_MEMORY, "The points are too far apart for a regular grid")
    row = height - 1 - up
    cells = np.full((height, width), np.nan)
    cells[row, column] = values
    count = len(np.unique(row * width + column))
    if count < len(values):
        context.log(
            f"{len(values) - count:,} places are listed more than once; the last value"
            " is used",
            "warning",
        )
    if empty_value is not None:
        cells[cells == empty_value] = np.nan
    if np.isnan(cells).all():
        raise ToolError("The file has no values")
    context.log(
        f"{width} x {height} cells of {dx:.10g} x {dy:.10g};"
        f" {width * height - count:,} without a line"
    )
    layout = Layout("float32" if _fits_32_bit(cells[~np.isnan(cells)]) else "float64")
    return write_array(
        Workspace.of(context),
        context,
        grid,
        layout,
        cells,
        Path(file.name or path.name).stem,
    )


def _fits_32_bit(values: Cells) -> bool:
    """Whether numbers have at most 7 digits, which a decimal of 32 bit keeps."""
    size = np.abs(values[values != 0])
    if not size.size:
        return True
    if size.max() > 1e30 or size.min() < 1e-30:
        return False
    scale = 10.0 ** (6 - np.floor(np.log10(size)))
    moved = size * scale
    return bool((np.abs(moved - np.rint(moved)) < 1e-6).all())


# --- position


SUFFIXES = {
    "TIFF (.tfw)": ".tfw",
    "PNG (.pgw)": ".pgw",
    "JPEG (.jgw)": ".jgw",
    "other (.wld)": ".wld",
}


@tools.tool(
    "world_file",
    "World file",
    inputs=[RASTER],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "kind",
            "choice",
            "TIFF (.tfw)",
            choices=tuple(SUFFIXES),
            help="The ending depends on the picture that the file is for",
        ),
        Param(
            "with_system",
            "boolean",
            True,
            help="Add a .prj file with the coordinate system; you get a zip file",
        ),
    ],
)
def world_file(
    context: RunContext, raster: Raster, kind: str, with_system: bool
) -> File:
    """Write the position of a raster to a small text file.

    Pictures such as PNG or JPEG cannot hold a position. Programs find it in a world
    file with the same name next to the picture. It has six lines: the width of a cell,
    two numbers for rotated rasters, the height as a negative number, and x and y of the
    middle of the upper left cell.
    """
    ws = Workspace.of(context)
    try:
        with rasterio.open(raster.path) as source:
            t, crs = source.transform, source.crs
    except RasterioError as exc:
        raise ToolError(f"The raster cannot be read: {exc}") from exc
    x, y = t.c + (t.a + t.b) / 2, t.f + (t.d + t.e) / 2
    text = "".join(f"{value!r}\n" for value in (t.a, t.d, t.b, t.e, x, y))
    stem = file_stem(raster.name or "raster")
    suffix = SUFFIXES[kind]
    if not with_system:
        path = ws.new_file(suffix)
        path.write_text(text, encoding="ascii")
        return File(path, stem + suffix)
    if crs is None:
        raise ToolError("The raster has no coordinate system")
    path = ws.new_file(".zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(stem + suffix, text)
        archive.writestr(stem + ".prj", _prj(crs))
    return File(path, stem + ".zip")


def _prj(crs: CRS) -> str:
    try:
        return crs.to_wkt(version="WKT1_ESRI")
    except RasterioError:
        return crs.to_wkt()


# --- cloud optimized


@tools.tool(
    "validate_cloud_optimized_geotiff",
    "Validate cloud optimized GeoTIFF",
    inputs=[RASTER],
    outputs=[REPORT],
)
def validate_cloud_optimized_geotiff(context: RunContext, raster: Raster) -> Report:
    """Check whether programs can read parts of a file quickly over the web.

    A cloud optimized GeoTIFF is divided into tiles, has smaller copies for viewing from
    afar, and describes all of them at the start of the file, with the data of the
    smallest copy first. The report lists what is wrong and what could be better. Use
    "Create cloud optimized GeoTIFF" to repair a file.
    """
    errors: list[str] = []
    warnings: list[str] = []
    levels = []
    try:
        with rasterio.open(raster.path) as source:
            driver = source.driver
            if driver != "GTiff":
                errors.append(f"The format is {driver}, not GeoTIFF")
            factors = source.overviews(1)
            large = max(source.width, source.height) > 512
            if source.files and any(name.endswith(".ovr") for name in source.files):
                errors.append("The smaller copies are in a file of their own (.ovr)")
            height, width = source.block_shapes[0]
            if large and width == source.width:
                errors.append("The raster is stored in rows, not tiles")
            if large and not factors:
                warnings.append("There are no smaller copies (overviews)")
            starts = []
            if driver == "GTiff":
                for number in range(-1, len(factors)):
                    ovr = None if number < 0 else number
                    starts.append(
                        tuple(
                            int(source.get_tag_item(tag, "TIFF", 1, ovr) or 0)
                            for tag in ("IFD_OFFSET", "BLOCK_OFFSET_0_0")
                        )
                    )
            levels.append([1, source.width, source.height, f"{width} x {height}"])
        for number, factor in enumerate(factors):
            with rasterio.open(raster.path, overview_level=number) as copy:
                height, width = copy.block_shapes[0]
                levels.append([factor, copy.width, copy.height, f"{width} x {height}"])
                if copy.width > 512 and width == copy.width:
                    errors.append(f"The copy 1/{factor} is stored in rows, not tiles")
    except RasterioError as exc:
        raise ToolError(f"The raster cannot be read: {exc}") from exc
    if starts:
        errors += _order_problems(starts, [1, *factors], raster.path)
    tables = [ReportTable("Copies", ["1/", "Columns", "Rows", "Block"], levels)]
    found = [["Error", text] for text in errors]
    found += [["Advice", text] for text in warnings]
    if found:
        tables.insert(0, ReportTable("Problems", ["Kind", "Problem"], found))
    return Report(
        {
            "Raster": raster.name,
            "Cloud optimized": "no" if errors else "yes",
            "Errors": len(errors),
            "Advice": len(warnings),
        },
        tables,
    )


def _order_problems(
    starts: list[tuple[int, ...]], factors: list[int], path: Path
) -> list[str]:
    """Check that descriptions come first, and the data of small copies before large."""
    problems = []
    first = starts[0][0]
    with path.open("rb") as file:
        head = file.read(first if first < 1000 else 16)
    # GDAL writes a few lines of text about the structure after the header.
    described = b"GDAL_STRUCTURAL_METADATA_SIZE" in head
    if first not in (8, 16) and not described:
        problems.append("The description of the raster is not at the start of the file")
    for (before, _), (after, _), factor in zip(
        starts, starts[1:], factors[1:], strict=False
    ):
        if after < before:
            problems.append(f"The description of the copy 1/{factor} is not in order")
    # Empty blocks have no place in the file.
    data = [(place, factor) for (_, place), factor in zip(starts, factors, strict=True)]
    data = [item for item in data if item[0]]
    for (large, factor), (small, smaller) in itertools.pairwise(data):
        if small > large:
            problems.append(
                f"The data of the copy 1/{smaller} comes after that of 1/{factor}"
            )
    if data and max(start for start, _ in starts) > min(place for place, _ in data):
        problems.append("Data comes before the descriptions of all copies")
    return problems
