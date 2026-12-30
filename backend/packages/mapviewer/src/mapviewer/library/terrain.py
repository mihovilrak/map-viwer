"""Terrain: slope and other measures of height models, contours and visibility."""

from __future__ import annotations

import csv
import math
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Report, ReportChart, ReportTable, Vector
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    YES_NO,
    Layout,
    named,
    open_all,
    open_raster,
    plain_band,
    read_points,
    read_tracks,
    store_shapes,
    write,
)
from mapviewer.library._raster_math import (
    Cells,
    Window,
    contour_levels,
    parse_number,
    split_list,
    visible,
)
from mapviewer.library.raster_conversion import cell_metres
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

HEIGHTS = Port("heights", "raster", help="Height model")
RESULT = Port("result", "raster")
FACTOR = Param(
    "height_factor",
    "number",
    1,
    minimum=-1e6,
    maximum=1e6,
    help="Turns heights into metres: 0.3048 if they are in feet; larger numbers"
    " exaggerate the relief",
)
_FILE = ["-co", "TILED=YES", "-co", "COMPRESS=DEFLATE", "-co", "BIGTIFF=IF_SAFER"]


def _gdaldem(
    context: RunContext,
    raster: Raster,
    band: int,
    mode: str,
    options: list[str],
    name: str,
    *,
    factor: float = 1.0,
    metric: bool = True,
) -> Raster:
    ws = Workspace.of(context)
    source, _ = plain_band(
        ws, _part(context, 0.6), raster, band, metric=metric, factor=factor
    )
    path = ws.new_file(".tif")
    ws.run_program(
        ["gdaldem", mode, str(source.path), str(path), "-q", *options, *_FILE],
        context,
    )
    source.path.unlink(missing_ok=True)
    return Raster(path, named(raster, name))


def _method(name: str) -> list[str]:
    """Return the options for an algorithm; the default is not passed on."""
    chosen = [] if name in ("Horn", "Riley") else ["-alg", name]
    return ["-compute_edges", *chosen]


def _part(context: RunContext, end: float) -> RunContext:
    """Return a context whose progress is the first part of the tool."""
    child = context.child("", lambda fraction: context.progress(end * fraction))
    child.source = context.source
    return child


ALGORITHM = Param(
    "method",
    "choice",
    "Horn",
    choices=("Horn", "ZevenbergenThorne"),
    help="Horn suits rough terrain, Zevenbergen and Thorne smooth terrain",
)


@tools.tool(
    "slope",
    "Slope",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "unit",
            "choice",
            "degrees",
            choices=("degrees", "percent"),
            help="100 percent is 45 degrees",
        ),
        FACTOR,
        ALGORITHM,
    ],
)
def slope(
    context: RunContext,
    heights: Raster,
    band: int,
    unit: str,
    height_factor: float,
    method: str,
) -> Raster:
    """Calculate how steep the terrain is.

    100 percent is the same as 45 degrees. Height models in degrees or Web Mercator
    are converted to the UTM zone in their middle, so that heights and distances have
    the same unit; the result stays in it.
    """
    options = ["-p"] if unit == "percent" else []
    return _gdaldem(
        context,
        heights,
        band,
        "slope",
        [*options, *_method(method)],
        "slope",
        factor=height_factor,
    )


@tools.tool(
    "aspect",
    "Aspect",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[BAND, ALGORITHM],
)
def aspect(context: RunContext, heights: Raster, band: int, method: str) -> Raster:
    """Calculate the direction that the slope faces, in degrees clockwise from north.

    0 is north, 90 east, 180 south, 270 west. Level cells have no direction and are
    empty. North is that of the coordinate system of the result: height models in
    degrees or Web Mercator are converted to the UTM zone in their middle.
    """
    return _gdaldem(
        context,
        heights,
        band,
        "aspect",
        _method(method),
        "aspect",
    )


def _sun(altitude: float) -> tuple[str, str]:
    """Return the options for the height of the light.

    Newer versions of GDAL refuse 0; a light a tiny bit higher gives the same cells.
    """
    return "-alt", repr(max(altitude, 1e-6))


@tools.tool(
    "hillshade",
    "Hillshade",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "direction",
            "number",
            315,
            minimum=0,
            maximum=360,
            help="Where the light comes from, in degrees: 0 is north, 90 east",
        ),
        Param(
            "altitude",
            "number",
            45,
            minimum=0,
            maximum=90,
            help="Height of the light above the horizon, in degrees",
        ),
        FACTOR,
    ],
)
def hillshade(
    context: RunContext,
    heights: Raster,
    band: int,
    direction: float,
    altitude: float,
    height_factor: float,
) -> Raster:
    """Create a shaded relief, as if the terrain was lit by a lamp.

    The result has values from 1 (dark) to 255 (bright). Shadows that mountains cast on
    other cells are not included. Height models in degrees or Web Mercator are converted
    to the UTM zone in their middle.
    """
    options = ["-compute_edges", "-az", repr(direction), *_sun(altitude)]
    return _gdaldem(
        context,
        heights,
        band,
        "hillshade",
        options,
        "hillshade",
        factor=height_factor,
    )


@tools.tool(
    "multidirectional_hillshade",
    "Multidirectional hillshade",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "altitude",
            "number",
            45,
            minimum=0,
            maximum=90,
            help="Height of the light above the horizon, in degrees",
        ),
        FACTOR,
    ],
)
def multidirectional_hillshade(
    context: RunContext,
    heights: Raster,
    band: int,
    altitude: float,
    height_factor: float,
) -> Raster:
    """Create a shaded relief that is lit from several sides at the same time.

    Slopes facing away from the main light in the north-west keep more detail than in a
    simple hillshade. The light comes from 225, 270, 315 and 360 degrees.
    """
    options = ["-compute_edges", "-multidirectional", *_sun(altitude)]
    return _gdaldem(
        context,
        heights,
        band,
        "hillshade",
        options,
        "hillshade",
        factor=height_factor,
    )


# Share of the range of heights, and red, green and blue.
RAMPS: dict[str, tuple[tuple[float, tuple[int, int, int]], ...]] = {
    "terrain": (
        (0, (38, 115, 77)),
        (0.2, (140, 180, 110)),
        (0.4, (235, 225, 165)),
        (0.65, (190, 140, 90)),
        (0.85, (140, 110, 100)),
        (1, (250, 250, 250)),
    ),
    "grey": ((0, (0, 0, 0)), (1, (255, 255, 255))),
    "viridis": (
        (0, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.5, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1, (253, 231, 37)),
    ),
    "blue to red": ((0, (33, 102, 172)), (0.5, (247, 247, 247)), (1, (178, 24, 43))),
}


def parse_colours(text: str) -> list[tuple[float, tuple[int, int, int]]]:
    """Read colours such as ``0=#1a9850; 500=#ffffbf``, sorted by value."""
    found = {}
    for part in split_list(text):
        value, equals, colour = part.partition("=")
        digits = colour.strip().removeprefix("#")
        if (
            not equals
            or len(digits) != 6
            or any(c not in "0123456789abcdefABCDEF" for c in digits)
        ):
            raise ToolError(f'"{part}" is not a colour; write for example 500=#ffcc00')
        red, green, blue = (int(digits[i : i + 2], 16) for i in (0, 2, 4))
        found[parse_number(value, "height")] = red, green, blue
    if len(found) < 2:
        raise ToolError(
            "Enter at least two colours, for example 0=#1a9850; 500=#ffffbf"
        )
    return sorted(found.items())


@tools.tool(
    "colour_relief",
    "Colour relief",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "ramp",
            "choice",
            "terrain",
            choices=tuple(RAMPS),
            help="Colours from the lowest to the highest value",
        ),
        Param(
            "colours",
            "text",
            "",
            help="Own colours instead of the ramp, with their heights:"
            " 0=#1a9850; 500=#ffffbf; 2000=#ffffff",
        ),
        Param(
            "steps",
            "boolean",
            False,
            help="Use the colour of the nearest height instead of mixing two colours",
        ),
    ],
)
def colour_relief(
    context: RunContext,
    heights: Raster,
    band: int,
    ramp: str,
    colours: str,
    steps: bool,
) -> Raster:
    """Colour a raster by its values.

    The result is an image with red, green, blue and alpha; empty cells are transparent.
    Values beyond the first and last colour get that colour. Works for any raster with
    amounts, not only for heights.
    """
    if colours.strip():
        table = parse_colours(colours)
    else:
        with open_raster(heights) as reader:
            totals = reader.totals(reader.check_band(band), context)
        if not totals.count:
            raise ToolError("The band has no cells with data")
        low = totals.minimum
        size = totals.maximum - low or 1.0
        table = [(low + share * size, colour) for share, colour in RAMPS[ramp]]
        context.log(f"Colours from {low:g} to {low + size:g}")
    ws = Workspace.of(context)
    path = ws.new_file(".txt")
    lines = [f"{value!r} {' '.join(map(str, c))} 255" for value, c in table]
    path.write_text("\n".join([*lines, "nv 0 0 0 0"]) + "\n", encoding="ascii")
    source, _ = plain_band(ws, _part(context, 0.6), heights, band)
    target = ws.new_file(".tif")
    options = ["-alpha", *(["-nearest_color_entry"] if steps else [])]
    ws.run_program(
        [
            "gdaldem",
            "color-relief",
            str(source.path),
            str(path),
            str(target),
            "-q",
            *options,
            *_FILE,
        ],
        context,
    )
    return Raster(target, named(heights, "colours"))


@tools.tool(
    "terrain_ruggedness_index",
    "Terrain ruggedness index",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "method",
            "choice",
            "Riley",
            choices=("Riley", "Wilson"),
            help="Riley, for land: square root of the sum of squared differences."
            " Wilson, for the sea floor: mean difference",
        ),
    ],
)
def terrain_ruggedness_index(
    context: RunContext, heights: Raster, band: int, method: str
) -> Raster:
    """Calculate how much each cell differs in height from its 8 neighbours.

    The result has the unit of the heights and depends on the cell size. It is
    calculated on the cells as they are, also in degrees.
    """
    return _gdaldem(
        context,
        heights,
        band,
        "TRI",
        _method(method),
        "ruggedness",
        metric=False,
    )


@tools.tool(
    "topographic_position_index",
    "Topographic position index",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[BAND],
)
def topographic_position_index(
    context: RunContext, heights: Raster, band: int
) -> Raster:
    """Subtract the mean height of the 8 neighbours from the height of each cell.

    Positive values are ridges and tops, negative ones valleys and pits. The result
    has the unit of the heights and depends on the cell size.
    """
    return _gdaldem(
        context, heights, band, "TPI", ["-compute_edges"], "position", metric=False
    )


@tools.tool(
    "roughness",
    "Roughness",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[BAND],
)
def roughness(context: RunContext, heights: Raster, band: int) -> Raster:
    """Calculate the largest height difference within 3 by 3 cells.

    The result has the unit of the heights and depends on the cell size.
    """
    return _gdaldem(
        context,
        heights,
        band,
        "roughness",
        ["-compute_edges"],
        "roughness",
        metric=False,
    )


# --- contours


INTERVAL = Param(
    "interval", "number", 10, minimum=1e-9, help="Height between two contours"
)
BASE = Param("base", "number", 0, help="Height of a contour from which to count")
_MAX_LEVELS = 5000


def _limits(
    context: RunContext, raster: Raster, band: int, interval: float
) -> tuple[float, float]:
    """Return the lowest and highest value, if there are not too many contours."""
    with open_raster(raster) as reader:
        totals = reader.totals(reader.check_band(band), context)
    if not totals.count:
        raise ToolError("The band has no cells with data")
    if (totals.maximum - totals.minimum) / interval > _MAX_LEVELS:
        raise ToolError(
            f"The values go from {totals.minimum:g} to {totals.maximum:g}: the interval"
            f" would give more than {_MAX_LEVELS} contours"
        )
    return totals.minimum, totals.maximum


def _contours(
    context: RunContext, raster: Raster, band: int, options: list[str]
) -> Iterator[dict[str, str]]:
    """Run ``gdal_contour`` and return its rows, with the geometry as WKT."""
    ws = Workspace.of(context)
    source, _ = plain_band(ws, _part(context, 0.4), raster, band)
    path = ws.new_file(".csv")
    ws.run_program(
        [
            "gdal_contour",
            "-q",
            "-f",
            "CSV",
            "-lco",
            "GEOMETRY=AS_WKT",
            *options,
            str(source.path),
            str(path),
        ],
        context,
    )
    context.progress(0.7)
    return _read_csv(path)


def _read_csv(path: Path) -> Iterator[dict[str, str]]:
    # One line can hold the whole geometry of a long contour.
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


@tools.tool(
    "contour_lines",
    "Contour lines",
    inputs=[HEIGHTS],
    outputs=[Port("result", "vector")],
    params=[BAND, INTERVAL, BASE],
)
def contour_lines(
    context: RunContext, heights: Raster, band: int, interval: float, base: float
) -> Vector:
    """Create lines of equal height.

    The height is in the field "height". Heights at a multiple of the interval, counted
    from the base, get a line. Noisy height models give ragged lines: smooth them first.
    """
    return contours(context, heights, band, interval, base, "height")


def contours(
    context: RunContext,
    raster: Raster,
    band: int,
    interval: float,
    base: float,
    field: str,
    *,
    between: tuple[float, float] = (-math.inf, math.inf),
) -> Vector:
    """Return lines of equal value, with the value in a field.

    Args:
        context: Context of the run.
        raster: The values.
        band: Number of the band.
        interval: Difference between two lines.
        base: Value of a line from which to count.
        field: Name of the field.
        between: Leave out lines with these values, and those beyond them.
    """
    _limits(context, raster, band, interval)
    offset = math.fmod(base, interval)
    options = ["-i", repr(interval), "-off", repr(offset), "-a", "height"]
    rows = _contours(context, raster, band, options)
    with open_raster(raster) as reader:
        crs = reader.grid.crs
    return store_shapes(
        Workspace.of(context),
        context,
        crs,
        [(field, "double precision")],
        (
            (row["WKT"], float(row["height"]))
            for row in rows
            if row["WKT"] and between[0] < float(row["height"]) < between[1]
        ),
        name=named(raster, "contours"),
    )


def contour_bands(
    context: RunContext, raster: Raster, band: int, levels: Sequence[float]
) -> Iterator[dict[str, str]]:
    """Return polygons between levels, as ``WKT``, ``lower`` and ``upper``."""
    # Not "-i": the last band would then end at the highest value and leave out the
    # cells that have it. "-fl" takes all numbers up to the next option.
    options = ["-fl", *map(repr, levels), "-p", "-amin", "lower", "-amax", "upper"]
    return _contours(context, raster, band, options)


@tools.tool(
    "contour_polygons",
    "Contour polygons",
    inputs=[HEIGHTS],
    outputs=[Port("result", "vector")],
    params=[BAND, INTERVAL, BASE],
)
def contour_polygons(
    context: RunContext, heights: Raster, band: int, interval: float, base: float
) -> Vector:
    """Create polygons for the bands between lines of equal height.

    The fields "lower" and "upper" hold the limits of each band. The lowest and highest
    band end at the lowest and highest value of the raster.
    """
    lowest, highest = _limits(context, heights, band, interval)
    levels = contour_levels(lowest, highest, interval, base)
    rows = contour_bands(context, heights, band, levels)
    with open_raster(heights) as reader:
        crs = reader.grid.crs
    return store_shapes(
        Workspace.of(context),
        context,
        crs,
        [("lower", "double precision"), ("upper", "double precision")],
        (
            (
                row["WKT"],
                max(float(row["lower"]), lowest),
                min(float(row["upper"]), highest),
            )
            for row in rows
            if row["WKT"]
        ),
        name=named(heights, "contour polygons"),
        shape="ST_MakeValid({})",
    )


# --- profiles


@tools.tool(
    "elevation_profile",
    "Elevation profile",
    inputs=[
        Port("lines", "vector", help="Up to 20 lines, such as paths"),
        HEIGHTS,
    ],
    outputs=[Port("result", "report")],
    params=[
        BAND,
        Param(
            "step",
            "number",
            None,
            minimum=0.001,
            help="Metres between two points; empty for the cell size, or 1/1000 of the"
            " line if that is longer",
        ),
    ],
)
def elevation_profile(
    context: RunContext, lines: Vector, heights: Raster, band: int, step: float | None
) -> Report:
    """Show the heights along lines as a chart.

    Heights are interpolated between cells. The report also has the length in metres,
    and how much each line climbs and falls in total; these grow with a smaller step,
    because more small bumps are counted. Select features to choose lines.
    """
    ws = Workspace.of(context)
    with open_raster(heights) as reader:
        reader.check_band(band)
        cell = cell_metres(reader)
        tracks = read_tracks(ws, context, lines, step or cell)
        if len(tracks) > 20:
            raise ToolError(f"{len(tracks)} lines are too many; select up to 20")
        if step is None:
            longest = max(float(track.distance[-1]) for track in tracks)
            if longest / 1000 > cell:
                tracks = read_tracks(ws, context, lines, longest / 1000)
        rows, charts = [], []
        for track in tracks:
            values = reader.at(band, *track.in_crs(reader.grid.crs), smooth=True)
            known = values[~np.isnan(values)]
            if not known.size:
                context.log(f"Line {track.fid} is outside of the heights", "warning")
                continue
            if known.size < values.size:
                context.log(f"Line {track.fid} has parts without heights", "warning")
            change = np.diff(values)
            rows.append(
                [
                    track.fid,
                    float(track.distance[-1]),
                    float(known.min()),
                    float(known.max()),
                    float(known.mean()),
                    float(np.nansum(np.where(change > 0, change, 0))),
                    float(np.nansum(np.where(change < 0, -change, 0))),
                ]
            )
            charts.append(
                ReportChart(
                    f"Line {track.fid}",
                    "scatter",
                    [round(d, 3) for d in track.distance.tolist()],
                    {"Height": [None if v != v else v for v in values.tolist()]},
                )
            )
    if not rows:
        raise ToolError("No line has heights")
    columns = [
        "Line",
        "Length (m)",
        "Lowest",
        "Highest",
        "Mean",
        "Total climb",
        "Total fall",
    ]
    return Report({"Lines": len(rows)}, [ReportTable("Lines", columns, rows)], charts)


@tools.tool(
    "canopy_height_model",
    "Canopy height model",
    inputs=[
        Port("surface", "raster", help="Surface model: tops of trees and buildings"),
        Port("ground", "raster", help="Terrain model: heights of the ground"),
    ],
    outputs=[RESULT],
    params=[
        Param("band", "integer", 1, minimum=1, help="Band of the surface model"),
        Param("ground_band", "integer", 1, minimum=1, help="Band of the terrain model"),
        Param(
            "negative_to_zero",
            "boolean",
            True,
            help="Set heights below the ground, which are errors, to 0",
        ),
    ],
)
def canopy_height_model(
    context: RunContext,
    surface: Raster,
    ground: Raster,
    band: int,
    ground_band: int,
    negative_to_zero: bool,
) -> Raster:
    """Subtract the ground from the surface: the height of trees and buildings.

    The result has the cells of the surface model; the ground is interpolated if its
    cells differ. Both need the same unit and height reference.
    """
    ws = Workspace.of(context)
    with open_all([surface, ground], context, "bilinear") as (top, bottom):
        top.check_band(band)
        bottom.check_band(ground_band)

        def part(window: Window) -> Cells:
            result = top.read(band, window).astype(np.float64)
            result -= bottom.read(ground_band, window)
            if negative_to_zero:
                result = np.where(result < 0, 0, result)
            return result

        return write(
            ws, context, top.grid, Layout(), part, name=named(surface, "canopy height")
        )


# --- visibility


EYE = Param(
    "observer_height",
    "number",
    1.7,
    minimum=0,
    help="Height of the eyes above the ground, in metres",
)
TARGET = Param(
    "target_height",
    "number",
    0,
    minimum=0,
    help="Height of what is looked at above the ground, in metres",
)


@tools.tool(
    "viewshed",
    "Viewshed",
    inputs=[Port("points", "vector", help="Up to 100 viewpoints"), HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        EYE,
        TARGET,
        Param(
            "maximum_distance",
            "number",
            10_000,
            minimum=1,
            maximum=1e8,
            help="How far to look, in metres",
        ),
        Param(
            "count",
            "boolean",
            False,
            help="Count the points that see each cell (cumulative viewshed), instead of"
            " telling only whether there is one",
        ),
    ],
)
def viewshed(
    context: RunContext,
    points: Vector,
    heights: Raster,
    band: int,
    observer_height: float,
    target_height: float,
    maximum_distance: float,
    count: bool,
) -> Raster:
    """Find the area that can be seen from at least one of the points.

    The result is 1 where the terrain is visible, 0 where it is hidden or too far
    away, and empty where there are no heights. It can also be the number of points
    from which a cell is visible. The curvature of the earth and normal refraction of
    light are included. Heights must be in metres. Height models in
    degrees or Web Mercator are converted to the UTM zone in their middle. Use a
    surface model if trees and buildings should block the view.
    """
    ws = Workspace.of(context)
    source, grid = plain_band(ws, _part(context, 0.3), heights, band, metric=True)
    grid.limit(400_000_000)
    found = read_points(ws, context, points, grid.crs)
    if len(found.fids) > 100:
        raise ToolError(f"{len(found.fids)} points are too many; select up to 100")
    seen = np.zeros((grid.height, grid.width), np.uint8)
    used = 0
    # The program reserves memory for the whole distance.
    diagonal = math.hypot(grid.width * grid.size[0], grid.height * grid.size[1])
    reach = min(maximum_distance, diagonal + 2 * max(grid.size))
    with open_raster(source) as reader:
        for number, cell in enumerate(found.cells(grid).tolist()):
            context.progress(0.3 + 0.6 * number / len(found.fids))
            fid = found.fids[number]
            row, column = divmod(cell, grid.width)
            here = (row, row + 1, column, column + 1)
            if cell < 0 or np.isnan(reader.read(1, here)).any():
                context.log(f"Point {fid} is not on a cell with a height", "warning")
                continue
            used += 1
            path = ws.new_file(".tif")
            ws.run_program(
                [
                    "gdal_viewshed",
                    "-q",
                    "-b",
                    "1",
                    "-ox",
                    repr(float(found.xs[number])),
                    "-oy",
                    repr(float(found.ys[number])),
                    "-oz",
                    repr(observer_height),
                    "-tz",
                    repr(target_height),
                    "-md",
                    repr(reach),
                    "-vv",
                    "1",
                    "-iv",
                    "0",
                    "-ov",
                    "0",
                    "-f",
                    "GTiff",
                    "-om",
                    "NORMAL",
                    str(source.path),
                    str(path),
                ],
                context,
            )
            with open_raster(Raster(path, "The viewshed")) as part:
                # The file only covers the surroundings of the point.
                area = grid.window_of(_middle(part.grid.bounds, grid.size))
                data = part.raw(part.grid.window)[0][0] == 1
                if area is None or data.shape != (
                    area[1] - area[0],
                    area[3] - area[2],
                ):
                    raise ToolError("gdal_viewshed returned an unexpected extent")
                top, left = max(0, row - 1), max(0, column - 1)
                before = seen[top : row + 2, left : column + 2].copy()
                seen[area[0] : area[1], area[2] : area[3]] += data
            # Nothing is between the point and the cells next to it, but some versions
            # of the program say that those above and below are hidden.
            next_to = seen[top : row + 2, left : column + 2]
            across = (np.arange(next_to.shape[1]) + left - column) * grid.size[0]
            down = (np.arange(next_to.shape[0]) + top - row) * grid.size[1]
            near = np.hypot(across, down[:, None]) <= reach
            next_to[:] = np.where(near, before + 1, next_to)
            path.unlink()
        if not used:
            raise ToolError("No point is on a cell with a height")

        def part_of_result(window: Window) -> tuple[Cells, Cells]:
            valid = ~np.isnan(reader.read(1, window))
            part = seen[window[0] : window[1], window[2] : window[3]]
            return part if count else part > 0, valid

        result = write(
            ws,
            context,
            grid,
            YES_NO,
            part_of_result,
            name=f"Viewshed of {points.name or 'points'}",
            start=0.9,
        )
    dx, dy = grid.size
    context.log(f"Visible: {np.count_nonzero(seen) * dx * dy / 1e6:,.3f} km²")
    return result


def _middle(
    bounds: tuple[float, float, float, float], size: tuple[float, float]
) -> tuple[float, float, float, float]:
    """Shrink a box by a tenth of a cell, so that rounding does not add cells."""
    dx, dy = size[0] / 10, size[1] / 10
    west, south, east, north = bounds
    return west + dx, south + dy, east - dx, north - dy


@tools.tool(
    "line_of_sight",
    "Line of sight",
    inputs=[
        Port("lines", "vector", help="Lines from the observer to the target"),
        HEIGHTS,
    ],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        EYE,
        TARGET,
        Param(
            "curvature",
            "boolean",
            True,
            help="Include the curvature of the earth and normal refraction of light",
        ),
    ],
)
def line_of_sight(
    context: RunContext,
    lines: Vector,
    heights: Raster,
    band: int,
    observer_height: float,
    target_height: float,
    curvature: bool,
) -> Vector:
    """Divide lines into parts that can be seen from their start, and hidden parts.

    The view goes straight from the first to the last point of a line; corners in
    between are ignored. The field "visible" tells whether a part is seen,
    "target_visible" whether the end is, and "distance" is that of the start of the
    part, in metres. Heights must be in metres. Parts without heights are left out.
    """
    ws = Workspace.of(context)
    rows: list[tuple[Any, ...]] = []
    with open_raster(heights) as reader:
        reader.check_band(band)
        step = cell_metres(reader)
        tracks = read_tracks(ws, context, lines, step, straight=True)
        for number, track in enumerate(tracks):
            context.progress(0.8 * number / len(tracks))
            track = track.through(reader.grid)
            ground = reader.at(band, *track.in_crs(reader.grid.crs), smooth=True)
            if np.isnan(ground[0]):
                context.log(f"Line {track.fid} does not start on a height", "warning")
                continue
            if np.isnan(ground).any():
                context.log(f"Line {track.fid} has parts without heights", "warning")
            seen = visible(
                track.distance, ground, observer_height, target_height, curvature
            )
            reached = None if np.isnan(ground[-1]) else bool(seen[-1])
            for first, last, clear in _stretches(seen, np.isnan(ground)):
                points = np.column_stack([track.xs, track.ys])[first : last + 1]
                rows.append(
                    (
                        {"type": "LineString", "coordinates": points.tolist()},
                        track.fid,
                        clear,
                        reached,
                        float(track.distance[first]),
                        float(track.distance[last] - track.distance[first]),
                    )
                )
    if not rows:
        raise ToolError("No line starts on a height")
    return store_shapes(
        ws,
        context,
        tracks[0].crs,
        [
            ("line", "integer"),
            ("visible", "boolean"),
            ("target_visible", "boolean"),
            ("distance", "double precision"),
            ("length", "double precision"),
        ],
        rows,
        name=f"{lines.name or 'Lines'} of sight",
    )


def _stretches(seen: Cells, unknown: Cells) -> Iterator[tuple[int, int, bool]]:
    """Return first and last point of each part, and whether it is visible.

    The piece between two points belongs to the farther one.
    """
    kind = np.where(unknown, 2, seen.astype(int))[1:]
    kind = np.where(unknown[:-1], 2, kind)
    starts = np.flatnonzero(np.diff(kind, prepend=-1))
    ends = np.append(starts[1:], len(kind))
    for first, last in zip(starts.tolist(), ends.tolist(), strict=True):
        if kind[first] != 2:
            yield first, last, bool(kind[first])
