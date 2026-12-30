"""Terrain: curvature, landforms and other measures of the shape of the ground."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library._classes import class_layout, log_classes
from mapviewer.library._images import trim
from mapviewer.library._raster import (
    BAND,
    IN_MEMORY,
    Layout,
    named,
    open_raster,
    part_of,
    store_shapes,
    write,
)
from mapviewer.library._raster_math import (
    Cells,
    Window,
    focal_count,
    focal_extreme,
    focal_mean,
    footprint,
    label_regions,
    window_sum,
)
from mapviewer.library._terrain import (
    LEVEL,
    around,
    gradient,
    open_heights,
    second_derivatives,
    terrain_filter,
)
from mapviewer.library.terrain import FACTOR, HEIGHTS, RAMPS, RESULT, colour_relief
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

_FEW_CELLS = "Cells on each side of the centre: 1 gives a window of 3 by 3 cells"


def _bend(cells: Cells, dx: float, dy: float, kind: str) -> Cells:
    """Return a curvature, in 1 per metre and above 0 where the ground is convex."""
    p, q, r, t, s = second_derivatives(around(cells), dx, dy)
    steep = p * p + q * q
    level = steep < LEVEL * LEVEL
    steep = np.where(level, 1, steep)
    if kind == PROFILE:
        above = p * p * r + 2 * p * q * s + q * q * t
        below = steep * (1 + steep) ** 1.5
    else:
        above = q * q * r - 2 * p * q * s + p * p * t
        below = steep**1.5 if kind == CONTOUR else steep * np.sqrt(1 + steep)
    result = np.where(level, 0, -above / below)
    return np.where(np.isnan(cells[1:-1, 1:-1]), np.nan, result)


PROFILE, CONTOUR, TANGENTIAL = "profile", "contour line", "tangential"


@tools.tool(
    "profile_curvature",
    "Profile curvature",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[BAND, FACTOR],
)
def profile_curvature(
    context: RunContext, heights: Raster, band: int, height_factor: float
) -> Raster:
    """Calculate how the ground bends in the direction of the slope.

    Values above 0 are convex: the slope gets steeper downhill and water flows faster.
    Values below 0 are concave: the slope gets flatter and material settles. The
    result is 1 divided by the radius of the bend in metres, so 0.01 is as round as a
    ball with a radius of 100 m. Other programs can use the opposite sign or values
    that are 100 times larger.

    A surface is fitted to 3 by 3 cells (Evans, 1980). Level cells get 0. Noise in the
    heights has a strong effect: smooth the height model first. Height models in
    degrees or Web Mercator are converted to the UTM zone in their middle.
    """
    return terrain_filter(
        context,
        heights,
        band,
        "profile curvature",
        lambda cells, dx, dy: _bend(cells, dx, dy, PROFILE),
        factor=height_factor,
        resampling="cubic",
    )


@tools.tool(
    "plan_curvature",
    "Plan curvature",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "kind",
            "choice",
            CONTOUR,
            choices=(CONTOUR, TANGENTIAL),
            help="Contour line: how the contour line through the cell bends."
            " Tangential: how the ground itself bends across the slope, which does not"
            " get very large on almost level ground",
        ),
        FACTOR,
    ],
)
def plan_curvature(
    context: RunContext, heights: Raster, band: int, kind: str, height_factor: float
) -> Raster:
    """Calculate how the ground bends across the slope.

    Values above 0 are convex: ridges and noses, where water spreads. Values below 0
    are concave: hollows and valleys, where water comes together. The result is 1
    divided by the radius of the bend in metres. Other programs can use the opposite
    sign or values that are 100 times larger.

    A surface is fitted to 3 by 3 cells (Evans, 1980). Level cells get 0. Noise in the
    heights has a strong effect: smooth the height model first. Height models in
    degrees or Web Mercator are converted to the UTM zone in their middle.
    """
    return terrain_filter(
        context,
        heights,
        band,
        "plan curvature",
        lambda cells, dx, dy: _bend(cells, dx, dy, kind),
        factor=height_factor,
        resampling="cubic",
    )


def _facing(cells: Cells, dx: float, dy: float) -> tuple[Cells, Cells, Cells]:
    """Return the direction that each cell faces, as a vector of length 1.

    Returns:
        How far it points to the east, to the north and up.
    """
    p, q = gradient(around(cells), dx, dy)
    up = 1 / np.sqrt(1 + p * p + q * q)
    empty = np.isnan(cells[1:-1, 1:-1])
    return (
        np.where(empty, np.nan, -p * up),
        np.where(empty, np.nan, -q * up),
        np.where(empty, np.nan, up),
    )


@tools.tool(
    "vector_ruggedness_measure",
    "Vector ruggedness measure",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param("radius", "integer", 1, minimum=1, maximum=100, help=_FEW_CELLS),
        FACTOR,
    ],
)
def vector_ruggedness_measure(
    context: RunContext, heights: Raster, band: int, radius: int, height_factor: float
) -> Raster:
    """Calculate how much the directions of the slopes differ around each cell.

    The result goes from 0, where all cells face the same way, to 1. An even slope
    gets 0 however steep it is; this is the difference to other measures of
    ruggedness. Natural terrain mostly has values below 0.5. The formula is that of
    Sappington, Longshore and Thompson (2007): 1 minus the length of the mean of all
    vectors that stand upright on the cells in the window.

    Height models in degrees or Web Mercator are converted to the UTM zone in their
    middle.
    """
    halves = footprint(radius, "square")

    def rugged(cells: Cells, dx: float, dy: float) -> Cells:
        parts = _facing(cells, dx, dy)
        empty = np.isnan(parts[0])
        count = np.maximum(window_sum(~empty, halves), 1)
        length = np.sqrt(
            sum(window_sum(np.where(empty, 0, part), halves) ** 2 for part in parts)
        )
        result = 1 - length / count
        # Even slopes are exactly 0, not a rounding error.
        result = np.where(result < 1e-12, 0, result)
        return trim(np.where(empty, np.nan, result), radius)

    return terrain_filter(
        context,
        heights,
        band,
        "vector ruggedness",
        rugged,
        reach=radius + 1,
        factor=height_factor,
    )


@tools.tool(
    "northness_and_eastness",
    "Northness and eastness",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "weight_by_slope",
            "boolean",
            False,
            help="Multiply both by the sine of the slope, so that gentle slopes, whose"
            " direction matters less, get values near 0",
        ),
        FACTOR,
    ],
)
def northness_and_eastness(
    context: RunContext,
    heights: Raster,
    band: int,
    weight_by_slope: bool,
    height_factor: float,
) -> Raster:
    """Turn the direction of slopes into two numbers that can be averaged.

    The aspect jumps from 360 to 0 degrees in the north, which statistics and models
    cannot handle. The first band of the result is the northness: 1 for slopes facing
    north, -1 for south. The second is the eastness: 1 for east, -1 for west. Level
    cells get 0 in both.

    North is that of the coordinate system of the result: height models in degrees or
    Web Mercator are converted to the UTM zone in their middle.
    """

    def directions(cells: Cells, dx: float, dy: float) -> Cells:
        p, q = gradient(around(cells), dx, dy)
        steep = np.hypot(p, q)
        length = np.sqrt(1 + steep * steep) if weight_by_slope else steep
        length = np.where(steep < LEVEL, np.inf, length)
        found = np.stack([-q / length, -p / length]) + 0.0
        return np.where(np.isnan(cells[1:-1, 1:-1]), np.nan, found)

    return terrain_filter(
        context,
        heights,
        band,
        "northness and eastness",
        directions,
        factor=height_factor,
        layout=Layout(descriptions=("northness", "eastness")),
    )


_CIRCLE = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


@tools.tool(
    "surface_area_ratio",
    "Surface area ratio",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "unit",
            "choice",
            "ratio",
            choices=("ratio", "square metres"),
            help="Surface divided by the flat area, or the surface of each cell",
        ),
        FACTOR,
    ],
)
def surface_area_ratio(
    context: RunContext, heights: Raster, band: int, unit: str, height_factor: float
) -> Raster:
    """Compare the true surface of the ground with its area on the map.

    1 is level ground; a slope of 45 degrees gets 1.41. Rough ground gets higher
    values than an even slope. After Jenness (2004), the surface of a cell consists of
    8 triangles between its centre and those of its neighbours.

    Height models in degrees or Web Mercator are converted to the UTM zone in their
    middle. "Raster surface volume" gives the total of a whole raster.
    """

    def surface(cells: Cells, dx: float, dy: float) -> Cells:
        near = around(cells)
        centre = near[0, 0]
        total = np.zeros(centre.shape)
        for step, following in zip(_CIRCLE, (*_CIRCLE[1:], _CIRCLE[0]), strict=True):
            # Half of the way to two neighbours, and the triangle between them.
            (x1, y1), (x2, y2) = (
                (right * dx / 2, -down * dy / 2) for down, right in (step, following)
            )
            z1, z2 = ((near[place] - centre) / 2 for place in (step, following))
            flat = x1 * y2 - x2 * y1
            total += (
                np.sqrt((y1 * z2 - y2 * z1) ** 2 + (x2 * z1 - x1 * z2) ** 2 + flat**2)
                / 2
            )
        return total if unit == "square metres" else total / (dx * dy)

    return terrain_filter(
        context, heights, band, "surface area", surface, factor=height_factor
    )


# --- landforms

POSITIONS = (
    "valley",
    "lower slope",
    "flat",
    "middle slope",
    "upper slope",
    "ridge",
)


@tools.tool(
    "topographic_position_classes",
    "Topographic position classes",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "radius",
            "integer",
            10,
            minimum=1,
            maximum=500,
            help="Size of the surroundings, in cells: small ones find small ridges and"
            " gullies, large ones mountains and valleys",
        ),
        Param(
            "flat_slope",
            "number",
            5,
            minimum=0,
            maximum=90,
            help="Slopes up to this many degrees are flat, if they are neither high"
            " nor low",
        ),
        FACTOR,
    ],
)
def topographic_position_classes(
    context: RunContext,
    heights: Raster,
    band: int,
    radius: int,
    flat_slope: float,
    height_factor: float,
) -> Raster:
    """Divide the terrain into valleys, slopes, flat areas and ridges.

    The height of each cell is compared with the mean of a circle around it. The
    differences are divided by their standard deviation in the whole raster (Weiss,
    2001):

    - 1 valley: below -1
    - 2 lower slope: from -1 to -0.5
    - 3 flat: from -0.5 to 0.5, and not steeper than the limit
    - 4 middle slope: from -0.5 to 0.5, and steeper
    - 5 upper slope: from 0.5 to 1
    - 6 ridge: above 1

    The classes depend on the raster as a whole, so they differ if it is cut out in
    another way. Near its edge, the circle is not complete and the classes are less
    certain. Height models in degrees or Web Mercator are converted to the UTM zone in
    their middle.
    """
    ws = Workspace.of(context)
    halves = footprint(radius, "circle")
    first = context.child("", lambda fraction: context.progress(0.6 * fraction))
    first.source = context.source

    def above(cells: Cells, _dx: float, _dy: float) -> Cells:
        difference = cells - focal_mean(cells, halves)
        # What is left on level ground is only rounding.
        difference[np.abs(difference) <= 1e-6 * np.abs(cells)] = 0
        return trim(difference, radius)

    position = terrain_filter(
        first,
        heights,
        band,
        "position",
        above,
        reach=radius,
        factor=height_factor,
        layout=Layout("float64"),
    )
    stored = class_layout(POSITIONS, name="position")
    with (
        open_raster(position) as reader,
        open_heights(context, heights, band, factor=height_factor) as ground,
    ):
        totals = reader.totals(1, context)
        if not totals.count:
            raise ToolError("The height model has no cells with data")
        spread = math.sqrt(totals.variance) or 1.0
        dx, dy = ground.grid.size
        limit = math.tan(math.radians(flat_slope)) if flat_slope < 90 else math.inf

        def classes(window: Window) -> Cells:
            score = reader.read(1, window) / spread
            steep = np.hypot(*gradient(around(ground.read(window, pad=1)), dx, dy))
            places = np.select(
                [score < -1, score < -0.5, score > 1, score > 0.5, steep <= limit],
                [0.0, 1.0, 5.0, 4.0, 2.0],
                3.0,
            )
            return stored.cells(np.where(np.isnan(score), np.nan, places))

        result = write(
            ws,
            context,
            ground.grid,
            stored.layout,
            classes,
            name=named(heights, "position classes"),
            start=0.6,
        )
    position.path.unlink()
    log_classes(context, POSITIONS, stored)
    return result


FORMS = (
    "flat",
    "summit",
    "ridge",
    "shoulder",
    "spur",
    "slope",
    "hollow",
    "footslope",
    "valley",
    "pit",
)
_FL, _PK, _RI, _SH, _SP, _SL, _HL, _FS, _VL, _PT = range(10)
FORM_TABLE = (
    (_FL, _FL, _FL, _FS, _FS, _VL, _VL, _VL, _PT),
    (_FL, _FL, _FS, _FS, _FS, _VL, _VL, _VL),
    (_FL, _SH, _SL, _SL, _HL, _HL, _VL),
    (_SH, _SH, _SL, _SL, _SL, _HL),
    (_SH, _SH, _SP, _SL, _SL),
    (_RI, _RI, _SP, _SP),
    (_RI, _RI, _RI),
    (_RI, _RI),
    (_PK,),
)
"""Landform by the number of directions in which the ground is lower (row) and higher
(column). Up and down swap the forms: the table is its own mirror image."""


@tools.tool(
    "geomorphons",
    "Geomorphons",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "distance",
            "number",
            500,
            minimum=0,
            maximum=1e7,
            help="How far to look, in metres; at least one cell. Larger landforms need"
            " a longer distance",
        ),
        Param(
            "flatness",
            "number",
            1,
            minimum=0,
            maximum=45,
            help="Slopes up to this many degrees count as level",
        ),
        FACTOR,
    ],
)
def geomorphons(
    context: RunContext,
    heights: Raster,
    band: int,
    distance: float,
    flatness: float,
    height_factor: float,
) -> Raster:
    """Find ten types of landforms: flat, summit, ridge, valley and others.

    From each cell, the tool looks in 8 directions and finds the highest and the lowest
    angle to the ground up to the distance. If the mean of both is above the flatness,
    the ground rises in this direction; below its negative, it falls. The number of
    directions in which it rises and falls gives the landform (Jasiewicz and
    Stepinski, 2013):

    1 flat, 2 summit, 3 ridge, 4 shoulder, 5 spur, 6 slope, 7 hollow, 8 footslope,
    9 valley, 10 pit.

    Directions without heights, such as beyond the edge, count as level. Height models
    in degrees or Web Mercator are converted to the UTM zone in their middle.
    """
    stored = class_layout(FORMS, name="landform")
    table = np.full((9, 9), np.nan)
    for row, forms in enumerate(FORM_TABLE):
        table[row, : len(forms)] = forms
    with open_heights(context, heights, band, factor=height_factor) as ground:
        grid = ground.grid
        dx, dy = grid.size
        most = max(grid.width, grid.height) - 1
        # Steps of a cell in each of the 8 directions.
        counts = {
            step: max(
                1, min(most, int(distance / math.hypot(step[0] * dy, step[1] * dx)))
            )
            for step in _CIRCLE
        }
        reach = max(counts.values())
        check_work(grid.cells * sum(counts.values()))

        def forms(window: Window) -> Cells:
            cells = ground.read(window, pad=reach)
            centre = trim(cells, reach)
            rows, columns = centre.shape
            rises, falls = np.zeros((2, rows, columns), np.int64)
            for (down, right), count in counts.items():
                length = math.hypot(down * dy, right * dx)
                highest = np.full(centre.shape, -np.inf)
                lowest = np.full(centre.shape, np.inf)
                for step in range(1, count + 1):
                    if step % 64 == 1:
                        context.check_cancelled()
                    top, left = reach + down * step, reach + right * step
                    near = cells[top : top + rows, left : left + columns]
                    rise = (near - centre) / (length * step)
                    np.fmax(highest, rise, out=highest)
                    np.fmin(lowest, rise, out=lowest)
                known = np.isfinite(highest)
                angle = np.zeros(centre.shape)
                angle[known] = np.degrees(
                    np.arctan(highest[known]) + np.arctan(lowest[known])
                )
                angle /= 2
                rises += angle > flatness
                falls += angle < -flatness
            return stored.cells(np.where(np.isnan(centre), np.nan, table[falls, rises]))

        result = write(
            Workspace.of(context),
            context,
            grid,
            stored.layout,
            forms,
            name=named(heights, "landforms"),
            size=1024,
        )
    log_classes(context, FORMS, stored)
    return result


MOST_WORK = 20_000_000_000
"""Most cells to look at, all together: about ten minutes."""


def check_work(cells: float) -> None:
    """Refuse to start what would take too long.

    Raises:
        ToolError: If too many cells have to be looked at.
    """
    if cells > MOST_WORK:
        raise ToolError(
            "This would take too long: choose a shorter distance, or give the raster"
            " larger cells first"
        )


# --- images


@tools.tool(
    "shaded_colour_relief",
    "Shaded colour relief",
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
        Param(
            "strength",
            "number",
            60,
            minimum=0,
            maximum=100,
            help="How dark slopes in the shade get, in percent: 0 leaves the colours"
            " as they are, 100 makes the darkest slopes black",
        ),
        FACTOR,
    ],
)
def shaded_colour_relief(
    context: RunContext,
    heights: Raster,
    band: int,
    ramp: str,
    colours: str,
    direction: float,
    altitude: float,
    strength: float,
    height_factor: float,
) -> Raster:
    """Colour a height model by height and shade it, in one image.

    The result is an image with red, green, blue and alpha; empty cells are
    transparent. The colours are those of "Colour relief", for the heights as they are;
    the factor only changes the shading. Shadows that mountains cast on other cells are
    not included. Height models in degrees or Web Mercator are converted to the UTM
    zone in their middle.
    """
    first = context.child("", lambda fraction: context.progress(0.5 * fraction))
    first.source = context.source
    coloured = colour_relief(
        heights, band=band, ramp=ramp, colours=colours, context=first
    )
    towards = math.radians(direction)
    high = math.radians(altitude)
    lamp = (
        math.sin(towards) * math.cos(high),
        math.cos(towards) * math.cos(high),
        math.sin(high),
    )
    with open_heights(context, heights, band, factor=height_factor) as ground:
        dx, dy = ground.grid.size
        with open_raster(coloured, ground.grid, "bilinear") as image:

            def part(window: Window) -> tuple[Cells, Cells]:
                facing = _facing(ground.read(window, pad=1), dx, dy)
                light = sum(
                    share * side for share, side in zip(lamp, facing, strict=True)
                )
                light = np.maximum(np.asarray(light), 0)
                shade = 1 - strength / 100 * (1 - light)
                data, valid = image.raw(window)
                known = valid[0] & ~np.isnan(shade)
                lit = np.where(known, data * np.where(known, shade, 0), 0)
                return lit, np.broadcast_to(known, data.shape)

            result = write(
                Workspace.of(context),
                context,
                ground.grid,
                Layout("uint8", None, True, ("", "", "")),
                part,
                name=named(heights, "shaded colours"),
                start=0.5,
            )
    coloured.path.unlink()
    return result


# --- points and objects

PEAKS, PITS, BOTH = "peaks", "pits", "both"


@tools.tool(
    "peaks_and_pits",
    "Peaks and pits",
    inputs=[HEIGHTS],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param(
            "kind",
            "choice",
            BOTH,
            choices=(BOTH, PEAKS, PITS),
            help="Highest points, lowest points, or both",
        ),
        Param(
            "radius",
            "integer",
            5,
            minimum=1,
            maximum=1000,
            help="A peak is the highest cell within this many cells",
        ),
        Param(
            "minimum_difference",
            "number",
            0,
            minimum=0,
            maximum=1e12,
            help="Leave out peaks that are not at least this much higher than the"
            " lowest cell within the radius, and pits in the same way; in the unit of"
            " the heights",
        ),
        Param(
            "at_edge",
            "boolean",
            False,
            help="Include cells at the edge of the raster or next to empty cells. The"
            " ground can go on rising there, so many of them are no real peaks",
        ),
    ],
)
def peaks_and_pits(
    context: RunContext,
    heights: Raster,
    band: int,
    kind: str,
    radius: int,
    minimum_difference: float,
    at_edge: bool,
) -> Vector:
    """Find the highest and lowest points of the surroundings.

    The result has a point in the middle of each cell that is higher or lower than all
    others within the radius. ``kind`` is "peak" or "pit", ``height`` the value of the
    cell and ``difference`` how much it is above the lowest or below the highest cell
    within the radius. Several cells of the same height that touch get one point, and
    level ground gets none. At most 50 million cells.
    """
    with open_heights(context, heights, band, metric=False) as ground:
        grid = ground.grid
        grid.limit(IN_MEMORY)
        cells = ground.read_all()
    tick = part_of(context, 0.1, 0.8)
    halves = footprint(radius, "circle")
    highest = focal_extreme(cells, halves, highest=True)
    tick(0.3)
    lowest = focal_extreme(cells, halves, highest=False)
    tick(0.6)
    valid = ~np.isnan(cells)
    level, count = label_regions(cells, valid, diagonal=True)
    tick(0.8)
    outside = np.pad(cells, 1, constant_values=np.nan)
    edge = focal_count(outside, footprint(1, "square"))[1:-1, 1:-1] < 9
    found: list[tuple[int, str, float, float]] = []
    for name, wanted, extreme, other in (
        ("peak", PEAKS, highest, lowest),
        ("pit", PITS, lowest, highest),
    ):
        if kind not in (BOTH, wanted):
            continue
        # All cells of a level area have to be the highest of their surroundings.
        bad = valid & (cells != extreme)
        if not at_edge:
            bad |= valid & edge
        good = np.bincount(level[bad], minlength=count + 1) == 0
        good[0] = False
        chosen = np.flatnonzero(good[level])
        if not chosen.size:
            continue
        group = level.ravel()[chosen]
        order = np.argsort(group, kind="stable")
        chosen, group = chosen[order], group[order]
        starts = np.flatnonzero(np.diff(group, prepend=0))
        away = np.abs(cells - other).ravel()
        for members in np.split(chosen, starts[1:]):
            context.check_cancelled()
            difference = float(away[members].max())
            if difference > 0 and difference >= minimum_difference:
                place = _middle_cell(members, grid.width)
                found.append((place, name, float(cells.ravel()[place]), difference))
    if not found:
        raise ToolError("No such points were found; choose a smaller radius")
    rows, columns = np.divmod(np.array([row[0] for row in found]), grid.width)
    xs, ys = grid.centres(rows, columns)
    points: list[tuple[Any, ...]] = [
        ((x, y), *row[1:])
        for x, y, row in zip(xs.tolist(), ys.tolist(), found, strict=True)
    ]
    context.log(f"{len(points):,} points")
    return store_shapes(
        Workspace.of(context),
        context,
        grid.crs,
        [
            ("kind", "text"),
            ("height", "double precision"),
            ("difference", "double precision"),
        ],
        points,
        name=named(heights, "peaks and pits" if kind == BOTH else kind),
    )


def _middle_cell(members: Cells, width: int) -> int:
    """Return the cell of a group that is nearest to its middle."""
    if members.size == 1:
        return int(members[0])
    rows, columns = np.divmod(members, width)
    away = (rows - rows.mean()) ** 2 + (columns - columns.mean()) ** 2
    return int(members[away.argmin()])


@tools.tool(
    "filter_terrain_model",
    "Filter terrain model",
    inputs=[Port("heights", "raster", help="Surface model with trees and buildings")],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "radius",
            "integer",
            10,
            minimum=1,
            maximum=100,
            help="How far to look for lower ground, in cells: more than half of the"
            " width of the largest building",
        ),
        Param(
            "slope",
            "number",
            20,
            minimum=0,
            maximum=89,
            help="Steepest slope of the ground, in degrees. If it is too low, hills"
            " are removed; if too high, low buildings are kept",
        ),
        Param(
            "tolerance",
            "number",
            0.3,
            minimum=0,
            maximum=1e6,
            help="Height differences up to this are always allowed, in the unit of the"
            " heights",
        ),
        FACTOR,
    ],
)
def filter_terrain_model(
    context: RunContext,
    heights: Raster,
    band: int,
    radius: int,
    slope: float,
    tolerance: float,
    height_factor: float,
) -> Raster:
    """Remove trees, buildings and other objects from a surface model.

    A cell is an object if there is a cell within the radius that is lower than the
    slope allows (Vosselman, 2000). Such cells become empty; fill them with "Fill
    nodata" to get a terrain model. The heights of the ground do not change.

    A single cell that is much too low, such as an error in the data, removes all
    ground around it: repair it first. Height models in degrees or Web Mercator are
    converted to the UTM zone in their middle.
    """
    halves = footprint(radius, "circle")
    rise = math.tan(math.radians(slope))
    allowance = tolerance * abs(height_factor)

    def ground(cells: Cells, dx: float, dy: float) -> Cells:
        centre = trim(cells, radius)
        rows, columns = centre.shape
        lowest = np.full(centre.shape, np.inf)
        for down, half in zip(range(-radius, radius + 1), halves, strict=True):
            context.check_cancelled()
            for right in range(-half, half + 1):
                top, left = radius + down, radius + right
                near = cells[top : top + rows, left : left + columns]
                allowed = near + rise * math.hypot(down * dy, right * dx)
                np.fmin(lowest, allowed, out=lowest)
        kept = centre <= lowest + allowance + 1e-9 * np.abs(centre)
        return np.where(kept, centre / height_factor, np.nan)

    if not height_factor:
        raise ToolError("The height factor must not be 0")
    with open_raster(heights) as reader:
        check_work(reader.grid.cells * sum(2 * half + 1 for half in halves))
        dtype = str(reader.float_type)
    return terrain_filter(
        context,
        heights,
        band,
        "without objects",
        ground,
        reach=radius,
        factor=height_factor,
        layout=Layout(dtype),
    )
