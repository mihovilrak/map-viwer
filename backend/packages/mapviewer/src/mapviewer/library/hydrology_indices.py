"""Hydrology: erosion, runoff, and the depth and volume of water."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import MAX_NEW_ROWS, TABLE
from mapviewer.library._raster import (
    BAND,
    Grid,
    Layout,
    is_metric,
    named,
    open_all,
    open_raster,
    store_table,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._terrain import around, gradient, open_heights
from mapviewer.library.hydrology import HEIGHTS, RESULT
from mapviewer.library.raster_statistics import TOUCHED, _polygons, _progress, _Small
from mapviewer.library.terrain_tables import Parts, _zone
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

ACCUMULATION = Port("accumulation", "raster", help='Result of "Flow accumulation"')
SLOPE = Port("slope", "raster", help='Result of "Slope" in degrees')
UNIT = Param(
    "accumulation_unit",
    "choice",
    "cells",
    choices=("cells", "square metres"),
    help='Unit that was chosen for "Flow accumulation"',
)


def _drained(cells: Cells, unit: str, grid: Grid) -> Cells:
    """Return the area that drains through each cell, in square metres."""
    dx, dy = grid.size
    area = cells.astype(np.float64)
    return np.maximum(area * dx * dy if unit == "cells" else area, 0)


def _check_metric(grid: Grid) -> None:
    if not is_metric(grid.crs):
        raise ToolError("The accumulation must be in a system in metres")


def _with_slope(
    context: RunContext,
    accumulation: Raster,
    slope: Raster,
    unit: str,
    name: str,
    function: Callable[[Cells, Cells], Cells],
) -> Raster:
    """Calculate a raster from the drained area per metre of width and the slope."""
    with open_all([accumulation, slope], context, "bilinear") as (water, steep):
        grid = water.grid
        _check_metric(grid)
        width = math.sqrt(grid.size[0] * grid.size[1])

        def part(window: Window) -> Cells:
            area = _drained(water.read(water.bands[0], window), unit, grid) / width
            degrees = steep.read(steep.bands[0], window).astype(np.float64)
            return function(area, np.radians(np.clip(degrees, 0, 89.9)))

        return write(Workspace.of(context), context, grid, Layout(), part, name=name)


# --- erosion


@tools.tool(
    "stream_power_index",
    "Stream power index",
    inputs=[ACCUMULATION, SLOPE],
    outputs=[RESULT],
    params=[
        UNIT,
        Param(
            "logarithm",
            "boolean",
            False,
            help="Return the natural logarithm of the index plus 1, which is easier to"
            " show on a map",
        ),
    ],
)
def stream_power_index(
    context: RunContext,
    accumulation: Raster,
    slope: Raster,
    accumulation_unit: str,
    logarithm: bool,
) -> Raster:
    """Estimate how strongly flowing water can cut into the ground.

    The index is a * tan(slope), where a is the area that drains through a cell,
    divided by the cell width in metres (Moore, Grayson and Ladson, 1991). High values
    are places where gullies can begin. Level cells get 0. Make both inputs from the
    same height model.
    """

    def index(area: Cells, angle: Cells) -> Cells:
        power = area * np.tan(angle)
        return np.log1p(power) if logarithm else power

    return _with_slope(
        context, accumulation, slope, accumulation_unit, "Stream power index", index
    )


@tools.tool(
    "sediment_transport_index",
    "Sediment transport index",
    inputs=[ACCUMULATION, SLOPE],
    outputs=[RESULT],
    params=[
        UNIT,
        Param(
            "area_exponent",
            "number",
            0.4,
            minimum=0,
            maximum=2,
            help="How much the drained area counts; usually 0.4 to 0.6",
        ),
        Param(
            "slope_exponent",
            "number",
            1.3,
            minimum=0,
            maximum=3,
            help="How much the slope counts; usually 1.2 to 1.3",
        ),
    ],
)
def sediment_transport_index(
    context: RunContext,
    accumulation: Raster,
    slope: Raster,
    accumulation_unit: str,
    area_exponent: float,
    slope_exponent: float,
) -> Raster:
    """Estimate where water carries soil away, and where it settles.

    The index is (m + 1) * (a / 22.13)^m * (sin(slope) / 0.0896)^n, where a is the area
    that drains through a cell, divided by the cell width in metres (Moore and Burch,
    1986). Soil settles where the value gets lower downstream. For a slope of 22.13 m
    and 9 percent, it is about 1, apart from the factor m + 1. Make both inputs from the
    same height model.
    """

    def index(area: Cells, angle: Cells) -> Cells:
        return (
            (area_exponent + 1)
            * (area / 22.13) ** area_exponent
            * (np.sin(angle) / 0.0896) ** slope_exponent
        )

    return _with_slope(
        context,
        accumulation,
        slope,
        accumulation_unit,
        "Sediment transport index",
        index,
    )


@tools.tool(
    "slope_length_factor",
    "Slope length factor",
    inputs=[HEIGHTS, ACCUMULATION],
    outputs=[RESULT],
    params=[
        BAND,
        UNIT,
        Param(
            "maximum_length",
            "number",
            None,
            minimum=0.001,
            maximum=1e6,
            help="Longest slope in metres. Water flows in channels after some hundred"
            " metres, where the formula is not valid; without a limit, valleys get very"
            " high values",
        ),
    ],
)
def slope_length_factor(
    context: RunContext,
    heights: Raster,
    accumulation: Raster,
    band: int,
    accumulation_unit: str,
    maximum_length: float | None,
) -> Raster:
    """Calculate the LS factor of the soil loss equations USLE and RUSLE.

    It tells how much more soil is lost than on a slope of 22.13 m and 9 percent, which
    has the factor 1. Instead of the length of the slope, the area that drains through a
    cell is used (Desmet and Govers, 1996), with the exponent and the slope factor of
    McCool and others (1987, 1989).

    The heights must be in metres and be those of the accumulation. Fields, roads and
    ditches that stop the water are not known to the height model. Use the result in
    "Soil loss (RUSLE)".
    """
    with open_raster(accumulation) as water:
        grid = water.grid
        _check_metric(grid)
        with open_heights(context, heights, band, grid=grid) as ground:
            dx, dy = grid.size
            size = math.sqrt(dx * dy)

            def part(window: Window) -> Cells:
                drained = _drained(
                    water.read(water.bands[0], window), accumulation_unit, grid
                )
                p, q = gradient(around(ground.read(window, pad=1)), dx, dy)
                return ls_factor(drained, p, q, size, maximum_length)

            return write(
                Workspace.of(context),
                context,
                grid,
                Layout(),
                part,
                name=named(heights, "slope length factor"),
            )


def ls_factor(
    drained: Cells, p: Cells, q: Cells, size: float, longest: float | None
) -> Cells:
    """Return the factor for length and steepness.

    Args:
        drained: Square metres that drain through a cell, with the cell itself.
        p: Rise of the ground to the east.
        q: Rise to the north.
        size: Width of a cell in metres.
        longest: Longest slope in metres.
    """
    steep = np.hypot(p, q)
    sine = steep / np.sqrt(1 + steep * steep)
    ratio = (sine / 0.0896) / (3 * sine**0.8 + 0.56)
    m = ratio / (1 + ratio)
    # Length of a contour line in a cell, for a width of 1; 1 on level ground.
    level = steep == 0
    across = np.where(level, 1, (np.abs(p) + np.abs(q)) / np.where(level, 1, steep))
    above = np.maximum(drained - size * size, 0)
    if longest is not None:
        above = np.minimum(above, max(longest - size, 0) * size)
    length = ((above + size * size) ** (m + 1) - above ** (m + 1)) / (
        size ** (m + 2) * across**m * 22.13**m
    )
    slope = np.where(steep < 0.09, 10.8 * sine + 0.03, 16.8 * sine - 0.5)
    return length * slope


def _factor(name: str, what: str) -> Port:
    return Port(name, "raster", optional=True, help=what)


def _value(name: str, what: str) -> Param:
    return Param(
        name,
        "number",
        1,
        minimum=0,
        maximum=1e9,
        help=f"{what}, for the whole area; used if there is no raster for it",
    )


@tools.tool(
    "soil_loss_rusle",
    "Soil loss (RUSLE)",
    inputs=[
        Port(
            "slope_length",
            "raster",
            help='LS factor, the result of "Slope length factor"; its cells are used',
        ),
        _factor("rainfall", "R factor: erosive force of the rain"),
        _factor("soil", "K factor: how easily the soil is washed away"),
        _factor("cover", "C factor: from 0 for a closed cover to 1 for bare soil"),
        _factor("practice", "P factor: protection such as terraces, from 0 to 1"),
    ],
    outputs=[RESULT],
    params=[
        _value("rainfall_value", "R factor"),
        _value("soil_value", "K factor"),
        _value("cover_value", "C factor"),
        _value("practice_value", "P factor"),
    ],
)
def soil_loss_rusle(
    context: RunContext,
    slope_length: Raster,
    rainfall: Raster | None,
    soil: Raster | None,
    cover: Raster | None,
    practice: Raster | None,
    rainfall_value: float,
    soil_value: float,
    cover_value: float,
    practice_value: float,
) -> Raster:
    """Estimate how much soil rain washes away in a year.

    The result is R * K * LS * C * P, the revised universal soil loss equation (Renard
    and others, 1997). The unit follows from that of R and K: with R in MJ mm / (ha h
    year) and K in t ha h / (ha MJ mm), it is in tonnes per hectare and year.

    Each factor can be a raster or one number for the whole area; a factor of 1 has no
    effect. Make rasters for cover and practice with "Reclassify by table" from a land
    cover map. The equation is a long-term average for sheet and rill erosion; it does
    not include gullies, landslides, or soil that settles further down.
    """
    given = [
        (rainfall, rainfall_value, "R factor"),
        (soil, soil_value, "K factor"),
        (cover, cover_value, "C factor"),
        (practice, practice_value, "P factor"),
    ]
    rasters = [slope_length, *(raster for raster, _, _ in given if raster is not None)]
    names = ["LS factor", *(name for raster, _, name in given if raster is not None)]
    number = math.prod(value for raster, value, _ in given if raster is None)
    for raster, value, name in given:
        if raster is None:
            context.log(f"{name}: {value:g} everywhere")
    with open_all(rasters, context, "nearest") as readers:

        def part(window: Window) -> Cells:
            result = np.array(number, np.float64)
            for reader, name in zip(readers, names, strict=True):
                cells = reader.read(reader.bands[0], window).astype(np.float64)
                if (cells < 0).any():
                    raise ToolError(f"{reader.name}: the {name} cannot be below 0")
                result = result * cells
            return result

        return write(
            Workspace.of(context),
            context,
            readers[0].grid,
            Layout(),
            part,
            name="Soil loss",
        )


# --- runoff


@tools.tool(
    "runoff_curve_number",
    "Runoff (curve number)",
    inputs=[
        Port(
            "curve_numbers",
            "raster",
            help="Curve number of each cell, from 0 to 100: about 30 for forest on"
            " sand, 98 for asphalt. Make it from land cover and soil",
        ),
        Port(
            "rain",
            "raster",
            optional=True,
            help="Rain in millimetres, if it is not the same everywhere",
        ),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "rain_value",
            "number",
            50,
            minimum=0,
            maximum=1e5,
            help="Rain in millimetres for the whole area; used if there is no raster",
        ),
        Param(
            "moisture",
            "choice",
            "average",
            choices=("dry", "average", "wet"),
            help="How wet the soil is before the rain. Curve numbers in tables are for"
            " average soil",
        ),
        Param(
            "first_loss",
            "number",
            0.2,
            minimum=0,
            maximum=1,
            help="Share of what the soil can hold that is lost before any water runs"
            " off; usually 0.2, or 0.05 after newer studies",
        ),
    ],
)
def runoff_curve_number(
    context: RunContext,
    curve_numbers: Raster,
    rain: Raster | None,
    rain_value: float,
    moisture: str,
    first_loss: float,
) -> Raster:
    """Estimate how much of the rain of one storm runs off, in millimetres.

    This is the method of the US Soil Conservation Service (now NRCS). The soil can hold
    S = 25400 / CN - 254 millimetres. After a first loss of 0.2 S, the runoff is
    (rain - 0.2 S)² / (rain + 0.8 S).

    For dry and wet soil, the curve number is changed to 4.2 CN / (10 - 0.058 CN) and
    23 CN / (10 + 0.13 CN) (Chow, Maidment and Mays, 1988). The way of the water and the
    time it takes are not considered. Cells with the curve number 0 give no runoff.
    """
    rasters = [curve_numbers] if rain is None else [curve_numbers, rain]
    with open_all(rasters, context, "nearest") as readers:
        numbers = readers[0]

        def part(window: Window) -> Cells:
            cn = numbers.read(numbers.bands[0], window).astype(np.float64)
            if ((cn < 0) | (cn > 100)).any():
                raise ToolError(
                    f"{numbers.name} has values that are no curve numbers; they go from"
                    " 0 to 100"
                )
            water: Any = rain_value
            if rain is not None:
                water = readers[1].read(readers[1].bands[0], window).astype(np.float64)
                if (water < 0).any():
                    raise ToolError(f"{readers[1].name} has rain below 0")
            return runoff(cn, water, moisture, first_loss)

        return write(
            Workspace.of(context),
            context,
            numbers.grid,
            Layout(),
            part,
            name=named(curve_numbers, "runoff"),
        )


def runoff(cn: Cells, rain: Any, moisture: str, first_loss: float) -> Cells:
    """Return the runoff in millimetres for curve numbers from 0 to 100."""
    if moisture == "dry":
        cn = 4.2 * cn / (10 - 0.058 * cn)
    elif moisture == "wet":
        cn = 23 * cn / (10 + 0.13 * cn)
    none = cn <= 0
    store = np.where(none, 0, 25_400 / np.where(none, 1, cn) - 254)
    store = np.maximum(store, 0)
    more = np.maximum(rain - first_loss * store, 0)
    below = more + store
    result = more * more / np.where(below > 0, below, 1)
    return np.where(none, 0 * rain, result)


# --- water


@tools.tool(
    "flood_depth",
    "Flood depth",
    inputs=[
        HEIGHTS,
        Port(
            "water",
            "raster",
            optional=True,
            help="Height of the water surface, if it is not the same everywhere, such"
            " as the result of an interpolation between gauges",
        ),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "level",
            "number",
            None,
            minimum=-1e9,
            maximum=1e9,
            help="Height of the water surface for the whole area; needed if there is no"
            " raster for it",
        ),
        Param(
            "dry_cells",
            "choice",
            "empty",
            choices=("empty", "0"),
            help="Value of cells that are not under water",
        ),
    ],
)
def flood_depth(
    context: RunContext,
    heights: Raster,
    water: Raster | None,
    band: int,
    level: float | None,
    dry_cells: str,
) -> Raster:
    """Calculate how deep the water is over the ground.

    The result is the height of the water surface minus that of the ground, where this
    is above 0. Both need the same unit and height reference. The water surface is
    interpolated if its cells differ from those of the heights.

    Low areas behind a dam are under water here even if no water can get there. "Flood
    extent by water level" finds the area that is connected with a river or lake, and
    "Clip raster by mask layer" cuts the result with it.
    """
    if water is None and level is None:
        raise ToolError("Give the level of the water, or a raster with it")
    rasters = [heights] if water is None else [heights, water]
    with open_all(rasters, context, "bilinear") as readers:
        ground = readers[0]
        ground.check_band(band)

        def part(window: Window) -> Cells:
            cells = ground.read(band, window).astype(np.float64)
            surface: Any = level
            if water is not None:
                surface = readers[1].read(readers[1].bands[0], window)
            depth = surface - cells
            return np.where(depth <= 0, 0 if dry_cells == "0" else np.nan, depth)

        return write(
            Workspace.of(context),
            context,
            ground.grid,
            Layout(str(ground.float_type)),
            part,
            name=named(heights, "flood depth"),
        )


@tools.tool(
    "reservoir_volume_curve",
    "Reservoir volume curve",
    inputs=[
        HEIGHTS,
        Port(
            "zones",
            "vector",
            help="Polygons of the areas that can fill with water, such as a valley as"
            " far as the dam",
        ),
    ],
    outputs=[TABLE],
    params=[
        BAND,
        Param(
            "steps",
            "integer",
            20,
            minimum=1,
            maximum=1000,
            help="Number of equal steps from the lowest point to the highest level",
        ),
        Param(
            "highest_level",
            "number",
            None,
            minimum=-1e9,
            maximum=1e9,
            help="Highest water level, such as the top of the dam, in the unit of the"
            " heights; the highest point of the polygon if empty",
        ),
        TOUCHED,
    ],
)
def reservoir_volume_curve(
    context: RunContext,
    heights: Raster,
    zones: Vector,
    band: int,
    steps: int,
    highest_level: float | None,
    all_touched: bool,
) -> Table:
    """List how much water a reservoir holds at each level.

    The table has a row for each level, beginning at the lowest point:

    - ``zone``: id of the polygon
    - ``level``: height of the water surface
    - ``depth``: at the deepest place
    - ``area``: under water, in square metres
    - ``volume``: in cubic metres, for heights in metres

    All cells in the polygon below the level count, so a hollow counts even if a ridge
    separates it from the rest: draw the polygon so that there is none. "Flood extent by
    water level" gives the volume of a connected area for one level.
    """
    ws = Workspace.of(context)
    small = _Small()
    rows: list[tuple[Any, ...]] = []
    with open_raster(heights) as reader:
        reader.check_band(band)
        for shape in _progress(ws, context, zones, _polygons(ws, zones, reader)):
            parts = _zone(reader, band, shape, small, all_touched)
            found = _filling(parts, steps, highest_level)
            if not found:
                context.log(
                    f"Polygon {shape.fid} has no cells below the highest level",
                    "warning",
                )
            rows.extend((shape.fid, *row) for row in found)
            if len(rows) > MAX_NEW_ROWS:
                raise ToolError("The table would be too long; use fewer steps")
    small.report(context)
    if not rows:
        raise ToolError("No polygon has cells below the highest level")
    return store_table(
        ws,
        [
            ("zone", "integer"),
            ("level", "double precision"),
            ("depth", "double precision"),
            ("area", "double precision"),
            ("volume", "double precision"),
        ],
        rows,
        name=f"{zones.name or 'Polygons'} volume curve",
    )


def _filling(
    parts: Parts, steps: int, highest: float | None
) -> list[tuple[float, float, float, float]]:
    """Return level, depth, area and volume for each step."""
    low, high = math.inf, -math.inf
    for values, _ in parts():
        if values.size:
            low = min(low, float(values.min()))
            high = max(high, float(values.max()))
    top = high if highest is None else highest
    if not low < top:
        return []
    levels = low + (top - low) * np.arange(steps + 1) / steps
    levels[-1] = top
    # Areas, and areas times height, of cells that each level is the first to cover.
    area, moment = np.zeros((2, steps + 2))
    for values, areas in parts():
        first = np.searchsorted(levels, values, side="right")
        area += np.bincount(first, weights=areas, minlength=steps + 2)
        above = values.astype(np.float64) - low
        moment += np.bincount(first, weights=areas * above, minlength=steps + 2)
    wet = np.cumsum(area)[: steps + 1]
    depths = levels - low
    volume = np.maximum(depths * wet - np.cumsum(moment)[: steps + 1], 0)
    return list(
        zip(
            levels.tolist(), depths.tolist(), wet.tolist(), volume.tolist(), strict=True
        )
    )
