"""Terrain: the horizon, the visible sky, and light from the sun."""

from __future__ import annotations

import dataclasses
import datetime
import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np
from rasterio.crs import CRS

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library import _sun
from mapviewer.library._raster import (
    BAND,
    YES_NO,
    Grid,
    Layout,
    move_points,
    named,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._terrain import (
    Heights,
    Ray,
    around,
    check_work,
    gradient,
    horizon,
    open_heights,
)
from mapviewer.library.terrain import FACTOR, HEIGHTS, RESULT
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

FAR = Param(
    "maximum_distance",
    "number",
    5000,
    minimum=0,
    maximum=1e8,
    help="How far to look for mountains, in metres; at least one cell. Longer distances"
    " take more time",
)
DIRECTIONS = Param(
    "directions",
    "integer",
    16,
    minimum=4,
    maximum=360,
    help="In how many directions to look; more are more exact and take more time",
)
DATE = Param("date", "text", help="Day, such as 2026-06-21")
TIME_STEP = Param(
    "minutes",
    "number",
    30,
    minimum=1,
    maximum=240,
    help="The sun moves on in steps of this many minutes at most",
)


def _light(
    context: RunContext,
    raster: Raster,
    band: int,
    factor: float,
    rays: Callable[[Grid], Sequence[Ray]],
    name: str,
    function: Callable[
        [Cells, int, Sequence[Ray], Heights], Cells | tuple[Cells, Cells]
    ],
    *,
    layout: Layout | None = None,
    size: int = 1024,
    copies: int = 1,
) -> Raster:
    """Calculate a raster from the horizon around each cell, block by block.

    Args:
        context: The run.
        raster: The height model.
        band: Number of the band.
        factor: Turns the values into metres.
        rays: Returns the directions to look in.
        name: What was done, for the name of the result.
        function: Gets heights with more cells on each side, how many, the directions
            and the height model. Returns the cells.
        layout: How to store the result.
        size: Cells on each side of a block.
        copies: How often the function goes through the cells for something else.
    """
    with open_heights(context, raster, band, factor=factor) as heights:
        grid = heights.grid
        chosen = rays(grid)
        reach = max((ray.count for ray in chosen), default=1)
        check_work(grid.cells * (sum(ray.count for ray in chosen) + copies))

        def part(window: Window) -> Cells | tuple[Cells, Cells]:
            return function(heights.read(window, pad=reach), reach, chosen, heights)

        return write(
            Workspace.of(context),
            context,
            grid,
            layout or Layout(),
            part,
            name=named(raster, name),
            size=size,
        )


def _centre(cells: Cells, reach: int, margin: int = 0) -> Cells:
    cut = reach - margin
    return cells[cut : cells.shape[0] - cut, cut : cells.shape[1] - cut]


def _all_around(count: int, distance: float) -> Callable[[Grid], list[Ray]]:
    return lambda grid: [
        Ray.towards(math.tau * number / count, distance, grid)
        for number in range(count)
    ]


# --- horizon and sky


@tools.tool(
    "horizon_angle",
    "Horizon angle",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "direction",
            "number",
            180,
            minimum=0,
            maximum=360,
            help="Where to look, in degrees: 0 is north, 90 east",
        ),
        FAR,
        FACTOR,
    ],
)
def horizon_angle(
    context: RunContext,
    heights: Raster,
    band: int,
    direction: float,
    maximum_distance: float,
    height_factor: float,
) -> Raster:
    """Calculate how high the skyline is in a direction, in degrees.

    0 means that nothing on this side is higher than the cell. The ground beyond the
    edge of the raster is not known, so the raster should be larger than the area of
    interest. The curvature of the earth is not included; it lowers the skyline by 2 m
    in 5 km and by 8 m in 10 km.

    North is that of the coordinate system of the result: height models in degrees or
    Web Mercator are converted to the UTM zone in their middle.
    """

    def angle(cells: Cells, reach: int, rays: Sequence[Ray], _all: Heights) -> Cells:
        found = np.maximum(horizon(cells, reach, rays[0], context), 0)
        return _degrees(found, cells, reach)

    return _light(
        context,
        heights,
        band,
        height_factor,
        lambda grid: [Ray.towards(math.radians(direction), maximum_distance, grid)],
        "horizon",
        angle,
    )


def _degrees(tangents: Cells, cells: Cells, reach: int) -> Cells:
    empty = np.isnan(_centre(cells, reach))
    return np.where(empty, np.nan, np.degrees(np.arctan(tangents)))


@tools.tool(
    "sky_view_factor",
    "Sky view factor",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[BAND, DIRECTIONS, FAR, FACTOR],
)
def sky_view_factor(
    context: RunContext,
    heights: Raster,
    band: int,
    directions: int,
    maximum_distance: float,
    height_factor: float,
) -> Raster:
    """Calculate how much of the sky can be seen from each cell.

    1 is an open plain or a summit; narrow valleys and the foot of walls get lower
    values. The result is 1 minus the mean of the sines of the horizon angles (Zakšek,
    Oštir and Kokalj, 2011). It shows small landforms and ruins well, because it does
    not depend on the direction of the light. For that, a short distance such as 10
    cells is enough.

    Height models in degrees or Web Mercator are converted to the UTM zone in their
    middle.
    """

    def view(cells: Cells, reach: int, rays: Sequence[Ray], _all: Heights) -> Cells:
        hidden = np.zeros(_centre(cells, reach).shape)
        for ray in rays:
            tangent = np.maximum(horizon(cells, reach, ray, context), 0)
            hidden += tangent / np.sqrt(1 + tangent * tangent)
        empty = np.isnan(_centre(cells, reach))
        return np.where(empty, np.nan, 1 - hidden / len(rays))

    return _light(
        context,
        heights,
        band,
        height_factor,
        _all_around(directions, maximum_distance),
        "sky view",
        view,
    )


@tools.tool(
    "terrain_openness",
    "Terrain openness",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "kind",
            "choice",
            "above",
            choices=("above", "below"),
            help="Above the surface (positive openness): high on ridges. Below the"
            " surface (negative openness): high in valleys and pits",
        ),
        dataclasses.replace(DIRECTIONS, default=8),
        FAR,
        FACTOR,
    ],
)
def terrain_openness(
    context: RunContext,
    heights: Raster,
    band: int,
    kind: str,
    directions: int,
    maximum_distance: float,
    height_factor: float,
) -> Raster:
    """Calculate how exposed or enclosed each cell is, in degrees.

    From each cell, the tool looks in several directions and measures the angle between
    straight up and the skyline, or between straight down and the deepest line of sight
    below the ground. The result is the mean (Yokoyama, Shirasawa and Pike, 2002).
    Level ground and even slopes get 90; more than that is a ridge for the openness
    above, and a valley for that below.

    Directions without heights, such as beyond the edge, do not count. Height models in
    degrees or Web Mercator are converted to the UTM zone in their middle.
    """
    below = kind == "below"

    def mean(cells: Cells, reach: int, rays: Sequence[Ray], _all: Heights) -> Cells:
        shape = _centre(cells, reach).shape
        total, count = np.zeros(shape), np.zeros(shape)
        for ray in rays:
            tangent = horizon(cells, reach, ray, context, lowest=below)
            known = np.isfinite(tangent)
            angle = np.degrees(np.arctan(np.where(known, tangent, 0)))
            total += np.where(known, angle if below else -angle, 0)
            count += known
        result = 90 + total / np.maximum(count, 1)
        return np.where(np.isnan(_centre(cells, reach)), np.nan, result)

    return _light(
        context,
        heights,
        band,
        height_factor,
        _all_around(directions, maximum_distance),
        f"openness {kind}",
        mean,
    )


# --- sun


@dataclasses.dataclass(slots=True, frozen=True)
class Place:
    """The middle of a raster on the earth.

    Attributes:
        longitude: In degrees.
        latitude: In degrees.
        north: Direction of true north in the raster, in radians clockwise from its
            upper side.
    """

    longitude: float
    latitude: float
    north: float

    @classmethod
    def of(cls, grid: Grid) -> Place:
        """Return the place of a raster in a system in metres."""
        west, south, east, north = grid.bounds
        x, y = np.array([(west + east) / 2]), np.array([(south + north) / 2])
        earth = CRS.from_epsg(4326)
        [longitude], [latitude] = move_points(grid.crs, earth, x, y)
        if not (math.isfinite(longitude) and math.isfinite(latitude)):
            raise ToolError("The position of the raster on the earth is not clear")
        # A point a little further to the north, or to the south near the pole.
        step = 0.001 if latitude < 89 else -0.001
        [x2], [y2] = move_points(
            earth, grid.crs, np.array([longitude]), np.array([latitude + step])
        )
        angle = math.atan2((x2 - x[0]) * step, (y2 - y[0]) * step)
        return cls(float(longitude), float(latitude), angle)


@tools.tool(
    "cast_shadows",
    "Cast shadows",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        DATE,
        Param("time", "text", "12:00", help="Time of the day, such as 14:30"),
        Param(
            "utc_offset",
            "number",
            0,
            minimum=-12,
            maximum=14,
            help="Hours that the time is ahead of UTC: 1 for winter time in central"
            " Europe, 2 for summer time, -5 for New York in winter",
        ),
        FAR,
        FACTOR,
    ],
)
def cast_shadows(
    context: RunContext,
    heights: Raster,
    band: int,
    date: str,
    time: str,
    utc_offset: float,
    maximum_distance: float,
    height_factor: float,
) -> Raster:
    """Find the areas that lie in the shadow of terrain or buildings at a moment.

    The result is 1 in the shadow and 0 in the sun. Slopes that face away from the sun
    are in their own shadow. The log has the position of the sun.

    - The position is calculated for the middle of the raster, to about 0.02 degrees.
      The raster should not be wider than about 50 km.
    - Weather, the bending of light in the air and the curvature of the earth are not
      included.
    - Trees and buildings only cast shadows if the height model has them.
    - Mountains outside of the raster are not known.

    Height models in degrees or Web Mercator are converted to the UTM zone in their
    middle.
    """
    moment = datetime.datetime.combine(
        _sun.read_date(date), _sun.read_time(time), datetime.UTC
    ) - datetime.timedelta(hours=utc_offset)
    limit = 0.0

    def towards(grid: Grid) -> list[Ray]:
        nonlocal limit
        place = Place.of(grid)
        altitude, azimuth = _sun.position(moment, place.longitude, place.latitude)
        context.log(
            f"The sun is {math.degrees(altitude):.1f} degrees high, in the direction"
            f" {math.degrees(azimuth):.1f} degrees from north"
        )
        if altitude <= 0:
            raise ToolError(
                "The sun is below the horizon at this time; check the date, the time"
                " and the hours ahead of UTC"
            )
        limit = math.tan(altitude)
        return [Ray.towards(azimuth + place.north, maximum_distance, grid)]

    def dark(
        cells: Cells, reach: int, rays: Sequence[Ray], _all: Heights
    ) -> tuple[Cells, Cells]:
        found = horizon(cells, reach, rays[0], context)
        return found > limit * (1 + 1e-9), ~np.isnan(_centre(cells, reach))

    return _light(
        context,
        heights,
        band,
        height_factor,
        towards,
        "shadows",
        dark,
        layout=YES_NO,
    )


@tools.tool(
    "hours_of_sunlight",
    "Hours of sunlight",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[BAND, DATE, TIME_STEP, FAR, FACTOR],
)
def hours_of_sunlight(
    context: RunContext,
    heights: Raster,
    band: int,
    date: str,
    minutes: float,
    maximum_distance: float,
    height_factor: float,
) -> Raster:
    """Calculate for how many hours the sun shines on each cell on a day.

    The day from sunrise to sunset is divided into steps, and the shadows are
    calculated for the middle of each. The result is what a clear day would give:
    clouds and weather are not included. If the sun does not rise, all cells get 0.

    The sun is that of the middle of the raster. The bending of light in the air, which
    makes the day some minutes longer, and the curvature of the earth are not included.
    Mountains outside of the raster are not known. Height models in degrees or Web
    Mercator are converted to the UTM zone in their middle.
    """
    day = _sun.read_date(date)
    moments: list[_sun.Moment] = []

    def towards(grid: Grid) -> list[Ray]:
        place = Place.of(grid)
        moments.extend(_sun.daylight(day, place.longitude, place.latitude, minutes))
        whole = sum(moment.hours for moment in moments)
        context.log(f"The sun is above the horizon for {whole:.2f} hours")
        return [
            Ray.towards(moment.azimuth + place.north, maximum_distance, grid)
            for moment in moments
        ]

    def hours(cells: Cells, reach: int, rays: Sequence[Ray], _all: Heights) -> Cells:
        total = np.zeros(_centre(cells, reach).shape)
        for moment, ray in zip(moments, rays, strict=True):
            limit = math.tan(moment.altitude) * (1 + 1e-9)
            total += (horizon(cells, reach, ray, context) <= limit) * moment.hours
        return np.where(np.isnan(_centre(cells, reach)), np.nan, total)

    return _light(
        context,
        heights,
        band,
        height_factor,
        towards,
        "hours of sunlight",
        hours,
    )


_HORIZONS = 36
TOTAL, DIRECT, DIFFUSE = "total", "direct", "diffuse"


@tools.tool(
    "solar_radiation",
    "Solar radiation",
    inputs=[HEIGHTS],
    outputs=[RESULT],
    params=[
        BAND,
        dataclasses.replace(DATE, help="First day, such as 2026-01-01"),
        Param(
            "end_date",
            "text",
            "",
            help="Last day, such as 2026-12-31; empty for one day only",
        ),
        Param(
            "component",
            "choice",
            TOTAL,
            choices=(TOTAL, DIRECT, DIFFUSE),
            help="Light straight from the sun, light from the rest of the sky, or both",
        ),
        Param(
            "transmittance",
            "number",
            0.6,
            minimum=0.05,
            maximum=0.95,
            help="Share of the light that comes through the air if the sun is overhead:"
            " about 0.6 to 0.7 for a clear sky, less if there is haze",
        ),
        Param(
            "days",
            "integer",
            14,
            minimum=1,
            maximum=366,
            help="For long periods, one day in this many is calculated and stands for"
            " the others",
        ),
        TIME_STEP,
        FAR,
        FACTOR,
    ],
)
def solar_radiation(
    context: RunContext,
    heights: Raster,
    band: int,
    date: str,
    end_date: str,
    component: str,
    transmittance: float,
    days: int,
    minutes: float,
    maximum_distance: float,
    height_factor: float,
) -> Raster:
    """Calculate how much energy the sun brings to each cell in a day or a longer time.

    The result is in kilowatt hours per square metre of the ground, which can be a
    slope. It is what clear days would give: clouds and weather are not included, so
    real values are lower. Use it to compare places.

    - Direct light depends on the angle between the sun and the ground, on shadows and
      on the way through the air (Kasten and Young, 1989).
    - Diffuse light comes evenly from the part of the sky that can be seen, after Liu
      and Jordan (1960). Light that other slopes reflect is not included.
    - The horizon is calculated in 36 directions and interpolated between them.

    The sun is that of the middle of the raster. Mountains outside of the raster are not
    known. Height models in degrees or Web Mercator are converted to the UTM zone in
    their middle.
    """
    first = _sun.read_date(date)
    last = _sun.read_date(end_date) if end_date.strip() else first
    if last < first:
        raise ToolError("The last day must not be before the first one")
    if (last - first).days > 3660:
        raise ToolError("At most ten years are possible")
    parts = _periods(first, last, days)
    with open_heights(context, heights, band) as ground:
        place = Place.of(ground.grid)
    moments = [
        dataclasses.replace(moment, hours=moment.hours * count)
        for day, count in parts
        for moment in _sun.daylight(day, place.longitude, place.latitude, minutes)
    ]
    context.log(f"{len(parts)} days and {len(moments)} positions of the sun")

    def energy(cells: Cells, reach: int, rays: Sequence[Ray], ground: Heights) -> Cells:
        dx, dy = ground.grid.size
        near = _centre(cells, reach, margin=1)
        p, q = gradient(around(near), dx, dy)
        tangents = np.stack(
            [
                np.maximum(horizon(cells, reach, ray, context), 0).astype(np.float32)
                for ray in rays
            ]
        )
        sky = 1 - (tangents / np.sqrt(1 + tangents**2)).mean(axis=0, dtype=np.float64)
        total = np.zeros(sky.shape)
        for moment in moments:
            context.check_cancelled()
            beam, scattered = _sun.clear_sky(moment, transmittance)
            if component != DIRECT:
                total += scattered * moment.hours * sky
            if component != DIFFUSE:
                azimuth = (moment.azimuth + place.north) % math.tau
                at = azimuth / math.tau * _HORIZONS
                before = int(at) % _HORIZONS
                share = at - int(at)
                skyline = (1 - share) * tangents[before] + share * tangents[
                    (before + 1) % _HORIZONS
                ]
                lit = skyline <= math.tan(moment.altitude) * (1 + 1e-6)
                angle = _sun.facing(p, q, moment.altitude, azimuth)
                total += beam * moment.hours * lit * angle
        empty = np.isnan(_centre(cells, reach))
        return np.where(empty, np.nan, total / 1000)

    return _light(
        context,
        heights,
        band,
        height_factor,
        _all_around(_HORIZONS, maximum_distance),
        "solar radiation",
        energy,
        size=512,
        copies=5 * len(moments),
    )


def _periods(
    first: datetime.date, last: datetime.date, days: int
) -> list[tuple[datetime.date, int]]:
    """Divide a period, and return the middle day of each part and its days."""
    whole = (last - first).days + 1
    count = -(-whole // days)
    edges = [whole * number // count for number in range(count + 1)]
    return [
        (first + datetime.timedelta(days=(start + end - 1) // 2), end - start)
        for start, end in itertools.pairwise(edges)
    ]
