"""Projections: find the system of a layer, or one that suits its area."""

from __future__ import annotations

import dataclasses
import math
import re

import numpy as np
import pyproj
from pyproj.database import query_crs_info
from pyproj.enums import PJType
from pyproj.exceptions import CRSError, ProjError

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportChart, ReportTable, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _systems as s
from mapviewer.library._raster_math import Cells
from mapviewer.library._shapes import LAYER
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port, tools

REPORT = Port("report", "report")

_SWAPPED = re.compile(r"\((N-E|N-zE|zE-N)\)$")
"""End of the names of systems that repeat another one with other axes."""
_REGIONAL = 10_000
"""Systems made for more square degrees than this are for continents or the world."""


MAX_SYSTEMS = 2500
"""Most systems to try, which takes about a minute; North America has 2,400."""


def _known(ws: Workspace) -> set[int]:
    """Return the EPSG codes that a layer can have."""
    with ws.connection() as conn:
        rows = conn.execute(
            "SELECT srid FROM spatial_ref_sys WHERE auth_name = 'EPSG'"
            " AND auth_srid = srid AND proj4text <> ''"
        ).fetchall()
    return {row[0] for row in rows}


def _systems(
    ws: Workspace, box: s.Box, kinds: list[PJType], *, margin: float, contains: bool
) -> dict[int, pyproj.CRS]:
    """Return the systems made for a place, by EPSG code.

    WGS 84 stands for the other systems in degrees for the whole earth. They are at
    most some metres apart, and there are many of them.
    """
    known = _known(ws)
    codes = {
        int(info.code)
        for info in query_crs_info("EPSG", kinds, box.area(margin), contains=contains)
        if info.type == PJType.PROJECTED_CRS
        or info.code == "4326"
        or info.area_of_use is None
        or info.area_of_use.east - info.area_of_use.west < 360
    }
    result = {}
    for code in sorted(codes & known):
        try:
            result[code] = s.usable(pyproj.CRS.from_epsg(code))
        except (CRSError, ToolError):  # the database can be newer
            continue
    return result


def _size(crs: pyproj.CRS) -> float:
    """Return the size of the area of a system, in square degrees."""
    area = crs.area_of_use
    if area is None:
        return 64_800
    width = area.east - area.west
    return (width + 360 if width < 0 else width) * (area.north - area.south)


def _depth(crs: pyproj.CRS, box: s.Box) -> float:
    """Return the degrees from a box to the nearest edge of the area of a system."""
    area = crs.area_of_use
    if area is None:
        return 0
    width = area.east - area.west
    width += 360 if width < 0 else 0
    west = (box.west - area.west) % 360
    east = width - west - (box.east - box.west)
    return min(west, east, box.south - area.south, area.north - box.north)


# --- the system that fits


@dataclasses.dataclass(slots=True, frozen=True)
class _Landing:
    """Where a layer would be if its coordinates were in some system.

    Attributes:
        code: EPSG code.
        crs: The system.
        box: Place of the layer.
        gap: Metres from there to where the layer should be.
        off: Metres between the middle of both.
        inside: Share of the layer in the area that the system is made for.
    """

    code: int
    crs: pyproj.CRS
    box: s.Box
    middle: tuple[float, float]
    gap: float
    off: float
    inside: float


def _groups(values: list[float], tolerance: float) -> list[int]:
    """Number values from the smallest; those that are about the same share one."""
    numbers = [0] * len(values)
    start, group = -math.inf, -1
    for index in sorted(range(len(values)), key=values.__getitem__):
        if values[index] > 1.2 * start + tolerance:
            start, group = values[index], group + 1
        numbers[index] = group
    return numbers


def _ranked(found: list[_Landing]) -> list[_Landing]:
    """Sort systems, the best first.

    Small differences say nothing if the layer is not exactly at the place. Among
    systems that fit alike, the usual ones come first: WGS 84 for degrees, newer
    datums, and systems for a small area.
    """
    gaps = _groups([item.gap for item in found], 10)
    offs = _groups([item.off for item in found], 1000)
    ranks = {
        item.code: (
            gap,
            item.inside < 0.5,
            off,
            item.crs.is_geographic and item.code != 4326,
            not s.is_modern(item.crs),
            _size(item.crs),
            item.code,
        )
        for item, gap, off in zip(found, gaps, offs, strict=True)
    }
    return sorted(found, key=lambda item: ranks[item.code])


def _land(
    code: int, crs: pyproj.CRS, places: s.Places, wanted: list[s.Box]
) -> _Landing | None:
    """Return where a layer would be in a system, if it can have the coordinates."""
    try:
        lon, lat = s.to_degrees(crs, places.xs, places.ys)
        mx, my = np.array([places.middle[0]]), np.array([places.middle[1]])
        middle_lon, middle_lat = s.to_degrees(crs, mx, my)
    except (ToolError, ProjError):
        return None
    good = np.isfinite(lat)
    box = s.box_of(lon, lat)
    if box is None or np.isnan(middle_lat[0]) or good.mean() < 0.95:
        return None
    middle = (float(middle_lon[0]), float(middle_lat[0]))
    smallest = min(
        wanted, key=lambda w: s.distance((w.west, w.south), (w.east, w.north))
    )
    return _Landing(
        code,
        crs,
        box,
        middle,
        max(box.distance(w) for w in wanted),
        s.distance(middle, smallest.middle),
        float(s.in_area(crs, lon[good], lat[good]).mean()),
    )


def _wanted(
    ws: Workspace,
    reference: Vector | None,
    longitude: float | None,
    latitude: float | None,
    extent: tuple[float, float, float, float] | None,
) -> list[s.Box]:
    """Return the places where the layer should be."""
    boxes = []
    if (longitude is None) != (latitude is None):
        raise ToolError("Enter both the longitude and the latitude of the known point")
    if longitude is not None and latitude is not None:
        boxes.append(s.Box(longitude, latitude, longitude, latitude))
    if extent is not None:
        west, south, east, north = extent
        web = pyproj.CRS.from_epsg(WEB_SRID)
        lon, lat = s.to_degrees(web, np.array([west, east]), np.array([south, north]))
        if not np.isfinite(lat).all():
            raise ToolError("The extent is not on the map")
        # Longitudes start again at 180 degrees; the extent may cross that.
        width = min(360.0, (east - west) / 20037508.342789244 * 180)
        boxes.append(
            s.Box(float(lon[0]), float(lat[0]), float(lon[0]) + width, float(lat[1]))
        )
    if reference is not None:
        places = s.places_of(ws, reference)
        crs = s.system_of(ws, reference.srid)
        box = s.box_of(*s.to_degrees(crs, places.xs, places.ys))
        if box is None:
            raise ToolError("The reference layer is not at a place on the earth")
        boxes.append(box)
    if not boxes:
        raise ToolError(
            "Say where the data should be: with a reference layer, a known point or an"
            " extent"
        )
    return boxes


def _search(
    systems: dict[int, pyproj.CRS],
    places: s.Places,
    wanted: list[s.Box],
    within: float,
    context: RunContext,
) -> list[_Landing]:
    """Return the systems that put a layer near a place, the best first."""
    found = []
    for number, (code, crs) in enumerate(systems.items()):
        context.progress(0.1 + 0.4 * number / len(systems))
        landing = _land(code, crs, places, wanted)
        if landing is not None and landing.gap <= within:
            found.append(landing)
    return _ranked(found)


def _title(code: int, crs: pyproj.CRS) -> str:
    return f"EPSG:{code} ({crs.name})"


@tools.tool(
    "find_projection",
    "Find projection",
    inputs=[
        Port("layer", "vector", help="Layer at a wrong place"),
        Port(
            "reference",
            "vector",
            optional=True,
            help="Layer of the same area that is at the right place",
        ),
    ],
    outputs=[REPORT],
    params=[
        Param(
            "longitude",
            "number",
            None,
            minimum=-180,
            maximum=180,
            help="Of a known point in the layer, in degrees; west is negative",
        ),
        Param(
            "latitude",
            "number",
            None,
            minimum=-90,
            maximum=90,
            help="Of a known point in the layer, in degrees; south is negative",
        ),
        Param(
            "extent",
            "extent",
            None,
            help="Area on the map (EPSG:3857) where the layer should be",
        ),
        Param(
            "within",
            "number",
            50.0,
            minimum=0,
            maximum=5000,
            help="Kilometres that the layer may be away from there",
        ),
        Param(
            "limit",
            "integer",
            15,
            minimum=1,
            maximum=200,
            help="Most systems to list",
        ),
    ],
)
def find_projection(
    context: RunContext,
    layer: Vector,
    reference: Vector | None,
    longitude: float | None,
    latitude: float | None,
    extent: tuple[float, float, float, float] | None,
    within: float,
    limit: int,
) -> Report:
    """Find the coordinate system of a layer that is at a wrong place.

    Say where the data should be: with a reference layer, a known point, an extent, or
    several of them. The tool tries all systems with an EPSG code that are made for
    that area, and lists those in which the coordinates of the layer fall there. The
    system that is recorded for the layer now is ignored. EPSG:4326 stands for all
    systems in degrees that are made for the whole earth.

    The best comes first: nearest to the place, then in the area the system is made
    for, then with its middle nearest to the middle of the place. "Distance" is 0 if
    the layer touches the place. The smaller the place, the clearer the answer; a
    point in the middle of a small layer is best. Systems that differ only in their
    datum are some hundred metres apart or less, and only a map with details can
    tell them apart.

    If nothing fits, the tool also tries the coordinates with X and Y swapped. Correct
    the layer with "Assign vector projection" when you know the system.
    """
    ws = Workspace.of(context)
    wanted = _wanted(ws, reference, longitude, latitude, extent)
    places = s.places_of(ws, layer)
    margin = within / 111
    kinds = [PJType.PROJECTED_CRS]
    if max(np.abs(places.xs).max(), np.abs(places.ys).max()) <= 400:
        kinds.append(PJType.GEOGRAPHIC_2D_CRS)  # degrees, or grads
    systems: dict[int, pyproj.CRS] = {}
    for box in wanted:
        systems |= _systems(
            ws,
            box,
            kinds,
            margin=min(margin / max(0.1, math.cos(math.radians(box.north))), 180),
            contains=False,
        )
    if len(systems) > MAX_SYSTEMS:
        raise ToolError(
            f"{len(systems):,} systems are made for this place, which is too large to"
            " tell them apart; choose a smaller one, or a known point"
        )
    context.log(f"{len(systems)} systems are made for this area")
    found = _search(systems, places, wanted, within * 1000, context)
    swapped = False
    if not found:
        turned = s.Places(places.ys, places.xs, places.middle[::-1])
        found = _search(systems, turned, wanted, within * 1000, context)
        swapped = bool(found)
    values: dict[str, object] = {}
    values["Best system"] = _title(found[0].code, found[0].crs) if found else None
    if swapped:
        context.log(
            "The layer only fits if X and Y are swapped; swap them before you correct"
            " its coordinate system",
            "warning",
        )
        values["X and Y"] = "Swapped in the layer"
    if not found:
        context.log(
            "No system puts the layer near this place. Its coordinates can be from a"
            " local system, or in another unit",
            "warning",
        )
    values["Systems that fit"] = len(found)
    values["Place"] = "; ".join(str(box) for box in wanted)
    try:
        crs = s.system_of(ws, layer.srid)
        now = _land(layer.srid, crs, places, wanted)
        values["System now"] = _title(layer.srid, crs)
        values["Distance with that, in km"] = round(now.gap / 1000, 3) if now else None
    except ToolError:
        values["System now"] = "Not known"
    shown = found[:limit]
    return Report(
        values=values,
        tables=[
            ReportTable(
                "Systems that fit",
                [
                    "Code",
                    "Name",
                    "Made for",
                    "Distance (km)",
                    "Middle to middle (km)",
                    "In its area (%)",
                    "Longitude of the middle",
                    "Latitude of the middle",
                    "West",
                    "South",
                    "East",
                    "North",
                ],
                [
                    [
                        f"EPSG:{item.code}",
                        item.crs.name,
                        s.area_text(item.crs),
                        round(item.gap / 1000, 3),
                        round(item.off / 1000, 3),
                        round(100 * item.inside, 1),
                        *(round(v, 6) for v in item.middle),
                        *(round(v, 6) for v in dataclasses.astuple(item.box)),
                    ]
                    for item in shown
                ],
            )
        ],
        charts=[
            ReportChart(
                "Where the layer would be (longitude and latitude)",
                "scatter",
                [item.middle[0] for item in shown] + [box.middle[0] for box in wanted],
                {
                    "Middle of the layer in a system": [
                        *(item.middle[1] for item in shown),
                        *(None for _ in wanted),
                    ],
                    "Middle of the place": [
                        *(None for _ in shown),
                        *(box.middle[1] for box in wanted),
                    ],
                },
            )
        ]
        if shown
        else [],
    )


# --- a system that suits the area


@dataclasses.dataclass(slots=True, frozen=True)
class _Suitable:
    """A system and its largest errors in the area of a layer.

    Attributes:
        code: EPSG code.
        crs: The system.
        length: Largest error of lengths, as a share: 0.001 is 1 m in a kilometre.
        area: Largest error of areas, as a share.
        depth: Degrees from the layer to the edge of the area of the system.
    """

    code: int
    crs: pyproj.CRS
    length: float
    area: float
    depth: float

    @property
    def rank(self) -> tuple[float | bool, ...]:
        """For sorting, the best first.

        Errors count in steps of 10 cm per km. Among systems with about the same,
        the one whose area holds the layer most clearly is likely that of its country.
        """
        return (
            _size(self.crs) > _REGIONAL,
            math.floor(self.length * 10_000),
            not s.is_modern(self.crs),
            -round(self.depth, 1),
            _size(self.crs),
            -self.code,
        )

    @property
    def row(self) -> list[object]:
        """Values for the report."""
        return [
            f"EPSG:{self.code}",
            self.crs.name,
            s.area_text(self.crs),
            round(self.length * 100_000, 1),
            round(self.area * 100, 3),
        ]


def _errors(crs: pyproj.CRS, lon: Cells, lat: Cells) -> tuple[float, float] | None:
    """Return the largest errors of lengths and areas; ``None`` if not known."""
    try:
        factors = pyproj.Proj(crs).get_factors(lon, lat)
    except (ProjError, CRSError):
        return None
    scales = np.array([factors.tissot_semimajor, factors.tissot_semiminor], float)
    areas = np.asarray(factors.areal_scale, float)
    if not (np.isfinite(scales).all() and np.isfinite(areas).all()):
        return None
    return float(np.abs(scales - 1).max()), float(np.abs(areas - 1).max())


def _utm_code(box: s.Box) -> int | None:
    """Return the UTM zone in the middle of a box, if the box is not too wide."""
    lon, lat = box.middle
    if box.east - box.west > 12 or box.south < -80 or box.north > 84:
        return None
    zone = min(60, int((lon + 180) // 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone


@tools.tool(
    "best_local_projection",
    "Best local projection",
    inputs=[LAYER],
    outputs=[REPORT],
    params=[
        Param(
            "limit",
            "integer",
            15,
            minimum=1,
            maximum=200,
            help="Most systems to list in each table",
        )
    ],
)
def best_local_projection(context: RunContext, layer: Vector, limit: int) -> Report:
    """Suggest projected coordinate systems for the area of a layer.

    The first table has systems of countries and regions, the second one the UTM zones.
    All have an EPSG code, are in metres and are made for an area that holds the whole
    layer. Usually the national system of your country is the best choice, because
    other data for the same area has it too.

    No flat map is free of errors. The tables have the largest error of lengths and
    of areas in the layer: 40 cm per km means that a road of 1 km can be measured up to
    40 cm too long or too short in this system. Among systems with about the same
    error, newer ones come first, and those whose area reaches further around the
    layer. The areas are known only as rectangles, so systems of neighbouring
    countries can be listed too; check the column "Made for".

    The layer has to be at the right place; otherwise use "Find projection". Convert it
    with "Reproject vector".
    """
    ws = Workspace.of(context)
    source = s.system_of(ws, layer.srid)
    places = s.places_of(ws, layer)
    lon, lat = s.to_degrees(source, places.xs, places.ys)
    box = s.box_of(lon, lat)
    if box is None:
        raise ToolError(
            "The layer is not at a place on the earth, so its coordinate system is"
            ' wrong; "Find projection" can help'
        )
    good = np.isfinite(lat)
    lon, lat = lon[good], lat[good]
    systems = _systems(ws, box, [PJType.PROJECTED_CRS], margin=0, contains=True)
    utm = _utm_code(box)
    if utm is not None and utm not in systems:
        systems[utm] = pyproj.CRS.from_epsg(utm)
    context.progress(0.3)
    zones, others = [], []
    now: _Suitable | None = None
    for code, crs in {**systems, layer.srid: source}.items():
        context.check_cancelled()
        if not crs.is_projected:
            continue
        errors = _errors(crs, lon, lat)
        if errors is None:
            continue
        item = _Suitable(code, crs, *errors, _depth(crs, box))
        if code == layer.srid:
            now = item
        if (
            code not in systems
            or _SWAPPED.search(crs.name)
            or abs(crs.axis_info[0].unit_conversion_factor - 1) > 1e-9
        ):
            continue
        if "UTM zone" not in crs.name:
            others.append(item)
        elif s.is_modern(crs):
            zones.append(item)
    others.sort(key=lambda item: item.rank)
    if any(_size(item.crs) <= _REGIONAL for item in others):
        others = [item for item in others if _size(item.crs) <= _REGIONAL]
    # The zone of WGS 84 is the one that is known everywhere.
    zones.sort(key=lambda item: (item.code != utm, *item.rank))
    values: dict[str, object] = {"Place of the layer": str(box)}
    if others:
        values["Best system of a country or region"] = _title(
            others[0].code, others[0].crs
        )
    if zones:
        values["UTM zone"] = _title(zones[0].code, zones[0].crs)
    else:
        context.log("The layer is too wide or too near to a pole for a UTM zone")
    values["System now"] = _title(layer.srid, source)
    if now is not None:
        values["Error of lengths now, in cm per km"] = round(now.length * 100_000, 1)
        values["Error of areas now, in %"] = round(now.area * 100, 3)
    columns = [
        "Code",
        "Name",
        "Made for",
        "Error of lengths (cm per km)",
        "Error of areas (%)",
    ]
    return Report(
        values=values,
        tables=[
            ReportTable(
                "Systems of countries and regions",
                columns,
                [item.row for item in others[:limit]],
            ),
            ReportTable("UTM zones", columns, [item.row for item in zones[:limit]]),
        ],
    )
