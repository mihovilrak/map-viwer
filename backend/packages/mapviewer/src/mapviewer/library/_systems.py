"""What the tools for coordinate systems have in common. Needs ``pyproj``.

Coordinates are always in the order x, y: east or longitude first, whatever order
the definition of a system gives. PostGIS and GDAL are used the same way.

Positions on the earth are longitude and latitude in WGS 84. Points that a system
can not show become NaN here; they never raise.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
import pyproj
from psycopg import sql
from pyproj.aoi import AreaOfInterest
from pyproj.exceptions import CRSError, ProjError
from pyproj.transformer import TransformerGroup

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._raster_math import Cells
from mapviewer.postgis import Workspace

WGS84 = pyproj.CRS.from_epsg(4326)
_GEOD = pyproj.Geod(ellps="WGS84")
_NEAR = 0.01
"""Degrees that a point may be off after it was moved there and back. Changes of the
datum are smaller, and results that make no sense are much further off."""
FARTHEST = 1e9
"""Coordinates are not larger than this. Some projections show the opposite pole at
numbers that are not infinite only because they are rounded."""
_PARTS = 5000
"""About so many parts of features are looked at to find where a layer is."""


# --- systems


def usable(crs: pyproj.CRS) -> pyproj.CRS:
    """Return the horizontal part of a system.

    Raises:
        ToolError: If it is not for maps, but for heights or the whole earth.
    """
    flat = crs
    if flat.is_compound:
        flat = flat.sub_crs_list[0]
    if flat.is_bound and flat.source_crs is not None:
        flat = flat.source_crs
    if not (flat.is_projected or flat.is_geographic):
        raise ToolError(
            f"{crs.name} is not a system for maps; choose a projected one, or one"
            " with longitude and latitude"
        )
    return flat


def read_system(value: int | str) -> pyproj.CRS:
    """Read a coordinate system that the user typed.

    Raises:
        ToolError: If it is not known or not for maps.
    """
    text = str(value).strip()
    try:
        crs = (
            pyproj.CRS.from_epsg(int(text))
            if text.isdecimal()
            else pyproj.CRS.from_user_input(text)
        )
    except CRSError:
        raise ToolError(f"Unknown coordinate system {text[:100]}") from None
    return usable(crs)


def system_of(ws: Workspace, srid: int) -> pyproj.CRS:
    """Return the definition of a system in the database.

    Raises:
        ToolError: If there is none that can be used for maps.
    """
    with ws.connection() as conn:
        row = conn.execute(
            "SELECT auth_name, auth_srid, srtext FROM spatial_ref_sys WHERE srid = %s",
            (srid,),
        ).fetchone()
    authority, code, text = row or (None, None, None)
    try:
        crs = pyproj.CRS.from_authority(authority or "EPSG", code or srid)
    except CRSError:
        try:
            crs = pyproj.CRS.from_user_input(text or "")
        except CRSError:
            raise ToolError(f"The coordinate system {srid} is not known") from None
    return usable(crs)


def degrees_per_unit(crs: pyproj.CRS) -> float:
    """Return the size of a unit of a geographic system, which may be in grads."""
    return math.degrees(crs.axis_info[0].unit_conversion_factor)


def is_modern(crs: pyproj.CRS) -> bool:
    """Whether positions differ from WGS 84 by at most about two metres.

    This is a guess from the ellipsoid; older systems have others.
    """
    ellipsoid = crs.ellipsoid
    return ellipsoid is not None and ellipsoid.name in ("GRS 1980", "WGS 84")


# --- moving coordinates


@functools.lru_cache(maxsize=1024)
def _transformer(source: pyproj.CRS, target: pyproj.CRS) -> pyproj.Transformer:
    """Return a conversion; making one takes much longer than using it."""
    return pyproj.Transformer.from_crs(source, target, always_xy=True)


def _moved(
    source: pyproj.CRS, target: pyproj.CRS, xs: Cells, ys: Cells
) -> tuple[Cells, Cells]:
    try:
        x, y = _transformer(source, target).transform(xs, ys)
    except (ProjError, CRSError):
        raise ToolError(
            f"There is no way to convert coordinates from {source.name} to"
            f" {target.name}"
        ) from None
    x, y = np.array(x, float), np.array(y, float)
    bad = ~(np.isfinite(x) & np.isfinite(y))
    x[bad] = y[bad] = np.nan
    return x, y


def to_degrees(crs: pyproj.CRS, xs: Cells, ys: Cells) -> tuple[Cells, Cells]:
    """Return longitude and latitude; NaN for coordinates the system can not have."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    lon, lat = _moved(crs, WGS84, xs, ys)
    bad = np.isnan(lat) | (np.abs(lat) > 90 + 1e-6)
    if crs.is_geographic:
        # Numbers can pass unchanged if the datum is the same.
        unit = degrees_per_unit(crs)
        bad |= (np.abs(xs) * unit > 360 + 1e-6) | (np.abs(ys) * unit > 90 + 1e-6)
    lon[bad] = lat[bad] = np.nan
    return lon, lat


def move(
    source: pyproj.CRS, target: pyproj.CRS, xs: Cells, ys: Cells
) -> tuple[Cells, Cells]:
    """Convert coordinates; NaN for points that the target can not show.

    Some projections return numbers for points far away that belong to another
    place, so the results are converted back and compared.
    """
    lon, lat = to_degrees(source, xs, ys)
    x, y = _moved(source, target, np.asarray(xs, float), np.asarray(ys, float))
    back_lon, back_lat = to_degrees(target, x, y)
    with np.errstate(invalid="ignore"):
        east = np.abs((back_lon - lon + 180) % 360 - 180) * np.cos(np.radians(lat))
        good = (np.abs(back_lat - lat) < _NEAR) & (east < _NEAR)
        good &= (np.abs(x) < FARTHEST) & (np.abs(y) < FARTHEST)
    x[~good] = y[~good] = np.nan
    return x, y


def accuracy(source: pyproj.CRS, target: pyproj.CRS, box: Box) -> float | None:
    """Return the accuracy of a conversion in metres; ``None`` if not known.

    Grid files are not downloaded, so more accurate ways may exist.
    """
    one, other = source.geodetic_crs, target.geodetic_crs
    if one is not None and other is not None and one.datum == other.datum:
        return 0.0
    try:
        found = TransformerGroup(
            source,
            target,
            always_xy=True,
            area_of_interest=box.area(),
            allow_ballpark=False,
        ).transformers
    except (ProjError, CRSError):
        return None
    if not found or found[0].accuracy < 0:
        return None
    return float(found[0].accuracy)


def tell_accuracy(
    context: RunContext, source: pyproj.CRS, target: pyproj.CRS, box: Box
) -> None:
    """Log how accurate converted coordinates are, if that matters."""
    found = accuracy(source, target, box)
    if found is None:
        context.log(
            "The difference between the two datums is not known, so the result can be"
            " off by up to some hundred metres",
            "warning",
        )
    elif found > 0:
        context.log(f"Accuracy of the change of datum: about {found:g} m")


# --- places on the earth


@dataclasses.dataclass(slots=True, frozen=True)
class Box:
    """A place in degrees. ``east`` is over 180 if the box crosses that meridian."""

    west: float
    south: float
    east: float
    north: float

    def __str__(self) -> str:
        """Return a text for the user."""
        if self.west == self.east and self.south == self.north:
            return f"longitude {self.west:.6g}, latitude {self.south:.6g}"
        east = self.east - 360 if self.east > 180 else self.east
        return (
            f"longitude {self.west:.2f} to {east:.2f},"
            f" latitude {self.south:.2f} to {self.north:.2f}"
        )

    @property
    def middle(self) -> tuple[float, float]:
        """Longitude and latitude of the centre."""
        return (
            _wrap((self.west + self.east) / 2),
            (self.south + self.north) / 2,
        )

    def area(self, margin: float = 0) -> AreaOfInterest:
        """Return the box for a search, larger by some degrees on each side."""
        whole = self.east - self.west + 2 * margin >= 359
        return AreaOfInterest(
            -180.0 if whole else _wrap(self.west - margin),
            max(-90.0, self.south - margin),
            180.0 if whole else _wrap(self.east + margin),
            min(90.0, self.north + margin),
        )

    def distance(self, other: Box) -> float:
        """Return the metres between two boxes; 0 if they touch."""
        gaps = []
        for turn in (-360, 0, 360):
            west, east = other.west + turn, other.east + turn
            lon = _nearest((self.west, self.east), (west, east))
            lat = _nearest((self.south, self.north), (other.south, other.north))
            gaps.append(distance((lon[0], lat[0]), (lon[1], lat[1])))
        return min(gaps)


def _nearest(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """Return where two ranges are nearest; the same number twice if they touch."""
    if a[1] < b[0]:
        return a[1], b[0]
    if b[1] < a[0]:
        return a[0], b[1]
    shared = (max(a[0], b[0]) + min(a[1], b[1])) / 2
    return shared, shared


def _wrap(lon: float) -> float:
    return (lon + 180) % 360 - 180 if not -180 <= lon <= 180 else lon


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Return the metres between two points, given as longitude and latitude."""
    return float(_GEOD.inv(a[0], a[1], b[0], b[1])[2])


def box_of(lon: Cells, lat: Cells) -> Box | None:
    """Return the smallest box around points, also across the 180th meridian.

    Points that are NaN are left out; ``None`` if there are no others.
    """
    good = np.isfinite(lon) & np.isfinite(lat)
    if not good.any():
        return None
    south, north = float(lat[good].min()), float(lat[good].max())
    west, east = float(lon[good].min()), float(lon[good].max())
    if east - west > 180:
        # The box starts after the widest gap between the points.
        turned = np.unique(lon[good] % 360)
        gaps = np.diff(turned, append=turned[0] + 360)
        widest = int(np.argmax(gaps))
        # Data all around the earth has no wide gap.
        if gaps[widest] > max(120, 360 - (east - west)):
            start = float(turned[(widest + 1) % len(turned)])
            west = start - 360 if start >= 180 else start
            east = west + 360 - float(gaps[widest])
    return Box(west, south, east, north)


def in_area(crs: pyproj.CRS, lon: Cells, lat: Cells) -> Cells:
    """Return which points are in the area that a system is made for."""
    area = crs.area_of_use
    if area is None:
        return np.isfinite(lat)
    width = area.east - area.west
    width += 360 if width < 0 else 0
    with np.errstate(invalid="ignore"):
        return (
            (lat >= area.south - 1e-6)
            & (lat <= area.north + 1e-6)
            & ((lon - area.west + 1e-6) % 360 <= width + 2e-6)
        )


def area_text(crs: pyproj.CRS) -> str:
    """Return the name of the area that a system is made for; long ones are cut."""
    area = crs.area_of_use
    text = (area.name or "").rstrip(".") if area else ""
    return text if len(text) <= 100 else text[:99].rstrip(" ,;:.-") + "\u2026"


def tell_area(context: RunContext, name: str, crs: pyproj.CRS, box: Box) -> None:
    """Log a warning if data reaches out of the area of a system."""
    lon = np.array([box.west, box.east, box.west, box.east, box.middle[0]])
    lat = np.array([box.south, box.south, box.north, box.north, box.middle[1]])
    inside = in_area(crs, lon, lat)
    if not inside.all():
        part = "is outside of" if not inside.any() else "reaches out of"
        context.log(
            f"The data {part} the area that {name} is made for"
            f" ({area_text(crs)}), so shapes and sizes can be wrong there",
            "warning",
        )


# --- where a layer is


@dataclasses.dataclass(slots=True, frozen=True)
class Places:
    """Points that show where a layer is, in its own coordinates.

    Attributes:
        xs: East coordinates of points in and around the features.
        ys: Their north coordinates.
        middle: A point in the middle of most features.
    """

    xs: Cells
    ys: Cells
    middle: tuple[float, float]


def places_of(ws: Workspace, layer: Vector) -> Places:
    """Return points in the boxes around the features.

    Of large layers only a part of the features is used, and always those furthest to
    each side.

    Raises:
        ToolError: If there are no features.
    """
    sides = sql.SQL(" ").join(
        sql.SQL("UNION ALL (SELECT w, s, e, n FROM p ORDER BY {} LIMIT 1)").format(
            sql.SQL(order)
        )
        for order in ("w", "s", "e DESC", "n DESC")
    )
    with ws.connection() as conn:
        rows = conn.execute(
            sql.SQL(
                "WITH p AS MATERIALIZED (SELECT ST_XMin(d.geom) AS w,"
                " ST_YMin(d.geom) AS s, ST_XMax(d.geom) AS e, ST_YMax(d.geom) AS n,"
                " row_number() OVER (ORDER BY a.fid, d.path) - 1 AS i,"
                " count(*) OVER () AS total FROM {} AS a"
                " CROSS JOIN LATERAL ST_Dump(a.geom) AS d"
                " WHERE NOT ST_IsEmpty(d.geom))"
                " SELECT w, s, e, n FROM p WHERE i %% (total / {} + 1) = 0 {}"
            ).format(ws.relation(layer), sql.Literal(_PARTS), sides),
            {},
        ).fetchall()
    boxes = np.array(rows, float).reshape(-1, 4)
    boxes = boxes[np.isfinite(boxes).all(axis=1)]
    if not len(boxes):
        raise ToolError(f"{layer.name or 'The input'} has no features with a geometry")
    steps = min(21, max(3, int(math.sqrt(20_000 / len(boxes)))))
    along = np.linspace(0, 1, steps)
    across, up = (part.ravel() for part in np.meshgrid(along, along))
    west, south, east, north = (side[:, None] for side in boxes.T)
    return Places(
        (west + (east - west) * across).ravel(),
        (south + (north - south) * up).ravel(),
        (
            float(np.median((boxes[:, 0] + boxes[:, 2]) / 2)),
            float(np.median((boxes[:, 1] + boxes[:, 3]) / 2)),
        ),
    )
