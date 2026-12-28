"""Small coordinate helpers (no GDAL needed)."""

from __future__ import annotations

import math

from app.db.models import BBox

EARTH_RADIUS_M = 6378137.0
MAX_LAT = 85.0511287798066
WORLD_HALF_SIZE_M = math.pi * EARTH_RADIUS_M


def clamp_to_world(bbox: BBox) -> BBox:
    """Limit an EPSG:3857 bounding box to the square that the map shows.

    The poles are infinitely far away in Web Mercator, so data that reaches
    them would otherwise get an extent the map cannot zoom to.

    Example:
        >>> clamp_to_world((0.0, -math.inf, 10.0, 20.0))[1]
        -20037508.342789244
    """
    west, south, east, north = (
        max(-WORLD_HALF_SIZE_M, min(WORLD_HALF_SIZE_M, float(v))) for v in bbox
    )
    return (west, south, east, north)


def mercator_to_lonlat(x: float, y: float) -> tuple[float, float]:
    """Convert an EPSG:3857 coordinate to EPSG:4326 longitude/latitude.

    Args:
        x: Easting in metres.
        y: Northing in metres.

    Returns:
        ``(lon, lat)`` in degrees, clamped to the valid Web Mercator range.
    """
    lon = math.degrees(x / EARTH_RADIUS_M)
    lat = math.degrees(2 * math.atan(math.exp(y / EARTH_RADIUS_M)) - math.pi / 2)
    return (
        max(-180.0, min(180.0, lon)),
        max(-MAX_LAT, min(MAX_LAT, lat)),
    )


def bbox_to_lonlat(bbox: BBox) -> BBox:
    """Convert an EPSG:3857 bounding box to EPSG:4326.

    Args:
        bbox: ``(minx, miny, maxx, maxy)`` in Web Mercator metres.

    Returns:
        ``(west, south, east, north)`` in degrees.
    """
    west, south = mercator_to_lonlat(bbox[0], bbox[1])
    east, north = mercator_to_lonlat(bbox[2], bbox[3])
    return (west, south, east, north)
