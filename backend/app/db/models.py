"""Domain model for layer metadata.

Data keeps the coordinate system of its source. Bounding boxes are stored in
EPSG:3857 (Web Mercator), the coordinate system of the map.
"""

from __future__ import annotations

import dataclasses
import datetime
from typing import Literal

BBox = tuple[float, float, float, float]
Provider = Literal["postgis", "cog", "table"]


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(tz=datetime.UTC)


@dataclasses.dataclass(slots=True)
class LayerMetadata:
    """A vector layer, raster layer or plain table known to the application.

    Attributes:
        id: Unique identifier (UUID hex).
        name: Human-readable display name.
        source: Original upload filename (never a server path).
        provider: ``"postgis"`` for vector tables, ``"cog"`` for rasters,
            ``"table"`` for tables without geometry.
        table_name: Table in the ``layer_data`` schema; ``None`` for rasters.
        geom_type: Geometry type (``"MultiPolygon"``...) or ``"raster"``;
            ``None`` for tables.
        srid: EPSG code of the stored data; ``None`` if it has none (tables,
            some rasters).
        bbox: ``(minx, miny, maxx, maxy)`` in EPSG:3857; ``None`` for tables.
        local_path: Path of the COG file for rasters.
        created_at: Registration timestamp (UTC).
        data_version: Starts at 1 and grows with every change to the layer's
            fields or attribute values; part of the tile URL, so changed
            layers are not served from tile caches.

    Example:
        >>> layer = LayerMetadata(
        ...     id="0f3c...",
        ...     name="Cities",
        ...     source="cities.geojson",
        ...     provider="postgis",
        ...     table_name="vec_0f3c...",
        ...     geom_type="MultiPoint",
        ...     srid=3857,
        ... )
    """

    id: str
    name: str
    source: str
    provider: Provider
    table_name: str | None = None
    geom_type: str | None = None
    srid: int | None = None
    bbox: BBox | None = None
    local_path: str | None = None
    created_at: datetime.datetime = dataclasses.field(default_factory=_utcnow)
    data_version: int = 1
