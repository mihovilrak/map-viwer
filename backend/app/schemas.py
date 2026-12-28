"""Pydantic response models shared by the API and background jobs."""

from __future__ import annotations

import datetime as dt
from typing import Literal

import pydantic

from app.db.models import BBox, LayerMetadata, Provider
from app.utils.geo import bbox_to_lonlat


class LayerOut(pydantic.BaseModel):
    """Public representation of a layer.

    Internal storage details (PostGIS table name, COG path) are not exposed.
    """

    id: str
    name: str
    source: str
    provider: Provider = pydantic.Field(
        description="postgis: vector, cog: raster, table: no geometry"
    )
    geom_type: str | None = pydantic.Field(
        default=None, description="null for tables without geometry"
    )
    srid: int | None = pydantic.Field(
        default=None,
        description="EPSG code the data is stored in; null if it has none",
    )
    bbox: BBox | None = pydantic.Field(
        default=None, description="[minx, miny, maxx, maxy] in EPSG:3857"
    )
    bbox_lonlat: BBox | None = pydantic.Field(
        default=None, description="[west, south, east, north] in EPSG:4326"
    )
    created_at: dt.datetime
    data_version: int = pydantic.Field(
        default=1,
        description="Grows when attributes change; add it to vector tile URLs as ?v=",
    )

    @classmethod
    def from_metadata(cls, layer: LayerMetadata) -> LayerOut:
        """Build the public model from stored metadata."""
        return cls(
            id=layer.id,
            name=layer.name,
            source=layer.source,
            provider=layer.provider,
            geom_type=layer.geom_type,
            srid=layer.srid,
            bbox=layer.bbox,
            bbox_lonlat=bbox_to_lonlat(layer.bbox) if layer.bbox else None,
            created_at=layer.created_at,
            data_version=layer.data_version,
        )


class BBoxOut(pydantic.BaseModel):
    """Bounding box of a layer in both Web Mercator and WGS84."""

    bbox: BBox | None
    bbox_lonlat: BBox | None


class UploadAccepted(pydantic.BaseModel):
    """Response to an accepted upload; ingestion continues in the background."""

    job_id: str
    upload_id: str
    filename: str
    status: str


class JobOut(pydantic.BaseModel):
    """State of an ingestion job."""

    job_id: str
    upload_id: str
    filename: str
    kind: str
    layer_name: str
    status: str
    error: str | None = None
    layer: LayerOut | None = None
    created_at: str
    updated_at: str


class LegendEntry(pydantic.BaseModel):
    """One legend row: a value (band, class or ramp stop) and its colour."""

    value: float
    color: str = pydantic.Field(description="CSS colour, #rrggbb")
    label: str


class RasterLegend(pydantic.BaseModel):
    """How a raster layer's tiles are coloured.

    ``rgb``: one entry per displayed band. ``palette``: one entry per class
    present in the data. ``continuous``: colour stops from ``min`` to ``max``.
    """

    kind: Literal["rgb", "palette", "continuous"]
    entries: list[LegendEntry]
    min: float | None = None
    max: float | None = None


class PixelValue(pydantic.BaseModel):
    """The value of one raster band at a point."""

    band: int = pydantic.Field(description="1-based band index")
    value: float | None = pydantic.Field(description="None where the pixel is nodata")
    label: str | None = pydantic.Field(
        default=None, description="Class name from the band's palette tags"
    )


class PixelValues(pydantic.BaseModel):
    """Band values of a raster layer at a point; empty outside the raster."""

    values: list[PixelValue]
