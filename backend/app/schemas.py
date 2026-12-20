"""Pydantic response models shared by the API and background jobs."""

from __future__ import annotations

import datetime as dt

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
    provider: Provider
    geom_type: str | None = None
    srid: int | None = None
    bbox: BBox | None = pydantic.Field(
        default=None, description="[minx, miny, maxx, maxy] in EPSG:3857"
    )
    bbox_lonlat: BBox | None = pydantic.Field(
        default=None, description="[west, south, east, north] in EPSG:4326"
    )
    created_at: dt.datetime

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
