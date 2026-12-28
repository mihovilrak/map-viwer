"""Layer listing, lookup and deletion."""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Annotated

import fastapi
import pydantic

from app.api import deps
from app.api.layer_data import http_errors
from app.db.database import LayerRepository
from app.db.models import LayerMetadata
from app.schemas import BBoxOut, LayerOut, PixelValues, RasterLegend
from app.services import geometries, ingest_vector, raster_render
from app.services.ingest_vector import WEB_SRID
from app.services.layer_tables import FieldType

logger = logging.getLogger(__name__)

router = fastapi.APIRouter(prefix="/api/layers", tags=["layers"])


class LayerField(pydantic.BaseModel):
    """An attribute field of a new layer."""

    name: str
    type: FieldType


class NewLayer(pydantic.BaseModel):
    """An empty vector layer to create."""

    name: Annotated[
        str,
        pydantic.StringConstraints(strip_whitespace=True, min_length=1, max_length=200),
    ]
    geometry_type: geometries.NewLayerType
    fields: list[LayerField] = pydantic.Field(default=[], max_length=100)
    srid: int = pydantic.Field(
        default=WEB_SRID,
        gt=0,
        lt=1_000_000,
        description="EPSG code of the coordinate system the layer is stored in",
    )


def _get_or_404(repo: LayerRepository, layer_id: str) -> LayerMetadata:
    layer = repo.get(layer_id)
    if layer is None:
        raise fastapi.HTTPException(status_code=404, detail="Layer not found")
    return layer


@router.get("")
def list_layers(repo: deps.RepoDep) -> list[LayerOut]:
    """List all layers, oldest first."""
    return [LayerOut.from_metadata(layer) for layer in repo.all()]


@router.post(
    "",
    status_code=fastapi.status.HTTP_201_CREATED,
    responses={400: {}, 409: {}},
)
def create_layer(body: NewLayer, repo: deps.RepoDep, pool: deps.PoolDep) -> LayerOut:
    """Create an empty vector layer to draw features in."""
    with http_errors():
        layer = geometries.create_layer(
            pool,
            repo,
            name=body.name,
            geometry_type=body.geometry_type,
            fields=[(f.name, f.type) for f in body.fields],
            srid=body.srid,
        )
    return LayerOut.from_metadata(layer)


@router.get("/{layer_id}", responses={404: {}})
def get_layer(layer_id: str, repo: deps.RepoDep) -> LayerOut:
    """Return one layer."""
    return LayerOut.from_metadata(_get_or_404(repo, layer_id))


@router.get("/{layer_id}/bbox", responses={404: {}})
def get_layer_bbox(layer_id: str, repo: deps.RepoDep) -> BBoxOut:
    """Return a layer's extent in EPSG:3857 and EPSG:4326."""
    out = LayerOut.from_metadata(_get_or_404(repo, layer_id))
    return BBoxOut(bbox=out.bbox, bbox_lonlat=out.bbox_lonlat)


def _raster_path(repo: LayerRepository, layer_id: str) -> str:
    """Return the COG path of a raster layer, or raise 400/404."""
    layer = _get_or_404(repo, layer_id)
    if layer.provider != "cog":
        raise fastapi.HTTPException(
            status_code=400, detail="Only available for raster layers"
        )
    if not layer.local_path or not Path(layer.local_path).is_file():
        raise fastapi.HTTPException(status_code=404, detail="Layer data not found")
    return layer.local_path


@router.get("/{layer_id}/legend", responses={400: {}, 404: {}})
def get_layer_legend(
    layer_id: str,
    repo: deps.RepoDep,
    colormap: Annotated[raster_render.ColorRamp | None, fastapi.Query()] = None,
) -> RasterLegend:
    """Return the legend of a raster layer, matching its tiles.

    Pass the same ``colormap`` as the tile requests to get that ramp's colours.
    """
    return raster_render.legend(_raster_path(repo, layer_id), colormap)


@router.get("/{layer_id}/value", responses={400: {}, 404: {}})
def get_pixel_value(
    layer_id: str,
    repo: deps.RepoDep,
    lon: Annotated[float, fastapi.Query(ge=-180, le=180)],
    lat: Annotated[float, fastapi.Query(ge=-90, le=90)],
) -> PixelValues:
    """Return a raster layer's band values at a WGS84 point (identify)."""
    return raster_render.pixel_values(_raster_path(repo, layer_id), lon, lat)


@router.delete(
    "/{layer_id}",
    status_code=fastapi.status.HTTP_204_NO_CONTENT,
    responses={404: {}},
)
def delete_layer(layer_id: str, repo: deps.RepoDep, pool: deps.PoolDep) -> None:
    """Delete a layer and its data (PostGIS table or COG file)."""
    layer = _get_or_404(repo, layer_id)
    repo.delete(layer_id)
    if layer.provider == "postgis" and layer.table_name:
        ingest_vector.drop_table(pool, layer.table_name)
    elif layer.provider == "cog" and layer.local_path:
        with contextlib.suppress(FileNotFoundError):
            Path(layer.local_path).unlink()
    logger.info("Deleted layer %s", layer_id)
