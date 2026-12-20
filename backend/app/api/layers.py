"""Layer listing, lookup and deletion."""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path

import fastapi

from app.api import deps
from app.db.database import LayerRepository
from app.db.models import LayerMetadata
from app.schemas import BBoxOut, LayerOut
from app.services import ingest_vector

logger = logging.getLogger(__name__)

router = fastapi.APIRouter(prefix="/api/layers", tags=["layers"])


def _get_or_404(repo: LayerRepository, layer_id: str) -> LayerMetadata:
    layer = repo.get(layer_id)
    if layer is None:
        raise fastapi.HTTPException(status_code=404, detail="Layer not found")
    return layer


@router.get("")
def list_layers(repo: deps.RepoDep) -> list[LayerOut]:
    """List all layers, oldest first."""
    return [LayerOut.from_metadata(layer) for layer in repo.all()]


@router.get("/{layer_id}", responses={404: {}})
def get_layer(layer_id: str, repo: deps.RepoDep) -> LayerOut:
    """Return one layer."""
    return LayerOut.from_metadata(_get_or_404(repo, layer_id))


@router.get("/{layer_id}/bbox", responses={404: {}})
def get_layer_bbox(layer_id: str, repo: deps.RepoDep) -> BBoxOut:
    """Return a layer's extent in EPSG:3857 and EPSG:4326."""
    out = LayerOut.from_metadata(_get_or_404(repo, layer_id))
    return BBoxOut(bbox=out.bbox, bbox_lonlat=out.bbox_lonlat)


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
