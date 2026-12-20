"""XYZ tile endpoints (EPSG:3857 / WebMercatorQuad).

* Vector: ``/tiles/vector/{layer_id}/{z}/{x}/{y}.pbf`` rendered by PostGIS
  ``ST_AsMVT``. Every tile has a single MVT layer named ``layer``.
* Raster: ``/tiles/raster/{layer_id}/{z}/{x}/{y}.png`` rendered from the
  layer's COG by rio-tiler.
"""

from __future__ import annotations

import functools
from typing import Annotated

import fastapi
import numpy as np
from psycopg import errors as pg_errors
from rasterio.enums import ColorInterp
from rio_tiler.errors import TileOutsideBounds
from rio_tiler.io import Reader
from rio_tiler.models import ImageData

from app.api import deps
from app.db.database import LayerRepository
from app.db.models import LayerMetadata
from app.services import vector_tiles

router = fastapi.APIRouter(prefix="/tiles", tags=["tiles"])

MAX_ZOOM = 24
TILE_SIZE = 256
_CACHE_CONTROL = {"Cache-Control": "public, max-age=86400"}
MVT_MEDIA_TYPE = "application/vnd.mapbox-vector-tile"

Zoom = Annotated[int, fastapi.Path(ge=0, le=MAX_ZOOM)]
TileIndex = Annotated[int, fastapi.Path(ge=0)]


def _check_tile(z: int, x: int, y: int) -> None:
    limit = 1 << z
    if x >= limit or y >= limit:
        raise fastapi.HTTPException(
            status_code=400, detail="Tile index out of range for zoom level"
        )


def _layer(repo: LayerRepository, layer_id: str, provider: str) -> LayerMetadata:
    layer = repo.get(layer_id)
    if layer is None or layer.provider != provider:
        raise fastapi.HTTPException(status_code=404, detail="Layer not found")
    return layer


@router.get(
    "/vector/{layer_id}/{z}/{x}/{y}.pbf",
    response_class=fastapi.Response,
    responses={200: {"content": {MVT_MEDIA_TYPE: {}}}, 204: {}, 404: {}},
)
def vector_tile(
    layer_id: str,
    z: Zoom,
    x: TileIndex,
    y: TileIndex,
    repo: deps.RepoDep,
    pool: deps.PoolDep,
) -> fastapi.Response:
    """Return a Mapbox Vector Tile for a PostGIS layer (204 if empty)."""
    _check_tile(z, x, y)
    layer = _layer(repo, layer_id, "postgis")
    if not layer.table_name:
        raise fastapi.HTTPException(status_code=404, detail="Layer not found")
    try:
        data = vector_tiles.render_mvt(pool, layer.table_name, z, x, y)
    except pg_errors.UndefinedTable:
        # Metadata row without data (e.g. pre-``layer_data`` legacy layers).
        raise fastapi.HTTPException(
            status_code=404, detail="Layer data not found"
        ) from None
    if not data:
        return fastapi.Response(status_code=204, headers=_CACHE_CONTROL)
    return fastapi.Response(
        content=data, media_type=MVT_MEDIA_TYPE, headers=_CACHE_CONTROL
    )


@functools.cache
def _empty_png() -> bytes:
    data = np.ma.MaskedArray(
        np.zeros((1, TILE_SIZE, TILE_SIZE), dtype="uint8"), mask=True
    )
    return ImageData(data).render(img_format="PNG")


def _render_cog(path: str, z: int, x: int, y: int) -> bytes:
    with Reader(input=path) as src:
        dataset = src.dataset
        bands = [
            i + 1 for i, ci in enumerate(dataset.colorinterp) if ci != ColorInterp.alpha
        ] or [1]
        indexes = tuple(bands[:3]) if len(bands) >= 3 else (bands[0],)
        try:
            img = src.tile(x, y, z, tilesize=TILE_SIZE, indexes=indexes)
        except TileOutsideBounds:
            return _empty_png()

        # rio-tiler reports "no palette" as an empty dict, not None.
        colormap = (src.colormap or None) if len(indexes) == 1 else None
        if dataset.dtypes[0] != "uint8" and colormap is None:
            ranges = []
            for b in indexes:
                tags = dataset.tags(b)
                lo = float(tags.get("STATISTICS_MINIMUM", 0))
                hi = float(tags.get("STATISTICS_MAXIMUM", 255))
                ranges.append((lo, hi if hi > lo else lo + 1))
            img = img.rescale(in_range=ranges)
        return img.render(img_format="PNG", colormap=colormap)


@router.get(
    "/raster/{layer_id}/{z}/{x}/{y}.png",
    response_class=fastapi.Response,
    responses={200: {"content": {"image/png": {}}}, 404: {}},
)
def raster_tile(
    layer_id: str,
    z: Zoom,
    x: TileIndex,
    y: TileIndex,
    repo: deps.RepoDep,
) -> fastapi.Response:
    """Return a PNG tile rendered from a COG layer.

    Non-8-bit data is linearly stretched between the band statistics computed
    at ingest; paletted rasters use their color table.
    """
    _check_tile(z, x, y)
    layer = _layer(repo, layer_id, "cog")
    if not layer.local_path:
        raise fastapi.HTTPException(status_code=404, detail="Layer not found")
    content = _render_cog(layer.local_path, z, x, y)
    return fastapi.Response(
        content=content, media_type="image/png", headers=_CACHE_CONTROL
    )
