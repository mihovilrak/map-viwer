"""Raster ingestion: any GDAL-readable raster -> Cloud Optimized GeoTIFF.

The raster keeps its coordinate system and pixels: ``gdal_translate -of COG``
only tiles, compresses, builds overviews and stores per-band statistics (used
to stretch non-8-bit data at render time). Tiles are reprojected when they are
drawn.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import rasterio
from rasterio.enums import ColorInterp
from rasterio.warp import transform_bounds

from app.core.config import Settings
from app.db.models import BBox, LayerMetadata
from app.utils.gdal_helpers import input_driver, input_options, run_command
from app.utils.geo import clamp_to_world

_COG_OPTIONS = [
    "-of",
    "COG",
    "-co",
    "COMPRESS=DEFLATE",
    "-co",
    "STATISTICS=YES",
    "-co",
    "BIGTIFF=IF_SAFER",
]


def build_cog_command(source: str, dest: Path) -> list[str]:
    """Build the GDAL argv for converting *source* to a COG.

    Rotated, sheared or flipped rasters are resampled to a regular grid in
    their own coordinate system with ``gdalwarp``, because extents and windows
    assume rows from north to south. All others keep their pixels.

    Args:
        source: Path of the input raster.
        dest: Output COG path.

    Raises:
        ValueError: If the raster has no coordinate reference system.
    """
    with rasterio.open(source, driver=input_driver(source)) as src:
        if src.crs is None:
            raise ValueError("Raster has no coordinate reference system")
        t = src.transform
        north_up = t.b == 0 and t.d == 0 and t.a > 0 and t.e < 0
        has_alpha = ColorInterp.alpha in src.colorinterp
        paletted = src.colorinterp[0] == ColorInterp.palette
        needs_alpha = src.nodata is None and not has_alpha and not paletted
    if north_up:
        return [
            "gdal_translate",
            *input_options(source),
            *_COG_OPTIONS,
            source,
            str(dest),
        ]
    resampling = "near" if paletted else "bilinear"
    return [
        "gdalwarp",
        *input_options(source),
        "-overwrite",
        "-r",
        resampling,
        *_COG_OPTIONS,
        *(["-dstalpha"] if needs_alpha else []),
        source,
        str(dest),
    ]


def ingest_raster(
    source: str,
    *,
    layer_id: str,
    layer_name: str,
    original_filename: str,
    settings: Settings,
) -> LayerMetadata:
    """Convert a raster to a Cloud Optimized GeoTIFF.

    Args:
        source: Path of the uploaded raster.
        layer_id: Id of the layer to create; determines the COG filename.
        layer_name: Display name.
        original_filename: Uploaded filename, recorded as the layer source.
        settings: Application settings.

    Returns:
        Metadata for the new layer (not yet persisted in the repository).

    Raises:
        CommandError: If GDAL fails.
        ValueError: If the raster has no CRS.
    """
    dest = settings.raster_cache_dir / f"{layer_id}.tif"
    srid, bbox = make_cog(source, dest, settings=settings)
    return LayerMetadata(
        id=layer_id,
        name=layer_name,
        source=original_filename,
        provider="cog",
        geom_type="raster",
        srid=srid,
        bbox=bbox,
        local_path=str(dest),
    )


def make_cog(
    source: str,
    dest: Path,
    *,
    settings: Settings,
    stopped: Callable[[], bool] | None = None,
) -> tuple[int | None, BBox]:
    """Write a raster as a Cloud Optimized GeoTIFF.

    Args:
        source: Path of the raster.
        dest: File to create; it is removed if something fails.
        settings: Application settings.
        stopped: Whether to give up, see
            :func:`app.utils.gdal_helpers.run_process`.

    Returns:
        EPSG code, if there is one, and the extent in EPSG:3857.

    Raises:
        CommandError: If GDAL fails.
        ValueError: If the raster has no CRS.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_command(
            build_cog_command(source, dest),
            timeout=settings.command_timeout_seconds,
            stopped=stopped,
        )
        with rasterio.open(dest) as cog:
            srid = cog.crs.to_epsg()
            bbox = clamp_to_world(transform_bounds(cog.crs, "EPSG:3857", *cog.bounds))
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return srid, bbox
