"""Raster ingestion: any GDAL-readable raster -> COG in EPSG:3857.

A single ``gdalwarp -of COG`` call reprojects, tiles, compresses, builds
overviews and stores per-band statistics (used to stretch non-8-bit data at
render time).
"""

from __future__ import annotations

from pathlib import Path

import rasterio
from rasterio.enums import ColorInterp
from rio_tiler.io import Reader

from app.core.config import Settings
from app.db.models import LayerMetadata
from app.utils.gdal_helpers import run_command


def build_warp_command(source: str, dest: Path) -> list[str]:
    """Build the ``gdalwarp`` argv for converting *source* to a 3857 COG.

    Inspects the source to pick a resampling method (nearest for paletted
    data) and to add an alpha band when there is no nodata value, so the
    area outside the reprojected footprint renders transparent.

    Args:
        source: Path of the input raster.
        dest: Output COG path.

    Raises:
        ValueError: If the raster has no coordinate reference system.
    """
    with rasterio.open(source) as src:
        if src.crs is None:
            raise ValueError("Raster has no coordinate reference system")
        has_alpha = ColorInterp.alpha in src.colorinterp
        paletted = src.colorinterp[0] == ColorInterp.palette
        needs_alpha = src.nodata is None and not has_alpha and not paletted
    cmd = [
        "gdalwarp",
        "-overwrite",
        "-t_srs",
        "EPSG:3857",
        "-r",
        "near" if paletted else "bilinear",
        "-of",
        "COG",
        "-co",
        "COMPRESS=DEFLATE",
        "-co",
        "STATISTICS=YES",
        "-co",
        "BIGTIFF=IF_SAFER",
    ]
    if needs_alpha:
        cmd.append("-dstalpha")
    cmd += [source, str(dest)]
    return cmd


def ingest_raster(
    source: str,
    *,
    layer_id: str,
    layer_name: str,
    original_filename: str,
    settings: Settings,
) -> LayerMetadata:
    """Convert a raster to a Cloud Optimized GeoTIFF in EPSG:3857.

    Args:
        source: Path of the uploaded raster.
        layer_id: Id of the layer to create; determines the COG filename.
        layer_name: Display name.
        original_filename: Uploaded filename, recorded as the layer source.
        settings: Application settings.

    Returns:
        Metadata for the new layer (not yet persisted in the repository).

    Raises:
        CommandError: If ``gdalwarp`` fails.
        ValueError: If the raster has no CRS.
    """
    settings.raster_cache_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.raster_cache_dir / f"{layer_id}.tif"
    try:
        run_command(
            build_warp_command(source, dest),
            timeout=settings.command_timeout_seconds,
        )
        with Reader(input=str(dest)) as cog:
            left, bottom, right, top = cog.bounds
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return LayerMetadata(
        id=layer_id,
        name=layer_name,
        source=original_filename,
        provider="cog",
        geom_type="raster",
        srid=3857,
        bbox=(float(left), float(bottom), float(right), float(top)),
        local_path=str(dest),
    )
