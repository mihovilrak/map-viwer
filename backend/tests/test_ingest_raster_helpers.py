"""Tests for raster ingestion (GDAL -> COG in the source coordinate system)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
import rasterio.errors
from rasterio import Affine

from app.core.config import Settings
from app.services.ingest_raster import build_cog_command, ingest_raster
from app.utils.gdal_helpers import CommandError
from conftest import TESTDATA_DIR, requires_gdal

SAMPLE_TIF = TESTDATA_DIR / "sample.tif"


def test_build_cog_command(tmp_path: Path) -> None:
    dest = tmp_path / "out.tif"
    cmd = build_cog_command(str(SAMPLE_TIF), dest)
    assert cmd[0] == "gdal_translate"
    assert "-t_srs" not in cmd
    assert cmd[cmd.index("-of") + 1] == "COG"
    assert "STATISTICS=YES" in cmd
    assert cmd[-2:] == [str(SAMPLE_TIF), str(dest)]


def test_build_cog_command_without_crs(tmp_path: Path) -> None:
    src = tmp_path / "nocrs.tif"
    with rasterio.open(
        src, "w", driver="GTiff", width=2, height=2, count=1, dtype="uint8"
    ) as dst:
        dst.write(np.zeros((1, 2, 2), dtype="uint8"))
    with pytest.raises(ValueError, match="coordinate reference system"):
        build_cog_command(str(src), tmp_path / "out.tif")


def test_rotated_raster_is_resampled(tmp_path: Path) -> None:
    src = tmp_path / "rotated.tif"
    with rasterio.open(
        src,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:3765",
        transform=Affine(1, 0.5, 450_000, 0.5, -1, 5_070_000),
    ) as dst:
        dst.write(np.ones((1, 2, 2), dtype="uint8"))
    cmd = build_cog_command(str(src), tmp_path / "out.tif")
    assert cmd[0] == "gdalwarp"
    assert "-t_srs" not in cmd
    assert "-dstalpha" in cmd  # corners outside the rotated raster


@requires_gdal
def test_ingest_raster_creates_cog(settings: Settings) -> None:
    layer = ingest_raster(
        str(SAMPLE_TIF),
        layer_id="abc",
        layer_name="Sample",
        original_filename="sample.tif",
        settings=settings,
    )
    cog = settings.raster_cache_dir / "abc.tif"
    assert layer.provider == "cog"
    assert layer.srid == 3765
    assert layer.local_path == str(cog)
    assert layer.bbox is not None
    xmin, ymin, xmax, ymax = layer.bbox
    # In EPSG:3857, around Croatia, whatever the raster itself uses.
    assert 1_400_000 < xmin < xmax < 2_200_000
    assert 5_200_000 < ymin < ymax < 5_900_000
    with rasterio.open(cog) as src:
        assert src.crs.to_epsg() == 3765
        with rasterio.open(SAMPLE_TIF) as original:
            np.testing.assert_array_equal(src.read(), original.read())
            assert src.transform.almost_equals(original.transform)
        assert src.overviews(1) is not None
        assert src.tags(1).get("STATISTICS_MINIMUM") is not None


@requires_gdal
def test_ingest_raster_failure_cleans_up(settings: Settings, tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.tif"
    bogus.write_bytes(b"not a tiff")
    with pytest.raises((CommandError, rasterio.errors.RasterioError)):
        ingest_raster(
            str(bogus),
            layer_id="bad",
            layer_name="Bad",
            original_filename="bogus.tif",
            settings=settings,
        )
    assert not (settings.raster_cache_dir / "bad.tif").exists()
