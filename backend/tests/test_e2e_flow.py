"""End-to-end raster flow through the API with real GDAL (no database).

upload GeoTIFF -> background job (gdalwarp -> COG) -> layer listed -> tile
rendered -> layer deleted (COG removed).
"""

from __future__ import annotations

import morecantile
from fastapi.testclient import TestClient

from app.core.config import Settings
from conftest import TESTDATA_DIR, requires_gdal

pytestmark = requires_gdal


def test_raster_upload_to_tile(client: TestClient, settings: Settings) -> None:
    data = (TESTDATA_DIR / "sample.tif").read_bytes()
    resp = client.post(
        "/api/layers/upload",
        files={"file": ("sample.tif", data, "image/tiff")},
        data={"layer_name": "Sample raster"},
    )
    assert resp.status_code == 202, resp.text
    job = client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "completed", job["error"]

    layer = job["layer"]
    assert layer["provider"] == "cog"
    assert layer["srid"] == 3857
    cog = settings.raster_cache_dir / f"{layer['id']}.tif"
    assert cog.is_file()

    listed = client.get("/api/layers").json()
    assert [item["id"] for item in listed] == [layer["id"]]

    lon_min, lat_min, lon_max, lat_max = layer["bbox_lonlat"]
    tile = morecantile.tms.get("WebMercatorQuad").tile(
        (lon_min + lon_max) / 2, (lat_min + lat_max) / 2, 14
    )
    png = client.get(f"/tiles/raster/{layer['id']}/{tile.z}/{tile.x}/{tile.y}.png")
    assert png.status_code == 200
    assert png.content.startswith(b"\x89PNG")

    assert client.delete(f"/api/layers/{layer['id']}").status_code == 204
    assert not cog.exists()
    assert client.get("/api/layers").json() == []


def test_corrupt_raster_fails_cleanly(client: TestClient, settings: Settings) -> None:
    resp = client.post(
        "/api/layers/upload", files={"file": ("broken.tif", b"II*\x00garbage")}
    )
    assert resp.status_code == 202
    job = client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "failed"
    assert job["error"]
    assert str(settings.storage_dir) not in job["error"]
    assert list(settings.raster_cache_dir.iterdir()) == []
    assert list(settings.uploads_dir.iterdir()) == []
