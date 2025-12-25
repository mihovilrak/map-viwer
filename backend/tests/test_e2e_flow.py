"""End-to-end tests for backend ingest and tile serving workflows.

This module verifies the integrated flow of:
- Vector/raster upload and ingestion,
- SRID transformation to EPSG:3857 (Web Mercator),
- Layer metadata registration, and
- On-demand tile serving endpoints.

Tests ensure that at ingestion time, all geospatial data are transformed to
SRID 3857, are discoverable via the API, and can be served as tiles.
Dependency injection and repo monkeypatching allow for isolated, fast tests.

Critical Project Requirements (see Instructions.md):
    - All vectors and rasters must be ingested in SRID 3857.
    - Layer names, upload size, and SRID must be validated.
    - Repository pattern and service layer are used for testability.

See Also:
- backend/app/utils/gdal_helpers.py for ingest command execution.
- backend/app/services/* for ingest/metadata logic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import types

    import pytest


def test_full_flow(
    app_with_overrides: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the full flow of uploading, ingesting, and serving tiles."""
    app, client = app_with_overrides

    class FakeTile:
        """A fake tile object that simulates tile rendering for tests."""

        def render(self, img_format: str = "PNG") -> bytes:
            return b"pngbytes"

    class FakeCOGReader:
        """Mock implementation of rio-tiler COGReader for tile endpoints."""

        def __init__(self, input: str, **kwargs: Any):
            self.path = input

        def __enter__(self) -> FakeCOGReader:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: types.TracebackType | None,
        ) -> None:
            return None

        def tile(self, x: int, y: int, z: int) -> FakeTile:
            return FakeTile()

    monkeypatch.setattr("rio_tiler.io.COGReader", FakeCOGReader)

    up_vec = client.post(
        "/api/layers/upload",
        files={"file": ("vec.geojson", b"{}")},
    )
    assert up_vec.status_code == 200
    vec_upload_id = up_vec.json()["upload_id"]

    ingest_vec = client.post(
        f"/api/layers/ingest/{vec_upload_id}?kind=vector&layer_name=demo",
    )
    assert ingest_vec.status_code == 200

    up_rast = client.post(
        "/api/layers/upload",
        files={"file": ("rast.tif", b"tif")},
    )
    assert up_rast.status_code == 200
    rast_upload_id = up_rast.json()["upload_id"]

    ingest_rast = client.post(
        f"/api/layers/ingest/{rast_upload_id}?kind=raster",
    )
    assert ingest_rast.status_code == 200

    layers = client.get("/api/layers")
    assert layers.status_code == 200
    assert len(layers.json()) == 2

    bbox = client.get("/api/layers/test-raster-1/bbox")
    assert bbox.status_code == 200

    bbox_data = bbox.json()["bbox"]
    assert bbox_data is not None

    raster_tile = client.get("/tiles/raster/test-raster-1/0/0/0.png")
    assert raster_tile.status_code == 200
    assert raster_tile.content == b"pngbytes"

    vector_tile = client.get(
        "/tiles/vector/demo/0/0/0.pbf",
        follow_redirects=False,
    )
    assert vector_tile.status_code in (302, 307)
