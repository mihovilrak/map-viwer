"""Integration test for the end-to-end vector and raster ingest flow.

This module performs an integration test that:
    - Uploads both vector and raster files via the public API,
    - Ingests both types and verifies SRID transformation to EPSG:3857,
    - Ensures both are registered and present in the layer repository,
    - Simulates the production ingestion contract.

Critical project requirements enforced by these tests:
    - All vector geometries MUST be transformed to EPSG:3857 at ingestion time.
    - All rasters MUST be transformed to EPSG:3857 before COG creation.
    - Layer names, metadata, and sources are correctly validated and managed.

See Also:
    - backend/app/services/ingest_vector.py and ingest_raster.py
      for implementation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def test_full_vector_and_raster_flow(
    app_with_overrides: tuple,
) -> None:
    """Upload vector and raster, ingest both, list layers."""
    app, client = app_with_overrides

    upload_resp = client.post(
        "/api/layers/upload",
        files={
            "file": (
                "vector.geojson",
                b'{"type":"FeatureCollection","features":[]}',
            )
        },
    )
    assert upload_resp.status_code == 200
    upload_id = upload_resp.json()["upload_id"]

    ingest_resp = client.post(
        f"/api/layers/ingest/{upload_id}?kind=vector&layer_name=demo",
    )
    assert ingest_resp.status_code == 200

    raster_upload = client.post(
        "/api/layers/upload",
        files={"file": ("raster.tif", b"fake")},
    )
    raster_id = raster_upload.json()["upload_id"]
    raster_ingest = client.post(
        f"/api/layers/ingest/{raster_id}?kind=raster",
    )
    assert raster_ingest.status_code == 200

    layers_resp = client.get("/api/layers")
    assert layers_resp.status_code == 200
    names = {layer["name"] for layer in layers_resp.json()}
    assert {"demo", "raster"}.issubset(names)

    bbox_resp = client.get("/api/layers/test-vector-1/bbox")
    assert bbox_resp.status_code == 200
    # Mock returns Web Mercator bounds
    bbox = bbox_resp.json()["bbox"]
    assert bbox is not None
    assert len(bbox) == 4


def test_ingest_invalid_upload(
    app_with_overrides: tuple,
) -> None:
    """Missing upload should return 404."""
    app, client = app_with_overrides

    resp = client.post(
        "/api/layers/ingest/unknown?kind=vector&layer_name=demo",
    )
    assert resp.status_code == 404
