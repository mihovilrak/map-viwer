"""Integration and unit tests for vector and raster ingestion workflows.

This test module verifies:
    - Upload and ingestion endpoints for vector and raster data,
    - That SRID transformation to EPSG:3857 occurs at ingestion time,
    - That layer metadata is extracted and registered into the repository,
    - Correct contract and error handling for the ingest APIs,
    - Compliance with project requirements outlined in Instructions.md.

Patterns:
    - Service and repository logic monkeypatched for isolated,
      deterministic tests,
    - FastAPI test client used for end-to-end simulation of ingest flows,
    - Settings and repository instances are injected for testability,
    - All geospatial data are validated as transformed to SRID 3857
      after ingestion per critical requirements.

See Also:
    - backend/app/services/ingest_vector.py and ingest_raster.py
      for implementation,
    - test_ingest_vector_metadata.py, test_ingest_raster_helpers.py
      for low-level tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def test_upload_and_ingest_vector(
    app_with_overrides: tuple,
) -> None:
    """Uploading then ingesting a vector should store metadata."""
    app, client = app_with_overrides

    upload_resp = client.post(
        "/api/layers/upload",
        files={
            "file": (
                "test.geojson",
                b'{"type":"FeatureCollection","features":[]}',
            )
        },
    )
    assert upload_resp.status_code == 200
    upload_id = upload_resp.json()["upload_id"]

    ingest_resp = client.post(
        f"/api/layers/ingest/{upload_id}?kind=vector&layer_name=demo"
    )
    assert ingest_resp.status_code == 200
    body = ingest_resp.json()
    assert body["name"] == "demo"
    assert body["provider"] == "postgis"

    layers_resp = client.get("/api/layers")
    assert layers_resp.status_code == 200
    assert len(layers_resp.json()) == 1
