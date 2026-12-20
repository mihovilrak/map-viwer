"""Tests for the upload + job polling API (ingestion functions faked)."""

from __future__ import annotations

import io
import zipfile
from typing import Any

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.database import InMemoryLayerRepository


def _upload(client: TestClient, filename: str, data: bytes = b"{}", **form: str):
    return client.post(
        "/api/layers/upload",
        files={"file": (filename, data, "application/octet-stream")},
        data=form,
    )


def test_upload_vector_completes(
    client: TestClient,
    fake_ingest: list[dict[str, Any]],
    repo: InMemoryLayerRepository,
    settings: Settings,
) -> None:
    resp = _upload(client, "points.geojson", layer_name="My points")
    assert resp.status_code == 202
    body = resp.json()
    assert body["filename"] == "points.geojson"
    assert body["status"] == "pending"

    # Background task already ran (TestClient runs them synchronously).
    job = client.get(f"/api/layers/jobs/{body['job_id']}").json()
    assert job["status"] == "completed", job
    assert job["kind"] == "vector"
    assert job["layer"]["name"] == "My points"
    assert job["layer"]["provider"] == "postgis"
    assert len(repo.all()) == 1
    assert fake_ingest[0]["layer_name"] == "My points"
    assert not (settings.uploads_dir / body["upload_id"]).exists()


def test_upload_default_layer_name(
    client: TestClient, fake_ingest: list[dict[str, Any]]
) -> None:
    resp = _upload(client, "--roads 2024.geojson")
    assert resp.status_code == 202
    # Filename is sanitized (space -> "_"), then leading "-" is stripped.
    assert fake_ingest[0]["layer_name"] == "roads_2024"


def test_upload_raster(client: TestClient, fake_ingest: list[dict[str, Any]]) -> None:
    resp = _upload(client, "dem.tif", b"II*\x00")
    assert resp.status_code == 202
    job = client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert job["layer"]["provider"] == "cog"
    assert fake_ingest[0]["kind"] == "raster"


def test_upload_zip(client: TestClient, fake_ingest: list[dict[str, Any]]) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("roads.shp", b"x")
    resp = _upload(client, "roads.zip", buf.getvalue())
    assert resp.status_code == 202
    assert fake_ingest[0]["source"].startswith("/vsizip/")
    assert fake_ingest[0]["source"].endswith("/roads.shp")


def test_upload_failure_is_reported(
    client: TestClient, fake_ingest: list[dict[str, Any]]
) -> None:
    resp = _upload(client, "empty.zip", b"not a zip")
    assert resp.status_code == 202
    job = client.get(f"/api/layers/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "failed"
    assert "zip" in job["error"]
    assert job["layer"] is None
    assert fake_ingest == []


def test_upload_sanitizes_filename(
    client: TestClient, fake_ingest: list[dict[str, Any]]
) -> None:
    resp = _upload(client, "../../etc/evil.geojson")
    assert resp.status_code == 202
    assert resp.json()["filename"] == "evil.geojson"


def test_job_not_found(client: TestClient) -> None:
    assert client.get(f"/api/layers/jobs/{'a' * 32}").status_code == 404
    assert client.get("/api/layers/jobs/..%2F..%2Fetc").status_code == 404
