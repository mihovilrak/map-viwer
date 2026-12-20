"""Tests for upload request validation."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import config


@pytest.mark.parametrize("filename", ["photo.png", "script.py", "noext", "a.exe"])
def test_unsupported_extension(client: TestClient, filename: str) -> None:
    resp = client.post("/api/layers/upload", files={"file": (filename, b"x")})
    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("Unsupported file type")


@pytest.mark.parametrize("name", ["<script>", "a;b", "x" * 101, "-dash"])
def test_invalid_layer_name(client: TestClient, name: str) -> None:
    resp = client.post(
        "/api/layers/upload",
        files={"file": ("a.geojson", b"{}")},
        data={"layer_name": name},
    )
    assert resp.status_code == 422
    assert "Layer name" in resp.json()["detail"]


def test_blank_layer_name_uses_default(
    client: TestClient, fake_ingest: list[dict[str, Any]]
) -> None:
    resp = client.post(
        "/api/layers/upload",
        files={"file": ("rivers.geojson", b"{}")},
        data={"layer_name": "   "},
    )
    assert resp.status_code == 202
    assert fake_ingest[0]["layer_name"] == "rivers"


def test_missing_file(client: TestClient) -> None:
    assert client.post("/api/layers/upload").status_code == 422


def test_upload_too_large(
    client: TestClient,
    settings: config.Settings,
    fake_ingest: list[dict[str, Any]],
) -> None:
    small = settings.model_copy(update={"max_upload_size_bytes": 10})
    client.app.dependency_overrides[config.get_settings] = lambda: small  # ty: ignore[missing-attribute]
    resp = client.post("/api/layers/upload", files={"file": ("big.geojson", b"x" * 11)})
    assert resp.status_code == 413
    assert fake_ingest == []
    assert list(small.uploads_dir.iterdir()) == []


def test_upload_requires_database(settings: config.Settings) -> None:
    from app import main

    app = main.create_app()
    app.dependency_overrides[config.get_settings] = lambda: settings
    resp = TestClient(app).post(
        "/api/layers/upload", files={"file": ("a.geojson", b"{}")}
    )
    assert resp.status_code == 503
