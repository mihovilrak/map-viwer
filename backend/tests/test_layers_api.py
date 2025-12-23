"""API endpoint tests for the layers management endpoints.

This module provides tests for the /api/layers endpoints in the FastAPI
application, covering:
    - Listing all available vector and raster layers,
    - Ensuring correct contract for the empty and non-empty layer repository.

All repository operations are monkeypatched for isolation and deterministic
results. These tests validate that the layer listing API contract remains
consistent, including with real and mocked layer metadata. Layer repository
and settings are always injected using dependency overrides
per project testability standards.

See Also:
    - backend/app/api/layers.py for API implementation,
    - backend/app/db/database.py for repository protocol.
"""

from __future__ import annotations

from backend.app.db import models as db_models


def test_list_layers_empty(
    app_with_overrides: tuple,
) -> None:
    """Test listing layers when repository is empty."""
    app, client = app_with_overrides

    response = client.get("/api/layers")
    assert response.status_code == 200
    assert response.json() == []


def test_list_layers_multiple(
    app_with_overrides: tuple,
    test_repo,
) -> None:
    """Test listing multiple layers."""
    app, client = app_with_overrides
    repo = test_repo

    layer1 = db_models.LayerMetadata(
        id="layer1",
        name="cities",
        source="/path1",
        provider="postgis",
        table_name="cities",
        geom_type="Point",
        srid=3857,
        bbox=None,
        local_path=None,
    )
    layer2 = db_models.LayerMetadata(
        id="layer2",
        name="rivers",
        source="/path2",
        provider="postgis",
        table_name="rivers",
        geom_type="LineString",
        srid=3857,
        bbox=None,
        local_path=None,
    )
    repo.add(layer1)
    repo.add(layer2)

    response = client.get("/api/layers")
    assert response.status_code == 200
    layers_data = response.json()
    assert len(layers_data) == 2
    names = {layer["name"] for layer in layers_data}
    assert names == {"cities", "rivers"}


def test_get_layer_bbox_not_found(
    app_with_overrides: tuple,
) -> None:
    """Test getting bbox for non-existent layer returns 404."""
    app, client = app_with_overrides

    response = client.get("/api/layers/nonexistent/bbox")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_get_layer_bbox_with_bbox(
    app_with_overrides: tuple,
    test_repo,
) -> None:
    """Test getting bbox for layer with bounding box."""
    app, client = app_with_overrides
    repo = test_repo

    layer = db_models.LayerMetadata(
        id="layer1",
        name="test",
        source="/path",
        provider="postgis",
        table_name="test",
        geom_type="Point",
        srid=3857,
        bbox=(-20037508.34, -20037508.34, 20037508.34, 20037508.34),
        local_path=None,
    )
    repo.add(layer)

    response = client.get("/api/layers/layer1/bbox")
    assert response.status_code == 200
    assert response.json()["bbox"] == [
        -20037508.34,
        -20037508.34,
        20037508.34,
        20037508.34,
    ]


def test_get_layer_bbox_none_bbox(
    app_with_overrides: tuple,
    test_repo,
) -> None:
    """Test getting bbox for layer with None bbox."""
    app, client = app_with_overrides
    repo = test_repo

    layer = db_models.LayerMetadata(
        id="layer2",
        name="test",
        source="/path",
        provider="postgis",
        table_name="test",
        geom_type="Point",
        srid=3857,
        bbox=None,
        local_path=None,
    )
    repo.add(layer)

    response = client.get("/api/layers/layer2/bbox")
    assert response.status_code == 200
    assert response.json()["bbox"] is None
