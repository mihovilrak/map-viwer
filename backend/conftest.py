"""Pytest configuration to expose the backend package for imports.

This module provides reusable fixtures for testing, including:
- Test settings configuration
- In-memory repository instances
- Mock ingestion functions
- FastAPI app and test client setup
"""

from __future__ import annotations

import os
import pathlib
import sys

if "PROJ_LIB" in os.environ:
    proj_lib = os.environ["PROJ_LIB"]
    if "OSGeo4W" in proj_lib:
        del os.environ["PROJ_LIB"]

from typing import TYPE_CHECKING, Any

import pytest

BACKEND_DIR = pathlib.Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import testclient  # noqa: E402

from app import main  # noqa: E402
from app.api import ingest as api_ingest  # noqa: E402
from app.api import layers as api_layers  # noqa: E402
from app.api import tiles as api_tiles  # noqa: E402
from app.core import config  # noqa: E402
from app.db import database  # noqa: E402
from app.db import models as db_models  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator

    import fastapi


@pytest.fixture
def test_settings(tmp_path: pathlib.Path) -> config.Settings:
    """Create test settings pointing to temporary directories.

    Args:
        tmp_path: Pytest temporary directory fixture.

    Returns:
        Settings instance with temporary storage directories.
    """
    settings = config.Settings(
        storage_dir=tmp_path / "uploads",
        raster_cache_dir=tmp_path / "cog",
        allow_origins=["*"],
    )
    settings.ensure_directories()
    return settings


@pytest.fixture
def test_repo() -> database.InMemoryLayerRepository:
    """Create an in-memory layer repository for testing.

    Returns:
        InMemoryLayerRepository instance for isolated testing.
    """
    return database.InMemoryLayerRepository()


@pytest.fixture
def mock_vector_ingest() -> Any:
    """Create a mock vector ingestion function.

    Returns:
        Mock function that returns test LayerMetadata for vector layers.
    """

    def _mock_ingest(
        source_path: pathlib.Path,
        layer_name: str,
        _settings: config.Settings,
    ) -> db_models.LayerMetadata:
        """Mock ingest_vector_to_postgis to return test metadata."""
        return db_models.LayerMetadata(
            id="test-vector-1",
            name=layer_name,
            source=str(source_path),
            provider="postgis",
            table_name=layer_name,
            geom_type="Polygon",
            srid=3857,  # Should be 3857 after transformation
            bbox=(-20037508.34, -20037508.34, 20037508.34, 20037508.34),
            local_path=None,
        )

    return _mock_ingest


@pytest.fixture
def mock_raster_ingest(tmp_path: pathlib.Path) -> Any:
    """Create a mock raster ingestion function.

    Args:
        tmp_path: Pytest temporary directory fixture.

    Returns:
        Mock function that returns test LayerMetadata for raster layers.
    """

    def _mock_ingest(
        source_path: pathlib.Path,
        settings: config.Settings,
    ) -> db_models.LayerMetadata:
        """Mock ingest_raster to return test metadata."""
        cog_path = tmp_path / "test_cog.tif"
        cog_path.write_bytes(b"fake_cog_data")
        return db_models.LayerMetadata(
            id="test-raster-1",
            name=source_path.stem,
            source=str(source_path),
            provider="cog",
            table_name=None,
            geom_type="raster",
            srid=None,
            bbox=(-20037508.34, -20037508.34, 20037508.34, 20037508.34),
            local_path=str(cog_path),
        )

    return _mock_ingest


@pytest.fixture
def app_with_overrides(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: config.Settings,
    test_repo: database.InMemoryLayerRepository,
    mock_vector_ingest: Any,
    mock_raster_ingest: Any,
) -> Iterator[tuple[fastapi.FastAPI, testclient.TestClient]]:
    """Create FastAPI app with dependency overrides for testing.

    Sets up:
    - Test settings
    - In-memory repository
    - Mock ingestion functions

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        test_settings: Test settings fixture.
        test_repo: Test repository fixture.
        mock_vector_ingest: Mock vector ingestion fixture.
        mock_raster_ingest: Mock raster ingestion fixture.

    Returns:
        Tuple of (FastAPI app, TestClient) with all dependencies overridden.
    """

    def _get_settings() -> config.Settings:
        return test_settings

    def _get_repo(
        _settings: config.Settings,
    ) -> database.LayerRepositoryProtocol:
        return test_repo

    monkeypatch.setattr(config, "get_settings", _get_settings)
    monkeypatch.setattr(database, "get_layer_repository", _get_repo)
    monkeypatch.setattr("app.db.database.get_layer_repository", _get_repo)
    monkeypatch.setattr("app.core.config.get_settings", _get_settings)

    monkeypatch.setattr(
        "app.services.ingest_vector.ingest_vector_to_postgis",
        mock_vector_ingest,
    )
    monkeypatch.setattr(
        "app.services.ingest_raster.ingest_raster",
        mock_raster_ingest,
    )

    app = main.create_app()
    app.dependency_overrides[api_ingest._get_repo] = lambda: test_repo
    app.dependency_overrides[api_layers._get_repo] = lambda: test_repo
    app.dependency_overrides[api_tiles._get_repo] = lambda: test_repo

    client = testclient.TestClient(app)

    yield app, client

    app.dependency_overrides.clear()
