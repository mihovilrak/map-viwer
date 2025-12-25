"""Unit tests for tile helper functions.

This module tests utility functions used in tile serving endpoints,
including URL building and validation functions.
"""

from __future__ import annotations

from app.api import tiles


def test_build_tegola_url() -> None:
    """Test Tegola URL construction."""
    url = tiles._build_tegola_url(
        base="http://tegola:8080",
        layer="cities",
        z=10,
        x=512,
        y=256,
    )
    assert url == "http://tegola:8080/maps/cities/tiles/10/512/256.pbf"


def test_build_tegola_url_different_base() -> None:
    """Test Tegola URL with different base URL."""
    url = tiles._build_tegola_url(
        base="https://tegola.example.com",
        layer="test_layer",
        z=0,
        x=0,
        y=0,
    )
    assert url == "https://tegola.example.com/maps/test_layer/tiles/0/0/0.pbf"


def test_build_tegola_url_special_characters() -> None:
    """Test Tegola URL with layer names containing underscores."""
    url = tiles._build_tegola_url(
        base="http://localhost:8080",
        layer="test_layer_123",
        z=5,
        x=10,
        y=20,
    )
    assert url == "http://localhost:8080/maps/test_layer_123/tiles/5/10/20.pbf"
