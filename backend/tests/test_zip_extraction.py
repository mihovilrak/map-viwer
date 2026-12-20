"""Tests for zip archive inspection (``resolve_zip_source``)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.core.config import Settings
from app.services.ingestion import resolve_zip_source


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def test_prefers_shapefile(tmp_path: Path, settings: Settings) -> None:
    z = _zip(
        tmp_path / "a.zip",
        {"data.geojson": b"{}", "roads.shp": b"x", "roads.dbf": b"x"},
    )
    assert resolve_zip_source(z, settings) == f"/vsizip/{z}/roads.shp"


def test_nested_directory(tmp_path: Path, settings: Settings) -> None:
    z = _zip(tmp_path / "a.zip", {"dir/sub/layer.gpkg": b"x", "readme.txt": b"x"})
    assert resolve_zip_source(z, settings) == f"/vsizip/{z}/dir/sub/layer.gpkg"


def test_shortest_path_wins(tmp_path: Path, settings: Settings) -> None:
    z = _zip(tmp_path / "a.zip", {"deep/dir/b.shp": b"x", "a.shp": b"x"})
    assert resolve_zip_source(z, settings).endswith("/a.shp")


def test_ignores_hidden_and_macosx(tmp_path: Path, settings: Settings) -> None:
    z = _zip(
        tmp_path / "a.zip",
        {"__MACOSX/._roads.shp": b"x", ".hidden.shp": b"x", "real.geojson": b"{}"},
    )
    assert resolve_zip_source(z, settings).endswith("/real.geojson")


def test_case_insensitive_extension(tmp_path: Path, settings: Settings) -> None:
    z = _zip(tmp_path / "a.zip", {"ROADS.SHP": b"x"})
    assert resolve_zip_source(z, settings).endswith("/ROADS.SHP")


def test_no_dataset(tmp_path: Path, settings: Settings) -> None:
    z = _zip(tmp_path / "a.zip", {"readme.txt": b"x"})
    with pytest.raises(ValueError, match="No supported vector dataset"):
        resolve_zip_source(z, settings)


def test_invalid_zip(tmp_path: Path, settings: Settings) -> None:
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="not a valid zip"):
        resolve_zip_source(bad, settings)


def test_too_many_members(tmp_path: Path, settings: Settings) -> None:
    limited = settings.model_copy(update={"max_zip_members": 2})
    z = _zip(tmp_path / "a.zip", {f"f{i}.shp": b"x" for i in range(3)})
    with pytest.raises(ValueError, match="more than 2 files"):
        resolve_zip_source(z, limited)


def test_zip_bomb_rejected(tmp_path: Path, settings: Settings) -> None:
    limited = settings.model_copy(update={"max_zip_uncompressed_bytes": 1000})
    z = _zip(tmp_path / "a.zip", {"big.geojson": b"0" * 5000})
    assert z.stat().st_size < 1000  # compresses well, expands past the limit
    with pytest.raises(ValueError, match="too large when uncompressed"):
        resolve_zip_source(z, limited)
