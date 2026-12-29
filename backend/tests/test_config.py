from pathlib import Path
from typing import Any

import pytest

from app.core import config


def _settings(**kwargs: Any) -> config.Settings:
    return config.Settings(_env_file=None, **kwargs)


def test_defaults() -> None:
    s = _settings()
    assert s.max_upload_size_bytes == 512 * 1024**2
    assert s.allow_origins == ["http://localhost:5173"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('["http://a", "http://b"]', ["http://a", "http://b"]),
        ("http://a, http://b ,", ["http://a", "http://b"]),
        ("http://a", ["http://a"]),
    ],
)
def test_allow_origins_from_env(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: list[str]
) -> None:
    monkeypatch.setenv("ALLOW_ORIGINS", raw)
    assert _settings().allow_origins == expected


def test_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db:5432/x")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    s = _settings()
    assert s.database_url == "postgresql://u:p@db:5432/x"
    assert s.jobs_dir == tmp_path / "jobs"
    assert s.uploads_dir == tmp_path / "uploads"


def test_ensure_directories(tmp_path: Path) -> None:
    s = _settings(storage_dir=tmp_path / "s", raster_cache_dir=tmp_path / "c")
    s.ensure_directories()
    assert s.uploads_dir.is_dir()
    assert s.jobs_dir.is_dir()
    assert s.runs_dir.is_dir()
    assert s.tool_uploads_dir.is_dir()
    assert s.raster_cache_dir.is_dir()


def test_invalid_limits_rejected() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        _settings(max_upload_size_bytes=0)


def test_get_settings_is_cached() -> None:
    assert config.get_settings() is config.get_settings()
