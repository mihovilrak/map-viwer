import io

import pytest

from app.services.upload_storage import (
    UploadStorage,
    UploadTooLargeError,
    is_valid_id,
    sanitize_filename,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\windows\\evil.shp", "evil.shp"),
        ("my map (1).geojson", "my_map__1_.geojson"),
        (".hidden.tif", "hidden.tif"),
        ("", "upload"),
        (None, "upload"),
        ("..", "upload"),
    ],
)
def test_sanitize_filename(raw: str | None, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_sanitize_truncates_keeping_extension() -> None:
    name = sanitize_filename("a" * 500 + ".geojson")
    assert len(name) == 200
    assert name.endswith(".geojson")


def test_is_valid_id() -> None:
    assert is_valid_id("0" * 32)
    assert not is_valid_id("../x")


def test_save_and_delete(settings) -> None:
    storage = UploadStorage(settings)
    upload_id, path = storage.save(io.BytesIO(b"data"), "a.geojson", 10)
    assert path.read_bytes() == b"data"
    assert path.parent == storage.directory(upload_id)
    storage.delete(upload_id)
    assert not path.parent.exists()


def test_save_rejects_too_large_and_cleans_up(settings) -> None:
    storage = UploadStorage(settings)
    with pytest.raises(UploadTooLargeError):
        storage.save(io.BytesIO(b"x" * 11), "a.tif", 10)
    assert list(settings.uploads_dir.iterdir()) == []


def test_directory_rejects_traversal(settings) -> None:
    with pytest.raises(ValueError, match="Invalid upload id"):
        UploadStorage(settings).directory("../../etc")


def test_remove_all(settings, tmp_path) -> None:
    storage = UploadStorage(settings)
    storage.save(io.BytesIO(b"a"), "a.geojson", 10)
    storage.save(io.BytesIO(b"b"), "b.geojson", 10)
    stray = settings.uploads_dir / "not-an-upload"
    stray.mkdir()
    assert storage.remove_all() == 2
    assert [p.name for p in settings.uploads_dir.iterdir()] == ["not-an-upload"]
    settings.storage_dir = tmp_path / "nowhere"
    assert UploadStorage(settings).remove_all() == 0
