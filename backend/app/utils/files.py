"""Small file helpers."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from mapviewer import files

from app.core.config import Settings


def write_json(path: Path, data: Any) -> None:
    """Write a JSON file in one step, so that readers never see half of it.

    Args:
        path: File to create or replace; its folder is created if needed.
        data: JSON data.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def file_limits(settings: Settings) -> files.FileLimits:
    """Return the limits of uploaded archives for the tools."""
    return files.FileLimits(
        zip_members=settings.max_zip_members,
        zip_bytes=settings.max_zip_uncompressed_bytes,
    )


def check_zip(path: Path, settings: Settings) -> list[zipfile.ZipInfo]:
    """List the files in a zip archive that is not a zip bomb.

    Args:
        path: The archive.
        settings: Application settings with the zip limits.

    Returns:
        The files, without folders.

    Raises:
        ValueError: If the archive is invalid or too large.
    """
    return files.check_zip(path, file_limits(settings))
