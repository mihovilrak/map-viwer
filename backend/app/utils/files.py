"""Small file helpers."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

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
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
    except zipfile.BadZipFile as exc:
        raise ValueError("Uploaded file is not a valid zip archive") from exc
    if len(infos) > settings.max_zip_members:
        raise ValueError(f"Zip archive has more than {settings.max_zip_members} files")
    if sum(i.file_size for i in infos) > settings.max_zip_uncompressed_bytes:
        raise ValueError("Zip archive is too large when uncompressed")
    return infos
