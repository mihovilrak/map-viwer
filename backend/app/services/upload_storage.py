"""Storage of raw uploaded files.

Each upload gets its own directory ``<storage_dir>/uploads/<upload_id>/``
containing the file under a sanitized name. The directory is removed once the
ingestion job finishes, since the ingested data lives in PostGIS / the COG
cache afterwards.
"""

from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from app.core.config import Settings

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_CHUNK_SIZE = 1024 * 1024


class UploadTooLargeError(Exception):
    """The uploaded stream exceeded the configured size limit."""


def sanitize_filename(filename: str | None) -> str:
    """Reduce a client-supplied filename to a safe basename.

    Strips any directory components (POSIX or Windows style), replaces
    characters outside ``[A-Za-z0-9._-]`` and removes leading dots so the
    result can never escape the target directory or be a hidden file.

    Args:
        filename: Name as sent by the client; may be ``None``.

    Returns:
        A non-empty safe filename.

    Example:
        >>> sanitize_filename("../../etc/passwd")
        'passwd'
        >>> sanitize_filename("my map (1).geojson")
        'my_map__1_.geojson'
    """
    base = PurePosixPath((filename or "").replace("\\", "/")).name
    base = _UNSAFE_CHARS.sub("_", base).lstrip(".")
    return base[-200:] or "upload"


def is_valid_id(value: str) -> bool:
    """Return ``True`` if *value* is a UUID (any standard textual form)."""
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


class UploadStorage:
    """Writes uploads to disk under per-upload directories."""

    def __init__(self, settings: Settings, root: Path | None = None) -> None:
        """Bind the storage to a directory.

        Args:
            settings: Application settings.
            root: Where to store files; the uploads directory if left out.
        """
        self.root = root or settings.uploads_dir

    def save(
        self, stream: BinaryIO, filename: str | None, max_bytes: int
    ) -> tuple[str, Path]:
        """Copy a binary stream to a fresh upload directory.

        This is blocking I/O; call it from a worker thread in async code.

        Args:
            stream: Readable binary file object.
            filename: Client-supplied filename (sanitized here).
            max_bytes: Size limit; exceeding it aborts and cleans up.

        Returns:
            ``(upload_id, path_to_saved_file)``.

        Raises:
            UploadTooLargeError: If the stream is larger than ``max_bytes``.
        """
        upload_id = uuid.uuid4().hex
        directory = self.root / upload_id
        directory.mkdir(parents=True)
        dest = directory / sanitize_filename(filename)
        written = 0
        try:
            with dest.open("wb") as out:
                while chunk := stream.read(_CHUNK_SIZE):
                    written += len(chunk)
                    if written > max_bytes:
                        raise UploadTooLargeError(
                            f"File exceeds maximum size of {max_bytes} bytes"
                        )
                    out.write(chunk)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return upload_id, dest

    def directory(self, upload_id: str) -> Path:
        """Return the directory of an upload.

        Raises:
            ValueError: If ``upload_id`` is not a UUID.
        """
        if not is_valid_id(upload_id):
            raise ValueError(f"Invalid upload id: {upload_id!r}")
        return self.root / upload_id

    def delete(self, upload_id: str) -> None:
        """Remove an upload directory and everything in it (idempotent)."""
        shutil.rmtree(self.directory(upload_id), ignore_errors=True)

    def remove_all(self) -> int:
        """Remove every upload directory.

        Only safe when no job can be running, i.e. at startup after
        :meth:`~app.services.ingestion_job.IngestionJobService.fail_stale_jobs`:
        uploads of interrupted jobs are otherwise never cleaned up.

        Returns:
            Number of upload directories removed.
        """
        if not self.root.is_dir():
            return 0
        count = 0
        for entry in self.root.iterdir():
            if entry.is_dir() and is_valid_id(entry.name):
                shutil.rmtree(entry, ignore_errors=True)
                count += 1
        return count
