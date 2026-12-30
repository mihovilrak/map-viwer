"""Files that are uploaded only to be the input of a tool."""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import BinaryIO, Literal

from app.core.config import Settings
from app.services.ingestion import detect_file_kind, resolve_zip_source
from app.services.upload_storage import UploadStorage, is_valid_id
from app.utils.files import write_json

logger = logging.getLogger(__name__)

RETENTION_HOURS = 24.0
"""How long the files are kept."""

UploadType = Literal["vector", "raster", "table", "file"]
# Uploaded names never start with a dot, so this cannot be one of them.
_INFO = ".info.json"


@dataclasses.dataclass(slots=True, frozen=True)
class Upload:
    """An uploaded file.

    Attributes:
        id: Id for requests.
        path: Where it is.
        type: Kind of data; ``file`` if it is not a data set the app can read.
    """

    id: str
    path: Path
    type: UploadType

    @property
    def filename(self) -> str:
        """Name of the file."""
        return self.path.name


class ToolUploads:
    """Keeps uploaded inputs for a day."""

    def __init__(self, settings: Settings) -> None:
        """Bind the storage to the configured folder."""
        self._settings = settings
        self._storage = UploadStorage(settings, settings.tool_uploads_dir)

    def save(self, stream: BinaryIO, filename: str | None) -> Upload:
        """Store a file.

        Args:
            stream: Its content.
            filename: Name as sent by the client.

        Raises:
            UploadTooLargeError: If it is larger than uploads may be.
        """
        id_, path = self._storage.save(
            stream, filename, self._settings.max_upload_size_bytes
        )
        type_: UploadType = detect_file_kind(path.name) or "file"
        if path.suffix.lower() == ".zip":
            try:
                resolve_zip_source(path, self._settings)
            except ValueError:
                type_ = "file"
        write_json(path.with_name(_INFO), {"filename": path.name, "type": type_})
        return Upload(id_, path, type_)

    def get(self, upload_id: str) -> Upload | None:
        """Return an uploaded file, or ``None`` if it does not exist any more."""
        if not is_valid_id(upload_id):
            return None
        id_ = uuid.UUID(upload_id).hex
        folder = self._storage.directory(id_)
        try:
            info = json.loads((folder / _INFO).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        path = folder / info["filename"]
        return Upload(id_, path, info["type"]) if path.is_file() else None

    def purge(self, max_age_hours: float = RETENTION_HOURS) -> int:
        """Delete old files.

        Returns:
            Number of deleted files.
        """
        if not self._storage.root.is_dir():
            return 0
        cutoff = time.time() - max_age_hours * 3600
        count = 0
        for folder in self._storage.root.iterdir():
            try:
                if folder.stat().st_mtime < cutoff:
                    shutil.rmtree(folder)
                    count += 1
            except OSError:
                logger.warning("Could not delete the upload %s", folder.name)
        return count
