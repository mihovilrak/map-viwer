"""File-based tracking of asynchronous ingestion jobs.

Each job is a JSON document at ``<storage_dir>/jobs/<job_id>.json``. Writes
are atomic (temp file + ``os.replace``) so readers never see partial JSON.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from app.core.config import Settings
from app.services.upload_storage import is_valid_id

logger = logging.getLogger(__name__)

JobStatus = Literal["pending", "processing", "completed", "failed"]
_ACTIVE: tuple[JobStatus, ...] = ("pending", "processing")


def _now() -> str:
    return datetime.datetime.now(tz=datetime.UTC).isoformat()


class IngestionJobService:
    """Create, read and update ingestion jobs."""

    def __init__(self, settings: Settings) -> None:
        """Bind the service to the configured jobs directory."""
        self.jobs_dir = settings.jobs_dir

    def _path(self, job_id: str) -> Path | None:
        if not is_valid_id(job_id):
            return None
        return self.jobs_dir / f"{uuid.UUID(job_id).hex}.json"

    def _write(self, job: dict[str, Any]) -> None:
        path = self._path(job["job_id"])
        if path is None:  # pragma: no cover - ids are generated internally
            raise ValueError("invalid job id")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(job, fh, indent=2)
            Path(tmp).replace(path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def create_job(
        self,
        *,
        upload_id: str,
        filename: str,
        kind: Literal["vector", "raster"],
        layer_name: str,
    ) -> dict[str, Any]:
        """Create a new job in ``pending`` state.

        Args:
            upload_id: Upload directory id the job will process.
            filename: Sanitized upload filename.
            kind: ``"vector"`` or ``"raster"``.
            layer_name: Display name for the resulting layer.

        Returns:
            The job document.
        """
        job: dict[str, Any] = {
            "job_id": uuid.uuid4().hex,
            "upload_id": upload_id,
            "filename": filename,
            "kind": kind,
            "layer_name": layer_name,
            "status": "pending",
            "error": None,
            "layer": None,
            "created_at": _now(),
            "updated_at": _now(),
        }
        self._write(job)
        return job

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a job document, or ``None`` if unknown or invalid."""
        path = self._path(job_id)
        if path is None or not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        job.update(fields, updated_at=_now())
        self._write(job)
        return job

    def mark_processing(self, job_id: str) -> dict[str, Any]:
        """Move a job to ``processing``."""
        return self._update(job_id, status="processing")

    def fail(self, job_id: str, error: str) -> dict[str, Any]:
        """Move a job to ``failed`` with a user-facing error message."""
        return self._update(job_id, status="failed", error=error)

    def complete(self, job_id: str, layer: dict[str, Any]) -> dict[str, Any]:
        """Move a job to ``completed`` and attach the created layer."""
        return self._update(job_id, status="completed", layer=layer)

    def fail_stale_jobs(self) -> int:
        """Mark jobs left active by a previous process as failed.

        Background tasks die with the process, so on startup every job still
        ``pending``/``processing`` can never finish.

        Returns:
            Number of jobs that were marked failed.
        """
        if not self.jobs_dir.is_dir():
            return 0
        count = 0
        for path in self.jobs_dir.glob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except OSError, ValueError:
                logger.warning("Skipping unreadable job file %s", path.name)
                continue
            if job.get("status") in _ACTIVE:
                self.fail(job["job_id"], "Interrupted by server restart")
                count += 1
        return count

    def purge_finished_jobs(self, max_age_hours: float) -> int:
        """Delete finished job files older than ``max_age_hours``.

        Completed and failed jobs, unreadable job files and leftover temp
        files are removed once their last write is older than the cutoff.
        Active jobs are never touched.

        Args:
            max_age_hours: Retention period; ``0`` disables purging.

        Returns:
            Number of files deleted.
        """
        if max_age_hours <= 0 or not self.jobs_dir.is_dir():
            return 0
        cutoff = time.time() - max_age_hours * 3600
        count = 0
        for path in self.jobs_dir.iterdir():
            try:
                if not path.is_file() or path.stat().st_mtime >= cutoff:
                    continue
                if path.suffix == ".json":
                    try:
                        job = json.loads(path.read_text(encoding="utf-8"))
                    except ValueError:
                        job = None
                    if isinstance(job, dict) and job.get("status") in _ACTIVE:
                        continue
                elif path.suffix != ".tmp":
                    continue
                path.unlink()
                count += 1
            except OSError:
                logger.warning("Could not purge job file %s", path.name)
        return count
