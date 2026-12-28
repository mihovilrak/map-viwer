"""Runs of tools: their state, log, results and files.

Each run is a JSON document at ``<storage_dir>/runs/<run_id>.json``, with a folder
of the same name for its files. The state of a running tool is kept in memory
and written to disk now and then, so frequent progress reports cost little.
"""

from __future__ import annotations

import collections
import copy
import datetime
import decimal
import json
import logging
import math
import shutil
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from mapviewer import LogEntry

from app.services.upload_storage import is_valid_id
from app.utils.files import write_json

logger = logging.getLogger(__name__)

RunStatus = Literal["pending", "processing", "completed", "failed", "cancelled"]
EndStatus = Literal["completed", "failed", "cancelled"]

INTERRUPTED = "Interrupted by server restart"
MAX_LOG_LINES = 1000
"""Lines kept of a log; the oldest ones are left out."""

_MAX_LINE = 2000
_WRITE_SECONDS = 2.0
_ACTIVE = ("pending", "processing")
_JOURNAL = "tables.txt"
_FILES = "files"
_WORK = "work"


def _now() -> str:
    return datetime.datetime.now(tz=datetime.UTC).isoformat()


def json_safe(value: Any) -> Any:
    """Return data of a report as plain JSON data.

    Example:
        >>> json_safe({"mean": float("nan"), "day": datetime.date(2026, 1, 2)})
        {'mean': None, 'day': '2026-01-02'}
    """
    if hasattr(value, "tolist"):  # NumPy numbers and arrays
        value = value.tolist()
    if isinstance(value, decimal.Decimal):
        whole = value.is_finite() and value == value.to_integral_value()
        value = int(value) if whole else float(value)
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [json_safe(v) for v in value]
    if isinstance(value, datetime.date | datetime.time):
        return value.isoformat()
    return str(value)


class RunRecord:
    """The state of one run while it waits or works. Can be used from any thread."""

    def __init__(self, path: Path, document: dict[str, Any]) -> None:
        """Start to keep the state of a run.

        Args:
            path: File to write the state to.
            document: The state.
        """
        self.id: str = document["id"]
        self.folder = path.with_suffix("")
        self._path = path
        self._document = document
        self._log: collections.deque[dict[str, str]] = collections.deque(
            maxlen=MAX_LOG_LINES
        )
        self._dropped = 0
        self._lock = threading.RLock()
        self._written = -math.inf

    @property
    def files_dir(self) -> Path:
        """Folder of the files that can be downloaded."""
        return self.folder / _FILES

    @property
    def work_dir(self) -> Path:
        """Folder of temporary files."""
        return self.folder / _WORK

    @property
    def journal(self) -> Path:
        """File with the names of the temporary tables."""
        return self.folder / _JOURNAL

    @property
    def status(self) -> RunStatus:
        """Where the run is."""
        return self._document["status"]

    @property
    def active(self) -> bool:
        """Whether the run has not ended yet."""
        return self.status in _ACTIVE

    def snapshot(self) -> dict[str, Any]:
        """Return a copy of the state."""
        with self._lock:
            document = copy.deepcopy(self._document)
            document["log"] = list(self._log)
            if self._dropped:
                document["log"][0] = {
                    **document["log"][0],
                    "level": "warning",
                    "message": f"{self._dropped + 1} earlier lines were left out",
                    "source": "",
                }
        return document

    def write(self) -> None:
        """Save the state."""
        with self._lock:
            write_json(self._path, self.snapshot())
            self._written = time.monotonic()

    def _changed(self) -> None:
        """Save the state, unless that was done a moment ago."""
        self._document["updated_at"] = _now()
        if time.monotonic() - self._written < _WRITE_SECONDS:
            return
        try:
            self.write()
        except OSError:
            logger.warning("Could not save the state of run %s", self.id, exc_info=True)

    def add_log(self, entry: LogEntry) -> None:
        """Add a line to the log."""
        with self._lock:
            if len(self._log) == MAX_LOG_LINES:
                self._dropped += 1
            self._log.append(
                {
                    "time": entry.time.isoformat(),
                    "level": entry.level,
                    "message": entry.message[:_MAX_LINE],
                    "source": entry.source,
                }
            )
            self._changed()

    def set_progress(self, fraction: float) -> None:
        """Set the progress, from 0 to 1. It never goes back."""
        with self._lock:
            if fraction > self._document["progress"]:
                self._document["progress"] = fraction
                self._changed()

    def add(
        self, kind: Literal["layers", "files", "reports", "selections"], value: Any
    ) -> None:
        """Add a result."""
        with self._lock:
            self._document[kind].append(value)
            self._changed()

    def set_item(self, index: int, status: RunStatus, error: str | None) -> None:
        """Set how far an item of a batch is."""
        with self._lock:
            self._document["items"][index].update(status=status, error=error)
            self._changed()

    def start(self) -> None:
        """Move the run to ``processing``."""
        with self._lock:
            self._document["status"] = "processing"
            self._written = -math.inf
            self._changed()

    def finish(
        self,
        status: EndStatus,
        error: str | None = None,
    ) -> bool:
        """End the run, unless it already ended.

        Args:
            status: How it ended.
            error: Message for the user, if it failed.

        Returns:
            Whether this call ended it.
        """
        with self._lock:
            if not self.active:
                return False
            self._document.update(status=status, error=error, updated_at=_now())
            if status == "completed":
                self._document["progress"] = 1.0
            for item in self._document["items"]:
                if item["status"] in _ACTIVE:
                    item["status"] = "cancelled"
            return True


class RunStore:
    """Creates, finds and removes runs."""

    def __init__(self, root: Path) -> None:
        """Bind the store to a folder.

        Args:
            root: Where runs are kept; created when needed.
        """
        self.root = root
        self._active: dict[str, RunRecord] = {}
        self._lock = threading.Lock()

    def create(self, tool: str, name: str, items: int = 0) -> RunRecord:
        """Create a waiting run.

        Args:
            tool: Id of the tool, or ``pipeline``.
            name: Name for the user.
            items: Number of items, if it is a batch.
        """
        id_ = uuid.uuid4().hex
        now = _now()
        record = RunRecord(
            self.root / f"{id_}.json",
            {
                "id": id_,
                "tool": tool,
                "name": name,
                "status": "pending",
                "progress": 0.0,
                "log": [],
                "error": None,
                "layers": [],
                "files": [],
                "reports": [],
                "selections": [],
                "items": [
                    {"index": i, "status": "pending", "error": None}
                    for i in range(items)
                ],
                "created_at": now,
                "updated_at": now,
            },
        )
        with self._lock:
            self._active[id_] = record
        try:
            record.files_dir.mkdir(parents=True)
            record.work_dir.mkdir()
            record.write()
        except OSError:
            with self._lock:
                self._active.pop(id_)
            raise
        return record

    def close(self, record: RunRecord) -> None:
        """Save a run that has ended, and stop keeping it in memory."""
        shutil.rmtree(record.work_dir, ignore_errors=True)
        try:
            record.write()
        except OSError:
            # It stays in memory, so that its result can still be seen.
            logger.exception("Could not save the result of run %s", record.id)
            return
        with self._lock:
            self._active.pop(record.id, None)

    def get(self, run_id: str) -> dict[str, Any] | None:
        """Return the state of a run, or ``None`` if there is none."""
        if not is_valid_id(run_id):
            return None
        id_ = uuid.UUID(run_id).hex
        with self._lock:
            record = self._active.get(id_)
        if record is not None:
            return record.snapshot()
        try:
            return json.loads((self.root / f"{id_}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def file(self, run_id: str, name: str) -> Path | None:
        """Return the path of a result file, or ``None`` if there is none."""
        run = self.get(run_id)
        if run is None or all(name != file["name"] for file in run["files"]):
            return None
        path = self.root / run["id"] / _FILES / name
        return path if path.is_file() else None

    # --- housekeeping

    def _ended(self) -> list[tuple[Path, dict[str, Any] | None]]:
        """List the documents on disk of runs that this process does not run."""
        found: list[tuple[Path, dict[str, Any] | None]] = []
        if not self.root.is_dir():
            return found
        with self._lock:
            active = set(self._active)
        for path in self.root.glob("*.json"):
            if path.stem in active:
                continue
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except OSError, ValueError:
                logger.warning("Unreadable run file %s", path.name)
                document = None
            found.append((path, document if isinstance(document, dict) else None))
        return found

    def fail_stale(self) -> int:
        """Mark runs that a previous process left unfinished as failed.

        Returns:
            Number of these runs.
        """
        count = 0
        for path, document in self._ended():
            if document is None or document.get("status") not in _ACTIVE:
                continue
            document.update(status="failed", error=INTERRUPTED, updated_at=_now())
            write_json(path, document)
            shutil.rmtree(path.with_suffix("") / _WORK, ignore_errors=True)
            count += 1
        return count

    def leftover_tables(self) -> dict[Path, list[str]]:
        """Return the temporary tables of runs that ended without cleaning up.

        Returns:
            Table names by journal file; delete the file once they are removed.
        """
        return {
            journal: journal.read_text(encoding="utf-8").split()
            for path, _ in self._ended()
            if (journal := path.with_suffix("") / _JOURNAL).is_file()
        }

    def purge(self, max_age_hours: float) -> int:
        """Delete ended runs and their files after some time.

        Args:
            max_age_hours: How long they are kept; ``0`` keeps them forever.

        Returns:
            Number of deleted runs.
        """
        if max_age_hours <= 0:
            return 0
        cutoff = time.time() - max_age_hours * 3600
        count = 0
        for path, _ in self._ended():
            folder = path.with_suffix("")
            try:
                # The tables in a journal have to be removed first.
                if path.stat().st_mtime >= cutoff or (folder / _JOURNAL).exists():
                    continue
                shutil.rmtree(folder, ignore_errors=True)
                path.unlink()
                count += 1
            except OSError:
                logger.warning("Could not delete run %s", path.stem)
        return count
