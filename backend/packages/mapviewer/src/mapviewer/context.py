"""What a running tool can use: log, progress, cancelling and resources."""

from __future__ import annotations

import dataclasses
import datetime
import threading
from collections.abc import Callable, Mapping
from typing import Any, Literal

from mapviewer.errors import CancelledError

Level = Literal["info", "warning", "error"]


@dataclasses.dataclass(slots=True, frozen=True)
class LogEntry:
    """One line of the log.

    Attributes:
        time: When it was written (UTC).
        level: Severity.
        message: Text for the user.
        source: Step or batch item that wrote it; empty for a single tool.
    """

    time: datetime.datetime
    level: Level
    message: str
    source: str = ""


class RunContext:
    """Log, progress and cancelling of one run.

    Steps and batch items get a child: it writes to the same log, reports its
    progress as a part of the whole, and is cancelled with its parent.

    Attributes:
        resources: Things the caller provides to tools, such as a database
            pool or a working directory.
        source: Prefix of the log entries.
    """

    def __init__(
        self,
        *,
        resources: Mapping[str, Any] | None = None,
        on_log: Callable[[LogEntry], None] | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> None:
        """Create the context of a new run.

        Args:
            resources: Made available to tools as :attr:`resources`.
            on_log: Called for every log entry.
            on_progress: Called with the progress, from 0 to 1.
        """
        self.resources: Mapping[str, Any] = resources or {}
        self.source = ""
        self._entries: list[LogEntry] = []
        self._parent: RunContext | None = None
        self._cancelled = threading.Event()
        self._on_log = on_log
        self._on_progress = on_progress

    @property
    def entries(self) -> list[LogEntry]:
        """The log of this context, including its children."""
        return list(self._entries)

    def log(self, message: str, level: Level = "info") -> None:
        """Write a line to the log."""
        now = datetime.datetime.now(tz=datetime.UTC)
        self._add(LogEntry(now, level, message, self.source))

    def _add(self, entry: LogEntry) -> None:
        self._entries.append(entry)
        if self._on_log is not None:
            self._on_log(entry)
        if self._parent is not None:
            self._parent._add(entry)

    def progress(self, fraction: float) -> None:
        """Report progress from 0 to 1, and stop here if the run is cancelled.

        Raises:
            CancelledError: If the run was cancelled.
        """
        self.check_cancelled()
        if self._on_progress is not None:
            self._on_progress(max(0.0, min(1.0, fraction)))

    def cancel(self) -> None:
        """Ask the run to stop; tools do so at their next progress report."""
        self._cancelled.set()

    @property
    def cancelled(self) -> bool:
        """Whether this run, or the run it is a part of, was cancelled."""
        return self._cancelled.is_set() or (
            self._parent is not None and self._parent.cancelled
        )

    def check_cancelled(self) -> None:
        """Raise :class:`CancelledError` if the run was cancelled."""
        if self.cancelled:
            raise CancelledError("Cancelled")

    def child(
        self, source: str, on_progress: Callable[[float], None] | None = None
    ) -> RunContext:
        """Create the context of a part of this run.

        Args:
            source: Name of the part, shown in the log.
            on_progress: Called with the progress of the part.
        """
        child = RunContext(resources=self.resources, on_progress=on_progress)
        child._parent = self
        child.source = f"{self.source}/{source}" if self.source else source
        return child
