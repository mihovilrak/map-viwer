"""The workspace of a run: temporary tables, programs, and stopping them."""

from __future__ import annotations

import contextlib
import re
import threading
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path

import psycopg
from mapviewer import CancelledError, RunContext, Table, ToolError, Vector
from mapviewer.files import FileLimits
from mapviewer.postgis import GEOMETRY, Workspace
from mapviewer.web import WebRules
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.services.layer_tables import NO_GEOMETRY
from app.utils.gdal_helpers import CommandError, run_process

_REPEAT_SECONDS = 1.0
_CANCEL_TIMEOUT = 5.0
_MAX_WARNINGS = 20


class Interrupter:
    """Cancels a run, including the query or program it is waiting for."""

    def __init__(self, context: RunContext) -> None:
        """Create the interrupter of a run.

        Args:
            context: Context of the whole run.
        """
        self.context = context
        self._connections: list[psycopg.Connection] = []
        self._lock = threading.Lock()
        self._ended = threading.Event()

    @property
    def stopped(self) -> bool:
        """Whether the run was cancelled."""
        return self.context.cancelled

    @contextlib.contextmanager
    def watch(self, conn: psycopg.Connection) -> Generator[None]:
        """Cancel the queries of a connection if the run is cancelled."""
        with self._lock:
            self._connections.append(conn)
        try:
            self.context.check_cancelled()
            yield
        finally:
            with self._lock:
                self._connections.remove(conn)

    def stop(self) -> None:
        """Cancel the run. Programs notice it by themselves, queries do not."""
        self.context.cancel()
        threading.Thread(target=self._cancel_queries, daemon=True).start()

    def end(self) -> None:
        """Tell the interrupter that the run is over."""
        self._ended.set()

    def _cancel_queries(self) -> None:
        # Repeated, as a tool may be between two queries.
        while not self._ended.is_set():
            # The lock keeps a connection from going back to the pool, where
            # the query of somebody else would be cancelled.
            with self._lock:
                for conn in self._connections:
                    with contextlib.suppress(psycopg.Error):
                        conn.cancel_safe(timeout=_CANCEL_TIMEOUT)
            self._ended.wait(_REPEAT_SECONDS)


class RunWorkspace(Workspace):
    """Workspace whose queries and programs stop when the run is cancelled.

    The names of its tables are written to a journal first, so that they can be
    removed even if the server is killed.
    """

    def __init__(
        self,
        pool: ConnectionPool,
        directory: Path,
        interrupter: Interrupter,
        journal: Path,
        *,
        timeout: float,
        limits: FileLimits | None = None,
        web: WebRules | None = None,
    ) -> None:
        """Create the workspace.

        Args:
            pool: Connections to the database.
            directory: Existing folder for temporary files.
            interrupter: Knows whether the run was cancelled.
            journal: File the table names are added to.
            timeout: Seconds that a statement or program may take.
            limits: How large files from users may be.
            web: What tools may load from the web.
        """
        super().__init__(pool, directory, timeout=timeout, limits=limits, web=web)
        self.interrupter = interrupter
        self._journal = journal

    @contextlib.contextmanager
    def connection(self) -> Generator[psycopg.Connection]:
        """Open a transaction, see :meth:`mapviewer.postgis.Workspace.connection`."""
        try:
            with super().connection() as conn, self.interrupter.watch(conn):
                yield conn
        except ToolError as exc:
            if self.interrupter.stopped:
                raise CancelledError("Cancelled") from None
            if isinstance(exc.__cause__, psycopg.errors.UndefinedColumn) and re.search(
                rf"\b{GEOMETRY}\b", str(exc)
            ):
                raise ToolError(NO_GEOMETRY) from None
            raise

    def new_table(self) -> str:
        """Reserve the name of a new table; it is removed after the run."""
        name = super().new_table()
        with self._journal.open("a", encoding="utf-8") as file:
            file.write(f"{name}\n")
        return name

    def run_program(
        self,
        command: Sequence[str],
        context: RunContext,
        *,
        env: Mapping[str, str] | None = None,
    ) -> str:
        """Run a program, see :meth:`mapviewer.postgis.Workspace.run_program`.

        Raises:
            CancelledError: If the run was cancelled.
            ToolError: If the program fails, is missing or takes too long.
        """
        try:
            out, err = run_process(
                command,
                env=env,
                timeout=self.timeout,
                stopped=lambda: self.interrupter.stopped,
            )
        except CommandError as exc:
            context.check_cancelled()
            raise ToolError(str(exc)) from exc
        lines = [line.strip() for line in err.splitlines() if line.strip()]
        for line in lines[:_MAX_WARNINGS]:
            context.log(line, "warning")
        return out

    def owned(self, data: Table) -> Table:
        """Return a table that can be taken over.

        That is the table itself if this workspace made it. A tool may also
        return its input, or only some rows of a table; those are copied.
        """
        if data.table in self._tables and data.fids is None:
            return data
        query = sql.SQL("SELECT * FROM {} AS t").format(self.relation(data))
        if isinstance(data, Vector):
            return self.create_vector(query, srid=data.srid, name=data.name)
        return self.create_table(query, name=data.name)
