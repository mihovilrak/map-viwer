"""Runs tools, pipelines and batches in a few background threads."""

from __future__ import annotations

import collections
import dataclasses
import logging
import shutil
import threading
import time
import uuid
from typing import Any

import psycopg
from mapviewer import CancelledError, RunContext, ToolError
from mapviewer.web import WebRules
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.database import LayerRepository
from app.services.ingest_vector import SCHEMA
from app.services.toolbox.delivery import Delivery
from app.services.toolbox.listing import INTERNAL_ERROR, user_message
from app.services.toolbox.requests import Item, RunRequest
from app.services.toolbox.runs import INTERRUPTED, EndStatus, RunRecord, RunStore
from app.services.toolbox.sources import Sources
from app.services.toolbox.uploads import ToolUploads
from app.services.toolbox.workspace import Interrupter, RunWorkspace
from app.utils.files import file_limits

logger = logging.getLogger(__name__)

MAX_WAITING = 100
"""Runs that may wait for a free thread."""

SHUTDOWN_SECONDS = 5.0


def web_rules(settings: Settings) -> WebRules:
    """Return what tools may load from the web: as much as can be uploaded."""
    return WebRules(max_bytes=settings.max_upload_size_bytes)


class BusyError(Exception):
    """Too many runs are waiting already."""


@dataclasses.dataclass(slots=True, frozen=True)
class _Job:
    """A run with everything it needs.

    Attributes:
        leftovers: Folders of workspaces whose tables could not be removed.
    """

    request: RunRequest
    record: RunRecord
    context: RunContext
    interrupter: Interrupter
    pool: ConnectionPool
    repo: LayerRepository
    leftovers: list[str] = dataclasses.field(default_factory=list)


class ToolRunner:
    """Runs tools in the background, a few at a time.

    The threads are daemons, so a tool that does not stop cannot keep the server
    from shutting down.

    Attributes:
        store: State and results of the runs.
        uploads: Files uploaded as inputs.
    """

    def __init__(self, settings: Settings) -> None:
        """Create a runner; threads are started when they are needed.

        Args:
            settings: Application settings.
        """
        self.store = RunStore(settings.runs_dir)
        self.uploads = ToolUploads(settings)
        self._settings = settings
        self._waiting: collections.deque[_Job] = collections.deque()
        self._running: dict[str, _Job] = {}
        self._threads: list[threading.Thread] = []
        self._changed = threading.Condition()
        self._closing = False

    # --- called by the API

    def submit(
        self, request: RunRequest, *, pool: ConnectionPool, repo: LayerRepository
    ) -> dict[str, Any]:
        """Queue a run.

        Args:
            request: What to run; it must have been checked.
            pool: Database connection pool.
            repo: The stored layers.

        Returns:
            The state of the new run.

        Raises:
            BusyError: If too many runs are waiting, or the server shuts down.
        """
        with self._changed:
            if self._closing or len(self._waiting) >= MAX_WAITING:
                raise BusyError("Too many tools are waiting to run; try again later")
            record = self.store.create(
                request.id,
                request.tool.name,
                len(request.items) if request.batch else 0,
            )
            context = RunContext(on_log=record.add_log, on_progress=record.set_progress)
            self._waiting.append(
                _Job(request, record, context, Interrupter(context), pool, repo)
            )
            if len(self._threads) < self._settings.max_concurrent_runs:
                thread = threading.Thread(
                    target=self._work, name=f"tool-{len(self._threads)}", daemon=True
                )
                self._threads.append(thread)
                thread.start()
            self._changed.notify()
        return record.snapshot()

    def cancel(self, run_id: str) -> dict[str, Any] | None:
        """Cancel a waiting or running run; one that has ended stays as it is.

        Returns:
            The state of the run, or ``None`` if there is none.
        """
        run = self.store.get(run_id)
        if run is None:
            return None
        with self._changed:
            job = self._running.get(run["id"])
            waiting = next((j for j in self._waiting if j.record.id == run["id"]), None)
            if waiting is not None:
                self._waiting.remove(waiting)
        if waiting is not None:
            waiting.record.finish("cancelled")
            self.store.close(waiting.record)
        elif job is not None:
            job.interrupter.stop()
        return self.store.get(run_id)

    def shutdown(self, timeout: float = SHUTDOWN_SECONDS) -> None:
        """Stop all runs.

        Args:
            timeout: Seconds to wait for running tools to stop.
        """
        with self._changed:
            self._closing = True
            waiting, running = list(self._waiting), list(self._running.values())
            self._waiting.clear()
            self._changed.notify_all()
        for job in waiting:
            job.record.finish("failed", INTERRUPTED)
            self.store.close(job.record)
        for job in running:
            job.interrupter.stop()
        deadline = time.monotonic() + timeout
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))

    def housekeeping(self, pool: ConnectionPool) -> None:
        """Remove old runs and uploads, and tables that a crash left behind.

        Args:
            pool: Database connection pool.
        """
        for journal, tables in self.store.leftover_tables().items():
            _drop_leftovers(pool, tables)
            journal.unlink(missing_ok=True)
        runs = self.store.purge(self._settings.job_retention_hours)
        uploads = self.uploads.purge()
        if runs or uploads:
            logger.info("Removed %d old run(s) and %d upload(s)", runs, uploads)

    # --- in the threads

    def _work(self) -> None:
        """Run jobs until the server shuts down."""
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._waiting or self._closing)
                if self._closing:
                    return
                job = self._waiting.popleft()
                self._running[job.record.id] = job
            try:
                self._run(job)
            except Exception:
                # For example a full disk; the client must not wait forever.
                logger.exception("Run %s could not be ended", job.record.id)
                job.interrupter.end()
                job.record.finish("failed", INTERNAL_ERROR)
                self.store.close(job.record)
            finally:
                with self._changed:
                    self._running.pop(job.record.id, None)

    def _run(self, job: _Job) -> None:
        """Run a job to its end and record how it ended."""
        record, context = job.record, job.context
        started = time.monotonic()
        status: EndStatus = "completed"
        error: str | None = None
        shared = self._workspace(job)
        try:
            record.start()
            context.log(f"{job.request.tool.name} started")
            sources = Sources(shared, context, job.repo, self.uploads, self._settings)
            if job.request.batch:
                error = self._run_items(job, sources)
                status = "failed" if error else "completed"
            else:
                self._run_item(job, job.request.items[0], sources, context)
        except Exception as exc:
            status, error = self._explain(job, exc)
        finally:
            self._clean_up(job, shared)
            job.interrupter.end()
        if status == "completed":
            context.log(f"Finished in {time.monotonic() - started:.1f} s")
        elif error:
            context.log(error, "error")
        else:
            context.log("Cancelled", "warning")
        if not job.leftovers:
            record.journal.unlink(missing_ok=True)
        record.finish(status, error)
        self.store.close(record)

    def _explain(self, job: _Job, exc: Exception) -> tuple[EndStatus, str | None]:
        """Return the status and message for an error."""
        if isinstance(exc, CancelledError) or job.context.cancelled:
            return ("failed", INTERRUPTED) if self._closing else ("cancelled", None)
        message = user_message(exc)
        if message == INTERNAL_ERROR:
            logger.error("Run %s failed", job.record.id, exc_info=exc)
        else:
            logger.info("Run %s failed: %s", job.record.id, message)
        return "failed", message

    def _run_items(self, job: _Job, sources: Sources) -> str | None:
        """Run the items of a batch one after the other.

        Returns:
            A message if none of them worked.
        """
        record, items = job.record, job.request.items
        failed = 0
        for index, item in enumerate(items):

            def report(fraction: float, done: int = index) -> None:
                job.context.progress((done + fraction) / len(items))

            context = job.context.child(str(index + 1), report)
            record.set_item(index, "processing", None)
            try:
                self._run_item(job, item, sources, context, number=index + 1)
            except Exception as exc:
                status, error = self._explain(job, exc)
                record.set_item(index, status, error)
                if job.context.cancelled:
                    raise
                failed += 1
                context.log(error or INTERNAL_ERROR, "error")
            else:
                record.set_item(index, "completed", None)
            report(1)
        if failed == len(items):
            return "All items failed"
        if failed:
            job.context.log(f"{failed} of {len(items)} items failed", "warning")
        return None

    def _run_item(
        self,
        job: _Job,
        item: Item,
        sources: Sources,
        context: RunContext,
        *,
        number: int = 0,
    ) -> None:
        """Run the tool once and deliver its results.

        Args:
            job: The run.
            item: Inputs and settings.
            sources: Finds the inputs.
            context: Log and progress of this call.
            number: Number of the item in a batch, from 1.
        """
        tool, output = job.request.tool, job.request.output
        inputs = sources.resolve(tool, item)
        target = inputs.first if output.mode == "in_place" else None
        if output.mode == "in_place" and target is None:
            raise ToolError("Only a stored layer can be changed itself")
        workspace = self._workspace(job)
        context.resources = {"workspace": workspace}
        try:
            results = tool.run(inputs.values, item.params, context)
            Delivery(
                record=job.record,
                workspace=workspace,
                context=context,
                repo=job.repo,
                settings=self._settings,
                output=output,
            ).deliver(
                tool,
                results,
                target=target,
                label=(inputs.label or str(number)) if number else "",
            )
        finally:
            self._clean_up(job, workspace)

    def _workspace(self, job: _Job) -> RunWorkspace:
        folder = job.record.work_dir / uuid.uuid4().hex
        folder.mkdir(parents=True)
        return RunWorkspace(
            job.pool,
            folder,
            job.interrupter,
            job.record.journal,
            timeout=self._settings.command_timeout_seconds,
            limits=file_limits(self._settings),
            web=web_rules(self._settings),
        )

    def _clean_up(self, job: _Job, workspace: RunWorkspace) -> None:
        """Remove temporary data. What cannot be removed now is removed later."""
        try:
            workspace.cleanup()
        except psycopg.Error:
            logger.exception("Could not remove temporary tables")
            job.leftovers.append(workspace.directory.name)
        shutil.rmtree(workspace.directory, ignore_errors=True)


def _drop_leftovers(pool: ConnectionPool, tables: list[str]) -> None:
    """Drop temporary tables, except those that became layers."""
    with pool.connection() as conn:
        for table in tables:
            used = conn.execute(
                "SELECT 1 FROM layers WHERE table_name = %s", (table,)
            ).fetchone()
            if used is None:
                conn.execute(
                    sql.SQL("DROP TABLE IF EXISTS {}").format(
                        sql.Identifier(SCHEMA, table)
                    )
                )
