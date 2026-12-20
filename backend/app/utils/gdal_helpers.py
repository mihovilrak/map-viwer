"""Thin, safe wrapper around GDAL/OGR command-line tools."""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)


class CommandError(RuntimeError):
    """A GDAL/OGR subprocess failed, timed out or could not be started.

    Attributes:
        command: The argv that was executed.
        returncode: Process exit code, or ``None`` if it never finished.
        stderr: Captured standard error output.
    """

    def __init__(
        self, command: Sequence[str], returncode: int | None, stderr: str
    ) -> None:
        """Store failure details; the message shows the tool and summary."""
        self.command = list(command)
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"{self.tool} failed: {self.summary}")

    @property
    def tool(self) -> str:
        """Name of the executable that failed."""
        return Path(self.command[0]).name if self.command else "command"

    @property
    def summary(self) -> str:
        """Last non-empty stderr line, suitable for showing to users."""
        lines = [ln.strip() for ln in self.stderr.splitlines() if ln.strip()]
        return lines[-1] if lines else f"exit code {self.returncode}"


def run_command(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> str:
    """Run a command without a shell and return its stdout.

    Args:
        command: Argument vector; the first element is the executable.
        env: Extra environment variables merged over ``os.environ``. Use this
            for secrets (e.g. ``PGPASSWORD``) so they never appear in argv.
        timeout: Seconds before the process is killed.

    Returns:
        Captured standard output.

    Raises:
        CommandError: On non-zero exit, timeout, or missing executable.
    """
    argv = [str(part) for part in command]
    logger.debug("Running %s", argv[0])
    full_env = {**os.environ, **env} if env else None
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            env=full_env,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise CommandError(argv, None, f"{argv[0]} not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise CommandError(argv, None, f"timed out after {timeout:.0f}s") from exc
    if proc.returncode != 0:
        raise CommandError(argv, proc.returncode, proc.stderr or "")
    return proc.stdout
