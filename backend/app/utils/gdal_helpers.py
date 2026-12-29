"""Thin, safe wrapper around GDAL/OGR command-line tools."""

from __future__ import annotations

import logging
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

_POLL_SECONDS = 0.25

_DRIVERS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        (".geojson", ".json"), ("GeoJSON", "GeoJSONSeq", "ESRIJSON", "TopoJSON")
    ),
    ".shp": ("ESRI Shapefile",),
    ".dbf": ("ESRI Shapefile",),
    ".gpkg": ("GPKG",),
    ".kml": ("LIBKML", "KML"),
    ".kmz": ("LIBKML",),
    ".gml": ("GML",),
    ".gpx": ("GPX",),
    ".dxf": ("DXF",),
    ".fgb": ("FlatGeobuf",),
    ".xlsx": ("XLSX",),
    ".ods": ("ODS",),
    **dict.fromkeys((".tif", ".tiff", ".geotiff"), ("GTiff",)),
    ".img": ("HFA",),
    ".jp2": ("JP2OpenJPEG",),
}
"""GDAL drivers by file extension."""


def input_driver(path: str) -> str | None:
    """Return the main GDAL driver of a file type, ``None`` if it is not known.

    Example:
        >>> input_driver("/data/dem.TIF")
        'GTiff'
    """
    drivers = _DRIVERS.get(Path(path).suffix.lower())
    return drivers[0] if drivers else None


def input_options(path: str) -> list[str]:
    """Return options that open an uploaded file only as what it claims to be.

    GDAL looks at the content of a file, not at its name. Without this, a
    "GeoJSON" file could be a virtual dataset that reads other files of the
    server or addresses in its network.

    Example:
        >>> input_options("/data/dem.tif")
        ['-if', 'GTiff']
    """
    drivers = _DRIVERS.get(Path(path).suffix.lower(), ())
    return [part for driver in drivers for part in ("-if", driver)]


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


def run_process(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    stopped: Callable[[], bool] | None = None,
) -> tuple[str, str]:
    """Run a command without a shell and return what it printed.

    Args:
        command: Argument vector; the first element is the executable.
        env: Extra environment variables merged over ``os.environ``. Use this
            for secrets (e.g. ``PGPASSWORD``) so they never appear in argv.
        timeout: Seconds before the process is killed.
        stopped: Asked several times a second; the process is killed when it
            returns true.

    Returns:
        Captured standard output and standard error.

    Raises:
        CommandError: On non-zero exit, timeout, missing executable, or if the
            process was stopped.
    """
    argv = [str(part) for part in command]
    logger.debug("Running %s", argv[0])
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env={**os.environ, **env} if env else None,
        )
    except FileNotFoundError as exc:
        raise CommandError(argv, None, f"{argv[0]} not found on PATH") from exc
    deadline = None if timeout is None else time.monotonic() + timeout
    with proc:
        try:
            while True:
                try:
                    out, err = proc.communicate(timeout=_POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    if stopped is not None and stopped():
                        raise CommandError(argv, None, "cancelled") from None
                    if deadline is not None and time.monotonic() > deadline:
                        raise CommandError(
                            argv, None, f"timed out after {timeout:.0f}s"
                        ) from None
        except BaseException:
            proc.kill()
            raise
    if proc.returncode != 0:
        raise CommandError(argv, proc.returncode, err or "")
    return out, err


def run_command(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    stopped: Callable[[], bool] | None = None,
) -> str:
    """Run a command as :func:`run_process` and return its standard output.

    Raises:
        CommandError: On non-zero exit, timeout, missing executable, or if the
            process was stopped.
    """
    return run_process(command, env=env, timeout=timeout, stopped=stopped)[0]
