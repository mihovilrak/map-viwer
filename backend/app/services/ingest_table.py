"""Table ingestion: CSV, Excel, OpenDocument and dBase files -> plain tables.

A table is stored like a vector layer, in ``layer_data.vec_<layer_id>`` with a
``fid`` primary key, but without a geometry column. Columns named ``x``, ``lat``
or ``wkt`` stay ordinary fields.

The files are read by :mod:`mapviewer.text_tables`, which the tools use too.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from pathlib import Path

from mapviewer.postgis import copy_text_table
from mapviewer.text_tables import inspect_csv, read_rows, to_csv
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.models import LayerMetadata
from app.services.ingest_vector import SCHEMA, drop_table, table_name_for
from app.services.layer_tables import set_timeout
from app.utils.files import check_zip
from app.utils.gdal_helpers import run_command

__all__ = ["ingest_table", "inspect_csv", "load_table", "read_rows"]


def ingest_table(
    source: Path,
    *,
    layer_id: str,
    layer_name: str,
    original_filename: str,
    settings: Settings,
    pool: ConnectionPool,
) -> LayerMetadata:
    """Load a file without geometry as a new table.

    Args:
        source: The uploaded file; its folder is used for temporary files.
        layer_id: Id of the layer to create; determines the table name.
        layer_name: Display name.
        original_filename: Uploaded filename, recorded as the layer source.
        settings: Application settings.
        pool: Database connection pool.

    Returns:
        Metadata for the new table (not yet persisted in the repository).

    Raises:
        CommandError: If GDAL cannot read the file.
        ValueError: If the file is not a table.
    """
    table = table_name_for(layer_id)
    load_table(source, table, workdir=source.parent, settings=settings, pool=pool)
    return LayerMetadata(
        id=layer_id,
        name=layer_name,
        source=original_filename,
        provider="table",
        table_name=table,
    )


def load_table(
    source: Path,
    table: str,
    *,
    workdir: Path,
    settings: Settings,
    pool: ConnectionPool,
    stopped: Callable[[], bool] | None = None,
) -> None:
    """Load a file without geometry into a new database table.

    Args:
        source: A ``.csv``, ``.xlsx``, ``.ods`` or ``.dbf`` file.
        table: Name of the table; it is dropped if something fails.
        workdir: Folder for temporary files.
        settings: Application settings.
        pool: Database connection pool.
        stopped: Whether to give up.

    Raises:
        CommandError: If GDAL cannot read the file.
        ValueError: If the file is not a table, or the work was stopped.
    """
    timeout = settings.command_timeout_seconds

    def run(command: Sequence[str]) -> str:
        return run_command(command, timeout=timeout, stopped=stopped)

    def check() -> None:
        if stopped is not None and stopped():
            raise ValueError("Cancelled")

    text_columns: Collection[int] = ()
    if source.suffix.lower() != ".csv":
        if source.suffix.lower() in (".xlsx", ".ods"):
            check_zip(source, settings)  # both are zip archives
        source, text_columns = to_csv(source, workdir, run)
    layout = inspect_csv(source, text_columns, check=check)
    try:
        with pool.connection() as conn:
            set_timeout(conn, timeout)
            copy_text_table(conn, SCHEMA, table, layout, check)
    except Exception:
        drop_table(pool, table)
        raise
