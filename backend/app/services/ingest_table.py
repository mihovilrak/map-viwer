"""Table ingestion: CSV, Excel, OpenDocument and dBase files -> plain tables.

A table is stored like a vector layer, in ``layer_data.vec_<layer_id>`` with a
``fid`` primary key, but without a geometry column. Columns named ``x``, ``lat``
or ``wkt`` stay ordinary fields.

CSV files are read here and not with ``ogr2ogr``, so that codes such as ``00123``
stay text, column names stay as they are, and files in older encodings work.
The other formats are converted to CSV by ``ogr2ogr`` first.
"""

from __future__ import annotations

import codecs
import csv
import dataclasses
import datetime
import json
import logging
import re
import uuid
from collections.abc import Callable, Collection, Iterator, Sequence
from pathlib import Path

from mapviewer.postgis import unique_name
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.models import LayerMetadata
from app.services.ingest_vector import SCHEMA, drop_table, table_name_for
from app.services.layer_tables import (
    GEOMETRY_FIELD,
    ID_FIELD,
    set_timeout,
)
from app.utils.files import check_zip
from app.utils.gdal_helpers import input_options, run_command

logger = logging.getLogger(__name__)

MAX_COLUMNS = 1500
"""PostgreSQL allows 1600 columns; tools need a few of their own."""

_DELIMITERS = ",;\t|"
_SAFE_DIGITS = 15
"""Longest whole number that a decimal field always holds exactly."""

_MAX_CELL = 64 * 1024 * 1024
_CHECK_ROWS = 10_000
_CHUNK = 1024 * 1024

# No leading zeros or plus signs: those are codes and phone numbers.
_INTEGER = re.compile(r"-?(?:0|[1-9]\d{0,17})", re.ASCII)
# At most 15 digits before the point; longer numbers would lose digits.
_DECIMAL = re.compile(
    r"-?(?:(?:0|[1-9]\d{0,14})(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,2})?", re.ASCII
)
_DATE = re.compile(r"\d{4}([-/])\d\d\1\d\d", re.ASCII)
_TIME = re.compile(
    r"\d{4}([-/])\d\d\1\d\d[ T]\d\d:\d\d(?::\d\d(?:\.\d{1,6})?)?"
    r"(?P<zone>Z|[+-]\d\d(?::?\d\d)?)?",
    re.ASCII,
)


@dataclasses.dataclass(slots=True, frozen=True)
class TextTable:
    """How to read a CSV file.

    Attributes:
        path: The file.
        encoding: Python name of the encoding.
        delimiter: Character between the values.
        names: Column names, made unique.
        types: PostgreSQL types of the columns.
    """

    path: Path
    encoding: str
    delimiter: str
    names: tuple[str, ...]
    types: tuple[str, ...]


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
    text_columns: Collection[int] = ()
    if source.suffix.lower() != ".csv":
        source, text_columns = _convert(source, workdir, settings, stopped)
    layout = inspect_csv(source, text_columns)
    columns = [sql.Identifier(name) for name in layout.names]
    target = sql.Identifier(SCHEMA, table)
    try:
        with pool.connection() as conn:
            set_timeout(conn, timeout)
            conn.execute(
                sql.SQL("CREATE TABLE {} ({} serial PRIMARY KEY, {})").format(
                    target,
                    sql.Identifier(ID_FIELD),
                    sql.SQL(", ").join(
                        sql.SQL("{} {}").format(name, _TYPES[type_])
                        for name, type_ in zip(columns, layout.types, strict=True)
                    ),
                )
            )
            statement = sql.SQL("COPY {} ({}) FROM STDIN").format(
                target, sql.SQL(", ").join(columns)
            )
            with conn.cursor() as cur, cur.copy(statement) as copy:
                for number, row in enumerate(read_rows(layout)):
                    if number % _CHECK_ROWS == 0 and stopped is not None and stopped():
                        raise ValueError("Cancelled")
                    copy.write_row(row)
    except Exception:
        drop_table(pool, table)
        raise


def _convert(
    source: Path,
    workdir: Path,
    settings: Settings,
    stopped: Callable[[], bool] | None,
) -> tuple[Path, set[int]]:
    """Convert the first sheet of a file to CSV.

    Returns:
        The CSV file, and the positions of the columns that hold text.
    """
    if source.suffix.lower() in (".xlsx", ".ods"):
        check_zip(source, settings)  # both are zip archives
    timeout = settings.command_timeout_seconds
    options = [
        *("--config", "OGR_XLSX_HEADERS", "FORCE"),
        *("--config", "OGR_ODS_HEADERS", "FORCE"),
        *input_options(str(source)),
    ]
    info = json.loads(
        run_command(
            ["ogrinfo", "-json", "-so", "-nomd", "-nocount", *options, str(source)],
            timeout=timeout,
            stopped=stopped,
        )
    )
    sheet = next((x["name"] for x in info.get("layers", []) if x.get("fields")), None)
    if sheet is None:
        raise ValueError("The file contains no table")
    dest = workdir / f"{uuid.uuid4().hex}.csv"
    run_command(
        [
            *("ogr2ogr", "-f", "CSV", "-lco", "CREATE_CSVT=YES"),
            *options,
            *(str(dest), str(source), sheet),
        ],
        timeout=timeout,
        stopped=stopped,
    )
    types = next(csv.reader([dest.with_suffix(".csvt").read_text(encoding="utf-8")]))
    return dest, {i for i, type_ in enumerate(types) if type_.startswith("String")}


def inspect_csv(path: Path, text_columns: Collection[int] = ()) -> TextTable:
    """Find out how a CSV file is written and what its columns hold.

    The whole file is read, so a type fits every value in its column. The first
    row must hold the column names.

    Args:
        path: The file.
        text_columns: Positions of columns that are text whatever they hold.

    Raises:
        ValueError: If the file is not a table.
    """
    csv.field_size_limit(_MAX_CELL)
    encoding = _encoding(path)
    delimiter, header = _header(path, encoding)
    if len(header) > MAX_COLUMNS:
        raise ValueError(f"The table has more than {MAX_COLUMNS} columns")
    types: list[str | None] = [
        "text" if i in text_columns else None for i in range(len(header))
    ]
    long = [False] * len(header)
    for row in _raw_rows(path, encoding, delimiter, len(header)):
        for i, value in enumerate(row):
            if value and types[i] != "text":
                value = value.strip()
                types[i] = _widen(types[i], value, long=long[i])
                if types[i] == "bigint" and len(value) > _SAFE_DIGITS:
                    long[i] = True
    return TextTable(
        path, encoding, delimiter, _names(header), tuple(t or "text" for t in types)
    )


def read_rows(table: TextTable) -> Iterator[list[str | None]]:
    """Read the rows after the header, ready to be copied to the database.

    Raises:
        ValueError: If a row has more values than the table has columns.
    """
    for row in _raw_rows(table.path, table.encoding, table.delimiter, len(table.names)):
        yield [
            None if not value else value if type_ == "text" else _clean(value, type_)
            for value, type_ in zip(row, table.types, strict=True)
        ]


def _widen(type_: str | None, value: str, *, long: bool) -> str:
    """Return the type that holds a value and everything found before it.

    Args:
        type_: Type so far; ``None`` if there were no values yet.
        value: The next value.
        long: Whether there were numbers that a decimal would round.
    """
    if type_ is None:
        return next((name for name, fits in _KINDS.items() if fits(value)), "text")
    if _KINDS[type_](value):
        return type_
    if type_ == "bigint" and not long and _KINDS["double precision"](value):
        return "double precision"
    return "text"


def _clean(value: str, type_: str) -> str:
    value = value.strip()
    return value.replace("/", "-") if type_.startswith(("date", "timestamp")) else value


def _is_date(value: str) -> bool:
    if not _DATE.fullmatch(value):
        return False
    try:
        datetime.date.fromisoformat(value.replace("/", "-"))
    except ValueError:
        return False
    return True


def _is_time(value: str, *, zone: bool) -> bool:
    match = _TIME.fullmatch(value)
    if match is None or (match["zone"] is not None) != zone:
        return False
    try:
        datetime.datetime.fromisoformat(value.replace("/", "-"))
    except ValueError:
        return False
    return True


_TYPES = {
    "text": sql.SQL("text"),
    "bigint": sql.SQL("bigint"),
    "double precision": sql.SQL("double precision"),
    "boolean": sql.SQL("boolean"),
    "date": sql.SQL("date"),
    "timestamp": sql.SQL("timestamp"),
    "timestamptz": sql.SQL("timestamptz"),
}

# PostgreSQL types with a test for their values, narrowest first.
_KINDS: dict[str, Callable[[str], bool]] = {
    "bigint": lambda v: _INTEGER.fullmatch(v) is not None,
    "double precision": lambda v: _DECIMAL.fullmatch(v) is not None,
    "boolean": lambda v: v.lower() in ("true", "false"),
    "date": _is_date,
    "timestamp": lambda v: _is_time(v, zone=False),
    "timestamptz": lambda v: _is_time(v, zone=True),
}


def _encoding(path: Path) -> str:
    """Return the encoding: Unicode if the file is valid, else Windows or Latin."""
    with path.open("rb") as file:
        start = file.read(4)
    if start.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    for encoding in ("utf-8-sig", "cp1250"):
        try:
            with path.open(encoding=encoding) as text:
                while text.read(_CHUNK):
                    pass
        except UnicodeDecodeError:
            continue
        return encoding
    return "latin-1"


def _header(path: Path, encoding: str) -> tuple[str, list[str]]:
    """Return the delimiter that finds the most columns, and the column names."""
    best: tuple[str, list[str]] = (",", [])
    for delimiter in _DELIMITERS:
        with path.open(encoding=encoding, newline="") as file:
            try:
                row = next((r for r in csv.reader(file, delimiter=delimiter) if r), [])
            except csv.Error as exc:
                raise ValueError(f"The file cannot be read as CSV: {exc}") from None
        if len(row) > len(best[1]):
            best = delimiter, row
    if not any(name.strip() for name in best[1]):
        raise ValueError("The file is empty or has no column names in the first row")
    return best


def _raw_rows(
    path: Path, encoding: str, delimiter: str, width: int
) -> Iterator[list[str]]:
    """Read the rows after the header, all with the same number of values."""
    with path.open(encoding=encoding, newline="") as file:
        reader = csv.reader(file, delimiter=delimiter)
        header = True
        try:
            for row in reader:
                if not row:
                    continue
                if header:
                    header = False
                    continue
                if len(row) > width and any(row[width:]):
                    raise ValueError(
                        f"Line {reader.line_num} has more values than there are"
                        " columns in the first line"
                    )
                if any("\x00" in value for value in row):
                    raise ValueError("The file is not a text file")
                yield row[:width] + [""] * (width - len(row))
        except csv.Error as exc:
            raise ValueError(
                f"Line {reader.line_num} cannot be read as CSV: {exc}"
            ) from None


def _names(header: Sequence[str]) -> tuple[str, ...]:
    """Return column names the database accepts, as close to the header as possible."""
    names: list[str] = []
    for number, text in enumerate(header, 1):
        name = "".join(c for c in text if c.isprintable()).strip()
        name = name or f"field_{number}"
        if name.lower() in (ID_FIELD, GEOMETRY_FIELD):
            name = f"{name}_1"
        names.append(unique_name(name, set(names)))  # also shortens it
    return tuple(names)
