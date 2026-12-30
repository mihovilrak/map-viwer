"""Tables in text files (CSV): encoding, delimiter, and what the columns hold.

They are read here and not with GDAL, so that codes such as ``00123`` stay text, column
names stay as they are, and files in older encodings work. Spreadsheets are turned
into CSV by GDAL first, see :func:`to_csv`.
"""

from __future__ import annotations

import codecs
import contextlib
import csv
import dataclasses
import datetime
import json
import re
import uuid
from collections.abc import Callable, Collection, Generator, Iterator, Sequence
from pathlib import Path
from typing import TextIO

from mapviewer.data import GEOMETRY, ID, unique_name
from mapviewer.files import FileError, input_options, layer_argument

MAX_COLUMNS = 1500
"""PostgreSQL allows 1600 columns; tools need a few of their own."""

_DELIMITERS = ",;\t|"
_SAFE_DIGITS = 15
"""Longest whole number that a decimal field always holds exactly."""

_MAX_CELL = 64 * 1024 * 1024
_CHUNK = 1024 * 1024
_CHECK_ROWS = 10_000

Check = Callable[[], None]
"""Called now and then while a file is read; it raises to stop the work."""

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
        header: Column names as they are in the file.
        skip: Lines before the one with the column names.
    """

    path: Path
    encoding: str
    delimiter: str
    names: tuple[str, ...]
    types: tuple[str, ...]
    header: tuple[str, ...] = ()
    skip: int = 0


def to_csv(
    source: Path,
    workdir: Path,
    run: Callable[[Sequence[str]], str],
    sheet: str = "",
) -> tuple[Path, set[int]]:
    """Convert a sheet of a spreadsheet, or a dBase file, to CSV.

    Args:
        source: An ``.xlsx``, ``.ods`` or ``.dbf`` file. The first two are zip
            archives; check them before with :func:`mapviewer.files.check_zip`.
        workdir: Folder for the new file.
        run: Runs a program and returns what it printed.
        sheet: Name of the sheet; the first one with data if empty.

    Returns:
        The CSV file, and the positions of the columns that hold text.

    Raises:
        FileError: If there is no such sheet.
    """
    options = [
        *("--config", "OGR_XLSX_HEADERS", "FORCE"),
        *("--config", "OGR_ODS_HEADERS", "FORCE"),
        *input_options(str(source)),
    ]
    info = json.loads(
        run(["ogrinfo", "-json", "-so", "-nomd", "-nocount", *options, str(source)])
    )
    names = [x["name"] for x in info.get("layers", []) if x.get("fields")]
    if not names:
        raise FileError("The file contains no table")
    if sheet and sheet not in names:
        raise FileError(
            f'There is no sheet "{sheet}" in the file, but: {", ".join(names[:20])}'
        )
    dest = workdir / f"{uuid.uuid4().hex}.csv"
    run(
        [
            *("ogr2ogr", "-f", "CSV", "-lco", "CREATE_CSVT=YES"),
            *options,
            *(str(dest), str(source), layer_argument(sheet or names[0])),
        ]
    )
    types = next(csv.reader([dest.with_suffix(".csvt").read_text(encoding="utf-8")]))
    return dest, {i for i, type_ in enumerate(types) if type_.startswith("String")}


def inspect_csv(
    path: Path,
    text_columns: Collection[int] = (),
    *,
    encoding: str = "",
    delimiter: str = "",
    skip: int = 0,
    check: Check | None = None,
) -> TextTable:
    """Find out how a CSV file is written and what its columns hold.

    The whole file is read, so a type fits every value in its column. The first
    row must hold the column names.

    Args:
        path: The file.
        text_columns: Positions of columns that are text whatever they hold.
        encoding: Python name of the encoding; found out if empty.
        delimiter: Character between the values; found out if empty.
        skip: Lines to leave out at the start.
        check: Called now and then.

    Raises:
        FileError: If the file is not a table.
    """
    csv.field_size_limit(_MAX_CELL)
    encoding = encoding or _encoding(path)
    delimiter, header = _header(path, encoding, delimiter or _DELIMITERS, skip)
    if len(header) > MAX_COLUMNS:
        raise FileError(f"The table has more than {MAX_COLUMNS} columns")
    types: list[str | None] = [
        "text" if i in text_columns else None for i in range(len(header))
    ]
    long = [False] * len(header)
    table = TextTable(
        path, encoding, delimiter, column_names(header), (), tuple(header), skip
    )
    for row in _raw_rows(table, check):
        for i, value in enumerate(row):
            if value and types[i] != "text":
                value = value.strip()
                types[i] = _widen(types[i], value, long=long[i])
                if types[i] == "bigint" and len(value) > _SAFE_DIGITS:
                    long[i] = True
    return dataclasses.replace(table, types=tuple(t or "text" for t in types))


def read_rows(
    table: TextTable, check: Check | None = None
) -> Iterator[list[str | None]]:
    """Read the rows after the header, ready to be copied to the database.

    Raises:
        FileError: If a row has more values than the table has columns.
    """
    for row in _raw_rows(table, check):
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


def _header(
    path: Path, encoding: str, delimiters: str, skip: int
) -> tuple[str, list[str]]:
    """Return the delimiter that finds the most columns, and the column names."""
    best: tuple[str, list[str]] = (delimiters[0], [])
    for delimiter in delimiters:
        with _opened(path, encoding, skip) as file:
            try:
                row = next((r for r in csv.reader(file, delimiter=delimiter) if r), [])
            except csv.Error as exc:
                raise FileError(f"The file cannot be read as CSV: {exc}") from None
        if len(row) > len(best[1]):
            best = delimiter, row
    if not any(name.strip() for name in best[1]):
        raise FileError("The file is empty or has no column names in the first row")
    return best


@contextlib.contextmanager
def _opened(path: Path, encoding: str, skip: int) -> Generator[TextIO]:
    """Open a file at the line with the column names."""
    try:
        with path.open(encoding=encoding, newline="") as file:
            for _ in range(skip):
                file.readline()
            yield file
    except UnicodeError:
        raise FileError(f"The file is not written in the encoding {encoding}") from None


def _raw_rows(table: TextTable, check: Check | None) -> Iterator[list[str]]:
    """Read the rows after the header, all with the same number of values."""
    width = len(table.names)
    with _opened(table.path, table.encoding, table.skip) as file:
        reader = csv.reader(file, delimiter=table.delimiter)
        header = True
        try:
            for number, row in enumerate(reader):
                if check is not None and number % _CHECK_ROWS == 0:
                    check()
                if not row:
                    continue
                if header:
                    header = False
                    continue
                if len(row) > width and any(row[width:]):
                    raise FileError(
                        f"Line {reader.line_num + table.skip} has more values than"
                        " there are columns in the first line"
                    )
                if any("\x00" in value for value in row):
                    raise FileError("The file is not a text file")
                yield row[:width] + [""] * (width - len(row))
        except csv.Error as exc:
            raise FileError(
                f"Line {reader.line_num + table.skip} cannot be read as CSV: {exc}"
            ) from None


def column_names(header: Sequence[str]) -> tuple[str, ...]:
    """Return column names the database accepts, as close to the header as possible."""
    names: list[str] = []
    for number, text in enumerate(header, 1):
        name = "".join(c for c in text if c.isprintable()).strip()
        name = name or f"field_{number}"
        if name.lower() in (ID, GEOMETRY):
            name = f"{name}_1"
        names.append(unique_name(name, set(names)))  # also shortens it
    return tuple(names)
