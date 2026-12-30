"""Shared access to the per-layer tables in ``layer_data``.

Errors meant for the user, field lookup and the transaction every change to a
layer runs in. Used by the attribute table and by geometry editing.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
from collections.abc import Generator, Sequence
from typing import Literal, LiteralString

from psycopg import Connection, sql
from psycopg import errors as pg_errors
from psycopg_pool import ConnectionPool

from app.services.expressions import ROW_ALIAS, ValueType, identifier
from app.services.ingest_vector import SCHEMA

ID_FIELD = "fid"
GEOMETRY_FIELD = "geom"
MAX_NAME_BYTES = 63
NO_GEOMETRY = "A table has no geometry, so $area, $length, $x and $y cannot be used"
LOCK_TIMEOUT = "3s"
_ISO_DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}(?:[T ]\d.*)?", re.ASCII)

FieldType = Literal["text", "integer", "decimal", "boolean", "date", "datetime"]
"""Types offered for new fields."""

NEW_FIELD_SQL: dict[FieldType, tuple[LiteralString, ValueType]] = {
    "text": ("text", "text"),
    "integer": ("bigint", "number"),
    "decimal": ("double precision", "number"),
    "boolean": ("boolean", "boolean"),
    "date": ("date", "date"),
    "datetime": ("timestamp", "datetime"),
}
_KINDS: dict[str, ValueType] = {
    **dict.fromkeys(("int2", "int4", "int8", "numeric", "float4", "float8"), "number"),
    **dict.fromkeys(("text", "varchar", "bpchar"), "text"),
    "bool": "boolean",
    "date": "date",
    "timestamp": "datetime",
    "timestamptz": "datetime",
}


class AttributeTableError(ValueError):
    """A request cannot be carried out; the message is meant for the user."""


class LayerDataNotFoundError(AttributeTableError):
    """The layer or its data table no longer exists."""


class ConflictError(AttributeTableError):
    """The field already exists, or the layer is locked by another change."""


@dataclasses.dataclass(slots=True, frozen=True)
class Field:
    """An attribute field.

    Attributes:
        name: Column name.
        type: PostgreSQL type, for display.
        kind: Type used by the expression language.
    """

    name: str
    type: str
    kind: ValueType


@contextlib.contextmanager
def errors() -> Generator[None]:
    """Translate database errors that the user can cause."""
    try:
        yield
    except pg_errors.UndefinedTable:
        raise LayerDataNotFoundError("Layer data not found") from None
    except pg_errors.UndefinedColumn as exc:
        # No field can be called "geom", so only $area and the like ask for it.
        if re.search(rf"\b{GEOMETRY_FIELD}\b", exc.diag.message_primary or ""):
            raise AttributeTableError(NO_GEOMETRY) from None
        raise ConflictError("The fields have changed; reload the table") from None
    except pg_errors.DuplicateColumn as exc:
        raise ConflictError(message(exc)) from None
    except pg_errors.LockNotAvailable, pg_errors.DeadlockDetected:
        raise ConflictError(
            "The layer is being used by another change; try again in a moment"
        ) from None
    except pg_errors.QueryCanceled:
        raise AttributeTableError("The operation took too long") from None
    except (
        pg_errors.DataError,
        pg_errors.IntegrityError,
        pg_errors.TooManyColumns,
        pg_errors.DependentObjectsStillExist,
        pg_errors.UndefinedFunction,
    ) as exc:
        raise AttributeTableError(message(exc)) from None


def message(exc: pg_errors.Error) -> str:
    """Return the message of a database error as a sentence."""
    text = exc.diag.message_primary or "The database rejected the request"
    return text[:1].upper() + text[1:]


def aliased(table: str) -> sql.Composed:
    """Return the table with the row alias, for a ``FROM`` clause."""
    return sql.SQL("{} AS {}").format(identifier(SCHEMA, table), identifier(ROW_ALIAS))


def read_fields(conn: Connection, table: str) -> list[Field]:
    """Read the attribute fields, without feature id and geometry."""
    rows = conn.execute(
        """
        SELECT a.attname, format_type(a.atttypid, a.atttypmod), y.typname
        FROM pg_attribute AS a
        JOIN pg_class AS c ON c.oid = a.attrelid
        JOIN pg_namespace AS n ON n.oid = c.relnamespace
        JOIN pg_type AS y ON y.oid = a.atttypid
        WHERE n.nspname = %s AND c.relname = %s
          AND a.attnum > 0 AND NOT a.attisdropped
        ORDER BY a.attnum
        """,
        (SCHEMA, table),
    ).fetchall()
    if not rows:
        raise LayerDataNotFoundError("Layer data not found")
    return [
        Field(name, type_, _KINDS.get(typname, "other"))
        for name, type_, typname in rows
        if name not in (ID_FIELD, GEOMETRY_FIELD)
    ]


@contextlib.contextmanager
def change(pool: ConnectionPool) -> Generator[Connection]:
    """Open a transaction that does not wait long for locks."""
    with errors(), pool.connection() as conn:
        conn.execute("SELECT set_config('lock_timeout', %s, true)", (LOCK_TIMEOUT,))
        yield conn


def set_timeout(conn: Connection, seconds: float) -> None:
    """Let the statements of this transaction take longer than a request may."""
    conn.execute(
        "SELECT set_config('statement_timeout', %s, true)", (str(int(seconds * 1000)),)
    )


def bump_version(conn: Connection, layer_id: str) -> int:
    """Lock the layer against other changes and increase its data version."""
    row = conn.execute(
        "UPDATE layers SET data_version = data_version + 1 WHERE id = %s"
        " RETURNING data_version",
        (layer_id,),
    ).fetchone()
    if row is None:
        raise LayerDataNotFoundError("Layer not found")
    return row[0]


def check_name(name: str, fields: Sequence[Field]) -> None:
    """Raise if a new field cannot have this name."""
    if not name.strip() or name != name.strip():
        raise AttributeTableError(
            "The field name must not be empty or start or end with a space"
        )
    if not name.isprintable():
        raise AttributeTableError("The field name contains an invalid character")
    if len(name.encode()) > MAX_NAME_BYTES:
        raise AttributeTableError(
            f"The field name is too long (at most {MAX_NAME_BYTES} bytes)"
        )
    if name.lower() in (ID_FIELD, GEOMETRY_FIELD):
        raise AttributeTableError(f'"{name}" is a reserved name')
    if any(f.name == name for f in fields):
        raise ConflictError(f'The field "{name}" already exists')


def add_column(conn: Connection, table: str, name: str, type_: FieldType) -> None:
    """Add an empty column."""
    conn.execute(
        sql.SQL("ALTER TABLE {} ADD COLUMN {} {}").format(
            identifier(SCHEMA, table),
            identifier(name),
            sql.SQL(NEW_FIELD_SQL[type_][0]),
        ),
        {},
    )


def check_value(field: str, kind: ValueType | None, value: str | None) -> str | None:
    """Check that a value typed by the user can be written to a field.

    Args:
        field: Name of the field, for messages.
        kind: Type of the field, ``None`` if the layer has no such field.
        value: Value as text; ``None`` clears it.

    Returns:
        The value to store. PostgreSQL converts it to the type of the field.

    Raises:
        AttributeTableError: If the field cannot be edited, or a date is not
            written as ``YYYY-MM-DD``.
    """
    if kind is None:
        raise AttributeTableError(f'Unknown field "{field}"')
    if kind == "other":
        raise AttributeTableError(
            f'The field "{field}" has a type that cannot be edited'
        )
    if value is not None and kind in ("date", "datetime"):
        value = value.strip()
        # PostgreSQL would also accept 3.4.2026, and read it as March 4.
        if not _ISO_DATE.fullmatch(value):
            raise AttributeTableError(
                "Enter the date as YYYY-MM-DD"
                + (" HH:MM:SS" if kind == "datetime" else "")
            )
    return value
