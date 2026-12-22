"""Attribute table of vector layers: query, select, edit fields, calculate.

Works on the per-layer tables in ``layer_data``. Every change also bumps
``layers.data_version`` in the same transaction, so clients can tell that
cached tiles are outdated.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
import tempfile
from collections.abc import Generator, Mapping, Sequence
from typing import IO, Any, Literal, LiteralString

from psycopg import Connection, sql
from psycopg import errors as pg_errors
from psycopg_pool import ConnectionPool

from app.services import expressions
from app.services.expressions import ROW_ALIAS, ValueType, identifier
from app.services.ingest_vector import SCHEMA

ID_FIELD = "fid"
GEOMETRY_FIELD = "geom"
MAX_NAME_BYTES = 63
_LOCK_TIMEOUT = "3s"
_ISO_DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}(?:[T ]\d.*)?", re.ASCII)
_SPOOL_BYTES = 8 * 1024 * 1024
_UTF8_BOM = b"\xef\xbb\xbf"

FieldType = Literal["text", "integer", "decimal", "boolean", "date", "datetime"]
"""Types offered for new fields."""

_NEW_FIELD_SQL: dict[FieldType, tuple[LiteralString, ValueType]] = {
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


@dataclasses.dataclass(slots=True, frozen=True)
class RowQuery:
    """Which rows of the table to return, and in which order.

    Attributes:
        filter: Condition the rows must match, if any.
        sort: Field to sort by, or ``None`` for feature order.
        descending: Reverse the sort order.
        selected: Ids of the selected features.
        only_selected: Return only selected features.
        selected_first: Move selected features to the top.
        offset: Rows to skip.
        limit: Rows to return.
    """

    filter: str | None = None
    sort: str | None = None
    descending: bool = False
    selected: Sequence[int] = ()
    only_selected: bool = False
    selected_first: bool = False
    offset: int = 0
    limit: int = 100


@dataclasses.dataclass(slots=True, frozen=True)
class RowPage:
    """One page of the table.

    Attributes:
        total: Features in the layer.
        matched: Features that match the filter (and selection, if limited).
        fields: Attribute fields, in the order of the row values.
        rows: Feature id and values of each row.
    """

    total: int
    matched: int
    fields: list[Field]
    rows: list[tuple[int, list[Any]]]


@contextlib.contextmanager
def _errors() -> Generator[None]:
    """Translate database errors that the user can cause."""
    try:
        yield
    except pg_errors.UndefinedTable:
        raise LayerDataNotFoundError("Layer data not found") from None
    except pg_errors.UndefinedColumn:
        raise ConflictError("The fields have changed; reload the table") from None
    except pg_errors.DuplicateColumn as exc:
        raise ConflictError(_message(exc)) from None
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
        raise AttributeTableError(_message(exc)) from None


def _message(exc: pg_errors.Error) -> str:
    text = exc.diag.message_primary or "The database rejected the request"
    return text[:1].upper() + text[1:]


def _table(table: str) -> sql.Composed:
    return sql.SQL("{} AS {}").format(identifier(SCHEMA, table), identifier(ROW_ALIAS))


def _fields(conn: Connection, table: str) -> list[Field]:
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


def _kinds(fields: Sequence[Field]) -> dict[str, ValueType]:
    return {ID_FIELD: "number", **{f.name: f.kind for f in fields}}


def _conditions(
    kinds: Mapping[str, ValueType], *texts: str | None
) -> tuple[sql.Composable, dict[str, Any]]:
    """Combine optional conditions with AND; the result is never NULL."""
    parts: list[sql.Composable] = []
    params: dict[str, Any] = {}
    for number, text in enumerate(texts):
        if text is None or not text.strip():
            continue
        compiled = expressions.compile_condition(text, kinds, prefix=f"c{number}_")
        parts.append(sql.SQL("({}) IS TRUE").format(compiled.sql))
        params |= compiled.params
    if not parts:
        return sql.SQL("TRUE"), params
    return sql.SQL("({})").format(sql.SQL(" AND ").join(parts)), params


def _where_order(
    kinds: Mapping[str, ValueType], query: RowQuery
) -> tuple[sql.Composable, sql.Composable, dict[str, Any]]:
    """Build the WHERE and ORDER BY parts of a row query."""
    where, params = _conditions(kinds, query.filter)
    params["selected"] = list(query.selected)
    is_selected = sql.SQL("{}.fid = ANY(%(selected)s::bigint[])").format(
        identifier(ROW_ALIAS)
    )
    if query.only_selected:
        where = sql.SQL("{} AND {}").format(is_selected, where)

    order: list[sql.Composable] = []
    if query.selected_first and query.selected:
        order.append(sql.SQL("({}) DESC").format(is_selected))
    if query.sort is not None:
        if query.sort not in kinds:
            raise AttributeTableError(f'Unknown field "{query.sort}"')
        column: sql.Composable = identifier(ROW_ALIAS, query.sort)
        if kinds[query.sort] == "other":
            # Some types (json, for example) have no order of their own.
            column = sql.SQL("{}::text").format(column)
        direction = "DESC" if query.descending else "ASC"
        order.append(sql.SQL("{} {} NULLS LAST").format(column, sql.SQL(direction)))
    order.append(sql.SQL("{}.fid").format(identifier(ROW_ALIAS)))
    return where, sql.SQL(", ").join(order), params


def list_fields(pool: ConnectionPool, table: str) -> list[Field]:
    """Return the attribute fields of a layer, without id and geometry.

    Args:
        pool: Database connection pool.
        table: Table name in the ``layer_data`` schema.

    Returns:
        The fields in table order.

    Raises:
        LayerDataNotFoundError: If the table does not exist.
    """
    with _errors(), pool.connection() as conn:
        return _fields(conn, table)


def query_rows(pool: ConnectionPool, table: str, query: RowQuery) -> RowPage:
    """Return one page of the attribute table.

    Args:
        pool: Database connection pool.
        table: Table name in the ``layer_data`` schema.
        query: Filter, order and page.

    Returns:
        The page with row counts.

    Raises:
        AttributeTableError: If the sort field or data is not valid.
        ExpressionError: If the filter is not valid.
    """
    with _errors(), pool.connection() as conn:
        fields = _fields(conn, table)
        where, order, params = _where_order(_kinds(fields), query)

        # to_jsonb per column: the same values as in the tiles, without
        # converting geometries.
        values = [
            sql.SQL("to_jsonb({})").format(identifier(ROW_ALIAS, f.name))
            for f in fields
        ]
        columns = sql.SQL(", ").join(
            [sql.SQL("{}.fid").format(identifier(ROW_ALIAS)), *values]
        )
        counts = conn.execute(
            sql.SQL("SELECT count(*), count(*) FILTER (WHERE {}) FROM {}").format(
                where, _table(table)
            ),
            params,
        ).fetchone()
        rows = conn.execute(
            sql.SQL(
                "SELECT {} FROM {} WHERE {} ORDER BY {}"
                " LIMIT %(limit)s OFFSET %(offset)s"
            ).format(columns, _table(table), where, order),
            {**params, "limit": query.limit, "offset": query.offset},
        ).fetchall()
    total, matched = counts or (0, 0)
    return RowPage(total, matched, fields, [(r[0], list(r[1:])) for r in rows])


def export_csv(pool: ConnectionPool, table: str, query: RowQuery) -> IO[bytes]:
    """Write rows of the attribute table to a temporary CSV file.

    The file is UTF-8 with a byte order mark, which spreadsheets need to read
    accented letters correctly. It has the feature id and all attributes, but
    no geometry.

    Args:
        pool: Database connection pool.
        table: Table name in the ``layer_data`` schema.
        query: Filter and order; the page (offset and limit) is ignored.

    Returns:
        The file, positioned at its start. The caller closes it.

    Raises:
        AttributeTableError: If the sort field or data is not valid.
        ExpressionError: If the filter is not valid.
    """
    file = tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES)  # noqa: SIM115
    try:
        with _errors(), pool.connection() as conn, conn.cursor() as cur:
            fields = _fields(conn, table)
            where, order, params = _where_order(_kinds(fields), query)
            columns = [sql.SQL("{}.fid").format(identifier(ROW_ALIAS))]
            for field in fields:
                column = identifier(ROW_ALIAS, field.name)
                if field.kind == "boolean":
                    # "true" instead of PostgreSQL's "t".
                    column = sql.SQL("{}::text AS {}").format(
                        column, identifier(field.name)
                    )
                columns.append(sql.SQL("{}").format(column))
            statement = sql.SQL(
                "COPY (SELECT {} FROM {} WHERE {} ORDER BY {})"
                " TO STDOUT (FORMAT csv, HEADER true, ENCODING 'UTF8')"
            ).format(sql.SQL(", ").join(columns), _table(table), where, order)
            file.write(_UTF8_BOM)
            with cur.copy(statement, params) as copy:
                for block in copy:
                    file.write(block)
        file.seek(0)
    except BaseException:
        file.close()
        raise
    return file


def select_fids(
    pool: ConnectionPool,
    table: str,
    *,
    limit: int,
    expression: str | None = None,
    filter: str | None = None,
    invert: Sequence[int] | None = None,
) -> list[int]:
    """Return the ids of matching features.

    Args:
        pool: Database connection pool.
        table: Table name in the ``layer_data`` schema.
        limit: Most ids that may be returned.
        expression: Condition the features must match, if any.
        filter: Second condition (the table's filter), if any.
        invert: If given, treat these ids as the current selection and return
            it with the state of every matching feature flipped.

    Returns:
        Feature ids in ascending order.

    Raises:
        AttributeTableError: If more than ``limit`` features match.
        ExpressionError: If a condition is not valid.
    """
    with _errors(), pool.connection() as conn:
        where, params = _conditions(_kinds(_fields(conn, table)), filter, expression)
        if invert is not None:
            where = sql.SQL("{} <> ({}.fid = ANY(%(invert)s::bigint[]))").format(
                where, identifier(ROW_ALIAS)
            )
            params["invert"] = list(invert)
        rows = conn.execute(
            sql.SQL(
                "SELECT {alias}.fid FROM {table} WHERE {where}"
                " ORDER BY {alias}.fid LIMIT %(limit)s"
            ).format(alias=identifier(ROW_ALIAS), table=_table(table), where=where),
            {**params, "limit": limit + 1},
        ).fetchall()
    if len(rows) > limit:
        raise AttributeTableError(f"At most {limit:,} features can be selected")
    return [row[0] for row in rows]


def selection_bbox(
    pool: ConnectionPool, table: str, fids: Sequence[int]
) -> tuple[float, float, float, float] | None:
    """Return the extent of some features.

    Args:
        pool: Database connection pool.
        table: Table name in the ``layer_data`` schema.
        fids: Feature ids.

    Returns:
        ``(minx, miny, maxx, maxy)`` in EPSG:3857, or ``None`` if there is
        nothing to show.
    """
    query = sql.SQL(
        "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM"
        " (SELECT ST_Extent(geom) AS e FROM {} WHERE fid = ANY(%s::bigint[])) AS s"
    ).format(identifier(SCHEMA, table))
    with _errors(), pool.connection() as conn:
        row = conn.execute(query, (list(fids),)).fetchone()
    if row is None or row[0] is None:
        return None
    return (row[0], row[1], row[2], row[3])


# --- changes


@contextlib.contextmanager
def _change(pool: ConnectionPool) -> Generator[Connection]:
    """Open a transaction that does not wait long for locks."""
    with _errors(), pool.connection() as conn:
        conn.execute("SELECT set_config('lock_timeout', %s, true)", (_LOCK_TIMEOUT,))
        yield conn


def _bump_version(conn: Connection, layer_id: str) -> int:
    """Lock the layer against other changes and increase its data version."""
    row = conn.execute(
        "UPDATE layers SET data_version = data_version + 1 WHERE id = %s"
        " RETURNING data_version",
        (layer_id,),
    ).fetchone()
    if row is None:
        raise LayerDataNotFoundError("Layer not found")
    return row[0]


def _check_name(name: str, fields: Sequence[Field]) -> None:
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


def _add_column(conn: Connection, table: str, name: str, type_: FieldType) -> None:
    conn.execute(
        sql.SQL("ALTER TABLE {} ADD COLUMN {} {}").format(
            identifier(SCHEMA, table),
            identifier(name),
            sql.SQL(_NEW_FIELD_SQL[type_][0]),
        ),
        {},
    )


def add_field(
    pool: ConnectionPool, layer_id: str, table: str, name: str, type_: FieldType
) -> int:
    """Add an empty field.

    Args:
        pool: Database connection pool.
        layer_id: Layer that owns the table.
        table: Table name in the ``layer_data`` schema.
        name: Name of the new field.
        type_: Type of the new field.

    Returns:
        The new data version.

    Raises:
        AttributeTableError: If the name is not valid or already used.
    """
    with _change(pool) as conn:
        version = _bump_version(conn, layer_id)
        _check_name(name, _fields(conn, table))
        _add_column(conn, table, name, type_)
    return version


def delete_fields(
    pool: ConnectionPool, layer_id: str, table: str, names: Sequence[str]
) -> int:
    """Delete fields and their values permanently.

    Args:
        pool: Database connection pool.
        layer_id: Layer that owns the table.
        table: Table name in the ``layer_data`` schema.
        names: Fields to delete; either all of them are deleted or none.

    Returns:
        The new data version.

    Raises:
        AttributeTableError: If a field does not exist or is reserved.
    """
    with _change(pool) as conn:
        version = _bump_version(conn, layer_id)
        existing = {f.name for f in _fields(conn, table)}
        for name in names:
            if name in (ID_FIELD, GEOMETRY_FIELD):
                raise AttributeTableError(f'The field "{name}" cannot be deleted')
            if name not in existing:
                raise AttributeTableError(f'Unknown field "{name}"')
        drops = sql.SQL(", ").join(
            sql.SQL("DROP COLUMN {}").format(identifier(name))
            for name in dict.fromkeys(names)
        )
        conn.execute(
            sql.SQL("ALTER TABLE {} {}").format(identifier(SCHEMA, table), drops), {}
        )
    return version


def rename_field(
    pool: ConnectionPool, layer_id: str, table: str, name: str, new_name: str
) -> int:
    """Rename a field; its values stay as they are.

    Args:
        pool: Database connection pool.
        layer_id: Layer that owns the table.
        table: Table name in the ``layer_data`` schema.
        name: Current name.
        new_name: New name.

    Returns:
        The new data version.

    Raises:
        AttributeTableError: If the field does not exist or is reserved, or if
            the new name is not valid or already used.
    """
    with _change(pool) as conn:
        version = _bump_version(conn, layer_id)
        fields = _fields(conn, table)
        if name in (ID_FIELD, GEOMETRY_FIELD):
            raise AttributeTableError(f'The field "{name}" cannot be renamed')
        if all(f.name != name for f in fields):
            raise AttributeTableError(f'Unknown field "{name}"')
        _check_name(new_name, fields)
        conn.execute(
            sql.SQL("ALTER TABLE {} RENAME COLUMN {} TO {}").format(
                identifier(SCHEMA, table), identifier(name), identifier(new_name)
            ),
            {},
        )
    return version


def set_value(
    pool: ConnectionPool,
    layer_id: str,
    table: str,
    *,
    fid: int,
    field: str,
    value: str | None,
) -> tuple[int, Any]:
    """Write a single value.

    Args:
        pool: Database connection pool.
        layer_id: Layer that owns the table.
        table: Table name in the ``layer_data`` schema.
        fid: Feature to change.
        field: Field to write.
        value: New value as text, converted to the type of the field;
            ``None`` clears the value.

    Returns:
        The new data version and the stored value.

    Raises:
        AttributeTableError: If the field cannot be edited or the value does
            not fit its type; nothing is changed then.
        LayerDataNotFoundError: If the feature does not exist.
    """
    with _change(pool) as conn:
        version = _bump_version(conn, layer_id)
        if field in (ID_FIELD, GEOMETRY_FIELD):
            raise AttributeTableError(f'The field "{field}" cannot be edited')
        kind = next((f.kind for f in _fields(conn, table) if f.name == field), None)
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
        row = conn.execute(
            sql.SQL(
                "UPDATE {} SET {} = %(value)s WHERE {}.fid = %(fid)s"
                " RETURNING to_jsonb({})"
            ).format(
                _table(table),
                identifier(field),
                identifier(ROW_ALIAS),
                identifier(ROW_ALIAS, field),
            ),
            {"value": value, "fid": fid},
        ).fetchone()
        if row is None:
            raise LayerDataNotFoundError(f"Feature {fid} not found")
    return version, row[0]


def _target_kind(
    fields: Sequence[Field], name: str, new_type: FieldType | None
) -> ValueType:
    if new_type is not None:
        _check_name(name, fields)
        return _NEW_FIELD_SQL[new_type][1]
    kind = next((f.kind for f in fields if f.name == name), None)
    if kind is None:
        raise AttributeTableError(f'Unknown field "{name}"')
    return kind


def calculate(
    pool: ConnectionPool,
    layer_id: str,
    table: str,
    *,
    field: str,
    expression: str,
    new_type: FieldType | None = None,
    fids: Sequence[int] | None = None,
) -> tuple[int, int]:
    """Write the result of an expression to a field.

    Args:
        pool: Database connection pool.
        layer_id: Layer that owns the table.
        table: Table name in the ``layer_data`` schema.
        field: Field to write.
        expression: Expression evaluated for each feature.
        new_type: Create the field with this type first; ``None`` updates an
            existing field.
        fids: Features to update; ``None`` updates all.

    Returns:
        The new data version and the number of updated features.

    Raises:
        AttributeTableError: If the field or a calculated value is not valid;
            nothing is changed then.
        ExpressionError: If the expression is not valid.
    """
    with _change(pool) as conn:
        version = _bump_version(conn, layer_id)
        fields = _fields(conn, table)
        target = _target_kind(fields, field, new_type)
        value = expressions.compile_value(expression, _kinds(fields), target)
        if new_type is not None:
            _add_column(conn, table, field, new_type)
        params: dict[str, Any] = dict(value.params)
        where: sql.Composable = sql.SQL("TRUE")
        if fids is not None:
            where = sql.SQL("{}.fid = ANY(%(fids)s::bigint[])").format(
                identifier(ROW_ALIAS)
            )
            params["fids"] = list(fids)
        cur = conn.execute(
            sql.SQL("UPDATE {} SET {} = {} WHERE {}").format(
                _table(table), identifier(field), value.sql, where
            ),
            params,
        )
        updated = cur.rowcount
    return version, updated


def preview(
    pool: ConnectionPool,
    table: str,
    *,
    field: str,
    expression: str,
    new_type: FieldType | None = None,
    fids: Sequence[int] | None = None,
) -> tuple[int | None, Any]:
    """Evaluate a calculation for the first feature without writing it.

    Args:
        pool: Database connection pool.
        table: Table name in the ``layer_data`` schema.
        field: Field that would be written.
        expression: Expression to evaluate.
        new_type: Type of the field if it would be created.
        fids: Features that would be updated; ``None`` for all.

    Returns:
        Id of the first feature (``None`` if there is none) and its value.

    Raises:
        AttributeTableError: If the field or value is not valid.
        ExpressionError: If the expression is not valid.
    """
    with _errors(), pool.connection() as conn:
        fields = _fields(conn, table)
        target = _target_kind(fields, field, new_type)
        value = expressions.compile_value(expression, _kinds(fields), target)
        if new_type is not None:
            type_name = _NEW_FIELD_SQL[new_type][0]
            result = sql.SQL("({})::{}").format(value.sql, sql.SQL(type_name))
        else:
            result = value.sql
        row = conn.execute(
            sql.SQL(
                "SELECT {alias}.fid, to_jsonb({value}) FROM {table}"
                " WHERE %(fids)s::bigint[] IS NULL"
                " OR {alias}.fid = ANY(%(fids)s::bigint[])"
                " ORDER BY {alias}.fid LIMIT 1"
            ).format(alias=identifier(ROW_ALIAS), value=result, table=_table(table)),
            {**value.params, "fids": None if fids is None else list(fids)},
        ).fetchone()
    return (row[0], row[1]) if row else (None, None)
