"""Attribute table: add, calculate, rename and convert fields."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.expressions import ExpressionError, compile_expression, identifier
from mapviewer.library._fields import (
    DESCENDING,
    FIELD_TYPES,
    FIELDS_HELP,
    ORDER,
    RESULT,
    ROWS,
    Rows,
    as_text,
    check_name,
    convert,
    field_names,
    new_field,
    split_items,
    storage,
    unquote,
)
from mapviewer.tools import Param, tools

TYPES = tuple(FIELD_TYPES)
_KINDS = {
    "text": "text",
    "integer": "number",
    "decimal": "number",
    "boolean": "boolean",
    "date": "date",
    "datetime": "datetime",
}
_NATURAL = {
    "number": "decimal",
    "text": "text",
    "boolean": "boolean",
    "date": "date",
    "datetime": "datetime",
    "null": "text",
}
# Letters that have no form without an accent in Unicode.
LETTERS: Mapping[str, str] = {
    **{"đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "ħ": "h"},
    **{"Ħ": "H", "ŧ": "t", "Ŧ": "T", "\u0131": "i", "ð": "d", "Ð": "D"},
    **{"ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "þ": "th", "Þ": "TH"},
}
_DEFINITION = re.compile(
    r"""\s*(?:"(?P<quoted>(?:[^"]|"")+)"|(?P<name>[^":=]+?))\s*
    (?::\s*(?P<type>[A-Za-z]+)\s*)?
    (?:=\s*(?P<value>.*))?""",
    re.VERBOSE | re.DOTALL,
)


def definitions(text: str) -> list[tuple[str, str | None, str | None]]:
    """Read ``name: type = expression`` items; type and expression are optional.

    Args:
        text: Items separated by semicolons or line ends.

    Returns:
        Name, type and expression of each field.
    """
    result: list[tuple[str, str | None, str | None]] = []
    for item in split_items(text):
        match = _DEFINITION.fullmatch(item)
        if match is None:
            raise ToolError(f"This is not a field: {item}")
        quoted = match["quoted"]
        name = quoted.replace('""', '"') if quoted else match["name"].strip()
        kind = match["type"]
        if kind is not None:
            kind = kind.lower()
            if kind not in FIELD_TYPES:
                raise ToolError(
                    f'Unknown type "{kind}"; available: {", ".join(FIELD_TYPES)}'
                )
        check_name(name, [n for n, _, _ in result])
        result.append((name, kind, (match["value"] or "").strip() or None))
    if not result:
        raise ToolError("Enter at least one field")
    return result


@tools.tool(
    "field_calculator",
    "Field calculator",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "field_name",
            "text",
            help="Field for the results. It is overwritten if it exists, else added",
        ),
        Param("expression", "expression", help='For example "population" / $area'),
        Param("type", "choice", "decimal", choices=TYPES, help="Of a new field"),
        Param(
            "condition",
            "expression",
            "",
            help="Calculate only rows for which this is true; all if empty",
        ),
    ],
)
def field_calculator(
    context: RunContext,
    rows: Table,
    field_name: str,
    expression: str,
    type: str,
    condition: str,
) -> Table:
    """Calculate a field with an expression.

    An existing field keeps its type. Rows that do not meet the condition keep
    their old value, or stay empty in a new field. A division by zero gives an
    empty value. Results are rounded if the field holds whole numbers.
    """
    t = Rows(context, rows)
    column = next((c for c in t.columns if c.name == field_name), None)
    if column is None:
        t.new(field_name)
        target = _KINDS[type]
        kind, old = sql.SQL(FIELD_TYPES[type]), sql.SQL("NULL")
    else:
        target, kind, old = column.kind, storage(column), t.ref(field_name)
    value = t.ws.value(rows, expression, target)  # type: ignore[arg-type]
    result = sql.SQL("({})::{}").format(value.sql, kind)
    params = value.params
    if condition.strip():
        found = t.ws.condition(rows, condition)
        params = params | found.params
        result = sql.SQL("CASE WHEN {} THEN {} ELSE {} END").format(
            found.sql, result, old
        )
    return t.store({field_name: result}, params=params)


@tools.tool(
    "add_field",
    "Add field",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        new_field("new_field"),
        Param("type", "choice", "text", choices=TYPES, help="Type of the new field"),
    ],
)
def add_field(
    context: RunContext,
    rows: Table,
    new_field: str,
    type: str,
) -> Table:
    """Add an empty field at the end of the table."""
    t = Rows(context, rows)
    empty = sql.SQL("NULL::{}").format(sql.SQL(FIELD_TYPES[type]))
    return t.store({t.new(new_field): empty})


@tools.tool(
    "add_incremental_field",
    "Add incremental field",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        new_field("number"),
        Param("start", "integer", 1, help="First number"),
        Param("step", "integer", 1, help="Difference between two rows"),
        ORDER,
        DESCENDING,
        Param("group_field", "field", None, help="Start again for each value"),
    ],
)
def add_incremental_field(
    context: RunContext,
    rows: Table,
    new_field: str,
    start: int,
    step: int,
    order_field: str | None,
    descending: bool,
    group_field: str | None,
) -> Table:
    """Number the rows in a new field.

    Rows with the same value in the order field are numbered by their id.
    """
    t = Rows(context, rows)
    value = sql.SQL("{} + (row_number() OVER {} - 1) * {}").format(
        t.values(start, "bigint"),
        t.window(order_field, group_field, descending=descending),
        t.values(step, "bigint"),
    )
    return t.store({t.new(new_field): value})


@tools.tool(
    "add_unique_id_field",
    "Add unique id field",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[new_field("uuid")],
)
def add_unique_id_field(context: RunContext, rows: Table, new_field: str) -> Table:
    """Give every row a random id (UUID) that is unique across all tables.

    The ids are stored as text and are different in every run.
    """
    t = Rows(context, rows)
    return t.store({t.new(new_field): sql.SQL("gen_random_uuid()::text")})


@tools.tool(
    "drop_fields",
    "Drop fields",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[Param("fields", "text", help=FIELDS_HELP)],
)
def drop_fields(context: RunContext, rows: Table, fields: str) -> Table:
    """Remove fields and keep all others."""
    t = Rows(context, rows)
    names = t.groups(fields)
    if not names:
        raise ToolError("Enter the fields to remove")
    return t.store(drop=names)


@tools.tool(
    "keep_fields",
    "Keep fields",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[Param("fields", "text", help=FIELDS_HELP)],
)
def keep_fields(context: RunContext, rows: Table, fields: str) -> Table:
    """Keep only the listed fields, in the order of the table.

    The geometry and the row id always stay.
    """
    t = Rows(context, rows)
    names = t.groups(fields)
    if not names:
        raise ToolError("Enter the fields to keep")
    return t.store(drop=[n for n in t.names if n not in names])


def _with_names(t: Rows, names: Mapping[str, str]) -> Table:
    """Store the table with other names for its fields."""
    result = [names.get(n, n) for n in t.names]
    for i, name in enumerate(result):
        if name != t.names[i]:
            check_name(name)
        if name in result[:i]:
            raise ToolError(f'Two fields would be called "{name}"')
    parts = [
        sql.SQL(", {} AS {}").format(identifier("t", old), identifier(new))
        for old, new in zip(t.names, result, strict=True)
    ]
    return t.ws.create_like(
        t.data,
        sql.SQL("SELECT t.fid {} {} FROM {} AS t").format(
            sql.SQL("").join(parts), t.ws.geometry(t.data, "t"), t.source
        ),
        name=t.data.name,
        context=t.context,
    )


@tools.tool(
    "rename_fields",
    "Rename fields",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "names",
            "text",
            help="Old and new names, for example: pop = population, nm = name",
        )
    ],
)
def rename_fields(context: RunContext, rows: Table, names: str) -> Table:
    """Change the names of fields. Two fields can also exchange their names.

    Put a name in double quotes if it contains a comma.
    """
    t = Rows(context, rows)
    changes: dict[str, str] = {}
    for pair in field_names(names):
        ends = [m.start() for m in re.finditer("=", pair)]
        options = [i for i in ends if unquote(pair[:i].strip()) in t.names]
        if not ends:
            raise ToolError(f'"{pair}": write old name = new name')
        cut = options[-1] if options else ends[0]
        old, new = (unquote(v.strip()) for v in (pair[:cut], pair[cut + 1 :]))
        t.column(old)
        if old in changes:
            raise ToolError(f'"{old}" is renamed twice')
        changes[old] = new
    if not changes:
        raise ToolError("Enter the names to change")
    return _with_names(t, changes)


@tools.tool(
    "refactor_fields",
    "Refactor fields",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "fields",
            "text",
            help="All fields of the result, separated by semicolons, as"
            ' name: type = expression. For example: name; code: text = "id";'
            f' density: decimal = "pop" / $area. Types: {", ".join(TYPES)}',
        )
    ],
)
def refactor_fields(context: RunContext, rows: Table, fields: str) -> Table:
    """Set the order, names, types and values of all fields together.

    - Fields that are not listed are removed.
    - Without an expression, the field with the same name is used.
    - Without a type, a field keeps its own type. A calculated number becomes a
      decimal number.
    - Values that do not fit the type are left empty and counted in the log.
    """
    t = Rows(context, rows)
    kinds = {"fid": "number", **{c.name: c.kind for c in t.columns}}
    changes: dict[str, sql.Composable] = {}
    params: dict[str, object] = {}
    for i, (name, kind, expression) in enumerate(definitions(fields)):
        source = _single_field(expression or f'"{name.replace(chr(34), chr(34) * 2)}"')
        if source in t.names:
            value = t.ref(source)
            if kind is not None:
                converted = convert(t.column(source), value, kind)
                if converted is None:
                    raise ToolError(f'"{source}" cannot be converted to {kind}')
                value = t.check_converted(source, converted, f"do not fit {kind}")
        elif expression is None:
            raise ToolError(f'"{name}" is a new field and needs an expression')
        else:
            try:
                compiled = compile_expression(
                    expression,
                    kinds,  # type: ignore[arg-type]
                    prefix=f"p{i}_",
                    target=_KINDS[kind] if kind else None,  # type: ignore[arg-type]
                )
            except ExpressionError as exc:
                raise ToolError(f"{name}: {exc}") from None
            if compiled.type == "other":
                raise ToolError(f"{name}: the result has an unsupported type")
            params |= compiled.params
            value = sql.SQL("({})::{}").format(
                compiled.sql, sql.SQL(FIELD_TYPES[kind or _NATURAL[compiled.type]])
            )
        changes[name] = value
    parts = [
        sql.SQL(", {} AS {}").format(value, identifier(name))
        for name, value in changes.items()
    ]
    return t.ws.create_like(
        rows,
        sql.SQL("SELECT t.fid {} {} FROM {} AS t").format(
            sql.SQL("").join(parts), t.ws.geometry(rows, "t"), t.source
        ),
        t.values.params | params,
        name=rows.name,
        context=context,
    )


def _single_field(expression: str) -> str | None:
    """Return the name if an expression is only a field."""
    text = expression.strip()
    if (name := unquote(text)) != text:
        return name
    return text if re.fullmatch(r"[^\W\d]\w*", text) else None


@tools.tool(
    "change_field_type",
    "Change field type",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("fields", "text", help=FIELDS_HELP),
        Param("type", "choice", choices=TYPES, help="Type to convert to"),
    ],
)
def change_field_type(
    context: RunContext,
    rows: Table,
    fields: str,
    type: str,
) -> Table:
    """Convert fields to another type.

    - Values that do not fit are left empty and counted in the log.
    - Decimal numbers are rounded when they become whole numbers.
    - Texts are read as dates only if they look like 2026-05-31; use "Text to
      date" for other formats and "Text to number" for numbers with units.
    - Yes, true, y, t and 1 become true; no, false, n, f and 0 become false.
    """
    t = Rows(context, rows)
    names = t.groups(fields)
    if not names:
        raise ToolError("Enter the fields to convert")
    changes = {}
    for name in names:
        value = convert(t.column(name), t.ref(name), type)
        if value is None:
            raise ToolError(f'"{name}" cannot be converted to {type}')
        changes[name] = t.check_converted(name, value, f"do not fit {type}")
    return t.store(changes)


def simple_name(name: str) -> str:
    """Return a name with only small letters, digits and underscores."""
    text = "".join(LETTERS.get(c, c) for c in name)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_") or "field"
    return f"f_{text}" if text[0].isdigit() else text


@tools.tool(
    "clean_field_names",
    "Clean field names",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "maximum_length",
            "integer",
            63,
            minimum=5,
            maximum=63,
            help="Characters; 10 suits shapefiles",
        )
    ],
)
def clean_field_names(context: RunContext, rows: Table, maximum_length: int) -> Table:
    """Make field names simple: small letters, digits and underscores only.

    Accents are removed, and a number is added if two names would be the same.
    The log lists the changes.
    """
    t = Rows(context, rows)
    names: dict[str, str] = {}
    used = {"fid", "geom"}
    for name in t.names:
        base = simple_name(name)
        new, number = base[:maximum_length].rstrip("_"), 1
        while new in used:
            number += 1
            suffix = f"_{number}"
            new = base[: maximum_length - len(suffix)].rstrip("_") + suffix
        used.add(new)
        if new != name:
            names[name] = new
            context.log(f"{name} -> {new}")
    return _with_names(t, names)


@tools.tool(
    "copy_field",
    "Copy field",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field to copy"),
        Param(
            "to_field",
            "text",
            help="Name of the copy. The field is overwritten if it exists",
        ),
    ],
)
def copy_field(context: RunContext, rows: Table, field: str, to_field: str) -> Table:
    """Copy the values of a field to another field.

    An existing field keeps its type: text gets the values as text, and other
    types must fit.
    """
    t = Rows(context, rows)
    source, value = t.column(field), t.ref(field)
    target = next((c for c in t.columns if c.name == to_field), None)
    if target is None:
        t.new(to_field)
    elif target.is_text:
        value = as_text(source, value)
    elif target.kind != source.kind or target.kind == "other":
        raise ToolError(
            f'"{to_field}" holds {target.type} and cannot take {source.type}'
        )
    else:
        value = sql.SQL("({})::{}").format(value, storage(target))
    return t.store({to_field: value})
