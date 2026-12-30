"""Attribute table: several fields in one value, and the other way round."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    FIELDS_HELP,
    MAX_NEW_FIELDS,
    RESULT,
    ROWS,
    Rows,
    field_names,
    finite,
    label,
    new_field,
)
from mapviewer.tools import Param, tools

_HASHES: dict[str, LiteralString] = {
    "MD5": "md5({})",
    "SHA-256": "encode(sha256(convert_to({}, 'UTF8')), 'hex')",
}


@tools.tool(
    "hash_values",
    "Hash values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("fields", "text", "", help=f"{FIELDS_HELP}; all fields if empty"),
        Param(
            "method",
            "choice",
            "MD5",
            choices=tuple(_HASHES),
            help="MD5 is short; SHA-256 is safe against texts made to look the same",
        ),
        Param(
            "with_geometry",
            "boolean",
            False,
            help="The geometry counts too; only for layers",
        ),
        new_field("hash"),
    ],
)
def hash_values(
    context: RunContext,
    rows: Table,
    fields: str,
    method: str,
    with_geometry: bool,
    new_field: str,
) -> Table:
    """Calculate a fingerprint of one or more fields.

    Rows with the same values have the same fingerprint, and the smallest change gives
    another one. Use it to find out which rows have changed since the last time, or as a
    short key for several fields.

    For a single field, it is the usual fingerprint of the value as text, as other
    programs calculate it, and empty (NULL) values get none. For several fields it is
    that of a list of the values, in which empty values and empty texts are different.

    A fingerprint does not hide personal data: names and numbers can be found by trying.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    names = t.fields(fields)
    values = [t.text(n) for n in names]
    if with_geometry:
        if not isinstance(rows, Vector):
            raise ToolError("A table has no geometry; choose a layer")
        values.append(sql.SQL("encode(ST_AsBinary(t.geom, 'NDR'), 'hex')"))
    if not values:
        raise ToolError("There are no fields")
    content = values[0]
    if len(values) > 1:
        content = sql.SQL("to_json(ARRAY[{}]::text[])::text").format(
            sql.SQL(", ").join(values)
        )
    return t.store({name: sql.SQL(_HASHES[method]).format(content)})


_STREET_FIRST, _NUMBER_FIRST = "Ilica 10, 10000 Zagreb", "10 High Street, London N1 9GU"


@tools.tool(
    "format_address",
    "Format address",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("street_field", "field", None, help="Field with the street"),
        Param("number_field", "field", None, help="Field with the house number"),
        Param("postcode_field", "field", None, help="Field with the postcode"),
        Param("city_field", "field", None, help="Field with the town"),
        Param("country_field", "field", None, help="Field with the country"),
        Param(
            "style",
            "choice",
            _STREET_FIRST,
            choices=(_STREET_FIRST, _NUMBER_FIRST),
            help="Which comes first: street or number, and postcode or town",
        ),
        Param(
            "lines",
            "choice",
            "one line",
            choices=("one line", "several lines"),
            help="Separate the parts by commas, or write them below each other",
        ),
        new_field("address"),
    ],
)
def format_address(
    context: RunContext,
    rows: Table,
    street_field: str | None,
    number_field: str | None,
    postcode_field: str | None,
    city_field: str | None,
    country_field: str | None,
    style: str,
    lines: str,
    new_field: str,
) -> Table:
    """Write an address from its parts, for labels, letters or geocoding.

    Choose at least one field. Parts without a value are left out together with their
    comma, and so is a house number without a street or town. If the street is missing,
    the number is written with the town, as in villages without street names:
    "10000 Zagreb 5" with the number last, or "5 Zagreb 10000". Spaces around the values
    are removed. Rows without any part stay empty.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    chosen = (street_field, number_field, postcode_field, city_field, country_field)
    if not any(chosen):
        raise ToolError("Choose at least one field")
    street, number, postcode, city, country = (
        sql.SQL("nullif(btrim({}), '')").format(t.text(field))
        if field
        else sql.SQL("NULL::text")
        for field in chosen
    )
    beside_street = sql.SQL("(CASE WHEN {} IS NOT NULL THEN {} END)").format(
        street, number
    )
    beside_city = sql.SQL(
        "(CASE WHEN {} IS NULL AND {} IS NOT NULL THEN {} END)"
    ).format(street, city, number)
    first = [street, beside_street]
    second = [postcode, city, beside_city]
    if style == _NUMBER_FIRST:
        first, second = first[::-1], second[::-1]
    words = sql.SQL("nullif(concat_ws(' ', {}), '')")
    value = sql.SQL("nullif(concat_ws({}, {}, {}, {}), '')").format(
        t.values(", " if lines == "one line" else "\n"),
        words.format(sql.SQL(", ").join(first)),
        words.format(sql.SQL(", ").join(second)),
        country,
    )
    return t.store({name: value})


@tools.tool(
    "fields_to_json",
    "Fields to JSON",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("fields", "text", "", help=f"{FIELDS_HELP}; all fields if empty"),
        Param(
            "skip_empty",
            "boolean",
            False,
            help="Leave out the keys of empty values; otherwise they are null",
        ),
        Param(
            "drop_original",
            "boolean",
            False,
            help="Leave out the fields that are now in the JSON",
        ),
        new_field("json"),
    ],
)
def fields_to_json(
    context: RunContext,
    rows: Table,
    fields: str,
    skip_empty: bool,
    drop_original: bool,
    new_field: str,
) -> Table:
    """Put several fields into one text field, as JSON such as {"name": "Split"}.

    The names of the fields are the keys. Numbers, true and false and lists keep their
    type; dates are written as 2026-05-31. The special values NaN and infinity, which
    JSON does not have, become null. "Expand JSON field" does the opposite.
    """
    t = Rows(context, rows)
    names = t.fields(fields)
    if not names:
        raise ToolError("There are no fields")
    name = new_field if drop_original and new_field in names else t.new(new_field)
    items = []
    for place, key in enumerate(names):
        column, value = t.column(key), t.ref(key)
        if column.is_number:
            value = finite(column, value)
        items.append(
            sql.SQL("({}, {}, to_json({}))").format(
                sql.Literal(place), t.values(key), value
            )
        )
    # As a set and not json_build_object, which takes at most 100 values.
    value = sql.SQL(
        "(SELECT coalesce(json_object_agg(j.k, j.v ORDER BY j.n), '{{}}')::text"
        " FROM (VALUES {}) AS j(n, k, v) WHERE {})"
    ).format(
        sql.SQL(", ").join(items),
        sql.SQL("j.v IS NOT NULL" if skip_empty else "true"),
    )
    if name in t.names:
        return t.store({name: value}, drop=[n for n in names if n != name])
    return t.store({name: value}, drop=names if drop_original else ())


_QUOTED = r'"((?:[^"\\]|\\.)*)"'
_PLAIN = r'([^\s",=>]+)'
_PAIR = rf"(?:{_QUOTED}|{_PLAIN})\s*=>\s*(?:{_QUOTED}|{_PLAIN})"


@tools.tool(
    "expand_hstore_field",
    "Expand HStore field",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "field",
            "field",
            help='Field with texts such as "surface"=>"gravel","lanes"=>"2"',
        ),
        Param(
            "keys",
            "text",
            "",
            help="Only these keys, separated by commas; all if empty",
        ),
        Param("prefix", "text", "", help="Start of the names of the new fields"),
        Param("keep_field", "boolean", False, help="Keep the field with the keys too"),
    ],
)
def expand_hstore_field(
    context: RunContext,
    rows: Table,
    field: str,
    keys: str,
    prefix: str,
    keep_field: bool,
) -> Table:
    """Create a text field for each key in a field with keys and values (HStore).

    PostgreSQL and files made from OpenStreetMap store additional tags like this:
    "surface"=>"gravel","lanes"=>"2". Rows without a key get an empty value.

    All values become text; use "Change field type" for numbers. There can be up to 200
    new fields. If there are more keys, the message lists the most frequent ones, so
    that you can choose. For tags stored as JSON use "Expand JSON field".
    """
    t = Rows(context, rows)
    text = t.text(field)
    plain = sql.SQL(r"regexp_replace(m[{}], '\\(.)', '\1', 'g')")
    # One JSON object for each row, so that its text is only read once.
    joins = sql.SQL(
        " LEFT JOIN LATERAL (SELECT jsonb_object_agg(coalesce({}, m[2]),"
        " CASE WHEN upper(m[4]) = 'NULL' THEN NULL ELSE coalesce({}, m[4]) END) AS j"
        " FROM regexp_matches({}, {}, 'g') AS m) AS h ON true"
    ).format(
        plain.format(sql.Literal(1)),
        plain.format(sql.Literal(3)),
        text,
        t.values(_PAIR),
    )
    wanted = field_names(keys)
    found = wanted
    if not wanted:
        counted = t.query(
            sql.SQL(
                "SELECT k, count(*) FROM {} AS t {} CROSS JOIN LATERAL"
                " jsonb_object_keys(h.j) AS k GROUP BY k ORDER BY 2 DESC, 1 LIMIT {}"
            ).format(t.source, joins, sql.Literal(MAX_NEW_FIELDS + 1))
        )
        if not counted:
            raise ToolError(f'There are no keys and values in "{field}"')
        if len(counted) > MAX_NEW_FIELDS:
            most = ", ".join(key for key, _ in counted[:20])
            raise ToolError(
                f"There are more than {MAX_NEW_FIELDS} different keys; enter those that"
                f" you need. The most frequent ones: {most}"
            )
        found = sorted(key for key, _ in counted)
    elif len(wanted) > MAX_NEW_FIELDS:
        raise ToolError(f"Enter at most {MAX_NEW_FIELDS} keys")
    (bad,) = t.counts(
        sql.SQL("btrim({}) <> '' AND NOT regexp_like({}, {})").format(
            text, text, t.values(_PAIR)
        )
    )
    t.warn(bad, f'in "{field}" hold no keys and were left empty')
    used = {"fid", "geom", *t.names} - (set() if keep_field else {field})
    changes: dict[str, sql.Composable] = {}
    for key in found:
        changes[label(prefix + key, used)] = sql.SQL("(h.j ->> {})").format(
            t.values(key)
        )
    same = changes.pop(field, None)
    if same is not None:
        return t.store({field: same, **changes}, joins=joins)
    return t.store(changes, drop=[] if keep_field else [field], joins=joins)
