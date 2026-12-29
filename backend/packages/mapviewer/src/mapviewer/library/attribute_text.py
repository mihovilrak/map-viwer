"""Attribute table: change, split and search text, and read structured values."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    FIELDS_HELP,
    MAX_NEW_FIELDS,
    RESULT,
    ROWS,
    Output,
    Rows,
    label,
    new_field,
    overwrite,
    unescape,
)
from mapviewer.library.attribute_fields import LETTERS
from mapviewer.tools import Param, tools

FIELD = Param("field", "field", help="Field to read")
TEXT_FIELDS = Param(
    "fields", "text", "", help=f"{FIELDS_HELP}; all text fields if empty"
)
IGNORE_CASE = Param("ignore_case", "boolean", False, help="A and a are the same")
PATTERN = Param(
    "pattern", "text", help=r"Regular expression, for example [0-9]+ or ^HR-(\d+)$"
)
_SPACE: LiteralString = r"[\s\u00a0\u202f]"


def _changed(t: Rows, changes: dict[str, sql.Composable]) -> Table:
    """Store changed text fields and log how many values are different."""
    total = 0
    for name, value in changes.items():
        (count,) = t.counts(
            sql.SQL("{} IS DISTINCT FROM {}").format(t.ref(name), value)
        )
        total += count
    t.context.log(f"{total} values changed")
    return t.store(changes)


def _text_fields(t: Rows, fields: str) -> list[str]:
    names = t.fields(fields, kinds=("text",))
    for name in names:
        if not t.column(name).is_text:
            raise ToolError(f'"{name}" does not hold text')
    if not names:
        raise ToolError("There are no text fields")
    return names


@tools.tool(
    "find_and_replace",
    "Find and replace",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        TEXT_FIELDS,
        Param("find", "text", help="Text to look for; special characters are allowed"),
        Param("replace_with", "text", "", help="New text; empty to remove the text"),
        Param(
            "whole_value",
            "boolean",
            False,
            help="Replace only if the whole value is the same, not a part of it",
        ),
        IGNORE_CASE,
    ],
)
def find_and_replace(
    context: RunContext,
    rows: Table,
    fields: str,
    find: str,
    replace_with: str,
    whole_value: bool,
    ignore_case: bool,
) -> Table:
    """Replace a text in text fields.

    The text is taken literally. Use "Replace with pattern" for regular
    expressions. The log shows how many values were changed.
    """
    if not find:
        raise ToolError("Enter the text to find")
    t = Rows(context, rows)
    old, new = t.values(find), t.values(replace_with)
    changes = {}
    for name in _text_fields(t, fields):
        value = t.text(name)
        if whole_value:
            template: LiteralString = (
                "CASE WHEN lower({v}) = lower({old}) THEN {new} ELSE {v} END"
                if ignore_case
                else "CASE WHEN {v} = {old} THEN {new} ELSE {v} END"
            )
        elif ignore_case:
            # ***= makes the rest of the pattern literal.
            template = (
                "regexp_replace({v}, '***=' || {old},"
                r" replace({new}, '\', '\\'), 'gi')"
            )
        else:
            template = "replace({v}, {old}, {new})"
        changes[name] = sql.SQL(template).format(v=value, old=old, new=new)
    return _changed(t, changes)


@tools.tool(
    "replace_with_pattern",
    "Replace with pattern",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        PATTERN,
        Param(
            "replace_with",
            "text",
            "",
            help=r"New text; \1 stands for the first group in brackets,"
            r" \& for the whole match",
        ),
        Param("all_matches", "boolean", True, help="Otherwise only the first one"),
        IGNORE_CASE,
        overwrite(),
    ],
)
def replace_with_pattern(
    context: RunContext,
    rows: Table,
    field: str,
    pattern: str,
    replace_with: str,
    all_matches: bool,
    ignore_case: bool,
    new_field: str,
) -> Table:
    """Replace the parts of a text that match a regular expression.

    Texts without a match stay as they are. Patterns are those of PostgreSQL,
    which are close to those of Python and Perl.
    """
    if not pattern:
        raise ToolError("Enter a pattern")
    t = Rows(context, rows)
    target = t.target(new_field, field)
    flags = ("g" if all_matches else "") + ("i" if ignore_case else "")
    value = sql.SQL("regexp_replace({}, {}, {}, {})").format(
        t.text(field), t.values(pattern), t.values(replace_with), t.values(flags)
    )
    return t.store({target: value})


@tools.tool(
    "extract_with_pattern",
    "Extract with pattern",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        PATTERN,
        Param(
            "group",
            "integer",
            0,
            minimum=0,
            maximum=99,
            help="Number of the brackets to extract; 0 for the whole match",
        ),
        Param("match", "integer", 1, minimum=1, help="Which match to use"),
        IGNORE_CASE,
        new_field("extracted"),
    ],
)
def extract_with_pattern(
    context: RunContext,
    rows: Table,
    field: str,
    pattern: str,
    group: int,
    match: int,
    ignore_case: bool,
    new_field: str,
) -> Table:
    """Copy the part of a text that matches a regular expression to a new field.

    Rows without a match stay empty.
    """
    if not pattern:
        raise ToolError("Enter a pattern")
    t = Rows(context, rows)
    value = sql.SQL("regexp_substr({}, {}, 1, {}, {}, {})").format(
        t.text(field),
        t.values(pattern),
        t.values(match, "integer"),
        t.values("i" if ignore_case else ""),
        t.values(group, "integer"),
    )
    return t.store({t.new(new_field): value})


@tools.tool(
    "validate_with_pattern",
    "Validate with pattern",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        PATTERN,
        Param(
            "whole_value",
            "boolean",
            True,
            help="The whole text must match, not only a part of it",
        ),
        IGNORE_CASE,
        new_field("valid"),
    ],
)
def validate_with_pattern(
    context: RunContext,
    rows: Table,
    field: str,
    pattern: str,
    whole_value: bool,
    ignore_case: bool,
    new_field: str,
) -> Table:
    """Mark whether a text has the right format, in a new true or false field.

    Empty values stay empty. The log shows how many values are wrong.
    """
    if not pattern:
        raise ToolError("Enter a pattern")
    t = Rows(context, rows)
    name = t.new(new_field)
    value = sql.SQL("regexp_like({}, {}, {})").format(
        t.text(field),
        t.values(f"^(?:{pattern})$" if whole_value else pattern),
        t.values("i" if ignore_case else ""),
    )
    (wrong,) = t.counts(sql.SQL("NOT {}").format(value))
    context.log(f"{wrong} values do not match")
    return t.store({name: value})


_CASES: dict[str, LiteralString] = {
    "upper case": "upper({v})",
    "lower case": "lower({v})",
    "title case": "initcap({v})",
    "sentence case": "upper(left({v}, 1)) || lower(substr({v}, 2))",
}


@tools.tool(
    "change_case",
    "Change case",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        TEXT_FIELDS,
        Param(
            "case",
            "choice",
            "title case",
            choices=tuple(_CASES),
            help="How to write the text",
        ),
    ],
)
def change_case(context: RunContext, rows: Table, fields: str, case: str) -> Table:
    """Change text fields to upper, lower, title or sentence case.

    Title case starts every word with a capital letter. Letters after an
    apostrophe or hyphen also count as the start of a word.
    """
    t = Rows(context, rows)
    return _changed(
        t,
        {
            name: sql.SQL(_CASES[case]).format(v=t.ref(name))
            for name in _text_fields(t, fields)
        },
    )


@tools.tool(
    "trim_spaces",
    "Trim spaces",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        TEXT_FIELDS,
        Param("repeated_spaces", "boolean", True, help="Make them a single space"),
        Param(
            "empty_to_null",
            "boolean",
            False,
            help="Turn texts without any characters into empty (NULL) values",
        ),
    ],
)
def trim_spaces(
    context: RunContext,
    rows: Table,
    fields: str,
    repeated_spaces: bool,
    empty_to_null: bool,
) -> Table:
    """Remove spaces at the start and end of texts, and double spaces inside.

    Tabs, line ends and non-breaking spaces count as spaces.
    """
    t = Rows(context, rows)
    changes = {}
    for name in _text_fields(t, fields):
        value = sql.SQL("regexp_replace({}, {}, '', 'g')").format(
            t.ref(name), t.values(f"^{_SPACE}+|{_SPACE}+$")
        )
        if repeated_spaces:
            value = sql.SQL("regexp_replace({}, {}, ' ', 'g')").format(
                value, t.values(f"{_SPACE}+")
            )
        if empty_to_null:
            value = sql.SQL("NULLIF({}, '')").format(value)
        changes[name] = value
    return _changed(t, changes)


SEPARATOR_HELP = r"Text between the parts; \t for a tab, \n for a new line"


@tools.tool(
    "split_text_to_fields",
    "Split text to fields",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param("separator", "text", ",", help=SEPARATOR_HELP),
        Param("parts", "integer", 2, minimum=1, maximum=100, help="Number of fields"),
        Param(
            "prefix", "text", "", help="Start of the new names; the field name if empty"
        ),
        Param("trim", "boolean", True, help="Remove spaces around the parts"),
    ],
)
def split_text_to_fields(
    context: RunContext,
    rows: Table,
    field: str,
    separator: str,
    parts: int,
    prefix: str,
    trim: bool,
) -> Table:
    """Split a text at a separator, with one new field for each part.

    The fields are called name_1, name_2 and so on. Missing parts stay empty. If
    a text has more parts than fields, the last ones are left out and the log
    shows how many texts that concerns.
    """
    t = Rows(context, rows)
    text = t.text(field)
    pieces = sql.SQL("string_to_array({}, {})").format(
        text, t.values(_separator(separator))
    )
    template: LiteralString = "btrim(({})[{}])" if trim else "({})[{}]"
    changes = {
        t.new(f"{prefix.strip() or field}_{i}"): sql.SQL(template).format(
            pieces, sql.Literal(i)
        )
        for i in range(1, parts + 1)
    }
    (more,) = t.counts(
        sql.SQL("cardinality({}) > {}").format(pieces, sql.Literal(parts))
    )
    t.warn(more, f"have more than {parts} parts; the rest was left out")
    return t.store(changes)


def _separator(text: str) -> str:
    if not text:
        raise ToolError("Enter a separator")
    return unescape(text)


@tools.tool(
    "split_text_to_rows",
    "Split text to rows",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param("separator", "text", ",", help=SEPARATOR_HELP),
        Param("trim", "boolean", True, help="Remove spaces around the parts"),
    ],
)
def split_text_to_rows(
    context: RunContext, rows: Table, field: str, separator: str, trim: bool
) -> Table:
    """Split a text at a separator, with one row for each part.

    All other values and the geometry are repeated, and the rows get new ids.
    Rows without a text are kept once.
    """
    t = Rows(context, rows)
    part = sql.SQL("btrim(s.part)" if trim else "s.part")
    return _to_rows(
        t,
        sql.SQL("string_to_table({}, {})").format(
            t.text(field), t.values(_separator(separator))
        ),
        {field: part},
    )


def _to_rows(
    t: Rows, items: sql.Composable, changes: dict[str, sql.Composable]
) -> Table:
    """Repeat each row for every item (``s.part``) of a set."""
    parts = []
    for name in t.names:
        value = changes.pop(name, None) or t.ref(name)
        parts.append((value, name))
    parts += [(value, name) for name, value in changes.items()]
    output = Output()
    for value, name in parts:
        output.add(value, name)
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY t.fid, s.n) AS fid, {} {} FROM {} AS t"
        " LEFT JOIN LATERAL {} WITH ORDINALITY AS s(part, n) ON true"
    ).format(output.columns, t.ws.geometry(t.data, "t"), t.source, items)
    return t.ws.create_like(
        t.data, query, t.values.params, name=f"{t.data.name} rows", context=t.context
    )


@tools.tool(
    "join_fields",
    "Join fields",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("fields", "text", help=f"{FIELDS_HELP}, in the wanted order"),
        Param("separator", "text", " ", help=SEPARATOR_HELP),
        Param(
            "skip_empty", "boolean", True, help="No extra separators for empty values"
        ),
        new_field("joined"),
    ],
)
def join_fields(
    context: RunContext,
    rows: Table,
    fields: str,
    separator: str,
    skip_empty: bool,
    new_field: str,
) -> Table:
    """Combine several fields into one text, with a separator between them.

    Numbers and dates are written as they are stored.
    """
    t = Rows(context, rows)
    names = t.groups(fields)
    if not names:
        raise ToolError("Enter the fields to join")
    template: LiteralString = (
        "NULLIF(btrim({}), '')" if skip_empty else "coalesce({}, '')"
    )
    parts = sql.SQL(", ").join(sql.SQL(template).format(t.text(n)) for n in names)
    # Not concat_ws: a function takes at most 100 arguments.
    value = sql.SQL("NULLIF(array_to_string(ARRAY[{}], {}), '')").format(
        parts, t.values(unescape(separator))
    )
    return t.store({t.new(new_field): value})


@tools.tool(
    "pad_text",
    "Pad text",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param("length", "integer", minimum=1, maximum=1000, help="Characters"),
        Param("fill_with", "text", "0", help="Character to add"),
        Param(
            "side",
            "choice",
            "start",
            choices=("start", "end"),
            help="Where to add the characters",
        ),
        overwrite(),
    ],
)
def pad_text(
    context: RunContext,
    rows: Table,
    field: str,
    length: int,
    fill_with: str,
    side: str,
    new_field: str,
) -> Table:
    """Add characters until a text has a certain length, such as leading zeros.

    Longer texts are not cut. Numbers become text, because numbers cannot have
    leading zeros.
    """
    if not fill_with:
        raise ToolError("Enter a character to fill with")
    t = Rows(context, rows)
    target = t.target(new_field, field)
    template: LiteralString = (
        "CASE WHEN char_length({v}) >= {n} THEN {v} ELSE lpad({v}, {n}, {c}) END"
        if side == "start"
        else "CASE WHEN char_length({v}) >= {n} THEN {v} ELSE rpad({v}, {n}, {c}) END"
    )
    value = sql.SQL(template).format(
        v=t.text(field), n=t.values(length, "integer"), c=t.values(fill_with)
    )
    return t.store({target: value})


@tools.tool(
    "extract_part_of_text",
    "Extract part of text",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "start",
            "integer",
            1,
            help="Position of the first character; -3 for the third from the end",
        ),
        Param(
            "length", "integer", None, minimum=1, help="Characters; to the end if empty"
        ),
        overwrite(),
    ],
)
def extract_part_of_text(
    context: RunContext,
    rows: Table,
    field: str,
    start: int,
    length: int | None,
    new_field: str,
) -> Table:
    """Take characters from a text by their position. The first one is 1."""
    if start == 0:
        raise ToolError("start: the first character is 1, and the last one is -1")
    t = Rows(context, rows)
    target = t.target(new_field, field)
    template: LiteralString = "substr({}, {})" if start > 0 else "right({}, {})"
    value = sql.SQL(template).format(t.text(field), t.values(abs(start), "integer"))
    if length is not None:
        value = sql.SQL("left({}, {})").format(value, t.values(length, "integer"))
    return t.store({target: value})


@tools.tool(
    "text_length",
    "Text length",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, new_field("length")],
)
def text_length(context: RunContext, rows: Table, field: str, new_field: str) -> Table:
    """Count the characters of a text, including spaces."""
    t = Rows(context, rows)
    return t.store({t.new(new_field): sql.SQL("char_length({})").format(t.text(field))})


@tools.tool(
    "remove_accents",
    "Remove accents",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[TEXT_FIELDS],
)
def remove_accents(context: RunContext, rows: Table, fields: str) -> Table:
    """Replace letters with accents by plain letters, for example č by c.

    Letters of other alphabets, such as Cyrillic, are not converted, but lose
    their accents too.
    """
    t = Rows(context, rows)
    single = {k: v for k, v in LETTERS.items() if len(v) == 1}
    double = {k: v for k, v in LETTERS.items() if len(v) > 1}
    changes = {}
    for name in _text_fields(t, fields):
        value: sql.Composable = sql.SQL("translate({}, {}, {})").format(
            t.ref(name), t.values("".join(single)), t.values("".join(single.values()))
        )
        for old, new in double.items():
            value = sql.SQL("replace({}, {}, {})").format(
                value, t.values(old), t.values(new)
            )
        changes[name] = sql.SQL(
            "normalize(regexp_replace(normalize({}, NFD), {}, '', 'g'), NFC)"
        ).format(value, t.values(r"[\u0300-\u036f]"))
    return _changed(t, changes)


_GROUPING = r"\s\u00a0\u202f'\u2019"
_NUMBER_RUN = (
    r"(?:(?<![[:alnum:]])[-+\u2212])?[.,]?[0-9]"
    rf"(?:[0-9.,{_GROUPING}]*[0-9])?(?:[eE][-+]?[0-9]+)?"
)
DECIMAL = Param(
    "decimal_separator",
    "choice",
    "point",
    choices=("point", "comma"),
    help="Between the whole part and the decimals; the other one groups thousands",
)


def _read_number(
    t: Rows, text: sql.Composable, decimal_separator: str, position: int = 1
) -> sql.Composable:
    """Find a number in a text and convert it.

    First everything that looks like a number is taken, then it must be written
    correctly as a whole. So 1,23 with a decimal point is not read as 1.
    """
    point, group = (r"\.", ",") if decimal_separator == "point" else (",", ".")
    strict = (
        r"^[-+\u2212]?(?:(?:[0-9]+"
        rf"|[0-9]{{1,3}}(?:[{group}{_GROUPING}][0-9]{{3}})+)(?:{point}[0-9]+)?"
        rf"|{point}[0-9]+)(?:[eE][-+]?[0-9]+)?$"
    )
    run = sql.SQL("regexp_substr({}, {}, 1, {})").format(
        text, t.values(_NUMBER_RUN), t.values(position, "integer")
    )
    number = sql.SQL("translate(regexp_replace({}, {}, '', 'g'), {}, '-.')").format(
        run, t.values(f"[{group}{_GROUPING}]"), t.values("\u2212,")
    )
    return sql.SQL(
        "(CASE WHEN {run} ~ {strict} AND pg_input_is_valid({number},"
        " 'double precision') THEN {number}::double precision END)"
    ).format(run=run, strict=t.values(strict), number=number)


@tools.tool(
    "text_to_number",
    "Text to number",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[FIELD, DECIMAL, overwrite()],
)
def text_to_number(
    context: RunContext,
    rows: Table,
    field: str,
    decimal_separator: str,
    new_field: str,
) -> Table:
    """Read numbers from a text, also with units or thousands separators.

    - "1,250.5 m²" becomes 1250.5 with a decimal point.
    - "1.250,5 kn" becomes 1250.5 with a decimal comma.
    - Only the first number in a text is read.
    - Texts without a number, or with one that does not fit the chosen decimal
      separator, are left empty and counted in the log.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    value = _read_number(t, t.text(field), decimal_separator)
    return t.store({target: t.check_converted(field, value, "hold no number")})


@tools.tool(
    "extract_numbers_from_text",
    "Extract numbers from text",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        DECIMAL,
        Param("position", "integer", 1, minimum=1, help="2 takes the second number"),
        new_field("number"),
    ],
)
def extract_numbers_from_text(
    context: RunContext,
    rows: Table,
    field: str,
    decimal_separator: str,
    position: int,
    new_field: str,
) -> Table:
    """Copy a number inside a text to a new field, such as 12 from "Main St 12b".

    A minus only counts if there is no letter or digit directly before it. Rows
    without such a number stay empty.
    """
    t = Rows(context, rows)
    value = _read_number(t, t.text(field), decimal_separator, position)
    return t.store({t.new(new_field): value})


_THOUSANDS = {"none": "", "comma": ",", "point": ".", "space": " ", "apostrophe": "'"}


@tools.tool(
    "number_to_text",
    "Number to text",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELD,
        Param(
            "decimals", "integer", 2, minimum=0, maximum=15, help="Number of decimals"
        ),
        Param(
            "decimal_separator",
            "choice",
            "point",
            choices=("point", "comma"),
            help="Between the whole part and the decimals",
        ),
        Param(
            "thousands_separator",
            "choice",
            "none",
            choices=tuple(_THOUSANDS),
            help="Between groups of three digits",
        ),
        Param("before", "text", "", help='Text before the number, such as "EUR "'),
        Param("after", "text", "", help='Text after the number, such as " m"'),
        overwrite(),
    ],
)
def number_to_text(
    context: RunContext,
    rows: Table,
    field: str,
    decimals: int,
    decimal_separator: str,
    thousands_separator: str,
    before: str,
    after: str,
    new_field: str,
) -> Table:
    """Write numbers as text with a fixed number of decimals.

    Numbers are rounded. The result cannot be used for calculations.
    """
    if decimal_separator == thousands_separator:
        raise ToolError("The two separators must be different")
    t = Rows(context, rows)
    target = t.target(new_field, field)
    text = sql.SQL("round(({})::numeric, {})::text").format(
        t.number(field), sql.Literal(decimals)
    )
    value: sql.Composable = sql.SQL("split_part({}, '.', 1)").format(text)
    if thousands_separator != "none":
        value = sql.SQL("regexp_replace({}, {}, {}, 'g')").format(
            value,
            t.values(r"([0-9])(?=(?:[0-9]{3})+$)"),
            t.values(r"\1" + _THOUSANDS[thousands_separator]),
        )
    if decimals:
        value = sql.SQL("{} || {} || split_part({}, '.', 2)").format(
            value, t.values("." if decimal_separator == "point" else ","), text
        )
    value = sql.SQL("{} || {} || {}").format(t.values(before), value, t.values(after))
    return t.store({target: value})


# --- structured values


def _json(t: Rows, field: str) -> sql.Composable:
    """Return a field as ``jsonb``; NULL if the text is not JSON."""
    column = t.column(field)
    if column.type in ("json", "jsonb"):
        return sql.SQL("({})::jsonb").format(t.ref(field))
    if not column.is_text:
        raise ToolError(f'"{field}" does not hold JSON')
    value = sql.SQL(
        "(CASE WHEN pg_input_is_valid({v}, 'jsonb') THEN {v}::jsonb END)"
    ).format(v=t.ref(field))
    return t.check_converted(field, value, "are not valid JSON")


@tools.tool(
    "expand_json_field",
    "Expand JSON field",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help='Field with objects such as {"a": 1, "b": 2}'),
        Param("prefix", "text", "", help="Start of the names of the new fields"),
        Param("keep_field", "boolean", False, help="Keep the JSON field as well"),
    ],
)
def expand_json_field(
    context: RunContext, rows: Table, field: str, prefix: str, keep_field: bool
) -> Table:
    """Create one field for each key of the JSON objects in a field.

    Fields become numbers or true/false if all their values are; everything else
    becomes text, also lists and objects inside the JSON.
    """
    t = Rows(context, rows)
    value = _json(t, field)
    found = t.query(
        sql.SQL(
            "SELECT e.key, count(*) FILTER (WHERE jsonb_typeof(e.value) = 'number'),"
            " count(*) FILTER (WHERE jsonb_typeof(e.value) = 'boolean'),"
            " count(*) FILTER (WHERE jsonb_typeof(e.value) <> 'null')"
            " FROM (SELECT {} AS j FROM {} AS t) AS o"
            " CROSS JOIN LATERAL jsonb_each("
            "CASE WHEN jsonb_typeof(o.j) = 'object' THEN o.j END) AS e"
            " GROUP BY e.key ORDER BY e.key LIMIT {}"
        ).format(value, t.source, sql.Literal(MAX_NEW_FIELDS + 1))
    )
    if not found:
        raise ToolError(f'There are no JSON objects in "{field}"')
    if len(found) > MAX_NEW_FIELDS:
        raise ToolError(f"There are more than {MAX_NEW_FIELDS} different keys")
    used = {"fid", "geom", *t.names} - (set() if keep_field else {field})
    changes = {}
    for key, numeric, boolean, filled in found:
        item = sql.SQL("({} ->> {})").format(value, t.values(key))
        if filled and numeric == filled:
            item = sql.SQL("({})::numeric::double precision").format(item)
        elif filled and boolean == filled:
            item = sql.SQL("({})::boolean").format(item)
        # Another type of value than an object has no keys.
        changes[label(prefix + key, used)] = sql.SQL(
            "CASE WHEN jsonb_typeof({}) = 'object' THEN {} END"
        ).format(value, item)
    if keep_field:
        return t.store(changes)
    same = changes.pop(field, None)
    if same is not None:
        return t.store({field: same, **changes})
    return t.store(changes, drop=[field])


@tools.tool(
    "json_list_to_rows",
    "JSON list to rows",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[Param("field", "field", help="Field with lists such as [1, 2, 3]")],
)
def json_list_to_rows(context: RunContext, rows: Table, field: str) -> Table:
    """Create one row for each item of the JSON lists in a field.

    Items become text; use "Expand JSON field" next if they are objects. All
    other values and the geometry are repeated, and the rows get new ids. Rows
    without a list are kept once, with an empty value.
    """
    t = Rows(context, rows)
    value = _json(t, field)
    return _to_rows(
        t,
        sql.SQL(
            "jsonb_array_elements(CASE WHEN jsonb_typeof({v}) = 'array' THEN {v} END)"
        ).format(v=value),
        {field: sql.SQL("s.part #>> '{{}}'").format()},
    )


@tools.tool(
    "get_json_value",
    "Get JSON value",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with JSON"),
        Param("path", "text", help="For example address.city or $.items[0].name"),
        new_field("json_value"),
    ],
)
def get_json_value(
    context: RunContext, rows: Table, field: str, path: str, new_field: str
) -> Table:
    """Copy one value from the JSON in a field, found by its path, as text.

    The first item of a list is [0]. Rows without the value stay empty.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    path = path.strip()
    if not path.startswith(("$", "lax ", "strict ")):
        path = f"$.{path}"
    place = t.values(path)
    [(valid,)] = t.query(
        sql.SQL("SELECT pg_input_is_valid({}, 'jsonpath')").format(place)
    )
    if not valid:
        raise ToolError(f"This is not a valid path: {path}")
    value = sql.SQL(
        "jsonb_path_query_first({}, {}::jsonpath, '{{}}', true) #>> '{{}}'"
    ).format(_json(t, field), place)
    return t.store({name: value})


@tools.tool(
    "list_to_rows",
    "List to rows",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[Param("field", "field", help="Field with a list type, such as text[]")],
)
def list_to_rows(context: RunContext, rows: Table, field: str) -> Table:
    """Create one row for each item of a list field.

    Some formats, such as GeoJSON, can store lists. All other values and the
    geometry are repeated, and the rows get new ids. Rows without a list are
    kept once, with an empty value.
    """
    t = Rows(context, rows)
    if not t.column(field).type.endswith("[]"):
        raise ToolError(
            f'"{field}" is not a list; use "Split text to rows" for texts such as a, b'
        )
    return _to_rows(
        t, sql.SQL("unnest({})").format(t.ref(field)), {field: sql.SQL("s.part")}
    )
