"""Table tools: join and relate two tables. The second one has the alias ``o``."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportTable, Table
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._fields import (
    FIELDS_HELP,
    REPORT,
    RESULT,
    ROWS,
    TABLE,
    Rows,
    as_text,
    field_names,
    finite,
    overwrite,
)
from mapviewer.postgis import Column
from mapviewer.tools import Param, Port, tools

OTHER = Port("other", "table", help="Table or layer to join")
FIELD = Param("field", "field", help="Field of rows to compare")
OTHER_FIELD = Param("other_field", "field", help="Field of other to compare")
IGNORE_CASE = Param(
    "ignore_case", "boolean", False, help="Capital letters and outer spaces are ignored"
)
FIELDS_TO_ADD = Param(
    "fields_to_add",
    "text",
    "",
    help=f"{FIELDS_HELP}, of other; all except the compared ones if empty",
)
PREFIX = Param("prefix", "text", "", help="Start of the names of the added fields")
FIRST, ALL = "first match", "all matches"
SEVERAL = Param(
    "several_matches",
    "choice",
    FIRST,
    choices=(FIRST, ALL),
    help="The first match is the one with the lowest row id. All matches repeat the"
    " row and its geometry for each one, and make new row ids",
)


@dataclasses.dataclass(slots=True, frozen=True)
class Keys:
    """How the rows of two tables are compared.

    Attributes:
        rows: Values of the first table (alias ``t``).
        other: Values of the second table (alias ``o``).
    """

    rows: list[sql.Composable]
    other: list[sql.Composable]

    @property
    def match(self) -> sql.Composable:
        """Condition for two rows that belong together. Empty values never do."""
        return sql.SQL(" AND ").join(
            sql.SQL("{} = {}").format(a, b)
            for a, b in zip(self.rows, self.other, strict=True)
        )

    @property
    def other_filled(self) -> sql.Composable:
        """Condition for rows of the second table with a complete key."""
        return sql.SQL(" AND ").join(
            sql.SQL("{} IS NOT NULL").format(k) for k in self.other
        )


def _pair(
    a: Column, b: Column, ignore_case: bool
) -> tuple[sql.Composable, sql.Composable]:
    """Make two columns comparable; as text if their types differ."""
    left, right = identifier("t", a.name), identifier("o", b.name)
    dates = ("date", "datetime")
    if a.is_number and b.is_number:
        return finite(a, left), finite(b, right)
    if (a.kind == b.kind and a.kind in ("boolean", *dates)) or (
        a.kind in dates and b.kind in dates
    ):
        return left, right
    if a.is_text and b.is_text and not ignore_case:
        return left, right
    template: LiteralString = "lower(btrim({}))" if ignore_case else "btrim({})"
    return (
        sql.SQL(template).format(as_text(a, left)),
        sql.SQL(template).format(as_text(b, right)),
    )


def _keys(
    t: Rows,
    other: Rows,
    fields: Sequence[str],
    other_fields: Sequence[str],
    ignore_case: bool = False,
) -> Keys:
    if len(fields) != len(other_fields) or not fields:
        raise ToolError("Enter the same number of fields for both tables")
    pairs = [
        _pair(t.column(a), other.column(b), ignore_case)
        for a, b in zip(fields, other_fields, strict=True)
    ]
    return Keys([a for a, _ in pairs], [b for _, b in pairs])


def _unmatched(t: Rows, other: Rows, keys: Keys) -> int:
    """Count the rows of the first table without a partner, and log it."""
    (count, total) = t.counts(
        sql.SQL("NOT EXISTS (SELECT FROM {} AS o WHERE {})").format(
            other.source, keys.match
        ),
        sql.SQL("true"),
    )
    t.context.log(
        f"{count} of {total} rows have no match", "warning" if count else "info"
    )
    return count


def _added(
    t: Rows, other: Rows, names: str, prefix: str, compared: Sequence[str]
) -> tuple[sql.Composable, list[str]]:
    """Return the fields to take from the second table for a ``SELECT`` list."""
    wanted = field_names(names)
    for name in wanted:
        other.column(name)
    exclude = [n for n in other.names if n not in wanted] if wanted else compared
    return other.ws.attributes(
        other.data, "o", exclude=exclude, prefix=prefix, taken=t.names
    )


def _join(
    t: Rows,
    other: Rows,
    added: sql.Composable,
    source: sql.Composable,
    condition: sql.Composable,
    order: sql.Composable | None = None,
) -> Table:
    """Store all rows of the first table with the fields of the second one."""
    attributes, _ = t.ws.attributes(t.data, "t")
    query = sql.SQL(
        "SELECT t.fid {} {} {} FROM {} AS t LEFT JOIN {} ON {} ORDER BY t.fid, {}"
    ).format(
        t.ws.geometry(t.data, "t"),
        attributes,
        added,
        t.source,
        source,
        condition,
        order or sql.SQL("o.fid"),
    )
    return t.ws.create_like(
        t.data,
        query,
        t.values.params,
        name=f"{t.data.name} with {other.data.name or 'other'}",
        context=t.context,
    )


def _join_by_keys(
    t: Rows,
    other: Rows,
    keys: Keys,
    added: sql.Composable,
    several_matches: str,
) -> Table:
    _unmatched(t, other, keys)
    source = sql.SQL("{} AS o").format(other.source)
    if several_matches == FIRST:
        columns = sql.SQL(", ").join(keys.other)
        with t.ws.connection() as conn:
            row = conn.execute(
                sql.SQL(
                    "SELECT count(*) FROM (SELECT 1 FROM {} AS o WHERE {}"
                    " GROUP BY {} HAVING count(*) > 1) AS s"
                ).format(other.source, keys.other_filled, columns),
                {},
            ).fetchone()
        repeated = row[0] if row else 0
        if repeated:
            t.context.log(
                f"{repeated} keys occur more than once in {other.data.name or 'other'};"
                " only the first row of each is used",
                "warning",
            )
        source = sql.SQL(
            "(SELECT DISTINCT ON ({k}) o.* FROM {o} AS o WHERE {filled}"
            " ORDER BY {k}, o.fid) AS o"
        ).format(k=columns, o=other.source, filled=keys.other_filled)
    return _join(t, other, added, source, keys.match)


@tools.tool(
    "join_by_field",
    "Join by field",
    inputs=[ROWS, OTHER],
    outputs=[RESULT],
    params=[
        FIELD,
        OTHER_FIELD,
        FIELDS_TO_ADD,
        PREFIX,
        SEVERAL,
        IGNORE_CASE,
    ],
)
def join_by_field(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    other_field: str,
    fields_to_add: str,
    prefix: str,
    several_matches: str,
    ignore_case: bool,
) -> Table:
    """Add the fields of another table to the rows with the same key.

    - Rows without a match are kept, with empty values in the added fields. The
      log shows how many there are.
    - Empty keys never match.
    - A number and a text match if they look the same: 5 and "5", but not "05".
    - A number is added to the name of a field that exists already.
    """
    t, o = Rows(context, rows), Rows(context, other)
    keys = _keys(t, o, [field], [other_field], ignore_case)
    added, _ = _added(t, o, fields_to_add, prefix, [other_field])
    return _join_by_keys(t, o, keys, added, several_matches)


@tools.tool(
    "join_by_several_fields",
    "Join by several fields",
    inputs=[ROWS, OTHER],
    outputs=[RESULT],
    params=[
        Param("fields", "text", help=f"{FIELDS_HELP}, of rows"),
        Param(
            "other_fields",
            "text",
            "",
            help=f"{FIELDS_HELP}, of other, in the same order; the same names if empty",
        ),
        FIELDS_TO_ADD,
        PREFIX,
        SEVERAL,
        IGNORE_CASE,
    ],
)
def join_by_several_fields(
    context: RunContext,
    rows: Table,
    other: Table,
    fields: str,
    other_fields: str,
    fields_to_add: str,
    prefix: str,
    several_matches: str,
    ignore_case: bool,
) -> Table:
    """Add the fields of another table where all compared fields are the same.

    Works like "Join by field". A row with an empty value in one of the compared
    fields has no match.
    """
    t, o = Rows(context, rows), Rows(context, other)
    names = field_names(fields)
    others = field_names(other_fields) or names
    keys = _keys(t, o, names, others, ignore_case)
    added, _ = _added(t, o, fields_to_add, prefix, others)
    return _join_by_keys(t, o, keys, added, several_matches)


@tools.tool(
    "flatten_relationship",
    "Flatten relationship",
    inputs=[ROWS, OTHER],
    outputs=[RESULT],
    params=[FIELD, OTHER_FIELD, FIELDS_TO_ADD, PREFIX, IGNORE_CASE],
)
def flatten_relationship(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    other_field: str,
    fields_to_add: str,
    prefix: str,
    ignore_case: bool,
) -> Table:
    """Create one row for each related record of another table.

    A building with three owners gives three rows. The values and the geometry of
    the row are repeated, and the rows get new ids. Rows without related records
    are kept once.
    """
    t, o = Rows(context, rows), Rows(context, other)
    keys = _keys(t, o, [field], [other_field], ignore_case)
    added, _ = _added(t, o, fields_to_add, prefix, [other_field])
    return _join_by_keys(t, o, keys, added, ALL)


def _filter(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    other_field: str,
    ignore_case: bool,
    matching: bool,
) -> Table:
    t, o = Rows(context, rows), Rows(context, other)
    keys = _keys(t, o, [field], [other_field], ignore_case)
    template: LiteralString = (
        "EXISTS (SELECT FROM {} AS o WHERE {})"
        if matching
        else "NOT EXISTS (SELECT FROM {} AS o WHERE {})"
    )
    _unmatched(t, o, keys)
    return t.store(where=sql.SQL(template).format(o.source, keys.match))


@tools.tool(
    "keep_matching_rows",
    "Keep matching rows",
    inputs=[ROWS, OTHER],
    outputs=[RESULT],
    params=[FIELD, OTHER_FIELD, IGNORE_CASE],
)
def keep_matching_rows(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    other_field: str,
    ignore_case: bool,
) -> Table:
    """Keep only the rows whose key also occurs in another table.

    No fields are added, and a row stays one row if there are several matches.
    """
    return _filter(context, rows, other, field, other_field, ignore_case, True)


@tools.tool(
    "find_unmatched_rows",
    "Find unmatched rows",
    inputs=[ROWS, OTHER],
    outputs=[RESULT],
    params=[FIELD, OTHER_FIELD, IGNORE_CASE],
)
def find_unmatched_rows(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    other_field: str,
    ignore_case: bool,
) -> Table:
    """Keep only the rows whose key does not occur in another table.

    Rows with an empty key have no match either, so they are kept.
    """
    return _filter(context, rows, other, field, other_field, ignore_case, False)


@tools.tool(
    "full_join",
    "Full join",
    inputs=[ROWS, OTHER],
    outputs=[TABLE],
    params=[FIELD, OTHER_FIELD, PREFIX, IGNORE_CASE],
)
def full_join(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    other_field: str,
    prefix: str,
    ignore_case: bool,
) -> Table:
    """Combine all rows of two tables, also those without a match in the other.

    The result has all fields of both tables, with a row for each pair that
    matches. It is a table without geometries.
    """
    t, o = Rows(context, rows), Rows(context, other)
    keys = _keys(t, o, [field], [other_field], ignore_case)
    _unmatched(t, o, keys)
    attributes, _ = t.ws.attributes(rows, "t")
    added, _ = _added(t, o, "", prefix, [])
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY t.fid, o.fid) AS fid {} {}"
        " FROM {} AS t FULL JOIN {} AS o ON {}"
    ).format(attributes, added, t.source, o.source, keys.match)
    return t.table(query, f"with {other.name or 'other'}")


@tools.tool(
    "join_by_value_range",
    "Join by value range",
    inputs=[ROWS, OTHER],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field of rows with a number or date"),
        Param("from_field", "field", help="Field of other with the lower limit"),
        Param("to_field", "field", help="Field of other with the upper limit"),
        Param(
            "include_upper_limit",
            "boolean",
            False,
            help="Choose this if ranges are written as 0-9, 10-19",
        ),
        Param(
            "fields_to_add",
            "text",
            "",
            help=f"{FIELDS_HELP}, of other; all except the limits if empty",
        ),
        PREFIX,
        SEVERAL,
    ],
)
def join_by_value_range(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    from_field: str,
    to_field: str,
    include_upper_limit: bool,
    fields_to_add: str,
    prefix: str,
    several_matches: str,
) -> Table:
    """Add the fields of the row in another table whose range holds the value.

    For example a tax rate by income, or a price by date. An empty limit means
    that the range is open on that side. Rows without a match are kept.
    """
    t, o = Rows(context, rows), Rows(context, other)
    columns = [t.column(field), o.column(from_field), o.column(to_field)]
    if not all(c.is_number for c in columns) and not all(
        c.kind in ("date", "datetime") for c in columns
    ):
        raise ToolError("The three fields must all hold numbers, or all hold dates")
    upper: LiteralString = "<=" if include_upper_limit else "<"
    condition = sql.SQL(
        "{v} IS NOT NULL AND ({low} IS NULL OR {v} >= {low})"
        " AND ({high} IS NULL OR {v} " + upper + " {high})"
    ).format(
        v=t.ref(field), low=identifier("o", from_field), high=identifier("o", to_field)
    )
    keys = Keys([condition], [sql.SQL("true")])
    _unmatched(t, o, keys)
    added, _ = _added(t, o, fields_to_add, prefix, [from_field, to_field])
    source = sql.SQL("{} AS o").format(o.source)
    if several_matches == FIRST:
        source = sql.SQL(
            "LATERAL (SELECT o.* FROM {} AS o WHERE {} ORDER BY o.fid LIMIT 1) AS o"
        ).format(o.source, condition)
        condition = sql.SQL("true")
    return _join(t, o, added, source, condition)


@tools.tool(
    "join_by_nearest_time",
    "Join by nearest time",
    inputs=[ROWS, OTHER],
    outputs=[RESULT],
    params=[
        Param("date_field", "field", help="Field of rows with a date or time"),
        Param("other_date_field", "field", help="Field of other with a date or time"),
        Param(
            "maximum_difference",
            "number",
            None,
            minimum=0,
            help="Minutes; no limit if empty",
        ),
        Param(
            "fields_to_add", "text", "", help=f"{FIELDS_HELP}, of other; all if empty"
        ),
        PREFIX,
    ],
)
def join_by_nearest_time(
    context: RunContext,
    rows: Table,
    other: Table,
    date_field: str,
    other_date_field: str,
    maximum_difference: float | None,
    fields_to_add: str,
    prefix: str,
) -> Table:
    """Add the fields of the row in another table with the closest date or time.

    If two are equally close, the earlier one is used. Rows without a date, or
    without another one within the largest difference, are kept with empty values.
    """
    t, o = Rows(context, rows), Rows(context, other)
    a = sql.SQL("({})::timestamp").format(t.date(date_field))
    o.date(other_date_field)
    b = sql.SQL("({})::timestamp").format(identifier("o", other_date_field))
    added, _ = _added(t, o, fields_to_add, prefix, [])
    limit = sql.SQL("true")
    if maximum_difference is not None:
        limit = sql.SQL("abs(extract(epoch FROM d - at)) <= {}").format(
            t.values(maximum_difference * 60, "double precision")
        )
    # Each date is compared only with the last one before and the first one after
    # it; both have a running number.
    source = sql.SQL(
        "(WITH n AS (SELECT o.fid, {b} AS d, row_number() OVER (ORDER BY {b}, o.fid)"
        " AS n FROM {other} AS o WHERE {b} IS NOT NULL),"
        " c AS (SELECT row_id, at, count(n) OVER (ORDER BY at, row_id NULLS FIRST"
        " ROWS UNBOUNDED PRECEDING) AS n FROM"
        " (SELECT t.fid AS row_id, {a} AS at, NULL::bigint AS n FROM {rows} AS t"
        " WHERE {a} IS NOT NULL UNION ALL SELECT NULL, d, n FROM n) AS u),"
        " m AS (SELECT DISTINCT ON (c.row_id) c.row_id, n.fid AS match_id FROM c"
        " JOIN n ON n.n IN (c.n, c.n + 1) WHERE c.row_id IS NOT NULL AND {limit}"
        " ORDER BY c.row_id, abs(extract(epoch FROM n.d - c.at)), n.n)"
        " SELECT m.row_id, o.* FROM m JOIN {other} AS o ON o.fid = m.match_id) AS o"
    ).format(a=a, b=b, rows=t.source, other=o.source, limit=limit)
    [(found,)] = t.query(sql.SQL("SELECT count(*) FROM {}").format(source))
    (total,) = t.counts(sql.SQL("true"))
    context.log(
        f"{total - found} of {total} rows have no match",
        "warning" if total > found else "info",
    )
    return _join(t, o, added, source, sql.SQL("o.row_id = t.fid"))


@tools.tool(
    "check_relationship",
    "Check relationship",
    inputs=[ROWS, OTHER],
    outputs=[REPORT],
    params=[FIELD, OTHER_FIELD, IGNORE_CASE],
)
def check_relationship(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    other_field: str,
    ignore_case: bool,
) -> Report:
    """Check how well the keys of two tables fit before joining them.

    Shows how many rows have no match on either side, whether keys are repeated,
    and up to 100 of the keys without a match.
    """
    t, o = Rows(context, rows), Rows(context, other)
    keys = _keys(t, o, [field], [other_field], ignore_case)
    a, b = keys.rows[0], keys.other[0]
    side = sql.SQL(
        "SELECT count(*), count(*) FILTER (WHERE {k} IS NULL), count(DISTINCT {k}),"
        " count(*) FILTER (WHERE NOT EXISTS (SELECT FROM {to} WHERE {match}))"
        " FROM {source}"
    )
    missing = sql.SQL(
        "SELECT {k}::text, count(*) FROM {source} WHERE {k} IS NOT NULL AND"
        " NOT EXISTS (SELECT FROM {to} WHERE {match}) GROUP BY {k} ORDER BY {k}"
        " LIMIT 100"
    )
    left = sql.SQL("{} AS t").format(t.source)
    right = sql.SQL("{} AS o").format(o.source)
    first = {"k": a, "source": left, "to": right, "match": keys.match}
    second = {"k": b, "source": right, "to": left, "match": keys.match}
    counts = [t.query(side.format(**f))[0] for f in (first, second)]
    lists = [t.query(missing.format(**f)) for f in (first, second)]
    many = [total - empty > different for total, empty, different, _ in counts]
    names = [rows.name or "rows", other.name or "other"]
    kinds = {
        (False, False): "One to one",
        (False, True): "One to many",
        (True, False): "Many to one",
        (True, True): "Many to many",
    }
    labels = ["Rows", "Empty keys", "Different keys", "Rows without a match"]
    return Report(
        values={"Relationship": kinds[many[0], many[1]]},
        tables=[
            ReportTable(
                "Keys",
                ["", *names],
                [[label, counts[0][i], counts[1][i]] for i, label in enumerate(labels)],
            ),
            *(
                ReportTable(
                    f"Keys that are only in {name}",
                    ["Key", "Rows"],
                    [list(row) for row in found],
                )
                for name, found in zip(names, lists, strict=True)
            ),
        ],
    )


@tools.tool(
    "lookup_values",
    "Lookup values",
    inputs=[ROWS, Port("other", "table", help="Table with the codes and the names")],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field of rows with codes"),
        Param("code_field", "field", help="Field of other with the same codes"),
        Param("name_field", "field", help="Field of other with the new values"),
        Param(
            "unknown_codes",
            "choice",
            "keep",
            choices=("keep", "leave empty"),
            help="Codes that are not in the other table",
        ),
        IGNORE_CASE,
        overwrite(),
    ],
)
def lookup_values(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    code_field: str,
    name_field: str,
    unknown_codes: str,
    ignore_case: bool,
    new_field: str,
) -> Table:
    """Replace codes by the names that another table has for them.

    If a code occurs more than once in the other table, its first row is used.
    The result is text if codes are kept and have another type than the names.
    """
    t, o = Rows(context, rows), Rows(context, other)
    target = t.target(new_field, field)
    keys = _keys(t, o, [field], [code_field], ignore_case)
    names = o.column(name_field)
    _unmatched(t, o, keys)
    old: sql.Composable = t.ref(field)
    if unknown_codes != "keep":
        old = sql.SQL("NULL")
        new: sql.Composable = sql.SQL("o.v")
    elif t.column(field).type == names.type:
        new = sql.SQL("o.v")
    else:
        old, new = t.text(field), as_text(names, sql.SQL("o.v"))
    joins = sql.SQL(
        " LEFT JOIN (SELECT DISTINCT ON ({k}) {k} AS k, {v} AS v FROM {o} AS o"
        " WHERE {k} IS NOT NULL ORDER BY {k}, o.fid) AS o ON {a} = o.k"
    ).format(k=keys.other[0], v=identifier("o", name_field), o=o.source, a=keys.rows[0])
    value = sql.SQL("CASE WHEN o.k IS NULL THEN {} ELSE {} END").format(old, new)
    return t.store({target: value}, joins=joins)
