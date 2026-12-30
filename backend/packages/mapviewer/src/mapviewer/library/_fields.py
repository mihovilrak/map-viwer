"""Shared by the attribute and table tools: fields, values and safe conversions.

The row that is changed always has the alias ``t`` in the queries.
"""

from __future__ import annotations

import datetime
import decimal
import math
import re
import secrets
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.postgis import GEOMETRY, ID, Column, Workspace, unique_name
from mapviewer.tools import Param, Port

ROWS = Port("rows", "table", help="Table or layer; its geometries stay as they are")
RESULT = Port("result", "table", follows="rows")
TABLE = Port("result", "table")
REPORT = Port("result", "report")

MAX_NEW_FIELDS = 200
"""Most fields that a tool makes from the values in a table."""

MAX_NEW_ROWS = 1_000_000
"""Most rows that a tool makes up, for example in a series of dates."""

FIELD_TYPES: dict[str, LiteralString] = {
    "text": "text",
    "integer": "bigint",
    "decimal": "double precision",
    "boolean": "boolean",
    "date": "date",
    "datetime": "timestamp",
}
"""Types offered for new fields, as in the attribute table."""

NUMBER = r"^\s*[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?\s*$"
"""PostgreSQL pattern of a plain number in a text."""

ISO_DATE = r"^\s*[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}([T ].*)?$"

STATISTICS = (
    "count",
    "sum",
    "mean",
    "minimum",
    "maximum",
    "median",
    "standard deviation",
    "variance",
    "range",
    "distinct",
    "first",
    "last",
    "most common",
)
_ANY_KIND = ("count", "distinct", "first", "last", "most common")

FIELDS_HELP = "Field names, separated by commas"
GROUP = Param(
    "group_field", "field", None, help="Work separately within each value of this field"
)
GROUPS = Param(
    "group_fields",
    "text",
    "",
    help=f"{FIELDS_HELP}; leave empty for one result for all rows",
)
ORDER = Param(
    "order_field",
    "field",
    None,
    help="Rows are taken in the order of this field; the row id if left empty",
)
DESCENDING = Param("descending", "boolean", False, help="Start with the highest value")


def overwrite(what: str = "field") -> Param:
    """Return the setting for tools that write to the field they read."""
    return Param(
        "new_field",
        "text",
        "",
        help=f"Name for a new field; leave empty to overwrite the {what}",
    )


def new_field(default: str) -> Param:
    """Return the setting for tools that always add a field."""
    return Param("new_field", "text", default, help="Name of the field to add")


# --- text typed by the user


def field_names(text: str) -> list[str]:
    """Split names separated by commas. Names with a comma can be quoted."""
    items = re.findall(r"""(?:"(?:[^"]|"")*"|[^,\n])+""", text)
    names = [unquote(item.strip()) for item in items]
    return list(dict.fromkeys(name for name in names if name))


def unquote(text: str) -> str:
    """Remove double quotes around a name."""
    if re.fullmatch(r'"(?:[^"]|"")*"', text):
        return text[1:-1].replace('""', '"')
    return text


def split_items(text: str) -> list[str]:
    """Split at semicolons and line ends, but not inside quotes."""
    items = re.findall(r"""(?:"(?:[^"]|"")*"|'(?:[^']|'')*'|[^;\n])+""", text)
    return [item.strip() for item in items if item.strip()]


def numbers(text: str, what: str) -> list[float]:
    """Read numbers separated by commas, semicolons or spaces.

    Args:
        text: What the user typed.
        what: Name of the setting, for the message.
    """
    result = []
    for part in re.split(r"[,;\s]+", text.strip()):
        if not part:
            continue
        try:
            value = float(part)
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            raise ToolError(f'{what}: "{part}" is not a number')
        result.append(value)
    if not result:
        raise ToolError(f"{what}: enter at least one number")
    return result


def check_size(values: Iterable[float]) -> None:
    """Raise if numbers are so large that their squares are not numbers any more."""
    if any(abs(value) > 1e150 for value in values):
        raise ToolError("There are numbers that are too large to calculate with")


def unescape(text: str) -> str:
    r"""Return a separator; ``\t`` and ``\n`` stand for a tab and a new line."""
    return text.replace("\\t", "\t").replace("\\n", "\n")


def check_name(name: str, taken: Iterable[str] = ()) -> None:
    """Raise if a new field cannot have this name.

    The rules are those of the attribute table.
    """
    if not name.strip() or name != name.strip():
        raise ToolError("The field name must not be empty or start or end with a space")
    if not name.isprintable():
        raise ToolError("The field name contains an invalid character")
    if len(name.encode()) > 63:
        raise ToolError("The field name is too long (at most 63 bytes)")
    if name.lower() in (ID, GEOMETRY):
        raise ToolError(f'"{name}" is a reserved name')
    if name in taken:
        raise ToolError(f'The field "{name}" already exists')


def label(text: str | None, used: set[str]) -> str:
    """Make a field name from a value, and add it to the names in use."""
    name = "".join(c if c.isprintable() else " " for c in text or "").strip()
    name = name or "(empty)"
    if name.lower() in (ID, GEOMETRY):
        name += "_"
    name = unique_name(name, used)
    used.add(name)
    return name


def random_seed(context: RunContext, seed: int | None) -> int:
    """Return the seed, or make one and write it to the log."""
    if seed is None:
        seed = secrets.randbelow(1_000_000)
        context.log(f"Seed: {seed}. Use it to get the same result again.")
    return seed


SEED = Param(
    "seed",
    "integer",
    None,
    help="Any number; the same number gives the same result. Random if empty",
)


# --- SQL


RANDOM: LiteralString = (
    "(('x' || substr(md5({} || ':' || t.fid), 1, 13))::bit(52)::bigint"
    " / 4503599627370496::double precision)"
)
"""A number from 0 up to 1 that depends only on a text (the seed) and the row id."""


class Values:
    """Values of a query. Calling it adds one and returns its placeholder."""

    def __init__(self) -> None:
        """Start without values."""
        self.params: dict[str, Any] = {}

    def __call__(self, value: Any, type_: LiteralString = "text") -> sql.Composable:
        """Add a value with a PostgreSQL type."""
        name = f"v{len(self.params)}"
        self.params[name] = value
        return sql.SQL("({}::" + type_ + ")").format(sql.Placeholder(name))


def type_sql(name: str) -> sql.SQL:
    """Return a type name that was read from the database as SQL."""
    return sql.SQL(name)  # type: ignore[arg-type]


def storage(column: Column) -> sql.SQL:
    """Return the type for changed values of a column.

    Text loses its length limit, because casts would cut long values off.
    """
    return type_sql("text" if column.is_text else column.type)


def as_text(column: Column, value: sql.Composable) -> sql.Composable:
    """Return a value as text; equal numbers give the same text."""
    if column.type.startswith("numeric"):
        return sql.SQL("trim_scale({})::text").format(value)
    return sql.SQL("({})::text").format(value)


def comparable(column: Column, value: sql.Composable) -> sql.Composable:
    """Return a value that can be sorted and grouped (JSON cannot)."""
    if column.kind == "other":
        return sql.SQL("({})::text").format(value)
    return value


def is_empty(column: Column, value: sql.Composable) -> sql.Composable:
    """Return a condition: the value is missing, or a text without characters."""
    if column.is_text:
        return sql.SQL("({} IS NULL OR btrim({}) = '')").format(value, value)
    return sql.SQL("({} IS NULL)").format(value)


def safe_number(value: sql.Composable) -> sql.Composable:
    """Read a text as a number; NULL if it is not a plain number."""
    return sql.SQL(
        "(CASE WHEN {v} ~ {pattern} AND pg_input_is_valid({v}, 'double precision')"
        " THEN {v}::double precision END)"
    ).format(v=value, pattern=sql.Literal(NUMBER))


def finite(column: Column, value: sql.Composable) -> sql.Composable:
    """Turn the special values NaN and infinity of a number column into NULL."""
    if "int" in column.type:
        return value
    return sql.SQL(
        "(CASE WHEN {v} NOT IN ('NaN', 'Infinity', '-Infinity') THEN {v} END)"
    ).format(v=value)


def convert(
    column: Column, value: sql.Composable, target: str
) -> sql.Composable | None:
    """Convert a value to one of :data:`FIELD_TYPES`; NULL if it does not fit.

    Returns:
        The expression, or ``None`` if the types have nothing in common.
    """
    kind = column.kind
    if target == "text":
        return as_text(column, value)
    if kind == "other":
        value, kind = sql.SQL("({})::text").format(value), "text"
    if target == "boolean":
        return _to_boolean(kind, value)
    if target in ("integer", "decimal"):
        return _to_number(column, kind, value, target)
    if target == "date":
        if kind in ("date", "datetime"):
            return sql.SQL("({})::date").format(value)
        template: LiteralString = "'date') THEN {v}::date END)"
    else:
        if kind in ("date", "datetime"):
            return sql.SQL("({})::timestamp").format(value)
        template = "'timestamp') THEN {v}::timestamp END)"
    if kind != "text":
        return None
    return sql.SQL(
        "(CASE WHEN {v} ~ {pattern} AND pg_input_is_valid({v}, " + template
    ).format(v=value, pattern=sql.Literal(ISO_DATE))


def _to_boolean(kind: str, value: sql.Composable) -> sql.Composable | None:
    if kind == "boolean":
        return value
    if kind == "number":
        return sql.SQL("({} <> 0)").format(value)
    if kind == "text":
        return sql.SQL(
            "(CASE WHEN lower(btrim({v})) IN ('true', 't', 'yes', 'y', '1') THEN true"
            " WHEN lower(btrim({v})) IN ('false', 'f', 'no', 'n', '0') THEN false END)"
        ).format(v=value)
    return None


def _to_number(
    column: Column, kind: str, value: sql.Composable, target: str
) -> sql.Composable | None:
    if kind == "boolean":
        value = sql.SQL("({})::integer").format(value)
    elif kind == "text":
        # As numeric, so that long whole numbers keep all their digits.
        value = sql.SQL(
            "(CASE WHEN {v} ~ {pattern} AND"
            " pg_input_is_valid({v}, 'double precision') THEN {v}::numeric END)"
        ).format(v=value, pattern=sql.Literal(NUMBER))
    elif kind != "number":
        return None
    if target == "decimal":
        return sql.SQL("({})::double precision").format(value)
    if kind == "boolean" or (kind == "number" and "int" in column.type):
        return sql.SQL("({})::bigint").format(value)
    if column.type in ("real", "double precision"):
        # A cast to numeric keeps 15 digits, but rounds halves up as expected.
        return sql.SQL(
            "(CASE WHEN abs({v}) < 1e14 THEN round({v}::numeric)::bigint"
            " WHEN abs({v}) < 9.2e18 THEN {v}::bigint END)"
        ).format(v=value)
    return sql.SQL("(CASE WHEN abs({v}) < 9.2e18 THEN round({v})::bigint END)").format(
        v=value
    )


def plain(value: Any) -> Any:
    """Turn a value from the database into one that fits in JSON."""
    if isinstance(value, decimal.Decimal):
        whole = value.is_finite() and value == value.to_integral_value()
        value = int(value) if whole and abs(value) < 1e15 else float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, datetime.date | datetime.time):
        return value.isoformat()
    return value if value is None or isinstance(value, bool | int | str) else str(value)


# --- the table that a tool works on


class Rows:
    """An input table, its columns, and the values of the query on it."""

    def __init__(self, context: RunContext, data: Table) -> None:
        """Read the columns of the table."""
        self.context = context
        self.ws = Workspace.of(context)
        self.data = data
        self.columns = self.ws.columns(data)
        self.names = [c.name for c in self.columns]
        self.values = Values()
        self.source = self.ws.relation(data)
        self._numbers: dict[str, sql.Composable] = {}

    # --- fields

    def column(self, name: str) -> Column:
        """Return a column, or raise if there is none with this name."""
        for column in self.columns:
            if column.name == name:
                return column
        raise ToolError(
            f'There is no field "{name}" in {self.data.name or "the input"}'
        )

    def ref(self, name: str) -> sql.Composable:
        """Return a column for the query."""
        return identifier("t", self.column(name).name)

    def fields(self, text: str, *, kinds: Sequence[str] = ()) -> list[str]:
        """Read a list of fields; all fields if it is empty.

        Args:
            text: Names separated by commas.
            kinds: Take only fields of these kinds if the list is empty.
        """
        names = field_names(text)
        for name in names:
            self.column(name)
        if names:
            return names
        return [c.name for c in self.columns if not kinds or c.kind in kinds]

    def groups(self, text: str) -> list[str]:
        """Read a list of fields that may be empty."""
        return self.fields(text) if field_names(text) else []

    def target(self, name: str, field: str) -> str:
        """Return the field to write to: a new one, or ``field`` if empty."""
        self.column(field)
        return self.new(name) if name.strip() else field

    def new(self, name: str) -> str:
        """Check the name of a field to add."""
        check_name(name, self.names)
        return name

    # --- values

    def text(self, name: str) -> sql.Composable:
        """Return a field as text."""
        column = self.column(name)
        return as_text(column, self.ref(name))

    def number(self, name: str) -> sql.Composable:
        """Return a field as a number.

        Numbers stored as text are read. Texts that are not numbers become NULL
        and are counted in the log, as are NaN and infinity.

        Raises:
            ToolError: If the field holds no numbers at all.
        """
        column = self.column(name)
        ref = self.ref(name)
        if column.is_number:
            return finite(column, ref)
        if column.kind == "boolean":
            return sql.SQL("({})::integer").format(ref)
        if not column.is_text:
            raise ToolError(f'"{name}" does not hold numbers, but {column.type}')
        if name in self._numbers:
            return self._numbers[name]
        value = safe_number(ref)
        filled, bad = self.counts(
            sql.SQL("btrim({}) <> ''").format(ref),
            sql.SQL("btrim({}) <> '' AND {} IS NULL").format(ref, value),
        )
        if bad and bad == filled:
            raise ToolError(
                f'"{name}" does not hold plain numbers; try "Text to number" first'
            )
        if bad:
            self.warn(bad, f'in "{name}" could not be read as numbers')
        self._numbers[name] = value
        return value

    def double(self, name: str) -> sql.Composable:
        """Return a field as a number with decimals; see :meth:`number`."""
        return sql.SQL("({})::double precision").format(self.number(name))

    def date(self, name: str) -> sql.Composable:
        """Return a date field.

        Raises:
            ToolError: If it is not one.
        """
        column = self.column(name)
        if column.kind not in ("date", "datetime"):
            raise ToolError(f'"{name}" does not hold dates; use "Text to date" first')
        return self.ref(name)

    def possible(self, name: str, value: sql.Composable) -> sql.Composable:
        """Leave out dates that were calculated, but are not in the years 1 to 9999.

        PostgreSQL can store them, but most programs cannot read them.
        """
        value = sql.SQL(
            "(CASE WHEN {v} >= '0001-01-01' AND {v} < '10000-01-01' THEN {v} END)"
        ).format(v=value)
        return self.check_converted(name, value, "became dates out of range")

    def sortable(self, name: str) -> sql.Composable:
        """Return a field for sorting and grouping."""
        return comparable(self.column(name), self.ref(name))

    # --- queries

    def query(self, statement: sql.Composable) -> list[tuple[Any, ...]]:
        """Run a query with the values collected so far."""
        with self.ws.connection() as conn:
            return conn.execute(statement, self.values.params).fetchall()

    def counts(self, *conditions: sql.Composable) -> tuple[int, ...]:
        """Count the rows for which each condition is true."""
        columns = sql.SQL(", ").join(
            sql.SQL("count(*) FILTER (WHERE {})").format(c) for c in conditions
        )
        return self.query(
            sql.SQL("SELECT {} FROM {} AS t").format(columns, self.source)
        )[0]

    def warn(self, count: int, text: str) -> None:
        """Log how many values have a problem, if any."""
        if count:
            noun = "value" if count == 1 else "values"
            self.context.log(f"{count} {noun} {text}", "warning")

    def check_converted(
        self, name: str, value: sql.Composable, what: str
    ) -> sql.Composable:
        """Log how many filled values became NULL; returns ``value``."""
        filled = sql.SQL("NOT {}").format(is_empty(self.column(name), self.ref(name)))
        (bad,) = self.counts(sql.SQL("{} AND {} IS NULL").format(filled, value))
        self.warn(bad, f'in "{name}" {what} and were left empty')
        return value

    def window(
        self,
        order_field: str | None = None,
        group_field: str | None = None,
        *,
        descending: bool = False,
        frame: sql.Composable | None = None,
    ) -> sql.Composable:
        """Return ``(PARTITION BY ... ORDER BY ...)`` for a window function.

        Rows with the same value are taken in the order of their ids.
        """
        parts = [self.sortable(group_field)] if group_field else []
        order: list[sql.Composable] = [sql.SQL("t.fid")]
        if order_field:
            order.insert(0, self.order(order_field, descending))
        elif descending:
            order = [sql.SQL("t.fid DESC")]
        return sql.SQL("({} ORDER BY {} {})").format(
            partition_by(parts), sql.SQL(", ").join(order), frame or sql.SQL("")
        )

    def order(self, name: str, descending: bool) -> sql.Composable:
        """Return a field for ``ORDER BY``; empty values come last."""
        return sql.SQL(
            "{} DESC NULLS LAST" if descending else "{} ASC NULLS LAST"
        ).format(self.sortable(name))

    def group_join(
        self,
        value: sql.Composable,
        aggregate: LiteralString,
        group_field: str | None,
    ) -> sql.Composable:
        """Join a statistic of each group as ``s.v``.

        For aggregates that cannot be window functions, such as percentiles.

        Args:
            value: Value to aggregate.
            aggregate: SQL with ``v`` as the value.
            group_field: One group for all rows if left out.
        """
        group = (
            sql.SQL("dense_rank() OVER (ORDER BY {})").format(
                self.sortable(group_field)
            )
            if group_field
            else sql.SQL("1")
        )
        return sql.SQL(
            " JOIN (WITH n AS (SELECT t.fid, {} AS g, {} AS v FROM {} AS t),"
            " a AS (SELECT g, {} AS v FROM n GROUP BY g)"
            " SELECT n.fid, a.v FROM n JOIN a ON a.g = n.g) AS s ON s.fid = t.fid"
        ).format(group, value, self.source, sql.SQL(aggregate))

    def store(
        self,
        changes: Mapping[str, sql.Composable] | None = None,
        *,
        drop: Sequence[str] = (),
        joins: sql.Composable | None = None,
        where: sql.Composable | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> Table:
        """Store the rows with changed and new fields, as the same kind of data.

        Ids, geometries and the order of the fields are kept.

        Args:
            changes: Values by field; names that do not exist yet are added.
            drop: Fields to leave out.
            joins: SQL that follows the table in the ``FROM`` clause.
            where: Only these rows are kept.
            params: More values for the query.
        """
        changes = dict(changes or {})
        parts: list[sql.Composable] = []
        for name in self.names:
            value = changes.pop(name, None)
            if name not in drop:
                parts.append(named(value or identifier("t", name), name))
        parts += [named(value, name) for name, value in changes.items()]
        query = sql.SQL("SELECT {} {} FROM {} AS t {} WHERE {}").format(
            sql.SQL(", ").join([sql.SQL("t.fid"), *parts]),
            self.ws.geometry(self.data, "t"),
            self.source,
            joins or sql.SQL(""),
            where or sql.SQL("true"),
        )
        return self.ws.create_like(
            self.data,
            query,
            {**self.values.params, **(params or {})},
            name=self.data.name,
            context=self.context,
        )

    def table(self, query: sql.Composable, suffix: str) -> Table:
        """Store a query as a plain table, named after the input."""
        return self.ws.create_table(
            query, self.values.params, name=f"{self.data.name} {suffix}".strip()
        )

    # --- statistics

    def aggregate(
        self, name: str, statistic: str, when: sql.Composable | None = None
    ) -> sql.Composable:
        """Return a statistic of a field for a query with ``GROUP BY``.

        Empty values are left out.

        Args:
            name: Field.
            statistic: One of :data:`STATISTICS`.
            when: Use only rows for which this is true.
        """
        column = self.column(name)
        if statistic in _ANY_KIND:
            value = self.sortable(name)
        elif statistic in ("minimum", "maximum") and column.kind != "boolean":
            value = self.sortable(name)
            if column.is_number:
                value = finite(column, value)
        else:
            value = self.number(name)
        if when is not None:
            value = sql.SQL("(CASE WHEN {} THEN {} END)").format(when, value)
        return sql.SQL(_AGGREGATES[statistic]).format(v=value)


_AGGREGATES: dict[str, LiteralString] = {
    "count": "count({v})",
    "sum": "sum({v})",
    "mean": "avg({v})::double precision",
    "minimum": "min({v})",
    "maximum": "max({v})",
    "median": ("percentile_cont(0.5) WITHIN GROUP (ORDER BY ({v})::double precision)"),
    "standard deviation": "stddev_samp(({v})::double precision)",
    "variance": "var_samp(({v})::double precision)",
    "range": "(max({v}) - min({v}))",
    "distinct": "count(DISTINCT {v})",
    "first": "(array_agg({v} ORDER BY t.fid) FILTER (WHERE {v} IS NOT NULL))[1]",
    "last": "(array_agg({v} ORDER BY t.fid DESC) FILTER (WHERE {v} IS NOT NULL))[1]",
    "most common": "mode() WITHIN GROUP (ORDER BY {v})",
}


def statistics(text: str) -> list[str]:
    """Read a list of statistics."""
    names = [name.lower().replace("_", " ") for name in field_names(text)]
    for name in names:
        if name not in STATISTICS:
            raise ToolError(
                f'Unknown statistic "{name}"; available: {", ".join(STATISTICS)}'
            )
    return names


STATISTICS_HELP = f"Separated by commas; available: {', '.join(STATISTICS)}"


def named(value: sql.Composable, name: str) -> sql.Composable:
    """Return ``value AS name`` for a ``SELECT`` list."""
    return sql.SQL("{} AS {}").format(value, identifier(name))


def partition_by(parts: Sequence[sql.Composable]) -> sql.Composable:
    """Return ``PARTITION BY ...``, or nothing if there are no groups."""
    if not parts:
        return sql.SQL("")
    return sql.SQL("PARTITION BY {}").format(sql.SQL(", ").join(parts))


class Output:
    """The ``SELECT`` list of a new table; every name is used only once."""

    def __init__(self) -> None:
        """Start without fields."""
        self.used = {ID, GEOMETRY}
        self.parts: list[sql.Composable] = []
        self.names: list[str] = []

    def add(self, value: sql.Composable, name: str) -> str:
        """Add a field and return its name, with a number if it was taken."""
        name = label(name, self.used)
        self.parts.append(named(value, name))
        self.names.append(name)
        return name

    @property
    def columns(self) -> sql.Composable:
        """The list, separated by commas."""
        return sql.SQL(", ").join(self.parts)


def group_query(
    rows: Rows,
    groups: Sequence[tuple[sql.Composable, str]],
    aggregates: Sequence[tuple[sql.Composable, str]],
    *,
    joins: sql.Composable | None = None,
    where: sql.Composable | None = None,
    rollup: bool = False,
    cube: bool = False,
) -> sql.Composable:
    """Return a query with one row per group, sorted by the groups.

    Without groups it gives one row for the whole table.

    Args:
        rows: The input.
        groups: Values to group by, with their names.
        aggregates: Statistics, with their names.
        joins: SQL that follows the table in the ``FROM`` clause.
        where: Use only these rows.
        rollup: Add subtotals after the groups, and a grand total at the end.
        cube: Together with ``rollup``: subtotals for every combination of the groups.
    """
    output = Output()
    keys = [value for value, _ in groups]
    for value, name in (*groups, *aggregates):
        output.add(value, name)
    listed = sql.SQL(", ").join(keys)
    order = listed if keys else sql.SQL("1")
    group = sql.SQL("GROUP BY {}").format(listed) if keys else sql.SQL("")
    if rollup:
        order = sql.SQL(", ").join(
            sql.SQL("grouping({k}), {k}").format(k=key) for key in keys
        )
        group = sql.SQL(
            "GROUP BY CUBE ({})" if cube else "GROUP BY ROLLUP ({})"
        ).format(listed)
    return sql.SQL(
        "SELECT row_number() OVER (ORDER BY {}) AS fid, {} FROM {} AS t {} WHERE {} {}"
    ).format(
        order,
        output.columns,
        rows.source,
        joins or sql.SQL(""),
        where or sql.SQL("true"),
        group,
    )


def pivot_query(
    rows: Rows,
    groups: Sequence[str],
    column_field: str,
    value_field: str | None,
    statistic: str,
    *,
    total: bool = False,
) -> sql.Composable:
    """Return a query that turns the values of a field into fields.

    Args:
        rows: The input.
        groups: Fields that identify a row of the result.
        column_field: Field whose values become fields.
        value_field: Field to summarize; ``None`` counts rows.
        statistic: One of :data:`STATISTICS`.
        total: Add a field for all values together.
    """
    if value_field is None and statistic != "count":
        raise ToolError(f"Choose a value field to calculate the {statistic}")
    column = rows.column(column_field)
    key = rows.text(column_field)
    order = (
        sql.SQL("min({})").format(rows.ref(column_field))
        if column.kind in ("number", "date", "datetime")
        else sql.SQL("1")
    )
    found = rows.query(
        sql.SQL(
            "SELECT {} FROM {} AS t GROUP BY 1 ORDER BY {} NULLS LAST LIMIT {}"
        ).format(key, rows.source, order, sql.Literal(MAX_NEW_FIELDS + 1))
    )
    if len(found) > MAX_NEW_FIELDS:
        raise ToolError(
            f'"{column_field}" has more than {MAX_NEW_FIELDS} different values;'
            " that would be too many fields"
        )
    count = sql.SQL("count(CASE WHEN {} THEN 1 END)")
    aggregates: list[tuple[sql.Composable, str]] = []
    for (value,) in found:
        when = sql.SQL("{} IS NOT DISTINCT FROM {}").format(key, rows.values(value))
        aggregates.append(
            (
                rows.aggregate(value_field, statistic, when)
                if value_field
                else count.format(when),
                value if value is not None else "",
            )
        )
    if total:
        everything = (
            rows.aggregate(value_field, statistic)
            if value_field
            else sql.SQL("count(*)")
        )
        aggregates.append((everything, "total"))
    return group_query(rows, [(rows.sortable(g), g) for g in groups], aggregates)
