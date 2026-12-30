"""Attribute table: dates and times."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._fields import (
    GROUP,
    MAX_NEW_ROWS,
    RESULT,
    ROWS,
    TABLE,
    Rows,
    field_names,
    new_field,
    overwrite,
    type_sql,
)
from mapviewer.tools import Param, tools

DATE = Param("field", "field", help="Field with dates, or dates and times")

_DAY, _YEAR = "([0-9]{1,2})", "([0-9]{4})"
# Pattern, and the order of its groups as year, month and day.
_FORMATS: dict[str, tuple[str, str]] = {
    "YYYY-MM-DD": (f"{_YEAR}-{_DAY}-{_DAY}", r"\1-\2-\3"),
    "DD.MM.YYYY": (rf"{_DAY}\.\s?{_DAY}\.\s?{_YEAR}\.?", r"\3-\2-\1"),
    "DD/MM/YYYY": (f"{_DAY}/{_DAY}/{_YEAR}", r"\3-\2-\1"),
    "MM/DD/YYYY": (f"{_DAY}/{_DAY}/{_YEAR}", r"\3-\1-\2"),
    "DD-MM-YYYY": (f"{_DAY}-{_DAY}-{_YEAR}", r"\3-\2-\1"),
    "MM-DD-YYYY": (f"{_DAY}-{_DAY}-{_YEAR}", r"\3-\1-\2"),
    "YYYY/MM/DD": (f"{_YEAR}/{_DAY}/{_DAY}", r"\1-\2-\3"),
    "YYYY.MM.DD": (rf"{_YEAR}\.\s?{_DAY}\.\s?{_DAY}\.?", r"\1-\2-\3"),
    "YYYYMMDD": ("([0-9]{4})([0-9]{2})([0-9]{2})", r"\1-\2-\3"),
}
_TIME = r"([0-9]{1,2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?)"


@tools.tool(
    "text_to_date",
    "Text to date",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with dates as text or number"),
        Param(
            "format",
            "choice",
            "DD.MM.YYYY",
            choices=tuple(_FORMATS),
            help="Order of year (YYYY), month (MM) and day (DD) in the text",
        ),
        Param(
            "with_time",
            "boolean",
            False,
            help="Also read the time after the date, such as 14:30 or 14:30:15",
        ),
        overwrite(),
    ],
)
def text_to_date(
    context: RunContext,
    rows: Table,
    field: str,
    format: str,
    with_time: bool,
    new_field: str,
) -> Table:
    """Read dates that are stored as text.

    Days and months can have one or two digits, years need four. Texts in
    another format and dates that do not exist, such as 31.2.2026, are left
    empty and counted in the log. A time after the date is ignored, unless you
    choose to read it; without a time, midnight is used.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    pattern, order = _FORMATS[format]
    whole = t.values(rf"^\s*{pattern}(?:[T,\s]+{_TIME})?\s*$")
    parts = t.values(rf"{order} \4" if with_time else order)
    kind: LiteralString = "timestamp" if with_time else "date"
    value = sql.SQL(
        "(CASE WHEN {text} ~ {whole} AND pg_input_is_valid({date}, {kind})"
        " THEN {date}::" + kind + " END)"
    ).format(
        text=t.text(field),
        whole=whole,
        date=sql.SQL("regexp_replace({}, {}, {})").format(t.text(field), whole, parts),
        kind=sql.Literal(kind),
    )
    return t.store({target: t.check_converted(field, value, f"are not {format} dates")})


_TEXT_FORMATS: dict[str, LiteralString] = {
    "YYYY-MM-DD": "YYYY-MM-DD",
    "DD.MM.YYYY": "DD.MM.YYYY",
    "DD.MM.YYYY.": "DD.MM.YYYY.",
    "D.M.YYYY": "FMDD.FMMM.YYYY",
    "DD/MM/YYYY": "DD/MM/YYYY",
    "MM/DD/YYYY": "MM/DD/YYYY",
    "YYYYMMDD": "YYYYMMDD",
    "YYYY-MM": "YYYY-MM",
    "YYYY": "YYYY",
    "31 May 2026": "FMDD FMMonth YYYY",
    "May 31, 2026": "FMMonth FMDD, YYYY",
    "Sunday": "FMDay",
    "May": "FMMonth",
    "HH:MM": "HH24:MI",
    "HH:MM:SS": "HH24:MI:SS",
    "YYYY-MM-DD HH:MM": "YYYY-MM-DD HH24:MI",
    "YYYY-MM-DD HH:MM:SS": "YYYY-MM-DD HH24:MI:SS",
    "DD.MM.YYYY HH:MM": "DD.MM.YYYY HH24:MI",
    "DD/MM/YYYY HH:MM": "DD/MM/YYYY HH24:MI",
    "MM/DD/YYYY HH:MM": "MM/DD/YYYY HH24:MI",
}


@tools.tool(
    "date_to_text",
    "Date to text",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        DATE,
        Param(
            "format",
            "choice",
            "DD.MM.YYYY",
            choices=tuple(_TEXT_FORMATS),
            help="How the date is written",
        ),
        overwrite(),
    ],
)
def date_to_text(
    context: RunContext, rows: Table, field: str, format: str, new_field: str
) -> Table:
    """Write dates as text in a chosen format. Names of months are in English.

    Only YYYY-MM-DD and YYYYMMDD keep the order of time when text is sorted.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    value = sql.SQL("to_char(({})::timestamp, {})").format(
        t.date(field), sql.Literal(_TEXT_FORMATS[format])
    )
    return t.store({target: value})


_PARTS: dict[str, LiteralString] = {
    "year": "year",
    "quarter": "quarter",
    "month": "month",
    "week": "week",
    "week_year": "isoyear",
    "day": "day",
    "day_of_year": "doy",
    "weekday": "isodow",
    "hour": "hour",
    "minute": "minute",
    "second": "second",
}


@tools.tool(
    "extract_date_parts",
    "Extract date parts",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        DATE,
        Param(
            "parts",
            "text",
            "year, month, day",
            help=f"Separated by commas; available: {', '.join(_PARTS)}",
        ),
        Param(
            "prefix", "text", "", help="Start of the new names; the field name if empty"
        ),
    ],
)
def extract_date_parts(
    context: RunContext, rows: Table, field: str, parts: str, prefix: str
) -> Table:
    """Add a field with a whole number for each part of a date.

    - The fields are called date_year, date_month and so on.
    - weekday is 1 for Monday to 7 for Sunday.
    - week is the ISO week. It can belong to another year than the date at the
      turn of the year; week_year gives that year.
    """
    t = Rows(context, rows)
    value = t.date(field)
    changes = {}
    for part in field_names(parts):
        key = part.lower().replace(" ", "_")
        if key not in _PARTS:
            raise ToolError(f'Unknown part "{part}"; available: {", ".join(_PARTS)}')
        name = t.new(f"{prefix.strip() or field}_{key}")
        changes[name] = sql.SQL(
            "floor(extract(" + _PARTS[key] + " FROM ({})::timestamp))::integer"
        ).format(value)
    if not changes:
        raise ToolError("Enter at least one part")
    return t.store(changes)


TRUNCATE: dict[str, LiteralString] = {
    "minute": "minute",
    "hour": "hour",
    "day": "day",
    "week": "week",
    "month": "month",
    "quarter": "quarter",
    "year": "year",
    "decade": "decade",
}
"""Periods that dates can be cut to, for ``date_trunc``."""


def truncated(value: sql.Composable, period: str) -> sql.Composable:
    """Return the start of the period, as a date unless it is within a day."""
    kind: LiteralString = "timestamp" if period in ("minute", "hour") else "date"
    return sql.SQL("date_trunc({}, ({})::timestamp)::" + kind).format(
        sql.Literal(TRUNCATE[period]), value
    )


@tools.tool(
    "truncate_dates",
    "Truncate dates",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        DATE,
        Param(
            "to",
            "choice",
            "month",
            choices=tuple(TRUNCATE),
            help="Period whose start is used",
        ),
        overwrite(),
    ],
)
def truncate_dates(
    context: RunContext, rows: Table, field: str, to: str, new_field: str
) -> Table:
    """Replace dates by the start of their hour, week, month or other period.

    Weeks start on Monday. For days and longer periods the result is a date
    without a time.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    return t.store({target: truncated(t.date(field), to)})


_SECONDS: dict[str, int] = {
    "seconds": 1,
    "minutes": 60,
    "hours": 3600,
    "days": 86_400,
    "weeks": 604_800,
}


@tools.tool(
    "date_difference",
    "Date difference",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("start_field", "field", help="Field with the first date"),
        Param(
            "end_field",
            "field",
            None,
            help="Field with the second date; the current date and time if empty",
        ),
        Param(
            "unit",
            "choice",
            "days",
            choices=(*_SECONDS, "months", "years"),
            help="Unit of time",
        ),
        new_field("difference"),
    ],
)
def date_difference(
    context: RunContext,
    rows: Table,
    start_field: str,
    end_field: str | None,
    unit: str,
    new_field: str,
) -> Table:
    """Calculate the time between two dates.

    The result is negative if the end is before the start. Months and years are
    counted when they are complete, like an age. Other units have decimals.
    """
    t = Rows(context, rows)
    start = sql.SQL("({})::timestamp").format(t.date(start_field))
    end = (
        sql.SQL("({})::timestamp").format(t.date(end_field))
        if end_field
        else sql.SQL("LOCALTIMESTAMP")
    )
    if unit in _SECONDS:
        value = sql.SQL("(extract(epoch FROM {} - {}) / {})::double precision").format(
            end, start, sql.Literal(_SECONDS[unit])
        )
    else:
        template: LiteralString = (
            "(extract(year FROM age({e}, {s})) * 12"
            " + extract(month FROM age({e}, {s})))::integer"
            if unit == "months"
            else "extract(year FROM age({e}, {s}))::integer"
        )
        value = sql.SQL(template).format(e=end, s=start)
    return t.store({t.new(new_field): value})


INTERVALS: dict[str, LiteralString] = {
    "seconds": "interval '1 second'",
    "minutes": "interval '1 minute'",
    "hours": "interval '1 hour'",
    "days": "interval '1 day'",
    "weeks": "interval '7 days'",
    "months": "interval '1 month'",
    "quarters": "interval '3 months'",
    "years": "interval '1 year'",
}


@tools.tool(
    "add_time_to_dates",
    "Add time to dates",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        DATE,
        Param("amount", "integer", 1, help="Negative numbers move dates to the past"),
        Param("unit", "choice", "days", choices=tuple(INTERVALS), help="Unit of time"),
        Param(
            "amount_field",
            "field",
            None,
            help="Field with a different amount for each row; replaces the amount",
        ),
        overwrite(),
    ],
)
def add_time_to_dates(
    context: RunContext,
    rows: Table,
    field: str,
    amount: int,
    unit: str,
    amount_field: str | None,
    new_field: str,
) -> Table:
    """Move dates by a period.

    The last day of a month stays within the month: one month after 31 January
    is 28 or 29 February. Dates without a time stay dates, unless hours, minutes
    or seconds are added. Amounts from a field are rounded to whole numbers.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    number = (
        sql.SQL("round(({})::numeric)::double precision").format(t.number(amount_field))
        if amount_field
        else t.values(amount, "double precision")
    )
    dates = t.column(field).kind == "date" and unit not in (
        "seconds",
        "minutes",
        "hours",
    )
    kind: LiteralString = "date" if dates else "timestamp"
    value = sql.SQL("(({})::timestamp + {} * " + INTERVALS[unit] + ")::" + kind).format(
        t.date(field), number
    )
    return t.store({target: t.possible(field, value)})


@tools.tool(
    "convert_time_zone",
    "Convert time zone",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with dates and times"),
        Param(
            "from_zone",
            "text",
            "UTC",
            help="Such as Europe/Zagreb. Not used if the field stores a time zone",
        ),
        Param(
            "to_zone", "text", "Europe/Zagreb", help="Such as America/New_York or UTC"
        ),
        overwrite(),
    ],
)
def convert_time_zone(
    context: RunContext,
    rows: Table,
    field: str,
    from_zone: str,
    to_zone: str,
    new_field: str,
) -> Table:
    """Convert times from one time zone to another, with daylight saving time.

    Use names with a region and a city, or UTC. The result is the local time in
    the new zone, stored without the zone.
    """
    t = Rows(context, rows)
    target = t.target(new_field, field)
    if t.column(field).kind != "datetime":
        raise ToolError(f'"{field}" does not hold dates with times')
    zones = []
    for zone in (from_zone, to_zone):
        found = t.query(
            sql.SQL(
                "SELECT name FROM pg_timezone_names WHERE lower(name) = lower({})"
            ).format(t.values(zone.strip()))
        )
        if not found:
            raise ToolError(f'Unknown time zone "{zone}"; use names like Europe/Zagreb')
        zones.append(t.values(found[0][0]))
    value = t.ref(field)
    if "without time zone" in t.column(field).type:
        value = sql.SQL("({} AT TIME ZONE {})").format(value, zones[0])
    value = sql.SQL("({} AT TIME ZONE {})").format(value, zones[1])
    return t.store({target: t.possible(field, value)})


@tools.tool(
    "combine_date_and_time",
    "Combine date and time",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("date_field", "field", help="Field with dates"),
        Param("time_field", "field", help="Field with times, such as 14:30"),
        new_field("date_time"),
    ],
)
def combine_date_and_time(
    context: RunContext, rows: Table, date_field: str, time_field: str, new_field: str
) -> Table:
    """Combine a date and a time in one new field.

    The time can be a text such as 14:30 or 14:30:15, or a time field. Rows where
    one of the two is missing or cannot be read stay empty.
    """
    t = Rows(context, rows)
    column = t.column(time_field)
    if column.type.startswith("time ") or column.type == "time":
        time = sql.SQL("({})::time").format(t.ref(time_field))
    elif column.is_text:
        time = sql.SQL(
            "(CASE WHEN {v} ~ {pattern} AND pg_input_is_valid({v}, 'time')"
            " THEN {v}::time END)"
        ).format(v=t.ref(time_field), pattern=t.values(rf"^\s*{_TIME}\s*$"))
        time = t.check_converted(time_field, time, "are not times")
    else:
        raise ToolError(f'"{time_field}" does not hold times')
    value = sql.SQL("({})::date + {}").format(t.date(date_field), time)
    return t.store({t.new(new_field): value})


_STEPS = ("hour", "day", "week", "month", "quarter", "year")
STEP_INTERVALS: dict[str, LiteralString] = {
    "minute": "interval '1 minute'",
    "hour": "interval '1 hour'",
    "day": "interval '1 day'",
    "week": "interval '7 days'",
    "month": "interval '1 month'",
    "quarter": "interval '3 months'",
    "year": "interval '1 year'",
    "decade": "interval '10 years'",
}


def check_period_count(
    t: Rows, value: sql.Composable, step: str, limit: int = MAX_NEW_ROWS
) -> None:
    """Raise if there are too many periods between the first and last date."""
    [(count,)] = t.query(
        sql.SQL(
            "SELECT extract(epoch FROM max(v) - min(v)) / extract(epoch FROM {})"
            " FROM (SELECT ({})::timestamp AS v FROM {} AS t) AS s"
        ).format(sql.SQL(STEP_INTERVALS[step]), value, t.source)
    )
    if count is not None and count > limit:
        raise ToolError(
            f"There are more than {limit:,} periods between the first and the last"
            " date; choose a longer period, or check the dates"
        )


@tools.tool(
    "fill_missing_dates",
    "Fill missing dates",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        DATE,
        Param("step", "choice", "day", choices=_STEPS, help="Wanted at least once"),
        GROUP,
    ],
)
def fill_missing_dates(
    context: RunContext, rows: Table, field: str, step: str, group_field: str | None
) -> Table:
    """Add a row for every day, month or other period that has none.

    The new rows have the first day of the period and the group; all other fields
    are empty. Existing rows stay as they are, sorted by date. Nothing is added
    before the first and after the last date. Within groups, each group has its
    own first and last date. The result is a table without geometries.
    """
    t = Rows(context, rows)
    date = t.date(field)
    check_period_count(t, date, step)
    group = t.ref(group_field) if group_field else sql.SQL("1")
    key = t.sortable(group_field) if group_field else sql.SQL("1")
    kind = type_sql(t.column(field).type)
    added = []
    for column in t.columns:
        if column.name == field:
            value: sql.Composable = sql.SQL("m.d::{}").format(kind)
        elif column.name == group_field:
            value = sql.SQL("m.g")
        else:
            value = sql.SQL("NULL::{}").format(type_sql(column.type))
        added.append(value)
    columns = sql.SQL(", ").join(t.ref(n) for n in t.names)
    order: list[sql.Composable] = [identifier("a", field)]
    if group_field:
        first: sql.Composable = identifier("a", group_field)
        if t.column(group_field).kind == "other":
            first = sql.SQL("{}::text").format(first)
        order.insert(0, first)
    one: sql.Composable = sql.SQL("(array_agg(g))[1]")
    if group_field and t.column(group_field).kind == "other":
        # Lists of lists would become a table, if they are collected.
        one = sql.SQL("min(g::text)::{}").format(type_sql(t.column(group_field).type))
    interval = sql.SQL(STEP_INTERVALS[step])
    unit = sql.Literal(step)
    query = sql.SQL(
        "WITH p AS (SELECT {group} AS g, {key} AS k,"
        " date_trunc({unit}, ({date})::timestamp) AS d"
        " FROM {source} AS t WHERE {date} IS NOT NULL),"
        " e AS (SELECT {one} AS g, k, min(d) AS low, max(d) AS high"
        " FROM p GROUP BY k),"
        " s AS (SELECT e.g, e.k, x.d FROM e"
        " CROSS JOIN LATERAL generate_series(e.low, e.high, {interval}) AS x(d)),"
        " m AS (SELECT s.g, s.d FROM s LEFT JOIN (SELECT DISTINCT"
        " coalesce(k::text, '') AS k, k IS NULL AS n, d FROM p) AS q"
        " ON q.d = s.d AND q.k = coalesce(s.k::text, '') AND q.n = (s.k IS NULL)"
        " WHERE q.d IS NULL),"
        " a AS (SELECT t.fid AS fid, {columns} FROM {source} AS t"
        " UNION ALL SELECT NULL, {added} FROM m)"
        " SELECT row_number() OVER (ORDER BY {order}, a.fid) AS fid, {result} FROM a"
    ).format(
        group=group,
        key=key,
        one=one,
        unit=unit,
        date=date,
        source=t.source,
        interval=interval,
        columns=columns,
        added=sql.SQL(", ").join(added),
        order=sql.SQL(", ").join(order),
        result=sql.SQL(", ").join(identifier("a", n) for n in t.names),
    )
    return t.table(query, "with all dates")


@tools.tool(
    "time_bins",
    "Time bins",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        DATE,
        Param(
            "size",
            "integer",
            15,
            minimum=1,
            maximum=100_000,
            help="Length of a step, in the unit below",
        ),
        Param(
            "unit",
            "choice",
            "minutes",
            choices=("minutes", "hours", "days"),
            help="Unit of time",
        ),
        new_field("time_bin"),
    ],
)
def time_bins(
    context: RunContext, rows: Table, field: str, size: int, unit: str, new_field: str
) -> Table:
    """Group times into equal steps, such as 15 minutes or 10 days.

    The result is the start of the step. Steps are counted from Monday,
    1 January 2001, at midnight.
    """
    t = Rows(context, rows)
    value = sql.SQL(
        "date_bin({} * " + INTERVALS[unit] + ", ({})::timestamp, '2001-01-01')"
    ).format(sql.Literal(size), t.date(field))
    if unit == "days":
        value = sql.SQL("{}::date").format(value)
    return t.store({t.new(new_field): value})
