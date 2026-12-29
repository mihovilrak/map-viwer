"""Integration: table tools compared with Python's own statistics, dates and text."""

from __future__ import annotations

import collections
import datetime
import json
import math
import statistics
from typing import Any

import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

Row = tuple[Any, ...]


def table(ws: Workspace, columns: str, *rows: Row, name: str = "tablica") -> Table:
    """Create a table; ``columns`` are names with their types."""
    names = [part.split()[0] for part in columns.split(", ")]
    data = [dict(zip(names, row, strict=True)) for row in rows]
    text = json.dumps(data, default=str).replace("%", "%%")
    query: Any = "SELECT s.* FROM jsonb_to_recordset({}) AS s(COLUMNS)"
    query = query.replace("COLUMNS", columns)
    return ws.create_table(sql.SQL(query).format(sql.Literal(text)), name=name)


# --- statistics

VALUES: list[tuple[str, float | None]] = [
    ("a", 3),
    ("b", 5),
    ("a", 3),
    ("a", None),
    ("b", -1),
    ("a", 10),
    ("c", None),
]
VALUES += [("a", 4.5), ("b", 5), ("b", 0), ("b", 2)]


def _spread(function: Any) -> Any:
    return lambda values: function(values) if len(values) > 1 else None


STATISTICS: dict[str, Any] = {
    "count": len,
    "sum": sum,
    "mean": statistics.fmean,
    "minimum": min,
    "maximum": max,
    "median": statistics.median,
    "standard deviation": _spread(statistics.stdev),
    "variance": _spread(statistics.variance),
    "range": lambda values: max(values) - min(values),
    "distinct": lambda values: len(set(values)),
    "first": lambda values: values[0],
    "last": lambda values: values[-1],
    # The smallest of those that occur most often.
    "most common": lambda values: min(statistics.multimode(values)),
}


def expected(statistic: str, group: str | None) -> float | None:
    """Return a statistic of the values of a group, or of all."""
    kept = [v for g, v in VALUES if v is not None and group in (g, None)]
    if not kept:
        return 0 if statistic in ("count", "distinct") else None
    return STATISTICS[statistic](kept)


def close(value: Any) -> Any:
    return value if value is None else pytest.approx(float(value), rel=1e-9)


@pytest.mark.parametrize("statistic", list(STATISTICS))
def test_the_same_statistics_everywhere(
    workspace: Workspace, context: RunContext, statistic: str
) -> None:
    rows = table(workspace, "g text, v numeric, one text", *((*r, "x") for r in VALUES))
    wanted = {group: expected(statistic, group) for group in "abc"}

    result = tools.group_and_summarize(
        rows, group_fields="g", fields="v", statistics=statistic, context=context
    )
    name = next(
        c.name for c in workspace.columns(result) if c.name not in ("g", "rows")
    )
    found = dict(read_rows(workspace, result, f'g, "{name}"'))
    assert found == {k: close(v) for k, v in wanted.items()}

    options: dict[str, Any] = {"value_field": "v", "statistic": statistic}
    crossed = tools.cross_table(
        rows, row_field="one", column_field="g", context=context, **options
    )
    [found_row] = read_rows(workspace, crossed, "a, b, c, total")
    assert list(found_row) == [
        *(close(wanted[k]) for k in "abc"),
        close(expected(statistic, None)),
    ]
    wide = tools.pivot(
        rows, row_fields="one", column_field="g", context=context, **options
    )
    assert read_rows(workspace, wide, "a, b, c") == [
        tuple(close(wanted[k]) for k in "abc")
    ]

    report = tools.bar_chart(rows, category_field="g", context=context, **options)
    [chart] = report.charts
    [values] = chart.series.values()
    bars = dict(zip(chart.x, values, strict=True))
    assert bars == {k: close(v) for k, v in wanted.items() if k in bars}
    assert set("ab") <= bars.keys()


def test_bars_by_category(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "g text", *((g,) for g in "bcabbc"))
    for sort, names in (("value", ["b", "c", "a"]), ("category", ["a", "b", "c"])):
        report = tools.bar_chart(
            rows, category_field="g", sort_by=sort, context=context
        )
        assert report.charts[0].x == names
        [values] = report.charts[0].series.values()
        assert dict(zip(names, values, strict=True)) == {"a": 1, "b": 3, "c": 2}


@pytest.mark.parametrize(
    "statistic", [k for k in STATISTICS if k in tools.row_statistics.params[1].choices]
)
def test_row_statistics(
    workspace: Workspace, context: RunContext, statistic: str
) -> None:
    data = [(1, 2.5, 7), (4, None, 4), (None, None, 3), (None, None, None)]
    rows = table(workspace, "a int, b float8, c numeric", *data)
    result = tools.row_statistics(
        rows, fields="a, b, c", statistic=statistic, context=context
    )
    kept = [[v for v in row if v is not None] for row in data]
    wanted = [
        STATISTICS[statistic](v) if v else (0 if statistic == "count" else None)
        for v in kept
    ]
    assert [r[0] for r in read_rows(workspace, result, "row_statistic")] == [
        close(value) for value in wanted
    ]


def test_moving_average(workspace: Workspace, context: RunContext) -> None:
    values = [4, None, 6, 1, 9, 2]
    rows = table(workspace, "v int", *((v,) for v in values))
    for before, after in ((0, 0), (2, 0), (0, 3), (1, 1), (100, 100)):
        result = tools.moving_average(
            rows, field="v", rows_before=before, rows_after=after, context=context
        )
        wanted = []
        for i in range(len(values)):
            near = [
                v for v in values[max(0, i - before) : i + after + 1] if v is not None
            ]
            wanted.append(close(statistics.fmean(near)) if near else None)
        assert [r[0] for r in read_rows(workspace, result, "moving_average")] == wanted


@pytest.mark.parametrize("width", [0.5, 1, 2])
def test_standard_deviation_classes(
    workspace: Workspace, context: RunContext, width: float
) -> None:
    values = [2, 4, 4.5, 5, 9, 11, 30]
    rows = table(workspace, "v float8", *((v,) for v in values))
    result = tools.standard_deviation_classes(
        rows, field="v", class_width=width, context=context
    )
    mean, step = statistics.fmean(values), statistics.stdev(values) * width
    wanted = [
        math.floor((v - mean) / step) + 1
        if v >= mean
        else math.floor((v - mean) / step)
        for v in values
    ]
    assert [r[0] for r in read_rows(workspace, result, "class")] == wanted


def test_outliers_within_groups(workspace: Workspace, context: RunContext) -> None:
    """100 is far from the others in its group, but not from those of the other one."""
    data = [("a", v) for v in (1, 2, 2, 3, 3, 4, 100)]
    data += [("b", v) for v in (98, 99, 100, 101, 102, 1)]
    rows = table(workspace, "g text, v int", *data)
    for method, factor in (("interquartile range", 1.5), ("standard deviation", 2)):
        result = tools.find_outliers(
            rows,
            field="v",
            method=method,
            factor=factor,
            group_field="g",
            context=context,
        )
        found = [
            i for i, r in enumerate(read_rows(workspace, result, "outlier")) if r[0]
        ]
        assert found == [6, 12]
        result = tools.find_outliers(
            rows, field="v", method=method, factor=factor, context=context
        )
        assert not any(r[0] for r in read_rows(workspace, result, "outlier"))


def test_histogram_bins(workspace: Workspace, context: RunContext) -> None:
    values = [0, 1, 1.9, 2, 3.5, 4, 5.9, 6]
    rows = table(workspace, "v float8", *((v,) for v in values))
    report = tools.histogram(rows, field="v", bin_width=2, context=context)
    [chart] = report.charts
    [counts] = chart.series.values()
    assert sum(v or 0 for v in counts) == 8
    assert counts[:3] == [3, 2, 2] if len(counts) == 4 else [3, 2, 3]


def test_trend_line(workspace: Workspace, context: RunContext) -> None:
    points = [(1, 2.1), (2, 3.9), (3, 6.2), (4, 7.8)]
    rows = table(workspace, "x float8, y float8", *points)
    slope, intercept = statistics.linear_regression(*zip(*points, strict=True))
    report = tools.scatter_plot(rows, x_field="x", y_field="y", context=context)
    numbers = [v for v in report.values.values() if isinstance(v, int | float)]
    assert any(v == pytest.approx(slope) for v in numbers)
    assert any(v == pytest.approx(intercept) for v in numbers)
    without = tools.scatter_plot(
        rows, x_field="x", y_field="y", trend_line=False, context=context
    )
    assert len(without.charts[0].series) < len(report.charts[0].series)


# --- units

ONE = {
    "length": {
        "metres": 1609.344,
        "millimetres": 1_609_344,
        "centimetres": 160_934.4,
        "kilometres": 1.609344,
        "inches": 63_360,
        "feet": 5280,
        "yards": 1760,
        "miles": 1,
        "nautical miles": 0.868976242,
    },
    "area": {
        "acres": 640,
        "square feet": 27_878_400,
        "square yards": 3_097_600,
        "square miles": 1,
        "square metres": 2_589_988.110336,
        "ares": 25_899.88110336,
        "hectares": 258.9988110336,
        "square kilometres": 2.589988110336,
    },
    "volume": {
        "US gallons": 201.974026,
        "imperial gallons": 168.178557,
        "cubic feet": 27,
        "cubic yards": 1,
        "cubic metres": 0.764554857984,
        "litres": 764.554857984,
        "millilitres": 764_554.857984,
    },
    "mass": {
        "pounds": 1,
        "ounces": 16,
        "kilograms": 0.45359237,
        "grams": 453.59237,
        "tonnes": 0.00045359237,
    },
    "speed": {
        "knots": 1,
        "kilometres per hour": 1.852,
        "metres per second": 0.514444444,
        "miles per hour": 1.150779448,
    },
    "temperature": {
        "degrees Celsius": 100,
        "degrees Fahrenheit": 212,
        "kelvin": 373.15,
    },
    "angle": {"degrees": 180, "radians": 3.141592653589793, "gradians": 200},
    "time": {"days": 1, "hours": 24, "minutes": 1440, "seconds": 86_400},
    "pressure": {
        "bars": 1.01325,
        "hectopascals": 1013.25,
        "pascals": 101_325,
        "pounds per square inch": 14.6959488,
    },
}
"""The same amount in all units, from tables of units."""


@pytest.mark.parametrize("kind", list(ONE))
def test_all_units(workspace: Workspace, context: RunContext, kind: str) -> None:
    units = ONE[kind]
    for from_unit, amount in units.items():
        rows = table(workspace, "v float8", (amount,))
        for to_unit in units:
            if to_unit == from_unit:
                continue
            result = tools.unit_conversion(
                rows, field="v", from_unit=from_unit, to_unit=to_unit, context=context
            )
            [(value,)] = read_rows(workspace, result, "v")
            assert value == pytest.approx(units[to_unit], rel=1e-8), from_unit


def test_no_unit_is_forgotten() -> None:
    choices = tools.unit_conversion.params[1].choices
    assert set(choices) == {unit for units in ONE.values() for unit in units}


# --- dates

MOMENT = datetime.datetime(2026, 5, 3, 7, 4, 9)
WRITTEN = {
    "YYYY-MM-DD": "%Y-%m-%d",
    "DD.MM.YYYY": "%d.%m.%Y",
    "DD.MM.YYYY.": "%d.%m.%Y.",
    "D.M.YYYY": "%-d.%-m.%Y",
    "DD/MM/YYYY": "%d/%m/%Y",
    "MM/DD/YYYY": "%m/%d/%Y",
    "YYYYMMDD": "%Y%m%d",
    "YYYY-MM": "%Y-%m",
    "YYYY": "%Y",
    "31 May 2026": "%-d %B %Y",
    "May 31, 2026": "%B %-d, %Y",
    "Sunday": "%A",
    "May": "%B",
    "HH:MM": "%H:%M",
    "HH:MM:SS": "%H:%M:%S",
    "YYYY-MM-DD HH:MM": "%Y-%m-%d %H:%M",
    "YYYY-MM-DD HH:MM:SS": "%Y-%m-%d %H:%M:%S",
    "DD.MM.YYYY HH:MM": "%d.%m.%Y %H:%M",
    "DD/MM/YYYY HH:MM": "%d/%m/%Y %H:%M",
    "MM/DD/YYYY HH:MM": "%m/%d/%Y %H:%M",
}


def test_dates_to_text(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "t timestamp", (MOMENT,), (None,))
    choices = tools.date_to_text.params[1].choices
    assert set(choices) == set(WRITTEN)
    for format_ in choices:
        result = tools.date_to_text(
            rows, field="t", format=format_, new_field="text", context=context
        )
        assert read_rows(workspace, result, "text") == [
            (MOMENT.strftime(WRITTEN[format_]),),
            (None,),
        ]


def test_text_to_dates_and_back(workspace: Workspace, context: RunContext) -> None:
    for format_ in tools.text_to_date.params[1].choices:
        code = WRITTEN.get(format_) or format_.replace("DD", "%d").replace(
            "MM", "%m"
        ).replace("YYYY", "%Y")
        texts = [MOMENT.strftime(code), "31.31.2026", "2026-02-30", ""]
        rows = table(workspace, "t text", *((t,) for t in texts))
        result = tools.text_to_date(rows, field="t", format=format_, context=context)
        assert read_rows(workspace, result, "t") == [
            (MOMENT.date(),),
            (None,),
            (None,),
            (None,),
        ]


def test_truncated_dates(workspace: Workspace, context: RunContext) -> None:
    rows = table(
        workspace, "t timestamp", (datetime.datetime(2026, 8, 20, 15, 42, 31),)
    )
    wanted = {
        "minute": "2026-08-20 15:42:00",
        "hour": "2026-08-20 15:00:00",
        "day": "2026-08-20",
        "week": "2026-08-17",  # a Monday
        "month": "2026-08-01",
        "quarter": "2026-07-01",
        "year": "2026-01-01",
        "decade": "2020-01-01",
    }
    assert set(wanted) == set(tools.truncate_dates.params[1].choices)
    for to, text in wanted.items():
        result = tools.truncate_dates(rows, field="t", to=to, context=context)
        assert read_rows(workspace, result, "t::text") == [(text,)]


def test_differences_and_steps(workspace: Workspace, context: RunContext) -> None:
    start = datetime.datetime(2026, 1, 31, 6)
    end = datetime.datetime(2026, 3, 3, 18)
    rows = table(workspace, "a timestamp, b timestamp", (start, end))
    seconds = (end - start).total_seconds()
    for unit, size in {
        "seconds": 1,
        "minutes": 60,
        "hours": 3600,
        "days": 86_400,
        "weeks": 604_800,
    }.items():
        result = tools.date_difference(
            rows, start_field="a", end_field="b", unit=unit, context=context
        )
        [(value,)] = read_rows(workspace, result, "difference")
        assert float(value) == pytest.approx(seconds / size, abs=1e-6)
    wanted = {
        "seconds": start + datetime.timedelta(seconds=2),
        "minutes": start + datetime.timedelta(minutes=2),
        "hours": start + datetime.timedelta(hours=2),
        "days": start + datetime.timedelta(days=2),
        "weeks": start + datetime.timedelta(weeks=2),
        "months": datetime.datetime(2026, 3, 31, 6),
        "quarters": datetime.datetime(2026, 7, 31, 6),
        "years": datetime.datetime(2028, 1, 31, 6),
    }
    for unit, moment in wanted.items():
        result = tools.add_time_to_dates(
            rows, field="a", amount=2, unit=unit, context=context
        )
        assert read_rows(workspace, result, "a") == [(moment,)]
    # A month after the last day of January is the last one of February.
    result = tools.add_time_to_dates(rows, field="a", unit="months", context=context)
    assert read_rows(workspace, result, "a") == [(datetime.datetime(2026, 2, 28, 6),)]


@pytest.mark.parametrize(
    ("step", "days", "wanted"),
    [
        ("week", ("2026-01-07", "2026-01-28"), ["2026-01-12", "2026-01-19"]),
        ("quarter", ("2025-11-30", "2026-08-01"), ["2026-01-01", "2026-04-01"]),
        ("year", ("2023-05-05", "2026-02-02"), ["2024-01-01", "2025-01-01"]),
    ],
)
def test_missing_periods(
    workspace: Workspace,
    context: RunContext,
    step: str,
    days: tuple[str, str],
    wanted: list[str],
) -> None:
    rows = table(workspace, "d date", *((d,) for d in days))
    result = tools.fill_missing_dates(rows, field="d", step=step, context=context)
    found = [r[0] for r in read_rows(workspace, result, "d::text")]
    assert found == [days[0], *wanted, days[1]]


@pytest.mark.parametrize("period", ["hour", "day", "quarter", "year"])
def test_summary_by_period(
    workspace: Workspace, context: RunContext, period: str
) -> None:
    moments = [
        datetime.datetime(2026, 1, 1, 0, 59),
        datetime.datetime(2026, 1, 1, 0, 1),
        datetime.datetime(2026, 1, 1, 23),
        datetime.datetime(2026, 3, 31, 5),
        datetime.datetime(2026, 4, 1, 5),
        datetime.datetime(2027, 4, 1, 5),
    ]
    keys = {
        "hour": lambda t: (t.date(), t.hour),
        "day": lambda t: t.date(),
        "quarter": lambda t: (t.year, (t.month - 1) // 3),
        "year": lambda t: t.year,
    }
    sums: dict[Any, int] = collections.defaultdict(int)
    for number, moment in enumerate(moments):
        sums[keys[period](moment)] += 2**number
    rows = table(
        workspace, "t timestamp, v int", *((m, 2**i) for i, m in enumerate(moments))
    )
    result = tools.summary_by_time_period(
        rows,
        date_field="t",
        period=period,
        fields="v",
        statistics="sum",
        context=context,
    )
    [name] = [c.name for c in workspace.columns(result) if "sum" in c.name]
    found = [int(r[0]) for r in read_rows(workspace, result, f'"{name}"')]
    assert found == list(sums.values())


# --- text


def test_split_text(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "t text", ("a; b;c",), (" x ",), (None,), ("",))
    options: dict[str, Any] = {"field": "t", "separator": ";", "context": context}
    result = tools.split_text_to_fields(rows, parts=3, prefix="dio", **options)
    names = [c.name for c in workspace.columns(result)][1:]
    columns = ", ".join(f'"{n}"' for n in names)
    assert len(names) == 3
    assert all(n.startswith("dio") for n in names)
    found = read_rows(workspace, result, columns)
    assert found[:3] == [("a", "b", "c"), ("x", None, None), (None, None, None)]
    result = tools.split_text_to_fields(
        rows, parts=2, prefix="dio", trim=False, **options
    )
    found = read_rows(workspace, result, columns.rsplit(", ", 1)[0])
    assert found[:2] == [("a", " b"), (" x ", None)]
    for trim, parts in ((True, ["a", "b", "c", "x"]), (False, ["a", " b", "c", " x "])):
        result = tools.split_text_to_rows(rows, trim=trim, **options)
        assert [r[0] for r in read_rows(workspace, result, "t")][:4] == parts


def test_text_in_chosen_fields_only(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "a text, b text", ("  ŽUTI   Čamac ", "  Š  "))
    result = tools.change_case(rows, fields="a", case="lower case", context=context)
    assert read_rows(workspace, result, "a, b") == [("  žuti   čamac ", "  Š  ")]
    result = tools.trim_spaces(rows, fields="a", context=context)
    assert read_rows(workspace, result, "a, b") == [("ŽUTI Čamac", "  Š  ")]
    result = tools.remove_accents(rows, fields="b", context=context)
    assert read_rows(workspace, result, "a, b") == [("  ŽUTI   Čamac ", "  S  ")]


def test_numbers_and_text(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "v float8", (1234567.891,), (-0.5,), (None,))
    for separator, sign in (("space", " "), ("apostrophe", "'"), ("comma", ",")):
        result = tools.number_to_text(
            rows,
            field="v",
            thousands_separator=separator,
            before="€ ",
            after=" kn",
            new_field="t",
            context=context,
        )
        found = [r[0] for r in read_rows(workspace, result, "t")]
        assert found[0] in (
            f"€ 1{sign}234{sign}567.89 kn",
            f"€ 1{sign}234{sign}567.89 kn".replace(" 2", "\u00a02").replace(
                " 5", "\u00a05"
            ),
        )
        assert found[1:] == ["€ -0.50 kn", None]
    rows = table(workspace, "t text", ("od 1.234,5 do -7,25 m",), ("ništa",))
    for position, value in ((2, -7.25), (3, None)):
        result = tools.extract_numbers_from_text(
            rows,
            field="t",
            decimal_separator="comma",
            position=position,
            context=context,
        )
        assert read_rows(workspace, result, "number") == [(value,), (None,)]


def test_whole_values_and_parts(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "t text", ("AB-12",), ("xAB-12x",), (None,))
    for whole, wanted in ((True, [True, False, None]), (False, [True, True, None])):
        result = tools.validate_with_pattern(
            rows,
            field="t",
            pattern="[A-Z]{2}-[0-9]+",
            whole_value=whole,
            context=context,
        )
        assert [r[0] for r in read_rows(workspace, result, "valid")] == wanted


def test_json_field_can_be_kept(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "j text", ('{"a": 1, "b": "ž"}',))
    for keep, names in ((True, ["j", "a", "b"]), (False, ["a", "b"])):
        result = tools.expand_json_field(
            rows, field="j", keep_field=keep, context=context
        )
        assert [c.name for c in workspace.columns(result)] == names
        assert read_rows(workspace, result, "a::text, b::text") == [("1", "ž")]


# --- joins


class TestJoins:
    @pytest.fixture
    def rows(self, workspace: Workspace) -> Table:
        return table(workspace, "k text, n int", ("Ana", 1), ("BRANA", 2), ("ž", 3))

    @pytest.fixture
    def other(self, workspace: Workspace) -> Table:
        return table(
            workspace,
            "k text, n int, m int",
            *(("ANA", 10, 100), ("ana", 20, 200), ("brana", 30, 300), ("q", 40, 400)),
            name="druga",
        )

    def test_letters_do_not_matter(
        self, workspace: Workspace, context: RunContext, rows: Table, other: Table
    ) -> None:
        keys: dict[str, Any] = {"field": "k", "other_field": "k", "context": context}
        for ignore, kept, lost in ((True, [1, 2], [3]), (False, [], [1, 2, 3])):
            for tool, wanted in (
                (tools.keep_matching_rows, kept),
                (tools.find_unmatched_rows, lost),
            ):
                result = tool(rows, other, ignore_case=ignore, **keys)
                assert [r[0] for r in read_rows(workspace, result, "n")] == wanted
        result = tools.flatten_relationship(
            rows, other, ignore_case=True, fields_to_add="m", prefix="x_", **keys
        )
        found = read_rows(workspace, result, "n, x_m")
        assert found == [(1, 100), (1, 200), (2, 300), (3, None)]
        result = tools.full_join(rows, other, ignore_case=True, prefix="x_", **keys)
        assert sorted(
            read_rows(workspace, result, "n, x_n, x_m"), key=lambda r: r[0] or 9
        ) == [
            *((1, 10, 100), (1, 20, 200), (2, 30, 300), (3, None, None)),
            (None, 40, 400),
        ]
        result = tools.lookup_values(
            rows,
            other,
            field="k",
            code_field="k",
            name_field="m",
            ignore_case=True,
            unknown_codes="leave empty",
            new_field="v",
            context=context,
        )
        found = [r[0] for r in read_rows(workspace, result, "v::text")]
        assert found[1:] == ["300", None]
        for ignore, kind in ((True, "One to many"), (False, "One to one")):
            report = tools.check_relationship(rows, other, ignore_case=ignore, **keys)
            assert report.values["Relationship"] == kind

    def test_several_fields(
        self, workspace: Workspace, context: RunContext, other: Table
    ) -> None:
        rows = table(workspace, "k text, n int", ("ana", 10), ("ANA", 20), ("ANA", 10))
        for ignore, wanted in (
            (False, [None, None, 100]),
            (True, [100, 200, 100]),
        ):
            result = tools.join_by_several_fields(
                rows,
                other,
                fields="k, n",
                fields_to_add="m",
                prefix="x_",
                ignore_case=ignore,
                context=context,
            )
            assert [r[0] for r in read_rows(workspace, result, "x_m")] == wanted
        result = tools.join_by_several_fields(
            rows, other, fields="k", several_matches="all matches", context=context
        )
        assert len(read_rows(workspace, result, "fid")) == 3

    def test_ranges_and_times(self, workspace: Workspace, context: RunContext) -> None:
        rows = table(workspace, "v int, d date", (5, "2026-01-05"), (9, "2026-02-01"))
        other = table(
            workspace,
            "a int, b int, d date, c text",
            (0, 5, "2026-01-01", "low"),
            (5, 9, "2026-01-08", "high"),
        )
        result = tools.join_by_value_range(
            rows,
            other,
            field="v",
            from_field="a",
            to_field="b",
            fields_to_add="c",
            prefix="x_",
            context=context,
        )
        assert read_rows(workspace, result, "x_c") == [("high",), (None,)]
        assert [c.name for c in workspace.columns(result)] == ["v", "d", "x_c"]
        result = tools.join_by_nearest_time(
            rows,
            other,
            date_field="d",
            other_date_field="d",
            fields_to_add="c",
            prefix="x_",
            context=context,
        )
        assert read_rows(workspace, result, "x_c") == [("high",), ("high",)]


# --- tables


def test_compare_chosen_fields(workspace: Workspace, context: RunContext) -> None:
    old = table(workspace, "id int, a int, b int", (1, 1, 1), (2, 2, 2))
    new = table(workspace, "id int, a int, b int", (1, 9, 1), (2, 2, 9))
    result = tools.compare_tables(old, new, key_field="id", fields="b", context=context)
    assert read_rows(workspace, result, "id, change, changed_fields") == [
        (2, "changed", "b")
    ]


@pytest.mark.parametrize(
    ("unit", "step", "wanted"),
    [
        ("minutes", 720, ["2024-02-29 00:00:00", "2024-02-29 12:00:00"]),
        ("hours", 12, ["2024-02-29 00:00:00", "2024-02-29 12:00:00"]),
        ("weeks", 2, ["2024-02-29", "2024-03-14"]),
        ("years", 1, ["2024-02-29", "2025-02-28", "2026-02-28"]),
    ],
)
def test_date_series(
    workspace: Workspace, context: RunContext, unit: str, step: int, wanted: list[str]
) -> None:
    end = {"minutes": "2024-02-29 23:00", "hours": "2024-02-29 23:00"}
    result = tools.date_series(
        start="2024-02-29",
        end=end.get(unit, "2024-03-20" if unit == "weeks" else "2026-12-31"),
        step=step,
        unit=unit,
        calendar_fields=False,
        context=context,
    )
    assert [r[0] for r in read_rows(workspace, result, "date::text")] == wanted


def test_separator_of_a_path(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "id int, up int", (1, None), (2, 1), (3, 2), (4, 5), (5, 4))
    result = tools.parent_and_child_tree(
        rows, id_field="id", parent_field="up", separator=" > ", context=context
    )
    assert read_rows(workspace, result, "level, path") == [
        *((1, "1"), (2, "1 > 2"), (3, "1 > 2 > 3")),
        *((None, None), (None, None)),
    ]


def test_missing_numbers_from_the_start(
    workspace: Workspace, context: RunContext
) -> None:
    rows = table(workspace, "n int", (3,), (5,), (None,), (5,))
    result = tools.find_missing_numbers(
        rows, field="n", first=1, last=7, context=context
    )
    [name] = [c.name for c in workspace.columns(result)]
    found = [r[0] for r in read_rows(workspace, result, f'"{name}"')]
    assert found == [1, 2, 4, 6, 7]
    with pytest.raises(ToolError):
        tools.find_missing_numbers(rows, field="n", first=9, last=1, context=context)


def test_prefix_of_date_parts(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "t timestamp", (MOMENT,))
    result = tools.extract_date_parts(
        rows, field="t", parts="year, week, hour", prefix="p", context=context
    )
    names = [c.name for c in workspace.columns(result)][1:]
    assert names == ["p_year", "p_week", "p_hour"]
    assert [int(v) for v in read_rows(workspace, result, ", ".join(names))[0]] == [
        *(2026, MOMENT.isocalendar().week, 7)
    ]


# --- charts over time

PERIODS: dict[str, tuple[str, datetime.timedelta | None]] = {
    # Start of the period of 14:35 on Wednesday, 18 March 2026, and its length.
    "minute": ("2026-03-18 14:35:00", datetime.timedelta(minutes=1)),
    "hour": ("2026-03-18 14:00:00", datetime.timedelta(hours=1)),
    "day": ("2026-03-18", datetime.timedelta(days=1)),
    "week": ("2026-03-16", datetime.timedelta(days=7)),
    "month": ("2026-03-01", None),
    "quarter": ("2026-01-01", None),
    "year": ("2026-01-01", None),
}


@pytest.mark.parametrize("period", list(PERIODS))
def test_periods_of_a_chart(
    workspace: Workspace, context: RunContext, period: str
) -> None:
    """Three values in two periods, with an empty one between them if it is short."""
    start, length = PERIODS[period]
    first = datetime.datetime.fromisoformat("2026-03-18 14:35:20")
    later = first + 2 * length if length else first.replace(year=2028)
    rows = table(
        workspace,
        "d timestamp, v float8",
        (first, 3),
        (first, 7),
        (later, 5),
        (None, 1),
    )
    options: dict[str, Any] = {
        "date_field": "d",
        "period": period,
        "value_field": "v",
        "context": context,
    }
    report = tools.time_series_chart(rows, statistic="sum", **options)
    [chart] = report.charts
    [values] = chart.series.values()
    assert chart.x[0].replace("T", " ") == start
    count = {"month": 25, "quarter": 9, "year": 3}.get(period, 3)
    assert len(chart.x) == len(set(chart.x)) == count == report.values["Periods"]
    assert (values[0], values[-1]) == (10, 5)
    assert set(values[1:-1]) == {None}


@pytest.mark.parametrize("statistic", list(STATISTICS))
def test_statistics_over_time(
    workspace: Workspace, context: RunContext, statistic: str
) -> None:
    months = {"a": "2026-01-05", "b": "2026-02-05", "c": "2026-03-05"}
    data = [(months[g], v) for g, v in VALUES]
    report = tools.time_series_chart(
        table(workspace, "d date, v numeric", *data),
        date_field="d",
        statistic=statistic,
        value_field="v",
        context=context,
    )
    [values] = report.charts[0].series.values()
    assert values == [close(expected(statistic, group)) for group in "abc"]


# --- types of new fields

STORED: dict[str, tuple[str, str, Any]] = {
    # Type in the database, and an expression with its value.
    "text": ("text", "'a' || g", "ax"),
    "integer": ("bigint", "v * 3 + 0.2", 5),
    "decimal": ("double precision", "v * 3", 4.5),
    "boolean": ("boolean", "v > 1", True),
    "date": ("date", "d", datetime.date(2026, 2, 3)),
    "datetime": ("timestamp without time zone", "d", datetime.datetime(2026, 2, 3)),
}


def test_types_of_new_fields(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "g text, v float8, d date", ("x", 1.5, "2026-02-03"))
    choices = tools.field_calculator.params[2].choices
    assert set(choices) == set(STORED)
    for type_, (kind, expression, value) in STORED.items():
        empty = tools.add_field(rows, new_field="n", type=type_, context=context)
        assert read_rows(workspace, empty, "n, pg_typeof(n)::text") == [(None, kind)]
        result = tools.field_calculator(
            rows, field_name="n", expression=expression, type=type_, context=context
        )
        assert read_rows(workspace, result, "n, pg_typeof(n)::text") == [(value, kind)]


def test_fill_with_the_lowest(workspace: Workspace, context: RunContext) -> None:
    rows = table(workspace, "v float8", (3,), (None,), (-2,))
    for way, value in (("minimum", -2), ("maximum", 3)):
        result = tools.fill_empty_values(
            rows, field="v", fill_with=way, context=context
        )
        assert read_rows(workspace, result, "v") == [(3,), (value,), (-2,)]
