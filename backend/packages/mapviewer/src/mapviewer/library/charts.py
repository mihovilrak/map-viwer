"""Import, export and web: charts and reports."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportChart, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    RANDOM,
    REPORT,
    ROWS,
    SEED,
    STATISTICS,
    Rows,
    is_empty,
    plain,
    random_seed,
)
from mapviewer.library.attribute_dates import (
    STEP_INTERVALS,
    TRUNCATE,
    check_period_count,
    truncated,
)
from mapviewer.library.table_summaries import (
    BIN_WIDTH,
    check_width,
    histogram_counts,
)
from mapviewer.tools import Param, Port, tools

STATISTIC = Param(
    "statistic", "choice", "count", choices=STATISTICS, help="What to calculate"
)
_NUMERIC_ONLY = "The statistic must be a number; choose another one or another field"


def _value(t: Rows, statistic: str, field: str | None) -> sql.Composable:
    """Return the statistic to draw; without a field, rows are counted."""
    if field is None:
        if statistic != "count":
            raise ToolError(f"Choose a value field to calculate the {statistic}")
        return sql.SQL("count(*)")
    return t.aggregate(field, statistic)


def _number(value: Any) -> float | None:
    """Return a value to draw."""
    value = plain(value)
    if value is None:
        return None
    if isinstance(value, str):
        raise ToolError(_NUMERIC_ONLY)
    return float(value)


def _title(statistic: str, value_field: str | None) -> str:
    if value_field is None:
        return "Number of rows"
    return f"{statistic.capitalize()} of {value_field}"


@tools.tool(
    "bar_chart",
    "Bar chart",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param("category_field", "field", help="One bar for each value"),
        STATISTIC,
        Param(
            "value_field",
            "field",
            None,
            help="Field to calculate the statistic of; rows are counted if empty",
        ),
        Param(
            "sort_by",
            "choice",
            "value",
            choices=("value", "category"),
            help="Order of the bars",
        ),
        Param(
            "maximum_bars",
            "integer",
            30,
            minimum=1,
            maximum=500,
            help="Most bars to draw",
        ),
    ],
)
def bar_chart(
    context: RunContext,
    rows: Table,
    category_field: str,
    statistic: str,
    value_field: str | None,
    sort_by: str,
    maximum_bars: int,
) -> Report:
    """Draw a bar for each category: a count of rows, a sum, a mean and so on.

    Sorted by value, the highest bars come first. If there are more categories
    than bars, the last ones are left out and the log says how many.
    """
    t = Rows(context, rows)
    value = _value(t, statistic, value_field)
    key = t.sortable(category_field)
    order = sql.SQL("2 DESC NULLS LAST, 1" if sort_by == "value" else "1")
    found = t.query(
        sql.SQL(
            "SELECT {}, {}, count(*) OVER () FROM {} AS t"
            " GROUP BY 1 ORDER BY {} LIMIT {}"
        ).format(key, value, t.source, order, sql.Literal(maximum_bars))
    )
    if not found:
        raise ToolError("The table has no rows")
    total = found[0][2]
    if total > len(found):
        context.log(
            f"{total - len(found)} of {total} categories are not shown", "warning"
        )
    labels = ["(empty)" if name is None else str(plain(name)) for name, _, _ in found]
    values = [_number(v) for _, v, _ in found]
    title = _title(statistic, value_field)
    return Report(
        values={"Categories": total},
        tables=[
            ReportTable(
                title,
                [category_field, title],
                [list(row) for row in zip(labels, values, strict=True)],
            )
        ],
        charts=[
            ReportChart(f"{title} by {category_field}", "bar", labels, {title: values})
        ],
    )


@tools.tool(
    "histogram",
    "Histogram",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param("field", "field", help="Field with numbers"),
        Param("bins", "integer", 20, minimum=1, maximum=500, help="Number of bars"),
        BIN_WIDTH,
    ],
)
def histogram(
    context: RunContext, rows: Table, field: str, bins: int, bin_width: float | None
) -> Report:
    """Show how the numbers in a field are distributed.

    Each bar is the number of values in a range. A value on a limit is in the
    higher range. Empty values are not counted.
    """
    check_width(bin_width)
    t = Rows(context, rows)
    x = t.double(field)
    edges, counts = histogram_counts(t, x, bins, bin_width)
    [(n, mean, median, deviation)] = t.query(
        sql.SQL(
            "SELECT count({v}), avg({v}), percentile_cont(0.5) WITHIN GROUP"
            " (ORDER BY {v}), stddev_samp({v}) FROM {rows} AS t"
        ).format(v=x, rows=t.source)
    )
    labels = [f"{a:.6g} - {b:.6g}" for a, b in itertools.pairwise(edges)]
    return Report(
        values={
            "Values": n,
            "Mean": mean,
            "Median": median,
            "Standard deviation": deviation,
        },
        charts=[
            ReportChart(
                f"Distribution of {field}",
                "bar",
                labels,
                {"Number of values": [float(c) for c in counts]},
            )
        ],
    )


MAX_POINTS = 2000


@tools.tool(
    "scatter_plot",
    "Scatter plot",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param("x_field", "field", help="Field for the horizontal axis"),
        Param("y_field", "field", help="Field for the vertical axis"),
        Param("trend_line", "boolean", True, help="Draw the best straight line"),
        SEED,
    ],
)
def scatter_plot(
    context: RunContext,
    rows: Table,
    x_field: str,
    y_field: str,
    trend_line: bool,
    seed: int | None,
) -> Report:
    """Draw two number fields against each other, with a trend line.

    At most 2,000 points are drawn; of larger tables these are random rows. The
    trend line and the numbers always use all rows. Rows without both values are
    left out.
    """
    t = Rows(context, rows)
    x, y = t.double(x_field), t.double(y_field)
    both = sql.SQL("({} IS NOT NULL AND {} IS NOT NULL)").format(x, y)
    [(n, slope, intercept, r)] = t.query(
        sql.SQL(
            "SELECT regr_count({y}, {x}), regr_slope({y}, {x}),"
            " regr_intercept({y}, {x}), corr({y}, {x}) FROM {rows} AS t"
        ).format(x=x, y=y, rows=t.source)
    )
    if not n:
        raise ToolError("There are no rows with both values")
    order = sql.SQL("t.fid")
    if n > MAX_POINTS:
        context.log(f"{MAX_POINTS} of {n} points are drawn")
        order = sql.SQL(RANDOM).format(t.values(f"points {random_seed(context, seed)}"))
    found = t.query(
        sql.SQL(
            "SELECT {}, {} FROM {} AS t WHERE {} ORDER BY {}, t.fid LIMIT {}"
        ).format(x, y, t.source, both, order, sql.Literal(MAX_POINTS))
    )
    points = np.array(sorted(found), dtype=float)
    series: dict[str, list[float | None]] = {y_field: points[:, 1].tolist()}
    if trend_line and slope is not None:
        name = "Trend line" if y_field != "Trend line" else "Trend line (fitted)"
        series[name] = (slope * points[:, 0] + intercept).tolist()
    return Report(
        values={
            "Rows used": n,
            "Slope": plain(slope),
            "Intercept": plain(intercept),
            "R squared": plain(r * r) if r is not None else None,
        },
        charts=[
            ReportChart(
                f"{y_field} by {x_field}", "scatter", points[:, 0].tolist(), series
            )
        ],
    )


MAX_PERIODS = 5000
MAX_SERIES = 12


@tools.tool(
    "time_series_chart",
    "Time series chart",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param("date_field", "field", help="Field with dates"),
        Param(
            "period",
            "choice",
            "month",
            choices=("minute", "hour", "day", "week", "month", "quarter", "year"),
            help="Length of each period",
        ),
        STATISTIC,
        Param(
            "value_field",
            "field",
            None,
            help="Field to calculate the statistic of; rows are counted if empty",
        ),
        Param("group_field", "field", None, help="One line for each value; at most 12"),
    ],
)
def time_series_chart(
    context: RunContext,
    rows: Table,
    date_field: str,
    period: str,
    statistic: str,
    value_field: str | None,
    group_field: str | None,
) -> Report:
    """Draw a count, sum, mean or other statistic for each period of time.

    Periods without rows are 0 for a count and a gap for other statistics. Weeks
    start on Monday. Rows without a date are left out.
    """
    t = Rows(context, rows)
    date = t.date(date_field)
    value = _value(t, statistic, value_field)
    check_period_count(t, date, period, MAX_PERIODS)
    group = t.text(group_field) if group_field else sql.SQL("''::text")
    found = t.query(
        sql.SQL(
            "SELECT {}, {}, {} FROM {} AS t WHERE {} IS NOT NULL GROUP BY 1, 2"
        ).format(truncated(date, period), group, value, t.source, date)
    )
    if not found:
        raise ToolError("There are no rows with a date")
    groups = sorted({row[1] for row in found}, key=lambda g: (g is None, g or ""))
    if len(groups) > MAX_SERIES:
        raise ToolError(
            f'"{group_field}" has {len(groups)} different values; at most'
            f" {MAX_SERIES} lines can be drawn"
        )
    first, last = (f(row[0] for row in found) for f in (min, max))
    periods = [
        row[0]
        for row in t.query(
            sql.SQL(
                "SELECT date_trunc({u}, d)::{kind} FROM generate_series("
                "{a}, {b}, {step}) AS s(d)"
            ).format(
                u=sql.Literal(TRUNCATE[period]),
                kind=sql.SQL("timestamp" if period in ("minute", "hour") else "date"),
                a=t.values(first, "timestamp"),
                b=t.values(last, "timestamp"),
                step=sql.SQL(STEP_INTERVALS[period]),
            )
        )
    ]
    empty = 0.0 if statistic in ("count", "distinct") else None
    title = _title(statistic, value_field)
    cells = {(row[0], row[1]): _number(row[2]) for row in found}
    names = {
        g: title if group_field is None else ("(empty)" if g is None else g)
        for g in groups
    }
    series = {names[g]: [cells.get((p, g), empty) for p in periods] for g in groups}
    return Report(
        values={"First": plain(first), "Last": plain(last), "Periods": len(periods)},
        charts=[
            ReportChart(
                f"{title} per {period}", "line", [plain(p) for p in periods], series
            )
        ],
    )


@tools.tool(
    "layer_report",
    "Layer report",
    inputs=[Port("layer", "vector", help="Layer to describe")],
    outputs=[REPORT],
)
def layer_report(context: RunContext, layer: Vector) -> Report:
    """Describe a layer: features, geometry types, extent, projection and fields.

    The extent is in the units of the layer's own coordinate system. Invalid
    geometries, such as polygons that cross themselves, are counted.
    """
    t = Rows(context, layer)
    [(total, points, invalid, west, south, east, north)] = t.query(
        sql.SQL(
            "SELECT count(*), sum(ST_NPoints(t.geom)),"
            " count(*) FILTER (WHERE NOT ST_IsValid(t.geom)),"
            " ST_XMin(ST_Extent(t.geom)), ST_YMin(ST_Extent(t.geom)),"
            " ST_XMax(ST_Extent(t.geom)), ST_YMax(ST_Extent(t.geom))"
            " FROM {} AS t"
        ).format(t.source)
    )
    context.progress(0.4)
    kinds = t.query(
        sql.SQL(
            "SELECT GeometryType(t.geom), count(*) FROM {} AS t"
            " WHERE t.geom IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1"
        ).format(t.source)
    )
    crs = t.query(
        sql.SQL(
            'SELECT substring(srtext FROM \'"([^"]+)"\') FROM spatial_ref_sys'
            " WHERE srid = {}"
        ).format(sql.Literal(layer.srid))
    )
    fields = []
    for i, column in enumerate(t.columns):
        ref = t.ref(column.name)
        [(empty, different)] = t.query(
            sql.SQL(
                "SELECT count(*) FILTER (WHERE {}), count(DISTINCT {}) FROM {} AS t"
            ).format(is_empty(column, ref), t.sortable(column.name), t.source)
        )
        fields.append([column.name, column.type, empty, different])
        context.progress(0.4 + 0.6 * (i + 1) / len(t.columns))
    return Report(
        values={
            "Name": layer.name,
            "Features": total,
            "Geometry type": layer.geom_type,
            "Points in the geometries": int(points or 0),
            "Invalid geometries": invalid,
            "Coordinate system": f"EPSG:{layer.srid}"
            + (f" ({crs[0][0]})" if crs and crs[0][0] else ""),
            "Extent (min x, min y, max x, max y)": None
            if west is None
            else ", ".join(f"{v:.10g}" for v in (west, south, east, north)),
            "Fields": len(t.columns),
        },
        tables=[
            ReportTable(
                "Geometry types", ["Type", "Features"], [list(row) for row in kinds]
            ),
            ReportTable(
                "Fields", ["Field", "Type", "Empty", "Different values"], fields
            ),
        ],
    )
