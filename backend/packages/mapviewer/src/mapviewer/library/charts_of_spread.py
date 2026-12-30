"""Import, export and web: charts of how values, directions and bands are spread."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Report, ReportChart, ReportTable, Table
from mapviewer.errors import ToolError
from mapviewer.library._fields import (
    REPORT,
    ROWS,
    SEED,
    Rows,
    plain,
    random_seed,
)
from mapviewer.library._raster import open_raster
from mapviewer.library.charts import MAX_POINTS, STATISTIC, _number, _title, _value
from mapviewer.tools import Param, Port, tools

_MOST_BOXES = 100


@tools.tool(
    "box_plot",
    "Box plot",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param("field", "field", help="Field with numbers"),
        Param(
            "category_field",
            "field",
            None,
            help="One box for each value of this field; one for all rows if empty",
        ),
        Param(
            "whiskers",
            "number",
            1.5,
            minimum=0,
            maximum=100,
            help="Values that are further from the box than this many times its height"
            " count as outliers",
        ),
    ],
)
def box_plot(
    context: RunContext,
    rows: Table,
    field: str,
    category_field: str | None,
    whiskers: float,
) -> Report:
    """Compare the spread of a field between categories.

    The middle half of the values lies in the box, between the first and the third
    quartile, with the median inside. The whiskers go to the lowest and highest values
    that are not outliers. The chart has a line for each of these five numbers, and the
    table shows them with the number of outliers.

    A category can have at most 100 different values. Empty values are left out.
    """
    t = Rows(context, rows)
    x = t.double(field)
    key = t.sortable(category_field) if category_field else sql.SQL("NULL::text")
    found = t.query(
        sql.SQL(
            "WITH v AS (SELECT {key} AS k, {x} AS v FROM {rows} AS t),"
            " q AS (SELECT k, count(*) AS n, avg(v) AS mean, percentile_cont("
            "ARRAY[0.25, 0.5, 0.75]) WITHIN GROUP (ORDER BY v) AS p FROM v"
            " WHERE v IS NOT NULL GROUP BY k),"
            " b AS (SELECT *, p[1] - {w} * (p[3] - p[1]) AS low,"
            " p[3] + {w} * (p[3] - p[1]) AS high FROM q)"
            " SELECT b.k, b.n, min(v.v) FILTER (WHERE v.v >= b.low), b.p[1], b.p[2],"
            " b.p[3], max(v.v) FILTER (WHERE v.v <= b.high), b.mean,"
            " count(*) FILTER (WHERE v.v < b.low OR v.v > b.high),"
            " min(v.v), max(v.v)"
            " FROM b JOIN v ON v.k IS NOT DISTINCT FROM b.k WHERE v.v IS NOT NULL"
            " GROUP BY b.k, b.n, b.p, b.mean ORDER BY b.k NULLS LAST LIMIT {most}"
        ).format(
            key=key,
            x=x,
            rows=t.source,
            w=t.values(whiskers, "double precision"),
            most=sql.Literal(_MOST_BOXES + 1),
        )
    )
    if not found:
        raise ToolError(f'"{field}" has no values')
    if len(found) > _MOST_BOXES:
        raise ToolError(
            f'"{category_field}" has more than {_MOST_BOXES} different values'
        )
    names = [field if category_field is None else _name(row[0]) for row in found]
    lines = ("Upper whisker", "Third quartile", "Median", "First quartile")
    lines += ("Lower whisker",)
    places = (6, 5, 4, 3, 2)
    return Report(
        values={
            "Categories": len(found),
            "Values": sum(row[1] for row in found),
            "Outliers": sum(row[8] for row in found),
        },
        tables=[
            ReportTable(
                f"Spread of {field}",
                [
                    *("Category", "Values", "Lower whisker", "First quartile"),
                    *("Median", "Third quartile", "Upper whisker", "Mean", "Outliers"),
                    *("Lowest", "Highest"),
                ],
                [
                    [name, *map(plain, row[1:])]
                    for name, row in zip(names, found, strict=True)
                ],
            )
        ],
        charts=[
            ReportChart(
                f"Spread of {field}"
                + (f" by {category_field}" if category_field else ""),
                "line",
                names,
                {
                    line: [plain(row[place]) for row in found]
                    for line, place in zip(lines, places, strict=True)
                },
            )
        ],
    )


def _name(value: Any) -> str:
    return "(empty)" if value is None else str(plain(value))


_POINTS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE")
_POINTS += ("S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")


@tools.tool(
    "polar_plot",
    "Polar plot",
    inputs=[ROWS],
    outputs=[REPORT],
    params=[
        Param(
            "direction_field",
            "field",
            help="Field with directions in degrees, clockwise from north",
        ),
        Param(
            "sectors",
            "choice",
            "16",
            choices=("4", "8", "12", "16", "36"),
            help="Number of directions; the first one is centred on north",
        ),
        STATISTIC,
        Param(
            "value_field",
            "field",
            None,
            help="Field to calculate the statistic of, such as the speed of the wind;"
            " rows are counted if empty",
        ),
    ],
)
def polar_plot(
    context: RunContext,
    rows: Table,
    direction_field: str,
    sectors: str,
    statistic: str,
    value_field: str | None,
) -> Report:
    """Show how often a direction occurs, or a value for each direction.

    For wind, slopes, streets or the paths of animals. The chart has a bar for each
    direction, from north over east back to north. Directions such as -90 and 450 count
    as 270 and 90.

    - The mean direction takes into account that 359 and 1 are neighbours.
    - The strength is 1 if all directions are the same, and near 0 if they are spread
      all around or opposite to each other.
    - A small p-value means that the directions are not spread evenly (Rayleigh test).
    """
    t = Rows(context, rows)
    angle = sql.SQL("({})::numeric").format(t.number(direction_field))
    count = int(sectors)
    sector = sql.SQL(
        "(floor(((({a} %% 360) + 360) %% 360) * {n} / 360 + 0.5)::integer %% {n})"
    ).format(a=angle, n=sql.Literal(count))
    value = _value(t, statistic, value_field)
    found = {
        row[0]: row[1:]
        for row in t.query(
            sql.SQL(
                "SELECT {}, count(*), {} FROM {} AS t WHERE {} IS NOT NULL GROUP BY 1"
            ).format(sector, value, t.source, angle)
        )
    }
    if not found:
        raise ToolError(f'"{direction_field}" has no values')
    [(n, x, y)] = t.query(
        sql.SQL(
            "SELECT count(d), avg(sin(radians(d))), avg(cos(radians(d))) FROM"
            " (SELECT ({} %% 360)::double precision AS d FROM {} AS t) AS s"
        ).format(angle, t.source)
    )
    strength = min(1.0, math.hypot(x, y))
    width = 360 / count
    step = 16 // count if count in (4, 8, 16) else 0
    names = [
        _POINTS[i * step] if step else f"{i * width:g}\u00b0" for i in range(count)
    ]
    empty = 0.0 if statistic in ("count", "distinct") else None
    values = [_number(found[i][1]) if i in found else empty for i in range(count)]
    title = _title(statistic, value_field)
    return Report(
        values={
            "Values": n,
            "Mean direction (degrees)": math.degrees(math.atan2(x, y)) % 360
            if strength > 1e-9
            else None,
            "Strength (0 to 1)": strength,
            "P-value": _rayleigh(n, strength),
        },
        tables=[
            ReportTable(
                title,
                ["Direction", "From (degrees)", "To (degrees)", "Rows", title],
                [
                    [
                        name,
                        (i - 0.5) * width % 360,
                        (i + 0.5) * width,
                        found[i][0] if i in found else 0,
                        values[i],
                    ]
                    for i, name in enumerate(names)
                ],
            )
        ],
        charts=[
            ReportChart(
                f"{title} by direction of {direction_field}",
                "bar",
                names,
                {title: values},
            )
        ],
    )


def _rayleigh(n: int, strength: float) -> float:
    """Return the probability of this strength if all directions are as likely.

    The approximation is that of Zar, Biostatistical Analysis.
    """
    whole = n * strength
    return min(1.0, math.exp(math.sqrt(1 + 4 * n + 4 * (n * n - whole**2)) - 1 - 2 * n))


@tools.tool(
    "raster_band_scatter_plot",
    "Raster band scatter plot",
    inputs=[Port("raster", "raster", help="Raster with at least two bands")],
    outputs=[REPORT],
    params=[
        Param("x_band", "integer", 1, minimum=1, help="Band for the horizontal axis"),
        Param("y_band", "integer", 2, minimum=1, help="Band for the vertical axis"),
        SEED,
    ],
)
def raster_band_scatter_plot(
    context: RunContext, raster: Raster, x_band: int, y_band: int, seed: int | None
) -> Report:
    """Draw the values of two bands against each other.

    Kinds of ground cover form clouds of points: water, bare soil and plants lie at
    different places in a chart of red and near infrared. If the points form a line, the
    two bands say nearly the same.

    At most 2,000 random cells are drawn, but the correlation and the line use all
    cells. Cells without data in one of the bands are left out.
    """
    if x_band == y_band:
        raise ToolError("Choose two different bands")
    generator = np.random.default_rng(random_seed(context, seed) % 2**64)
    count = 0
    mean = np.zeros(2)
    square = np.zeros((2, 2))
    kept, ranks = np.empty((0, 2)), np.empty(0)
    with open_raster(raster) as reader:
        for band in (x_band, y_band):
            reader.check_band(band)
        blocks = list(reader.blocks())
        for number, window in enumerate(blocks):
            context.check_cancelled()
            context.progress(number / len(blocks))
            cells = np.column_stack(
                [
                    np.asarray(reader.read(b, window), "float64").ravel()
                    for b in (x_band, y_band)
                ]
            )
            cells = cells[np.isfinite(cells).all(axis=1)]
            if not len(cells):
                continue
            # The mean and the squares of all blocks together (Chan et al.).
            own = cells.mean(axis=0)
            rest = cells - own
            shift = own - mean
            total = count + len(cells)
            square += rest.T @ rest
            square += np.outer(shift, shift) * count * len(cells) / total
            mean += shift * len(cells) / total
            count = total
            # The cells with the lowest random numbers are a fair sample.
            lots = generator.random(len(cells))
            kept = np.concatenate([kept, cells])
            ranks = np.concatenate([ranks, lots])
            if len(ranks) > MAX_POINTS:
                chosen = np.argpartition(ranks, MAX_POINTS)[:MAX_POINTS]
                kept, ranks = kept[chosen], ranks[chosen]
    if not count:
        raise ToolError("There are no cells with data in both bands")
    slope = intercept = correlation = None
    if square[0, 0] > 0:
        slope = float(square[0, 1] / square[0, 0])
        intercept = float(mean[1] - slope * mean[0])
        if square[1, 1] > 0:
            correlation = float(
                square[0, 1] / math.sqrt(square[0, 0]) / math.sqrt(square[1, 1])
            )
            correlation = min(1.0, max(-1.0, correlation))
    if count > MAX_POINTS:
        context.log(f"{MAX_POINTS} of {count} cells are drawn")
    points = kept[np.lexsort((kept[:, 1], kept[:, 0]))]
    series: dict[str, list[float | None]] = {f"Band {y_band}": points[:, 1].tolist()}
    if slope is not None and intercept is not None:
        series["Trend line"] = (slope * points[:, 0] + intercept).tolist()
    return Report(
        values={
            "Cells": count,
            "Correlation": correlation,
            "Slope": slope,
            "Intercept": intercept,
        },
        charts=[
            ReportChart(
                f"Band {y_band} by band {x_band}",
                "scatter",
                points[:, 0].tolist(),
                series,
            )
        ],
    )
