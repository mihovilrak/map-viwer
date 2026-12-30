"""Integration: charts and reports."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any, cast

import pytest
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def make_table(ws: Workspace, query: str, name: str = "table") -> Table:
    """Create a plain table from a query."""
    return ws.create_table(sql.SQL(cast(Any, query.replace("%", "%%"))), name=name)


def messages(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


SALES = """
    SELECT shop, item, n, w, d::date AS d FROM (VALUES
        ('a', 'x', 1, 1.0, '2026-01-05'), ('a', 'x', 3, 3.0, '2026-01-20'),
        ('a', 'y', NULL, 5.0, '2026-03-01'), ('b', 'x', 10, NULL, '2026-01-31'),
        (NULL, 'z', 6, 0.0, NULL)
    ) AS s(shop, item, n, w, d)
"""


def test_bar_chart(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, SALES)
    report = tools.bar_chart(table, category_field="shop", context=context)
    [chart] = report.charts
    assert (chart.kind, chart.x) == ("bar", ["a", "b", "(empty)"])
    assert chart.series == {"Number of rows": [3, 1, 1]}
    report = tools.bar_chart(
        table,
        category_field="item",
        statistic="sum",
        value_field="n",
        maximum_bars=2,
        context=context,
    )
    assert report.charts[0].x == ["x", "z"]
    assert report.charts[0].series == {"Sum of n": [14, 6]}
    assert "1 of 3 categories" in messages(context)
    with pytest.raises(ToolError, match="must be a number"):
        tools.bar_chart(
            table,
            category_field="shop",
            statistic="first",
            value_field="item",
            context=context,
        )


def test_histogram(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, SALES)
    report = tools.histogram(table, field="n", bins=3, context=context)
    assert report.charts[0].x == ["1 - 4", "4 - 7", "7 - 10"]
    assert report.charts[0].series == {"Number of values": [2, 1, 1]}
    assert report.values["Median"] == 4.5


def test_scatter_plot(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT i AS x, 2 * i + 1 AS y FROM generate_series(1, 3000) AS s(i)"
        " UNION ALL SELECT NULL, 1",
    )
    report = tools.scatter_plot(
        table, x_field="x", y_field="y", seed=1, context=context
    )
    [chart] = report.charts
    assert report.values["Rows used"] == 3000
    assert report.values["Slope"] == pytest.approx(2)
    assert report.values["R squared"] == pytest.approx(1)
    assert len(chart.x) == 2000
    assert chart.series["Trend line"] == pytest.approx([2 * x + 1 for x in chart.x])
    assert chart.series["y"] == [2 * x + 1 for x in chart.x]


def test_time_series_chart(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, SALES)
    report = tools.time_series_chart(table, date_field="d", context=context)
    [chart] = report.charts
    assert (chart.kind, chart.x) == ("line", ["2026-01-01", "2026-02-01", "2026-03-01"])
    assert chart.series == {"Number of rows": [3, 0, 1]}
    report = tools.time_series_chart(
        table,
        date_field="d",
        statistic="mean",
        value_field="n",
        group_field="shop",
        context=context,
    )
    assert report.charts[0].series == {"a": [2, None, None], "b": [10, None, None]}


def test_layer_report(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 2)", "POINT(5 9)")
    report = tools.layer_report(layer, context=context)
    assert report.values["Features"] == 2
    assert report.values["Points in the geometries"] == 2
    assert report.values["Invalid geometries"] == 0
    assert report.values["Coordinate system"].startswith("EPSG:3765 (HTRS96")
    assert report.values["Extent (min x, min y, max x, max y)"] == "1, 2, 5, 9"
    assert report.tables[0].rows == [["MULTIPOINT", 2]]
    assert report.tables[1].rows == [
        ["name", "text", 0, 2],
        ["value", "double precision", 0, 2],
    ]
    assert isinstance(report.to_dict()["values"], dict)


def test_layer_report_of_a_difficult_layer(
    workspace: Workspace, context: RunContext
) -> None:
    """Counted by hand: a crossing polygon, a line, and features without a shape."""
    layer = workspace.create_vector(
        sql.SQL(
            'SELECT ST_GeomFromText(w, 4326) AS geom, a AS "ž %%", b FROM (VALUES'
            " ('POLYGON((0 0, 2 2, 2 0, 0 2, 0 0))', 'x', 1),"
            " ('LINESTRING(-3 1, 0 1, 0 7.5)', '', NULL), (NULL, 'x', 1),"
            " ('POINT EMPTY', NULL, 2)) AS s(w, a, b)"
        ),
        srid=4326,
        name="Sloj",
        keep_empty=True,
    )
    report = tools.layer_report(layer, context=context)
    values = report.values
    assert (values["Name"], values["Features"], values["Fields"]) == ("Sloj", 4, 2)
    assert values["Geometry type"] == "Geometry"
    assert values["Points in the geometries"] == 8
    assert values["Invalid geometries"] == 1
    assert values["Extent (min x, min y, max x, max y)"] == "-3, 0, 2, 7.5"
    kinds, fields = report.tables
    assert sum(count for _, count in kinds.rows) == 3
    # An empty text counts as empty, but is a value of its own.
    assert fields.rows == [["ž %", "text", 2, 2], ["b", "integer", 1, 2]]
    part = tools.layer_report(dataclasses.replace(layer, fids=(2,)), context=context)
    assert part.values["Extent (min x, min y, max x, max y)"] == "-3, 1, 0, 7.5"
