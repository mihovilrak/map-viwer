"""Integration: box plots, directions and bands against each other."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from mapviewer import Raster, RunContext, Table, ToolError, library, tools
from mapviewer.library import charts_of_spread
from mapviewer.postgis import Workspace
from psycopg import sql
from rasterio import Affine

pytestmark = pytest.mark.integration
library.load()


def table_of(
    ws: Workspace,
    values: Sequence[float | None],
    groups: Sequence[str | None] | None = None,
) -> Table:
    """Return a table with the fields ``v`` and ``g``."""
    return ws.create_table(
        sql.SQL("SELECT * FROM unnest({}::float8[], {}::text[]) AS s(v, g)").format(
            sql.Literal([None if v is None else float(v) for v in values]),
            sql.Literal(list(groups or ["a"] * len(values))),
        ),
        name="t",
    )


# --- box plot


def test_box_plot(workspace: Workspace, context: RunContext) -> None:
    """Quartiles 3, 5 and 7, so that 14 is an outlier but 13 would not be one."""
    values = [1, 3, 5, 7, 14, None, 2, 4]
    groups = ["b", "b", "b", "b", "b", "b", None, None]
    report = tools.box_plot(
        table_of(workspace, values, groups),
        field="v",
        category_field="g",
        context=context,
    )
    [table] = report.tables
    assert table.rows == [
        ["b", 5, 1, 3, 5, 7, 7, 6, 1, 1, 14],
        ["(empty)", 2, 2, 2.5, 3, 3.5, 4, 3, 0, 2, 4],
    ]
    [chart] = report.charts
    assert (chart.kind, chart.x) == ("line", ["b", "(empty)"])
    assert chart.series == {
        **{"Upper whisker": [7, 4], "Third quartile": [7, 3.5], "Median": [5, 3]},
        **{"First quartile": [3, 2.5], "Lower whisker": [1, 2]},
    }
    assert report.values == {"Categories": 2, "Values": 7, "Outliers": 1}


@pytest.mark.parametrize(
    ("whiskers", "low", "high", "outliers"),
    [(1.75, 1, 14, 0), (1.74, 1, 7, 1), (0, 3, 7, 2), (100, 1, 14, 0)],
)
def test_whiskers(
    workspace: Workspace,
    context: RunContext,
    whiskers: float,
    low: float,
    high: float,
    outliers: int,
) -> None:
    report = tools.box_plot(
        table_of(workspace, [14, 1, 3, 7, 5]),
        field="v",
        whiskers=whiskers,
        context=context,
    )
    [row] = report.tables[0].rows
    assert (row[0], row[2], row[6], row[8]) == ("v", low, high, outliers)


def test_box_of_one_value(workspace: Workspace, context: RunContext) -> None:
    report = tools.box_plot(table_of(workspace, [4]), field="v", context=context)
    assert report.tables[0].rows == [["v", 1, 4, 4, 4, 4, 4, 4, 0, 4, 4]]


def test_too_many_boxes(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(charts_of_spread, "_MOST_BOXES", 1)
    with pytest.raises(ToolError, match="more than 1 different values"):
        tools.box_plot(
            table_of(workspace, [1, 2], ["a", "b"]),
            field="v",
            category_field="g",
            context=context,
        )
    with pytest.raises(ToolError, match="has no values"):
        tools.box_plot(table_of(workspace, [None]), field="v", context=context)


# --- directions


def test_polar_plot(workspace: Workspace, context: RunContext) -> None:
    """A sector is centred on its direction, and starts with its lower limit."""
    values = [0, 44.999, -45, 315, 45, 90, 134.99, 135, 405, 720, None]
    report = tools.polar_plot(
        table_of(workspace, values), direction_field="v", sectors="4", context=context
    )
    [table] = report.tables
    assert [row[:4] for row in table.rows] == [
        *(["N", 315, 45, 5], ["E", 45, 135, 4], ["S", 135, 225, 1]),
        ["W", 225, 315, 0],
    ]
    [chart] = report.charts
    assert (chart.kind, chart.x) == ("bar", ["N", "E", "S", "W"])
    assert chart.series == {"Number of rows": [5, 4, 1, 0]}
    assert report.values["Values"] == 10


@pytest.mark.parametrize(
    ("sectors", "names"),
    [
        ("8", ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]),
        ("12", ["0°", "30°", "60°", "90°"]),
        ("16", ["N", "NNE", "NE", "ENE", "E"]),
        ("36", ["0°", "10°", "20°"]),
    ],
)
def test_names_of_directions(
    workspace: Workspace, context: RunContext, sectors: str, names: list[str]
) -> None:
    report = tools.polar_plot(
        table_of(workspace, [270]),
        direction_field="v",
        sectors=sectors,
        context=context,
    )
    [chart] = report.charts
    assert len(chart.x) == int(sectors)
    assert chart.x[: len(names)] == names
    # West is after three quarters of the directions.
    assert chart.series["Number of rows"].index(1) == int(sectors) * 3 // 4


def test_values_by_direction(workspace: Workspace, context: RunContext) -> None:
    table = workspace.create_table(
        sql.SQL(
            "SELECT * FROM (VALUES (10, 4.0), (350, 8.0), (180, 1), (NULL, 9))"
            " AS s(d, speed)"
        ),
        name="wind",
    )
    settings: dict[str, Any] = {"direction_field": "d", "sectors": "4"}
    report = tools.polar_plot(
        table, statistic="mean", value_field="speed", **settings, context=context
    )
    assert report.charts[0].series == {"Mean of speed": [6, None, 1, None]}
    with pytest.raises(ToolError, match="Choose a value field"):
        tools.polar_plot(table, statistic="mean", **settings, context=context)


@pytest.mark.parametrize(
    ("values", "mean", "strength"),
    [
        ([350, 10], 0, math.cos(math.radians(10))),
        ([80, 100, 90], 90, (1 + 2 * math.cos(math.radians(10))) / 3),
        ([0, 90], 45, math.sqrt(0.5)),
        ([0, 90, 180, 270], None, 0),
        ([200], 200, 1),
    ],
)
def test_mean_direction(
    workspace: Workspace,
    context: RunContext,
    values: list[float],
    mean: float | None,
    strength: float,
) -> None:
    found = tools.polar_plot(
        table_of(workspace, values), direction_field="v", context=context
    ).values
    assert found["Strength (0 to 1)"] == pytest.approx(strength, abs=1e-12)
    if mean is None:
        assert found["Mean direction (degrees)"] is None
        assert found["P-value"] == 1
        return
    gap = (found["Mean direction (degrees)"] - mean + 180) % 360 - 180
    assert gap == pytest.approx(0, abs=1e-9)


def test_rayleigh(workspace: Workspace, context: RunContext) -> None:
    """Against a simulation: how often random directions are as strong."""
    values = [10, 30, 50, 90, 120, 200, 340, 20]
    found = tools.polar_plot(
        table_of(workspace, values), direction_field="v", context=context
    ).values
    angles = np.random.default_rng(1).uniform(0, 2 * np.pi, (200_000, 8))
    strengths = np.hypot(np.cos(angles).mean(axis=1), np.sin(angles).mean(axis=1))
    share = (strengths >= found["Strength (0 to 1)"]).mean()
    assert found["P-value"] == pytest.approx(share, abs=0.005)


def test_no_directions(workspace: Workspace, context: RunContext) -> None:
    with pytest.raises(ToolError, match="has no values"):
        tools.polar_plot(
            table_of(workspace, [None]), direction_field="v", context=context
        )
    with pytest.raises(ToolError, match="does not hold plain numbers"):
        tools.polar_plot(table_of(workspace, [1]), direction_field="g", context=context)


# --- bands


def raster_of(folder: Path, cells: np.ndarray, **options: Any) -> Raster:
    path = folder / "in.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=len(cells),
        height=cells.shape[1],
        width=cells.shape[2],
        dtype=cells.dtype,
        crs="EPSG:3765",
        transform=Affine(10, 0, 0, 0, -10, 0),
        **options,
    ) as file:
        file.write(cells)
    return Raster(path, "r")


def test_bands(tmp_path: Path, context: RunContext) -> None:
    cells = np.array(
        [[[1, 2, 3], [4, -1, 5]], [[2, 4, 5], [4, 7, -1]], [[0, 0, 0], [0, 0, 1]]],
        "float32",
    )
    raster = raster_of(tmp_path, cells, nodata=-1)
    report = tools.raster_band_scatter_plot(raster, context=context)
    # The example of every textbook: (1, 2), (2, 4), (3, 5), (4, 4).
    assert report.values == {
        "Cells": 4,
        "Correlation": pytest.approx(3.5 / math.sqrt(5 * 4.75)),
        "Slope": pytest.approx(0.7),
        "Intercept": pytest.approx(2),
    }
    [chart] = report.charts
    assert chart.x == [1, 2, 3, 4]
    assert chart.series["Band 2"] == [2, 4, 5, 4]
    assert chart.series["Trend line"] == pytest.approx([2.7, 3.4, 4.1, 4.8])
    other = tools.raster_band_scatter_plot(raster, x_band=3, y_band=1, context=context)
    assert other.charts[0].title == "Band 1 by band 3"
    assert other.values["Cells"] == 5


def test_many_cells(tmp_path: Path, context: RunContext) -> None:
    """Blocks give the same numbers as the whole, and the sample is a fair one."""
    source = np.random.default_rng(2)
    first = source.normal(1000, 5, (2100, 2100)).astype("float32")
    second = (0.5 * first + source.normal(0, 2, first.shape)).astype("float32")
    raster = raster_of(tmp_path, np.stack([first, second]))
    report = tools.raster_band_scatter_plot(raster, seed=1, context=context)
    x, y = first.ravel().astype(float), second.ravel().astype(float)
    slope, intercept = np.polyfit(x - 1000, y, 1)
    assert report.values["Correlation"] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert report.values["Slope"] == pytest.approx(slope)
    assert report.values["Intercept"] == pytest.approx(intercept - 1000 * slope)
    [chart] = report.charts
    assert len(chart.x) == 2000
    assert np.mean(chart.x) == pytest.approx(1000, abs=0.5)
    assert np.std(chart.x) == pytest.approx(5, abs=0.4)
    again = tools.raster_band_scatter_plot(raster, seed=1, context=context)
    assert again.charts[0].x == chart.x


def test_flat_bands(tmp_path: Path, context: RunContext) -> None:
    cells = np.stack([np.full((3, 3), 7), np.arange(9).reshape(3, 3)]).astype("int16")
    raster = raster_of(tmp_path, cells)
    values = tools.raster_band_scatter_plot(raster, context=context).values
    assert (values["Slope"], values["Correlation"]) == (None, None)
    values = tools.raster_band_scatter_plot(
        raster, x_band=2, y_band=1, context=context
    ).values
    assert (values["Slope"], values["Intercept"], values["Correlation"]) == (0, 7, None)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"y_band": 1}, "two different bands"),
        ({"y_band": 3}, "band"),
        ({"x_band": 0}, "at least 1"),
        ({}, "no cells with data in both"),
    ],
)
def test_band_errors(
    tmp_path: Path, context: RunContext, settings: Any, message: str
) -> None:
    cells = np.zeros((2, 3, 3), "uint8")
    with pytest.raises(ToolError, match=message):
        tools.raster_band_scatter_plot(
            raster_of(tmp_path, cells, nodata=0), **settings, context=context
        )
