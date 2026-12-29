"""Zones: statistics by raster classes, extremes in polygons, and filled zones."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, X, Y, cells, file_context, noise, same
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import _raster, _stacks
from mapviewer.library.raster_zones import ZoneTotals, sorted_statistics
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

library.load()

STATISTICS = {
    "count": len,
    "sum": np.sum,
    "mean": np.mean,
    "minimum": np.min,
    "maximum": np.max,
    "range": np.ptp,
    "standard_deviation": np.std,
    "variance": np.var,
    "median": np.median,
    "majority": lambda v: min(v, key=lambda x: (-np.count_nonzero(v == x), x)),
    "minority": lambda v: min(v, key=lambda x: (np.count_nonzero(v == x), x)),
    "variety": lambda v: len(np.unique(v)),
}


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


# --- mathematics


def test_statistics_like_numpy() -> None:
    rng = np.random.default_rng(6)
    place = rng.integers(0, 5, 400)
    place[place == 3] = 4  # a zone without cells
    values = rng.integers(-5, 5, 400) + 1e6
    totals = ZoneTotals.of(np.arange(5.0))
    for part in np.array_split(np.arange(400), 7):
        totals.add(place[part], values[part], np.full(len(part), 2.0))
    found = {name: totals.get(name) for name in list(STATISTICS)[:8]}
    found |= sorted_statistics(place, values, 5)
    for name, function in STATISTICS.items():
        for zone in range(5):
            inside = values[place == zone]
            nothing = 0 if name in ("count", "variety") else NAN
            expected = function(inside) if len(inside) else nothing
            np.testing.assert_allclose(
                found[name][zone], expected, rtol=1e-10, err_msg=f"{name} {zone}"
            )
    np.testing.assert_array_equal(totals.area, 2 * np.bincount(place, minlength=5))


# --- filled zones


class TestZonalFill:
    zones = (
        [1, 1, 1, 1, 2],
        [1, 1, 1, 1, 2],
        [1, 1, 1, 1, 2],
        [3, 3, 3, 3, 3],
    )
    values = (
        [9, 8, 7, 6, 20],
        [9, 0, 5, 6, 30],
        [9, 8, 7, 7, 10],
        [4, 4, NAN, 2, 4],
    )

    @pytest.mark.parametrize(
        ("statistic", "expected"),
        # Cells 0 and 5 of zone 1 are not on its border: around them is only zone 1.
        [("lowest", [6, 10, 2]), ("highest", [9, 30, 4]), ("mean", [7.6, 20, 3.5])],
    )
    def test_by_hand(
        self, make: Maker, run: RunContext, statistic: str, expected: list[float]
    ) -> None:
        zones = make(self.zones, "uint8")
        result = tools.zonal_fill(
            zones, make(self.values), statistic=statistic, context=run
        )
        same(result, np.array([NAN, *expected])[np.array(self.zones)], rtol=1e-6)

    def test_like_a_slow_version(self, make: Maker, run: RunContext) -> None:
        zones = np.kron(noise(4, 5, high=4), np.ones((4, 4))).astype(float)
        zones[5:7, 3:9] = NAN
        values = noise(16, 20, high=99).astype(float)
        values[10:, 12] = NAN
        lowest: dict[float, float] = {}
        around = np.pad(zones, 1, constant_values=NAN)
        for row, column in np.argwhere(~np.isnan(zones)):
            zone, value = zones[row, column], values[row, column]
            near = around[row : row + 3, column : column + 3]
            if (near != zone).any() and not math.isnan(value):
                lowest[zone] = min(value, lowest.get(zone, math.inf))
        expected = np.vectorize(lambda z: lowest.get(z, NAN))(zones)
        result = tools.zonal_fill(make(zones), make(values), context=run)
        same(result, expected)

    def test_no_data_on_the_border(self, make: Maker, run: RunContext) -> None:
        zones = make([[1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 2, 2]])
        values = make([[NAN] * 3, [NAN, 5, NAN], [NAN] * 3, [7, 8, 9]])
        same(
            tools.zonal_fill(zones, values, context=run),
            [[NAN] * 3] * 3 + [[7] * 3],
        )
        with pytest.raises(ToolError, match="no cells in common"):
            tools.zonal_fill(make([[1]]), make([[NAN]]), context=run)

    def test_values_on_another_grid(self, make: Maker, run: RunContext) -> None:
        zones = make([[1, 1, 2, 2]])
        values = make([[4, 8]], size=20)
        result = tools.zonal_fill(zones, values, resampling="nearest", context=run)
        same(result, [[4, 4, 8, 8]])
        # Interpolated: 4, 5, 7, 8.
        same(tools.zonal_fill(zones, values, context=run), [[4, 4, 7, 7]])


# --- statistics by raster zones


@pytest.mark.integration
class TestZonesFromARaster:
    def test_all_statistics(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        zones = noise(20, 23, high=4) - 1.0
        zones[zones == 2] = NAN
        values = noise(20, 23, seed=9, high=7).astype(float)
        values[zones == -1] = NAN
        values[::3, 5] = NAN
        monkeypatch.setattr(_stacks, "BLOCK", 6)
        table = tools.zonal_statistics_by_raster_zones(
            make(zones),
            make(values),
            statistics=", ".join(STATISTICS),
            context=context,
        )
        rows = read_rows(
            Workspace.of(context), table, f"zone, {', '.join(STATISTICS)}, area"
        )
        assert [row[0] for row in rows] == [-1, 0, 1]
        assert rows[0][1:] == (0, *[None] * 10, 0, 0)
        for row in rows[1:]:
            inside = values[(zones == row[0]) & ~np.isnan(values)]
            expected = [float(f(inside)) for f in STATISTICS.values()]
            assert row[1:-1] == pytest.approx(expected)
            assert row[-1] == 100 * len(inside)

    def test_areas_shrink_to_the_north(self, make: Maker, context: RunContext) -> None:
        zones = make([[1], [2]], srid=4326, corner=(15, 60.01), size=0.01)
        table = tools.zonal_statistics_by_raster_zones(zones, zones, context=context)
        areas = [row[0] for row in read_rows(Workspace.of(context), table, "area")]
        assert areas == pytest.approx([1114.12 * 557.97] * 2, rel=2e-3)
        assert areas[0] < areas[1]

    def test_only_simple_statistics_of_bands(
        self, make: Maker, context: RunContext
    ) -> None:
        zones = make([[[9, 9]], [[1, 2]]], "uint8")
        values = make([[[0, 0]], [[5, 7]]], "int16")
        table = tools.zonal_statistics_by_raster_zones(
            zones, values, statistics="Sum, sum", zone_band=2, band=2, context=context
        )
        rows = read_rows(Workspace.of(context), table, "zone, sum")
        assert rows == [(1, 5), (2, 7)]

    @pytest.mark.parametrize(
        ("statistics", "message"),
        [("mean, mode", "Unknown statistic mode"), (" ,", "at least one")],
    )
    def test_wrong_statistics(
        self, make: Maker, context: RunContext, statistics: str, message: str
    ) -> None:
        raster = make([[1]])
        with pytest.raises(ToolError, match=message):
            tools.zonal_statistics_by_raster_zones(
                raster, raster, statistics=statistics, context=context
            )

    def test_limits_and_no_data(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mapviewer.library import raster_zones

        raster, empty = make([[1, 2, 3]]), make([[NAN] * 3])
        for zones, values in ((raster, empty), (empty, raster)):
            with pytest.raises(ToolError, match="data"):
                tools.zonal_statistics_by_raster_zones(zones, values, context=context)
        monkeypatch.setattr(raster_zones, "_SORTED_CELLS", 2)
        with pytest.raises(ToolError, match="Leave out median"):
            tools.zonal_statistics_by_raster_zones(
                raster, raster, statistics="median", context=context
            )
        tools.zonal_statistics_by_raster_zones(raster, raster, context=context)


# --- extremes in polygons


def box(x: float, y: float, width: float, height: float) -> str:
    """Return a rectangle; ``x`` and ``y`` are counted from the corner, south down."""
    west, north = X + x, Y - y
    east, south = west + width, north - height
    return (
        f"POLYGON(({west} {north}, {east} {north}, {east} {south}, {west} {south},"
        f" {west} {north}))"
    )


def points_of(context: RunContext, layer: Vector) -> list[tuple[Any, ...]]:
    """Return zone, kind, value and the row and column of the cell."""
    return read_rows(
        Workspace.of(context),
        layer,
        f"zone, kind, value, floor(({Y} - ST_YMax(geom)) / 10)::int,"
        f" floor((ST_XMin(geom) - {X}) / 10)::int",
    )


@pytest.mark.integration
class TestExtremes:
    values = ([5, 1, 9, 2], [1, 4, 9, NAN], [3, 3, 3, 3])

    def test_first_and_all(
        self, make: Maker, context: RunContext, make_vector: Callable[..., Vector]
    ) -> None:
        raster = make(self.values)
        zones = make_vector(box(0, 0, 40, 20), box(0, 20, 20, 10), srid=32633)
        result = tools.zonal_minimum_and_maximum_points(zones, raster, context=context)
        assert points_of(context, result) == [
            (1, "minimum", 1, 0, 1),
            (1, "maximum", 9, 0, 2),
            (2, "minimum", 3, 2, 0),
            (2, "maximum", 3, 2, 0),
        ]
        every = tools.zonal_minimum_and_maximum_points(
            zones, raster, points="minimum", all_equal=True, context=context
        )
        assert points_of(context, every) == [
            (1, "minimum", 1, 0, 1),
            (1, "minimum", 1, 1, 0),
            (2, "minimum", 3, 2, 0),
            (2, "minimum", 3, 2, 1),
        ]

    def test_blocks(
        self,
        make: Maker,
        context: RunContext,
        make_vector: Callable[..., Vector],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The first of equal cells is taken, also if it is in a later block."""
        from mapviewer.library import raster_statistics

        values = np.full((6, 6), 5)
        values[2, 1] = values[1, 5] = values[4, 4] = 1
        real = _raster.windows
        monkeypatch.setattr(
            raster_statistics, "windows", lambda h, w, size=3: real(h, w, 3)
        )
        result = tools.zonal_minimum_and_maximum_points(
            make_vector(box(0, 0, 60, 60), srid=32633),
            make(values),
            points="minimum",
            context=context,
        )
        assert points_of(context, result) == [(1, "minimum", 1, 1, 5)]

    def test_small_empty_and_distant_polygons(
        self, make: Maker, context: RunContext, make_vector: Callable[..., Vector]
    ) -> None:
        raster = make(self.values)
        zones = make_vector(
            box(1, 1, 2, 2),  # contains no centre of a cell
            box(30, 10, 10, 10),  # only an empty cell
            box(5000, 0, 10, 10),
            srid=32633,
        )
        result = tools.zonal_minimum_and_maximum_points(
            zones, raster, points="maximum", context=context
        )
        assert points_of(context, result) == [(1, "maximum", 5, 0, 0)]
        far = make_vector(box(5000, 0, 10, 10), srid=32633)
        with pytest.raises(ToolError, match="Nothing was found"):
            tools.zonal_minimum_and_maximum_points(far, raster, context=context)

    def test_touched_cells(
        self, make: Maker, context: RunContext, make_vector: Callable[..., Vector]
    ) -> None:
        raster = make(self.values)
        zones = make_vector(box(0, 0, 21, 10), srid=32633)
        options: dict[str, Any] = {"points": "maximum", "context": context}
        inside = tools.zonal_minimum_and_maximum_points(zones, raster, **options)
        assert points_of(context, inside) == approx([(1, "maximum", 5, 0, 0)])
        touched = tools.zonal_minimum_and_maximum_points(
            zones, raster, all_touched=True, **options
        )
        assert points_of(context, touched) == approx([(1, "maximum", 9, 0, 2)])

    def test_zones_in_degrees_and_other_shapes(
        self, make: Maker, context: RunContext, make_vector: Callable[..., Vector]
    ) -> None:
        raster = make(self.values)
        around = make_vector("POLYGON((14 44, 16 44, 16 46, 14 46, 14 44))", srid=4326)
        result = tools.zonal_minimum_and_maximum_points(around, raster, context=context)
        assert result.srid == 32633
        assert len(points_of(context, result)) == 2
        lines = make_vector("LINESTRING(0 0, 1 1)", srid=32633)
        with pytest.raises(ToolError, match="not a polygon"):
            tools.zonal_minimum_and_maximum_points(lines, raster, context=context)


def test_zones_and_values_agree(make: Maker, run: RunContext) -> None:
    """Cells of zones that are only touched by numbers like -0.0 count as 0."""
    zones = make([[0.0, -0.0]])
    result = tools.zonal_fill(zones, make([[3, 2]]), context=run)
    assert cells(result).tolist() == [[2, 2]]
