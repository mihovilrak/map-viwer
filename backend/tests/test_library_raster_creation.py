"""Rasters with random numbers, positions and areas."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import NAN, Maker, X, Y, bands, cells, dtype_of, file_context, same
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.library import _stacks
from mapviewer.library._raster import Grid
from mapviewer.library.raster_creation import uniform
from rasterio import Affine
from rasterio.crs import CRS  # ty: ignore[import-not-found]
from scipy import stats

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


# --- random numbers


def test_each_cell_has_its_own_number() -> None:
    grid = Grid(CRS.from_epsg(32633), Affine(1, 0, 0, 0, -1, 0), 50, 40)
    whole = uniform(3, grid, (0, 40, 0, 50))
    np.testing.assert_array_equal(uniform(3, grid, (7, 9, 11, 30)), whole[7:9, 11:30])
    assert len(np.unique(whole)) == 2000
    assert ((whole > 0) & (whole < 1)).all()
    assert not np.array_equal(whole, uniform(4, grid, (0, 40, 0, 50)))
    assert not np.array_equal(whole, uniform(-3, grid, (0, 40, 0, 50)))


Fill = Callable[..., np.ndarray]


@pytest.fixture
def area(make_vector: Callable[..., Vector]) -> Vector:
    """A layer whose raster has 60 rows and 80 columns of 10 m."""
    return make_vector(f"LINESTRING({X} {Y}, {X + 800} {Y + 600})", srid=32633)


@pytest.mark.integration
class TestRandom:
    """The numbers have to fit the distribution they should come from."""

    def values(self, raster: Raster) -> np.ndarray:
        found = cells(raster)
        assert found.shape == (60, 80)
        assert np.isfinite(found).all()
        # Neighbours have nothing to do with each other.
        for one, other in ((found[1:], found[:-1]), (found[:, 1:], found[:, :-1])):
            assert abs(np.corrcoef(one.ravel(), other.ravel())[0, 1]) < 0.06
        return found.ravel()

    def test_uniform(self, area: Vector, context: RunContext) -> None:
        result = tools.random_raster_uniform(
            area, minimum=-2, maximum=6, seed=1, context=context
        )
        found = self.values(result)
        assert found.min() >= -2
        assert found.max() <= 6
        assert stats.kstest(found, stats.uniform(-2, 8).cdf).pvalue > 0.01
        again = tools.random_raster_uniform(
            area, minimum=-2, maximum=6, seed=1, context=context
        )
        np.testing.assert_array_equal(cells(again).ravel(), found)
        other = tools.random_raster_uniform(area, seed=2, context=context)
        assert not np.array_equal(cells(other).ravel() * 8 - 2, found)

    def test_whole_numbers(self, area: Vector, context: RunContext) -> None:
        result = tools.random_raster_uniform(
            area, minimum=0.5, maximum=6.9, whole_numbers=True, seed=1, context=context
        )
        numbers, counts = np.unique(self.values(result), return_counts=True)
        assert numbers.tolist() == [1, 2, 3, 4, 5, 6]
        assert stats.chisquare(counts).pvalue > 0.01
        assert dtype_of(result) == "int32"

    def test_normal(self, area: Vector, context: RunContext) -> None:
        result = tools.random_raster_normal(
            area, mean=100, deviation=5, seed=1, context=context
        )
        found = self.values(result)
        assert stats.kstest(found, stats.norm(100, 5).cdf).pvalue > 0.01

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({"distribution": "exponential", "mean": 3}, stats.expon(scale=3)),
            (
                {"distribution": "gamma", "mean": 6, "shape": 1.5},
                stats.gamma(1.5, scale=4),
            ),
        ],
    )
    def test_decimals(
        self, area: Vector, context: RunContext, options: Any, expected: Any
    ) -> None:
        result = tools.random_raster_other_distribution(
            area, **options, seed=1, context=context
        )
        found = self.values(result)
        assert stats.kstest(found, expected.cdf).pvalue > 0.01

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({"mean": 2.5}, stats.poisson(2.5)),
            ({"mean": 0.01}, stats.poisson(0.01)),
            ({"mean": 400}, stats.poisson(400)),
            (
                {"distribution": "binomial", "attempts": 12, "probability": 0.3},
                stats.binom(12, 0.3),
            ),
        ],
    )
    def test_counts(
        self, area: Vector, context: RunContext, options: Any, expected: Any
    ) -> None:
        result = tools.random_raster_other_distribution(
            area, **options, seed=1, context=context
        )
        found = self.values(result) if options.get("mean") != 0.01 else cells(result)
        assert dtype_of(result) == "int32"
        # Divide the numbers into groups of about the same size.
        limits = np.unique(expected.ppf([0.1, 0.25, 0.5, 0.75, 0.9]))
        groups = np.bincount(
            np.searchsorted(limits, found.ravel()), minlength=len(limits) + 1
        )
        shares = np.diff([0, *expected.cdf(limits), 1])
        assert stats.chisquare(groups, 4800 * shares).pvalue > 0.01

    def test_certain_results(self, area: Vector, context: RunContext) -> None:
        for probability, expected in ((0, 0), (1, 7)):
            result = tools.random_raster_other_distribution(
                area,
                distribution="binomial",
                attempts=7,
                probability=probability,
                context=context,
            )
            assert (cells(result) == expected).all()

    @pytest.mark.parametrize(
        ("id_", "options", "message"),
        [
            ("random_raster_uniform", {"minimum": 1}, "below the maximum"),
            (
                "random_raster_uniform",
                {"minimum": 0.2, "maximum": 0.8, "whole_numbers": True},
                "no whole number",
            ),
            (
                "random_raster_uniform",
                {"maximum": 1e12, "whole_numbers": True},
                "32 bit",
            ),
            (
                "random_raster_uniform",
                {"minimum": -1e308, "maximum": 1e308},
                "too large",
            ),
            ("random_raster_normal", {"deviation": 0}, "above 0"),
            ("random_raster_normal", {"mean": 1.7e308, "deviation": 1e307}, "large"),
            ("random_raster_other_distribution", {"mean": 0}, "above 0"),
            ("random_raster_uniform", {"cell_size": 0.001}, "Choose larger cells"),
        ],
    )
    def test_refused(
        self,
        area: Vector,
        context: RunContext,
        id_: str,
        options: dict[str, Any],
        message: str,
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools[id_](area, **options, context=context)

    def test_layer_in_degrees(
        self, make_vector: Callable[..., Vector], context: RunContext
    ) -> None:
        layer = make_vector("LINESTRING(15 45, 15.01 45.01)", srid=4326)
        result = tools.random_raster_uniform(layer, cell_size=100, context=context)
        with rasterio.open(result.path) as file:
            assert file.crs.to_epsg() == 32633
            # 789 m to the east and 1111 m to the north.
            assert (file.width, file.height) == (8, 12)


# --- positions and sizes


class TestRowsAndColumns:
    def test_numbers(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2, NAN], [NAN, 5, 6]])
        result = tools.row_and_column_raster(raster, context=run)
        same(result, [[1, 1, 1], [2, 2, 2]])
        same(result, [[1, 2, 3], [1, 2, 3]], band=2)
        with rasterio.open(result.path) as file:
            assert file.descriptions == ("row", "column")
        column = tools.row_and_column_raster(
            raster, output="column", first=0, keep_empty=True, context=run
        )
        same(column, [[0, 1, NAN], [NAN, 1, 2]])
        row = tools.row_and_column_raster(raster, output="row", first=-1, context=run)
        same(row, [[-1] * 3, [0] * 3])

    def test_blocks(
        self, make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_stacks, "BLOCK", 3)
        result = tools.row_and_column_raster(make(np.ones((7, 8))), context=run)
        np.testing.assert_array_equal(bands(result), np.indices((7, 8)) + 1)


class TestCoordinates:
    def test_own_system(self, make: Maker, run: RunContext) -> None:
        result = tools.latitude_and_longitude_raster(
            make([[1, 2], [3, 4]]), unit="system of the raster", context=run
        )
        same(result, [[X + 5, X + 15]] * 2)
        same(result, [[Y - 5] * 2, [Y - 15] * 2], band=2)
        with rasterio.open(result.path) as file:
            assert file.descriptions == ("x", "y")

    def test_degrees(self, make: Maker, run: RunContext) -> None:
        # The central meridian of zone 33 is 15 degrees; Y is at 45.15 degrees.
        raster = make([[1, NAN]], corner=(X - 5, Y + 5))
        both = tools.latitude_and_longitude_raster(raster, context=run)
        assert cells(both)[0, 0] == pytest.approx(15)
        assert cells(both, 2)[0, 0] == pytest.approx(45.153, abs=1e-3)
        # 10 m to the east on a parallel at that latitude.
        width = 111_320 * math.cos(math.radians(45.153))
        assert cells(both)[0, 1] - 15 == pytest.approx(10 / width, rel=5e-3)
        latitude = tools.latitude_and_longitude_raster(
            raster, output="latitude", keep_empty=True, context=run
        )
        same(latitude, [[cells(both, 2)[0, 0], NAN]])
        longitude = tools.latitude_and_longitude_raster(
            make([[1, 2]], srid=4326, corner=(-10, 5), size=2),
            output="longitude",
            context=run,
        )
        same(longitude, [[-9, -7]])

    def test_places_that_are_not_on_the_earth(
        self, make: Maker, run: RunContext
    ) -> None:
        # In Equal Earth, the corners of the rectangle around the world are empty.
        world = make(np.ones((9, 17)), srid=8857, corner=(-17e6, 9e6), size=2e6)
        found = bands(tools.latitude_and_longitude_raster(world, context=run))
        inside = np.isfinite(found[0])
        assert inside[4].all()
        assert not inside[[0, 0, -1, -1], [0, -1, 0, -1]].any()
        assert abs(found[0][inside]).max() <= 180
        # Longitudes grow from west to east everywhere.
        assert (np.diff(found[0][4]) > 0).all()
        # Far away from the zone, the system has no places at all.
        far = make(np.ones((3, 3)), corner=(-3e7, 3e7), size=1.2e7)
        found = bands(tools.latitude_and_longitude_raster(far, context=run))
        assert np.isnan(found[:, 0]).all()


class TestPixelArea:
    def test_projected(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, NAN]])
        same(tools.pixel_area_raster(raster, context=run), [[100, 100]])
        result = tools.pixel_area_raster(
            raster, unit="hectares", keep_empty=True, context=run
        )
        same(result, [[0.01, NAN]])
        result = tools.pixel_area_raster(raster, unit="square kilometres", context=run)
        same(result, [[1e-4, 1e-4]])

    def test_the_whole_earth(self, make: Maker, run: RunContext) -> None:
        raster = make(np.ones((18, 36)), srid=4326, corner=(-180, 90), size=10)
        result = tools.pixel_area_raster(raster, unit="square kilometres", context=run)
        found = cells(result)
        # Surface of the ellipsoid WGS 84.
        assert found.sum() == pytest.approx(510_065_622, rel=1e-7)
        assert found[0, 0] < found[8, 0]
        np.testing.assert_allclose(found[0], found[-1])

    def test_web_mercator(self, make: Maker, run: RunContext) -> None:
        raster = make([[1]], srid=3857, corner=(1_700_000, 5_700_000), size=100)
        [[area]] = cells(tools.pixel_area_raster(raster, context=run))
        # Stretched by 1 / cos(45.5 degrees) in both directions.
        assert area == pytest.approx(1e4 * math.cos(math.radians(45.47)) ** 2, rel=5e-3)
