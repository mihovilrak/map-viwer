"""Rasters that are mirrored, turned and moved."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import NAN, Maker, X, Y, bands, cells, file_context, log, noise, same
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _raster
from scipy import ndimage

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def bounds(raster: Any) -> tuple[float, float, float, float]:
    with rasterio.open(raster.path) as file:
        return tuple(file.bounds)


# --- flip


def test_flip(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2, 3], [4, 5, 9]], "uint8", nodata=9)
    same(tools.flip_raster(raster, context=run), [[3, 2, 1], [NAN, 5, 4]])
    result = tools.flip_raster(raster, direction="north and south", context=run)
    same(result, [[4, 5, NAN], [1, 2, 3]])
    assert bounds(result) == bounds(raster)


# --- rotate


class TestRotate:
    values = np.array([[1, 2, 3], [4, 5, 6]])

    @pytest.mark.parametrize(
        ("angle", "turns"), [(90, -1), (-90, 1), (180, 2), (270, 1), (360, 0), (0, 0)]
    )
    @pytest.mark.parametrize("method", ["nearest", "bilinear"])
    def test_quarter_turns_are_exact(
        self, make: Maker, run: RunContext, angle: float, turns: int, method: str
    ) -> None:
        raster = make(self.values, "uint8")
        result = tools.rotate_raster(raster, angle=angle, method=method, context=run)
        same(result, np.rot90(self.values, turns))
        # The middle stays where it is.
        west, south, east, north = bounds(result)
        assert (west + east) / 2 == X + 15
        assert (south + north) / 2 == Y - 10

    def test_like_scipy(self, make: Maker, run: RunContext) -> None:
        # A smooth surface, because the methods treat the edges in different ways.
        rows, columns = np.mgrid[:40, :40]
        values = np.sin(rows / 6) * 50 + np.cos(columns / 7) * 30
        result = cells(
            tools.rotate_raster(
                make(values, "float64"), angle=30, keep_extent=True, context=run
            )
        )
        expected = ndimage.rotate(values, -30, reshape=False, order=1)
        middle = (slice(10, 30), slice(10, 30))
        np.testing.assert_allclose(result[middle], expected[middle], atol=1e-9)

    def test_size_and_empty_corners(self, make: Maker, run: RunContext) -> None:
        raster = make(np.ones((10, 10)), "uint8")
        result = cells(tools.rotate_raster(raster, angle=45, context=run))
        # The diagonal of a square of 10 is 14.1 cells long.
        assert result.shape == (15, 15)
        assert np.isnan(result[0, 0])
        # Places whose steps right and down add up to 7 at most: 1 + 4 (1 + ... + 7).
        assert np.nansum(result) == 113
        options: dict[str, Any] = {"keep_extent": True, "context": run}
        kept = cells(tools.rotate_raster(raster, angle=45, **options))
        assert kept.shape == (10, 10)
        assert np.isnan(kept[0, 0])
        assert kept[5, 5] == 1

    def test_classes_are_not_mixed(self, make: Maker, run: RunContext) -> None:
        colours = {1: (0, 0, 0, 255), 9: (255, 0, 0, 255)}
        values = np.where(noise(12, 12, high=2) > 0, 1, 9)
        result = tools.rotate_raster(
            make(values, "uint8", colours=colours), angle=20, context=run
        )
        found = cells(result)
        assert set(np.unique(found[~np.isnan(found)])) == {1, 9}

    def test_degrees_are_not_squeezed(self, make: Maker, run: RunContext) -> None:
        """At 60 degrees north, a square on the ground has twice as many columns."""
        raster = make(np.ones((10, 20)), srid=4326, corner=(15, 60.05), size=0.01)
        result = cells(tools.rotate_raster(raster, angle=90, context=run))
        # 20 columns of 558 m are a little more than 10 rows of 1114 m.
        assert result.shape == (11, 20)
        assert np.isfinite(result).mean() > 0.9


# --- move


class TestShift:
    def test_metres(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2]], "uint8", nodata=2)
        result = tools.shift_raster(raster, east=12.5, north=-3, context=run)
        same(result, [[1, NAN]])
        assert bounds(result) == (X + 12.5, Y - 13, X + 32.5, Y - 3)
        assert "The raster is now at" in log(run)

    @pytest.mark.parametrize(
        ("srid", "corner", "size"),
        [(4326, (15, 45), 0.001), (3857, (1_700_000, 5_700_000), 100)],
    )
    def test_true_metres(
        self,
        make: Maker,
        run: RunContext,
        srid: int,
        corner: tuple[float, float],
        size: float,
    ) -> None:
        raster = make(np.ones((4, 4)), srid=srid, corner=corner, size=size)
        result = tools.shift_raster(raster, east=300, north=400, context=run)
        places = []
        for item in (raster, result):
            with _raster.open_raster(item) as reader:
                xs, ys = reader.grid.centres(np.array([1.5]), np.array([1.5]))
                utm = _raster.read_crs(32633)
                places.append(_raster.move_points(reader.grid.crs, utm, xs, ys))
        (x, y), (moved_x, moved_y) = places
        assert math.hypot(moved_x[0] - x[0], moved_y[0] - y[0]) == pytest.approx(
            500, rel=2e-3
        )

    def test_away_from_the_earth(self, make: Maker, run: RunContext) -> None:
        raster = make(np.ones((2, 2)), srid=4326, corner=(15, 85), size=1)
        with pytest.raises(ToolError, match="place that EPSG:4326 cannot have"):
            tools.shift_raster(raster, north=2_000_000, context=run)


class TestExtent:
    def test_place(self, make: Maker, run: RunContext) -> None:
        raster = make([[[1, 2]], [[3, 4]]], "uint8")
        result = tools.set_raster_extent(
            raster,
            west=600_000,
            south=4_900_000,
            east=600_100,
            north=4_900_050,
            context=run,
        )
        assert bounds(result) == (600_000, 4_900_000, 600_100, 4_900_050)
        np.testing.assert_array_equal(bands(result), [[[1, 2]], [[3, 4]]])
        assert "not square" not in log(run)
        tools.set_raster_extent(
            raster,
            west=600_000,
            south=4_900_000,
            east=600_100,
            north=4_900_100,
            context=run,
        )
        assert "not square: 50 x 100 m" in log(run)

    @pytest.mark.parametrize(
        ("box", "message"),
        [
            ((10, 0, 10, 5), "West must be less"),
            ((0, 5, 10, 5), "south less than north"),
            ((0, 0, 1e-9, 1), "too small"),
            ((500_000, 1e8, 500_100, 1.1e8), "cannot have"),
        ],
    )
    def test_refused(
        self,
        make: Maker,
        run: RunContext,
        box: tuple[float, float, float, float],
        message: str,
    ) -> None:
        west, south, east, north = box
        if message == "too small":
            west, east = 5e8, math.nextafter(5e8, 6e8)
        with pytest.raises(ToolError, match=message):
            tools.set_raster_extent(
                make([[1, 2]]),
                west=west,
                south=south,
                east=east,
                north=north,
                context=run,
            )
