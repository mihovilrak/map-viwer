"""Tiles, mosaics without seams, borders and canvas."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import (
    NAN,
    Maker,
    X,
    Y,
    bands,
    cells,
    dtype_of,
    file_context,
    log,
    noise,
    same,
)
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.library import _stacks, raster_tiles
from mapviewer.postgis import Workspace

from conftest import read_rows

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def corner(raster: Raster) -> tuple[float, float]:
    """Return columns and rows from the corner that all test rasters have."""
    with rasterio.open(raster.path) as file:
        t = file.transform
    return (t.c - X) / t.a, (t.f - Y) / t.e


# --- tiles


class TestTiles:
    def test_sizes_and_places(self, make: Maker, run: RunContext) -> None:
        values = np.arange(40 * 50).reshape(40, 50)
        raster = make(values, "int32")
        tiles = tools.split_raster_into_tiles(raster, tile_size=16, context=run)
        assert len(tiles) == 3 * 4
        for number, tile in enumerate(tiles):
            row, column = divmod(number, 4)
            assert tile.name == f"{raster.name} {row + 1} {column + 1}"
            assert corner(tile) == (column * 16, row * 16)
            same(tile, values[row * 16 :, column * 16 :][:16, :16])
        merged = tools.merge_rasters(tiles, context=run)
        same(merged, values)

    def test_overlap(self, make: Maker, run: RunContext) -> None:
        values = np.arange(40).reshape(1, 40)
        tiles = tools.split_raster_into_tiles(
            make(values), tile_size=16, overlap=4, context=run
        )
        # The third tile begins at 24 and ends with the raster.
        assert [cells(t)[0, 0] for t in tiles] == [0, 12, 24]
        assert [cells(t).shape[1] for t in tiles] == [16, 16, 16]
        # 36 would only repeat the overlap of the tile before.
        short = tools.split_raster_into_tiles(
            make(values[:, :28]), tile_size=16, overlap=4, context=run
        )
        assert [cells(t).shape[1] for t in short] == [16, 16]

    def test_empty_tiles(self, make: Maker, run: RunContext) -> None:
        values = np.ones((16, 48))
        values[:, 16:32] = 7
        raster = make(values, "uint8", nodata=7)
        tiles = tools.split_raster_into_tiles(raster, tile_size=16, context=run)
        assert [t.name[-1] for t in tiles] == ["1", "3"]
        assert "1 tiles without data" in log(run)
        every = tools.split_raster_into_tiles(
            raster, tile_size=16, skip_empty=False, context=run
        )
        assert len(every) == 3
        assert np.isnan(cells(every[1])).all()
        empty = make(np.full((4, 4), NAN))
        with pytest.raises(ToolError, match="no cells with data"):
            tools.split_raster_into_tiles(empty, context=run)

    def test_bands_alpha_and_colours(self, make: Maker, run: RunContext) -> None:
        image = make([[[1, 2]], [[3, 4]], [[5, 6]], [[0, 255]]], "uint8", alpha=True)
        [tile] = tools.split_raster_into_tiles(image, context=run)
        np.testing.assert_array_equal(bands(tile), [[[NAN, 2]], [[NAN, 4]], [[NAN, 6]]])
        colours = {1: (9, 8, 7, 255)}
        [tile] = tools.split_raster_into_tiles(
            make([[1]], "uint8", colours=colours), context=run
        )
        with rasterio.open(tile.path) as file:
            assert file.colormap(1)[1] == (9, 8, 7, 255)

    def test_blocks(
        self, make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_stacks, "BLOCK", 5)
        values = noise(20, 21)
        tiles = tools.split_raster_into_tiles(
            make(values), tile_size=16, overlap=3, context=run
        )
        same(tiles[-1], values[13:, 13:])

    def test_refused(self, make: Maker, run: RunContext) -> None:
        raster = make(np.ones((17, 3400)))
        with pytest.raises(ToolError, match="426 tiles, more than 200"):
            tools.split_raster_into_tiles(raster, tile_size=16, context=run)
        with pytest.raises(ToolError, match="smaller than the tiles"):
            tools.split_raster_into_tiles(raster, tile_size=16, overlap=16, context=run)


def box(x: float, y: float, width: float, height: float) -> str:
    """Return a rectangle; ``x`` and ``y`` are counted from the corner, south down."""
    west, north = X + x, Y - y
    east, south = west + width, north - height
    return (
        f"POLYGON(({west} {north}, {east} {north}, {east} {south}, {west} {south},"
        f" {west} {north}))"
    )


@pytest.mark.integration
class TestPolygons:
    values = np.arange(1, 25).reshape(4, 6)

    def test_parts_and_names(
        self, make: Maker, context: RunContext, make_vector: Callable[..., Vector]
    ) -> None:
        raster = make(self.values, "uint8")
        layer = make_vector(
            box(10, 0, 20, 20),
            f"POLYGON(({X} {Y - 20}, {X} {Y - 40}, {X + 20} {Y - 40}, {X} {Y - 20}))",
            box(900, 0, 10, 10),
            srid=32633,
        )
        first, second = tools.split_raster_by_polygons(raster, layer, context=context)
        same(first, [[2, 3], [8, 9]])
        assert corner(first) == (1, 0)
        assert first.name == f"{raster.name} 1"
        # The centres of the cells on the slanting side count as inside or not.
        found = cells(second)
        assert found[1].tolist()[0] == 19
        assert math.isnan(found[0, 1])
        assert "1 polygons without data" in log(context)
        named = tools.split_raster_by_polygons(
            raster, layer, name_field="name", context=context
        )
        assert [r.name for r in named] == ["f1", "f2"]

    def test_touched_and_holes(
        self, make: Maker, context: RunContext, make_vector: Callable[..., Vector]
    ) -> None:
        raster = make(self.values, "uint8", nodata=24)
        small = make_vector(box(12, 12, 2, 2), srid=32633)
        with pytest.raises(ToolError, match="no data in any polygon"):
            tools.split_raster_by_polygons(raster, small, context=context)
        [touched] = tools.split_raster_by_polygons(
            raster, small, all_touched=True, context=context
        )
        same(touched, [[8]])
        hole = box(0, 0, 60, 40)[:-1] + ", " + box(10, 10, 10, 10)[8:]
        [result] = tools.split_raster_by_polygons(
            raster, make_vector(hole, srid=32633), context=context
        )
        expected = self.values.astype(float)
        expected[1, 1] = expected[3, 5] = NAN
        same(result, expected)

    def test_blocks_and_images(
        self,
        make: Maker,
        context: RunContext,
        make_vector: Callable[..., Vector],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        image = make(noise(3, 9, 9), "uint8")
        layer = make_vector(f"POINT({X + 45} {Y - 45})", srid=32633)
        circle = tools.buffer(layer, distance=40, context=context)
        [whole] = tools.split_raster_by_polygons(image, circle, context=context)
        with rasterio.open(whole.path) as file:
            assert file.count == 4
        monkeypatch.setattr(_stacks, "BLOCK", 2)
        [parts] = tools.split_raster_by_polygons(image, circle, context=context)
        np.testing.assert_array_equal(bands(parts), bands(whole))
        assert 40 < np.isfinite(cells(whole)).sum() < 60

    def test_refused(
        self,
        make: Maker,
        context: RunContext,
        make_vector: Callable[..., Vector],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        raster = make(self.values)
        with pytest.raises(ToolError, match="not a polygon"):
            tools.split_raster_by_polygons(
                raster, make_vector(f"POINT({X} {Y})", srid=32633), context=context
            )
        monkeypatch.setattr(raster_tiles, "_MOST_RESULTS", 1)
        layer = make_vector(box(0, 0, 10, 10), box(0, 0, 20, 10), srid=32633)
        with pytest.raises(ToolError, match="more than 1 polygons"):
            tools.split_raster_by_polygons(raster, layer, context=context)


@pytest.mark.integration
class TestIndex:
    def test_boxes_and_fields(self, make: Maker, context: RunContext) -> None:
        first = make([[1, 2, 3]], "uint8")
        second = make(np.ones((2, 2, 1)), "int16", corner=(X + 100, Y - 100), size=20)
        layer = tools.raster_tile_index([first, second], context=context)
        assert layer.srid == 32633
        rows = read_rows(
            Workspace.of(context),
            layer,
            "number, name, columns, rows, bands, cell_width, cell_height, type, system,"
            " ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom),"
            " ST_NPoints(geom)",
        )
        assert [row[:9] for row in rows] == [
            (1, first.name, 3, 1, 1, 10, 10, "uint8", "EPSG:32633"),
            (2, second.name, 1, 2, 2, 20, 20, "int16", "EPSG:32633"),
        ]
        assert [row[9:] for row in rows] == [
            (X, Y - 10, X + 30, Y, 5),
            (X + 100, Y - 140, X + 120, Y - 100, 5),
        ]

    def test_other_systems(self, make: Maker, context: RunContext) -> None:
        """Sides that are straight in one system are bent in another."""
        first = make([[1]], srid=3857, corner=(1_600_000, 5_700_000), size=1000)
        wide = make(np.ones((1, 10)), srid=4326, corner=(10, 50), size=1)
        layer = tools.raster_tile_index([first, wide], context=context)
        rows = read_rows(
            Workspace.of(context),
            layer,
            "system, ST_NPoints(geom), ST_XMin(geom), ST_XMax(geom)",
        )
        assert layer.srid == 3857
        assert rows[1][:2] == ("EPSG:4326", 81)
        assert rows[1][2:] == pytest.approx((1_113_194.9, 2_226_389.8))

    def test_places_that_do_not_fit(self, make: Maker, context: RunContext) -> None:
        arctic = make([[1]], srid=3995, corner=(0, 0), size=1000)
        south = make(np.ones((2, 2)), srid=4326, corner=(0, -70), size=10)
        with pytest.raises(ToolError, match="system of the first raster"):
            tools.raster_tile_index([arctic, south], context=context)


# --- mosaic


class TestMosaic:
    def test_a_ramp_by_hand(self, make: Maker, run: RunContext) -> None:
        # 6 cells each, 4 of them shared: the weights in the middle row are the
        # distances to the nearest edge, 3 3 2 1 for the left and 1 2 3 3 for the right.
        left = make(np.full((9, 6), 10))
        right = make(np.full((9, 6), 20), corner=(X + 20, Y))
        found = cells(tools.seamless_mosaic([left, right], context=run))[4]
        expected = [10, 10, 50 / 4, 70 / 5, 80 / 5, 70 / 4, 20, 20]
        np.testing.assert_allclose(found, expected)
        narrow = tools.seamless_mosaic([left, right], blend=1, context=run)
        np.testing.assert_allclose(cells(narrow)[4], [10, 10, 15, 15, 15, 15, 20, 20])

    def test_cells_of_one_raster_do_not_change(
        self, make: Maker, run: RunContext
    ) -> None:
        values = noise(3, 8, 9)
        image = make(values, "uint8")
        far = make(np.full((3, 2, 2), 7), "uint8", corner=(X + 200, Y))
        result = tools.seamless_mosaic([image, far], context=run)
        np.testing.assert_array_equal(bands(result)[:, :8, :9], values)
        assert np.isnan(bands(result)[:, :, 9:20]).all()
        assert dtype_of(result) == "uint8"

    def test_brightness(self, make: Maker, run: RunContext) -> None:
        scene = noise(5, 12).astype(float)
        left = make(scene[:, :8], "float64")
        right = make(scene[:, 4:] + 30, "float64", corner=(X + 40, Y))
        result = tools.seamless_mosaic(
            [left, right], match_brightness=True, context=run
        )
        same(result, scene, rtol=1e-9, atol=1e-9)
        assert f"{right.name}: -30" in log(run)

    def test_gaps(self, make: Maker, run: RunContext) -> None:
        values = np.full((3, 5), 10.0)
        values[1, 2] = NAN
        result = tools.seamless_mosaic(
            [make(values), make(np.full((3, 5), 20))], context=run
        )
        found = cells(result)
        assert found[1, 2] == 20
        assert ((found >= 10) & (found <= 20)).all()
        nothing = tools.seamless_mosaic(
            [make(values), make(np.full((3, 5), NAN))], context=run
        )
        same(nothing, values)
        assert "has no cells with data" in log(run)

    def test_refused(self, make: Maker, run: RunContext) -> None:
        one = make([[1]])
        for others, message in (
            ([], "At least two"),
            ([make([[[1]], [[2]]])], "different numbers of bands"),
            ([make([[1]], "uint8", colours={1: (0, 0, 0, 255)})], "holds classes"),
        ):
            with pytest.raises(ToolError, match=message):
                tools.seamless_mosaic([one, *others], context=run)
        empty = make([[NAN]])
        with pytest.raises(ToolError, match="no cells with data"):
            tools.seamless_mosaic([empty, empty], context=run)


# --- border


class TestCollar:
    def scan(self) -> np.ndarray:
        image = np.full((3, 7, 8), 200)
        image[:, :2] = image[:, :, 0] = 3  # a border that is nearly black
        image[0, 0, 5] = 12
        image[:, 4, 4] = 0  # a black spot inside
        image[:, 6, 7] = 0
        image[:, 5, 6] = 0  # connected at a corner
        image[2, 3, 1] = 0  # dark in one band only
        return image

    def test_black(self, make: Maker, run: RunContext) -> None:
        image = self.scan()
        result = tools.clean_near_black_collar(make(image, "uint8"), context=run)
        empty = np.zeros((7, 8), bool)
        empty[:2] = empty[:, 0] = empty[6, 7] = empty[5, 6] = True
        np.testing.assert_array_equal(np.isnan(cells(result)), empty)
        np.testing.assert_array_equal(bands(result)[:, ~empty], image[:, ~empty])
        with rasterio.open(result.path) as file:
            assert file.count == 4
        assert f"{empty.sum()} cells" in log(run)

    def test_white_and_tolerance(self, make: Maker, run: RunContext) -> None:
        raster = make([[255, 250, 240, 90, 255]], "uint8")
        options: dict[str, Any] = {"colour": "white", "context": run}
        result = tools.clean_near_black_collar(raster, **options)
        same(result, [[NAN, NAN, NAN, 90, NAN]])
        exact = tools.clean_near_black_collar(raster, tolerance=0, **options)
        same(exact, [[NAN, 250, 240, 90, NAN]])
        deep = make([[65535, 5]], "uint16")
        same(tools.clean_near_black_collar(deep, **options), [[NAN, 5]])
        with pytest.raises(ToolError, match="White needs an image"):
            tools.clean_near_black_collar(make([[1.5]]), **options)

    def test_empty_cells_do_not_stop_it(self, make: Maker, run: RunContext) -> None:
        raster = make([[9, 9, 0, 80, 0, 80]], "uint8", nodata=9)
        result = tools.clean_near_black_collar(raster, context=run)
        # One row: every cell is at the edge of the raster.
        same(result, [[NAN, NAN, NAN, 80, NAN, 80]])

    def test_nothing_left(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="Nothing would be left"):
            tools.clean_near_black_collar(make([[1, 2]], "uint8"), context=run)


# --- canvas


class TestCanvas:
    values = np.array([[1, 2], [3, 4]])

    def test_add_and_cut(self, make: Maker, run: RunContext) -> None:
        raster = make(self.values, "uint8")
        result = tools.expand_raster_canvas(raster, north=1, east=2, context=run)
        same(result, [[NAN] * 4, [1, 2, NAN, NAN], [3, 4, NAN, NAN]])
        assert corner(result) == (0, -1)
        result = tools.expand_raster_canvas(raster, west=-1, south=1, context=run)
        same(result, [[2], [4], [NAN]])
        assert corner(result) == (1, 0)
        smaller = tools.expand_raster_canvas(raster, north=-1, context=run)
        same(smaller, [[3, 4]])

    def test_fill(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 9]], "uint8", nodata=9)
        result = tools.expand_raster_canvas(raster, west=1, fill=300, context=run)
        same(result, [[300, 1, NAN]])
        assert dtype_of(result) == "int16"
        result = tools.expand_raster_canvas(raster, east=1, fill=9, context=run)
        same(result, [[1, NAN, 9]])
        result = tools.expand_raster_canvas(raster, east=1, fill=0.5, context=run)
        same(result, [[1, NAN, 0.5]])
        moved = tools.expand_raster_canvas(
            make(self.values), west=5, east=-3, fill=7, context=run
        )
        same(moved, np.full((2, 4), 7))
        assert corner(moved) == (-5, 0)

    @pytest.mark.parametrize("fill", [None, 0])
    def test_blocks(
        self,
        make: Maker,
        run: RunContext,
        monkeypatch: pytest.MonkeyPatch,
        fill: float | None,
    ) -> None:
        monkeypatch.setattr(_stacks, "BLOCK", 3)
        values = noise(2, 7, 8) + 1
        sides = {"north": 4, "south": 2, "west": 5, "east": 1}
        result = tools.expand_raster_canvas(
            make(values, "int16"), **sides, fill=fill, context=run
        )
        expected = np.pad(
            values.astype(float),
            ((0, 0), (4, 2), (5, 1)),
            constant_values=NAN if fill is None else fill,
        )
        np.testing.assert_array_equal(bands(result), expected)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({}, "at least one side"),
            ({"north": -1, "south": -1}, "Nothing of the raster"),
            ({"east": 1_000_000, "north": 1_000_000}, "too large"),
        ],
    )
    def test_refused(
        self, make: Maker, run: RunContext, options: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.expand_raster_canvas(make(self.values), **options, context=run)

    def test_scaled_values(self, make: Maker, run: RunContext) -> None:
        raster = make([[100]], "int16", scale=0.01)
        same(tools.expand_raster_canvas(raster, east=1, context=run), [[1, NAN]])
        with pytest.raises(ToolError, match="scaled values"):
            tools.expand_raster_canvas(raster, east=1, fill=1, context=run)


def test_names_of_results(make: Maker, run: RunContext) -> None:
    raster = dataclasses.replace(make([[1]]), name="")
    [tile] = tools.split_raster_into_tiles(raster, context=run)
    assert tile.name == "Raster 1 1"
