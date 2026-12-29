"""Growing, shrinking and cleaning of classes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import NAN, Maker, cells, dtype_of, file_context, log, noise, same
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library.raster_regions import grow, smooth_borders

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def slow_grow(values: Any, seeds: Any, reach: int, square: bool) -> np.ndarray:
    result = np.full(values.shape, NAN)
    places = np.argwhere(seeds)
    for row, column in np.ndindex(values.shape):
        steps = np.abs(places - (row, column))
        size = steps.max(axis=1) if square else (steps**2).sum(axis=1)
        near = size <= (reach if square else reach**2)
        if near.any():
            nearest = size == size[near].min()
            result[row, column] = min(values[tuple(p)] for p in places[nearest])
    return result


@pytest.mark.parametrize("square", [True, False])
@pytest.mark.parametrize("reach", [1, 2, 5, 30])
def test_grow_like_a_slow_version(square: bool, reach: int) -> None:
    values = noise(12, 15, high=5).astype(float)
    seeds = noise(12, 15, seed=3, high=20) == 0
    np.testing.assert_array_equal(
        grow(values, seeds, reach, square), slow_grow(values, seeds, reach, square)
    )
    nothing = np.zeros(values.shape, bool)
    assert np.isnan(grow(values, nothing, reach, square)).all()
    np.testing.assert_array_equal(grow(values, ~nothing, reach, square), values)


# --- expand and shrink


FIELD = np.array(
    [
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 5, 1, 1, 1],
        [1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 3, 1],
    ]
)


class TestExpand:
    def test_circle_and_square(self, make: Maker, run: RunContext) -> None:
        raster = make(FIELD, "uint8", nodata=0)
        circle = FIELD.astype(float)
        circle[1, 2] = circle[2, 1] = circle[2, 3] = circle[3, 2] = 5
        circle[3, 5] = NAN
        same(tools.expand_regions(raster, classes="5", context=run), circle)
        square = FIELD.astype(float)
        square[1:4, 1:4] = 5
        square[3, 5] = NAN
        result = tools.expand_regions(raster, classes="5", shape="square", context=run)
        same(result, square)
        assert dtype_of(result) == "uint8"

    def test_two_classes_meet(self, make: Maker, run: RunContext) -> None:
        raster = make([[5, 1, 1, 1, 3], [5, 1, 1, 3, 3]], "uint8")
        result = tools.expand_regions(raster, classes="5, 3", cells=2, context=run)
        # The middle of the first row is equally near to both: the lower value wins.
        same(result, [[5, 5, 3, 3, 3], [5, 5, 3, 3, 3]])

    def test_empty_cells(self, make: Maker, run: RunContext) -> None:
        raster = make([[5, 9, 9, 1]], "uint8", nodata=9)
        kept = tools.expand_regions(raster, classes="5", cells=3, context=run)
        same(kept, [[5, NAN, NAN, 5]])
        filled = tools.expand_regions(
            raster, classes="5", cells=2, fill_empty=True, context=run
        )
        same(filled, [[5, 5, 5, 1]])

    def test_colours_and_bands(self, make: Maker, run: RunContext) -> None:
        colours = {1: (255, 0, 0, 255), 5: (0, 255, 0, 255)}
        raster = make([[1, 5]], "uint8", colours=colours)
        result = tools.expand_regions(raster, classes="5", context=run)
        with rasterio.open(result.path) as file:
            assert file.colormap(1)[5] == (0, 255, 0, 255)
        two = make([[[1, 1]], [[2, 7]]], "int16")
        result = tools.expand_regions(two, classes="7", band=2, context=run)
        same(result, [[7, 7]])

    @pytest.mark.parametrize(
        ("classes", "message"),
        [("", "at least one"), ("7", "value 7"), ("x", "not a number")],
    )
    def test_wrong_classes(
        self, make: Maker, run: RunContext, classes: str, message: str
    ) -> None:
        for tool in (tools.expand_regions, tools.shrink_regions):
            with pytest.raises(ToolError, match=message):
                tool(make([[1, 2]]), classes=classes, context=run)


class TestShrink:
    def test_by_hand(self, make: Maker, run: RunContext) -> None:
        values = np.array(
            [
                [2, 2, 2, 2, 2, 2],
                [2, 7, 7, 7, 7, 9],
                [2, 7, 7, 7, 7, 9],
                [2, 7, 7, 7, 7, 9],
                [2, 2, 2, 2, 2, 2],
            ]
        )
        result = tools.shrink_regions(make(values, "uint8"), classes="7", context=run)
        expected = np.full((5, 6), 2)
        expected[1:4, 5] = 9
        expected[2, 4] = 9  # only next to 9
        expected[2, 2:4] = 7
        same(result, expected)

    def test_borders_that_stay(self, make: Maker, run: RunContext) -> None:
        # The edge of the raster, empty cells, and other chosen classes.
        values = [[7, 7, 9, 7, 7, 8, 8, 1]]
        raster = make(values, "uint8", nodata=9)
        result = tools.shrink_regions(raster, classes="7, 8", context=run)
        same(result, [[7, 7, NAN, 7, 7, 8, 1, 1]])

    def test_shrinking_everything(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2]], "uint8")
        same(tools.shrink_regions(raster, classes="1,2", context=run), [[1, 2]])
        assert "no border moves" in log(run)

    def test_expanding_the_others_is_the_same(
        self, make: Maker, run: RunContext
    ) -> None:
        raster = make(np.kron(noise(5, 6, high=4), np.ones((4, 4))), "uint8")
        for shape in ("circle", "square"):
            shrunk = tools.shrink_regions(
                raster, classes="1", cells=2, shape=shape, context=run
            )
            grown = tools.expand_regions(
                raster, classes="0,2,3", cells=2, shape=shape, context=run
            )
            np.testing.assert_array_equal(cells(shrunk), cells(grown))


# --- nibble


class TestNibble:
    def test_by_hand(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2, 3, 4, 9, 6]], "uint8", nodata=9)
        mask = make([[1, 0, 0, 5, 0, 1]], "uint8")
        same(tools.nibble(raster, mask, context=run), [[1, 1, 4, 4, NAN, 6]])
        assert "2 cells were replaced" in log(run)
        filled = cells(tools.nibble(raster, mask, fill_empty=True, context=run))
        assert filled[0, 4] in (4, 6)

    def test_nearest_like_a_slow_version(self, make: Maker, run: RunContext) -> None:
        values = noise(12, 14).astype(float)
        values[3, 4:8] = NAN
        mask = (noise(12, 14, seed=2, high=10) < 3).astype(float)
        mask[0, :3] = NAN
        result = cells(tools.nibble(make(values), make(mask), context=run))
        source = np.argwhere((mask == 1) & ~np.isnan(values))
        for row, column in np.ndindex(values.shape):
            if np.isnan(values[row, column]):
                assert np.isnan(result[row, column])
                continue
            size = ((source - (row, column)) ** 2).sum(axis=1)
            near = [values[tuple(p)] for p in source[size == size.min()]]
            assert result[row, column] in near

    def test_mask_smaller_than_the_raster(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2, 3, 4]], "int16")
        mask = make([[1, 1]], "uint8")
        same(tools.nibble(raster, mask, context=run), [[1, 2, 2, 2]])

    def test_distances_are_metres(self, make: Maker, run: RunContext) -> None:
        """Far in the north, a cell in degrees is much higher than wide."""
        values = np.full((3, 3), 9)
        values[0, 1], values[1, 0] = 1, 2
        raster = make(values, "uint8", srid=4326, corner=(15, 70), size=0.01)
        mask = make(values != 9, "uint8", srid=4326, corner=(15, 70), size=0.01)
        result = cells(tools.nibble(raster, mask, context=run))
        assert result[1, 1] == 2

    def test_scaled_band_and_type(self, make: Maker, run: RunContext) -> None:
        raster = make([[[0, 0]], [[100, 300]]], "int16", scale=0.01)
        result = tools.nibble(raster, make([[1, 0]]), band=2, context=run)
        same(result, [[1, 1]])
        assert dtype_of(result) == "int16"

    def test_nothing_left(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, NAN]])
        with pytest.raises(ToolError, match="No cell with data is left"):
            tools.nibble(raster, make([[0, 1]]), context=run)


# --- borders


class TestBoundaryClean:
    bay = np.array(
        [
            [2, 2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2, 2],
            [2, 2, 2, 1, 2, 2, 2],
            [2, 2, 2, 1, 2, 2, 2],
            [1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ]
    )

    def test_a_bay_is_closed(self, make: Maker, run: RunContext) -> None:
        closed = self.bay.copy()
        closed[2:4, 3] = 2
        for priority in ("larger area", "higher value"):
            result = tools.boundary_clean(
                make(self.bay, "uint8"), priority=priority, context=run
            )
            same(result, closed)
            assert dtype_of(result) == "uint8"
        # The class with the bay is not touched by growing the other one.
        for priority in ("smaller area", "lower value"):
            result = tools.boundary_clean(
                make(self.bay, "uint8"), priority=priority, context=run
            )
            same(result, self.bay)

    def test_both_ways(self, make: Maker, run: RunContext) -> None:
        values = np.full((12, 9), 2)
        values[6:] = 1
        values[2, 4] = 1  # a hole in 2
        values[9, 4] = 2  # and one in 1, more than two cells from the border
        raster = make(values, "uint8")
        one = values.copy()
        one[2, 4] = 2
        same(tools.boundary_clean(raster, priority="higher value", context=run), one)
        two = one.copy()
        two[9, 4] = 1
        result = tools.boundary_clean(
            raster, priority="higher value", both_ways=True, context=run
        )
        same(result, two)

    def test_empty_cells_have_no_influence(self, make: Maker, run: RunContext) -> None:
        values = self.bay.astype(float)
        values[0:3, 0:3] = NAN
        result = cells(
            tools.boundary_clean(make(values), priority="higher value", context=run)
        )
        assert np.isnan(result[0:3, 0:3]).all()
        assert (result[1:3, 3] == 2).all()

    def test_same_as_closing_a_mask(self) -> None:
        """With two classes, this is the usual closing of the higher one."""
        from scipy import ndimage

        mask = ndimage.binary_opening(noise(30, 33, high=2), np.ones((1, 2)))
        window = np.ones((3, 3))
        grown = ndimage.binary_dilation(mask, window)
        closed = ndimage.binary_erosion(grown, window, border_value=1)
        ranks = smooth_borders(np.where(mask, 2, 1))
        np.testing.assert_array_equal(ranks == 2, closed)
