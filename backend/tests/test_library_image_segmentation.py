"""Integration: image tools for objects, groups of similar cells and segments."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import (
    NAN,
    SIZE,
    Maker,
    X,
    Y,
    bands,
    cells,
    dtype_of,
    log,
    noise,
    same,
)
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import _images, image_segmentation
from mapviewer.library._raster import open_raster
from mapviewer.postgis import Workspace
from scipy import ndimage

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MASK = [
    [0, 2, 2, 0, 0, 1],
    [0, 3, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0],
    [5, 0, 7, 7, 7, 7],
]


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


@pytest.fixture
def points(make_vector: Callable[..., Vector]) -> Callable[..., Vector]:
    """Create points from columns and rows; 0.5 is the middle of the first cell."""

    def _points(*places: tuple[float, float]) -> Vector:
        texts = [f"POINT({X + x * SIZE} {Y - y * SIZE})" for x, y in places]
        return make_vector(*texts, srid=32633)

    return _points


@pytest.fixture
def box(make_vector: Callable[..., Vector]) -> Callable[..., Vector]:
    """Create a rectangle from the border columns and rows of its cells."""

    def _box(left: float, top: float, right: float, bottom: float) -> Vector:
        west, east, north, south = (
            X + left * SIZE,
            X + right * SIZE,
            Y - top * SIZE,
            Y - bottom * SIZE,
        )
        corners = [(west, north), (west, south), (east, south), (east, north)]
        text = ", ".join(f"{x} {y}" for x, y in [*corners, corners[0]])
        return make_vector(f"POLYGON(({text}))", srid=32633)

    return _box


def rows_of(context: RunContext, layer: Vector, columns: str) -> list[tuple[Any, ...]]:
    return read_rows(Workspace.of(context), layer, columns)


def discs(*circles: tuple[float, float, float], size: int = 60) -> np.ndarray:
    rows, columns = np.mgrid[:size, :size] + 0.5
    mask = np.zeros((size, size), int)
    for x, y, radius in circles:
        mask[(columns - x) ** 2 + (rows - y) ** 2 <= radius**2] = 1
    return mask


class TestComponents:
    def test_numbers(self, make: Maker, context: RunContext) -> None:
        raster = make(MASK, "uint8")
        result = tools.connected_components(raster, context=context)
        same(
            result,
            [
                [NAN, 1, 1, NAN, NAN, 2],
                [NAN, 1, NAN, NAN, 2, NAN],
                [NAN] * 6,
                [3, NAN, 4, 4, 4, 4],
            ],
        )
        assert dtype_of(result) == "int32"
        assert "4 objects" in log(context)
        apart = tools.connected_components(raster, diagonal=False, context=context)
        assert np.nanmax(cells(apart)) == 5
        large = tools.connected_components(raster, smallest=3, context=context)
        assert cells(large)[0].tolist()[1:3] == [1, 1]
        assert cells(large)[3, 5] == 2
        assert np.count_nonzero(~np.isnan(cells(large))) == 7

    def test_the_chosen_band_is_counted(self, make: Maker, context: RunContext) -> None:
        raster = make([np.zeros((4, 6)), MASK], "uint8")
        layer = tools.count_objects(raster, band=2, diagonal=False, context=context)
        assert len(rows_of(context, layer, "1")) == 5
        large = tools.count_objects(raster, band=2, smallest=3, context=context)
        assert [r[0] for r in rows_of(context, large, "cells")] == [3, 4]

    def test_no_objects(self, make: Maker, context: RunContext) -> None:
        for tool in ("connected_components", "count_objects"):
            with pytest.raises(ToolError, match="no objects"):
                tools[tool](make([[0, 0]]), context=context)
            with pytest.raises(ToolError, match="smaller than the limit"):
                tools[tool](make([[1, 0]]), smallest=2, context=context)

    def test_measures(self, make: Maker, context: RunContext) -> None:
        layer = tools.count_objects(make(MASK, "uint8"), context=context)
        rows = rows_of(
            context, layer, "ST_XMin(geom), ST_YMin(geom), cells, area, width, height"
        )
        # Columns and rows of the middle of the cells.
        expected = [
            ((1.5 + 2.5 + 1.5) / 3, (0.5 + 0.5 + 1.5) / 3, 3, 2, 2),
            (5, 1, 2, 2, 2),
            (0.5, 3.5, 1, 1, 1),
            (4, 3.5, 4, 4, 1),
        ]
        assert len(rows) == 4
        for row, (x, y, count, width, height) in zip(rows, expected, strict=True):
            assert row == pytest.approx(
                (X + x * 10, Y - y * 10, count, count * 100, width * 10, height * 10)
            )

    def test_measures_in_degrees(self, make: Maker, context: RunContext) -> None:
        raster = make(np.ones((10, 10)), srid=4326, corner=(15, 60), size=0.01)
        layer = tools.count_objects(raster, context=context)
        [(area, width, height)] = rows_of(context, layer, "area, width, height")
        # A degree of longitude has half the length at 60 degrees north.
        assert width == pytest.approx(
            0.1 * 111_412 * math.cos(math.radians(59.95)), rel=2e-3
        )
        assert height == pytest.approx(0.1 * 111_412, rel=2e-3)
        assert area == pytest.approx(width * height, rel=1e-3)


class TestWatershed:
    def test_two_discs_that_touch(self, make: Maker, context: RunContext) -> None:
        mask = discs((20, 30, 12), (41, 30, 12))
        result = cells(
            tools.watershed_segmentation(make(mask, "uint8"), context=context)
        )
        assert set(result[mask == 1]) == {1, 2}
        assert np.isnan(result[mask == 0]).all()
        # They are cut at their narrowest place, at 30.5 cells.
        assert np.nonzero(result == result[30, 20])[1].max() in (29, 30, 31)
        assert np.nonzero(result == result[30, 41])[1].min() in (29, 30, 31)
        plain = tools.connected_components(make(mask, "uint8"), context=context)
        assert np.nanmax(cells(plain)) == 1

    def test_distance(self, make: Maker, context: RunContext) -> None:
        raster = make(discs((20, 30, 12), (41, 30, 12)), "uint8")
        result = tools.watershed_segmentation(raster, distance=25, context=context)
        assert np.nanmax(cells(result)) == 1

    def test_every_object_gets_a_number(self, make: Maker, context: RunContext) -> None:
        """A small object close to a large one is not lost; a bar stays whole."""
        mask = discs((20, 20, 12))
        mask[20, 33] = 1  # a single cell beside the disc
        mask[45:50, 5:55] = 1
        result = cells(
            tools.watershed_segmentation(
                make(mask, "uint8"), distance=8, context=context
            )
        )
        assert set(result[mask == 1]) == {1, 2, 3}
        assert len(set(result[45:50, 5:55].ravel())) == 1

    def test_no_objects(self, make: Maker, context: RunContext) -> None:
        with pytest.raises(ToolError, match="no objects"):
            tools.watershed_segmentation(make([[0]]), context=context)


class TestKMeans:
    COLOURS = ((20, 30, 200), (40, 160, 50), (230, 220, 210))

    def scene(self) -> tuple[np.ndarray, np.ndarray]:
        kinds = noise(30, 40, high=3)
        image = np.array(self.COLOURS)[kinds].transpose(2, 0, 1)
        return kinds, image + noise(3, 30, 40, seed=5, high=9) - 4

    def test_groups(self, make: Maker, context: RunContext) -> None:
        kinds, image = self.scene()
        raster = make(image, "uint8")
        result = tools.k_means_colours(raster, groups=3, context=context)
        # The colours are listed from dark to bright.
        same(result, kinds + 1)
        with open_raster(result) as reader:
            assert reader.colormap is not None
            np.testing.assert_allclose(reader.colormap[2][:3], self.COLOURS[1], atol=1)
        share = 100 * np.mean(kinds == 0)
        assert f"Group 1: {share:.1f} % of the cells, mean 20" in log(context)

    def test_colours(self, make: Maker, context: RunContext) -> None:
        kinds, image = self.scene()
        result = tools.k_means_colours(
            make(image, "uint8"), groups=3, output="colours", context=context
        )
        expected = np.stack(
            [np.rint(image[:, kinds == k].mean(axis=1)) for k in range(3)]
        )
        np.testing.assert_allclose(
            bands(result), expected[kinds].transpose(2, 0, 1), atol=1
        )
        assert dtype_of(result) == "uint8"

    def test_seed_and_sample(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raster = make(noise(700, 700), "uint8")
        first = cells(tools.k_means_colours(raster, groups=6, context=context))
        again = cells(tools.k_means_colours(raster, groups=6, context=context))
        np.testing.assert_array_equal(first, again)
        other = cells(tools.k_means_colours(raster, groups=6, seed=7, context=context))
        # Another sample gives nearly the same groups.
        assert 0 < np.mean(first != other) < 0.1
        monkeypatch.setattr(_images, "BLOCK", 300)
        blocks = cells(tools.k_means_colours(raster, groups=6, context=context))
        np.testing.assert_array_equal(first, blocks)

    def test_weight_of_the_bands(self, make: Maker, context: RunContext) -> None:
        half = np.repeat([[0.0, 1.0]], 20, 0).repeat(10, 1)
        image = [half, noise(20, 20) * 100.0]
        raster = make(image)
        plain = cells(tools.k_means_colours(raster, groups=2, context=context))
        assert 0.3 < np.mean(plain == half + 1) < 0.7
        same_weight = cells(
            tools.k_means_colours(raster, groups=2, same_weight=True, context=context)
        )
        assert np.mean(same_weight == half + 1) in (0, 1)
        only = tools.k_means_colours(raster, groups=2, bands="1", context=context)
        same(only, half + 1)

    def test_fewer_colours_than_groups(self, make: Maker, context: RunContext) -> None:
        raster = make([[3, 9, 3, 9, NAN]])
        result = tools.k_means_colours(raster, context=context)
        same(result, [[1, 2, 1, 2, NAN]])
        assert "only 2 different colours" in log(context)


class TestFloodFill:
    VALUES = (
        (10, 12, 14, 50, 11),
        (10, 50, 16, 50, 11),
        (10, 50, 18, 20, 22),
        (50, 11, 50, 50, 50),
    )

    @pytest.mark.parametrize(
        ("options", "found"),
        [
            ({"difference": 4}, 5),
            ({"difference": 3.9}, 4),
            ({"difference": 2, "compare": "with the neighbour"}, 9),
            ({"difference": 12}, 11),
            ({"difference": 1, "diagonal": False}, 3),
            ({"difference": 1, "diagonal": True}, 4),
            ({"difference": 0}, 3),
            ({"difference": 1000}, 20),
        ],
    )
    def test_size_of_the_area(
        self,
        make: Maker,
        context: RunContext,
        points: Callable[..., Vector],
        options: dict[str, Any],
        found: int,
    ) -> None:
        raster = make(self.VALUES, "uint8")
        result = cells(
            tools.flood_fill(raster, points((0.5, 0.5)), **options, context=context)
        )
        assert np.count_nonzero(result == 1) == found
        assert result[0, 0] == 1

    def test_several_points(
        self, make: Maker, context: RunContext, points: Callable[..., Vector]
    ) -> None:
        raster = make(np.where(np.array(self.VALUES) == 50, NAN, self.VALUES))
        layer = points((0.5, 0.5), (0.5, 2.5), (4.5, 0.5), (3.5, 0.5), (99, 99))
        result = tools.flood_fill(raster, layer, difference=1, context=context)
        expected = np.full((4, 5), NAN)
        expected[:3, 0] = 1
        expected[:2, 4] = 3
        same(result, expected)
        assert "2 points are outside of the image or in empty cells" in log(context)
        assert "1 points are in the area of an earlier one" in log(context)
        with pytest.raises(ToolError, match="No point is on a cell"):
            tools.flood_fill(raster, points((99, 99)), context=context)

    def test_all_bands_have_to_be_similar(
        self, make: Maker, context: RunContext, points: Callable[..., Vector]
    ) -> None:
        raster = make([[[1, 1, 1]], [[5, 5, 90]], [[7, 60, 7]], [[0, 0, 0]]], "uint8")
        start = points((0.5, 0.5))
        same(tools.flood_fill(raster, start, context=context), [[1, NAN, NAN]])
        result = tools.flood_fill(raster, start, bands="1,2", context=context)
        same(result, [[1, 1, NAN]])
        with pytest.raises(ToolError, match="at most three"):
            tools.flood_fill(raster, start, bands="1,2,3,4", context=context)

    def test_large_numbers(
        self, make: Maker, context: RunContext, points: Callable[..., Vector]
    ) -> None:
        """Differences are exact although OpenCV uses 32 bit numbers."""
        raster = make([[1e9, 1e9 + 1, 1e9 + 3]], "float64")
        result = tools.flood_fill(
            raster, points((0.5, 0.5)), difference=1, context=context
        )
        same(result, [[1, 1, NAN]])

    def test_points_in_degrees(
        self,
        make: Maker,
        context: RunContext,
        make_vector: Callable[..., Vector],
    ) -> None:
        raster = make(np.eye(3) * 100, corner=(X - 15, Y + 15))
        # The central meridian is at X; the latitude is that of Y.
        layer = make_vector("POINT(15 45.1535)", srid=4326)
        result = cells(tools.flood_fill(raster, layer, context=context))
        assert np.count_nonzero(result == 1) == 1

    def test_no_points(
        self,
        make: Maker,
        context: RunContext,
        box: Callable[..., Vector],
    ) -> None:
        with pytest.raises(ToolError, match="no single points"):
            tools.flood_fill(make([[1]]), box(0, 0, 1, 1), context=context)


class TestGrabCut:
    def scene(self) -> tuple[np.ndarray, np.ndarray]:
        mask = discs((30, 28, 12)).astype(bool)
        image = np.where(mask, np.array([[[200]], [[60]], [[40]]]), 90)
        return mask, image + noise(3, 60, 60, high=20)

    @pytest.mark.parametrize("names", ["", "1", "3,1,2"])
    def test_a_disc_is_cut_out(
        self, make: Maker, context: RunContext, box: Callable[..., Vector], names: str
    ) -> None:
        mask, image = self.scene()
        result = tools.grabcut_foreground(
            make(image, "uint8"), box(14, 12, 46, 46), bands=names, context=context
        )
        assert np.mean(cells(result) == mask) > 0.99
        assert dtype_of(result) == "uint8"

    def test_rounds_seed_and_empty_cells(
        self, make: Maker, context: RunContext, box: Callable[..., Vector]
    ) -> None:
        mask, image = self.scene()
        image = image.astype(float)
        image[:, 25:28, 28:32] = NAN
        raster = make(image)
        area = box(14, 12, 46, 46)
        first = cells(tools.grabcut_foreground(raster, area, rounds=1, context=context))
        again = cells(tools.grabcut_foreground(raster, area, rounds=1, context=context))
        np.testing.assert_array_equal(first, again)
        assert np.isnan(first[25:28, 28:32]).all()
        result = cells(tools.grabcut_foreground(raster, area, seed=3, context=context))
        known = ~np.isnan(result)
        assert np.mean(result[known] == mask[known]) > 0.99

    def test_not_possible(
        self,
        make: Maker,
        context: RunContext,
        box: Callable[..., Vector],
        points: Callable[..., Vector],
    ) -> None:
        raster = make(self.scene()[1], "uint8")
        cases = (
            (box(-1, -1, 61, 61), "whole image"),
            (box(100, 100, 120, 120), "not on cells"),
            (points((3, 3)), "no polygons"),
        )
        for layer, message in cases:
            with pytest.raises(ToolError, match=message):
                tools.grabcut_foreground(raster, layer, context=context)
        with pytest.raises(ToolError, match="one band or three"):
            tools.grabcut_foreground(
                raster, box(1, 1, 9, 9), bands="1,2", context=context
            )


class TestSuperpixels:
    def test_segments_follow_the_image(self, make: Maker, context: RunContext) -> None:
        image = np.full((3, 60, 80), 50)
        image[:, :, 37:] = 200
        image[2, 30:] += 40
        image[0, :4, :4] = 0
        raster = make(image, "uint8", nodata=0)
        layer = tools.superpixels(raster, size=15, context=context)
        rows = rows_of(
            context, layer, "cells, area, ST_Area(geom), mean_1, mean_2, mean_3"
        )
        assert sum(r[0] for r in rows) == 60 * 80 - 16
        assert all(r[1] == pytest.approx(r[2]) == r[0] * 100 for r in rows)
        # No segment crosses the border between dark and bright.
        assert {round(r[4]) for r in rows} == {50, 200}
        assert 15 < len(rows) < 45
        [(together,)] = rows_of(context, layer, "ST_Area(ST_Union(geom) OVER ())")[:1]
        assert together == pytest.approx((60 * 80 - 16) * 100)

    def test_size_and_smoothness(self, make: Maker, context: RunContext) -> None:
        raster = make(ndimage.gaussian_filter(noise(60, 60) * 1.0, 2))

        def measure(**options: Any) -> tuple[int, float]:
            layer = tools.superpixels(raster, **options, context=context)
            rows = rows_of(context, layer, "ST_Perimeter(geom)")
            return len(rows), sum(r[0] for r in rows)

        assert measure(size=8)[0] > 1.5 * measure(size=20)[0]
        assert measure(smoothness=150)[1] < measure(smoothness=1)[1]

    def test_means_are_those_of_the_image(
        self, make: Maker, context: RunContext
    ) -> None:
        image = np.stack([noise(4, 4) * 10.0 - 700, noise(4, 4, seed=2) / 7])
        layer = tools.superpixels(make(image), bands="2", context=context)
        [(count, mean)] = rows_of(context, layer, "cells, mean_2")
        assert count == 16
        assert mean == pytest.approx(image[1].mean())

    def test_a_gap_cuts_segments(self, make: Maker, context: RunContext) -> None:
        image = np.full((5, 5), 9.0)
        image[2] = NAN
        layer = tools.superpixels(make(image), context=context)
        assert sorted(rows_of(context, layer, "cells, mean_1")) == [(10, 9), (10, 9)]
        with pytest.raises(ToolError, match="no cells with data"):
            tools.superpixels(make([[NAN]]), context=context)


def test_limits(
    make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(image_segmentation, "SMALLER", 50)
    raster = make(np.ones((10, 10)))
    for tool in (tools.watershed_segmentation, tools.superpixels):
        with pytest.raises(ToolError, match="too many"):
            tool(raster, context=context)
