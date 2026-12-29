"""Image tools against noise, speckle, stripes, gaps and haze."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import scipy.signal
from image_files import (
    NAN,
    Maker,
    bands,
    brute,
    cells,
    dtype_of,
    file_context,
    log,
    noise,
    same,
)
from mapviewer import RunContext, ToolError, library, tools

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def with_gaps(*shape: int) -> np.ndarray:
    """Return random values with some empty cells."""
    values = noise(*shape).astype(float)
    values[noise(*shape, seed=9) < 30] = NAN
    return values


class TestBlur:
    @pytest.mark.parametrize("radius", [1, 3])
    def test_box(self, make: Maker, run: RunContext, radius: int) -> None:
        values = with_gaps(12, 14)
        result = tools.box_blur(make(values), radius=radius, context=run)
        same(result, brute(values, radius, lambda v, *_: v.mean()), rtol=1e-6)

    def test_box_rounds_whole_numbers(self, make: Maker, run: RunContext) -> None:
        # Means 0.5, 2 and 3: the half is rounded to the even number.
        raster = make([[0, 1, 5, 1]], "uint8")
        same(tools.box_blur(raster, context=run), [[0, 2, 2, 3]])

    def test_a_window_larger_than_the_image(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2], [3, 6]])
        same(tools.box_blur(raster, radius=100, context=run), [[3, 3], [3, 3]])

    @pytest.mark.parametrize("sigma", [0.5, 1])
    def test_gaussian(self, make: Maker, run: RunContext, sigma: float) -> None:
        values = with_gaps(12, 14)

        def mean(near: np.ndarray, down: np.ndarray, right: np.ndarray) -> float:
            weights = np.exp(-(down**2 + right**2) / (2 * sigma**2))
            return (near * weights).sum() / weights.sum()

        result = tools.gaussian_blur(make(values), sigma=sigma, context=run)
        same(result, brute(values, math.ceil(4 * sigma), mean), rtol=1e-5)

    @pytest.mark.parametrize("dtype", ["uint8", "uint16", "float64"])
    @pytest.mark.parametrize("radius", [1, 2, 3])
    def test_median(
        self, make: Maker, run: RunContext, radius: int, dtype: str
    ) -> None:
        values = with_gaps(15, 16)
        factor = 100 if dtype == "uint16" else 1
        stored = np.where(np.isnan(values), 255, np.minimum(values, 254)) * factor
        raster = make(stored, dtype, nodata=255 * factor)
        result = tools.median_blur(raster, radius=radius, context=run)
        expected = brute(cells(raster), radius, lambda v, *_: np.median(v))
        same(result, expected if dtype == "float64" else np.rint(expected), atol=0.01)

    def test_median_removes_single_cells(self, make: Maker, run: RunContext) -> None:
        values = np.full((7, 8), 10)
        values[:, 4:] = 200
        spoiled = values.copy()
        spoiled[2, 2], spoiled[5, 6] = 255, 0
        same(tools.median_blur(make(spoiled, "uint8"), context=run), values)


class TestEdgeKeepingFilters:
    def test_bilateral_same_as_opencv(self, make: Maker, run: RunContext) -> None:
        image = noise(3, 20, 22).astype("float32")
        result = tools.bilateral_filter(
            make(image), radius=2, difference=90, sigma=1.5, context=run
        )
        pixels = np.moveaxis(image, 0, -1).copy()
        expected = np.moveaxis(cv2.bilateralFilter(pixels, 5, 90, 1.5), -1, 0)
        inner = (slice(None), slice(2, -2), slice(2, -2))
        np.testing.assert_allclose(bands(result)[inner], expected[inner], rtol=1e-3)

    def test_bilateral_defaults(self, make: Maker, run: RunContext) -> None:
        raster = make(with_gaps(9, 9))
        given = tools.bilateral_filter(
            raster, radius=2, difference=10, sigma=1, context=run
        )
        low, high = np.nanmin(cells(raster)), np.nanmax(cells(raster))
        usual = tools.bilateral_filter(raster, radius=2, context=run)
        assert f"Difference: {(high - low) / 10:g}" in log(run)
        same(
            tools.bilateral_filter(
                raster, radius=2, difference=(high - low) / 10, sigma=1, context=run
            ),
            cells(usual),
        )
        assert not np.allclose(cells(given), cells(usual), equal_nan=True)

    @pytest.mark.parametrize(
        ("tool", "options"),
        [
            ("bilateral_filter", {"difference": 30}),
            ("non_local_means", {"difference": 20, "search": 4}),
        ],
    )
    def test_noise_goes_and_edges_stay(
        self, make: Maker, run: RunContext, tool: str, options: dict[str, Any]
    ) -> None:
        clean = np.full((30, 30), 50.0)
        clean[:, 15:] = 200
        noisy = clean + np.random.default_rng(1).normal(0, 8, clean.shape)
        result = cells(tools[tool](make(noisy), **options, context=run))
        assert (result - clean).std() < 0.45 * (noisy - clean).std()
        # A box blur would give about 125 beside the edge.
        np.testing.assert_allclose(result[:, 14:16], clean[:, 14:16], atol=15)

    @pytest.mark.parametrize(
        ("strength", "patch", "search"), [(80, 1, 2), (40, 2, 1), (150, 1, 3)]
    )
    def test_non_local_means_by_hand(
        self, make: Maker, run: RunContext, strength: float, patch: int, search: int
    ) -> None:
        values = with_gaps(9, 10)
        side = 2 * patch + 1
        wide = np.pad(values, patch, constant_values=NAN)

        def around(row: int, column: int) -> np.ndarray:
            return wide[row : row + side, column : column + side]

        expected = np.full(values.shape, NAN)
        for row, column in np.argwhere(~np.isnan(values)):
            total = weights = 0.0
            for r in range(max(0, row - search), min(9, row + search + 1)):
                for c in range(max(0, column - search), min(10, column + search + 1)):
                    if not np.isnan(values[r, c]):
                        apart = np.nanmean((around(r, c) - around(row, column)) ** 2)
                        weight = math.exp(-apart / strength**2)
                        total += weight * values[r, c]
                        weights += weight
            expected[row, column] = total / weights
        result = tools.non_local_means(
            make(values), difference=strength, patch=patch, search=search, context=run
        )
        same(result, expected, rtol=1e-5)

    def test_wiener_same_as_scipy(self, make: Maker, run: RunContext) -> None:
        image = noise(20, 24).astype(float)
        result = cells(
            tools.wiener_filter(make(image, "float64"), noise=60, context=run)
        )
        expected = scipy.signal.wiener(image, 5, noise=60**2)
        np.testing.assert_allclose(result[2:-2, 2:-2], expected[2:-2, 2:-2])

    def test_wiener_estimates_the_noise(self, make: Maker, run: RunContext) -> None:
        image = with_gaps(12, 12)
        raster = make(image, "float64")
        usual = tools.wiener_filter(raster, radius=1, context=run)
        variances = brute(image, 1, lambda v, *_: v.var())
        level = math.sqrt(np.nanmean(variances))
        assert f"Noise of band 1: {level:.4g}" in log(run)
        given = tools.wiener_filter(raster, radius=1, noise=level, context=run)
        same(usual, cells(given), rtol=1e-9)
        same(tools.wiener_filter(raster, noise=0, context=run), image)


class TestSpeckle:
    @pytest.mark.parametrize("looks", [1, 8])
    def test_lee_by_hand(self, make: Maker, run: RunContext, looks: float) -> None:
        values = with_gaps(12, 12)

        def lee(near: np.ndarray, down: np.ndarray, right: np.ndarray) -> float:
            own = near[(down == 0) & (right == 0)][0]
            mean, relative = near.mean(), near.var() / near.mean() ** 2
            return mean + max(0, 1 - 1 / looks / relative) * (own - mean)

        result = tools.lee_speckle_filter(
            make(values), radius=2, looks=looks, context=run
        )
        same(result, brute(values, 2, lee), rtol=1e-5)

    @pytest.mark.parametrize("damping", [0.5, 5])
    def test_frost_by_hand(self, make: Maker, run: RunContext, damping: float) -> None:
        values = with_gaps(12, 12)

        def frost(near: np.ndarray, down: np.ndarray, right: np.ndarray) -> float:
            relative = near.var() / near.mean() ** 2
            weights = np.exp(-damping * relative * np.hypot(down, right))
            return (near * weights).sum() / weights.sum()

        result = tools.frost_speckle_filter(
            make(values), radius=2, damping=damping, context=run
        )
        same(result, brute(values, 2, frost), rtol=1e-5)

    @pytest.mark.parametrize("tool", ["lee_speckle_filter", "frost_speckle_filter"])
    def test_decibels_and_zeros(self, make: Maker, run: RunContext, tool: str) -> None:
        with pytest.raises(ToolError, match="decibels"):
            tools[tool](make([[-12.5, -8]]), context=run)
        same(tools[tool](make(np.zeros((4, 4))), context=run), np.zeros((4, 4)))

    @pytest.mark.parametrize("tool", ["lee_speckle_filter", "frost_speckle_filter"])
    def test_speckle_is_reduced(self, make: Maker, run: RunContext, tool: str) -> None:
        speckle = np.random.default_rng(2).exponential(100, (40, 40))
        result = cells(tools[tool](make(speckle), context=run))
        assert result.mean() == pytest.approx(100, rel=0.1)
        assert result.std() < 0.6 * speckle.std()


class TestMeanShift:
    def test_similar_colours_become_one(self, make: Maker, run: RunContext) -> None:
        image = noise(3, 20, 24, high=8) + 60
        image[:, :, 12:] += 100
        result = bands(
            tools.mean_shift_filter(make(image, "uint8"), radius=4, context=run)
        )
        for half in (slice(0, 12), slice(12, 24)):
            assert np.ptp(result[:, :, half], axis=(1, 2)).max() <= 4
            assert result[:, :, half].mean() == pytest.approx(
                image[:, :, half].mean(), abs=1
            )

    def test_the_difference_decides(self, make: Maker, run: RunContext) -> None:
        raster = make([[50, 50, 60, 60]] * 4, "uint8")
        result = tools.mean_shift_filter(raster, difference=5, context=run)
        same(result, [[50, 50, 60, 60]] * 4)
        result = cells(tools.mean_shift_filter(raster, difference=30, context=run))
        assert np.ptp(result) < 10

    def test_the_radius_decides_who_is_seen(self, make: Maker, run: RunContext) -> None:
        # Similar values that are three cells apart, with others between them.
        values = np.full((1, 30), 200)
        values[0, 14], values[0, 17] = 50, 60
        raster = make(values, "uint8")
        same(tools.mean_shift_filter(raster, radius=1, context=run), values)
        far = cells(tools.mean_shift_filter(raster, radius=4, context=run))
        assert far[0, 14] == far[0, 17] == 55

    def test_choice_of_bands(self, make: Maker, run: RunContext) -> None:
        raster = make(noise(4, 6, 6), "uint8", names=("a", "b", "c", "d"))
        with pytest.raises(ToolError, match="at most three"):
            tools.mean_shift_filter(raster, context=run)
        result = tools.mean_shift_filter(raster, bands="4, 2", context=run)
        assert bands(result).shape[0] == 2
        flat = tools.mean_shift_filter(raster, bands="4,2", difference=1, context=run)
        np.testing.assert_allclose(bands(flat), bands(raster)[[3, 1]], atol=1)


class TestStripes:
    @pytest.mark.parametrize("direction", ["rows", "columns"])
    def test_a_slope_with_stripes(
        self, make: Maker, run: RunContext, direction: str
    ) -> None:
        rows, columns = np.mgrid[:60, :50]
        clean = 100.0 + rows + 2 * columns
        striped = clean + np.where(rows % 6 == 2, 12, 0) - 2
        empty = (rows > 20) & (rows < 24) & (columns < 9)
        striped[empty] = NAN
        if direction == "columns":
            clean, striped = clean.T, striped.T
        raster = make(striped, "float64")
        result = cells(
            tools.remove_stripes(raster, direction=direction, width=6, context=run)
        )
        assert (np.isnan(result) == np.isnan(striped)).all()
        left = result - clean
        assert np.nanstd(left) < 0.4 * np.nanstd(striped - clean)
        inner = left[15:45] if direction == "rows" else left[:, 15:45]
        assert np.nanstd(inner) < 0.05 * np.nanstd(striped - clean)
        other = "rows" if direction == "columns" else "columns"
        same(
            tools.remove_stripes(raster, direction=other, context=run),
            striped,
            atol=1.5,
        )

    def test_without_stripes_nothing_changes(
        self, make: Maker, run: RunContext
    ) -> None:
        rows, columns = np.mgrid[:40, :30]
        plane = 5.0 * rows - 3 * columns + 500
        same(tools.remove_stripes(make(plane, "float64"), context=run), plane)
        same(tools.remove_stripes(make([[3, 9, 27]]), context=run), [[3, 9, 27]])

    def test_an_object_is_no_stripe(self, make: Maker, run: RunContext) -> None:
        values = np.full((30, 40), 50)
        values[10:14, 5:14] = 250
        same(tools.remove_stripes(make(values, "uint8"), context=run), values)

    def test_a_wide_change_is_kept(self, make: Maker, run: RunContext) -> None:
        wave = 100 + 20 * np.sin(np.arange(200) / 200 * 2 * np.pi)
        raster = make(np.repeat(wave[:, None], 5, 1))
        kept = cells(tools.remove_stripes(raster, width=3, context=run))
        assert np.abs(kept[:, 0] - wave).max() < 0.3
        lost = cells(tools.remove_stripes(raster, width=100, context=run))
        assert np.abs(lost[:, 0] - wave).max() > 5


class TestInpainting:
    @pytest.mark.parametrize("method", ["Telea", "Navier-Stokes"])
    def test_a_slope(self, make: Maker, run: RunContext, method: str) -> None:
        rows, columns = np.mgrid[:20, :20]
        clean = 1000.0 + 2 * rows + 3 * columns
        spoiled = clean.copy()
        spoiled[5:15, 9:11] = NAN
        result = cells(tools.inpaint_gaps(make(spoiled), method=method, context=run))
        there = ~np.isnan(spoiled)
        np.testing.assert_array_equal(result[there], clean[there])
        np.testing.assert_allclose(result, clean, atol=4)
        assert "20 cells were repaired" in log(run)

    def test_methods_and_radius_differ(self, make: Maker, run: RunContext) -> None:
        spoiled = noise(20, 20).astype(float)
        spoiled[8:12, 4:16] = NAN
        raster = make(spoiled)
        results = [
            cells(tools.inpaint_gaps(raster, **options, context=run))
            for options in ({}, {"radius": 8}, {"method": "Navier-Stokes"})
        ]
        assert not np.allclose(results[0], results[1])
        assert not np.allclose(results[0], results[2])

    def test_damaged_cells_and_large_gaps(self, make: Maker, run: RunContext) -> None:
        image = np.full((2, 12, 12), 80)
        image[:, 3, 2:9] = 0  # a scratch
        image[0, 8, 8] = 0  # dark in one band only
        image[:, :, 10:] = 255  # an empty border
        raster = make(image, "uint8", nodata=255)
        result = bands(
            tools.inpaint_gaps(raster, damaged_value=0, largest=10, context=run)
        )
        expected = image.astype(float)
        expected[:, 3, 2:9] = 80
        expected[:, :, 10:] = NAN
        np.testing.assert_array_equal(result, expected)
        assert "48 cells are in gaps that are too large" in log(run)
        filled = bands(tools.inpaint_gaps(raster, largest=24, context=run))
        assert np.isfinite(filled).all()
        assert (filled[:, 3, 2:9] == 0).all()

    def test_nothing_to_go_by(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="damaged value"):
            tools.inpaint_gaps(make([[0, 0]]), damaged_value=0, context=run)
        with pytest.raises(ToolError, match="no cells with data"):
            tools.inpaint_gaps(
                make([[0, NAN]], nodata=NAN), damaged_value=0, context=run
            )
        same(tools.inpaint_gaps(make([[1, 2]], "uint8"), context=run), [[1, 2]])


class TestHaze:
    def scene(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a clear image, and the same with haze that lets 60 % through."""
        clear = noise(3, 60, 90, high=200).astype(float)
        clear[noise(60, 90, seed=4) % 3, *np.mgrid[:60, :90]] = 0
        haze = np.array([200, 210, 220.0])[:, None, None]
        hazy = 0.6 * clear + 0.4 * haze
        hazy[:, :, :6] = haze  # the sky
        return clear, hazy

    def test_a_known_haze_is_removed(self, make: Maker, run: RunContext) -> None:
        clear, hazy = self.scene()
        # White and black fix the range of decimal numbers.
        hazy[:, 0, -1], hazy[:, 1, -1] = 0, 255
        result = bands(
            tools.haze_removal(make(hazy), strength=1, radius=2, context=run)
        )
        far = (slice(None), slice(4, 56), slice(40, 80))
        np.testing.assert_allclose(result[far], clear[far], atol=4)
        assert "Colour of the haze: 200, 210, 220" in log(run)

    def test_strength(self, make: Maker, run: RunContext) -> None:
        clear, hazy = self.scene()
        far = (slice(None), slice(4, 56), slice(40, 80))
        errors = [
            np.abs(
                bands(
                    tools.haze_removal(
                        make(hazy, "uint8"), strength=s, radius=2, context=run
                    )
                )
                - clear
            )[far].mean()
            for s in (1, 0.8, 0.3)
        ]
        assert errors[0] < errors[1] < errors[2] < np.abs(hazy - clear)[far].mean()

    def test_radius(self, make: Maker, run: RunContext) -> None:
        """A bright roof is taken for haze if the window is smaller than the roof."""
        image = noise(3, 60, 60, high=60)
        image[:, 25:35, 25:35] = 220
        image[:, :, :6] = 255  # the real haze
        raster = make(image, "uint8")
        small, large = (
            bands(tools.haze_removal(raster, radius=radius, context=run))
            for radius in (2, 10)
        )
        roof = (slice(None), slice(27, 33), slice(27, 33))
        assert np.abs(large[roof] - 220).mean() < np.abs(small[roof] - 220).mean()

    def test_bands(self, make: Maker, run: RunContext) -> None:
        raster = make(noise(4, 9, 9), "uint8", names=("b", "g", "r", "n"))
        result = tools.haze_removal(raster, bands="1,2,3", context=run)
        assert bands(result).shape[0] == 3
        assert dtype_of(result) == "uint8"
        with pytest.raises(ToolError, match="at least two bands"):
            tools.haze_removal(raster, bands="1", context=run)
