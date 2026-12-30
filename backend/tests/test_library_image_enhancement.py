"""Image tools for brightness, contrast, sharpness and colours."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
from image_files import (
    NAN,
    Maker,
    bands,
    cells,
    dtype_of,
    file_context,
    log,
    noise,
    same,
)
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _images
from mapviewer.library._raster import Layout, open_raster

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


# --- shared rules


@pytest.mark.parametrize(
    ("dtype", "nodata", "values", "expected"),
    [
        ("uint8", None, [-5.0, 0.4, 0.6, 254.6, 300], [0, 0, 1, 255, 255]),
        ("uint8", 0, [-5.0, 0.4, 1.4, 300], [1, 1, 1, 255]),
        ("uint8", 255, [254.9, 254, 300], [254, 254, 254]),
        ("uint8", 7, [6.6, 6.4, 8], [6, 6, 8]),
        ("int16", -32768, [-1e6, 1e6], [-32767, 32767]),
        ("int64", None, [-1e30, 1e30, 5], [-(2**63), 2**63 - 1, 5]),
        ("float32", -9999, [-9999, 1], [np.nextafter(np.float32(-9999), 0), 1]),
        ("float32", None, [1e300], [np.finfo("float32").max]),
    ],
)
def test_results_are_limited_and_never_empty_by_chance(
    dtype: str, nodata: float | None, values: list[float], expected: list[float]
) -> None:
    data, valid = _images.settle(np.array([values]), Layout(dtype, nodata))
    assert data.dtype == dtype
    assert valid.all()
    assert data[0].tolist() == expected


def test_histogram_of_decimal_numbers(make: Maker, run: RunContext) -> None:
    values = np.random.default_rng(3).normal(1000, 5, (60, 50))
    values[0, :5] = NAN
    raster = make(values, "float64")
    with open_raster(raster) as reader:
        counts = _images.Histogram(reader, 1, run)
    known = values[~np.isnan(values)]
    assert counts.count == known.size
    assert (counts.low, counts.high) == pytest.approx((known.min(), known.max()))
    for share in (0, 0.02, 0.5, 0.9, 1):
        assert counts.quantile(share) == pytest.approx(
            np.quantile(known, share), abs=1e-3
        )


@pytest.mark.parametrize(
    ("text", "message"),
    [("4", "no band 4"), ("1, 1", "only once"), ("1.5", "1.5"), ("x", "x")],
)
def test_wrong_bands(make: Maker, run: RunContext, text: str, message: str) -> None:
    raster = make(noise(3, 5, 5), "uint8")
    with pytest.raises(ToolError, match=message):
        tools.decorrelation_stretch(raster, bands=text, context=run)


# --- contrast


class TestContrastStretch:
    def test_without_cutting(self, make: Maker, run: RunContext) -> None:
        raster = make([[10, 15, 20, NAN]])
        result = tools.contrast_stretch(
            raster, dark_percent=0, bright_percent=0, context=run
        )
        # The nodata value of the result is 0, so black becomes 1.
        same(result, [[1, 128, 255, NAN]])
        assert dtype_of(result) == "uint8"

    def test_cut_shares(self, make: Maker, run: RunContext) -> None:
        raster = make(np.arange(101)[None], "uint8")
        result = tools.contrast_stretch(
            raster, dark_percent=10, bright_percent=20, context=run
        )
        expected = np.rint((np.arange(101.0) - 10) / 70 * 255).clip(0, 255)
        same(result, expected[None])
        assert "10 becomes black, 80 becomes white" in log(run)

    @pytest.mark.parametrize("together", [False, True])
    def test_bands(self, make: Maker, run: RunContext, together: bool) -> None:
        raster = make([[[0, 100]], [[50, 200]]], "uint8")
        result = tools.contrast_stretch(
            raster, dark_percent=0, bright_percent=0, together=together, context=run
        )
        expected = [[[0, 128]], [[64, 255]]] if together else [[[0, 255]], [[0, 255]]]
        np.testing.assert_array_equal(bands(result), expected)

    def test_a_small_object_on_an_even_background(
        self, make: Maker, run: RunContext
    ) -> None:
        values = np.zeros((20, 20))
        values[3, 3] = 9
        same(
            tools.contrast_stretch(make(values, "int16"), context=run),
            np.where(values, 255, 0),
        )

    def test_constant_and_wrong_use(self, make: Maker, run: RunContext) -> None:
        raster = make([[7, 7]], "uint8")
        same(tools.contrast_stretch(raster, context=run), [[0, 0]])
        assert "same value everywhere" in log(run)
        with pytest.raises(ToolError, match="all cells"):
            tools.contrast_stretch(
                raster, dark_percent=60, bright_percent=40, context=run
            )


class TestEqualization:
    def test_worked_example(self, make: Maker, run: RunContext) -> None:
        # Counts 2, 1, 1: the first value gives 0, the others (3-2)/2 and (4-2)/2.
        same(
            tools.histogram_equalization(make([[5, 5, 6, 9]], "uint8"), context=run),
            [[0, 0, 128, 255]],
        )

    def test_same_as_opencv(self, make: Maker, run: RunContext) -> None:
        image = (noise(40, 30) ** 2 // 300).astype(np.uint8)
        result = tools.histogram_equalization(make(image, "uint8"), context=run)
        same(result, cv2.equalizeHist(image))

    def test_empty_cells_do_not_count(self, make: Maker, run: RunContext) -> None:
        raster = make([[5, 5, 6, 9, 200, 200]], "uint8", nodata=200)
        same(
            tools.histogram_equalization(raster, context=run),
            [[0, 0, 128, 255, NAN, NAN]],
        )

    @pytest.mark.parametrize(("dtype", "expected"), [("uint8", 7), ("float32", 0)])
    def test_constant(
        self, make: Maker, run: RunContext, dtype: str, expected: int
    ) -> None:
        raster = make([[7, 7]], dtype)
        same(tools.histogram_equalization(raster, context=run), [[expected] * 2])


class TestAdaptiveEqualization:
    @pytest.mark.parametrize(("limit", "tiles"), [(2, 8), (40, 4), (0, 2), (3, 1)])
    def test_same_as_opencv(
        self, make: Maker, run: RunContext, limit: float, tiles: int
    ) -> None:
        image = noise(512, 320, high=90).astype(np.uint8)
        image[:, 200:] += 100
        result = tools.adaptive_histogram_equalization(
            make(image, "uint8"), limit=limit, tiles=tiles, context=run
        )
        expected = cv2.createCLAHE(limit, (tiles, tiles)).apply(image)
        same(result, expected, atol=1)

    def test_even_tiles_of_empty_cells(self, make: Maker, run: RunContext) -> None:
        image = noise(64, 64, high=80)
        image[:32] = 255
        result = cells(
            tools.adaptive_histogram_equalization(
                make(image, "uint8", nodata=255), limit=0, tiles=2, context=run
            )
        )
        assert np.isnan(result[:32]).all()
        # Only the two lower tiles have cells, so a shade does not change with the row.
        for column in range(64):
            shades = image[32:, column]
            for shade in np.unique(shades):
                assert np.ptp(result[32:, column][shades == shade]) == 0
        assert np.nanmax(result) == 254  # 255 marks the empty cells

    def test_other_types_are_stretched(self, make: Maker, run: RunContext) -> None:
        image = noise(16, 16)
        image[0, :2] = 0, 255
        plain = tools.adaptive_histogram_equalization(make(image, "uint8"), context=run)
        large = make(image * 100.0 - 5000, "int16")
        result = tools.adaptive_histogram_equalization(large, context=run)
        same(result, cells(plain))
        assert dtype_of(result) == "uint8"
        assert "from -5000 to 20500 are treated as 0 to 255" in log(run)


class TestHistogramMatching:
    def test_same_ranks_get_the_same_values(self, make: Maker, run: RunContext) -> None:
        image = make([[3, 1, 2, 9]], "uint8", nodata=9)
        reference = make([[100, 3000, 200]], "uint16")
        same(
            tools.histogram_matching(image, reference, context=run),
            [[3000, 100, 200, NAN]],
        )

    def test_against_quantiles(self, make: Maker, run: RunContext) -> None:
        image, reference = noise(30, 20, seed=1), noise(25, 25, seed=2, high=100) ** 2
        result = tools.histogram_matching(
            make(image, "uint8"), make(reference, "float32"), context=run
        )
        old, place, counts = np.unique(image, return_inverse=True, return_counts=True)
        new, new_counts = np.unique(reference, return_counts=True)
        table = np.interp(
            counts.cumsum() / image.size, new_counts.cumsum() / reference.size, new
        )
        assert old.size == table.size
        same(result, table[place].reshape(image.shape), atol=0.2)
        assert dtype_of(result) == "float32"

    def test_bands(self, make: Maker, run: RunContext) -> None:
        image = make([[[1, 2]], [[2, 1]]], "uint8")
        single = make([[10, 20]], "uint8")
        result = bands(tools.histogram_matching(image, single, context=run))
        np.testing.assert_array_equal(result, [[[10, 20]], [[20, 10]]])
        other = make([[[1]], [[2]], [[3]]], "uint8")
        with pytest.raises(ToolError, match="2 bands and the reference 3"):
            tools.histogram_matching(image, other, context=run)

    def test_reference_without_data(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="no cells with data"):
            tools.histogram_matching(make([[1]]), make([[NAN]]), context=run)


class TestTones:
    @pytest.mark.parametrize(
        ("gamma", "expected"),
        [(2, [0, 128, 255]), (0.5, [0, 16, 255]), (1, [0, 64, 255])],
    )
    def test_gamma(
        self, make: Maker, run: RunContext, gamma: float, expected: list[int]
    ) -> None:
        # The square root of 64/255 is 0.501, its square 0.063.
        raster = make([[0, 64, 255]], "uint8")
        same(tools.gamma_correction(raster, gamma=gamma, context=run), [expected])

    def test_gamma_uses_the_range_of_other_types(
        self, make: Maker, run: RunContext
    ) -> None:
        raster = make([[-10, 15, 90, NAN]])
        same(
            tools.gamma_correction(raster, gamma=2, context=run),
            [[-10, 40, 90, NAN]],
        )
        same(tools.gamma_correction(make([[4, 4]]), context=run), [[4, 4]])

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({}, [0, 100, 255]),
            ({"brightness": 20}, [51, 151, 255]),
            ({"brightness": -50}, [0, 0, 128]),
            ({"contrast": 2}, [0, 72, 255]),
            ({"contrast": 0.5}, [64, 114, 191]),
            ({"contrast": 0, "brightness": 100}, [255, 255, 255]),
        ],
    )
    def test_brightness_and_contrast(
        self, make: Maker, run: RunContext, options: dict, expected: list[int]
    ) -> None:
        raster = make([[0, 100, 255]], "uint8")
        # Half values such as 72.5 and 382.5 are rounded to the even number.
        same(
            tools.brightness_and_contrast(raster, **options, context=run),
            [expected],
            atol=0.5,
        )

    def test_brightness_of_decimal_numbers(self, make: Maker, run: RunContext) -> None:
        result = tools.brightness_and_contrast(
            make([[10, 20, 30]]), brightness=10, contrast=3, context=run
        )
        same(result, [[-8, 22, 52]])

    def test_invert(self, make: Maker, run: RunContext) -> None:
        same(
            tools.invert_image(make([[0, 100, 9]], "uint8", nodata=9), context=run),
            [[255, 155, NAN]],
        )
        same(tools.invert_image(make([[-2, 0, 8]], "int16"), context=run), [[8, 6, -2]])
        # 246 would become 9, which marks empty cells.
        same(tools.invert_image(make([[246]], "uint8", nodata=9), context=run), [[8]])

    def test_invert_twice(self, make: Maker, run: RunContext) -> None:
        image = noise(3, 9, 8)
        once = tools.invert_image(make(image, "uint8"), context=run)
        np.testing.assert_array_equal(bands(once), 255 - image)
        np.testing.assert_array_equal(
            bands(tools.invert_image(once, context=run)), image
        )

    @pytest.mark.parametrize(
        ("tones", "expected"),
        [(2, [0, 0, 255, 255]), (4, [0, 85, 170, 255]), (128, [0, 100, 151, 255])],
    )
    def test_posterize(
        self, make: Maker, run: RunContext, tones: int, expected: list[int]
    ) -> None:
        raster = make([[0, 100, 150, 255]], "uint8")
        same(tools.posterize(raster, tones=tones, context=run), [expected], atol=1)

    def test_posterize_other_types(self, make: Maker, run: RunContext) -> None:
        raster = make([[0, 0.3, 0.6, 1, NAN]])
        same(tools.posterize(raster, tones=3, context=run), [[0, 0, 0.5, 1, NAN]])
        same(tools.posterize(make([[5]]), context=run), [[5]])


class TestSharpening:
    @pytest.mark.parametrize(("neighbours", "centre"), [("4", 14), ("8", 18)])
    def test_a_single_bright_cell(
        self, make: Maker, run: RunContext, neighbours: str, centre: float
    ) -> None:
        values = np.full((5, 5), 10.0)
        values[2, 2] = 11
        result = cells(
            tools.sharpen(make(values), neighbours=neighbours, amount=1, context=run)
        )
        assert result[2, 2] == pytest.approx(11 + (centre - 10))
        assert result[1, 2] == 9
        assert result[1, 1] == (10 if neighbours == "4" else 9)
        assert result[0, 0] == 10

    def test_amount_and_limits_of_the_type(self, make: Maker, run: RunContext) -> None:
        raster = make([[100, 110, 250, 250, 0]], "uint8")
        result = tools.sharpen(raster, amount=0.5, context=run)
        same(result, [[95, 45, 255, 255, 0]])

    def test_unsharp_mask(self, make: Maker, run: RunContext) -> None:
        values = noise(20, 20).astype(float)
        values[4, 4:9] = NAN
        # The same calculation with a kernel written out.
        weights = np.exp(-0.5 * (np.arange(-4, 5) / 1.0) ** 2)
        kernel = np.outer(weights, weights)
        known, filled = ~np.isnan(values), np.nan_to_num(values)
        padded, there = np.pad(filled, 4), np.pad(known, 4)
        blurred = np.array(
            [
                [
                    (padded[r : r + 9, c : c + 9] * kernel).sum()
                    / (there[r : r + 9, c : c + 9] * kernel).sum()
                    for c in range(20)
                ]
                for r in range(20)
            ]
        )
        raster = make(values)
        result = tools.unsharp_mask(raster, sigma=1, amount=2, context=run)
        same(result, values + 2 * (values - blurred), rtol=1e-5)
        result = tools.unsharp_mask(
            raster, sigma=1, amount=2, threshold=60, context=run
        )
        weak = np.abs(values - blurred) < 60
        assert weak[known].any()
        assert not weak[known].all()
        same(
            result,
            np.where(weak, values, values + 2 * (values - blurred)),
            rtol=1e-5,
        )


class TestColours:
    def test_grey_world(self, make: Maker, run: RunContext) -> None:
        raster = make([[[10, 30]], [[40, 40]], [[100, 20]]], "uint8")
        # Means 20, 40 and 60; all become 40.
        result = bands(tools.white_balance(raster, context=run))
        np.testing.assert_array_equal(result, [[[20, 60]], [[40, 40]], [[67, 13]]])
        assert "Band 3 is multiplied by 0.6667" in log(run)

    def test_white_patch(self, make: Maker, run: RunContext) -> None:
        image = [[[10, 100, 255]], [[20, 200, 255]]]
        options = {"method": "brightest is white", "context": run}
        result = tools.white_balance(make(image, "uint8"), percent=0, **options)
        np.testing.assert_array_equal(bands(result), image)
        result = tools.white_balance(make(image, "uint8"), percent=50, **options)
        np.testing.assert_array_equal(
            bands(result), [[[20, 200, 255]], [[20, 200, 255]]]
        )

    @pytest.mark.parametrize(
        ("values", "message"),
        [([[[1, 2]]], "several bands"), ([[[0, 0]], [[1, 2]]], "above 0")],
    )
    def test_white_balance_is_not_possible(
        self, make: Maker, run: RunContext, values: list, message: str
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.white_balance(make(values), context=run)

    def test_decorrelation(self, make: Maker, run: RunContext) -> None:
        random = np.random.default_rng(5)
        first = random.normal(100, 10, (50, 60))
        image = np.stack([first, first + random.normal(0, 2, first.shape), first * 9])
        image[2] += random.normal(0, 30, first.shape)
        image[1, 0, 0] = NAN
        result = bands(tools.decorrelation_stretch(make(image), spread=30, context=run))
        assert np.isnan(result[:, 0, 0]).all()
        known = result.reshape(3, -1)[:, 1:]
        assert np.corrcoef(image.reshape(3, -1)[:, 1:])[0, 1] > 0.97
        np.testing.assert_allclose(np.corrcoef(known), np.eye(3), atol=0.02)
        np.testing.assert_allclose(known.mean(axis=1), 127.5, atol=0.5)
        np.testing.assert_allclose(known.std(axis=1), 30, atol=0.5)
        # Every band still looks like itself.
        for old, new in zip(image.reshape(3, -1)[:, 1:], known, strict=True):
            assert np.corrcoef(old, new)[0, 1] > 0.5

    def test_decorrelation_of_equal_bands(self, make: Maker, run: RunContext) -> None:
        band = noise(9, 9)
        result = bands(
            tools.decorrelation_stretch(
                make([band, band, noise(9, 9, seed=2)], "uint8"),
                bands="1,2",
                context=run,
            )
        )
        assert result.shape == (2, 9, 9)
        np.testing.assert_array_equal(result[0], result[1])
        assert "exactly the same" in log(run)
        flat = make([band, np.full((9, 9), 4)], "uint8")
        with pytest.raises(ToolError, match="Band 2 has the same value"):
            tools.decorrelation_stretch(flat, context=run)
        with pytest.raises(ToolError, match="at least two"):
            tools.decorrelation_stretch(flat, bands="1", context=run)
        apart = make([[[1, NAN]], [[NAN, 1]]])
        with pytest.raises(ToolError, match="in all bands"):
            tools.decorrelation_stretch(apart, context=run)


# Red, orange, white, grey and black.
RGB = [[[255, 255, 255, 51, 0]], [[0, 128, 255, 51, 0]], [[0, 0, 255, 51, 0]]]


class TestColourSpaces:
    def test_hsv(self, make: Maker, run: RunContext) -> None:
        result = tools.colour_space_conversion(make(RGB, "uint8"), context=run)
        np.testing.assert_allclose(
            bands(result)[:, 0],
            [[0, 30.12, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0.2, 0]],
            atol=0.01,
        )
        with rasterio.open(result.path) as file:
            assert file.descriptions == ("hue", "saturation", "value")

    def test_lab(self, make: Maker, run: RunContext) -> None:
        result = tools.colour_space_conversion(
            make(RGB, "uint8"), conversion="RGB to Lab", context=run
        )
        # Published values of the CIE for sRGB red, white and black (D65).
        found = bands(result)[:, 0]
        np.testing.assert_allclose(found[:, 0], [53.24, 80.09, 67.20], atol=0.3)
        np.testing.assert_allclose(found[:, 2], [100, 0, 0], atol=0.1)
        np.testing.assert_allclose(found[:, 4], [0, 0, 0], atol=0.1)

    def test_greyscale(self, make: Maker, run: RunContext) -> None:
        options = {"conversion": "RGB to greyscale", "context": run}
        raster = make(RGB, "uint8")
        result = tools.colour_space_conversion(raster, **options)
        same(result, [[76, 151, 255, 51, 0]])
        assert dtype_of(result) == "uint8"
        swapped = tools.colour_space_conversion(raster, bands="3, 2, 1", **options)
        same(swapped, [[29, 104, 255, 51, 0]])

    @pytest.mark.parametrize("system", ["HSV", "Lab"])
    def test_there_and_back(self, make: Maker, run: RunContext, system: str) -> None:
        image = noise(3, 12, 12)
        other = tools.colour_space_conversion(
            make(image, "uint8"), conversion=f"RGB to {system}", context=run
        )
        back = tools.colour_space_conversion(
            other, conversion=f"{system} to RGB", context=run
        )
        assert dtype_of(back) == "uint8"
        np.testing.assert_allclose(bands(back), image, atol=1)

    def test_other_types_and_empty_cells(self, make: Maker, run: RunContext) -> None:
        raster = make([[[4000, 1, 0]], [[0, 0, 0]], [[0, 2000, 5]]], "uint16", nodata=1)
        value = cells(tools.colour_space_conversion(raster, context=run), 3)
        np.testing.assert_allclose(value, [[1, NAN, 0.00125]], atol=1e-6)
        value = cells(tools.colour_space_conversion(raster, white=8000, context=run), 3)
        np.testing.assert_allclose(value, [[0.5, NAN, 0.000625]], atol=1e-6)

    def test_not_possible(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="needs 3 bands"):
            tools.colour_space_conversion(make([[1]], "uint8"), context=run)
        with pytest.raises(ToolError, match="choose 3 bands"):
            tools.colour_space_conversion(make(RGB, "uint8"), bands="1,2", context=run)
        with pytest.raises(ToolError, match="black"):
            tools.colour_space_conversion(make(np.zeros((3, 2, 2))), context=run)
