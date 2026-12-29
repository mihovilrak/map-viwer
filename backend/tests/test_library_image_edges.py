"""Image tools for edges and other changes of the brightness."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from image_files import NAN, Maker, cells, dtype_of, file_context, log, noise, same
from mapviewer import RunContext, ToolError, library, tools
from scipy import ndimage

library.load()
INNER = (slice(1, -1), slice(1, -1))


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


class TestCanny:
    def test_same_as_opencv(self, make: Maker, run: RunContext) -> None:
        image = ndimage.gaussian_filter(noise(80, 70).astype(float), 3) * 6 - 640
        image = image.clip(0, 255).astype(np.uint8)
        result = cells(
            tools.canny_edges(
                make(image, "uint8"), weak=8, strong=20, smoothing=0, context=run
            )
        )
        # OpenCV's limits are four times the height of a sharp step.
        expected = cv2.Canny(image, 32, 80, L2gradient=True) > 0
        inner = (slice(8, -8), slice(8, -8))
        assert expected[inner].sum() > 100
        assert (result[inner] != expected[inner]).mean() < 0.01

    @pytest.mark.parametrize(("strong", "found"), [(49, True), (50, True), (51, False)])
    def test_the_limit_is_the_height_of_a_step(
        self, make: Maker, run: RunContext, strong: float, found: bool
    ) -> None:
        values = np.full((10, 10), 100)
        values[:, 5:] = 150
        result = cells(
            tools.canny_edges(
                make(values, "uint8"), strong=strong, smoothing=0, context=run
            )
        )
        assert set(np.nonzero(result)[1]) <= {4, 5}
        assert (result.sum() >= 8) == found
        assert (
            dtype_of(tools.canny_edges(make(values, "uint8"), context=run)) == "uint8"
        )

    def test_weak_edges_continue_strong_ones(
        self, make: Maker, run: RunContext
    ) -> None:
        values = np.full((40, 20), 100)
        values[:20, 10:], values[20:, 10:] = 160, 130
        alone = np.full((40, 20), 100)
        alone[:, 10:] = 130
        options = {"strong": 50, "smoothing": 0, "context": run}
        both = cells(tools.canny_edges(make(values, "uint8"), weak=20, **options))
        assert both[2:-2].sum() >= 36
        strong = cells(tools.canny_edges(make(values, "uint8"), weak=50, **options))
        assert strong[24:].sum() == 0
        assert strong[2:18].sum() >= 16
        only = cells(tools.canny_edges(make(alone, "uint8"), weak=20, **options))
        assert only.sum() == 0

    def test_smoothing_removes_noise(self, make: Maker, run: RunContext) -> None:
        values = 100.0 + noise(40, 40, high=60)
        values[:, 20:] += 100
        raster = make(values, "uint8")
        rough = cells(tools.canny_edges(raster, smoothing=0, context=run))
        smooth = cells(tools.canny_edges(raster, smoothing=3, strong=20, context=run))
        assert rough.sum() > 200
        assert 30 < smooth[:, 17:23].sum() == smooth.sum() < 60

    def test_other_types_and_gaps(self, make: Maker, run: RunContext) -> None:
        values = np.zeros((20, 20))
        values[:, 10:] = 0.02
        values[5:9, 2:6] = NAN
        result = cells(tools.canny_edges(make(values), context=run))
        assert np.isnan(result[5:9, 2:6]).all()
        assert np.nansum(result[:, :7]) == 0  # none around the gap
        assert np.nansum(result[1:-1, 8:12]) >= 18
        assert "from 0 to 0.02 are treated as 0 to 255" in log(run)

    def test_wrong_limits(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="above"):
            tools.canny_edges(make([[1]]), weak=9, strong=8, context=run)


class TestGradients:
    @pytest.mark.parametrize("tool", ["sobel_gradient", "scharr_gradient"])
    def test_a_plane(self, make: Maker, run: RunContext, tool: str) -> None:
        rows, columns = np.mgrid[:6, :7]
        # 3 more per cell to the east, 4 less per cell to the south.
        raster = make(3.0 * columns - 4 * rows + 1000)
        expected = {
            "strength": 5,
            "to the east": 3,
            "to the north": 4,
            "direction": np.degrees(np.arctan2(3, 4)),
        }
        for output, value in expected.items():
            result = cells(tools[tool](raster, output=output, context=run))
            np.testing.assert_allclose(result[INNER], value, rtol=1e-5)
        # At the western edge, half of the change to the east is known.
        east = cells(tools[tool](raster, output="to the east", context=run))
        np.testing.assert_allclose(east[1:-1, 0], 1.5)

    @pytest.mark.parametrize(
        ("tool", "function", "total"),
        [("sobel_gradient", cv2.Sobel, 8), ("scharr_gradient", cv2.Scharr, 32)],
    )
    def test_same_as_opencv(
        self, make: Maker, run: RunContext, tool: str, function, total: int
    ) -> None:
        image = noise(15, 16).astype(float)
        east = function(image, cv2.CV_64F, 1, 0) / total
        north = -function(image, cv2.CV_64F, 0, 1) / total
        raster = make(image, "uint8")
        result = cells(tools[tool](raster, output="to the north", context=run))
        np.testing.assert_allclose(result[INNER], north[INNER], rtol=1e-6)
        result = cells(tools[tool](raster, context=run))
        np.testing.assert_allclose(
            result[INNER], np.hypot(east, north)[INNER], rtol=1e-6
        )

    @pytest.mark.parametrize("angle", [0, 45, 90, 200, 359])
    def test_directions(self, make: Maker, run: RunContext, angle: int) -> None:
        rows, columns = np.mgrid[:5, :5]
        bearing = np.radians(angle)
        values = columns * np.sin(bearing) - rows * np.cos(bearing)
        result = cells(
            tools.scharr_gradient(make(values), output="direction", context=run)
        )
        apart = (result[INNER] - angle + 180) % 360 - 180
        np.testing.assert_allclose(apart, 0, atol=1e-3)

    def test_even_areas_and_gaps(self, make: Maker, run: RunContext) -> None:
        raster = make([[5, 5, 5], [5, NAN, 5], [5, 5, 5]])
        expected = np.array([[0, 0, 0], [0, NAN, 0], [0, 0, 0]])
        same(tools.sobel_gradient(raster, context=run), expected)
        result = tools.sobel_gradient(raster, output="direction", context=run)
        assert np.isnan(cells(result)).all()


class TestLaplacian:
    @pytest.mark.parametrize(("neighbours", "total"), [("4", 4), ("8", 8)])
    def test_a_spot(
        self, make: Maker, run: RunContext, neighbours: str, total: int
    ) -> None:
        values = np.full((5, 5), 7)
        values[2, 2] = 10
        result = cells(
            tools.laplacian(make(values, "uint8"), neighbours=neighbours, context=run)
        )
        assert result[2, 2] == -3 * total
        assert result[1, 2] == 3
        assert result[1, 1] == (3 if neighbours == "8" else 0)
        assert result[0, 0] == 0

    def test_same_as_opencv(self, make: Maker, run: RunContext) -> None:
        image = noise(12, 12).astype(float)
        result = cells(tools.laplacian(make(image), context=run))
        np.testing.assert_allclose(
            result[INNER], cv2.Laplacian(image, cv2.CV_64F)[INNER]
        )

    def test_smoothing(self, make: Maker, run: RunContext) -> None:
        image = noise(40, 40).astype(float)
        smooth = tools.gaussian_blur(make(image, "float64"), sigma=1.5, context=run)
        expected = cells(tools.laplacian(smooth, context=run))
        same(
            tools.laplacian(make(image, "float64"), smoothing=1.5, context=run),
            expected,
            atol=1e-6,
        )


class TestDifferenceOfGaussians:
    @pytest.mark.parametrize("small", [0, 1])
    def test_same_as_scipy(self, make: Maker, run: RunContext, small: float) -> None:
        image = noise(40, 40).astype(float)
        result = cells(
            tools.difference_of_gaussians(
                make(image), small_sigma=small, large_sigma=2.5, context=run
            )
        )
        fine = ndimage.gaussian_filter(image, small, truncate=4) if small else image
        expected = fine - ndimage.gaussian_filter(image, 2.5, truncate=4)
        inner = (slice(11, -11), slice(11, -11))
        np.testing.assert_allclose(result[inner], expected[inner], atol=1e-3)

    def test_wrong_order(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="above the small"):
            tools.difference_of_gaussians(
                make([[1]]), small_sigma=2, large_sigma=2, context=run
            )
