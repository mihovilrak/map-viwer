"""Image tools for texture and for waves."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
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

library.load()
STEPS = {
    "east-west": [(0, 1)],
    "north-south": [(1, 0)],
    "north-east": [(-1, 1)],
    "south-east": [(1, 1)],
}


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def matrix_measures(
    level: np.ndarray, steps: list[tuple[int, int]], distance: int
) -> dict[str, float]:
    """Count the pairs in a window one by one, and calculate Haralick's measures."""
    size = 8
    counts = np.zeros((size, size))
    height, width = level.shape
    for row in range(height):
        for column in range(width):
            for down, right in steps:
                r, c = row + down * distance, column + right * distance
                if 0 <= r < height and 0 <= c < width:
                    a, b = level[row, column], level[r, c]
                    if not (np.isnan(a) or np.isnan(b)):
                        counts[int(a), int(b)] += 1
                        counts[int(b), int(a)] += 1
    p = counts / counts.sum()
    i, j = np.mgrid[:size, :size]
    mean = (i * p).sum()
    variance = ((i - mean) ** 2 * p).sum()
    return {
        "contrast": ((i - j) ** 2 * p).sum(),
        "dissimilarity": (abs(i - j) * p).sum(),
        "homogeneity": (p / (1 + (i - j) ** 2)).sum(),
        "correlation": ((i - mean) * (j - mean) * p).sum() / variance,
        "energy": (p * p).sum(),
        "entropy": -(p[p > 0] * np.log(p[p > 0])).sum(),
    }


class TestCoOccurrence:
    @pytest.mark.parametrize(
        ("direction", "distance"),
        [
            ("east-west", 1),
            ("north-south", 2),
            ("north-east", 1),
            ("south-east", 2),
            ("all", 1),
            ("all", 3),
        ],
    )
    def test_against_counted_pairs(
        self, make: Maker, run: RunContext, direction: str, distance: int
    ) -> None:
        values = noise(9, 10).astype(float)
        values[4, 5] = values[3, 3] = NAN
        raster = make(
            np.where(np.isnan(values), 255, np.minimum(values, 254)),
            "uint8",
            nodata=255,
        )
        steps = STEPS.get(direction) or [s for v in STEPS.values() for s in v]
        level = np.floor(cells(raster) / 255 * 8)
        for row, column in ((4, 4), (1, 1), (7, 8)):
            near = level[max(0, row - 2) : row + 3, max(0, column - 2) : column + 3]
            for measure, value in matrix_measures(near, steps, distance).items():
                result = cells(
                    tools.texture_co_occurrence(
                        raster,
                        measure=measure,
                        radius=2,
                        levels=8,
                        distance=distance,
                        direction=direction,
                        context=run,
                    )
                )
                assert result[row, column] == pytest.approx(value, abs=1e-5), measure
                assert np.isnan(result[4, 5])

    @pytest.mark.parametrize(
        ("measure", "value"),
        [
            ("contrast", 0),
            ("dissimilarity", 0),
            ("homogeneity", 1),
            ("correlation", 1),
            ("energy", 1),
            ("entropy", 0),
        ],
    )
    def test_even_images_and_single_cells(
        self, make: Maker, run: RunContext, measure: str, value: float
    ) -> None:
        for raster in (make(np.full((5, 5), 9), "uint8"), make([[NAN, 4, NAN]])):
            result = cells(
                tools.texture_co_occurrence(raster, measure=measure, context=run)
            )
            assert set(result[~np.isnan(result)]) == {value}

    def test_furrows_depend_on_the_direction(
        self, make: Maker, run: RunContext
    ) -> None:
        furrows = np.tile([0, 255], (12, 6))
        for direction, contrast in (("east-west", 225), ("north-south", 0)):
            result = tools.texture_co_occurrence(
                make(furrows, "uint8"), direction=direction, context=run
            )
            same(result, np.full((12, 12), contrast))

    def test_window_and_distance(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="larger radius"):
            tools.texture_co_occurrence(make([[1]]), radius=1, distance=3, context=run)


class TestLocalBinaryPattern:
    def test_codes(self, make: Maker, run: RunContext) -> None:
        # Clockwise from the east: 9, 1, 5, 8, 2, 7, 5, 3.
        raster = make([[7, 5, 3], [2, 5, 9], [8, 5, 1]], "uint8")
        result = cells(tools.local_binary_pattern(raster, kind="codes", context=run))
        assert result[1, 1] == 1 + 4 + 8 + 32 + 64

    @pytest.mark.parametrize(
        ("values", "kind"),
        [
            ([[1, 1, 1], [1, 5, 1], [1, 1, 1]], 0),
            ([[9, 9, 9], [9, 5, 9], [9, 9, 9]], 8),
            ([[5, 5, 5], [5, 5, 5], [5, 5, 5]], 8),
            ([[9, 9, 9], [1, 5, 1], [1, 1, 1]], 3),
            ([[1, 1, 9], [1, 5, 9], [1, 1, 9]], 3),
            ([[9, 1, 9], [1, 5, 1], [1, 1, 1]], 9),
        ],
    )
    def test_kinds(self, make: Maker, run: RunContext, values: list, kind: int) -> None:
        result = cells(tools.local_binary_pattern(make(values), context=run))
        assert result[1, 1] == kind

    def test_light_and_turning_make_no_difference(
        self, make: Maker, run: RunContext
    ) -> None:
        image = noise(12, 12, high=50)
        first = cells(tools.local_binary_pattern(make(image, "uint8"), context=run))
        brighter = make(image * 4 + 30, "uint8")
        same(tools.local_binary_pattern(brighter, context=run), first)
        turned = tools.local_binary_pattern(make(np.rot90(image), "uint8"), context=run)
        same(turned, np.rot90(first))

    def test_radius_and_gaps(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 0, 5, NAN, 7, 3, NAN]])
        options = {"kind": "codes", "context": run}
        result = tools.local_binary_pattern(raster, radius=2, **options)
        # Missing neighbours count. Only 5 and 7 have a lower one, in the west (16).
        same(result, [[255, 255, 239, NAN, 239, 255, NAN]])
        assert dtype_of(result) == "int16"
        assert (
            dtype_of(tools.local_binary_pattern(make([[1, 2]], "uint8"), **options))
            == "uint8"
        )


def waves(length: float, direction: float, height: float, *shape: int) -> np.ndarray:
    """Return waves whose crests run in a compass direction."""
    rows, columns = np.mgrid[: shape[0], : shape[1]]
    angle = math.radians(direction)
    across = columns * math.cos(angle) + rows * math.sin(angle)
    return 100 + height * np.cos(2 * np.pi * across / length)


class TestGabor:
    @pytest.mark.parametrize("direction", [0, 30, 90, 135])
    def test_strength_is_the_height_of_the_waves(
        self, make: Maker, run: RunContext, direction: float
    ) -> None:
        image = waves(8, direction, 20, 50, 50)
        inner = (slice(16, -16), slice(16, -16))
        raster = make(image)
        result = cells(
            tools.gabor_filter(raster, direction=direction, wavelength=8, context=run)
        )
        np.testing.assert_allclose(result[inner], 20, rtol=0.03)
        shown = cells(
            tools.gabor_filter(raster, direction=direction, output="waves", context=run)
        )
        np.testing.assert_allclose(shown[inner], image[inner] - 100, atol=0.6)
        other = (direction + 90) % 180
        across = cells(tools.gabor_filter(raster, direction=other, context=run))
        assert across[inner].max() < 1
        longer = cells(
            tools.gabor_filter(raster, direction=direction, wavelength=16, context=run)
        )
        assert longer[25, 25] < 5


class TestSpectrum:
    def test_a_wave(self, make: Maker, run: RunContext) -> None:
        # 5 waves across 40 columns, so 8 cells long.
        image = waves(8, 0, 12, 30, 40)
        result = cells(
            tools.fourier_spectrum(
                make(image), values="height", soft_edges=False, context=run
            )
        )
        expected = np.zeros((30, 40))
        expected[15, [15, 25]] = 12
        np.testing.assert_allclose(result, expected, atol=1e-4)
        assert "Waves of 8 cells in the direction 90 degrees with a height of 12" in (
            log(run)
        )

    @pytest.mark.parametrize("direction", [20, 70, 160])
    def test_direction_and_soft_edges(
        self, make: Maker, run: RunContext, direction: int
    ) -> None:
        image = waves(10, direction, 12, 100, 100)
        image[:9, :9] = NAN
        result = tools.fourier_spectrum(make(image), context=run)
        found = re.search(r"Waves of ([\d.]+) cells in the direction (\d+)", log(run))
        assert found
        assert float(found[1]) == pytest.approx(10, rel=0.1)
        # The waves follow each other at a right angle to their crests.
        assert (int(found[2]) - direction - 90 + 90) % 180 - 90 == pytest.approx(
            0, abs=4
        )
        assert cells(result).max() == pytest.approx(math.log10(1 + 12), abs=0.1)
        # Fading out keeps the energy near the wave.
        hard = tools.fourier_spectrum(make(image), soft_edges=False, context=run)
        assert np.median(cells(result)) < np.median(cells(hard))

    def test_an_even_image(self, make: Maker, run: RunContext) -> None:
        same(
            tools.fourier_spectrum(make(np.full((5, 6), 1e6)), context=run),
            np.zeros((5, 6)),
            atol=1e-6,
        )
        assert "no waves" in log(run)


class TestPassFilters:
    @pytest.mark.parametrize(
        ("limit", "length", "share"),
        [
            ("soft", 20, 0.5),
            ("soft", 10, 2.0**-4),
            ("soft", 40, 2.0**-0.25),
            ("medium", 20, 0.5),
            ("medium", 10, 1 / 17),
            ("medium", 40, 16 / 17),
            ("sharp", 10, 0),
            ("sharp", 40, 1),
        ],
    )
    def test_shares_of_waves(
        self, make: Maker, run: RunContext, limit: str, length: int, share: float
    ) -> None:
        # Whole and mirrored waves, so that the edges have no influence.
        phase = (np.arange(120) + 0.5) * 2 * np.pi / length
        image = np.tile(50 + 10 * np.cos(phase), (6, 1))
        raster = make(image, "float64")
        options = {"wavelength": 20, "limit": limit, "context": run}
        low = cells(tools.low_pass_filter(raster, **options))
        np.testing.assert_allclose(low, 50 + share * (image - 50), atol=1e-6)
        high = cells(tools.high_pass_filter(raster, **options))
        np.testing.assert_allclose(high, (1 - share) * (image - 50), atol=1e-6)

    def test_types_and_bands(self, make: Maker, run: RunContext) -> None:
        image = noise(2, 20, 20)
        raster = make(image, "uint8")
        low = tools.low_pass_filter(raster, wavelength=5, context=run)
        high = tools.high_pass_filter(raster, wavelength=5, context=run)
        assert (dtype_of(low), dtype_of(high)) == ("uint8", "float32")
        np.testing.assert_allclose(bands(low) + bands(high), image, atol=0.51)
        assert bands(high).std() < bands(raster).std()

    def test_a_band_without_data(self, make: Maker, run: RunContext) -> None:
        raster = make([[[1, 2]], [[NAN, NAN]]])
        with pytest.raises(ToolError, match="no cells with data"):
            tools.low_pass_filter(raster, context=run)
