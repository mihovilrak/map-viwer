"""Image tools for shapes in masks and images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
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
from mapviewer.library import _images
from scipy import ndimage

library.load()

INSIDE = {
    "square": lambda down, right, _radius: np.full(down.shape, True),
    "circle": lambda down, right, radius: down**2 + right**2 <= radius**2,
    "cross": lambda down, right, _radius: (down == 0) | (right == 0),
}


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def mask(*rows: str) -> np.ndarray:
    """Read a drawing: ``#`` is 1, ``.`` is 0 and ``x`` is empty (9)."""
    return np.array([[".#".find(c) if c != "x" else 9 for c in row] for row in rows])


def drawn(values: np.ndarray) -> list[str]:
    """Turn cells back into a drawing."""
    return [
        "".join("x" if np.isnan(v) else ".#"[int(v)] for v in row) for row in values
    ]


def with_gaps() -> np.ndarray:
    values = noise(14, 13).astype(float)
    values[noise(14, 13, seed=9) < 30] = NAN
    return values


# --- images


@pytest.mark.parametrize("shape", ["square", "circle", "cross"])
@pytest.mark.parametrize("radius", [1, 2])
def test_against_simple_loops(
    make: Maker, run: RunContext, shape: str, radius: int
) -> None:
    values = with_gaps()

    def pick(source: np.ndarray, function) -> np.ndarray:
        return brute(
            source,
            radius,
            lambda v, down, right: function(v[INSIDE[shape](down, right, radius)]),
        )

    lowest, highest = pick(values, np.min), pick(values, np.max)
    opened, closed = pick(lowest, np.max), pick(highest, np.min)
    expected = {
        "erode": lowest,
        "dilate": highest,
        "open": opened,
        "close": closed,
        "morphological_gradient": highest - lowest,
        "top_hat": values - opened,
        "black_hat": closed - values,
    }
    raster = make(values, "int32", nodata=-1)
    raster = make(np.where(np.isnan(values), -1, values), "int32", nodata=-1)
    for tool, result in expected.items():
        same(tools[tool](raster, radius=radius, shape=shape, context=run), result)


def test_shapes_in_a_mask(make: Maker, run: RunContext) -> None:
    raster = make(
        mask(
            "........#",
            "..####...",
            "..####...",
            "..##.#...",
            "..####...",
            ".........",
            ".........",
        ),
        "uint8",
    )
    eroded = drawn(cells(tools.erode(raster, context=run)))
    assert eroded == ["." * 9] * 7
    crossed = drawn(cells(tools.erode(raster, shape="cross", context=run)))
    assert crossed[2] == "...#....."
    assert "".join(crossed).count("#") == 1
    closed = drawn(cells(tools.close(raster, context=run)))
    assert closed[3] == "..####..."
    assert closed[0][8] == "#"
    opened = drawn(cells(tools.open(raster, context=run)))
    # The object is not three cells wide anywhere without its hole.
    assert opened == ["." * 9] * 7


def test_all_bands_and_colours_are_kept(make: Maker, run: RunContext) -> None:
    image = noise(3, 9, 9)
    result = bands(tools.dilate(make(image, "uint8"), context=run))
    for old, new in zip(image, result, strict=True):
        np.testing.assert_array_equal(
            new, ndimage.maximum_filter(old, 3, mode="nearest")
        )
    colours = {0: (0, 0, 0, 255), 1: (255, 0, 0, 255)}
    raster = make(mask("..#..") * 1, "uint8", colours=colours)
    result = tools.dilate(raster, context=run)
    with _images.open_raster(result) as reader:
        assert reader.colormap is not None
        assert reader.colormap[1] == (255, 0, 0, 255)
    same(result, [[0, 1, 1, 1, 0]])
    with pytest.raises(ToolError, match="holds classes"):
        tools.top_hat(raster, context=run)


@pytest.mark.parametrize(
    ("dtype", "low", "high", "wanted"),
    [
        ("uint8", 0, 255, "uint8"),
        ("int16", -32768, 32767, "float32"),
        ("uint16", 0, 65535, "uint16"),
        ("int32", -(2**31), 2**31 - 1, "float64"),
    ],
)
def test_differences_fit_their_type(
    make: Maker, run: RunContext, dtype: str, low: int, high: int, wanted: str
) -> None:
    raster = make([[low, high, low, low]], dtype)
    result = tools.morphological_gradient(raster, context=run)
    assert dtype_of(result) == wanted
    same(result, [[high - low] * 3 + [0]])


def test_zero_is_not_taken_for_empty(make: Maker, run: RunContext) -> None:
    """The input marks empty cells with 0, which is the usual result."""
    raster = make([[5, 5, 5, 0, 5]], "uint8", nodata=0)
    for tool in (tools.top_hat, tools.black_hat, tools.morphological_gradient):
        same(tool(raster, context=run), [[0, 0, 0, NAN, 0]])


def test_uneven_light_is_removed(make: Maker, run: RunContext) -> None:
    light = np.repeat(np.arange(0, 60, 2.0)[:, None], 30, 1)
    image = light.copy()
    image[10, 10], image[20, 20] = image[10, 10] + 30, image[20, 20] - 30
    bright = cells(tools.top_hat(make(image), radius=2, context=run))
    dark = cells(tools.black_hat(make(image), radius=2, context=run))
    assert (bright[10, 10], dark[20, 20]) == (30, 30)
    bright[10, 10] = dark[20, 20] = 0
    inner = slice(4, -4)
    assert max(bright[inner].max(), dark[inner].max()) == 0


# --- masks

RINGS = (
    "#.......x",
    ".####.##x",
    ".#..#.#.x",
    ".#.x#.##x",
    ".####...x",
    "....#.#.x",
    "...#.#..x",
    "....#...x",
    "........x",
)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            {},
            [
                "#.......x",
                ".####.##x",
                ".####.#.x",
                ".####.##x",
                ".####...x",
                "....#.#.x",
                "...###..x",
                "....#...x",
                "........x",
            ],
        ),
        (
            {"diagonal": False},
            [
                "#.......x",
                ".####.##x",
                ".####.#.x",
                ".####.##x",
                ".####...x",
                "....#.#.x",
                "...#.#..x",
                "....#...x",
                "........x",
            ],
        ),
        (
            {"largest": 3},
            [
                "#.......x",
                ".####.##x",
                ".#..#.#.x",
                ".#.x#.##x",
                ".####...x",
                "....#.#.x",
                "...###..x",
                "....#...x",
                "........x",
            ],
        ),
    ],
)
def test_fill_holes(
    make: Maker, run: RunContext, options: dict, expected: list[str]
) -> None:
    raster = make(mask(*RINGS), "uint8", nodata=9)
    result = cells(tools.fill_mask_holes(raster, **options, context=run))
    assert drawn(result) == expected


def test_fill_holes_like_scipy(make: Maker, run: RunContext) -> None:
    values = (noise(40, 40, high=100) < 62).astype(int)
    result = tools.fill_mask_holes(make(values * 7, "int16"), context=run)
    same(result, ndimage.binary_fill_holes(values))
    assert dtype_of(result) == "uint8"


def test_a_mask_whose_background_is_empty(make: Maker, run: RunContext) -> None:
    raster = make(mask("....", ".###", ".#.#", ".###", "...."), "uint8", nodata=0)
    result = cells(tools.fill_mask_holes(raster, context=run))
    assert drawn(result) == ["xxxx", "x###", "x#.#".replace(".", "#"), "x###", "xxxx"]


def test_remove_small_objects(make: Maker, run: RunContext) -> None:
    values = [[5, 5, 0, 0, 7], [0, 0, 6, 0, 0], [2, 0, 0, 0, 3], [2, 2, 2, 0, 3]]
    raster = make(values, "int16")
    result = tools.remove_small_objects(raster, smallest=3, context=run)
    same(result, [[5, 5, 0, 0, 0], [0, 0, 6, 0, 0], [2, 0, 0, 0, 0], [2, 2, 2, 0, 0]])
    assert "2 of 4 objects removed" in log(run)
    result = tools.remove_small_objects(raster, smallest=3, diagonal=False, context=run)
    same(result, [[0] * 5, [0] * 5, [2, 0, 0, 0, 0], [2, 2, 2, 0, 0]])
    same(
        tools.remove_small_objects(raster, smallest=2, context=run),
        np.where(np.array(values) == 7, 0, values),
    )


def test_removed_objects_where_zero_means_empty(make: Maker, run: RunContext) -> None:
    raster = make([[5, 5, 0, 9]], "uint8", nodata=0)
    result = tools.remove_small_objects(raster, smallest=2, context=run)
    same(result, [[5, 5, NAN, NAN]])


def test_band_of_a_mask(make: Maker, run: RunContext) -> None:
    raster = make([[[1, 0]], [[0, 1]]], "uint8")
    same(tools.fill_mask_holes(raster, band=2, context=run), [[0, 1]])
    with pytest.raises(ToolError, match="no band 3"):
        tools.fill_mask_holes(raster, band=3, context=run)


class TestSkeleton:
    @pytest.mark.parametrize("method", ["Zhang-Suen", "Guo-Hall"])
    def test_a_bar_becomes_a_line(
        self, make: Maker, run: RunContext, method: str
    ) -> None:
        values = np.zeros((11, 30), int)
        values[3:8, 4:26] = 1
        result = cells(
            tools.skeletonize(make(values, "uint8"), method=method, context=run)
        )
        rows, columns = np.nonzero(result)
        middle = (columns > 7) & (columns < 22)
        assert set(rows[middle]) == {5}
        assert np.count_nonzero(middle) == 14
        assert values[rows, columns].all()

    @pytest.mark.parametrize("method", ["Zhang-Suen", "Guo-Hall"])
    def test_objects_stay_connected_and_thin(
        self, make: Maker, run: RunContext, method: str
    ) -> None:
        values = ndimage.gaussian_filter(noise(80, 80).astype(float), 3) > 127
        result = cells(
            tools.skeletonize(make(values, "uint8"), method=method, context=run)
        ).astype(bool)
        eight = np.ones((3, 3))
        labels, count = ndimage.label(values, eight)
        assert ndimage.label(result, eight)[1] == count
        assert set(labels[result]) == set(range(1, count + 1))
        assert result.sum() < 0.3 * values.sum()

    def test_methods_differ(self, make: Maker, run: RunContext) -> None:
        values = ndimage.gaussian_filter(noise(60, 60).astype(float), 2) > 127
        raster = make(values, "uint8")
        first = cells(tools.skeletonize(raster, context=run))
        second = cells(tools.skeletonize(raster, method="Guo-Hall", context=run))
        assert (first != second).any()

    def test_small_objects_and_the_edge(self, make: Maker, run: RunContext) -> None:
        raster = make(mask("##..#x", "##...x", "......", "######"), "uint8", nodata=9)
        result = drawn(cells(tools.skeletonize(raster, context=run)))
        assert result[0].count("#") + result[1].count("#") == 2
        assert result[0][4] == "#"
        assert result[0][5] == result[1][5] == "x"
        assert result[3] == "######"

    def test_no_objects(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="no objects"):
            tools.skeletonize(make(np.zeros((3, 3))), context=run)


def test_numbers_of_objects_follow_the_rows() -> None:
    values = noise(50, 60, high=100) < 45
    for diagonal in (False, True):
        labels, boxes = _images.components(values, diagonal)
        shape = np.ones((3, 3)) if diagonal else None
        expected, count = ndimage.label(values, shape)
        assert count == len(boxes)
        # Both number the objects by their first cell.
        np.testing.assert_array_equal(labels, expected)
        assert boxes[:, 4].tolist() == np.bincount(labels.ravel())[1:].tolist()
