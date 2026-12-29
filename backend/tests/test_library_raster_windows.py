"""Statistics in a moving window, checked against a slow and simple version."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import (
    NAN,
    Maker,
    brute,
    cells,
    dtype_of,
    file_context,
    log,
    noise,
    same,
)
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import raster_windows
from mapviewer.library._raster_math import footprint
from mapviewer.library.raster_windows import parse_kernel

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def field(high: int = 6) -> np.ndarray:
    """Return whole numbers with gaps, one of them larger than small windows."""
    values = noise(15, 19, high=high).astype(float)
    values[4:8, 6:12] = values[0, 3:6] = values[-1, -1] = NAN
    values[6, 9] = 3  # a cell without neighbours
    return values


def windows(
    values: np.ndarray, radius: int, shape: str, function: Callable[..., float]
) -> np.ndarray:
    def only(near: Any, down: Any, right: Any) -> float:
        if shape == "circle":
            near = near[down**2 + right**2 <= radius**2]
        return function(near)

    return brute(values, radius, only)


def most(near: np.ndarray) -> float:
    counts = Counter(near.tolist())
    return min(value for value in counts if counts[value] == max(counts.values()))


SHAPES = [(1, "square"), (2, "circle"), (3, "square"), (10, "circle")]


@pytest.mark.parametrize(("radius", "shape"), SHAPES)
@pytest.mark.parametrize(
    ("id_", "function"),
    [
        ("focal_sum", np.sum),
        ("focal_standard_deviation", np.std),
        ("focal_majority", most),
        ("focal_variety", lambda near: len(set(near.tolist()))),
        ("focal_percentile", lambda near: np.percentile(near, 90)),
    ],
)
def test_like_a_slow_version(
    make: Maker,
    run: RunContext,
    id_: str,
    function: Callable[..., float],
    radius: int,
    shape: str,
) -> None:
    values = field()
    result = tools[id_](make(values), radius=radius, shape=shape, context=run)
    expected = windows(values, radius, shape, function)
    same(result, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("function", ["focal_majority", "focal_variety"])
def test_many_values_give_the_same(
    make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch, function: str
) -> None:
    raster = make(field(), "float64")
    few = cells(tools[function](raster, radius=2, context=run))
    monkeypatch.setattr(raster_windows, "_FEW", 0)
    many = cells(tools[function](raster, radius=2, context=run))
    np.testing.assert_array_equal(few, many)


# --- sum and deviation


def test_sums_of_large_numbers_are_exact(make: Maker, run: RunContext) -> None:
    raster = make(np.full((3, 3), 4_294_967_295), "uint32")
    result = tools.focal_sum(raster, context=run)
    assert cells(result)[1, 1] == 9 * 4_294_967_295
    assert dtype_of(result) == "float64"


def test_window_larger_than_the_raster(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2], [3, NAN]])
    same(tools.focal_sum(raster, radius=100, context=run), [[6, 6], [6, NAN]])


def test_deviation_of_even_areas_next_to_large_numbers(
    make: Maker, run: RunContext
) -> None:
    values = np.full((8, 20), 0.1)
    values[:, 12:] = 1e7
    result = cells(tools.focal_standard_deviation(make(values, "float64"), context=run))
    assert (result[:, :11] == 0).all()
    # Six cells of one kind and three of the other: a third of the difference
    # times the root of 2.
    assert result[4, 11] == pytest.approx(1e7 * math.sqrt(2) / 3, rel=1e-6)


# --- classes


def test_majority_keeps_type_and_colours(make: Maker, run: RunContext) -> None:
    colours = {1: (255, 0, 0, 255), 2: (0, 255, 0, 255)}
    values = np.ones((5, 5))
    values[2, 2] = 2
    values[0, 0] = 9
    raster = make(values, "uint8", nodata=9, colours=colours)
    result = tools.focal_majority(raster, context=run)
    expected = np.ones((5, 5))
    expected[0, 0] = NAN
    same(result, expected)
    assert dtype_of(result) == "uint8"
    with raster_windows.open_raster(result) as reader:
        assert reader.colormap is not None
        assert reader.colormap[2] == (0, 255, 0, 255)
    assert "treated as amounts" not in log(run)
    tools.focal_sum(raster, context=run)
    assert "treated as amounts" in log(run)


# --- rank


@pytest.mark.parametrize("order", ["from the lowest", "from the highest"])
@pytest.mark.parametrize(
    ("rank", "radius", "shape"),
    [(1, 1, "square"), (2, 2, "circle"), (9, 1, "square"), (13, 2, "circle")],
)
def test_rank(
    make: Maker, run: RunContext, order: str, rank: int, radius: int, shape: str
) -> None:
    values = field()

    def pick(near: np.ndarray) -> float:
        ordered = sorted(near.tolist(), reverse=order == "from the highest")
        return ordered[min(rank, len(ordered)) - 1]

    result = tools.rank_filter(
        make(values), rank=rank, order=order, radius=radius, shape=shape, context=run
    )
    same(result, windows(values, radius, shape, pick))


def test_rank_larger_than_the_window(make: Maker, run: RunContext) -> None:
    raster = make(np.ones((3, 3)))
    tools.rank_filter(raster, rank=5, shape="circle", context=run)
    with pytest.raises(ToolError, match="only 5 cells"):
        tools.rank_filter(raster, rank=6, shape="circle", context=run)


@pytest.mark.parametrize(
    ("percentile", "expected"), [(0, 1), (25, 2), (62.5, 3.5), (100, 5)]
)
def test_percentiles_by_hand(
    make: Maker, run: RunContext, percentile: float, expected: float
) -> None:
    raster = make([[1, 5, 3, 4, 2]])
    result = tools.focal_percentile(
        raster, radius=2, percentile=percentile, context=run
    )
    assert cells(result)[0, 2] == expected


# --- own weights


def test_kernel_is_not_mirrored(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2, 4], [8, 16, 32], [64, 128, 256]])
    result = tools.custom_kernel(raster, weights="1 0 0; 0 0 0; 0 0 0", context=run)
    # The cell in the north-west; outside of the raster it is the cell itself.
    same(result, [[1, 2, 4], [8, 1, 2], [64, 8, 16]])


def test_kernel_like_a_slow_version(make: Maker, run: RunContext) -> None:
    values = field()
    kernel = np.array([[1, 2, 3, 0, -1], [4, 5, 0.5, 2, 2], [0, 0, 7, 1, 1]])
    text = "\n".join(", ".join(map(str, row)) for row in kernel)

    def weigh(near: Any, down: Any, right: Any) -> float:
        middle = near[(down == 0) & (right == 0)][0]
        used = np.abs(down) <= 1
        weights = kernel[down[used] + 1, right[used] + 2]
        return float((near[used] * weights).sum() + middle * (27.5 - weights.sum()))

    expected = brute(values, 2, weigh)
    raster = make(values)
    whole = tools.custom_kernel(raster, weights=text, divide_by_sum=False, context=run)
    same(whole, expected, rtol=1e-9, atol=1e-9)
    divided = tools.custom_kernel(raster, weights=text, context=run)
    same(divided, expected / 27.5, rtol=1e-9, atol=1e-9)


def test_kernel_with_the_sum_0(make: Maker, run: RunContext) -> None:
    raster = make([[1, 5, 7, NAN, 7]])
    result = tools.custom_kernel(raster, weights="-1 0 1", context=run)
    same(result, [[4, 6, 2, NAN, 0]])
    assert "sum of the weights is 0" in log(run)
    result = tools.custom_kernel(raster, weights="0.1 0.2 -0.3", context=run)
    assert np.nanmax(np.abs(cells(result))) < 3


def test_even_areas_keep_their_value(make: Maker, run: RunContext) -> None:
    raster = make(np.full((4, 5), 7), "uint8")
    result = tools.custom_kernel(raster, weights="3 -1 0; 1 1 1; 2 2 2", context=run)
    same(result, np.full((4, 5), 7), rtol=1e-12)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "enter a matrix"),
        (" ; ;", "enter a matrix"),
        ("1 1; 1 1", "no middle"),
        ("1 1 1; 1 1", "same number"),
        ("1 x 1", '"x" is not a number'),
        ("1 nan 1", "not a number"),
        ("0 0 0", "all weights are 0"),
        (" ".join(["1"] * 53), "at most 51"),
    ],
)
def test_wrong_kernels(make: Maker, run: RunContext, text: str, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        tools.custom_kernel(make([[1]]), weights=text, context=run)


def test_ways_to_write_a_kernel() -> None:
    expected = [[1, 2, 3], [-4, 0.5, 6], [0, 0, 0]]
    for text in ("1 2 3;-4 .5 6;0 0 0", "1,2,3\n-4, 0.5, 6,\n0,0,0\n"):
        assert parse_kernel(text).tolist() == expected
    assert parse_kernel("5").tolist() == [[5]]


def test_a_kernel_of_one_cell(make: Maker, run: RunContext) -> None:
    result = tools.custom_kernel(
        make([[2, NAN]]), weights="3", divide_by_sum=False, context=run
    )
    same(result, [[6, NAN]])


def test_footprint_of_a_circle() -> None:
    assert footprint(2, "circle") == [0, 1, 2, 1, 0]
