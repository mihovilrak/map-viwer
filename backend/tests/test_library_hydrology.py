"""Hydrology without a database: hollows, directions, lengths and stream sections."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, bands, cells, dtype_of, file_context, log, same
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _flow_math as flow
from mapviewer.library import _flow_paths as paths

library.load()

STEPS = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1)}
STEPS |= {16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
INF = math.inf


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def quiet(_share: float) -> None:
    pass


def rough(seed: int = 3, rows: int = 14, columns: int = 17) -> np.ndarray:
    """Return heights with many hollows, level cells, and gaps."""
    values = np.random.default_rng(seed).integers(0, 30, (rows, columns)).astype(float)
    values[5:7, 8:10] = values[0, 0] = NAN
    values[9:12, 3:7] = 4
    return values


def filled(values: np.ndarray) -> np.ndarray:
    """Fill hollows by repeating until nothing changes."""
    padded = np.pad(values, 1, constant_values=NAN)
    level = np.where(np.isnan(padded), -INF, INF)
    changed = True
    while changed:
        changed = False
        for row, column in np.ndindex(values.shape):
            if np.isnan(values[row, column]):
                continue
            near = level[row : row + 3, column : column + 3]
            best = max(values[row, column], min(near.min(), INF))
            if best < level[row + 1, column + 1]:
                level[row + 1, column + 1] = best
                changed = True
    return np.where(np.isnan(values), NAN, level[1:-1, 1:-1])


def walk(codes: np.ndarray, start: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Follow the water cell by cell."""
    way = [start]
    while True:
        row, column = way[-1]
        step = STEPS.get(int(codes[row, column]))
        if step is None:
            return way
        row, column = row + step[0], column + step[1]
        if not (0 <= row < codes.shape[0] and 0 <= column < codes.shape[1]):
            return way
        if np.isnan(codes[row, column]):
            return way
        way.append((row, column))


def metres(way: list[tuple[int, ...]]) -> float:
    return sum(10 * math.dist(a, b) for a, b in itertools.pairwise(way))


# --- hollows


def test_breach_by_hand(make: Maker, run: RunContext) -> None:
    """A hollow behind a dam; the lowest edge is in the east."""
    values = [
        [9, 9, 9, 9, 9, 9],
        [9, 3, 4, 8, 6, 2],
        [9, 9, 9, 9, 9, 9],
    ]
    result = tools.breach_depressions(make(values), context=run)
    expected = np.array(values, float)
    expected[1, 2:5] = 3
    same(result, expected)
    assert "1 channels were cut through 3 cells, up to 5 deep" in log(run)


def test_breach_goes_on_to_the_edge(make: Maker, run: RunContext) -> None:
    """If nothing outside is lower, the edge itself is cut."""
    result = tools.breach_depressions(
        make([[9, 9, 9], [9, 1, 7], [9, 9, 9]]), context=run
    )
    same(result, [[9, 9, 9], [9, 1, 1], [9, 9, 9]])
    gap = tools.breach_depressions(
        make([[9, 9, 9, 9], [9, 1, 7, NAN], [9, 9, 9, 9]]), context=run
    )
    same(gap, [[9, 9, 9, 9], [9, 1, 1, NAN], [9, 9, 9, 9]])


@pytest.mark.parametrize("seed", range(6))
def test_nothing_is_dammed_after_a_breach(
    make: Maker, run: RunContext, seed: int
) -> None:
    values = rough(seed)
    result = cells(tools.breach_depressions(make(values, "float64"), context=run))
    np.testing.assert_array_equal(filled(result), result)
    known = ~np.isnan(values)
    assert (np.isnan(result) == ~known).all()
    assert (result[known] <= values[known]).all()
    assert result[known].min() == values[known].min()


def test_limits_cut_only_what_they_allow(make: Maker, run: RunContext) -> None:
    """Two hollows: one needs a cut of 3 over 1 cell, one of 1 over 3 cells."""
    values = np.full((5, 6), 20.0)
    values[1, 4:6] = [5, 8]
    values[3, 1:6] = [6, 7, 7, 7, 2]
    raster = make(values)

    def result(**settings: Any) -> np.ndarray:
        return cells(tools.breach_depressions(raster, context=run, **settings))

    deep, long = values.copy(), values.copy()
    deep[1, 5] = 5
    long[3, 2:5] = 6
    np.testing.assert_array_equal(result(maximum_depth=2), long)
    np.testing.assert_array_equal(result(maximum_length=2), deep)
    np.testing.assert_array_equal(result(maximum_depth=0), values)
    assert "2 hollows were left as they are" in log(run)
    np.testing.assert_array_equal(
        result(maximum_depth=3, maximum_length=3), np.minimum(deep, long)
    )


@pytest.mark.parametrize("values", [[[4.0]], [[1, 0, 2]], np.full((4, 4), 7)])
def test_nothing_to_breach(make: Maker, run: RunContext, values: Any) -> None:
    same(tools.breach_depressions(make(values), context=run), values)


def test_types_and_empty_rasters(make: Maker, run: RunContext) -> None:
    raster = make(np.full((3, 3), 4_000_000_001), "uint32")
    assert dtype_of(tools.breach_depressions(raster, context=run)) == "float64"
    empty = make(np.full((3, 3), NAN))
    for tool in ("breach_depressions", "flow_direction_d_infinity", "identify_sinks"):
        with pytest.raises(ToolError, match="no cells with data"):
            tools[tool](empty, context=run)


# --- direction


@pytest.mark.parametrize("degrees", [0, 20, 45, 77, 90, 135, 200, 300, 359])
def test_direction_on_a_plane(make: Maker, run: RunContext, degrees: float) -> None:
    """The water of a plane flows exactly downhill, at any angle."""
    row, column = np.indices((7, 8)) * 10.0
    east, north = math.sin(math.radians(degrees)), math.cos(math.radians(degrees))
    heights = 500 - 0.25 * (east * column - north * row)
    result = bands(
        tools.flow_direction_d_infinity(make(heights, "float64"), context=run)
    )
    inner = result[:, 1:-1, 1:-1]
    away = (inner[0] - degrees + 180) % 360 - 180
    np.testing.assert_allclose(away, 0, atol=1e-4)
    np.testing.assert_allclose(inner[1], math.degrees(math.atan(0.25)), rtol=1e-5)


def test_direction_with_oblong_cells() -> None:
    """Cells of 30 m to the north and 10 m to the east."""
    row, column = np.indices((5, 5))
    for degrees in (10, 33, 60):
        east, north = math.sin(math.radians(degrees)), math.cos(math.radians(degrees))
        heights = -0.1 * (east * column * 10 - north * row * 30)
        angle, slope = paths.any_direction(heights, 30, 10, quiet)
        assert angle[2, 2] == pytest.approx(degrees)
        assert slope[2, 2] == pytest.approx(0.1)


def test_direction_by_hand(make: Maker, run: RunContext) -> None:
    """The steepest triangle: 4 lower in the east, 5 lower in the south-east."""
    values = [[50, 50, 50], [50, 20, 16], [50, 50, 15]]
    result = bands(tools.flow_direction_d_infinity(make(values), context=run))
    # In the triangle, the ground falls by 4 to the east and by 1 to the south.
    assert result[0, 1, 1] == pytest.approx(90 + math.degrees(math.atan(1 / 4)))
    assert result[1, 1, 1] == pytest.approx(
        math.degrees(math.atan(math.hypot(4, 1) / 10))
    )


def test_direction_in_hollows_and_at_the_edge(make: Maker, run: RunContext) -> None:
    values = [[9, 9, 9, 9], [9, 2, 5, 1], [9, 9, 9, 9]]
    result = bands(tools.flow_direction_d_infinity(make(values), context=run))
    # The hollow is filled to 5 and level there; then it goes down to 1.
    assert result[:, 1, 1].tolist() == [90, 0]
    assert result[0, 1, 2] == 90
    assert np.isnan(result[0, 1, 3])
    assert result[1, 1, 3] == 0


def test_direction_in_degrees(make: Maker, run: RunContext) -> None:
    """The result is in metres: cells are half as wide 60 degrees north."""
    row, column = np.indices((30, 30))
    raster = make(
        1000 - row - column, "float64", srid=4326, corner=(15, 60), size=0.001
    )
    result = bands(tools.flow_direction_d_infinity(raster, context=run))
    middle = result[0, result.shape[1] // 2, result.shape[2] // 2]
    # 1 m down in 55.8 m to the east and in 111.4 m to the south.
    assert middle == pytest.approx(90 + math.degrees(math.atan(55.8 / 111.4)), abs=3)


# --- along streams


@pytest.fixture
def network(make: Maker, run: RunContext) -> tuple[Any, np.ndarray, Any, np.ndarray]:
    """Directions and streams of rough ground."""
    direction = tools.flow_direction_d8(make(rough(5, 25, 28), "float64"), context=run)
    water = tools.flow_accumulation(direction, context=run)
    streams = tools.stream_network(water, limit=6, context=run)
    return direction, cells(direction), streams, cells(streams) == 1


def inflows(codes: np.ndarray, marks: np.ndarray, place: tuple[int, ...]) -> list[Any]:
    """Return the stream cells that flow into a cell."""
    return [
        tuple(other)
        for other in np.argwhere(marks).tolist()
        if walk(codes, tuple(other))[1:2] == [place]
    ]


def test_shreve_by_hand(make: Maker, run: RunContext) -> None:
    direction = make([[1, 4, 16], [1, 4, 16], [1, 4, NAN], [NAN, 0, NAN]])
    streams = make([[1, 1, 1], [1, 1, 0], [0, 1, 0], [0, 1, 0]], "uint8")
    result = tools.stream_order_shreve(streams, direction, context=run)
    same(result, [[1, 2, 1], [1, 3, NAN], [NAN, 3, NAN], [NAN, 3, NAN]])
    assert "Highest order: 3" in log(run)


def test_shreve_like_a_slow_version(
    run: RunContext, network: tuple[Any, np.ndarray, Any, np.ndarray]
) -> None:
    """Count the sources whose water comes through a cell."""
    direction, codes, streams, marks = network
    expected = np.zeros(codes.shape)
    for row, column in np.argwhere(marks).tolist():
        if not inflows(codes, marks, (row, column)):
            for place in walk(codes, (row, column)):
                expected[place] += 1
    result = cells(tools.stream_order_shreve(streams, direction, context=run))
    np.testing.assert_array_equal(np.nan_to_num(result), expected)
    assert expected.max() > 3


def test_sections_by_hand(make: Maker, run: RunContext) -> None:
    direction = make([[1, 4, 16], [1, 4, 16], [1, 4, NAN], [NAN, 0, NAN]])
    streams = make([[1, 1, 1], [1, 1, 0], [0, 1, 0], [0, 1, 0]], "uint8")
    result = tools.stream_links(streams, direction, context=run)
    # Two sources and one below meet; the cell of a junction starts a new section.
    same(result, [[1, 2, 3], [4, 5, NAN], [NAN, 5, NAN], [NAN, 5, NAN]])
    assert "5 sections" in log(run)
    codes = np.nan_to_num(cells(direction), nan=flow.NO_FLOW).astype(np.uint8)
    _, following = paths.sections(codes, cells(streams) > 0, quiet)
    assert following.tolist() == [0, 2, 5, 2, 5, 0]


def test_sections_like_a_slow_version(
    run: RunContext, network: tuple[Any, np.ndarray, Any, np.ndarray]
) -> None:
    direction, codes, streams, marks = network
    result = cells(tools.stream_links(streams, direction, context=run))
    assert (np.isnan(result) == ~marks).all()
    for row, column in np.argwhere(marks).tolist():
        above = inflows(codes, marks, (row, column))
        numbers = {result[place] for place in above}
        if len(above) == 1:
            assert result[row, column] in numbers
        else:
            assert result[row, column] not in numbers
            assert len(numbers) == len(above)
    assert set(result[marks].tolist()) == set(range(1, int(result[marks].max()) + 1))


@pytest.mark.parametrize(
    "tool",
    ["stream_order_shreve", "stream_order_strahler", "stream_links", "sub_basins"],
)
def test_wrong_streams(make: Maker, run: RunContext, tool: str) -> None:
    direction = make([[1, 1, 0]], "uint8")
    with pytest.raises(ToolError, match="has no streams"):
        tools[tool](make([[0, 0, 0]]), direction, context=run)
    with pytest.raises(ToolError, match="different cells"):
        tools[tool](make([[1, 1]]), direction, context=run)
    with pytest.raises(ToolError, match="no flow directions"):
        tools[tool](make([[1, 1, 1]]), make([[3, 5, 7]]), context=run)
    with pytest.raises(ToolError, match="run in circles"):
        tools[tool](make([[1, 1, 1]]), make([[1, 16, 0]]), context=run)


# --- lengths


def test_length_by_hand(make: Maker, run: RunContext) -> None:
    direction = make([[2, 4, NAN], [1, 1, 0]])
    diagonal = 10 * math.sqrt(2)
    down = tools.flow_length(direction, context=run)
    same(down, [[diagonal + 10, 20, NAN], [20, 10, 0]], rtol=1e-6)
    up = tools.flow_length(direction, direction_of_length="upstream", context=run)
    same(up, [[0, 0, NAN], [0, diagonal, diagonal + 10]], rtol=1e-6)


def test_length_like_a_slow_version(
    run: RunContext, network: tuple[Any, np.ndarray, Any, np.ndarray]
) -> None:
    direction, codes, _, _ = network
    down, up = np.zeros((2, *codes.shape))
    for place in np.argwhere(~np.isnan(codes)).tolist():
        way = walk(codes, tuple(place))
        down[tuple(place)] = metres(way)
        for number, cell in enumerate(way):
            up[cell] = max(up[cell], metres(way[: number + 1]))
    down[np.isnan(codes)] = up[np.isnan(codes)] = NAN
    same(tools.flow_length(direction, context=run), down, rtol=1e-6)
    result = tools.flow_length(direction, direction_of_length="upstream", context=run)
    same(result, up, rtol=1e-6)


def test_lengths_need_metres_and_no_circles(make: Maker, run: RunContext) -> None:
    with pytest.raises(ToolError, match="system in metres"):
        tools.flow_length(make([[1, 0]], srid=4326, corner=(15, 45)), context=run)
    with pytest.raises(ToolError, match="run in circles"):
        tools.flow_length(make([[1, 16]]), context=run)


# --- height above streams


def test_height_above_streams(make: Maker, run: RunContext) -> None:
    #  Water flows to the middle row and there to the east; the last column flows out
    #  without reaching the stream.
    direction = make([[4, 4, 64], [1, 1, 0], [64, 64, 4]])
    heights = make([[15, 12, 30], [5, 4, 3], [3, 9, 20]])
    streams = make([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    result = tools.height_above_nearest_drainage(
        heights, direction, streams, context=run
    )
    same(result, [[10, 8, NAN], [0, 0, 0], [0, 5, NAN]])
    result = tools.height_above_nearest_drainage(
        heights, direction, streams, negative_to_zero=False, context=run
    )
    assert cells(result)[2, 0] == -2
    with pytest.raises(ToolError, match="has no streams"):
        tools.height_above_nearest_drainage(
            heights, direction, make(np.zeros((3, 3))), context=run
        )


def test_height_above_streams_like_a_slow_version(
    make: Maker, run: RunContext, network: tuple[Any, np.ndarray, Any, np.ndarray]
) -> None:
    direction, codes, streams, marks = network
    values = rough(5, 25, 28)
    expected = np.full(codes.shape, NAN)
    for place in np.argwhere(~np.isnan(codes)).tolist():
        for cell in walk(codes, tuple(place)):
            if marks[cell]:
                expected[tuple(place)] = values[tuple(place)] - values[cell]
                break
    result = tools.height_above_nearest_drainage(
        make(values), direction, streams, negative_to_zero=False, context=run
    )
    same(result, expected)
    assert np.isnan(expected).any()


def test_no_flow_is_kept_apart() -> None:
    """Water that comes to an empty cell leaves there."""
    codes = np.array([[1, flow.NO_FLOW, 1, 0]], np.uint8)
    length = paths.length_downstream(codes, 10, 10, quiet)
    np.testing.assert_array_equal(length, [[0, NAN, 10, 0]])
