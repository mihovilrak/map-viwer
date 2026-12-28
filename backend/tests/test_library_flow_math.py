"""Flow and cost calculations, against small examples and brute force."""

from __future__ import annotations

import math

import numpy as np
import pytest
from mapviewer import ToolError
from mapviewer.library import _flow_math as fm

NAN = math.nan


def silent(_fraction: float) -> None:
    """Ignore the progress."""


def test_flood_fills_to_the_lowest_edge() -> None:
    heights = np.full((5, 5), 9.0)
    heights[1:4, 1:4] = 2
    heights[2, 2] = 1
    heights[0, 2] = 5  # the outlet
    filled, origin = fm.flood(heights, silent)
    np.testing.assert_array_equal(filled[1:4, 1:4], 5)
    assert filled[0, 2] == 5
    assert origin[0, 0] == -1
    assert (origin[1:4, 1:4] >= 0).all()
    rising, _ = fm.flood(heights, silent, rise=0.01)
    assert (rising[1:4, 1:4] > 5).all()
    assert rising.max() < 9.1


def test_empty_cells_are_outlets() -> None:
    heights = np.full((5, 5), 9.0)
    heights[1:4, 1:4] = 2
    heights[2, 2] = NAN
    filled, _ = fm.flood(heights, silent)
    np.testing.assert_array_equal(filled, heights)


def test_directions_on_a_plane() -> None:
    row, column = np.indices((6, 8)).astype(float)
    assert (fm.flow_directions(-column, 1, 1, silent)[:, :-1] == 1).all()
    assert (fm.flow_directions(row, 1, 1, silent)[1:] == 64).all()
    assert (fm.flow_directions(-row - column, 1, 1, silent)[:-1, :-1] == 2).all()
    # With cells four times as wide as high, south is steeper than south-east.
    assert (fm.flow_directions(-row - column, 1, 4, silent)[:-1] == 4).all()


@pytest.fixture
def codes() -> fm.Cells:
    rng = np.random.default_rng(1)
    heights = rng.integers(0, 6, (40, 50)).astype(float)  # many level areas
    heights[10:12, 5:9] = NAN
    return fm.flow_directions(heights, 1, 1, silent)


def test_accumulation(codes: fm.Cells) -> None:
    targets = fm.flow_targets(codes)
    expected = np.zeros(codes.size)
    for start in np.flatnonzero(codes.ravel() != fm.NO_FLOW).tolist():
        cell = start
        while cell >= 0:
            expected[cell] += 1
            cell = targets[cell]
    result = fm.accumulate(codes, silent)
    assert np.isnan(result[10, 5])
    np.testing.assert_array_equal(np.nan_to_num(result).ravel(), expected)
    ends = result[(codes == 0)].sum()
    assert ends == np.count_nonzero(codes != fm.NO_FLOW)


def test_basins(codes: fm.Cells) -> None:
    ends = fm.outlets(codes)
    targets = fm.flow_targets(codes)
    for start in range(0, codes.size, 7):
        if codes.ravel()[start] == fm.NO_FLOW:
            assert ends.ravel()[start] == -1
            continue
        cell = start
        while targets[cell] >= 0:
            cell = targets[cell]
        assert ends.ravel()[start] == cell


def test_watershed_of_a_point() -> None:
    codes = np.array([[1, 1, 1, 0]], np.uint8)
    assert fm.outlets(codes, [1]).tolist() == [[1, 1, 3, 3]]


def test_circles_are_an_error() -> None:
    codes = np.array([[1, 16, 0]], np.uint8)
    with pytest.raises(ToolError, match="circles"):
        fm.outlets(codes)
    with pytest.raises(ToolError, match="circles"):
        fm.accumulate(codes, silent)
    with pytest.raises(ToolError, match="no flow directions"):
        fm.flow_targets(np.array([[3]], np.uint8))


# Two sources join, then a third joins, then two of order 2 join.
#   row 0:  > > v . v < <
#   row 1:  . . v . v . .
#   row 2:  > > > v v < <
#   row 3:  . . . v < . .
#   row 4:  . . . 0 . . .
TREE = np.array(
    [
        [1, 1, 4, 0, 4, 16, 16],
        [0, 0, 4, 0, 4, 0, 0],
        [1, 1, 1, 4, 4, 16, 16],
        [0, 0, 0, 4, 16, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ],
    np.uint8,
)
STREAMS = np.array(
    [
        [1, 1, 1, 0, 1, 1, 1],
        [0, 0, 1, 0, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
    ],
    bool,
)


def test_strahler() -> None:
    order = fm.strahler(TREE, STREAMS, silent)
    assert order.tolist() == [
        [1, 1, 1, 0, 1, 1, 1],
        [0, 0, 1, 0, 1, 0, 0],
        [1, 1, 2, 2, 2, 1, 1],
        [0, 0, 0, 3, 2, 0, 0],
        [0, 0, 0, 3, 0, 0, 0],
    ]


def test_stream_lines() -> None:
    lines = fm.stream_lines(TREE, STREAMS)
    ends = sorted((line[0], line[-1]) for line in lines)
    assert ends == [(0, 16), (6, 18), (14, 16), (16, 24), (18, 24), (20, 18), (24, 31)]


def test_cost_distance() -> None:
    cost = np.ones((3, 5))
    cost[:2, 2] = NAN  # a wall with an opening in the south
    spent, link = fm.cost_distance(cost, [0], 1, 1, silent)
    assert spent[0, 1] == 1
    assert np.isinf(spent[0, 2])
    # From (0, 0) through (2, 2) to (0, 4): four diagonal steps.
    assert spent[0, 4] == pytest.approx(4 * math.sqrt(2))
    assert fm.trace(link, 4) == [4, 8, 12, 6, 0]
    cost[:, :] = 1
    cost[:, 3:] = 3
    spent, _ = fm.cost_distance(cost, [5, 0], 10, 10, silent)
    assert spent[1, 2] == 20
    assert spent[1, 4] == pytest.approx(20 + 20 + 30)


def test_cost_distance_against_relaxation() -> None:
    rng = np.random.default_rng(2)
    cost = rng.uniform(1, 9, (15, 12))
    spent, _ = fm.cost_distance(cost, [40], 2, 3, silent)
    expected = np.full((17, 14), np.inf)
    padded = np.pad(cost, 1, constant_values=np.inf)
    expected[1 + 40 // 12, 1 + 40 % 12] = 0
    for _ in range(200):
        for down, right in fm.NEIGHBOURS:
            step = math.hypot(2 * down, 3 * right) / 2
            other = np.roll(expected, (down, right), (0, 1)) + step * (
                padded + np.roll(padded, (down, right), (0, 1))
            )
            expected = np.fmin(expected, other)
    np.testing.assert_allclose(spent, expected[1:-1, 1:-1])
