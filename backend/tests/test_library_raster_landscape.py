"""Measures of landscape patterns, worked out by hand with the FRAGSTATS formulas."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, bands, cells, dtype_of, file_context, log, noise
from mapviewer import Raster, RunContext, ToolError, library, tools
from mapviewer.library import _stacks, raster_landscape
from mapviewer.library._raster_math import label_regions
from mapviewer.library.raster_landscape import (
    core_cells,
    diversity,
    nearest_groups,
    side_lengths,
)
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

library.load()

# Three classes on cells of 10 m: 0.01 hectares each; 9 is empty.
FIELD = [
    [1, 1, 2, 2, 2],
    [1, 1, 2, 3, 3],
    [2, 2, 1, 3, 3],
    [2, 2, 1, 9, 9],
]


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


Read = Callable[..., list[tuple[Any, ...]]]


@pytest.fixture
def read(context: RunContext) -> Read:
    def _read(id_: str, raster: Raster, fields: str, **options: Any) -> Any:
        table = tools[id_](raster, context=context, **options)
        return read_rows(Workspace.of(context), table, fields)

    return _read


@pytest.mark.integration
class TestPatchDensity:
    fields = (
        "value, patches, area, patch_density, mean_patch_area, largest_patch_percent"
    )

    def test_by_hand(self, make: Maker, read: Read) -> None:
        raster = make(FIELD, "uint8", nodata=9)
        # 18 cells of 100 m2 are 0.18 hectares: one patch is 555.6 per 100 hectares.
        one = 100 / 0.18
        assert read("patch_density", raster, self.fields) == approx(
            [
                (1, 1, 600, one, 600, 600 / 18),
                (2, 1, 800, one, 800, 800 / 18),
                (3, 1, 400, one, 400, 400 / 18),
                (None, 3, 1800, 3 * one, 600, 800 / 18),
            ]
        )
        corners = read("patch_density", raster, self.fields, diagonal=False)
        assert corners == approx(
            [
                (1, 2, 600, 2 * one, 300, 400 / 18),
                (2, 2, 800, 2 * one, 400, 400 / 18),
                (3, 1, 400, one, 400, 400 / 18),
                (None, 5, 1800, 5 * one, 360, 400 / 18),
            ]
        )

    def test_zero(self, make: Maker, read: Read) -> None:
        raster = make([[0, 4, 0, 4]], "uint8")
        without = read("patch_density", raster, "value, patches, area")
        assert without == [(4, 2, 200), (None, 2, 200)]
        everything = read(
            "patch_density", raster, "value, patches, area", skip_zero=False
        )
        assert everything == [(0, 2, 200), (4, 2, 200), (None, 4, 400)]

    def test_no_classes(self, make: Maker, context: RunContext) -> None:
        for id_ in (
            *("patch_density", "edge_density", "landscape_diversity"),
            *("connectivity_of_patches", "core_area"),
        ):
            for values in ([[NAN]], [[0, 0]]):
                with pytest.raises(ToolError, match="no cells with data"):
                    tools[id_](make(values), context=context)


@pytest.mark.integration
class TestEdgeDensity:
    def test_by_hand(self, make: Maker, read: Read) -> None:
        raster = make(FIELD, "uint8", nodata=9)
        # Sides between classes, beside and below each other: 1 and 2 share 4 + 3, 2
        # and 3 share 1 + 2, 1 and 3 share 1. That is 8 for 1, 10 for 2, 4 for 3.
        rows = read("edge_density", raster, "value, area, edge, edge_density")
        assert rows == approx(
            [
                (1, 600, 80, 80 / 0.18),
                (2, 800, 100, 100 / 0.18),
                (3, 400, 40, 40 / 0.18),
                (None, 1800, 110, 110 / 0.18),
            ]
        )
        # Of the 18 outer sides, 15 belong to cells with data; 3 sides are next to
        # empty cells: 5 + 1 more for class 1, 8 for class 2, and 2 + 2 for class 3.
        rows = read("edge_density", raster, "value, edge", count_border=True)
        assert rows == approx([(1, 140), (2, 180), (3, 80), (None, 290)])

    @pytest.mark.parametrize("count_border", [False, True])
    def test_like_a_slow_version(
        self,
        make: Maker,
        read: Read,
        monkeypatch: pytest.MonkeyPatch,
        count_border: bool,
    ) -> None:
        values = noise(13, 17, high=5)
        raster = make(np.where(values == 4, 9, values), "uint8", nodata=9)
        expected = slow_edges(np.where(values == 4, 9, values), border=count_border)
        found = read("edge_density", raster, "value, edge", count_border=count_border)
        assert found == approx(expected)
        monkeypatch.setattr(_stacks, "BLOCK", 5)
        found = read("edge_density", raster, "value, edge", count_border=count_border)
        assert found == approx(expected)

    def test_true_metres_in_degrees(self, make: Maker, read: Read) -> None:
        # Two columns of 100 cells from 60 to 59 degrees north, half in each class.
        values = np.ones((100, 2))
        values[:, 1] = 2
        place: dict[str, Any] = {"srid": 4326, "corner": (15, 60), "size": 0.01}
        rows = read("edge_density", make(values, **place), "edge")
        # One degree of latitude at 59.5 degrees north.
        assert rows[-1][0] == pytest.approx(111_406, rel=1e-4)
        values = np.ones((2, 100))
        values[1] = 2
        rows = read("edge_density", make(values, **place), "edge")
        # One degree of longitude at 59.99 degrees north.
        assert rows[-1][0] == pytest.approx(55_817, rel=1e-3)


def slow_edges(values: Any, *, border: bool = True) -> list[tuple[Any, float]]:
    """Look at each side of each cell; 0 and 9 are empty."""
    data = np.pad(np.asarray(values), 1)
    data[data == 9] = 0
    edges: dict[Any, float] = {int(v): 0 for v in np.unique(data) if v}
    edges[None] = 0
    for row, column in np.ndindex(data.shape):
        for down, right in ((0, 1), (1, 0)):
            r, c = row + down, column + right
            if r >= data.shape[0] or c >= data.shape[1]:
                continue
            pair = {int(data[row, column]), int(data[r, c])}
            if len(pair) == 1 or (0 in pair and not border):
                continue
            edges[None] += 10
            for value in pair - {0}:
                edges[value] += 10
    return list(edges.items())


def test_sides_of_cells(make: Maker) -> None:
    raster = make(np.ones((3, 4)), srid=3857, corner=(1_700_000, 5_700_000), size=100)
    with _stacks.open_raster(raster) as reader:
        width, height = side_lengths(reader.grid)
    # Web Mercator stretches by 1 / cos(latitude) at 45.5 degrees north.
    assert width.tolist() == pytest.approx([70.2] * 4, rel=5e-3)
    assert height.tolist() == pytest.approx([70.0] * 3, rel=1e-2)


# --- diversity


@pytest.mark.parametrize(
    ("areas", "shannon", "evenness", "simpson", "simpson_evenness"),
    [
        ([5], 0, 0, 0, 0),
        ([3, 3], math.log(2), 1, 0.5, 1),
        ([1, 1, 1, 1], math.log(4), 1, 0.75, 1),
        # Shares of 0.5, 0.3 and 0.2.
        ([50, 30, 20], 1.029653, 1.029653 / math.log(3), 0.62, 0.93),
        ([1, 0], 0, 0, 0, 0),
    ],
)
def test_diversity(
    areas: list[float],
    shannon: float,
    evenness: float,
    simpson: float,
    simpson_evenness: float,
) -> None:
    found = list(diversity(areas).values())[1:]
    expected = [shannon, evenness, simpson, simpson_evenness]
    assert found == pytest.approx(expected, abs=1e-6)


@pytest.mark.integration
def test_landscape_diversity(make: Maker, read: Read) -> None:
    raster = make([[1, 1, 1, 1, 1], [2, 2, 2, 3, 3], [0, 0, 9, 9, 9]], nodata=9)
    fields = "classes, shannon_diversity, simpson_diversity, area"
    [row] = read("landscape_diversity", raster, fields)
    assert row == pytest.approx((3, 1.029653, 0.62, 1000), abs=1e-6)
    [row] = read("landscape_diversity", raster, fields, skip_zero=False)
    assert row[0] == 4
    # Classes further north are smaller: their share is not one half.
    raster = make([[1]] * 5 + [[2]] * 5, srid=4326, corner=(15, 80), size=5)
    [row] = read("landscape_diversity", raster, fields)
    north, south = (
        math.sin(math.radians(a)) - math.sin(math.radians(b))
        for a, b in ((80, 55), (55, 30))
    )
    share = north / (north + south)
    assert row[2] == pytest.approx(1 - share**2 - (1 - share) ** 2, abs=2e-3)


# --- core


class TestCoreArea:
    def test_by_hand(self, make: Maker, run: RunContext) -> None:
        values = np.ones((5, 7))
        values[:, 5:] = 2
        raster = make(values, "uint8")
        core = cells(tools.core_area(raster, depth=10, context=run))
        # The two columns next to the border are 10 m from the other class.
        expected = values.copy()
        expected[:, 4:6] = NAN
        np.testing.assert_array_equal(core, expected)
        assert "Class 1: 0.2 of 0.25 hectares" in log(run)
        around = cells(
            tools.core_area(raster, depth=10, count_border=True, context=run)
        )
        expected[[0, -1]] = expected[:, [0, -1]] = NAN
        np.testing.assert_array_equal(around, expected)

    @pytest.mark.parametrize("depth", [0, 9.9, 10, 14.2, 25, 1000])
    @pytest.mark.parametrize("count_border", [False, True])
    def test_like_a_slow_version(
        self, make: Maker, run: RunContext, depth: float, count_border: bool
    ) -> None:
        values = np.kron(noise(3, 4, high=3) + 1, np.ones((5, 5)))
        values[7, 3:9] = NAN
        padded = np.pad(values, 1, constant_values=NAN)
        expected = values.copy()
        for row, column in np.argwhere(~np.isnan(values)):
            other = padded != values[row, column]
            if not count_border:
                other &= ~np.isnan(padded)
            steps = np.argwhere(other) - (row + 1, column + 1)
            if len(steps) and 10 * np.hypot(*steps.T).min() <= depth:
                expected[row, column] = NAN
        result = tools.core_area(
            make(values), depth=depth, count_border=count_border, context=run
        )
        np.testing.assert_array_equal(cells(result), expected)
        assert ("No cell is so far" in log(run)) == np.isnan(expected).all()

    def test_type_and_zero(self, make: Maker, run: RunContext) -> None:
        colours = {5: (255, 0, 0, 255)}
        raster = make([[5, 5, 5, 0]], "uint8", colours=colours)
        result = tools.core_area(raster, depth=10, context=run)
        np.testing.assert_array_equal(cells(result), [[5, 5, 5, NAN]])
        assert dtype_of(result) == "uint8"
        result = tools.core_area(raster, depth=10, skip_zero=False, context=run)
        np.testing.assert_array_equal(cells(result), [[5, 5, NAN, NAN]])

    def test_metres_in_degrees(self, make: Maker, run: RunContext) -> None:
        values = np.ones((40, 40))
        values[:, 20:] = 2
        raster = make(values, "uint8", srid=4326, corner=(15.2, 60), size=0.001)
        result = tools.core_area(raster, depth=500, context=run)
        found = bands(result)[0]
        with _stacks.open_raster(result) as reader:
            assert reader.grid.crs.to_epsg() == 32633
            width = reader.grid.size[0]
        middle = found[found.shape[0] // 2]
        gap = np.count_nonzero(np.isnan(middle)) * width
        # 500 m on both sides; the raster is turned, so its edges are empty too.
        assert 950 < gap < 1250

    def test_other_values(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="more than 1,000"):
            tools.core_area(make(np.arange(1, 1101).reshape(11, 100)), context=run)

    def test_no_cells_of_a_class(self) -> None:
        codes = np.array([[1, 1, 3]], np.int32)
        core = core_cells(codes, 4, 0.5, (1, 1), False)
        assert core.tolist() == [[True, True, True]]


# --- distances between patches


def slow_nearest(
    xs: np.ndarray, ys: np.ndarray, groups: np.ndarray
) -> dict[int, float]:
    result = {}
    for group in np.unique(groups).tolist():
        inside = groups == group
        if inside.all():
            continue
        across = xs[inside][:, None] - xs[~inside]
        along = ys[inside][:, None] - ys[~inside]
        result[group] = float(np.hypot(across, along).min())
    return result


@pytest.mark.parametrize("seed", range(6))
def test_nearest_groups_like_a_slow_version(seed: int) -> None:
    """Cells on a regular grid are the hardest case for a triangulation."""
    mask = noise(20, 25, seed=seed, high=4) == 0
    labels, count = label_regions(mask, mask, seed % 2 == 0)
    assert count > 3
    rows, columns = np.nonzero(mask)
    groups = labels[rows, columns]
    first, second, length = nearest_groups(columns * 10.0, rows * 10.0, groups)
    found: dict[int, float] = {}
    for a, b, size in zip(first.tolist(), second.tolist(), length, strict=True):
        assert a != b
        for group in (a, b):
            found[group] = min(size, found.get(group, math.inf))
    assert found == pytest.approx(slow_nearest(columns * 10.0, rows * 10.0, groups))


@pytest.mark.parametrize(
    ("xs", "ys"),
    [
        ([0, 5], [0, 0]),
        ([0, 5, 7], [0, 0, 0]),
        ([0, 5, 7], [0, 1, 9]),
        ([7, 0, 5, 1], [2, 2, 2, 2]),
        ([3, 3, 3, 3], [9, 1, 2, 5]),
        ([1, 4, 2, 8, 6], [1, 4, 2, 8, 6]),
    ],
)
def test_points_on_a_line(xs: list[float], ys: list[float]) -> None:
    x, y = np.array(xs, float), np.array(ys, float)
    groups = np.arange(1, len(xs) + 1)
    first, second, length = nearest_groups(x, y, groups)
    found: dict[int, float] = {}
    for a, b, size in zip(first.tolist(), second.tolist(), length, strict=True):
        for group in (a, b):
            found[group] = min(size, found.get(group, math.inf))
    assert found == pytest.approx(slow_nearest(x, y, groups))


@pytest.mark.integration
class TestConnectivity:
    fields = "patch, value, cells, area, nearest_patch, distance, network, network_area"

    def test_by_hand(self, make: Maker, read: Read) -> None:
        raster = make([[1, 1, 0, 1, 0, 0, 0, 1, 2]], "uint8")
        rows = read("connectivity_of_patches", raster, self.fields, distance=20)
        assert rows == approx(
            [
                (1, 1, 2, 200, 2, 20, 1, 300),
                (2, 1, 1, 100, 1, 20, 1, 300),
                (3, 1, 1, 100, 2, 40, 2, 100),
                (4, 2, 1, 100, None, None, 3, 100),
            ]
        )
        far = read("connectivity_of_patches", raster, "network", distance=40)
        assert far == [(1,), (1,), (1,), (2,)]
        alone = read("connectivity_of_patches", raster, "network", distance=0)
        assert alone == [(1,), (2,), (3,), (4,)]

    def test_networks_like_a_slow_version(self, make: Maker, read: Read) -> None:
        values = np.where(
            noise(14, 18, high=5) == 0, noise(14, 18, seed=2, high=2) + 1, 0
        )
        rows = read(
            "connectivity_of_patches",
            make(values, "uint8"),
            "value, distance, network",
            distance=21,
            diagonal=False,
        )
        labels, count = label_regions(values, values > 0, False)
        assert len(rows) == count
        gaps = np.full((count, count), np.inf)
        for a in range(count):
            for b in range(count):
                if rows[a][0] == rows[b][0]:
                    one, other = (
                        np.argwhere(labels == a + 1),
                        np.argwhere(labels == b + 1),
                    )
                    steps = (one[:, None] - other[None]).reshape(-1, 2)
                    gaps[a, b] = 10 * np.hypot(*steps.T).min()
        np.fill_diagonal(gaps, np.inf)
        assert [row[1] for row in rows] == pytest.approx(gaps.min(axis=1).tolist())
        linked = (gaps <= 21) | np.eye(count, dtype=bool)
        for _ in range(count):
            linked = (linked.astype(int) @ linked.astype(int)) > 0
        same = np.array([[a[2] == b[2] for b in rows] for a in rows])
        np.testing.assert_array_equal(same, linked)

    def test_patches_that_touch_at_a_corner(self, make: Maker, read: Read) -> None:
        raster = make([[1, 0], [0, 1]], "uint8")
        rows = read(
            "connectivity_of_patches", raster, "patch, distance", diagonal=False
        )
        assert rows == approx([(1, 10 * math.sqrt(2)), (2, 10 * math.sqrt(2))])
        assert len(read("connectivity_of_patches", raster, "patch")) == 1

    def test_metres_in_web_mercator(self, make: Maker, read: Read) -> None:
        raster = make(
            [[1, 0, 0, 0, 1]], srid=3857, corner=(1_700_000, 5_700_000), size=100
        )
        [first, _] = read("connectivity_of_patches", raster, "distance, area")
        assert first == pytest.approx((4 * 70.2, 70.2**2), rel=1e-2)

    def test_limits(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(raster_landscape, "_MOST_PATCHES", 1)
        with pytest.raises(ToolError, match="2 patches are too many"):
            tools.connectivity_of_patches(make([[1, 0, 1]]), context=context)
        monkeypatch.undo()
        monkeypatch.setattr(raster_landscape, "_MOST_BORDER_CELLS", 1)
        with pytest.raises(ToolError, match="2 cells on their borders"):
            tools.connectivity_of_patches(make([[1, 0, 1]]), context=context)
