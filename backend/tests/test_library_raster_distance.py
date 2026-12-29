"""Direction to features, cheapest sources, and corridors."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import NAN, Maker, X, Y, cells, dtype_of, log, noise, same
from mapviewer import RunContext, ToolError, Vector, library, tools

library.load()
pytestmark = pytest.mark.integration

MakeVector = Callable[..., Vector]


@pytest.fixture
def make(tmp_path: Any) -> Maker:
    return Maker(tmp_path)


@pytest.fixture
def layer(make_vector: MakeVector) -> MakeVector:
    """Create a layer in the system of the rasters."""

    def _layer(*wkt: str) -> Vector:
        return make_vector(*wkt, srid=32633)

    return _layer


def point(column: float, row: float) -> str:
    """Return the middle of a cell of 10 m."""
    return f"POINT({X + 10 * column + 5} {Y - 10 * row - 5})"


def slow_costs(cost: np.ndarray, source: tuple[int, int]) -> np.ndarray:
    """Repeat all steps to neighbours until no cell gets cheaper."""
    best = np.full(cost.shape, np.inf)
    best[source] = 0
    changed = True
    while changed:
        changed = False
        for row, column in np.argwhere(np.isfinite(best)):
            for down in (-1, 0, 1):
                for right in (-1, 0, 1):
                    r, c = row + down, column + right
                    if not (0 <= r < cost.shape[0] and 0 <= c < cost.shape[1]):
                        continue
                    step = 10 * math.hypot(down, right)
                    mean = (cost[row, column] + cost[r, c]) / 2
                    there = best[row, column] + step * mean
                    if there < best[r, c] - 1e-12:
                        best[r, c] = there
                        changed = True
    return best


# --- direction


class TestDirection:
    def test_eight_directions(self, layer: MakeVector, context: RunContext) -> None:
        result = tools.euclidean_direction(
            layer(point(1, 1)), margin=10, context=context
        )
        same(result, [[135, 180, 225], [90, 0, 270], [45, 360, 315]])
        with rasterio.open(result.path) as file:
            assert (file.transform.c, file.transform.f) == (X, Y)

    def test_like_a_slow_version(self, layer: MakeVector, context: RunContext) -> None:
        points = [(0, 0), (9, 3), (4, 11)]
        result = cells(
            tools.euclidean_direction(
                layer(*(point(*p) for p in points)), margin=0, context=context
            )
        )
        assert result.shape == (12, 10)
        for row, column in np.ndindex(result.shape):
            size = [math.hypot(x - column, y - row) for x, y in points]
            wanted = []
            for (x, y), distance in zip(points, size, strict=True):
                if distance == min(size):
                    angle = math.degrees(math.atan2(x - column, row - y)) % 360
                    wanted.append(0 if distance == 0 else angle or 360)
            assert any(abs(result[row, column] - w) < 1e-3 for w in wanted)

    def test_limit_and_cell_size(self, layer: MakeVector, context: RunContext) -> None:
        result = tools.euclidean_direction(
            layer(f"POINT({X + 2} {Y - 2})"),
            margin=20,
            cell_size=5,
            maximum_distance=5,
            context=context,
        )
        expected = np.full((9, 9), NAN)
        expected[4, 3:6] = [90, 0, 270]
        expected[3, 4], expected[5, 4] = 180, 360
        same(result, expected)

    def test_lines_and_degrees(
        self, make_vector: MakeVector, context: RunContext
    ) -> None:
        line = make_vector("LINESTRING(15 45, 15 45.01)", srid=4326)
        result = tools.euclidean_direction(line, margin=300, context=context)
        found = cells(result)
        # In the middle of the line, all directions lead straight to it.
        middle = found[found.shape[0] // 2]
        assert middle[0] == pytest.approx(90, abs=1)
        assert middle[-1] == pytest.approx(270, abs=1)
        assert "Measuring in EPSG:32633" in log(context)

    def test_empty_layer(self, layer: MakeVector, context: RunContext) -> None:
        with pytest.raises(ToolError, match="no features"):
            tools.euclidean_direction(layer("POINT EMPTY"), context=context)


# --- allocation


class TestAllocation:
    def test_like_a_slow_version(
        self, make: Maker, layer: MakeVector, context: RunContext
    ) -> None:
        cost = noise(9, 11, high=6) + 1.0
        cost[2:7, 5] = NAN
        places = [(1, 1), (9, 2), (6, 8)]
        sources = layer(*(point(*p) for p in places))
        raster = make(cost, "float64")
        every = np.stack([slow_costs(cost, (row, column)) for column, row in places])
        every[:, np.isnan(cost)] = np.inf
        result = cells(tools.cost_allocation(sources, raster, context=context))
        for row, column in np.ndindex(cost.shape):
            found = result[row, column]
            if math.isnan(cost[row, column]):
                assert math.isnan(found)
                continue
            least = every[:, row, column].min()
            assert every[int(found) - 1, row, column] == pytest.approx(least)
        limited = tools.cost_allocation(
            sources, raster, maximum_cost=60, context=context
        )
        near = every.min(axis=0) <= 60
        np.testing.assert_array_equal(~np.isnan(cells(limited)), near)

    def test_fields(self, make: Maker, layer: MakeVector, context: RunContext) -> None:
        raster = make(np.ones((1, 6)), "uint8")
        sources = layer(point(0, 0), point(5, 0), point(5, 0))
        # The last of two features in the same cell counts.
        result = tools.cost_allocation(sources, raster, context=context)
        same(result, [[1, 1, 1, 3, 3, 3]])
        assert dtype_of(result) == "int32"
        by_field = tools.cost_allocation(
            sources, raster, field="value", context=context
        )
        same(by_field, [[1, 1, 1, 3, 3, 3]])
        with pytest.raises(ToolError, match="does not hold numbers"):
            tools.cost_allocation(sources, raster, field="name", context=context)

    def test_places_without_a_way(
        self, make: Maker, layer: MakeVector, context: RunContext
    ) -> None:
        raster = make([[1, 1, NAN, 1]])
        result = tools.cost_allocation(layer(point(0, 0)), raster, context=context)
        same(result, [[1, 1, NAN, NAN]])
        assert "2 cells can be reached" in log(context)
        for wrong, message in (
            (raster, "No source is on a cell"),
            (make([[0, 1]]), "above 0"),
            (make([[NAN]]), "no cells with data"),
        ):
            with pytest.raises(ToolError, match=message):
                tools.cost_allocation(layer(point(50, 0)), wrong, context=context)


# --- corridor


class TestCorridor:
    def test_like_a_slow_version(
        self, make: Maker, layer: MakeVector, context: RunContext
    ) -> None:
        cost = noise(8, 10, high=5) + 1.0
        cost[0:5, 4] = NAN
        starts, ends = layer(point(0, 1)), layer(point(9, 3))
        total = slow_costs(cost, (1, 0)) + slow_costs(cost, (3, 9))
        total[np.isnan(cost)] = np.inf
        least = total.min()
        raster = make(cost, "float64")
        options: dict[str, Any] = {"tolerance": 25, "context": context}
        result = tools.least_cost_corridor(starts, ends, raster, **options)
        inside = total <= least * 1.25
        assert 2 < np.count_nonzero(inside) < 70
        expected = np.where(inside, 100 * (total / least - 1), NAN)
        same(result, expected, atol=1e-4)
        result = tools.least_cost_corridor(
            starts, ends, raster, output="total cost", **options
        )
        same(result, np.where(inside, total, NAN), rtol=1e-6)
        assert f"costs {least:g}" in log(context)

    def test_only_the_cheapest(
        self, make: Maker, layer: MakeVector, context: RunContext
    ) -> None:
        raster = make(np.ones((3, 5)))
        result = tools.least_cost_corridor(
            layer(point(0, 1)), layer(point(4, 1)), raster, tolerance=0, context=context
        )
        expected = np.full((3, 5), NAN)
        expected[1] = 0
        same(result, expected, atol=1e-6)

    def test_refused(self, make: Maker, layer: MakeVector, context: RunContext) -> None:
        here, there = layer(point(0, 0)), layer(point(2, 0))
        with pytest.raises(ToolError, match="no way between"):
            tools.least_cost_corridor(here, there, make([[1, NAN, 1]]), context=context)
        with pytest.raises(ToolError, match="No feature of layer is on a cell"):
            tools.least_cost_corridor(here, there, make([[1, 1]]), context=context)
        raster = make([[1, 1, 1]])
        with pytest.raises(ToolError, match="layers touch"):
            tools.least_cost_corridor(here, here, raster, context=context)
        result = tools.least_cost_corridor(
            here, here, raster, output="total cost", context=context
        )
        same(result, [[0, NAN, NAN]])

    def test_in_degrees(
        self, make: Maker, make_vector: MakeVector, context: RunContext
    ) -> None:
        """Costs are for true metres, also if the cells are in degrees."""
        raster = make(np.ones((20, 30)), srid=4326, corner=(15, 45.02), size=0.001)
        starts = make_vector("POINT(15.0005 45.0105)", srid=4326)
        ends = make_vector("POINT(15.0295 45.0105)", srid=4326)
        tools.least_cost_corridor(
            starts, ends, raster, output="total cost", context=context
        )
        [text] = [t for t in log(context).splitlines() if "cheapest route" in t]
        # 0.029 degrees at 45.01 degrees north.
        assert float(text.split()[-1]) == pytest.approx(0.029 * 78_834, rel=0.05)
