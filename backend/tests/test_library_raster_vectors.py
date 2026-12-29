"""Squares, centre lines and borders from rasters, and covered shares."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, X, Y, cells, log, noise, same
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import _stacks, raster_vectors
from mapviewer.library.raster_vectors import link_cells, trace_lines
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]


@pytest.fixture
def make(tmp_path: Any) -> Maker:
    return Maker(tmp_path)


# --- squares


@pytest.mark.integration
class TestSquares:
    fields = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom), ST_Area(geom)"

    def test_places_and_values(self, make: Maker, context: RunContext) -> None:
        raster = make([[1.5, NAN], [NAN, 1.5]])
        layer = tools.raster_to_pixel_polygons(raster, context=context)
        assert layer.geom_type == "MultiPolygon"
        rows = read_rows(Workspace.of(context), layer, f"value, {self.fields}")
        assert rows == approx(
            [
                (1.5, X, Y - 10, X + 10, Y, 100),
                (1.5, X + 10, Y - 20, X + 20, Y - 10, 100),
            ]
        )

    def test_bands_and_blocks(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        values = noise(2, 5, 7).astype(float)
        values[0, 1, 1] = values[:, 2, 2] = NAN
        raster = make(values)
        monkeypatch.setattr(_stacks, "BLOCK", 3)
        layer = tools.raster_to_pixel_polygons(raster, context=context)
        rows = read_rows(
            Workspace.of(context), layer, f"value_1, value_2, {self.fields}"
        )
        assert len(rows) == 34
        for one, two, west, south, *_ in rows:
            row, column = round((Y - south) / 10) - 1, round((west - X) / 10)
            expected = values[:, row, column]
            assert (NAN if one is None else one) == pytest.approx(
                expected[0], nan_ok=True
            )
            assert two == expected[1]

    def test_limits(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ToolError, match="no cells with data"):
            tools.raster_to_pixel_polygons(make([[NAN]]), context=context)
        monkeypatch.setattr(raster_vectors, "MANY", 3)
        with pytest.raises(ToolError, match="4 squares, more than 3"):
            tools.raster_to_pixel_polygons(make(np.ones((2, 2))), context=context)


# --- centre lines


def cells_of(text: str) -> np.ndarray:
    """Read a picture in which ``#`` is a cell of a line."""
    lines = text.split()
    return np.array([[sign == "#" for sign in line] for line in lines])


class TestTracing:
    def test_corners_are_connected_only_if_needed(self) -> None:
        # Around the corner in the middle there is a way over the cell beside it.
        links = link_cells(cells_of("#.. ##. ..#"))
        assert sorted(map(tuple, links.tolist())) == [(0, 3), (3, 4), (4, 8)]
        assert link_cells(cells_of(".# #.")).tolist() == [[1, 2]]
        assert len(link_cells(cells_of("#"))) == 0

    @pytest.mark.parametrize(
        ("picture", "expected"),
        [
            ("###", [[0, 1, 2]]),
            # Three arms from a crossing.
            ("#.# .#. .#.", [[0, 4], [2, 4], [4, 7]]),
            # A ring, and a ring with a tail.
            (".#. #.# .#.", [[1, 3, 7, 5, 1]]),
            (".#. #.# .#. .#.", None),
        ],
    )
    def test_paths(self, picture: str, expected: Any) -> None:
        mask = cells_of(picture)
        links = link_cells(mask)
        paths = trace_lines(links)
        if expected is not None:
            assert paths == expected
        # Every link belongs to exactly one line.
        steps = [
            tuple(sorted(pair)) for path in paths for pair in itertools.pairwise(path)
        ]
        assert sorted(steps) == sorted(map(tuple, links.tolist()))

    @pytest.mark.parametrize("seed", range(4))
    def test_all_links_of_a_random_picture(self, seed: int) -> None:
        links = link_cells(noise(12, 15, seed=seed, high=3) == 0)
        paths = trace_lines(links)
        steps = [
            tuple(sorted(pair)) for path in paths for pair in itertools.pairwise(path)
        ]
        assert len(steps) == len(set(steps)) == len(links)
        degree = np.bincount(links.ravel())
        for path in paths:
            assert all(degree[cell] == 2 for cell in path[1:-1])


@pytest.mark.integration
class TestLines:
    def read(self, context: RunContext, layer: Vector) -> list[tuple[Any, ...]]:
        return read_rows(
            Workspace.of(context), layer, "ST_AsText(ST_GeometryN(geom, 1)), length"
        )

    def test_a_road_with_a_corner(self, make: Maker, context: RunContext) -> None:
        values = np.zeros((20, 20))
        values[4:7, 2:16] = 1
        values[4:18, 13:16] = 1
        layer = tools.raster_to_lines(make(values, "uint8"), context=context)
        [(text, length)] = self.read(context, layer)
        # The middle of the road is in row 5 and column 14.
        numbers = np.array(
            [p.split() for p in text[len("LINESTRING(") : -1].split(",")], float
        )
        columns, rows = (numbers[:, 0] - X) / 10 - 0.5, (Y - numbers[:, 1]) / 10 - 0.5
        near = (np.abs(rows - 5) <= 1.01) | (np.abs(columns - 14) <= 1.01)
        assert near.all()
        assert 200 < length < 260
        # Straight parts have no points in between.
        assert len(numbers) < 9

    def test_length_and_straight_line(self, make: Maker, context: RunContext) -> None:
        values = np.zeros((5, 12))
        values[2, 1:11] = 7
        layer = tools.raster_to_lines(make(values), context=context)
        [(text, length)] = self.read(context, layer)
        assert text == f"LINESTRING({X + 15} {Y - 25},{X + 105} {Y - 25})"
        assert length == 90

    def test_branches(self, make: Maker, context: RunContext) -> None:
        values = np.zeros((9, 30))
        values[6, 1:29] = 1
        values[3:6, 14] = 1
        raster = make(values, "uint8")
        whole = self.read(context, tools.raster_to_lines(raster, context=context))
        assert sorted(round(row[1]) for row in whole) == [30, 130, 140]
        cut = tools.raster_to_lines(raster, shortest_branch=50, context=context)
        [(_, length)] = self.read(context, cut)
        assert length == pytest.approx(270)
        assert "1 short branches" in log(context)
        with pytest.raises(ToolError, match="no lines"):
            tools.raster_to_lines(raster, shortest_branch=1000, context=context)

    def test_true_metres(self, make: Maker, context: RunContext) -> None:
        values = np.zeros((3, 102))
        values[1, 1:101] = 1
        place: dict[str, Any] = {"srid": 4326, "corner": (15, 60.015), "size": 0.01}
        layer = tools.raster_to_lines(make(values, **place), context=context)
        # 0.99 degrees of longitude at 60 degrees north.
        assert self.read(context, layer)[0][1] == pytest.approx(0.99 * 55_800, rel=1e-3)
        layer = tools.raster_to_lines(make(values.T, **place), context=context)
        assert self.read(context, layer)[0][1] == pytest.approx(
            0.99 * 111_406, rel=1e-3
        )

    def test_nothing_to_draw(self, make: Maker, context: RunContext) -> None:
        for values, message in (
            ([[0, 1, 0]], "no lines"),
            ([[0, 0]], "no objects"),
            ([[NAN]], "no cells with data"),
        ):
            with pytest.raises(ToolError, match=message):
                tools.raster_to_lines(make(values), context=context)


# --- borders


@pytest.mark.integration
class TestBorders:
    def read(self, context: RunContext, layer: Vector) -> list[tuple[Any, ...]]:
        return read_rows(
            Workspace.of(context),
            layer,
            "value_1, value_2, ST_Length(geom), ST_NPoints(geom),"
            " ST_NumGeometries(geom)",
        )

    def test_by_hand(self, make: Maker, context: RunContext) -> None:
        # One line around a corner between 1 and 2; 9 is empty.
        raster = make([[1, 1, 2], [1, 1, 2], [2, 2, 2], [9, 9, 9]], "uint8", nodata=9)
        layer = tools.raster_boundary_lines(raster, context=context)
        assert self.read(context, layer) == approx([(1, 2, 40, 3, 1)])
        [(text,)] = read_rows(Workspace.of(context), layer, "ST_AsText(geom)")
        assert f"{X + 20} {Y - 20}" in text
        around = tools.raster_boundary_lines(raster, count_border=True, context=context)
        rows = self.read(context, around)
        assert sum(row[2] for row in rows if row[0] is None) == 120
        assert {row[:2] for row in rows} == {(None, 1), (None, 2), (1, 2)}

    def test_three_classes_meet(self, make: Maker, context: RunContext) -> None:
        raster = make([[1, 2], [3, 3]])
        rows = self.read(context, tools.raster_boundary_lines(raster, context=context))
        assert rows == approx([(1, 2, 10, 2, 1), (1, 3, 10, 2, 1), (2, 3, 10, 2, 1)])

    def test_same_length_as_the_edges(self, make: Maker, context: RunContext) -> None:
        """The borders are as long as those that "Edge density" measures."""
        values = noise(11, 14, high=4).astype(float)
        values[3:5, 6:9] = NAN
        raster = make(values)
        for border in (False, True):
            options: dict[str, Any] = {"count_border": border, "skip_zero": False}
            rows = self.read(
                context,
                tools.raster_boundary_lines(raster, **options, context=context),
            )
            table = tools.edge_density(raster, **options, context=context)
            edges = read_rows(Workspace.of(context), table, "value, edge")
            assert sum(row[2] for row in rows) == pytest.approx(edges[-1][1])
            for value, edge in edges[:-1]:
                own = sum(row[2] for row in rows if value in row[:2])
                assert own == pytest.approx(edge)

    def test_zero_and_nothing(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raster = make([[0, 5, 6]], "uint8")
        layer = tools.raster_boundary_lines(raster, context=context)
        assert len(self.read(context, layer)) == 2
        layer = tools.raster_boundary_lines(raster, skip_zero=True, context=context)
        assert self.read(context, layer) == approx([(5, 6, 10, 2, 1)])
        with pytest.raises(ToolError, match="no borders"):
            tools.raster_boundary_lines(make([[1, 1]]), context=context)
        with pytest.raises(ToolError, match="no cells with data"):
            tools.raster_boundary_lines(make([[NAN]]), context=context)
        monkeypatch.setattr(raster_vectors, "MANY", 1)
        with pytest.raises(ToolError, match="2 straight parts, more than 1"):
            tools.raster_boundary_lines(raster, context=context)


# --- shares


def box(x: float, y: float, width: float, height: float) -> str:
    """Return a rectangle; ``x`` and ``y`` are counted from the corner, south down."""
    west, north = X + x, Y - y
    east, south = west + width, north - height
    return (
        f"POLYGON(({west} {north}, {east} {north}, {east} {south}, {west} {south},"
        f" {west} {north}))"
    )


@pytest.mark.integration
class TestShare:
    def test_by_hand(self, context: RunContext, make_vector: MakeVector) -> None:
        layer = make_vector(
            box(0, 0, 15, 10), box(10, 0, 5, 10), box(3, 14, 5, 2), srid=32633
        )
        result = tools.rasterize_coverage_share(layer, context=context)
        # The second box is inside the first one and counts once.
        same(result, [[1, 0.5], [0.1, 0]], rtol=1e-6)
        percent = tools.rasterize_coverage_share(layer, unit="percent", context=context)
        same(percent, [[100, 50], [10, 0]], rtol=1e-6)
        coarse = tools.rasterize_coverage_share(layer, detail=2, context=context)
        assert cells(coarse)[0].tolist() == [1, 0.5]
        assert cells(coarse)[1, 0] in (0, 0.25)

    def test_total_area_and_holes(
        self,
        context: RunContext,
        make_vector: MakeVector,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        circle = tools.buffer(
            make_vector(f"POINT({X} {Y})", srid=32633), distance=57, context=context
        )
        ring = tools.difference(
            circle,
            tools.buffer(
                make_vector(f"POINT({X} {Y})", srid=32633), distance=20, context=context
            ),
            context=context,
        )
        result = tools.rasterize_coverage_share(ring, context=context)
        area = math.pi * (57**2 - 20**2)
        assert 100 * cells(result).sum() == pytest.approx(area, rel=0.02)
        monkeypatch.setattr(raster_vectors, "BLOCK", 30)
        blocks = tools.rasterize_coverage_share(ring, context=context)
        np.testing.assert_array_equal(cells(blocks), cells(result))

    def test_other_shapes(self, context: RunContext, make_vector: MakeVector) -> None:
        mixed = make_vector(box(0, 0, 10, 10), f"POINT({X + 5} {Y - 5})", srid=32633)
        same(tools.rasterize_coverage_share(mixed, context=context), [[1]])
        assert "1 features are no polygons" in log(context)
        lines = make_vector("LINESTRING(0 0, 10 10)", srid=32633)
        with pytest.raises(ToolError, match="no polygons"):
            tools.rasterize_coverage_share(lines, context=context)
        with pytest.raises(ToolError, match="no features"):
            tools.rasterize_coverage_share(
                make_vector("POLYGON EMPTY", srid=32633), context=context
            )
