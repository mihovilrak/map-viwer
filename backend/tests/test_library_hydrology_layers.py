"""Integration: hollows, basins and ways of water as layers, checked by hand."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, X, Y, cells, log, same
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from test_library_hydrology import filled, metres, rough, walk

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
UTM = 32633
ROOT = 10 * math.sqrt(2)


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    folder = tmp_path / "sources"
    folder.mkdir()
    return Maker(folder)


def cell(row: int, column: int, dx: float = 0, dy: float = 0) -> str:
    """Return the middle of a cell, or a point near it."""
    return f"POINT({X + 10 * column + 5 + dx} {Y - 10 * row - 5 + dy})"


def line(*places: tuple[int, int]) -> str:
    """Return a line through the middle of cells."""
    corners = [f"{X + 10 * c + 5} {Y - 10 * r - 5}" for r, c in places]
    return f"LINESTRING({','.join(corners)})"


# --- hollows


class TestSinks:
    COLUMNS = "level, depth, area, volume, ST_Area(geom), ST_NumGeometries(geom)"
    VALUES = (
        (9, 9, 9, 9, 9, 9),
        (9, 3, 9, 9, 8, 9),
        (9, 9, 5, 9, 9, 9),  # touches the cell above at a corner
        (9, 7, 9, 9, 9, 9),
    )

    def test_by_hand(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        """The hollow with 3 and 5 flows over 7 at the edge; 8 over 9."""
        result = tools.identify_sinks(make(self.VALUES), context=context)
        assert read_rows(workspace, result, self.COLUMNS) == approx(
            [(7, 4, 200, 600, 200, 2), (9, 1, 100, 100, 100, 1)]
        )
        for settings in ({"minimum_depth": 1}, {"minimum_cells": 2}):
            result = tools.identify_sinks(
                make(self.VALUES), context=context, **settings
            )
            assert read_rows(workspace, result, "level") == [(7,)]
        with pytest.raises(ToolError, match="no such hollows"):
            tools.identify_sinks(make(self.VALUES), minimum_depth=4, context=context)

    def test_like_a_slow_version(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        values = rough(1)
        depth = np.nan_to_num(filled(values) - values)
        result = tools.identify_sinks(make(values, "float64"), context=context)
        [(area, volume, deepest)] = read_rows(
            workspace,
            result,
            "sum(area) OVER (), sum(volume) OVER (), max(depth) OVER ()",
        )[:1]
        assert area == pytest.approx(100 * np.count_nonzero(depth))
        assert volume == pytest.approx(100 * depth.sum())
        assert deepest == depth.max()
        assert len(read_rows(workspace, result, "fid")) > 3

    def test_true_area_in_degrees(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        values = [[9, 9, 9], [9, 5, 9], [9, 9, 9]]
        raster = make(values, srid=4326, corner=(15, 60), size=0.001)
        result = tools.identify_sinks(raster, context=context)
        assert result.srid == 4326
        [(area, volume, true)] = read_rows(
            workspace, result, "area, volume, ST_Area(geom::geography)"
        )
        assert area == pytest.approx(true, rel=1e-5)
        assert volume == pytest.approx(4 * area)


class TestBurnStreams:
    def test_depth_and_distance(
        self, make: Maker, make_vector: MakeVector, context: RunContext
    ) -> None:
        values = np.full((5, 4), 50.0)
        values[0, 0] = NAN
        streams = make_vector(line((0, 0), (0, 3)), srid=UTM)
        result = tools.burn_streams(make(values), streams, depth=8, context=context)
        expected = values.copy()
        expected[0] -= 8
        same(result, expected)
        wide = tools.burn_streams(
            make(values), streams, depth=8, distance=25, context=context
        )
        # 10 and 20 m away of 25 m: 60 % and 20 % of the depth.
        for row, share in enumerate((1, 0.6, 0.2, 0, 0)):
            expected[row] = 50 - 8 * share
        expected[0, 0] = NAN
        same(wide, expected, rtol=1e-6)

    def test_water_follows_the_stream(
        self, make: Maker, make_vector: MakeVector, context: RunContext
    ) -> None:
        """A plane falls to the east, but the known stream goes to the south."""
        values = np.tile(100 - np.arange(6.0), (6, 1))
        streams = make_vector(line((0, 2), (5, 2)), srid=UTM)
        lower = tools.burn_streams(make(values), streams, context=context)
        codes = cells(tools.flow_direction_d8(lower, context=context))
        assert (codes[1:-1, 1] != 0).all()
        assert all(walk(codes, (row, 0))[-1][1] == 2 for row in range(6))

    def test_polygons_degrees_and_wrong_use(
        self, make: Maker, make_vector: MakeVector, context: RunContext
    ) -> None:
        lake = make_vector(
            f"POLYGON(({X + 1} {Y - 1},{X + 19} {Y - 1},{X + 19} {Y - 9},"
            f"{X + 1} {Y - 9},{X + 1} {Y - 1}))",
            srid=UTM,
        )
        raster = make([[5, 5, 5]])
        degrees = tools.reproject_vector(lake, crs=4326, context=context)
        for layer in (lake, degrees):
            result = tools.burn_streams(raster, layer, depth=2, context=context)
            same(result, [[3, 3, 5]])
        far = make_vector(cell(90, 90), srid=UTM)
        with pytest.raises(ToolError, match="No stream is on"):
            tools.burn_streams(raster, far, context=context)


# --- catchments


@pytest.fixture
def valley(make: Maker) -> tuple[Raster, Raster]:
    """Two streams from the north that meet, and flow on to the south.

    The last column flows out to the east.
    """
    direction = make([[1, 4, 4, 1], [1, 4, 8, 1], [1, 4, 16, 1], [1, 0, 16, 1]])
    streams = make([[0, 1, 1, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 0, 0]], "uint8")
    return direction, streams


def test_sub_basins_by_hand(
    context: RunContext, workspace: Workspace, valley: tuple[Raster, Raster]
) -> None:
    direction, streams = valley
    result = tools.sub_basins(streams, direction, context=context)
    columns = "section, next_section, cells, area, ST_Area(geom)"
    # The sections begin in the first row; the third where they meet.
    assert read_rows(workspace, result, columns) == [
        (1, 3, 4, 400, 400),
        (2, 3, 2, 200, 200),
        (3, None, 6, 600, 600),
    ]
    links = cells(tools.stream_links(streams, direction, context=context))
    assert np.nan_to_num(links).tolist()[2] == [0, 3, 0, 0]


def test_sub_basins_like_a_slow_version(
    make: Maker, context: RunContext, workspace: Workspace
) -> None:
    direction = tools.flow_direction_d8(make(rough(5, 25, 28)), context=context)
    water = tools.flow_accumulation(direction, context=context)
    streams = tools.stream_network(water, limit=6, context=context)
    codes, marks = cells(direction), cells(streams) == 1
    links = cells(tools.stream_links(streams, direction, context=context))
    size: dict[int, int] = {}
    for place in np.argwhere(~np.isnan(codes)).tolist():
        for step in walk(codes, tuple(place)):
            if marks[step]:
                size[int(links[step])] = size.get(int(links[step]), 0) + 1
                break
    result = tools.sub_basins(streams, direction, context=context)
    assert dict(read_rows(workspace, result, "section, cells")) == size
    assert read_rows(workspace, result, "bool_and(ST_IsValid(geom)) OVER ()")[0][0]


# --- ways


class TestWays:
    COLUMNS = "point, length, ST_AsText(ST_GeometryN(geom, 1))"

    def test_downstream_by_hand(
        self,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
        valley: tuple[Raster, Raster],
    ) -> None:
        direction, _ = valley
        points = make_vector(
            cell(0, 2, dx=3, dy=-4), cell(1, 3), cell(50, 50), cell(2, 0), srid=UTM
        )
        result = tools.trace_downstream(direction, points, context=context)
        assert read_rows(workspace, result, self.COLUMNS) == approx(
            [
                (1, 20 + ROOT, line((0, 2), (1, 2), (2, 1), (3, 1))),
                (4, 20, line((2, 0), (2, 1), (3, 1))),
            ]
        )
        text = log(context)
        assert "Point 3 is not on a cell with a direction" in text
        assert "Point 2 is where the water leaves" in text
        chosen = dataclasses.replace(points, fids=(2,))
        with pytest.raises(ToolError, match="No point is at a place"):
            tools.trace_downstream(direction, chosen, context=context)

    def test_longest_by_hand(
        self,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
        valley: tuple[Raster, Raster],
    ) -> None:
        direction, _ = valley
        points = make_vector(cell(3, 1), cell(1, 1), cell(0, 0), srid=UTM)
        result = tools.longest_flow_path(direction, points, context=context)
        rows = read_rows(workspace, result, self.COLUMNS)
        # From the corner: one step to the east and three to the south.
        assert rows == approx(
            [
                (1, 40, line((0, 0), (0, 1), (1, 1), (2, 1), (3, 1))),
                (2, 20, line((0, 0), (0, 1), (1, 1))),
            ]
        )
        assert "Point 3 gets no water from other cells" in log(context)

    def test_like_a_slow_version(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        direction = tools.flow_direction_d8(make(rough(5, 25, 28)), context=context)
        codes = cells(direction)
        ways = {
            tuple(place): walk(codes, tuple(place))
            for place in np.argwhere(~np.isnan(codes)).tolist()
        }
        ends = sorted(ways, key=lambda place: -sum(place in w for w in ways.values()))
        chosen = ends[:12]
        points = make_vector(*[cell(*place) for place in chosen], srid=UTM)
        expected = [
            max(
                metres(way[: way.index(place) + 1])
                for way in ways.values()
                if place in way
            )
            for place in chosen
        ]
        result = tools.longest_flow_path(direction, points, context=context)
        rows = read_rows(workspace, result, "point, length, ST_Length(geom)")
        assert rows == approx(
            [(number, length, length) for number, length in enumerate(expected, 1)]
        )

    @pytest.mark.parametrize("tool", ["trace_downstream", "longest_flow_path"])
    def test_wrong_use(
        self, make: Maker, make_vector: MakeVector, context: RunContext, tool: str
    ) -> None:
        points = make_vector(cell(0, 0), srid=UTM)
        with pytest.raises(ToolError, match="run in circles"):
            tools[tool](make([[1, 16]]), points, context=context)
        with pytest.raises(ToolError, match="system in metres"):
            tools[tool](
                make([[1, 0]], srid=4326, corner=(15, 45)), points, context=context
            )
        with pytest.raises(ToolError, match="no single points"):
            tools[tool](
                make([[1, 0]]),
                make_vector(line((0, 0), (0, 1)), srid=UTM),
                context=context,
            )


# --- more checks of the older tools


def test_snapping_by_hand(
    make: Maker, make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    """The most water within the distance, and the nearest cell if two are equal."""
    water = make([[1, 8, 1, 1, 9], [1, 1, 1, 8, NAN]])
    points = make_vector(cell(0, 2, dx=1), cell(0, 0), cell(1, 4), srid=UTM)

    def snapped(distance: float) -> list[tuple[Any, ...]]:
        result = tools.snap_pour_points(
            points, water, distance=distance, context=context
        )
        columns = (
            f"moved, accumulation, round((ST_X(ST_GeometryN(geom, 1)) - {X} - 5) / 10),"
            f" round(({Y} - ST_Y(ST_GeometryN(geom, 1)) - 5) / 10)"
        )
        return read_rows(workspace, result, columns)

    # For the first point, the 8 in the same row is 11 m away and the other 13.5 m.
    assert snapped(15) == approx([(11, 8, 1, 0), (10, 8, 1, 0), (10, 9, 4, 0)])
    assert snapped(25)[0] == approx([(19, 9, 4, 0)])[0]
    # Without a distance, points go to the centre of their own cell.
    assert snapped(0)[0] == approx([(1, 1, 2, 0)])[0]
    assert snapped(0)[2][:2] == (None, None)


def test_streams_to_lines_by_hand(
    context: RunContext, workspace: Workspace, valley: tuple[Raster, Raster]
) -> None:
    direction, streams = valley
    order = tools.stream_order_strahler(streams, direction, context=context)
    result = tools.streams_to_lines(order, direction, context=context)
    columns = "value, length, ST_AsText(ST_GeometryN(geom, 1))"
    assert sorted(read_rows(workspace, result, columns)) == approx(
        [
            (1, 20, line((0, 1), (1, 1), (2, 1))),
            (1, 10 + ROOT, line((0, 2), (1, 2), (2, 1))),
            (2, 10, line((2, 1), (3, 1))),
        ]
    )


def test_watersheds_like_a_slow_version(
    make: Maker, make_vector: MakeVector, context: RunContext
) -> None:
    """Every cell belongs to the first outlet that its water comes to."""
    direction = tools.flow_direction_d8(make(rough(7, 20, 22)), context=context)
    codes = cells(direction)
    places = [(3, 4), (10, 10), (12, 7), (15, 18), (19, 3), (8, 16)]
    points = make_vector(*[cell(*place) for place in places], srid=UTM)
    result = cells(tools.watershed_from_points(direction, points, context=context))
    expected = np.full(codes.shape, NAN)
    for start in np.argwhere(~np.isnan(codes)).tolist():
        for step in walk(codes, tuple(start)):
            if step in places:
                expected[tuple(start)] = places.index((step[0], step[1])) + 1
                break
    np.testing.assert_array_equal(result, expected)
    assert len(np.unique(expected[~np.isnan(expected)])) == len(places)


# --- volume


class TestReservoir:
    COLUMNS = "zone, level, depth, area, volume"

    def box(self, west: int, north: int, east: int, south: int) -> str:
        x1, x2 = X + 10 * west, X + 10 * east
        y1, y2 = Y - 10 * north, Y - 10 * south
        return f"POLYGON(({x1} {y1},{x2} {y1},{x2} {y2},{x1} {y2},{x1} {y1}))"

    def test_by_hand(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        raster = make([[1, 2, 4, 9], [5, 5, 5, NAN]])
        zones = make_vector(
            self.box(0, 0, 3, 1), self.box(0, 1, 2, 2), self.box(2, 0, 4, 1), srid=UTM
        )
        result = tools.reservoir_volume_curve(
            raster, zones, steps=2, highest_level=5, context=context
        )
        assert read_rows(workspace, result, self.COLUMNS) == approx(
            [
                (1, 1, 0, 0, 0),
                (1, 3, 2, 200, 300),
                (1, 5, 4, 300, 800),
                (3, 4, 0, 0, 0),
                (3, 4.5, 0.5, 100, 50),
                (3, 5, 1, 100, 100),
            ]
        )
        assert "Polygon 2 has no cells below the highest level" in log(context)
        # Up to the highest point.
        first = dataclasses.replace(zones, fids=(1,))
        result = tools.reservoir_volume_curve(raster, first, steps=1, context=context)
        assert read_rows(workspace, result, self.COLUMNS) == approx(
            [(1, 1, 0, 0, 0), (1, 4, 3, 200, 500)]
        )
        with pytest.raises(ToolError, match="No polygon has cells below"):
            tools.reservoir_volume_curve(
                raster, first, highest_level=1, context=context
            )

    def test_like_a_flood(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        """A bowl has the same volume as in the tool for floods."""
        row, column = np.indices((21, 21)) - 10
        raster = make(np.hypot(row, column) * 0.7, "float64")
        zones = make_vector(self.box(0, 0, 21, 21), srid=UTM)
        result = tools.reservoir_volume_curve(
            raster, zones, steps=1, highest_level=5.3, context=context
        )
        flood = tools.flood_extent_by_water_level(
            raster, make_vector(cell(10, 10), srid=UTM), level=5.3, context=context
        )
        assert read_rows(workspace, result, "area, volume")[1] == pytest.approx(
            read_rows(workspace, flood, "area, volume")[0]
        )

    def test_degrees_and_touched_cells(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        raster = make([[1, 2]], srid=4326, corner=(15, 60), size=0.001)
        zones = make_vector(
            "POLYGON((15 60,15.0012 60,15.0012 59.999,15 59.999,15 60))",
            "POLYGON((15 60,15.002 60,15.002 59.999,15 59.999,15 60))",
            srid=4326,
        )
        found = [
            read_rows(
                workspace,
                tools.reservoir_volume_curve(
                    raster,
                    zones,
                    steps=1,
                    highest_level=2.5,
                    all_touched=touched,
                    context=context,
                ),
                "zone, area, volume",
            )
            for touched in (False, True)
        ]
        size = found[0][1][1]
        assert size == pytest.approx(55.8 * 111.4, rel=0.01)
        assert found[0][1] == (1, size, pytest.approx(1.5 * size))
        assert found[1][1] == (1, 2 * size, pytest.approx(2 * size))
