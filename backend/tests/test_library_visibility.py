"""Integration: who sees whom, over terrain and between buildings."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, X, Y, cells, log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import visibility
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
UTM = 32633


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    folder = tmp_path / "sources"
    folder.mkdir()
    return Maker(folder)


def point(x: float, y: float) -> str:
    """Return a point, in metres from the upper left corner of the raster."""
    return f"POINT({X + x} {Y - y})"


def box(west: float, north: float, east: float, south: float) -> str:
    """Return a rectangle, in metres from the corner."""
    corners = [
        (west, north),
        (east, north),
        (east, south),
        (west, south),
        (west, north),
    ]
    return f"POLYGON(({', '.join(f'{X + x} {Y - y}' for x, y in corners)}))"


# --- viewshed


def test_number_of_points_that_see_a_cell(
    make: Maker, make_vector: MakeVector, context: RunContext
) -> None:
    """A wall in the middle, with two points on its left and one on its right."""
    heights = np.zeros((5, 21))
    heights[:, 10] = 100
    raster = make(heights)
    points = make_vector(point(35, 25), point(55, 25), point(155, 25), srid=UTM)
    result = cells(tools.viewshed(points, raster, count=True, context=context))
    assert (result[:, :10] == 2).all()
    assert (result[:, 10] == 3).all()
    assert (result[:, 11:] == 1).all()
    either = cells(tools.viewshed(points, raster, context=context))
    assert (either == 1).all()
    # Two points in the same cell count twice, also for the cells next to them.
    twice = make_vector(point(34, 25), point(36, 25), srid=UTM)
    result = cells(tools.viewshed(twice, raster, count=True, context=context))
    assert (result[:, :11] == 2).all()
    assert (result[:, 11:] == 0).all()
    near = cells(
        tools.viewshed(
            twice, raster, count=True, maximum_distance=10.5, context=context
        )
    )
    assert near[1:4, 2:5].tolist() == [[0, 2, 0], [2, 2, 2], [0, 2, 0]]


# --- between points


class TestIntervisibility:
    COLUMNS = "from_point, to_point, visible, distance, too_low"

    def test_over_a_wall(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        """A wall of 10 m in the middle between two points 200 m apart."""
        heights = np.zeros((3, 30))
        heights[:, 14] = 10
        raster = make(heights)
        points = make_vector(point(45, 15), point(245, 15), point(125, 15), srid=UTM)
        settings: dict[str, Any] = {"curvature": False, "context": context}
        result = tools.intervisibility(
            points, points, raster, observer_height=2, target_height=1, **settings
        )
        rows = read_rows(workspace, result, self.COLUMNS)
        # The line from 2 m over the wall is at 18 m above the other point.
        length = pytest.approx(200, rel=1e-3)
        assert rows[0] == (1, 2, False, length, pytest.approx(17, abs=1e-6))
        assert rows[1] == (1, 3, True, pytest.approx(80, rel=1e-3), 0)
        assert len(rows) == 6
        assert "2 of 6 pairs are visible" in log(context)
        # If the target is as high as the line, it is seen.
        for height, seen in ((17.9, False), (18.1, True)):
            result = tools.intervisibility(
                points,
                points,
                raster,
                target_height=height,
                observer_height=2,
                **settings,
            )
            assert read_rows(workspace, result, self.COLUMNS)[0][2] == seen
        high = tools.intervisibility(
            points, points, raster, observer_height=30, target_height=0, **settings
        )
        assert read_rows(workspace, high, self.COLUMNS)[0][2] is True
        shape = read_rows(workspace, high, "ST_AsText(ST_GeometryN(geom, 1))")[0][0]
        assert shape == f"LINESTRING({X + 45} {Y - 15},{X + 245} {Y - 15})"

    def test_settings(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        heights = np.zeros((3, 30))
        heights[:, 14] = 10
        raster = make(heights)
        eye = make_vector(point(45, 15), srid=UTM)
        targets = make_vector(point(45, 15), point(245, 15), point(95, 15), srid=UTM)

        def pairs(**settings: Any) -> list[tuple[Any, ...]]:
            result = tools.intervisibility(
                eye, targets, raster, context=context, **settings
            )
            return read_rows(workspace, result, "to_point, visible")

        # The first target is at the same place as the point.
        assert pairs() == [(2, False), (3, True)]
        assert pairs(only_visible=True) == [(3, True)]
        assert pairs(maximum_distance=100) == [(3, True)]
        with pytest.raises(ToolError, match="no two points within"):
            pairs(maximum_distance=10)
        hidden = dataclasses.replace(targets, fids=(2,))
        with pytest.raises(ToolError, match="No points see each other"):
            tools.intervisibility(
                eye, hidden, raster, only_visible=True, context=context
            )

    def test_the_earth_is_round(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        """Over 20 km, the ground sinks by 0.87 * 20² / (2 * 6371) km = 27.3 m."""
        raster = make(np.zeros((3, 210)), size=100)
        points = make_vector(point(150, 150), point(20_150, 150), srid=UTM)
        settings: dict[str, Any] = {
            "observer_height": 5,
            "target_height": 5,
            "maximum_distance": 30_000,
            "context": context,
        }
        flat = tools.intervisibility(
            points, points, raster, curvature=False, **settings
        )
        assert read_rows(workspace, flat, "visible, too_low")[0] == (True, 0)
        result = tools.intervisibility(points, points, raster, **settings)
        [(seen, low), _] = read_rows(workspace, result, "visible, too_low")
        assert not seen
        # The best line touches the ground where the drop is h: 5 m need
        # sqrt(2 R 5 / 0.87) = 8.56 km; the other 11.44 km need 8.93 m.
        radius = 6_371_000 / 0.87
        distance = read_rows(workspace, result, "distance")[0][0]
        rest = distance - math.sqrt(2 * radius * 5)
        assert low == pytest.approx(rest**2 / (2 * radius) - 5, abs=0.01)

    def test_other_systems_and_gaps(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        heights = np.zeros((3, 30))
        heights[:, 20] = NAN
        raster = make(heights)
        points = make_vector(point(45, 15), srid=UTM)
        targets = make_vector(point(105, 15), point(245, 15), point(900, 0), srid=UTM)
        degrees = tools.reproject_vector(targets, crs=4326, context=context)
        result = tools.intervisibility(points, degrees, raster, context=context)
        assert result.srid == UTM
        rows = read_rows(workspace, result, "to_point, distance, ST_Length(geom)")
        assert rows == [(1, pytest.approx(60, rel=1e-3), pytest.approx(60, abs=1e-3))]
        assert "2 pairs were left out" in log(context)
        far = dataclasses.replace(targets, fids=(2, 3))
        with pytest.raises(ToolError, match="No pair of points has heights"):
            tools.intervisibility(points, far, raster, context=context)

    def test_too_many(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        points = make_vector(*[point(10 * i + 5, 5) for i in range(5)], srid=UTM)
        monkeypatch.setattr(visibility, "MOST_PAIRS", 10)
        with pytest.raises(ToolError, match="more than 10 pairs"):
            tools.intervisibility(points, points, make([[0] * 5]), context=context)
        polygon = make_vector(box(0, 0, 10, 10), srid=UTM)
        with pytest.raises(ToolError, match="no single points"):
            tools.intervisibility(polygon, points, make([[0] * 5]), context=context)


# --- between buildings


def sees(x: float, y: float, walls: list[tuple[float, float, float, float]]) -> bool:
    """Whether 0, 0 sees a place, tested wall by wall."""
    for ax, ay, bx, by in walls:
        first = ax * y - ay * x
        second = bx * y - by * x
        start = -(ax * (by - ay) - ay * (bx - ax))
        end = (x - ax) * (by - ay) - (y - ay) * (bx - ax)
        if first * second < 0 and start * end < 0:
            return False
    return True


class TestVisibleArea:
    CIRCLE = 64 * math.sin(math.tau / 128)

    def test_nothing_in_the_way(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        points = make_vector(point(0, 0), srid=UTM)
        far = make_vector(box(900, 0, 950, 50), point(5, 5), srid=UTM)
        result = tools.visible_area_in_2d(
            points, far, maximum_distance=100, context=context
        )
        rows = read_rows(
            workspace,
            result,
            "name, value, visible_area, visible_percent, ST_Area(geom)",
        )
        area = self.CIRCLE * 1e4
        assert rows == approx([("f1", 1, area, 100, area)])

    def test_behind_a_wall(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        """A wall of 20 m, 10 m away, hides a quarter of the circle but a triangle."""
        points = make_vector(point(0, 0), srid=UTM)
        wall = make_vector(
            f"LINESTRING({X + 10} {Y + 10}, {X + 10} {Y - 10})", srid=UTM
        )
        result = tools.visible_area_in_2d(
            points, wall, maximum_distance=100, context=context
        )
        [(area, percent, simple)] = read_rows(
            workspace, result, "visible_area, visible_percent, ST_IsValid(geom)"
        )
        expected = self.CIRCLE * 1e4 * 0.75 + 100
        assert (area, simple) == (pytest.approx(expected), True)
        assert percent == pytest.approx(100 * expected / (self.CIRCLE * 1e4))

    def test_inside_a_building(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        """A room with an L shape, seen from its corner and from one end."""
        room = (
            f"POLYGON(({X} {Y}, {X + 30} {Y}, {X + 30} {Y - 10}, {X + 10} {Y - 10},"
            f" {X + 10} {Y - 30}, {X} {Y - 30}, {X} {Y}))"
        )
        points = make_vector(point(5, 5), point(25, 5), srid=UTM)
        result = tools.visible_area_in_2d(
            points, make_vector(room, srid=UTM), context=context
        )
        [(corner,), (end,)] = read_rows(workspace, result, "visible_area")
        # From 5, 5 the corner at 10, 10 is on the diagonal: both arms lose
        # nothing up to the diagonal lines through that corner.
        assert corner == pytest.approx(500)
        # From 25, 5 the line past the corner goes down by 5 in 15, so at the far
        # wall it is at 5 + 25 / 3: a triangle of 10 by 10 / 3 is seen of the arm.
        assert end == pytest.approx(300 + 10 * 10 / 3 / 2)

    def test_like_a_slow_version(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        """Random places are inside the area exactly if no wall is in between."""
        rng = np.random.default_rng(6)
        shapes, walls = [], []
        for x, y, width, height in rng.uniform(
            (-45, -45, 2, 2), (45, 45, 25, 25), (25, 4)
        ):
            if x - 2 < 0 < x + width + 2 and y - 2 < 0 < y + height + 2:
                continue
            shapes.append(box(x, y, x + width, y + height))
            corners = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
            walls += [
                (*a, *b)
                for a, b in zip(corners, [*corners[1:], corners[0]], strict=True)
            ]
        a, b = rng.uniform(-50, 50, (2, 6, 2))
        for (x1, y1), (x2, y2) in zip(a.tolist(), b.tolist(), strict=True):
            shapes.append(f"LINESTRING({X + x1} {Y - y1}, {X + x2} {Y - y2})")
            walls.append((x1, y1, x2, y2))
        result = tools.visible_area_in_2d(
            make_vector(point(0, 0), srid=UTM),
            make_vector(*shapes, srid=UTM),
            maximum_distance=50,
            context=context,
        )
        places = rng.uniform(-35, 35, (500, 2)).tolist()
        points = make_vector(*[point(x, y) for x, y in places], srid=UTM)
        query = tools.select_by_location(points, result, context=context)
        found = set(query.fids)
        expected = {i for i, (x, y) in enumerate(places, 1) if sees(x, y, walls)}
        assert found == expected
        assert 20 < len(expected) < 480

    def test_on_a_wall_and_in_degrees(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        points = make_vector(point(0, 0), point(0, -50), srid=UTM)
        wall = make_vector(f"LINESTRING({X - 50} {Y}, {X + 50} {Y})", srid=UTM)
        result = tools.visible_area_in_2d(
            points, wall, maximum_distance=20, context=context
        )
        # On the wall, both sides are seen.
        whole = self.CIRCLE * 400
        assert read_rows(workspace, result, "visible_area") == approx([(whole,)] * 2)
        degrees = tools.reproject_vector(points, crs=4326, context=context)
        result = tools.visible_area_in_2d(
            dataclasses.replace(degrees, fids=(2,)),
            wall,
            maximum_distance=100,
            context=context,
        )
        assert result.srid == 4326
        [(area, percent, stored)] = read_rows(
            workspace,
            result,
            "visible_area, visible_percent, ST_Area(ST_Transform(geom, 32633))",
        )
        assert stored == pytest.approx(area, rel=1e-6)
        # The wall is 50 m away: 45 degrees on each side are covered.
        assert percent == pytest.approx(
            100 * (0.75 + 2500 / (self.CIRCLE * 1e4)), abs=0.01
        )

    def test_empty_obstacles_and_wrong_use(
        self,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        points = make_vector(point(0, 0), srid=UTM)
        blocks = make_vector(box(5, 5, 9, 9), srid=UTM)
        with pytest.raises(ToolError, match="no single points"):
            tools.visible_area_in_2d(blocks, points, context=context)
        monkeypatch.setattr(visibility, "_MOST_WALLS", 100)
        with pytest.raises(ToolError, match="more than 100 walls"):
            tools.visible_area_in_2d(points, blocks, context=context)
        many = make_vector(*[point(i, 0) for i in range(1001)], srid=UTM)
        with pytest.raises(ToolError, match="1,001 points are too many"):
            tools.visible_area_in_2d(many, blocks, context=context)
