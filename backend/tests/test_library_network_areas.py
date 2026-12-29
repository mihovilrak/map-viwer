"""Integration: areas within reach along a network, and lines of equal cost."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import _network as net
from mapviewer.postgis import Workspace
from network_data import SQUARES, make_lines, points

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
FIELDS = 'point, "limit", length'
WKT = "ST_AsText(ST_SnapToGrid(geom, 0.001))"


class TestLines:
    @pytest.mark.parametrize(
        ("places", "settings", "expected"),
        [
            # 30 to the left, 50 to the right.
            ([(30, 4)], {"limits": "50"}, [(1, 50, 80)]),
            # Past the crossing: 80 left, 20 to it, 60 right and 60 up.
            ([(80, 0)], {"limits": "80"}, [(1, 80, 80 + 20 + 120)]),
            # The parts reached from both ends of a line meet: 400 in all.
            ([(100, 0)], {"limits": "199"}, [(1, 199, 100 + 2 * 199)]),
            ([(100, 0)], {"limits": "200"}, [(1, 200, 500)]),
            ([(100, 0)], {"limits": "1e6"}, [(1, 1e6, 500)]),
            # Several limits, largest first, each once.
            (
                [(0, 0), (1000, 0)],
                {"limits": "20; 10, 20"},
                [(1, 20, 20), (1, 10, 10), (2, 20, 20), (2, 10, 10)],
            ),
            # Together, ground is counted once.
            (
                [(0, 0), (10, 0), (1000, 0)],
                {"limits": "20", "areas": "for all points together"},
                [(None, 20, 50)],
            ),
            # Minutes: 100 m a minute, the second line twice as fast.
            (
                [(100, 0)],
                {"limits": "0.25", "cost": "time", "cost_field": "speed"},
                [(1, 0.25, 25 + 50 + 25)],
            ),
        ],
    )
    def test_reach(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        places: list[tuple[float, float]],
        settings: dict[str, Any],
        expected: list[tuple[Any, ...]],
    ) -> None:
        layer = make_lines(workspace, *zip(SQUARES, [6, 12, 6, 6, 6], strict=True))
        result = tools.service_area_lines(
            layer, make_vector(*points(*places)), context=context, **settings
        )
        assert read_rows(workspace, result, FIELDS) == approx(expected)
        assert read_rows(workspace, result, "ST_Length(geom)") == approx(
            [row[2:] for row in expected]
        )

    def test_shape_and_attributes(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        result = tools.service_area_lines(
            layer, make_vector("POINT(200 0)"), limits="120", context=context
        )
        # Line 2 whole and 20 of line 1 and 4; line 3 round its corner.
        assert read_rows(workspace, result, "name, value, ST_AsText(geom)") == [
            (
                "f1",
                1.0,
                "MULTILINESTRING((80 0,100 0),(100 0,200 0,200 100,180 100),"
                "(100 0,100 20))",
            )
        ]

    @pytest.mark.parametrize(
        ("travel", "expected"),
        [
            # Forward from 50: only up to 80 on the one-way line.
            ("from the points", "MULTILINESTRING((50 0,80 0))"),
            ("to the points", "MULTILINESTRING((20 0,50 0))"),
        ],
    )
    def test_one_way(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        travel: str,
        expected: str,
    ) -> None:
        layer = make_lines(workspace, (SQUARES[0], None, "yes"))
        result = tools.service_area_lines(
            layer,
            make_vector("POINT(50 0)"),
            limits="30",
            travel=travel,
            direction_field="one way",
            context=context,
        )
        assert read_rows(workspace, result, WKT) == [(expected,)]

    def test_free_lines_and_dead_ends(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # The first line costs nothing; the last cannot be left from its end.
        layer = make_lines(
            workspace,
            ("LINESTRING(0 0, 100 0)", 0),
            ("LINESTRING(100 0, 200 0)", 100),
            ("LINESTRING(500 0, 600 0)", 1, "yes"),
        )
        result = tools.service_area_lines(
            layer,
            make_vector(*points((0, 0), (600, 0))),
            limits="25",
            cost="field",
            cost_field="speed",
            direction_field="one way",
            context=context,
        )
        assert read_rows(workspace, result, f"{FIELDS}, geom IS NULL") == approx(
            [(1, 25, 125, False), (2, 25, 0, True)]
        )

    def test_random_networks(self, workspace: Workspace, context: RunContext) -> None:
        # Walk along all lines in steps of 5 cm and look which steps are in reach.
        random = np.random.default_rng(7)
        spots = random.uniform(0, 100, (8, 2))
        pairs = [(i, j) for i in range(8) for j in range(i) if random.random() < 0.4]
        shape = "LINESTRING({} {}, {} {})"
        layer = make_lines(
            workspace, *(shape.format(*spots[i], *spots[j]) for i, j in pairs)
        )
        size = np.full((8, 8), np.inf)
        np.fill_diagonal(size, 0)
        for i, j in pairs:
            size[i, j] = size[j, i] = math.dist(spots[i], spots[j])
        costs = size.copy()
        for k in range(8):
            costs = np.minimum(costs, costs[:, k, None] + costs[None, k])
        start = pairs[0][0]
        expected = 0.0
        for i, j in pairs:
            steps = np.arange(0.025, size[i, j], 0.05)
            way = np.minimum(
                costs[start, i] + steps, costs[start, j] + size[i, j] - steps
            )
            expected += 0.05 * (way <= 60).sum()
        stop = workspace.create_vector(
            net.sql.SQL("SELECT ST_SetSRID(ST_MakePoint({}, {}), 3765) AS geom").format(
                *spots[start].tolist()
            ),
            srid=3765,
        )
        result = tools.service_area_lines(
            layer, stop, limits="60", connect="line ends", tolerance=0, context=context
        )
        [(length,)] = read_rows(workspace, result, "length")
        assert length == pytest.approx(expected, abs=1)

    @pytest.mark.parametrize(
        ("limits", "message"),
        [
            ("", "numbers separated by commas"),
            ("a", "numbers separated by commas"),
            ("0, 5", "above 0"),
            ("-5", "above 0"),
            ("nan", "numbers separated by commas"),
            (",".join(map(str, range(1, 22))), "at most 20"),
        ],
    )
    def test_wrong_limits(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        limits: str,
        message: str,
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.service_area_lines(
                make_lines(workspace, *SQUARES),
                make_vector("POINT(0 0)"),
                limits=limits,
                context=context,
            )

    def test_too_large(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        monkeypatch.setattr(net, "MAX_ROUTE_POINTS", 2)
        with pytest.raises(ToolError, match="too large together"):
            tools.service_area_lines(layer, make_vector("POINT(0 0)"), context=context)


class TestPolygons:
    def test_strip(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        result = tools.service_area_polygons(
            layer,
            make_vector("POINT(50 0)"),
            limits="40, 20",
            gap=0,
            width=5,
            context=context,
        )
        # A strip of 10 metres with a half circle, of 64 sides, at both ends.
        ends = 64 / 2 * 25 * math.sin(2 * math.pi / 64)
        columns = 'point, "limit", area, ST_Area(geom), ST_XMin(geom), ST_XMax(geom)'
        assert read_rows(workspace, result, columns) == approx(
            [
                (1, 40, 800 + ends, 800 + ends, 5, 95),
                (1, 20, 400 + ends, 400 + ends, 25, 75),
            ]
        )

    @pytest.mark.parametrize(
        ("gap", "area"),
        [
            # A block of 100 by 100 metres with streets on all sides. The corners of
            # the hole get as round as the circle that closes the gaps.
            (0, 98 * 98),
            (50, 98 * 98 - (4 - math.pi) * 24**2),
            (99, 98 * 98 - (4 - math.pi) * 48.5**2),
            (101, 0),
            (500, 0),
        ],
    )
    def test_gaps(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        gap: float,
        area: float,
    ) -> None:
        layer = make_lines(workspace, "LINESTRING(0 0, 100 0, 100 100, 0 100, 0 0)")
        result = tools.service_area_polygons(
            layer, make_vector("POINT(0 0)"), gap=gap, width=1, context=context
        )
        whole = 100 * 100 + 400 + math.pi
        [(found, holes)] = read_rows(
            workspace, result, "area, ST_NumInteriorRings(ST_GeometryN(geom, 1))"
        )
        assert found == pytest.approx(whole - area, abs=15)
        assert holes == (1 if area else 0)

    def test_bays(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # Two arms, 40 metres apart: with a gap of 50 the bay between them is filled.
        layer = make_lines(workspace, "LINESTRING(100 0, 0 0, 0 40, 100 40)")
        areas = [
            read_rows(
                workspace,
                tools.service_area_polygons(
                    layer, make_vector("POINT(0 0)"), gap=gap, width=5, context=context
                ),
                "area",
            )[0][0]
            for gap in (30, 50)
        ]
        # A strip of 10 metres; or a box of 105 by 50 with a slightly rounded end.
        assert areas == pytest.approx([240 * 10 + 50, 105 * 50], rel=0.06)

    def test_dense_network(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # 42 streets of 2 km. In one piece, this buffer would need a lot of memory.
        shapes = [f"LINESTRING({x} 0, {x} 2000)" for x in range(0, 2001, 100)]
        shapes += [f"LINESTRING(0 {y}, 2000 {y})" for y in range(0, 2001, 100)]
        result = tools.service_area_polygons(
            make_lines(workspace, *shapes),
            make_vector("POINT(0 0)"),
            limits="10000",
            connect="crossing",
            context=context,
        )
        # A box of 2 km, 50 metres wider on each side, with round corners.
        area = 2000**2 + 4 * 2000 * 50 + math.pi * 50**2
        assert read_rows(workspace, result, "area") == [
            (pytest.approx(area, rel=1e-4),)
        ]

    def test_together_and_in_degrees(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, "LINESTRING(16 45, 16.1 45)", srid=4326)
        stops = make_vector(*points((16.03, 45), (16.07, 45)), srid=4326)
        result = tools.service_area_polygons(
            layer,
            stops,
            limits="1000",
            width=100,
            gap=200,
            areas="for all points together",
            context=context,
        )
        assert result.srid == 4326
        [(point, area, true_area, parts)] = read_rows(
            workspace,
            result,
            "point, area, ST_Area(geom::geography), ST_NumGeometries(geom)",
        )
        assert (point, parts) == (None, 2)
        assert area == pytest.approx(true_area, rel=2e-3)
        assert area == pytest.approx(2 * (2000 * 200 + math.pi * 100**2), rel=5e-3)

    def test_without_reach(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, (SQUARES[0], None, "yes"))
        stops = make_vector(*points((100, 0), (50, 0)))
        result = tools.service_area_polygons(
            layer, stops, direction_field="one way", limits="10", context=context
        )
        assert read_rows(workspace, result, "point") == [(2,)]
        assert "1 features without a geometry" in context.entries[-1].message
        only = dataclasses.replace(stops, fids=(2,))
        assert read_rows(
            workspace,
            tools.service_area_polygons(layer, only, context=context),
            "name",
        ) == [("f2",)]


def star(rays: int, length: float) -> list[str]:
    """Return lines from (0, 0) in all directions."""
    return [
        f"LINESTRING(0 0, {length * math.cos(a)} {length * math.sin(a)})"
        for a in np.arange(rays) / rays * math.tau
    ]


class TestContours:
    def test_star(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.isochrone_contours(
            make_lines(workspace, *star(16, 1000)),
            make_vector("POINT(0 0)"),
            interval=300,
            cell_size=10,
            context=context,
        )
        # Between two rays, triangles cut the corner: at most to cos(1/32) of the way.
        rows = read_rows(
            workspace,
            result,
            "cost, ST_Distance(geom, 'SRID=3765;POINT(0 0)'),"
            " ST_MaxDistance(geom, 'SRID=3765;POINT(0 0)'), ST_Length(geom)",
        )
        assert sorted(row[0] for row in rows) == [300, 600, 900]
        for cost, nearest, farthest, length in rows:
            assert nearest >= cost * math.cos(math.pi / 16) - 10
            assert farthest <= cost + 10
            sides = 32 * cost * math.sin(math.pi / 16)
            assert length == pytest.approx(sides, rel=0.05)

    def test_settings(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *((wkt, 6) for wkt in star(16, 1000)))
        stop = make_vector("POINT(0 0)")

        def costs(**settings: Any) -> list[float]:
            result = tools.isochrone_contours(
                layer, stop, cell_size=20, context=context, **settings
            )
            return sorted(row[0] for row in read_rows(workspace, result, "cost"))

        assert costs(interval=300, maximum_cost=700) == [300, 600]
        # Minutes at 6 km/h: 10 to the end.
        assert costs(interval=4, cost="time", cost_field="speed") == [4, 8]
        # Close to the rays only: each line falls into 16 pieces.
        assert len(costs(interval=900, reach=20)) == 16

    @pytest.mark.parametrize(
        ("travel", "one_way", "nearest"),
        [("from the points", "yes", 500), ("to the points", "-1", 500)],
    )
    def test_direction(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        travel: str,
        one_way: str,
        nearest: float,
    ) -> None:
        layer = make_lines(workspace, *((wkt, None, one_way) for wkt in star(8, 1000)))
        options: dict[str, Any] = {
            "travel": travel,
            "interval": 500,
            "cell_size": 20,
            "direction_field": "one way",
            "context": context,
        }
        result = tools.isochrone_contours(layer, make_vector("POINT(0 0)"), **options)
        distance = "ST_MaxDistance(geom, 'SRID=3765;POINT(0 0)')"
        [(farthest,)] = read_rows(
            workspace, dataclasses.replace(result, fids=(1,)), distance
        )
        assert farthest == pytest.approx(nearest, abs=20)
        options["travel"] = (
            "to the points" if travel == "from the points" else "from the points"
        )
        with pytest.raises(ToolError, match="have no area"):
            tools.isochrone_contours(layer, make_vector("POINT(0 0)"), **options)

    def test_in_degrees_and_several_points(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        shapes = [f"LINESTRING({x} 45, {x} 45.02)" for x in (16, 16.01, 16.02)] + [
            f"LINESTRING(16 {y}, 16.02 {y})" for y in (45, 45.01, 45.02)
        ]
        result = tools.isochrone_contours(
            make_lines(workspace, *shapes, srid=4326),
            make_vector(*points((16, 45), (16.02, 45.02)), srid=4326),
            connect="crossing",
            interval=600,
            cell_size=20,
            reach=2000,
            context=context,
        )
        assert result.srid == 4326
        rows = read_rows(
            workspace,
            result,
            "cost, ST_Distance(geom::geography, ST_Point(16, 45)::geography),"
            " ST_Distance(geom::geography, ST_Point(16.02, 45.02)::geography)",
        )
        # Around both corners; at right angles, straight triangles are no detour.
        assert [row[0] for row in rows].count(600) == 2
        for cost, one, two in rows:
            if cost == 600:
                assert min(one, two) == pytest.approx(600 / math.sqrt(2), rel=0.1)

    def test_wrong_use(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        stop = make_vector("POINT(0 0)")
        straight = make_lines(workspace, "LINESTRING(0 0, 100 0)")
        with pytest.raises(ToolError, match="have no area"):
            tools.isochrone_contours(straight, stop, cell_size=5, context=context)
        layer = make_lines(workspace, *star(4, 1000))
        with pytest.raises(ToolError, match="no result"):
            tools.isochrone_contours(layer, stop, interval=5000, context=context)
        with pytest.raises(ToolError, match="more than 5000 contours"):
            tools.isochrone_contours(layer, stop, interval=0.1, context=context)
        monkeypatch.setattr("mapviewer.library.network_areas.MAX_CELLS", 100)
        with pytest.raises(ToolError, match="Choose larger cells"):
            tools.isochrone_contours(layer, stop, context=context)
        monkeypatch.setattr(net, "MAX_VERTICES", 100)
        with pytest.raises(ToolError, match="too long for such small cells"):
            tools.isochrone_contours(layer, stop, cell_size=1, context=context)
