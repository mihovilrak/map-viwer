"""Integration: lines as a network, and routes in it."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import CancelledError, RunContext, ToolError, Vector, library, tools
from mapviewer.library import _network as net
from mapviewer.postgis import Workspace
from network_data import SQUARES, all_costs, make_lines, points
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
CROSS = ("LINESTRING(0 0, 100 0)", "LINESTRING(50 -50, 50 50)")
TEE = ("LINESTRING(0 0, 100 0)", "LINESTRING(30 0, 30 9)")
SHORT = ("LINESTRING(0 0, 99 0)", "LINESTRING(30 1, 30 9)")
LONG = ("LINESTRING(0 0, 99 0)", "LINESTRING(30 -1, 30 9)")
NEARLY = ("LINESTRING(0 0, 9 0)", "LINESTRING(9.5 0, 20 0)")
PARTLY = ("LINESTRING(0 0, 9 0)", "LINESTRING(5 0, 20 0)")
PARTS = "MULTILINESTRING((0 0, 9 0), (9 0, 9 9), (50 0, 60 0))"
LEGS = "from_point, to_point, cost, length"


def log_of(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def graph(context: RunContext, layer: Vector, **settings: Any) -> net.Network:
    return net.read(context, layer, **settings)[0]


class TestJoining:
    """How many edges and nodes lines give."""

    @pytest.mark.parametrize(
        ("shapes", "connect", "tolerance", "edges", "nodes"),
        [
            (SQUARES, "line ends", 0.1, 5, 6),
            # They cross without a common corner.
            (CROSS, "line ends", 0.1, 2, 4),
            (CROSS, "touching", 0.1, 2, 4),
            (CROSS, "crossing", 0.1, 4, 5),
            # A common corner in the middle of both.
            (
                ["LINESTRING(0 0, 50 0, 100 0)", "LINESTRING(50 -50, 50 0, 50 50)"],
                "touching",
                0.1,
                4,
                5,
            ),
            # The end of one lies on the other.
            (TEE, "line ends", 0, 2, 4),
            (TEE, "touching", 0, 3, 4),
            (TEE, "crossing", 0, 3, 4),
            # The end stops short of the other, or goes a little beyond it.
            (SHORT, "touching", 0.9, 2, 4),
            (SHORT, "touching", 1.1, 3, 4),
            (SHORT, "crossing", 1.1, 3, 4),
            (LONG, "crossing", 1.1, 3, 4),
            # Ends that nearly meet.
            (NEARLY, "line ends", 0.4, 2, 4),
            (NEARLY, "line ends", 0.5, 2, 3),
            # A closed line, and one that ends on itself.
            (["LINESTRING(0 0, 9 0, 9 9, 0 0)"], "crossing", 0.1, 1, 1),
            (["LINESTRING(0 0, 9 0, 9 9, 5 9, 5 0)"], "touching", 0.1, 2, 2),
            (["LINESTRING(0 0, 9 0, 9 9, 5 9, 5 -4)"], "touching", 0.1, 1, 2),
            (["LINESTRING(0 0, 9 0, 9 9, 5 9, 5 -4)"], "crossing", 0.1, 3, 3),
            # The same line twice; lines that lie partly on each other.
            (["LINESTRING(0 0, 9 0)"] * 2, "crossing", 0.1, 2, 2),
            (PARTLY, "crossing", 0.1, 4, 4),
            (PARTLY, "touching", 0.1, 4, 4),
            # Parts of a feature are lines of their own.
            ([PARTS], "touching", 0, 3, 5),
            # Three lines through one place.
            (
                [*CROSS, "LINESTRING(0 -50, 100 50)"],
                "crossing",
                0.1,
                6,
                7,
            ),
            # Lines shorter than the tolerance become a node.
            (
                [*NEARLY, "LINESTRING(9 0, 9.5 0)"],
                "touching",
                0.5,
                2,
                3,
            ),
            # Repeated corners.
            (["LINESTRING(0 0, 0 0, 5 0, 5 0, 9 0, 9 0)"], "crossing", 0.1, 1, 2),
        ],
    )
    def test_edges_and_nodes(
        self,
        workspace: Workspace,
        context: RunContext,
        shapes: list[str],
        connect: str,
        tolerance: float,
        edges: int,
        nodes: int,
    ) -> None:
        layer = make_lines(workspace, *shapes)
        found = graph(context, layer, connect=connect, tolerance=tolerance)
        used = np.unique(np.concatenate([found.tails, found.heads]))
        assert (len(found.low), len(used)) == (edges, nodes)
        assert np.isfinite(found.nodes).all()

    def test_shapes_and_lengths(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        bent = make_lines(
            workspace, "LINESTRING(0 0, 30 40, 30 100)", "LINESTRING(30 70, 90 70)"
        )
        found = graph(context, bent)
        assert found.lengths.tolist() == pytest.approx([80, 30, 60])
        assert found.fids.tolist() == [1, 1, 2]
        assert found.shape(0).tolist() == [[0, 0], [30, 40], [30, 70]]
        # Half of the first edge ends before the corner, 3/4 behind it.
        assert found.shape(0, 0.25, 0.75) == pytest.approx(
            np.array([[12, 16], [30, 40], [30, 50]])
        )
        assert found.shape(1, 1, 1).tolist() == [[30, 100], [30, 100]]

    def test_random_lines_cross_where_they_should(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        random = np.random.default_rng(4)
        ends = random.uniform(0, 1000, (25, 4))
        crossings = 0
        for i, (ax, ay, bx, by) in enumerate(ends.tolist()):
            for cx, cy, dx, dy in ends[:i]:
                system = np.array([[bx - ax, cx - dx], [by - ay, cy - dy]])
                share = np.linalg.solve(system, [cx - ax, cy - ay])
                crossings += bool((share > 0).all() and (share < 1).all())
        layer = make_lines(
            workspace, *(f"LINESTRING({a} {b}, {c} {d})" for a, b, c, d in ends)
        )
        found = graph(context, layer, connect="crossing", tolerance=0)
        assert len(found.nodes) == 50 + crossings
        assert len(found.low) == 25 + 2 * crossings
        whole = np.hypot(ends[:, 2] - ends[:, 0], ends[:, 3] - ends[:, 1]).sum()
        assert found.lengths.sum() == pytest.approx(whole)

    def test_long_lines_in_degrees(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        # In metres, the middle of the long line would be 1.5 km away from the end.
        layer = make_lines(
            workspace,
            "LINESTRING(15 45, 17 45)",
            "LINESTRING(16 45, 16 46)",
            srid=4326,
        )
        found = graph(context, layer)
        assert (len(found.low), len(found.nodes)) == (3, 4)
        # On the ellipsoid; the zone stretches lengths by up to 0.04 %.
        assert found.lengths == pytest.approx([78846, 78846, 111141], rel=1e-3)

    def test_blocks(
        self,
        workspace: Workspace,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(net, "MAX_PAIRS", 3)
        layer = make_lines(workspace, *CROSS)
        assert len(graph(context, layer, connect="crossing").low) == 4
        many = make_lines(workspace, *(f"LINESTRING(0 0, 9 {i})" for i in range(9)))
        with pytest.raises(ToolError, match="lower tolerance"):
            graph(context, many, connect="crossing")
        with pytest.raises(ToolError, match="lower tolerance"):
            graph(context, many, connect="line ends", tolerance=1000)


class TestCosts:
    @pytest.mark.parametrize(
        ("settings", "forward", "backward"),
        [
            ({}, [100, 100, 200, 100, 100], [100, 100, 200, 100, 100]),
            (
                # Minutes: 100 m at 6 km/h take one.
                {"cost": "time", "cost_field": "speed"},
                [1, 0.5, 100 / 1000],
                [1, 0.5, 100 / 1000],
            ),
            (
                {"cost": "time", "cost_field": "speed", "default_speed": 3},
                [1, 0.5, 4, 100 / 1000],
                [1, 0.5, 4, 100 / 1000],
            ),
            ({"cost": "time", "default_speed": 6}, [1, 1, 2, 1, 1], [1, 1, 2, 1, 1]),
            (
                {"cost": "field", "cost_field": "speed"},
                [6, 12, 0, 60],
                [6, 12, 0, 60],
            ),
        ],
    )
    def test_costs(
        self,
        workspace: Workspace,
        context: RunContext,
        settings: dict[str, Any],
        forward: list[float],
        backward: list[float],
    ) -> None:
        speeds = [6, 12, None, 0, 60]
        layer = make_lines(workspace, *zip(SQUARES, speeds, strict=True))
        found = graph(context, layer, **settings)
        assert found.forward == pytest.approx(forward)
        assert found.backward == pytest.approx(backward)

    def test_cost_of_a_feature_is_shared_by_its_parts(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        layer = make_lines(
            workspace,
            ("MULTILINESTRING((0 0, 10 0), (10 0, 40 0))", 80),
            "LINESTRING(20 0, 20 5)",
        )
        found = graph(context, layer, cost="field", cost_field="speed")
        # The third line is closed, so the second part is not cut.
        assert found.forward == pytest.approx([20, 60])
        assert "1 lines have no cost and are closed" in log_of(context)

    @pytest.mark.parametrize(
        ("value", "settings", "ways"),
        [
            ("yes", {}, "ahead"),
            (" YES ", {}, "ahead"),
            ("1.0", {}, "ahead"),
            ("-1", {}, "back"),
            ("TF", {}, "back"),
            ("no", {}, "both"),
            (None, {}, "both"),
            ("", {}, "both"),
            ("Einbahn č", {"forward_values": "x, einbahn Č"}, "ahead"),
            ("yes", {"forward_values": "", "backward_values": "yes"}, "back"),
        ],
    )
    def test_one_way(
        self,
        workspace: Workspace,
        context: RunContext,
        value: str | None,
        settings: dict[str, str],
        ways: str,
    ) -> None:
        layer = make_lines(workspace, ("LINESTRING(0 0, 10 0)", None, value))
        defaults = {p.name: p.default for p in net.DIRECTIONS}
        found = graph(
            context, layer, **defaults | {"direction_field": "one way"} | settings
        )
        assert np.isfinite(found.forward).all() == (ways != "back")
        assert np.isfinite(found.backward).all() == (ways != "ahead")
        assert ("No line is one-way" in log_of(context)) == (ways == "both")

    @pytest.mark.parametrize(
        ("settings", "message"),
        [
            ({"cost": "time"}, "speed field or a default speed"),
            ({"cost": "field"}, "a field is needed"),
            ({"cost_field": "speed"}, "only used if"),
            ({"default_speed": 5}, "only used if"),
            ({"cost": "time", "cost_field": "name"}, "no lines that can be used"),
            ({"cost": "time", "cost_field": "nothing"}, "no field"),
            ({"direction_field": "nothing"}, "no field"),
            ({"cost": "field", "cost_field": "speed"}, "negative, as for line 2"),
            ({"cost": "time", "cost_field": "speed"}, "negative, as for line 2"),
            (
                {
                    "direction_field": "one way",
                    "forward_values": "1, a",
                    "backward_values": "1.0",
                },
                '"1" is among the values for both',
            ),
        ],
    )
    def test_wrong_settings(
        self,
        workspace: Workspace,
        context: RunContext,
        settings: dict[str, Any],
        message: str,
    ) -> None:
        layer = make_lines(
            workspace, ("LINESTRING(0 0, 9 0)", 5), ("LINESTRING(9 0, 9 9)", -5)
        )
        with pytest.raises(ToolError, match=message):
            graph(context, layer, **settings)

    @pytest.mark.parametrize(
        ("shapes", "message"),
        [
            (["LINESTRING EMPTY"], "no lines|no features"),
            (["LINESTRING(5 5, 5 5)"], "no lines"),
            (["POINT(5 5)"], "expected lines"),
            (["POLYGON((0 0, 1 0, 1 1, 0 0))"], "expected lines"),
            (["LINESTRING(0 0, 0.05 0)"], "shorter than the tolerance"),
        ],
    )
    def test_no_network(
        self,
        workspace: Workspace,
        context: RunContext,
        shapes: list[str],
        message: str,
    ) -> None:
        with pytest.raises(ToolError, match=message):
            graph(context, make_lines(workspace, *shapes))

    def test_what_is_not_a_line(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        layer = make_lines(
            workspace,
            "POINT(5 5)",
            "LINESTRING EMPTY",
            "LINESTRING(7 7, 7 7)",
            "GEOMETRYCOLLECTION(POINT(1 1), LINESTRING(0 0, 9 0))",
        )
        assert graph(context, layer).fids.tolist() == [4]
        assert "1 lines have no length" in log_of(context)

    def test_too_large(
        self,
        workspace: Workspace,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(net, "MAX_VERTICES", 9)
        with pytest.raises(ToolError, match="at most 9"):
            graph(context, make_lines(workspace, *SQUARES))


def _random_network(seed: int) -> tuple[list[tuple[str, float, str | None]], list[Any]]:
    """Return lines between six places, with loops, twins and free ones, and arcs."""
    random = np.random.default_rng(seed)
    spots = random.permutation(40)[:6] * 10
    rows, arcs = [], []
    for _ in range(11):
        a, b = random.integers(0, 6, 2).tolist()
        # A corner of its own keeps lines between the same places apart.
        x, y = random.uniform(-300, -10, 2).tolist()
        cost = float(random.integers(0, 6))
        way = [None, "yes", "-1"][random.integers(0, 3)]
        rows.append((f"LINESTRING({spots[a]} 0, {x} {y}, {spots[b]} 0)", cost, way))
        if way != "-1":
            arcs.append((a, b, cost))
        if way != "yes":
            arcs.append((b, a, cost))
    return rows, [spots, arcs]


class TestRoutes:
    @pytest.mark.parametrize("seed", range(12))
    def test_random_networks(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        seed: int,
    ) -> None:
        rows, [spots, arcs] = _random_network(seed)
        used = sorted({n for a, b, _ in arcs for n in (a, b)})
        expected = all_costs(6, arcs)
        layer = make_lines(workspace, *rows)
        stops = make_vector(*points(*((float(spots[n]), 0) for n in used)))
        settings: dict[str, Any] = {
            "connect": "line ends",
            "cost": "field",
            "cost_field": "speed",
            "direction_field": "one way",
        }
        table = tools.origin_and_destination_matrix(
            layer, stops, stops, keep_unreachable=True, context=context, **settings
        )
        found = read_rows(workspace, table, "from_point, to_point, cost")
        assert found == approx(
            [
                (i, j, None if expected[a][b] == math.inf else expected[a][b])
                for i, a in enumerate(used, 1)
                for j, b in enumerate(used, 1)
            ]
        )
        # The edges of each route cost what the search says.
        network, segments = net.read(
            context, layer, forward_values="yes", backward_values="-1", **settings
        )
        network, [on] = net.snap(context, network, segments, [stops], 1)
        first, last = np.meshgrid(on.nodes, on.nodes, indexing="ij")
        routes = net.find_routes(context, network, first.ravel(), last.ravel())
        for route, (i, j, cost) in zip(routes, found, strict=True):
            if cost is None:
                assert route is None
                continue
            assert route is not None
            ways = np.where(route.ahead, network.forward[route.edges], 0)
            ways += np.where(route.ahead, 0, network.backward[route.edges])
            assert ways.sum() == pytest.approx(cost)
            place = on.nodes[i - 1]
            for edge, ahead in zip(route.edges, route.ahead, strict=True):
                ends = network.tails[edge], network.heads[edge]
                assert place == ends[0 if ahead else 1]
                place = ends[1 if ahead else 0]
            assert place == on.nodes[j - 1]

    @pytest.mark.parametrize(
        ("places", "settings", "expected"),
        [
            # In the middle of lines, a little beside them.
            ([(30, 5), (100, 60)], {}, [(1, 2, 130, 130)]),
            # On the same line, in both directions; at a node; three points.
            ([(30, 0), (80, 0)], {}, [(1, 2, 50, 50)]),
            ([(80, 0), (30, 0)], {}, [(1, 2, 50, 50)]),
            ([(0, 0), (200, 100)], {}, [(1, 2, 300, 300)]),
            ([(0, 0), (200, 0), (100, 100)], {}, [(1, 2, 200, 200), (2, 3, 200, 200)]),
            # Round the corner of a line with several segments.
            ([(200, 90), (190, 100)], {}, [(1, 2, 20, 20)]),
            # Nowhere to go: cost 0 and no line.
            ([(50, 0), (50, 3)], {}, [(1, 2, 0, 0)]),
            # Minutes: 100 m at 6 km/h and 100 m at 12 km/h.
            (
                [(0, 0), (200, 0)],
                {"cost": "time", "cost_field": "speed"},
                [(1, 2, 1.5, 200)],
            ),
            # The third line is free, so the way round is cheaper than 12.
            (
                [(100, 0), (200, 0)],
                {"cost": "field", "cost_field": "speed"},
                [(1, 2, 1, 300)],
            ),
        ],
    )
    def test_between_points(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        places: list[tuple[float, float]],
        settings: dict[str, Any],
        expected: list[tuple[Any, ...]],
    ) -> None:
        layer = make_lines(
            workspace, *zip(SQUARES[:4], [6, 12, 0, 1], strict=True), SQUARES[4]
        )
        result = tools.shortest_path_between_points(
            layer, make_vector(*points(*places)), context=context, **settings
        )
        assert read_rows(workspace, result, LEGS) == approx(expected)
        assert result.srid == 3765

    def test_the_shape_of_a_route(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(*points((100, 40), (200, 50), (200, 100)))
        result = tools.shortest_path_between_points(layer, stops, context=context)
        assert read_rows(workspace, result, "ST_AsText(ST_LineMerge(geom))") == [
            ("LINESTRING(100 40,100 0,200 0,200 50)",),
            ("LINESTRING(200 50,200 100)",),
        ]

    @pytest.mark.parametrize(
        ("start", "end", "cost"),
        [
            (30, 80, 50),
            # Against the direction: all the way round, 20 + 200 + 100 + 100 + 30.
            (80, 30, 350),
            (0, 100, 100),
            (100, 0, 300),
        ],
    )
    def test_one_way_on_the_same_line(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        start: float,
        end: float,
        cost: float,
    ) -> None:
        layer = make_lines(
            workspace,
            ("LINESTRING(0 0, 100 0)", None, "yes"),
            "LINESTRING(100 0, 100 100, 0 100, 0 0)",
        )
        result = tools.shortest_path_between_points(
            layer,
            make_vector(*points((start, 0), (end, 0))),
            direction_field="one way",
            context=context,
        )
        assert read_rows(workspace, result, "cost, length") == approx([(cost, cost)])

    def test_loops_and_twins(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # Two ways from 0 to 100, one of them twice as long, and a loop at 100.
        layer = make_lines(
            workspace,
            "LINESTRING(0 0, 0 50, 100 50, 100 0)",
            "LINESTRING(0 0, 100 0)",
            "LINESTRING(100 0, 200 0, 200 -100, 100 -100, 100 0)",
        )
        stops = make_vector(*points((0, 0), (100, 0), (200, -50), (200, 0), (50, 50)))
        result = tools.shortest_path_between_points(layer, stops, context=context)
        assert read_rows(workspace, result, "length") == approx(
            [(100,), (150,), (50,), (200,)]
        )

    def test_order_field(
        self, workspace: Workspace, context: RunContext, make_vector: MakeVector
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = workspace.create_vector(
            sql.SQL(
                "SELECT ST_SetSRID(ST_MakePoint(x, 0), 3765) AS geom, o AS"
                ' "50%% ""order""" FROM (VALUES (0, 3), (50, 1), (100, NULL), (200, 2))'
                " AS v(x, o)"
            ),
            srid=3765,
        )
        result = tools.shortest_path_between_points(
            layer, stops, order_field='50% "order"', context=context
        )
        assert read_rows(workspace, result, LEGS) == approx(
            [(2, 4, 150, 150), (4, 1, 200, 200)]
        )
        assert "1 points have no value" in log_of(context)

    def test_unreachable(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(*points((0, 0), (100, 0), (1050, 0)))
        result = tools.shortest_path_between_points(layer, stops, context=context)
        assert read_rows(workspace, result, LEGS) == approx([(1, 2, 100, 100)])
        assert "no route for 1 pairs of points: 2 to 3" in log_of(context)
        with pytest.raises(ToolError, match="can be reached"):
            tools.shortest_path_between_points(
                layer, dataclasses.replace(stops, fids=(1, 3)), context=context
            )

    @pytest.mark.parametrize("srid", [4326, 3857])
    def test_true_metres(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        srid: int,
    ) -> None:
        # 0.02 degrees at 45° north: 1576.9 m; Web Mercator would say 2226 m.
        shapes = ["LINESTRING(16 45, 16.01 45)", "LINESTRING(16.01 45, 16.02 45)"]
        layer = make_lines(workspace, *shapes, srid=4326)
        if srid == 3857:
            layer = tools.reproject_vector(layer, crs=3857, context=context)
        stops = make_vector(*points((16, 45), (16.02, 45)), srid=4326)
        result = tools.shortest_path_between_points(layer, stops, context=context)
        [(cost, length, start, code)] = read_rows(
            workspace,
            result,
            "cost, length, ST_X(ST_Transform(ST_StartPoint(ST_GeometryN(geom, 1)),"
            " 4326)), ST_SRID(geom)",
        )
        assert cost == length == pytest.approx(1576.9, rel=1e-3)
        assert start == pytest.approx(16, abs=1e-7)
        assert code == srid

    def test_feet_heights_and_wide_layers(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # New York in US survey feet: 1000 feet are 304.8 metres.
        layer = make_lines(
            workspace, "LINESTRING Z(985000 200000 5, 986000 200000 9)", srid=2263
        )
        stops = make_vector(*points((985000, 200000), (986000, 200000)), srid=2263)
        result = tools.shortest_path_between_points(layer, stops, context=context)
        assert read_rows(workspace, result, "length, ST_NDims(geom)") == [
            (pytest.approx(304.8, rel=1e-3), 2)
        ]
        wide = make_lines(workspace, "LINESTRING(-179 10, 179 10)", srid=4326)
        with pytest.raises(ToolError, match="too wide to measure"):
            tools.shortest_path_between_points(wide, stops, context=context)

    def test_points_that_are_not_used(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(
            "POINT(0 7)",
            "MULTIPOINT((5 5), (6 6))",
            "POINT(50 8)",
            "MULTIPOINT((100 -7))",
            "POINT EMPTY",
        )
        result = tools.shortest_path_between_points(
            layer, stops, snap_distance=7, context=context
        )
        assert read_rows(workspace, result, LEGS) == approx([(1, 4, 100, 100)])
        assert "more than 7 m from the network: 3" in log_of(context)
        assert "1 features are not used" in log_of(context)
        with pytest.raises(ToolError, match="no points near"):
            tools.shortest_path_between_points(
                layer, stops, snap_distance=6, context=context
            )
        with pytest.raises(ToolError, match="At least 2 points"):
            tools.shortest_path_between_points(
                layer, dataclasses.replace(stops, fids=(1,)), context=context
            )
        with pytest.raises(ToolError, match="expected points"):
            tools.shortest_path_between_points(layer, layer, context=context)

    def test_selected_lines(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = dataclasses.replace(make_lines(workspace, *SQUARES), fids=(1, 3, 4))
        stops = make_vector(*points((0, 0), (200, 0)))
        result = tools.shortest_path_between_points(layer, stops, context=context)
        assert read_rows(workspace, result, "length") == approx([(400,)])

    def test_cancelling(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(*points((0, 0), (200, 0)))
        network, segments = net.read(context, layer)
        network, [on] = net.snap(context, network, segments, [stops], 1)
        context.cancel()
        with pytest.raises(CancelledError):
            net.cost_matrix(context, network, on.nodes, on.nodes)

    def test_limits(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(*points((0, 0), (200, 0)))
        for name, message in (
            ("MAX_WORK", "take too long"),
            ("MAX_ROUTE_POINTS", "too long together"),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(net, name, 1)
                with pytest.raises(ToolError, match=message):
                    tools.shortest_path_between_points(layer, stops, context=context)
        monkeypatch.setattr(net, "MAX_MATRIX", 1)
        with pytest.raises(ToolError, match="too many pairs"):
            tools.origin_and_destination_matrix(layer, stops, context=context)


class TestLayerAndPoint:
    @pytest.mark.parametrize("towards", [True, False])
    def test_routes(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        towards: bool,
    ) -> None:
        # Down the first line only from left to right.
        layer = make_lines(
            workspace, (SQUARES[0], None, "yes"), *SQUARES[1:4], SQUARES[4]
        )
        stops = make_vector(*points((0, 0), (150, 0), (1000, 0), (100, 0)))
        hub = make_vector(*points((100, 0)), name="hub")
        options = {"direction_field": "one way", "context": context}
        if towards:
            result = tools.shortest_path_from_layer_to_point(
                layer, stops, hub, **options
            )
            expected = [("f1", 1, 1, 1, 100), ("f2", 2, 2, 1, 50), ("f4", 4, 4, 1, 0)]
            assert "1 pairs of points: 3 to 1" in log_of(context)
        else:
            result = tools.shortest_path_from_point_to_layer(
                layer, hub, stops, **options
            )
            expected = [("f2", 2, 1, 2, 50), ("f4", 4, 1, 4, 0)]
            assert "2 pairs of points: 1 to 1, 1 to 3" in log_of(context)
        columns = "name, value, from_point, to_point, cost"
        assert read_rows(workspace, result, columns) == approx(expected)
        assert read_rows(workspace, result, "geom IS NULL")[-1] == (True,)
        # A limit leaves out what is farther away.
        arguments = (layer, stops, hub) if towards else (layer, hub, stops)
        tool = (
            tools.shortest_path_from_layer_to_point
            if towards
            else tools.shortest_path_from_point_to_layer
        )
        result = tool(*arguments, maximum_cost=50, **options)
        assert read_rows(workspace, result, "name") == [("f2",), ("f4",)]
        assert "2 pairs" in log_of(context)
        two = make_vector(*points((0, 0), (100, 0)), name="two")
        arguments = (layer, stops, two) if towards else (layer, two, stops)
        with pytest.raises(ToolError, match="two has 2 points"):
            tool(*arguments, **options)

    def test_names_of_fields(self, workspace: Workspace, context: RunContext) -> None:
        stops = workspace.create_vector(
            sql.SQL(
                "SELECT ST_SetSRID(ST_MakePoint(9, 0), 3765) AS geom, 'č' AS cost,"
                ' 5 AS "to_point", 1 AS "A %% b"'
            ),
            srid=3765,
        )
        result = tools.shortest_path_from_layer_to_point(
            make_lines(workspace, *SQUARES), stops, stops, context=context
        )
        assert read_rows(
            workspace, result, 'cost, "to_point", "A % b", "to_point_2", "cost_2"'
        ) == [("č", 5, 1, 1, 0)]


class TestAlternatives:
    def test_hand_worked(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # From 0 to 100: along 100, 120 or 160 metres; two of them are the same line
        # drawn twice, which is still another way.
        layer = make_lines(
            workspace,
            "LINESTRING(0 0, 100 0)",
            "LINESTRING(0 0, 0 10, 100 10, 100 0)",
            "LINESTRING(0 0, 0 30, 100 30, 100 0)",
            "LINESTRING(0 0, 100 0)",
        )
        stops = make_vector(*points((0, 0), (100, 0)))
        result = tools.alternative_paths(layer, stops, paths=9, context=context)
        assert read_rows(workspace, result, f"rank, {LEGS}") == approx(
            [
                (rank, 1, 2, cost, cost)
                for rank, cost in enumerate([100, 100, 120, 160], 1)
            ]
        )
        assert "only 4 different routes" in log_of(context)
        result = tools.alternative_paths(layer, stops, paths=1, context=context)
        assert read_rows(workspace, result, "cost") == approx([(100,)])

    @pytest.mark.parametrize("seed", range(6))
    def test_random_networks(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        seed: int,
    ) -> None:
        rows, [spots, _] = _random_network(seed + 100)
        # No free lines: ways that differ only by them have the same cost.
        costs = np.random.default_rng(seed).uniform(1, 9, len(rows)).tolist()
        ways: dict[int, list[tuple[int, float]]] = {n: [] for n in range(6)}
        place = {f"{spot} 0": n for n, spot in enumerate(spots.tolist())}
        rows = [
            (wkt, cost, way) for (wkt, _, way), cost in zip(rows, costs, strict=True)
        ]
        for wkt, cost, way in rows:
            corners = wkt.removeprefix("LINESTRING(").removesuffix(")").split(", ")
            a, b = place[corners[0]], place[corners[2]]
            if a != b and way != "-1":
                ways[a].append((b, cost))
            if a != b and way != "yes":
                ways[b].append((a, cost))

        def walk(node: int, seen: set[int], cost: float) -> list[float]:
            if node == 1:
                return [cost]
            return [
                total
                for to, price in ways[node]
                if to not in seen
                for total in walk(to, seen | {to}, cost + price)
            ]

        expected = sorted(walk(0, {0}, 0.0))[:5]
        layer = make_lines(workspace, *rows)
        stops = make_vector(*points(*((float(spots[n]), 0) for n in (0, 1))))
        options: dict[str, Any] = {
            "connect": "line ends",
            "cost": "field",
            "cost_field": "speed",
            "direction_field": "one way",
            "paths": 5,
            "context": context,
        }
        if not expected:
            with pytest.raises(ToolError, match="cannot be reached"):
                tools.alternative_paths(layer, stops, **options)
            return
        result = tools.alternative_paths(layer, stops, **options)
        assert read_rows(workspace, result, "cost") == approx([(c,) for c in expected])

    def test_wrong_points(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        for places, message in (
            ([(0, 0), (9, 0), (20, 0)], "There are 3 points"),
            ([(9, 1), (9, 2)], "same place"),
            ([(9, 1), (1000, 2)], "cannot be reached"),
        ):
            with pytest.raises(ToolError, match=message):
                tools.alternative_paths(
                    layer, make_vector(*points(*places)), context=context
                )


class TestMatrix:
    def test_between_all_origins(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(*points((0, 0), (100, 0), (1000, 0)))
        table = tools.origin_and_destination_matrix(layer, stops, context=context)
        columns = "from_point, to_point, cost"
        assert read_rows(workspace, table, columns) == approx(
            [(1, 2, 100), (2, 1, 100)]
        )
        assert not isinstance(table, Vector)
        assert "no route for 4 pairs" in log_of(context)
        table = tools.origin_and_destination_matrix(
            layer, stops, keep_unreachable=True, maximum_cost=99, context=context
        )
        assert len(read_rows(workspace, table, "cost")) == 6
        assert not any(row[0] for row in read_rows(workspace, table, "cost"))
        with pytest.raises(ToolError, match="no pairs"):
            tools.origin_and_destination_matrix(
                layer, stops, maximum_cost=99, context=context
            )

    def test_other_destinations(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # More destinations than origins and the other way round: the search starts
        # from the smaller group. One-way lines show if a direction is mixed up.
        layer = make_lines(
            workspace,
            ("LINESTRING(0 0, 100 0)", None, "yes"),
            "LINESTRING(100 0, 100 100, 0 100, 0 0)",
        )
        one = make_vector(*points((20, 0)))
        many = make_vector(*points((10, 0), (30, 0), (0, 50)))
        options = {"direction_field": "one way", "context": context}
        table = tools.origin_and_destination_matrix(layer, one, many, **options)
        assert read_rows(workspace, table, "to_point, cost") == approx(
            [(1, 390), (2, 10), (3, 330)]
        )
        table = tools.origin_and_destination_matrix(layer, many, one, **options)
        assert read_rows(workspace, table, "from_point, cost") == approx(
            [(1, 10), (2, 390), (3, 70)]
        )


class TestRoundTrip:
    @pytest.mark.parametrize(
        ("settings", "legs"),
        [
            (
                {"direction_field": "one way"},
                [(1, 1, 3, 50), (2, 3, 2, 100), (3, 2, 4, 250), (4, 4, 1, 100)],
            ),
            (
                {"direction_field": "one way", "return_to_start": False},
                [(1, 1, 3, 50), (2, 3, 2, 100), (3, 2, 4, 250)],
            ),
            (
                {"return_to_start": False, "start_id": 2},
                [(1, 2, 3, 100), (2, 3, 1, 50), (3, 1, 4, 100)],
            ),
        ],
    )
    def test_square(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        settings: dict[str, Any],
        legs: list[tuple[float, ...]],
    ) -> None:
        # Around a square of 500 metres, drawn clockwise.
        layer = make_lines(
            workspace,
            ("LINESTRING(0 0, 0 125, 125 125, 125 0, 0 0)", None, "yes"),
        )
        stops = make_vector(*points((0, 0), (25, 125), (0, 50), (100, 0)))
        result = tools.round_trip(layer, stops, context=context, **settings)
        assert read_rows(
            workspace, result, "leg, from_point, to_point, cost"
        ) == approx(legs)
        assert f"costs {sum(leg[3] for leg in legs)}" in log_of(context)

    def test_two_points_and_the_same_place(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(*points((0, 0), (50, 0), (50, 1)))
        result = tools.round_trip(layer, stops, context=context)
        assert sorted(read_rows(workspace, result, "cost")) == approx(
            [(0,), (50,), (50,)]
        )

    def test_wrong_points(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(*points((0, 0), (50, 0), (1000, 0)))
        with pytest.raises(ToolError, match="no route from point 1 to point 3"):
            tools.round_trip(layer, stops, context=context)
        with pytest.raises(ToolError, match="no point with the id 7"):
            tools.round_trip(layer, stops, start_id=7, context=context)
        one = dataclasses.replace(stops, fids=(1,))
        with pytest.raises(ToolError, match="At least 2"):
            tools.round_trip(layer, one, context=context)
        monkeypatch.setattr("mapviewer.library.network_routes.MAX_STOPS", 2)
        with pytest.raises(ToolError, match="at most 2"):
            tools.round_trip(layer, stops, context=context)
