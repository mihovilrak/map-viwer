"""Integration: how networks hang together, checked against simple slow methods."""

from __future__ import annotations

import collections
import dataclasses
import itertools
import math
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import network_structure
from mapviewer.postgis import Workspace
from network_data import SQUARES, all_costs, make_lines, points

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
ONE_WAY = {"direction_field": "one way"}
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
Edge = tuple[int, int, float, str | None]


def log_of(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def random_edges(seed: int, count: int = 9, size: int = 6) -> list[Edge]:
    """Return edges between places, with loops and twins, a number and a direction."""
    random = np.random.default_rng(seed)
    return [
        (
            *random.integers(0, size, 2).tolist(),
            float(random.integers(1, 5)),
            [None, "yes", "-1"][random.integers(0, 3)],
        )
        for _ in range(count)
    ]


def lines_of(ws: Workspace, edges: list[Edge]) -> Vector:
    """Draw each edge as a line with a corner of its own; place ``n`` is at 10 n."""
    return make_lines(
        ws,
        *(
            (f"LINESTRING({a * 10} 0, {i * 7 + 1} {-20 - i}, {b * 10} 0)", number, way)
            for i, (a, b, number, way) in enumerate(edges)
        ),
    )


def length_of(i: int, edge: Edge) -> float:
    a, b, *_ = edge
    corner = (i * 7 + 1, -20 - i)
    return math.dist((a * 10, 0), corner) + math.dist(corner, (b * 10, 0))


def arcs_of(edges: list[Edge]) -> Iterator[tuple[int, int, float]]:
    for a, b, cost, way in edges:
        if way != "-1":
            yield a, b, cost
        if way != "yes":
            yield b, a, cost


def groups(edges: list[Edge], size: int = 6) -> list[int]:
    """Return the lowest place that each place is connected with."""
    group = list(range(size))
    for _ in range(size):
        for a, b, *_ in edges:
            group[a] = group[b] = min(group[a], group[b])
    return group


class TestBuild:
    def test_edges_and_nodes(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(
            workspace,
            ("LINESTRING(0 0, 100 0)", 6, "yes"),
            ("LINESTRING(50 0, 50 30)", 12, "-1"),
            ("LINESTRING(50 30, 50.05 30)", 12),
        )
        result = tools.build_network(
            layer, cost="time", cost_field="speed", context=context, **ONE_WAY
        )
        assert set(result) == {"edges", "nodes"}
        columns = "name, line_id, from_node, to_node, length, cost, reverse_cost"
        assert read_rows(workspace, result["edges"], columns) == approx(
            [
                ("r1", 1, 1, 2, 50, 0.5, None),
                ("r1", 1, 2, 3, 50, 0.5, None),
                ("r2", 2, 2, 4, 30, None, 0.15),
            ]
        )
        assert read_rows(workspace, result["edges"], "ST_Length(geom)") == approx(
            [(50,), (50,), (30,)]
        )
        assert read_rows(workspace, result["nodes"], f"node, degree, {XY}") == approx(
            [(1, 1, 0, 0), (2, 3, 50, 0), (3, 1, 100, 0), (4, 1, 50, 30)]
        )

    def test_in_degrees(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(workspace, "LINESTRING(16 45, 16.01 45)", srid=4326)
        result = tools.build_network(layer, context=context)
        assert result["nodes"].srid == result["edges"].srid == 4326
        assert read_rows(workspace, result["nodes"], XY) == approx(
            [(16, 45), (16.01, 45)]
        )
        [(length,)] = read_rows(workspace, result["edges"], "length")
        assert length == pytest.approx(788.5, rel=1e-3)


class TestComponents:
    def test_hand_worked(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(
            workspace,
            "LINESTRING(1000 0, 1100 0)",
            *SQUARES[:4],
            "MULTILINESTRING((1050 0, 1050 9), (0 0, 0 5))",
            "LINESTRING EMPTY",
        )
        result = tools.network_components(layer, context=context)
        columns = "name, component, component_lines, component_length"
        # The last line belongs to both parts and counts in both.
        assert read_rows(workspace, result, columns) == approx(
            [
                ("r1", 2, 2, 109),
                *((f"r{i}", 1, 5, 505) for i in (2, 3, 4, 5, 6)),
                ("r7", None, None, None),
            ]
        )
        assert "1 lines have parts that are not connected" in log_of(context)
        assert "2 parts that are not connected" in log_of(context)
        assert (
            read_rows(workspace, result, "geom IS NOT DISTINCT FROM geom")
            == [(True,)] * 7
        )

    @pytest.mark.parametrize(("connect", "parts"), [("touching", 2), ("crossing", 1)])
    def test_settings(
        self, workspace: Workspace, context: RunContext, connect: str, parts: int
    ) -> None:
        layer = make_lines(
            workspace, "LINESTRING(0 0, 10 0)", "LINESTRING(5 -5, 5 5)", srid=3765
        )
        result = tools.network_components(layer, connect=connect, context=context)
        assert max(read_rows(workspace, result, "component"))[0] == parts
        layer = make_lines(workspace, "LINESTRING(0 0, 9 0)", "LINESTRING(9.5 0, 20 0)")
        for tolerance, count in ((0.4, 2), (0.6, 1)):
            result = tools.network_components(
                layer, tolerance=tolerance, connect=connect, context=context
            )
            assert max(read_rows(workspace, result, "component"))[0] == count

    @pytest.mark.parametrize("seed", range(5))
    def test_random_networks(
        self, workspace: Workspace, context: RunContext, seed: int
    ) -> None:
        edges = random_edges(seed, count=5, size=9)
        layer = lines_of(workspace, edges)
        result = tools.network_components(layer, connect="line ends", context=context)
        found = read_rows(workspace, result, "component, component_length")
        group = groups(edges, 9)
        assert len({row[0] for row in found}) == len({group[e[0]] for e in edges})
        for (edge, one), (other, two) in itertools.combinations(
            zip(edges, found, strict=True), 2
        ):
            assert (group[edge[0]] == group[other[0]]) == (one[0] == two[0])
            assert (one[0] > two[0]) <= (one[1] <= two[1] + 1e-6)

    def test_names(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(workspace, *SQUARES)
        layer = tools.network_components(layer, context=context)
        layer = tools.network_components(layer, context=context)
        columns = "component, component_2, component_lines_2"
        assert read_rows(workspace, layer, columns)[-1] == (2, 2, 1)


def test_node_degree(workspace: Workspace, context: RunContext) -> None:
    layer = make_lines(
        workspace,
        *SQUARES,
        "LINESTRING(1000 0, 1000 9, 1009 9, 1000 0)",
        "LINESTRING(500 500, 500 500)",
    )
    result = tools.node_degree(layer, context=context)
    assert read_rows(workspace, result, f"node, degree, kind, {XY}") == approx(
        [
            (1, 1, "end", 0, 0),
            (2, 3, "junction", 100, 0),
            (3, 2, "passage", 200, 0),
            (4, 2, "passage", 100, 100),
            (5, 3, "junction", 1000, 0),
            (6, 1, "end", 1100, 0),
        ]
    )


class TestOneWay:
    def test_hand_worked(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(
            workspace,
            *SQUARES,
            ("LINESTRING(0 0, 0 50)", None, "yes"),
            ("LINESTRING(0 50, 0 90)", None, "no"),
            ("LINESTRING(200 0, 250 0)", None, "-1"),
            # From a place that cannot be reached to one that cannot be left.
            ("LINESTRING(250 0, 0 50)", None, "yes"),
        )
        result = tools.one_way_dead_ends(
            layer, connect="line ends", context=context, **ONE_WAY
        )
        assert read_rows(workspace, result, "name, line_id, problem, length") == approx(
            [
                ("r6", 6, "cannot be left", 50),
                ("r7", 7, "cannot be left", 40),
                ("r8", 8, "cannot be reached", 50),
                ("r9", 9, "neither", math.hypot(250, 50)),
            ]
        )

    @pytest.mark.parametrize("seed", range(2, 14))
    def test_random_networks(
        self, workspace: Workspace, context: RunContext, seed: int
    ) -> None:
        edges = random_edges(seed)
        costs = np.isfinite(all_costs(6, list(arcs_of(edges))))
        part = groups(edges)
        both = costs & costs.T
        expected = []
        cores = {}
        for place in set(part):
            sizes = [both[n].sum() if part[n] == place else 0 for n in range(6)]
            best = {tuple(both[n]) for n in range(6) if sizes[n] == max(sizes)}
            assert len(best) == 1, "choose a seed with one core in each part"
            cores[place] = int(np.argmax(sizes))
        for i, edge in enumerate(edges, 1):
            core = cores[part[edge[0]]]
            ways = list(arcs_of([edge]))
            reached = any(costs[core, a] for a, _, _ in ways)
            left = any(costs[b, core] for _, b, _ in ways)
            if not (reached and left):
                problem = "cannot be left" if reached else "cannot be reached"
                expected.append((i, problem if reached or left else "neither"))
        result = tools.one_way_dead_ends(
            lines_of(workspace, edges), connect="line ends", context=context, **ONE_WAY
        )
        assert read_rows(workspace, result, "line_id, problem") == expected

    def test_without_problems(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(workspace, *SQUARES)
        result = tools.one_way_dead_ends(layer, context=context, **ONE_WAY)
        assert read_rows(workspace, result, "name, problem") == []
        assert "0 lines" in log_of(context)
        with pytest.raises(ToolError, match="a field is needed"):
            tools.one_way_dead_ends(layer, context=context)


class TestTraces:
    # Two springs meet at (0, 0); behind it the river splits and joins again.
    RIVER = (
        "LINESTRING(-30 40, 0 0)",
        ("LINESTRING(0 0, -30 -40)", None, "-1"),
        "LINESTRING(0 0, 100 0)",
        "LINESTRING(100 0, 150 50, 200 0)",
        "LINESTRING(100 0, 200 0)",
        "LINESTRING(200 0, 300 0)",
        "LINESTRING(500 0, 600 0)",
    )
    COLUMNS = "line_id, point, distance, length"

    @pytest.mark.parametrize(
        ("tool", "places", "expected"),
        [
            (
                "downstream_trace",
                [(40, 0)],
                [
                    (3, 1, 0, 60),
                    (4, 1, 60, 100 * math.sqrt(2)),
                    (5, 1, 60, 100),
                    (6, 1, 160, 100),
                ],
            ),
            (
                "upstream_trace",
                [(40, 0)],
                [(1, 1, 40, 50), (2, 1, 40, 50), (3, 1, 0, 40)],
            ),
            # At a node; the end of the network; another part.
            ("upstream_trace", [(0, 0)], [(1, 1, 0, 50), (2, 1, 0, 50)]),
            ("downstream_trace", [(300, 0), (550, 0)], [(7, 2, 0, 50)]),
            # Each piece belongs to the nearest point.
            (
                "downstream_trace",
                [(0, 0), (180, 0)],
                [
                    (3, 1, 0, 100),
                    (4, 1, 100, 100 * math.sqrt(2)),
                    (5, 1, 100, 80),
                    (5, 2, 0, 20),
                    (6, 2, 20, 100),
                ],
            ),
        ],
    )
    def test_river(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        tool: str,
        places: list[tuple[float, float]],
        expected: list[tuple[Any, ...]],
    ) -> None:
        result = tools[tool](
            make_lines(workspace, *self.RIVER),
            make_vector(*points(*places)),
            context=context,
            **ONE_WAY,
        )
        assert read_rows(workspace, result, self.COLUMNS) == approx(expected)
        assert read_rows(workspace, result, "ST_Length(geom)") == approx(
            [row[3:] for row in expected]
        )

    def test_without_a_field_and_nothing(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *self.RIVER)
        stops = make_vector("POINT(-30 -40)")
        # Without the field, the second line flows to (-30, -40).
        result = tools.upstream_trace(layer, stops, context=context)
        assert read_rows(workspace, result, self.COLUMNS) == approx(
            [(1, 1, 50, 50), (2, 1, 0, 50)]
        )
        result = tools.downstream_trace(layer, stops, context=context)
        assert read_rows(workspace, result, self.COLUMNS) == []
        assert "Nothing flows there" in log_of(context)
        result = tools.downstream_trace(
            layer, stops, backward_values="x", context=context, **ONE_WAY
        )
        assert read_rows(workspace, result, self.COLUMNS) == []

    def test_circles(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, "LINESTRING(0 0, 10 0, 10 10, 0 0)")
        for tool in (tools.upstream_trace, tools.downstream_trace):
            result = tool(layer, make_vector("POINT(0 0)"), context=context)
            assert read_rows(workspace, result, "point, distance, length") == approx(
                [(1, 0, 20 + math.hypot(10, 10))]
            )


class TestFlow:
    COLUMNS = "line_id, capacity, flow, bottleneck, ST_X(ST_StartPoint(ST_GeometryN(geom, 1)))"  # noqa: E501

    def test_hand_worked(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(
            workspace,
            ("LINESTRING(0 0, 100 0)", 10),
            # Drawn the other way round; the flow turns it.
            ("LINESTRING(200 0, 100 0)", 3),
            ("LINESTRING(100 0, 150 50, 200 0)", 2.5),
            ("LINESTRING(100 0, 150 90, 200 0)", 4, "-1"),
            ("LINESTRING(200 0, 300 0)", 9),
            ("LINESTRING(100 0, 100 -50)", 9),
            ("LINESTRING(200 0, 250 -90, 200 0)", 9),
        )
        stops = make_vector(*points((0, 0), (300, 0)))
        result = tools.maximum_flow(
            layer, stops, capacity_field="speed", context=context, **ONE_WAY
        )
        assert read_rows(workspace, result, self.COLUMNS) == approx(
            [
                (1, 10, 5.5, False, 0),
                (2, 3, 3, True, 100),
                (3, 2.5, 2.5, True, 100),
                (4, 4, 0, False, 100),
                (5, 9, 5.5, False, 200),
                (6, 9, 0, False, 100),
                (7, 9, 0, False, 200),
            ]
        )
        assert "The largest flow is 5.5" in log_of(context)

    @pytest.mark.parametrize("seed", range(12))
    def test_random_networks(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        seed: int,
    ) -> None:
        # The largest flow is the smallest cut: try all ways to split the places.
        edges = [
            (a, b, number / [1, 3, 1e-6, 1e6][seed % 4], way)
            for a, b, number, way in [
                (0, 2, 2.0, None),
                (1, 3, 3.0, None),
                *random_edges(seed, 8),
            ]
        ]
        cuts = [
            sum(c for a, b, c in arcs_of(edges) if a in side and b not in side)
            for size in range(5)
            for more in itertools.combinations((2, 3, 4, 5), size)
            for side in [{0, *more}]
        ]
        layer = lines_of(workspace, edges)
        stops = make_vector(*points((0, 0), (10, 0)))
        options: dict[str, Any] = {
            "capacity_field": "speed",
            "connect": "line ends",
            "context": context,
            **ONE_WAY,
        }
        if min(cuts) == 0:
            with pytest.raises(ToolError, match="Nothing can flow"):
                tools.maximum_flow(layer, stops, **options)
            return
        result = tools.maximum_flow(layer, stops, **options)
        ends = "ST_{}Point(ST_GeometryN(geom, 1))"
        rows = read_rows(
            workspace,
            result,
            f"line_id, capacity, flow, bottleneck, ST_X({ends.format('Start')}) / 10,"
            f" ST_X({ends.format('End')}) / 10",
        )
        gain: dict[int, float] = collections.defaultdict(float)
        for line, capacity, flow, _, start, end in rows:
            assert 0 <= flow <= capacity * (1 + 1e-6)
            way = edges[line - 1][3]
            if flow and way == "yes":
                assert (start, end) == edges[line - 1][:2]
            if flow and way == "-1":
                assert (end, start) == edges[line - 1][:2]
            gain[round(start)] -= flow
            gain[round(end)] += flow
        best = min(cuts)
        assert gain.pop(1) == pytest.approx(best, rel=1e-6)
        assert gain.pop(0) == pytest.approx(-best, rel=1e-6)
        assert all(abs(v) < 1e-6 * best for v in gain.values())
        assert sum(row[1] for row in rows if row[3]) == pytest.approx(best)

    def test_order_and_selection(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, ("LINESTRING(0 0, 100 0)", 5, "yes"))
        stops = make_vector(*points((100, 0), (0, 0)))
        options = {"capacity_field": "speed", "context": context, **ONE_WAY}
        with pytest.raises(ToolError, match="Nothing can flow"):
            tools.maximum_flow(layer, stops, **options)
        turned = tools.shortest_path_between_points  # any layer with an order
        del turned
        result = tools.maximum_flow(
            layer,
            make_vector(*points((0, 0), (100, 0))),
            order_field="value",
            **options,
        )
        assert read_rows(workspace, result, "flow") == approx([(5,)])

    @pytest.mark.parametrize(
        ("lines", "places", "message"),
        [
            ([(SQUARES[0], -1)], [(0, 0), (9, 0)], "not be negative, as for line 1"),
            ([(SQUARES[0], None)], [(0, 0), (9, 0)], "Nothing can flow"),
            ([(SQUARES[0], 0)], [(0, 0), (9, 0)], "Nothing can flow"),
            ([(SQUARES[0], 5)], [(9, 0), (9, 1)], "same place"),
            ([(SQUARES[0], 5)], [(9, 0), (7, 1), (8, 1)], "There are 3 points"),
            ([(SQUARES[0], 5)], [(9, 0)], "At least 2"),
        ],
    )
    def test_wrong_use(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        lines: list[Any],
        places: list[tuple[float, float]],
        message: str,
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.maximum_flow(
                make_lines(workspace, *lines),
                make_vector(*points(*places)),
                capacity_field="speed",
                context=context,
            )


class TestSpanning:
    def test_hand_worked(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(
            workspace,
            ("LINESTRING(0 0, 100 0, 100 100, 0 100)", 0),
            ("LINESTRING(0 100, 0 0)", 7),
            ("LINESTRING(0 100, 100 0)", 0),
        )
        result = tools.minimum_spanning_network(
            layer, connect="line ends", context=context
        )
        columns = "name, line_id, length, cost"
        assert read_rows(workspace, result, columns) == approx(
            [("r2", 2, 100, 100), ("r3", 3, math.hypot(100, 100), math.hypot(100, 100))]
        )
        # Free lines come first.
        result = tools.minimum_spanning_network(
            layer,
            connect="line ends",
            cost="field",
            cost_field="speed",
            context=context,
        )
        assert read_rows(workspace, result, "name, cost") == approx(
            [("r1", 0), ("r3", 0)]
        )
        # The third line ends on a corner of the first, which is cut there.
        result = tools.minimum_spanning_network(layer, context=context)
        assert read_rows(workspace, result, "name, length") == approx(
            [("r1", 100), ("r2", 100)]
        )

    @pytest.mark.parametrize("seed", range(8))
    def test_random_networks(
        self, workspace: Workspace, context: RunContext, seed: int
    ) -> None:
        edges = [(a, b, float(c) - 1, None) for a, b, c, _ in random_edges(seed)]
        # Kruskal: take the cheapest line that joins two groups.
        chosen: list[Edge] = []
        for edge in sorted(edges, key=lambda e: e[2]):
            group = groups(chosen)
            if group[edge[0]] != group[edge[1]]:
                chosen.append(edge)
        result = tools.minimum_spanning_network(
            lines_of(workspace, edges),
            connect="line ends",
            cost="field",
            cost_field="speed",
            context=context,
        )
        rows = read_rows(workspace, result, "line_id, cost")
        taken = [edges[line - 1] for line, _ in rows]
        assert len(taken) == len(chosen)
        assert groups(taken) == groups(edges)
        assert sum(row[1] for row in rows) == pytest.approx(sum(e[2] for e in chosen))


class TestCriticalLinks:
    def test_hand_worked(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(
            workspace,
            *SQUARES,
            "LINESTRING(0 0, 0 30)",
            "LINESTRING(0 0, 0 -40)",
        )
        result = tools.critical_links(layer, context=context)
        columns = "name, line_id, length, cut_off_length, cut_off_nodes"
        expected = [
            ("r1", 1, 100, 70, 3),
            ("r5", 5, 100, 0, 1),
            ("r6", 6, 30, 0, 1),
            ("r7", 7, 40, 0, 1),
        ]
        assert read_rows(workspace, result, columns) == approx(expected)
        for minimum, rows in ((1, expected[:1]), (70, expected[:1]), (71, [])):
            result = tools.critical_links(
                layer, minimum_length=minimum, context=context
            )
            assert read_rows(workspace, result, columns) == approx(rows)

    @pytest.mark.parametrize("seed", range(12))
    def test_random_networks(
        self, workspace: Workspace, context: RunContext, seed: int
    ) -> None:
        edges = random_edges(seed, count=8, size=8)
        expected = []
        whole = groups(edges, 8)
        for i, edge in enumerate(edges):
            rest = [*edges[:i], *edges[i + 1 :]]
            group = groups(rest, 8)
            if group == whole or group[edge[0]] == group[edge[1]]:
                continue
            sides = [
                (
                    round(
                        sum(
                            length_of(j, other)
                            for j, other in enumerate(edges)
                            if j != i and group[other[0]] == group[end]
                        ),
                        3,
                    ),
                    group.count(group[end]),
                )
                for end in edge[:2]
            ]
            expected.append(
                (i + 1, min(sides)[0], {n for s, n in sides if s == min(sides)[0]})
            )
        result = tools.critical_links(
            lines_of(workspace, edges), connect="line ends", context=context
        )
        rows = read_rows(
            workspace,
            result,
            "line_id, round(cut_off_length::numeric, 3), cut_off_nodes",
        )
        assert len(rows) == len(expected)
        for (line, length, count), (want, metres, counts) in zip(
            rows, expected, strict=True
        ):
            assert (line, float(length)) == (want, pytest.approx(metres, abs=2e-3))
            assert count in counts


def all_routes(edges: list[Edge], start: int, end: int) -> list[list[int]]:
    """Return the cheapest routes, as the edges they use."""
    best, routes = math.inf, []

    def walk(place: int, cost: float, way: list[int], seen: set[int]) -> None:
        nonlocal best, routes
        if place == end:
            if cost < best:
                best, routes = cost, []
            if cost == best:
                routes.append(way)
            return
        for i, edge in enumerate(edges):
            for a, b, price in arcs_of([edge]):
                if a == place and b not in seen:
                    walk(b, cost + price, [*way, i], seen | {b})

    walk(start, 0, [], {start})
    return routes


class TestImportance:
    OPTIONS: dict[str, Any] = {  # noqa: RUF012
        "connect": "line ends",
        "cost": "field",
        "cost_field": "speed",
        **ONE_WAY,
    }

    def test_chain(self, workspace: Workspace, context: RunContext) -> None:
        shapes = [f"LINESTRING({i} 0, {i + 1} 0)" for i in range(4)]
        layer = make_lines(workspace, *shapes, "LINESTRING(1 0, 1 5, 2 0)")
        result = tools.betweenness_centrality(layer, context=context)
        # Left and right of a line are 1 by 4, 2 by 3... nodes, there and back.
        rows = read_rows(workspace, result, "name, length, routes, share")
        assert rows[:4] == approx(
            [
                ("r1", 1, 8, 0.4),
                ("r2", 1, 12, 0.6),
                ("r3", 1, 12, 0.6),
                ("r4", 1, 8, 0.4),
            ]
        )
        assert rows[4][2:] == (0, 0)

    @pytest.mark.parametrize("seed", range(8))
    def test_random_networks(
        self, workspace: Workspace, context: RunContext, seed: int
    ) -> None:
        # Costs are small whole numbers, so many routes cost the same. Twins are left
        # out: of those only one counts.
        edges = list(
            {
                tuple(sorted(e[:2])): e for e in random_edges(seed, 10) if e[0] != e[1]
            }.values()
        )
        used = {n for a, b, *_ in edges for n in (a, b)}
        expected = [0.0] * len(edges)
        for start, end in itertools.permutations(used, 2):
            routes = all_routes(edges, start, end)
            for route in routes:
                for i in route:
                    expected[i] += 1 / len(routes)
        layer = lines_of(workspace, edges)
        result = tools.betweenness_centrality(layer, context=context, **self.OPTIONS)
        pairs = len(used) * (len(used) - 1)
        assert read_rows(workspace, result, "routes, share") == approx(
            [(n, n / pairs) for n in expected]
        )

        costs = all_costs(6, list(arcs_of(edges)))
        result = tools.closeness_centrality(layer, context=context, **self.OPTIONS)
        columns = "ST_X(ST_GeometryN(geom, 1)) / 10, reached, mean_cost, closeness"
        rows = read_rows(workspace, result, columns)
        assert {row[0] for row in rows} == used
        for place, reached, mean, closeness in rows:
            ways = [
                c for n, c in enumerate(costs[int(place)]) if n != place and c < 1e9
            ]
            assert reached == len(ways)
            assert mean == (pytest.approx(sum(ways) / len(ways)) if ways else None)
            if ways:
                share = len(ways) / (len(used) - 1)
                assert closeness == pytest.approx(share * len(ways) / sum(ways))
            else:
                assert closeness is None

    def test_sample(self, workspace: Workspace, context: RunContext) -> None:
        # Around a ring all lines are used by the same number of routes.
        corners = [
            (
                round(math.cos(i / 25 * math.tau) * 1000, 6),
                round(math.sin(i / 25 * math.tau) * 1000, 6),
            )
            for i in range(25)
        ]
        shapes = [
            "LINESTRING({} {}, {} {})".format(*a, *b)
            for a, b in zip(corners, [*corners[1:], corners[0]], strict=True)
        ]
        layer = make_lines(workspace, *shapes)
        exact = tools.betweenness_centrality(layer, sample=25, context=context)
        # 25 starts, each with 12 routes of 1 to 12 lines to both sides, on 25 lines.
        assert read_rows(workspace, exact, "routes") == approx([(2 * 78,)] * 25)
        found = [
            read_rows(
                workspace,
                tools.betweenness_centrality(
                    layer, sample=10, seed=seed, context=context
                ),
                "routes",
            )
            for seed in (1, 1, 2)
        ]
        assert found[0] == found[1] != found[2]
        # The sum does not depend on the choice here.
        assert sum(row[0] for row in found[0]) == pytest.approx(25 * 2 * 78)
        tools.betweenness_centrality(layer, sample=10, context=context)
        assert "Seed: " in log_of(context)
        assert "Routes from 10 of 25 nodes" in log_of(context)

    def test_free_lines(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(workspace, ("LINESTRING(0 0, 9 0)", 0))
        options = {"cost": "field", "cost_field": "speed", "context": context}
        with pytest.raises(ToolError, match="above 0"):
            tools.betweenness_centrality(layer, **options)
        result = tools.closeness_centrality(layer, **options)
        assert read_rows(workspace, result, "reached, mean_cost, closeness") == [
            (1, 0, None),
            (1, 0, None),
        ]

    def test_one_loop(self, workspace: Workspace, context: RunContext) -> None:
        layer = make_lines(workspace, "LINESTRING(0 0, 9 0, 9 9, 0 0)")
        result = tools.betweenness_centrality(layer, context=context)
        assert read_rows(workspace, result, "routes, share") == [(0, 0)]
        result = tools.closeness_centrality(layer, context=context)
        assert read_rows(workspace, result, "reached, mean_cost") == [(0, None)]
        for tool in (tools.critical_links, tools.minimum_spanning_network):
            assert read_rows(workspace, tool(layer, context=context), "name") == []


def test_selected_lines_only(workspace: Workspace, context: RunContext) -> None:
    layer = dataclasses.replace(make_lines(workspace, *SQUARES), fids=(1, 5))
    result = tools.critical_links(layer, context=context)
    assert read_rows(workspace, result, "name") == [("r1",), ("r5",)]
    assert network_structure.SAMPLE.default == 1000


def test_lines_with_measures(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING M (0 0 1, 9 0 2)", "LINESTRING M (9 0 1, 9 9 2)")
    result = tools.build_network(layer, context=context)
    assert len(read_rows(workspace, result["nodes"], "fid")) == 3


# --- the settings that all tools share


@pytest.mark.parametrize(
    ("shapes", "apart", "joined"),
    [
        # Two lines that cross in the middle, like a bridge.
        (
            ["LINESTRING(0 0, 100 0)", "LINESTRING(50 -50, 50 50)"],
            {"connect": "line ends"},
            {"connect": "crossing"},
        ),
        # Ends that nearly meet; the second line begins 1 m beside the first.
        (
            ["LINESTRING(0 0, 50 0)", "LINESTRING(50 1, 50 50)"],
            {"tolerance": 0.5},
            {"tolerance": 1.5},
        ),
    ],
)
def test_joined_lines_in_all_tools(
    workspace: Workspace,
    context: RunContext,
    make_vector: Callable[..., Vector],
    shapes: list[str],
    apart: dict[str, Any],
    joined: dict[str, Any],
) -> None:
    layer = make_lines(workspace, *shapes)
    ends = make_vector("POINT(0 0)", "POINT(50 50)")
    crossing = "connect" in joined

    def count(tool: str, settings: dict[str, Any]) -> int:
        result = tools[tool](layer, context=context, **settings)
        return len(read_rows(workspace, result, "fid"))

    pieces = 4 if crossing else 2
    assert (count("node_degree", apart), count("node_degree", joined)) == (
        4,
        5 if crossing else 3,
    )
    for tool in ("critical_links", "minimum_spanning_network"):
        assert (count(tool, apart), count(tool, joined)) == (2, pieces)

    with pytest.raises(ToolError, match=r"route|reach"):
        tools.shortest_path_between_points(layer, ends, context=context, **apart)
    route = tools.shortest_path_between_points(layer, ends, context=context, **joined)
    [(cost, length)] = read_rows(workspace, route, "cost, ST_Length(geom)")
    assert (cost, length) == pytest.approx((100, 100), abs=1.5)

    with pytest.raises(ToolError, match=r"route|reach"):
        tools.origin_and_destination_matrix(layer, ends, context=context, **apart)
    matrix = tools.origin_and_destination_matrix(layer, ends, context=context, **joined)
    costs = read_rows(workspace, matrix, "cost")
    assert costs == [(pytest.approx(100, abs=1.5),)] * 2


def test_minutes_in_all_tools(
    workspace: Workspace, context: RunContext, make_vector: Callable[..., Vector]
) -> None:
    """The short way is slow; a line without a speed is closed, or has the default."""
    layer = make_lines(
        workspace,
        ("LINESTRING(0 0, 100 0)", 6),
        ("LINESTRING(0 0, 0 50, 100 50, 100 0)", 60),
        "LINESTRING(100 0, 200 0)",
    )
    settings: dict[str, Any] = {
        "cost": "time",
        "cost_field": "speed",
        "context": context,
    }
    near = make_vector("POINT(0 0)", "POINT(100 0)")
    far = make_vector("POINT(0 0)", "POINT(200 0)")
    for speed in (None, 12):
        # 200 m at 60 km/h are 0.2 minutes, and 100 m at 12 km/h half a minute.
        for ends, minutes in ((near, 0.2), (far, 0.7)):
            if ends is far and speed is None:
                with pytest.raises(ToolError):
                    tools.shortest_path_between_points(
                        layer, ends, snap_distance=9, **settings
                    )
                with pytest.raises(ToolError):
                    tools.origin_and_destination_matrix(
                        layer, ends, snap_distance=9, **settings
                    )
                continue
            route = tools.shortest_path_between_points(
                layer, ends, default_speed=speed, **settings
            )
            assert read_rows(workspace, route, "cost") == [(pytest.approx(minutes),)]
            matrix = tools.origin_and_destination_matrix(
                layer, ends, default_speed=speed, **settings
            )
            costs = read_rows(workspace, matrix, "cost")
            assert costs == [(pytest.approx(minutes),)] * 2
        tree = tools.minimum_spanning_network(layer, default_speed=speed, **settings)
        kept = sorted(read_rows(workspace, tree, "name, cost"))
        assert (
            kept
            == [("r2", pytest.approx(0.2)), ("r3", pytest.approx(0.5))][
                : 1 if speed is None else 2
            ]
        )
