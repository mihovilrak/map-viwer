"""Integration: facilities on a network, compared with trying all choices."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import network_facilities
from mapviewer.postgis import Workspace
from network_data import SQUARES, make_lines, points
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
STREET = "LINESTRING(0 0, 1000 0)"
RING = ("LINESTRING(0 0, 0 125, 125 125, 125 0, 0 0)", None, "yes")


def log_of(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def on_street(ws: Workspace, *rows: tuple[float, float | None]) -> Vector:
    """Create points on the street with a number in the field ``Size %``."""
    values = sql.SQL(", ").join(
        sql.SQL("({}::float8, {}::float8)").format(*map(sql.Literal, row))
        for row in rows
    )
    return ws.create_vector(
        sql.SQL(
            'SELECT ST_SetSRID(ST_MakePoint(x, 0), 3765) AS geom, n AS "Size %%"'
            " FROM (VALUES {}) AS v(x, n)"
        ).format(values),
        srid=3765,
        name="places",
    )


class TestClosest:
    def test_two_each(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(*points((40, 0), (100, 90), (1010, 0)))
        places = make_vector(*points((0, 0), (110, 0), (100, 100), (2000, 0)))
        result = tools.closest_facility(layer, stops, places, count=2, context=context)
        columns = "name, facility, rank, cost, length"
        # Point 1 is 40 metres from facility 1, 70 from facility 2.
        expected = [
            ("f1", 1, 1, 40, 40),
            ("f1", 2, 2, 70, 70),
            ("f2", 3, 1, 10, 10),
            ("f2", 2, 2, 100, 100),
        ]
        assert read_rows(workspace, result, columns) == approx(expected)
        ends = "ST_X(ST_EndPoint(ST_GeometryN(geom, 1)))"
        assert read_rows(workspace, result, ends) == approx(
            [(0,), (110,), (100,), (110,)]
        )
        assert "1 points cannot reach a facility: 3" in log_of(context)
        result = tools.closest_facility(
            layer, stops, places, count=2, maximum_cost=40, context=context
        )
        assert read_rows(workspace, result, columns) == approx(
            [expected[0], expected[2]]
        )
        with pytest.raises(ToolError, match="No point can reach"):
            tools.closest_facility(
                layer, stops, places, maximum_cost=9, context=context
            )

    @pytest.mark.parametrize(
        ("travel", "expected"),
        [
            # Clockwise around a ring of 500 metres; the facilities are at 100 and 400.
            ("to the facility", (2, 50)),
            ("from the facility", (1, 250)),
        ],
    )
    def test_direction(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        travel: str,
        expected: tuple[Any, ...],
    ) -> None:
        layer = make_lines(workspace, RING)
        result = tools.closest_facility(
            layer,
            make_vector("POINT(125 25)"),  # at 350
            make_vector(*points((0, 100), (100, 0))),
            travel=travel,
            direction_field="one way",
            context=context,
        )
        start = "POINT(125 25)" if travel == "to the facility" else "POINT(0 100)"
        assert read_rows(workspace, result, "facility, cost") == approx([expected])
        first = "ST_AsText(ST_SnapToGrid(ST_StartPoint(ST_GeometryN(geom, 1)), 1e-6))"
        assert read_rows(workspace, result, first) == [(start,)]

    def test_facility_at_the_point(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        stops = make_vector(*points((5, 0), (50, 0)))
        result = tools.closest_facility(
            make_lines(workspace, STREET), stops, stops, context=context
        )
        columns = "facility, cost, length, geom IS NULL"
        assert read_rows(workspace, result, columns) == approx(
            [(1, 0, 0, True), (2, 0, 0, True)]
        )


class TestSnapping:
    def test_metres(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, *SQUARES)
        stops = make_vector(
            "POINT(30 4)",
            "POINT(250 50)",
            "POINT(50 0)",
            "POINT(500 500)",
            "MULTIPOINT((1 1), (2 2))",
            "MULTIPOINT((110 45))",
        )
        result = tools.snap_points_to_network(
            stops, layer, snap_distance=50, context=context
        )
        columns = "name, line_id, distance, ST_AsText(ST_CollectionHomogenize(geom))"
        assert read_rows(workspace, result, columns) == approx(
            [
                ("f1", 1, 4, "POINT(30 0)"),
                ("f2", 3, 50, "POINT(200 50)"),
                ("f3", 1, 0, "POINT(50 0)"),
                ("f4", None, None, "POINT(500 500)"),
                ("f5", None, None, "MULTIPOINT((1 1),(2 2))"),
                ("f6", 4, 10, "POINT(100 45)"),
            ]
        )

    def test_heights_and_names(self, workspace: Workspace, context: RunContext) -> None:
        stops = workspace.create_vector(
            sql.SQL(
                "SELECT ST_GeomFromText('POINT Z(5 5 7)', 3765) AS geom,"
                " 'č' AS line_id, 1 AS distance"
            ),
            srid=3765,
        )
        result = tools.snap_points_to_network(
            stops, make_lines(workspace, STREET), context=context
        )
        columns = "line_id, distance, line_id_2, distance_2, ST_AsText(geom)"
        assert read_rows(workspace, result, columns) == [
            ("č", 1, 1, 5.0, "MULTIPOINT Z ((5 0 7))")
        ]

    def test_other_system(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # 0.001 degrees north is 111.1 metres; points and lines differ in system.
        lines = tools.reproject_vector(
            make_lines(workspace, "LINESTRING(16 45, 16.01 45)", srid=4326),
            crs=3857,
            context=context,
        )
        result = tools.snap_points_to_network(
            make_vector("POINT(16.005 45.001)", srid=4326), lines, context=context
        )
        assert result.srid == 4326
        [(x, y, distance)] = read_rows(
            workspace,
            result,
            "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1)), distance",
        )
        assert (x, y) == pytest.approx((16.005, 45), abs=1e-6)
        assert distance == pytest.approx(111.1, rel=1e-3)

    def test_wrong_input(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, STREET)
        with pytest.raises(ToolError, match="expected points"):
            tools.snap_points_to_network(layer, layer, context=context)
        with pytest.raises(ToolError, match="no points near"):
            tools.snap_points_to_network(
                make_vector("POINT(0 9)"), layer, snap_distance=8, context=context
            )


class TestLocationAllocation:
    def test_hand_worked(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, STREET)
        homes = on_street(workspace, (0, 1), (100, 1), (900, 1), (1000, 10))
        places = make_vector(*points((50, 0), (500, 0), (950, 0), (1000, 0)))
        columns = "name, points, weight, total_cost, highest_cost"

        def choose(**settings: Any) -> list[tuple[Any, ...]]:
            result = tools.location_allocation(
                layer, homes, places, context=context, **settings
            )
            return read_rows(workspace, result, columns)

        # One: without weights the middle costs 1800 and 950 costs 1900.
        assert choose()[0][3] == pytest.approx(1800)
        # With weights, all go to the end: 1000 + 900 + 100.
        assert choose(weight_field="Size %") == approx([("f4", 4, 13, 2000, 1000)])
        # Any place between the last two homes would do.
        first, second = choose(count=2)
        assert [first, second[1:4]] == approx([("f1", 2, 2, 100, 50), (2, 2, 100)])
        assert choose(count=2, weight_field="Size %") == approx(
            [("f1", 2, 2, 100, 50), ("f4", 2, 11, 100, 100)]
        )
        # As many as possible within 60 metres; the others are not served.
        assert choose(maximum_cost=60)[0][1] == 2
        assert "2 points are not served" in log_of(context)
        # All four; one of them gets no point.
        assert choose(count=4) == approx(
            [
                ("f1", 2, 2, 100, 50),
                ("f2", 0, 0, 0, None),
                ("f3", 1, 1, 50, 50),
                ("f4", 1, 1, 0, 0),
            ]
        )

    @pytest.mark.parametrize("limit", [None, 150])
    @pytest.mark.parametrize("seed", range(4))
    def test_all_choices(
        self,
        workspace: Workspace,
        context: RunContext,
        limit: float | None,
        seed: int,
    ) -> None:
        random = np.random.default_rng(seed)
        homes = random.uniform(0, 1000, 12).round(1)
        weights = random.integers(0, 6, 12).astype(float)
        spots = random.uniform(0, 1000, 7).round(1)
        costs = np.abs(homes[:, None] - spots)
        if limit is not None:
            costs[costs > limit] = np.inf
        best = (np.inf, np.inf)
        for choice in itertools.combinations(range(7), 3):
            way = costs[:, choice].min(axis=1)
            served = np.isfinite(way)
            total = (way[served] * weights[served]).sum()
            best = min(best, (-weights[served].sum(), total))
        result = tools.location_allocation(
            make_lines(workspace, STREET),
            on_street(workspace, *zip(homes.tolist(), weights.tolist(), strict=True)),
            on_street(workspace, *((x, 0) for x in spots.tolist())),
            count=3,
            weight_field="Size %",
            maximum_cost=limit,
            context=context,
        )
        rows = read_rows(workspace, result, "weight, total_cost")
        assert len(rows) == 3
        assert (-sum(r[0] for r in rows), sum(r[1] for r in rows)) == pytest.approx(
            best
        )

    def test_direction(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # On the ring, from 0: candidates 50 metres before and 100 behind the point.
        homes = make_vector("POINT(0 100)")
        places = make_vector(*points((0, 50), (75, 125)))
        for travel, name, cost in (
            ("to the facility", "f2", 100),
            ("from the facility", "f1", 50),
        ):
            result = tools.location_allocation(
                make_lines(workspace, RING),
                homes,
                places,
                travel=travel,
                direction_field="one way",
                context=context,
            )
            assert read_rows(workspace, result, "name, total_cost") == approx(
                [(name, cost)]
            )

    def test_wrong_use(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        layer = make_lines(workspace, STREET)
        places = make_vector(*points((50, 0), (500, 0)))
        homes = on_street(workspace, (0, None), (100, -1), (200, 5))

        def fails(message: str, homes: Vector, **settings: Any) -> None:
            with pytest.raises(ToolError, match=message):
                tools.location_allocation(
                    layer, homes, places, context=context, **settings
                )

        fails("only 2 candidates", homes, count=3)
        fails("must not be negative", homes, weight_field="Size %")
        only = dataclasses.replace(homes, fids=(1,))
        fails("No point has a weight", only, weight_field="Size %")
        fails("No point can reach", homes, maximum_cost=1)
        monkeypatch.setattr(network_facilities, "MAX_CHOICES", 5)
        fails("at most 5 pairs", homes)

    def test_points_without_weight(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        homes = on_street(workspace, (0, None), (100, 0), (200, 0))
        result = tools.location_allocation(
            make_lines(workspace, STREET),
            homes,
            make_vector("POINT(50 0)"),
            weight_field="Size %",
            context=context,
        )
        columns = "points, weight, total_cost, highest_cost"
        assert read_rows(workspace, result, columns) == approx([(2, 0, 0, 150)])
        assert "1 points have no weight" in log_of(context)


class TestAssignment:
    def test_hand_worked(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, STREET)
        # Both are nearest to the first facility, which has room for one.
        homes = make_vector(*points((100, 0), (300, 0)))
        places = make_vector(*points((0, 0), (900, 0)))
        table = tools.assign_points_to_facilities(layer, homes, places, context=context)
        assert read_rows(workspace, table, "point, facility, cost") == approx(
            [(1, 1, 100), (2, 2, 600)]
        )
        table = tools.assign_points_to_facilities(
            layer, homes, places, capacity=2, context=context
        )
        assert read_rows(workspace, table, "point, facility, cost") == approx(
            [(1, 1, 100), (2, 1, 300)]
        )
        assert "Total cost: 400" in log_of(context)

    @pytest.mark.parametrize("seed", range(5))
    def test_all_choices(
        self, workspace: Workspace, context: RunContext, seed: int
    ) -> None:
        random = np.random.default_rng(seed)
        homes = random.uniform(0, 1000, 6).round(1)
        spots = random.uniform(0, 1000, 3).round(1)
        room = [2, 1, 1.9]
        limit = 400
        best = (0, np.inf)
        # 3 stands for no facility.
        for choice in itertools.product(range(4), repeat=6):
            cost = [abs(homes[i] - spots[j]) for i, j in enumerate(choice) if j < 3]
            full = any(choice.count(j) > int(n) for j, n in enumerate(room))
            if full or max(cost, default=0) > limit:
                continue
            best = min(best, (-len(cost), sum(cost)))
        table = tools.assign_points_to_facilities(
            make_lines(workspace, STREET),
            on_street(workspace, *((x, None) for x in homes.tolist())),
            on_street(workspace, *zip(spots.tolist(), room, strict=True)),
            capacity_field="Size %",
            maximum_cost=limit,
            context=context,
        )
        rows = read_rows(workspace, table, "point, facility, cost")
        assert [row[0] for row in rows] == list(range(1, 7))
        got = [row for row in rows if row[1] is not None]
        assert (-len(got), sum(row[2] for row in got)) == pytest.approx(best)
        for _, facility, _ in got:
            assert sum(row[1] == facility for row in got) <= room[facility - 1]
        assert all(row[2] is None for row in rows if row[1] is None)

    def test_direction_and_other_parts(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_lines(workspace, RING, STREET.replace("0 0", "9000 0"))
        homes = make_vector(*points((0, 100), (9000, 0)))
        places = make_vector("POINT(0 50)")
        for travel, cost in (("to the facility", 450), ("from the facility", 50)):
            table = tools.assign_points_to_facilities(
                layer,
                homes,
                places,
                travel=travel,
                capacity=5,
                direction_field="one way",
                context=context,
            )
            assert read_rows(workspace, table, "point, facility, cost") == approx(
                [(1, 1, cost), (2, None, None)]
            )

    def test_wrong_use(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        layer = make_lines(workspace, STREET)
        homes = make_vector(*points((0, 0), (90, 0)))
        places = on_street(workspace, (500, 0.5), (600, None))

        def fails(message: str, **settings: Any) -> None:
            with pytest.raises(ToolError, match=message):
                tools.assign_points_to_facilities(
                    layer, homes, places, context=context, **settings
                )

        fails("no capacity", capacity=0)
        fails("no capacity", capacity_field="Size %")
        fails("No point can reach", maximum_cost=10)
        fails("no field", capacity_field="x")
        monkeypatch.setattr("mapviewer.library._network.MAX_MATRIX", 4)
        fails("too many", capacity=9)
