"""Integration: speeds, stops, gaps and meetings of moving objects."""

from __future__ import annotations

import dataclasses
import datetime
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.vector_tracks import find_stops, meetings
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]

START = 1_767_225_600  # 1 January 2026, 0:00
XY = "round(ST_X(ST_GeometryN(geom, 1))::numeric, 6)::float,"
XY += " round(ST_Y(ST_GeometryN(geom, 1))::numeric, 6)::float"


def moment(seconds: float) -> datetime.datetime:
    return datetime.datetime(2026, 1, 1) + datetime.timedelta(seconds=seconds)


def track(*fixes: tuple[float, float, float]) -> str:
    """Return a line with the time, in seconds after the start, as measure."""
    return (
        "LINESTRING M (" + ",".join(f"{x} {y} {START + t}" for x, y, t in fixes) + ")"
    )


@pytest.fixture
def make_fixes(workspace: Workspace) -> Callable[..., Vector]:
    """Create positions: x, y, seconds after the start (or nothing), and the object."""

    def _make(rows: Sequence[tuple[Any, ...]], srid: int = 3765) -> Vector:
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_SetSRID(ST_MakePoint(v.x, v.y), {}) AS geom,"
                " timestamp '2026-01-01' + v.t * interval '1 second' AS \"at %%\","
                " v.o AS who FROM (VALUES {}) AS v(x, y, t, o)"
            ).format(
                sql.Literal(srid),
                sql.SQL(", ").join(
                    sql.SQL("({}::float8, {}::float8, {}::float8, {}::text)").format(
                        *map(sql.Literal, (*row, "a")[:4])
                    )
                    for row in rows
                ),
            ),
            srid=srid,
            name="fixes",
        )

    return _make


# --- checks


@pytest.mark.integration
def test_check_trajectories(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        track((0, 0, 0), (1, 0, 5), (2, 0, 9)),
        track((0, 0, 0), (1, 0, 9), (2, 0, 4), (3, 0, 4)),
        "MULTILINESTRING M ((0 0 5,1 0 6),(5 5 1,6 5 2,7 5 1.5))",
    )
    result = tools.check_trajectories(layer, context=context)
    columns = "feature_id, problem, part, vertex, seconds, ST_AsText(ST_Force2D(geom))"
    assert read_rows(workspace, result, columns) == [
        (2, "Time goes backwards", 1, 3, -5, "MULTIPOINT((2 0))"),
        (2, "Time stands still", 1, 4, 0, "MULTIPOINT((3 0))"),
        (3, "Time goes backwards", 2, 3, -0.5, "MULTIPOINT((7 5))"),
    ]
    assert context.entries[-1].message == "Problems found: 3"


@pytest.mark.integration
def test_trajectories_as_postgis_sees_them(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    rng = np.random.default_rng(8)
    lines = [
        track(*((i, 0, float(t)) for i, t in enumerate(np.cumsum(steps))))
        for steps in rng.integers(0, 9, (30, 5))
    ]
    layer = make_vector(*lines)
    result = tools.check_trajectories(layer, context=context)
    wrong = {fid for (fid,) in read_rows(workspace, result, "feature_id")}
    valid = "fid, ST_IsValidTrajectory(ST_GeometryN(geom, 1))"
    assert wrong == {
        fid for fid, good in read_rows(workspace, layer, valid) if not good
    }
    assert 0 < len(wrong) < 30


# --- meetings


def test_meetings_by_hand() -> None:
    """Two objects pass each other: one moves east, one north, 10 m from it."""
    one = np.array([[0, 0, 0], [100, 0, 100.0]])
    other = np.array([[50, -60, 0], [50, 40, 100.0]])
    # At the time t the difference is (50 - t, t - 60): the square is lowest at t = 55.
    [found] = meetings(one, other, math.inf)
    assert (found.start, found.end, found.time) == pytest.approx((0, 100, 55))
    assert found.distance == pytest.approx(math.hypot(5, 5))
    assert (found.x, found.y) == pytest.approx((52.5, -2.5))
    # 2 (t - 55)² + 50 = 25² at 55 ± sqrt(287.5)
    [near] = meetings(one, other, 25)
    half = math.sqrt((25**2 - 50) / 2)
    assert (near.start, near.end, near.time) == pytest.approx(
        (55 - half, 55 + half, 55)
    )
    assert meetings(one, other, 7) == []


def test_meetings_special_cases() -> None:
    still = np.array([[0, 0, 0], [0, 0, 50.0]])
    # side by side without moving, for the time they have in common
    beside = np.array([[3, 4, 20], [3, 4, 90.0]])
    [found] = meetings(still, beside, 5)
    assert (found.start, found.end, found.distance) == (20, 50, 5)
    # only one moment in common
    later = np.array([[6, 8, 50], [0, 0, 90.0]])
    [found] = meetings(still, later, 10)
    assert (found.start, found.end, found.time, found.distance) == (50, 50, 50, 10)
    assert meetings(still, np.add(later, [0, 0, 1]), 1000) == []
    # there and back again: near at both ends of the time
    trip = np.array([[0, 0, 0], [100, 0, 20], [0, 0, 50.0]])
    first, second = meetings(still, trip, 10)
    assert (first.start, first.end, first.distance) == pytest.approx((0, 2, 0))
    assert (second.start, second.end, second.distance) == pytest.approx((47, 50, 0))
    # vertices on the way do not split an encounter
    assert len(meetings(still, np.insert(trip, 1, [2, 0, 0.4], axis=0), 10)) == 2


def test_meetings_against_small_steps() -> None:
    """Random tracks, compared with their distance at many moments."""
    rng = np.random.default_rng(2)
    for _ in range(40):
        one, other = (
            np.column_stack(
                [rng.uniform(0, 100, (6, 2)), np.sort(rng.uniform(0, 100, 6))]
            )
            for _ in range(2)
        )
        times = np.linspace(
            max(one[0, 2], other[0, 2]), min(one[-1, 2], other[-1, 2]), 20_001
        )
        away = np.hypot(
            *(
                np.interp(times, one[:, 2], one[:, i])
                - np.interp(times, other[:, 2], other[:, i])
                for i in (0, 1)
            )
        )
        found = meetings(one, other, 30)
        near = np.zeros(len(times), bool)
        for m in found:
            near |= (times >= m.start) & (times <= m.end)
        assert (near == (away <= 30)).mean() > 0.999
        [closest] = meetings(one, other, math.inf)
        assert closest.distance == pytest.approx(away.min(), abs=0.05)
        if found:
            assert min(m.distance for m in found) == pytest.approx(closest.distance)


@pytest.mark.integration
def test_closest_point_of_approach(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        track((0, 0, 0), (100, 0, 100)),
        track((50, -60, 0), (50, 40, 100)),
        track((0, 0, 500), (100, 0, 600)),  # later, so it meets nobody
        track((52.5, -2.5, 55), (900, 900, 56)),
    )
    result = tools.closest_point_of_approach(layer, context=context)
    columns = f"track_id, other_id, time, measure, distance, {XY}"
    rows = read_rows(workspace, result, columns)
    assert (
        rows[0]
        == approx([(1, 2, moment(55), START + 55, math.hypot(5, 5), 52.5, -2.5)])[0]
    )
    assert [row[:2] for row in rows] == [(1, 2), (1, 4), (2, 4)]
    # PostGIS has functions for it that work with single lines.
    pair = "(SELECT ST_GeometryN(o.geom, 1) FROM {} AS o WHERE o.fid = {})"
    for one, other, _, time, distance, *_ in rows:
        a, b = (
            sql.SQL(pair).format(workspace.relation(layer), sql.Literal(n))
            for n in (one, other)
        )
        query = sql.SQL(
            "SELECT ST_ClosestPointOfApproach({0}, {1}), ST_DistanceCPA({0}, {1})"
        ).format(a, b)
        with workspace.connection() as conn:
            assert conn.execute(query).fetchone() == pytest.approx((time, distance))
    near = tools.closest_point_of_approach(layer, maximum_distance=5, context=context)
    assert [row[:2] for row in read_rows(workspace, near, columns)] == [(1, 4), (2, 4)]


@pytest.mark.integration
def test_closest_point_of_approach_of_two_layers(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Parts are tracks of the same object, and there is nothing in the gap."""
    ours = make_vector("MULTILINESTRING M ((0 0 0,10 0 10),(50 0 50,60 0 60))")
    theirs = make_vector(
        "LINESTRING M (30 5 0,30 5 100)", "LINESTRING M (55 7 0,55 7 100)"
    )
    result = tools.closest_point_of_approach(ours, theirs, context=context)
    columns = f"track_id, other_id, time, measure, distance, {XY}"
    assert read_rows(workspace, result, columns) == approx(
        [
            # 20 m away at the end of the first part and at the start of the second:
            # the earlier moment counts
            (1, 1, datetime.datetime(1970, 1, 1, 0, 0, 10), 10, 20.6155281, 20, 2.5),
            (1, 2, datetime.datetime(1970, 1, 1, 0, 0, 55), 55, 7, 55, 3.5),
        ]
    )
    # the same layer twice means pairs in it
    itself = tools.closest_point_of_approach(theirs, theirs, context=context)
    assert read_rows(workspace, itself, "track_id, other_id") == [(1, 2)]
    # measures that are no times
    far = make_vector(
        "LINESTRING M (0 0 1e15,9 0 2e15)", "LINESTRING M (0 1 0,9 1 2e15)"
    )
    odd = tools.closest_point_of_approach(far, context=context)
    [(time, _)] = read_rows(workspace, odd, "time, measure")
    assert time is None


@pytest.mark.integration
def test_tracks_within_distance(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        track((0, 0, 0), (0, 0, 60)),
        track((0, 0, 0), (100, 0, 20), (0, 0, 50)),
        name="tracks",
    )
    columns = f"track_id, other_id, start_time, end_time, seconds, distance, {XY}"
    result = tools.tracks_within_distance(layer, distance=10, context=context)
    rows = read_rows(workspace, result, columns)
    assert [row[:2] for row in rows] == [(1, 2), (1, 2)]
    assert [row[4:] for row in rows] == approx([(2, 0, 0, 0), (3, 0, 0, 0)])
    assert rows[0][2] == moment(0)
    assert abs(rows[1][2] - moment(47)) < datetime.timedelta(milliseconds=1)
    longer = tools.tracks_within_distance(
        layer, distance=10, minimum_time=2.5, context=context
    )
    assert read_rows(workspace, longer, "round(seconds::numeric, 3)::float") == [(3,)]
    none = tools.tracks_within_distance(
        dataclasses.replace(layer, fids=(1,)), distance=10, context=context
    )
    assert read_rows(workspace, none, "fid") == []


@pytest.mark.integration
def test_meetings_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """One minute of latitude is about 1852 m."""
    layer = make_vector(
        "LINESTRING M (16 45 0,16.01 45 10)",
        "LINESTRING M (16 45.0166667 0,16.01 45.0166667 10)",
        srid=4326,
    )
    result = tools.closest_point_of_approach(layer, context=context)
    [(distance,)] = read_rows(workspace, result, "distance")
    assert distance == pytest.approx(1852, rel=2e-3)


@pytest.mark.integration
def test_wrong_times_are_refused(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector(
        track((0, 0, 0), (1, 0, 5), (2, 0, 5)), track((0, 0, 0), (1, 0, 5))
    )
    with pytest.raises(ToolError, match="always grow in 1 tracks"):
        tools.closest_point_of_approach(layer, context=context)


# --- positions


@pytest.mark.integration
def test_track_speed_and_heading(
    workspace: Workspace, make_fixes: MakeVector, context: RunContext
) -> None:
    layer = make_fixes(
        [
            (30, 40, 10, "a"),
            (0, 0, 0, "a"),  # earlier, but stored later
            (30, 40, 20, "a"),  # did not move
            (20, 40, 20, "a"),  # at the same time somewhere else
            (5, 5, None, "a"),
            (0, 0, 0, "b"),
            (0, -36, 36, "b"),
        ]
    )
    result = tools.track_speed_and_heading(
        layer, time_field="at %", object_field="who", context=context
    )
    north_east = math.degrees(math.atan2(30, 40))
    columns = "who, seconds, distance, speed, heading"
    assert read_rows(workspace, result, columns) == approx(
        [
            ("a", 10, 50, 18, north_east),
            ("a", None, None, None, None),
            ("a", 10, 0, 0, None),
            ("a", 0, 10, None, 270),
            ("a", None, None, None, None),
            ("b", None, None, None, None),
            ("b", 36, 36, 3.6, 180),
        ]
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("unit", "speed"),
    [("km/h", 360), ("m/s", 100), ("mph", 223.69363), ("knots", 194.38445)],
)
def test_units_of_speed(
    workspace: Workspace,
    make_fixes: MakeVector,
    context: RunContext,
    unit: str,
    speed: float,
) -> None:
    layer = make_fixes([(0, 0, 0), (1000, 0, 10)])
    result = tools.track_speed_and_heading(
        layer, time_field="at %", unit=unit, context=context
    )
    assert read_rows(workspace, result, "speed") == approx([(None,), (speed,)])


@pytest.mark.integration
def test_speed_in_degrees(
    workspace: Workspace, make_fixes: MakeVector, context: RunContext
) -> None:
    """The date line is no border, and north is true north."""
    layer = make_fixes([(179.99, 0, 0), (-179.99, 0, 100)], srid=4326)
    result = tools.track_speed_and_heading(
        layer, time_field="at %", unit="m/s", context=context
    )
    # 0.02 degrees of the equator, whose radius is 6378137 m
    metres = math.radians(0.02) * 6378137
    [_, row] = read_rows(workspace, result, "distance, speed, heading")
    assert row == pytest.approx((metres, metres / 100, 90), rel=1e-6)


@pytest.mark.parametrize(
    ("places", "seconds", "expected"),
    [
        ([0, 1, 2, 3, 50, 51, 52, 90], 2, [(0, 3), (4, 6)]),
        # the first of the drifting positions is too far from the later ones
        ([0, 6, 12, 14, 15], 2, [(1, 4)]),
        ([0, 20, 40], 1, []),
        ([0], 0, []),
        ([], 0, []),
        ([5] * 100, 99, [(0, 99)]),
        ([5] * 100, 100, []),
    ],
)
def test_find_stops(
    places: list[float], seconds: float, expected: list[tuple[int, int]]
) -> None:
    """Positions along a line, one each second; at most 10 m from the first."""
    x = np.array(places, float)
    assert find_stops(np.arange(len(x)), x, x * 0, 10, seconds) == expected


@pytest.mark.integration
def test_detect_stops(
    workspace: Workspace, make_fixes: MakeVector, context: RunContext
) -> None:
    minute = 60
    layer = make_fixes(
        [
            *[(1000, 1000, 9 * minute, "b"), (1000, 1004, 2 * minute, "b")],
            *[(0, 0, 0, "a"), (10, 0, 4 * minute, "a"), (20, 30, 8 * minute, "a")],
            *[(500, 0, 9 * minute, "a"), (500, 0, None, "a")],
            *[(900, 0, 20 * minute, "a"), (900, 0, 22 * minute, "a")],
        ]
    )
    settings: dict[str, Any] = {"time_field": "at %", "object_field": "who"}
    result = tools.detect_stops(layer, context=context, **settings)
    columns = f"who, start_time, end_time, minutes, points, {XY}"
    assert read_rows(workspace, result, columns) == approx(
        [
            ("a", moment(0), moment(480), 8, 3, 10, 10),
            ("b", moment(120), moment(540), 7, 2, 1000, 1002),
        ]
    )
    short = tools.detect_stops(layer, minimum_time=2, context=context, **settings)
    assert read_rows(workspace, short, "minutes") == [(8,), (2,), (7,)]
    narrow = tools.detect_stops(layer, distance=12, context=context, **settings)
    assert read_rows(workspace, narrow, "who") == [("b",)]
    # The name can be anything, such as an empty list.
    listed = workspace.create_vector(
        sql.SQL("SELECT *, '{{}}'::text[] AS names FROM {}").format(
            workspace.relation(
                tools.extract_by_expression(
                    layer, expression="who = 'a'", context=context
                )
            )
        ),
        srid=layer.srid,
    )
    stops = tools.detect_stops(
        listed, time_field="at %", object_field="names", context=context
    )
    assert read_rows(workspace, stops, "names, points") == [([], 3)]
    # Without the object, the positions of both are one track.
    mixed = tools.detect_stops(layer, time_field="at %", context=context)
    assert read_rows(workspace, mixed, "fid") == []


@pytest.mark.integration
def test_stops_in_degrees(
    workspace: Workspace, make_fixes: MakeVector, context: RunContext
) -> None:
    """0.0005 degrees are 39 m in the east and 56 m in the north at 45 degrees."""
    for x, y, count in ((0.0005, 0, 1), (0, 0.0005, 0)):
        layer = make_fixes([(16, 45, 0), (16 + x, 45 + y, 600)], srid=4326)
        result = tools.detect_stops(layer, time_field="at %", context=context)
        assert len(read_rows(workspace, result, "fid")) == count


# --- gaps


@pytest.mark.integration
@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            {"maximum_time": 10},
            [
                (1, 1, 0, 10, "MULTILINESTRING M ((0 0 0,10 0 10))"),
                (1, 2, 50, 70, "MULTILINESTRING M ((20 0 50,30 0 60,90 0 70))"),
            ],
        ),
        (
            {"maximum_distance": 10},
            [(1, 1, 0, 60, "MULTILINESTRING M ((0 0 0,10 0 10,20 0 50,30 0 60))")],
        ),
        (
            {"maximum_distance": 10, "maximum_time": 10},
            [
                (1, 1, 0, 10, "MULTILINESTRING M ((0 0 0,10 0 10))"),
                (1, 2, 50, 60, "MULTILINESTRING M ((20 0 50,30 0 60))"),
            ],
        ),
        ({"maximum_time": 5}, []),
        (
            {"maximum_time": 40},
            [
                (
                    *(1, 1, 0, 70),
                    "MULTILINESTRING M ((0 0 0,10 0 10,20 0 50,30 0 60,90 0 70))",
                )
            ],
        ),
    ],
)
def test_split_tracks_at_gaps(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    settings: dict[str, Any],
    expected: Rows,
) -> None:
    layer = make_vector("LINESTRING M (0 0 0,10 0 10,20 0 50,30 0 60,90 0 70)")
    result = tools.split_tracks_at_gaps(layer, context=context, **settings)
    times = ", ".join(f"extract(epoch FROM {t}_time)::float" for t in ("start", "end"))
    rows = read_rows(workspace, result, f"part, piece, {times}, ST_AsText(geom)")
    assert rows == expected


@pytest.mark.integration
def test_gaps_in_several_parts(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "MULTILINESTRING ZM ((0 0 9 0,1 0 9 1),(5 0 9 0,6 0 9 1,7 0 9 9,8 0 9 10))"
    )
    result = tools.split_tracks_at_gaps(layer, maximum_time=1, context=context)
    assert read_rows(workspace, result, "name, part, piece, ST_AsText(geom)") == [
        ("f1", 1, 1, "MULTILINESTRING ZM ((0 0 9 0,1 0 9 1))"),
        ("f1", 2, 1, "MULTILINESTRING ZM ((5 0 9 0,6 0 9 1))"),
        ("f1", 2, 2, "MULTILINESTRING ZM ((7 0 9 9,8 0 9 10))"),
    ]


@pytest.mark.integration
def test_gaps_are_metres(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """0.01 degrees are 1112 m to the north."""
    layer = make_vector("LINESTRING M (16 45 0,16 45.01 1)", srid=4326)
    for limit, count in ((1110, 0), (1114, 1)):
        result = tools.split_tracks_at_gaps(
            layer, maximum_distance=limit, context=context
        )
        assert len(read_rows(workspace, result, "fid")) == count


@pytest.mark.integration
@pytest.mark.parametrize(
    ("tool", "shape", "settings", "message"),
    [
        ("check_trajectories", "LINESTRING(0 0,1 1)", {}, "no M values"),
        ("check_trajectories", "POINT M (0 0 1)", {}, "not a line layer"),
        ("closest_point_of_approach", "LINESTRING(0 0,1 1)", {}, "no M values"),
        ("tracks_within_distance", "POINT M (0 0 1)", {}, "not a line layer"),
        ("split_tracks_at_gaps", "LINESTRING M (0 0 1,1 1 2)", {}, "Enter the longest"),
        ("split_tracks_at_gaps", "LINESTRING(0 0,1 1)", {"maximum_time": 1}, "no M"),
        ("detect_stops", "POINT(0 0)", {"time_field": "name"}, "does not hold dates"),
        (
            "track_speed_and_heading",
            "POINT(0 0)",
            {"time_field": "value"},
            "does not hold dates",
        ),
        (
            "track_speed_and_heading",
            "LINESTRING(0 0,1 1)",
            {"time_field": "value"},
            "not a point layer",
        ),
    ],
)
def test_wrong_use(
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shape: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_vector(shape), context=context, **settings)
