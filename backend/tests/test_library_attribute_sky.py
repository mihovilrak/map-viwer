"""Seasons and quarters, and where the sun and the moon are."""

from __future__ import annotations

import datetime
from typing import Any, cast

import numpy as np
import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library import attribute_sky as sky
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

library.load()
integration = pytest.mark.integration


def make(ws: Workspace, query: str) -> Table:
    return ws.create_table(sql.SQL(cast(Any, query)), name="t")


def column(ws: Workspace, data: Table, name: str) -> list[Any]:
    return [v for (v,) in read_rows(ws, data, name)]


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


# --- seasons

DAYS = [
    *("2026-01-01", "2026-03-20", "2026-03-21", "2026-06-20", "2026-06-21"),
    *("2026-09-22", "2026-09-23", "2026-12-20", "2026-12-21", "2024-02-29"),
]


@integration
@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            {},
            ["2026-Q1"] * 3
            + ["2026-Q2"] * 2
            + ["2026-Q3"] * 2
            + ["2026-Q4"] * 2
            + ["2024-Q1"],
        ),
        (
            {"first_month": 4},
            ["2025-Q4"] * 3
            + ["2026-Q1"] * 2
            + ["2026-Q2"] * 2
            + ["2026-Q3"] * 2
            + ["2023-Q4"],
        ),
        (
            {"period": "half-year", "with_year": False},
            ["H1"] * 5 + ["H2"] * 4 + ["H1"],
        ),
        (
            {"period": "half-year", "first_month": 12},
            ["2025-H1"] * 3 + ["2025-H2"] * 4 + ["2026-H1"] * 2 + ["2023-H1"],
        ),
        (
            {"period": "season"},
            ["2025/26 winter", *["2026 spring"] * 2, *["2026 summer"] * 2]
            + ["2026 autumn"] * 2
            + ["2026/27 winter"] * 2
            + ["2023/24 winter"],
        ),
        (
            {
                **{"period": "season", "with_year": False},
                "season_starts": "equinoxes and solstices",
            },
            [
                *("winter", "winter", "spring", "spring", "summer", "summer"),
                *("autumn", "autumn", "winter", "winter"),
            ],
        ),
        (
            {"period": "season", "hemisphere": "southern"},
            ["2025/26 summer", *["2026 autumn"] * 2, *["2026 winter"] * 2]
            + ["2026 spring"] * 2
            + ["2026/27 summer"] * 2
            + ["2023/24 summer"],
        ),
    ],
)
def test_season_or_quarter(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    expected: list[str],
) -> None:
    rows = ", ".join(f"(date '{day}')" for day in DAYS)
    table = make(workspace, f"SELECT * FROM (VALUES {rows}) AS s(d)")  # noqa: S608
    result = tools.season_or_quarter(table, field="d", **settings, context=context)
    assert column(workspace, result, "period") == expected


@integration
def test_unusual_dates(workspace: Workspace, context: RunContext) -> None:
    table = make(
        workspace,
        "SELECT * FROM (VALUES (timestamp '0001-01-01'), ('9999-12-31 23:59:59'),"
        " ('12026-07-01'), ('infinity'), (NULL), ('1899-12-01'),"
        " ('0044-03-15 BC')) AS s(d)",
    )
    for settings, expected in (
        ({}, ["0001-Q1", "9999-Q4", "12026-Q3", None, None, "1899-Q4", None]),
        (
            {"first_month": 2},
            ["0000-Q4", "9999-Q4", "12026-Q2", None, None, "1899-Q4", None],
        ),
        (
            {"period": "season"},
            [
                *("0000/01 winter", "9999/00 winter", "12026 summer", None, None),
                *("1899/00 winter", None),
            ],
        ),
    ):
        result = tools.season_or_quarter(table, field="d", **settings, context=context)
        assert column(workspace, result, "period") == expected


# --- formulas


def days(*moment: int) -> np.ndarray:
    """Return the Julian day of a moment in universal time."""
    time = datetime.datetime(*moment, tzinfo=datetime.UTC)
    return np.array([time.timestamp() / 86400 + 2440587.5])


def seen(body: Any, moment: tuple[int, ...], place: tuple[float, float]) -> list[float]:
    """Return azimuth and height without refraction."""
    day = days(*moment)
    x, y = (np.array([v]) for v in place)
    found = sky.horizontal(body(sky.centuries(day)), day, x, y)
    return [float(v[0]) for v in found]


def test_examples_of_meeus() -> None:
    """Astronomical Algorithms, examples 25.a, 47.a and 48.a."""
    sun = sky.sun(np.array([(2448908.5 - 2451545) / 36525]))
    assert sun.longitude[0] == pytest.approx(199.90895, abs=0.001)
    assert sun.distance[0] == pytest.approx(0.99766 * 149597870.7, rel=1e-5)
    time = np.array([(2448724.5 - 2451545) / 36525])
    moon = sky.moon(time)
    assert moon.longitude[0] == pytest.approx(133.167265, abs=0.01)
    assert moon.latitude[0] == pytest.approx(-3.229126, abs=0.01)
    assert moon.distance[0] == pytest.approx(368409.7, abs=100)
    assert sky.lit_part(np.array([2448724.5]))[0] == pytest.approx(0.6786, abs=0.001)


def test_example_of_nrel() -> None:
    """The example of the Solar Position Algorithm (Reda and Andreas, 2004).

    The zenith angle of 50.11162 has a refraction of 0.0164 degrees, for the thin air at
    a height of 1830 m.
    """
    azimuth, height = seen(sky.sun, (2003, 10, 17, 19, 30, 30), (-105.1786, 39.742476))
    assert azimuth == pytest.approx(194.34024, abs=0.01)
    assert height == pytest.approx(90 - 50.11162 - 0.0164, abs=0.01)


@pytest.mark.parametrize(
    ("moment", "place"),
    [
        # Where total eclipses were longest, from the catalogue of NASA.
        ((1999, 8, 11, 11, 3, 4), (24.3, 45.1)),
        ((2009, 7, 22, 2, 35, 21), (144.1, 24.2)),
        ((2017, 8, 21, 18, 25, 32), (-87.7, 37.0)),
        ((2024, 4, 8, 18, 17, 18), (-104.1, 25.3)),
    ],
)
def test_sun_and_moon_meet_in_an_eclipse(
    moment: tuple[int, ...], place: tuple[float, float]
) -> None:
    """Independent of any formula: the moon stood in front of the sun."""
    sun, moon = seen(sky.sun, moment, place), seen(sky.moon, moment, place)
    assert moon[1] == pytest.approx(sun[1], abs=0.05)
    across = (moon[0] - sun[0]) * np.cos(np.radians(sun[1]))
    assert across == pytest.approx(0, abs=0.05)
    assert sky.lit_part(days(*moment))[0] < 0.0005


def test_refraction() -> None:
    """The well-known 34 minutes at the horizon, 1 minute at 45 degrees."""
    found = sky.refraction(np.array([-0.5667, 0.0, 45.0, 90.0, -5.0]))
    assert found[0] == pytest.approx(0.5667, abs=0.07)
    assert found[1] == pytest.approx(0.48, abs=0.01)
    assert found[2] == pytest.approx(1 / 60, abs=0.001)
    assert found[3:].tolist() == [0, 0]


# --- tools


@integration
def test_sun_over_zagreb(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """At noon on the longest day, the sun is 90 - 45.8 + 23.44 degrees high.

    Local noon in Zagreb is 12:57:53 in summer: 13:00 minus 3 min 55 s for the longitude
    of 15.98 degrees, and 1 min 48 s later because of the equation of time.
    """
    layer = make_vector("POINT(15.98 45.8)", "POINT(15.98 -45.8)", srid=4326)
    result = tools.sun_position(
        layer,
        **{"date_and_time": "2026-06-21 12:57:53", "time_zone": "Europe/Zagreb"},
        context=context,
    )
    [north, south] = read_rows(workspace, result, "sun_azimuth, sun_height")
    assert north == (pytest.approx(180, abs=0.15), pytest.approx(67.64, abs=0.03))
    assert min(south[0], 360 - south[0]) < 0.1
    assert south[1] == pytest.approx(90 - 45.8 - 23.44, abs=0.05)


@integration
def test_times_in_a_field(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """Zones with daylight saving time, and a field that stores a zone itself."""
    layer = make_vector(*["POINT(15.98 45.8)"] * 5, srid=4326)
    with workspace.connection() as conn:
        conn.execute(
            sql.SQL(
                "ALTER TABLE {} ADD COLUMN t timestamp, ADD COLUMN z timestamptz"
            ).format(sql.Identifier(workspace.schema, layer.table))
        )
        conn.execute(
            sql.SQL(
                "UPDATE {} AS t SET t = v.t::timestamp, z = v.z::timestamptz"
                " FROM (VALUES"
                " (1, '2026-06-21 12:00', '2026-06-21 10:00+00'),"
                " (2, '2026-01-21 12:00', '2026-01-21 06:00-05'),"
                " (3, NULL, NULL), (4, 'infinity', 'infinity'),"
                " (5, '1850-01-01', '1850-01-01 00:00+00')) AS v(fid, t, z)"
                " WHERE t.fid = v.fid"
            ).format(sql.Identifier(workspace.schema, layer.table))
        )
    local = tools.sun_position(
        layer, date_field="t", time_zone="europe/zagreb", context=context
    )
    stored = tools.sun_position(layer, date_field="z", context=context)
    first, second = (
        read_rows(workspace, r, "sun_azimuth, sun_height") for r in (local, stored)
    )
    assert first[:2] == second[:2]
    assert first[2:4] == [(None, None)] * 2
    assert first[4][1] < -60  # midnight in winter
    assert first[0][1] > first[1][1] > 20
    assert "2 features without a time or a place" in log(context)


@integration
def test_moon_and_choices(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """The eclipse of 1999 again, in a layer with metres, and as an hour earlier."""
    layer = make_vector("POINT(24.3 45.1)", srid=4326)
    moved = tools.reproject_vector(layer, crs=32635, context=context)
    settings = {"date_and_time": "1999-08-11 11:03:04", "context": context}
    moon = tools.moon_position(moved, **settings)
    [(azimuth, height, lit)] = read_rows(
        workspace, moon, "moon_azimuth, moon_height, moon_lit"
    )
    sun = tools.sun_position(layer, **settings)
    [(x, y)] = read_rows(workspace, sun, "sun_azimuth, sun_height")
    assert (azimuth, height, lit) == (
        *(pytest.approx(x, abs=0.1), pytest.approx(y, abs=0.05), 0),
    )
    # The catalogue of NASA gives 59 degrees for the height of the sun.
    assert y == pytest.approx(59, abs=0.6)
    plain = tools.sun_position(layer, refraction=False, **settings)
    [(lower,)] = read_rows(workspace, plain, "sun_height")
    assert y - lower == pytest.approx(1 / 60 / np.tan(np.radians(59)), abs=0.0005)


@integration
def test_places(workspace: Workspace, context: RunContext, make_vector: Any) -> None:
    """Shapes use their middle; empty ones and the poles are no problem."""
    layer = make_vector(
        *("POINT(1 1)", "POINT(0 90)", "POINT(180 0)", "POINT(-180 0)"), srid=4326
    )
    result = tools.sun_position(
        layer, date_and_time="2026-06-21T12:00", context=context
    )
    found = read_rows(workspace, result, "sun_azimuth, sun_height")
    assert found[1][1] == pytest.approx(23.44, abs=0.05)
    assert found[2] == found[3]
    box = make_vector("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))", srid=4326)
    result = tools.sun_position(box, date_and_time="2026-06-21T12:00", context=context)
    assert read_rows(workspace, result, "sun_azimuth, sun_height") == [found[0]]


@integration
def test_names_and_dates_without_time(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    layer = make_vector("POINT(0 51.5)", srid=4326)
    with workspace.connection() as conn:
        conn.execute(
            sql.SQL(
                "ALTER TABLE {} ADD COLUMN sun_height date DEFAULT '2026-12-21'"
            ).format(sql.Identifier(workspace.schema, layer.table))
        )
    result = tools.sun_position(layer, date_field="sun_height", context=context)
    [(date, height)] = read_rows(workspace, result, "sun_height, sun_height_2")
    assert date == datetime.date(2026, 12, 21)
    assert height == pytest.approx(-(90 - 51.5) - 23.44, abs=0.1)
    assert "midnight is used" in log(context)


@integration
@pytest.mark.parametrize("tool", ["sun_position", "moon_position"])
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "Choose a field with dates, or enter a date and time"),
        ({"date_and_time": "21.6.2026"}, "is not a date and time"),
        ({"date_and_time": "2026-02-30"}, "is not a date and time"),
        ({"date_and_time": "2026-06-21 12:00+02:00"}, "time zone in its own"),
        ({"date_and_time": "2026-06-21", "time_zone": "Zagreb"}, "Unknown time zone"),
        ({"date_field": "name"}, "does not hold dates"),
        ({"date_field": "x"}, 'no field "x"'),
    ],
)
def test_errors(
    context: RunContext,
    make_vector: Any,
    tool: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_vector("POINT(0 0)"), **settings, context=context)
