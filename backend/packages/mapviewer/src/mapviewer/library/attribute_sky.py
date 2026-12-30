"""Attribute table: seasons, and where the sun and the moon are in the sky.

The positions are calculated as in Jean Meeus, Astronomical Algorithms (chapters 12, 13,
22, 25, 40, 47 and 48), with the largest terms only.
"""

from __future__ import annotations

import dataclasses
import datetime
from collections.abc import Callable, Iterator

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import RESULT, ROWS, Rows, new_field
from mapviewer.library._raster import stage
from mapviewer.library._shapes import transformed
from mapviewer.library.attribute_dates import DATE
from mapviewer.postgis import unique_name
from mapviewer.tools import Param, Port, tools

_NORTH, _SOUTH = "northern", "southern"
_FIRST_DAY, _FIXED_DAYS = "first of the month", "equinoxes and solstices"
_SEASONS = ("winter", "spring", "summer", "autumn")


@tools.tool(
    "season_or_quarter",
    "Season or quarter",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        DATE,
        Param(
            "period",
            "choice",
            "quarter",
            choices=("quarter", "half-year", "season"),
            help="What to write: Q1 to Q4, H1 and H2, or winter to autumn",
        ),
        Param("with_year", "boolean", True, help="Write 2026-Q1 and not only Q1"),
        Param(
            "first_month",
            "integer",
            1,
            minimum=1,
            maximum=12,
            help="Month in which the year starts, for business years; not used for"
            " seasons",
        ),
        Param(
            "hemisphere",
            "choice",
            _NORTH,
            choices=(_NORTH, _SOUTH),
            help="For seasons: in the southern one, summer starts in December",
        ),
        Param(
            "season_starts",
            "choice",
            _FIRST_DAY,
            choices=(_FIRST_DAY, _FIXED_DAYS),
            help="On 1 March, June, September and December, as for weather data, or on"
            " 21 March, 21 June, 23 September and 21 December",
        ),
        new_field("period"),
    ],
)
def season_or_quarter(
    context: RunContext,
    rows: Table,
    field: str,
    period: str,
    with_year: bool,
    first_month: int,
    hemisphere: str,
    season_starts: str,
    new_field: str,
) -> Table:
    """Write the quarter, half-year or season of a date, to group rows by it.

    - A business year has the number of the calendar year in which it starts: if it
      starts in April, February 2026 is in 2025-Q4.
    - A season over the turn of the year has two numbers: 2025/26 winter.
    - The equinoxes and solstices are always taken on the same dates, but can be a day
      or two off in a certain year.

    Texts with the year sort in the right order for quarters and half-years.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    # Years before the first one have no usual number.
    date = sql.SQL(
        "(CASE WHEN isfinite({v}) AND {v} >= '0001-01-01' THEN ({v})::timestamp END)"
    ).format(v=t.date(field))
    if period == "season":
        # Days as 101 to 1231; the winter at the end of a year is the fifth season.
        limits = (301, 601, 901, 1201)
        if season_starts == _FIXED_DAYS:
            limits = (321, 621, 923, 1221)
        day = sql.SQL("extract(month FROM {d}) * 100 + extract(day FROM {d})").format(
            d=date
        )
        place = sql.SQL("width_bucket({}, {})").format(
            day, t.values([float(v) for v in limits], "numeric[]")
        )
        shift = 2 if hemisphere == _SOUTH else 0
        names = [_SEASONS[(i + shift) % 4] for i in range(4)]
        value = sql.SQL("({})[{} %% 4 + 1]").format(t.values(names, "text[]"), place)
        if with_year:
            year = sql.SQL("extract(year FROM {})::integer").format(date)
            start = sql.SQL("({} - ({} = 0)::integer)").format(year, place)
            value = sql.SQL(
                "{y} || CASE WHEN {p} %% 4 = 0"
                " THEN '/' || lpad((({s} + 1) %% 100)::text, 2, '0') ELSE '' END"
                " || ' ' || {v}"
            ).format(y=_year_text(start), s=start, p=place, v=value)
        return t.store({name: value})
    months = sql.SQL(
        "(extract(year FROM {d})::integer * 12"
        " + extract(month FROM {d})::integer - {f})"
    ).format(d=date, f=sql.Literal(first_month))
    size = 3 if period == "quarter" else 6
    value = sql.SQL("{} || ({} %% 12 / {} + 1)::text").format(
        t.values("Q" if period == "quarter" else "H"), months, sql.Literal(size)
    )
    if with_year:
        year = sql.SQL("({} / 12)").format(months)
        value = sql.SQL("{} || '-' || {}").format(_year_text(year), value)
    return t.store({name: value})


def _year_text(year: sql.Composable) -> sql.Composable:
    """Return a year with at least four digits."""
    return sql.SQL("lpad({y}::text, greatest(4, length({y}::text)), '0')").format(
        y=year
    )


# --- positions

_RAD = np.pi / 180
Numbers = np.ndarray


def _sin(degrees: Numbers) -> Numbers:
    return np.sin(degrees * _RAD)


def _cos(degrees: Numbers) -> Numbers:
    return np.cos(degrees * _RAD)


@dataclasses.dataclass(slots=True, frozen=True)
class Body:
    """Where the sun or the moon is among the stars.

    Attributes:
        longitude: Along the ecliptic, in degrees.
        latitude: From the ecliptic, in degrees.
        distance: From the centre of the Earth, in kilometres.
    """

    longitude: Numbers
    latitude: Numbers
    distance: Numbers


def centuries(days: Numbers) -> Numbers:
    """Return Julian centuries of dynamical time since 2000.

    Args:
        days: Julian days in universal time.
    """
    t = (days - 2451545) / 36525
    # The turning of the Earth slows down; about 69 seconds in our time.
    behind = np.where(np.abs(t) < 1, 65.0, -20 + 32 * (t + 1.8) ** 2)
    return t + behind / 86400 / 36525


def sun(t: Numbers) -> Body:
    """Return the apparent position of the sun, to about 0.01 degrees."""
    mean = 280.46646 + 36000.76983 * t + 0.0003032 * t**2
    m = 357.52911 + 35999.05029 * t - 0.0001537 * t**2
    e = 0.016708634 - 0.000042037 * t
    centre = (
        (1.914602 - 0.004817 * t - 0.000014 * t**2) * _sin(m)
        + (0.019993 - 0.000101 * t) * _sin(2 * m)
        + 0.000289 * _sin(3 * m)
    )
    radius = 1.000001018 * (1 - e * e) / (1 + e * _cos(m + centre))
    longitude = mean + centre - 0.00569 - 0.00478 * _sin(125.04 - 1934.136 * t)
    return Body(longitude % 360, np.zeros_like(t), radius * 149597870.7)


# Multiples of D, M, M' and F, and the terms for the longitude and the distance.
_LONGITUDE = np.array(
    [
        (0, 0, 1, 0, 6288774, -20905355),
        (2, 0, -1, 0, 1274027, -3699111),
        (2, 0, 0, 0, 658314, -2955968),
        (0, 0, 2, 0, 213618, -569925),
        (0, 1, 0, 0, -185116, 48888),
        (0, 0, 0, 2, -114332, -3149),
        (2, 0, -2, 0, 58793, 246158),
        (2, -1, -1, 0, 57066, -152138),
        (2, 0, 1, 0, 53322, -170733),
        (2, -1, 0, 0, 45758, -204586),
        (0, 1, -1, 0, -40923, -129620),
        (1, 0, 0, 0, -34720, 108743),
        (0, 1, 1, 0, -30383, 104755),
        (2, 0, 0, -2, 15327, 10321),
        (0, 0, 1, 2, -12528, 0),
        (0, 0, 1, -2, 10980, 79661),
        (4, 0, -1, 0, 10675, -34782),
        (0, 0, 3, 0, 10034, -23210),
        (4, 0, -2, 0, 8548, -21636),
        (2, 1, -1, 0, -7888, 24208),
        (2, 1, 0, 0, -6766, 30824),
        (1, 0, -1, 0, -5163, -8379),
        (1, 1, 0, 0, 4987, -16675),
        (2, -1, 1, 0, 4036, -12831),
        (2, 0, 2, 0, 3994, -10445),
        (4, 0, 0, 0, 3861, -11650),
        (2, 0, -3, 0, 3665, 14403),
    ],
    float,
)
_LATITUDE = np.array(
    [
        (0, 0, 0, 1, 5128122),
        (0, 0, 1, 1, 280602),
        (0, 0, 1, -1, 277693),
        (2, 0, 0, -1, 173237),
        (2, 0, -1, 1, 55413),
        (2, 0, -1, -1, 46271),
        (2, 0, 0, 1, 32573),
        (0, 0, 2, 1, 17198),
        (2, 0, 1, -1, 9266),
        (0, 0, 2, -1, 8822),
        (2, -1, 0, -1, 8216),
        (2, 0, -2, -1, 4324),
        (2, 0, 1, 1, 4200),
    ],
    float,
)


def moon(t: Numbers) -> Body:
    """Return the apparent position of the moon, to about 0.02 degrees."""
    mean = 218.3164477 + 481267.88123421 * t - 0.0015786 * t**2 + t**3 / 538841
    angles = np.stack(
        [
            297.8501921 + 445267.1114034 * t - 0.0018819 * t**2 + t**3 / 545868,
            357.5291092 + 35999.0502909 * t - 0.0001536 * t**2,
            134.9633964 + 477198.8675055 * t + 0.0087414 * t**2 + t**3 / 69699,
            93.2720950 + 483202.0175233 * t - 0.0036539 * t**2,
        ],
        axis=-1,
    )
    # The orbit of the Earth gets rounder, which changes the terms with M.
    round_ = 1 - 0.002516 * t - 0.0000074 * t**2

    def total(terms: np.ndarray, column: int, wave: Callable[[Numbers], Numbers]):
        weight = terms[:, column] * round_[..., None] ** np.abs(terms[:, 1])
        return (weight * wave(angles @ terms[:, :4].T)).sum(axis=-1)

    venus = 3958 * _sin(119.75 + 131.849 * t) + 1962 * _sin(mean - angles[..., 3])
    node = 125.04452 - 1934.136261 * t
    longitude = mean + (total(_LONGITUDE, 4, _sin) + venus) / 1e6
    latitude = total(_LATITUDE, 4, _sin) - 2235 * _sin(mean)
    distance = 385000.56 + total(_LONGITUDE, 5, _cos) / 1000
    return Body((longitude - 0.00478 * _sin(node)) % 360, latitude / 1e6, distance)


def horizontal(
    body: Body, days: Numbers, longitude: Numbers, latitude: Numbers
) -> tuple[Numbers, Numbers]:
    """Return the azimuth and height above the horizon, seen from a place.

    Args:
        body: The sun or the moon.
        days: Julian days in universal time.
        longitude: Of the place, positive to the east.
        latitude: Of the place.

    Returns:
        The azimuth clockwise from north, and the height without refraction.
    """
    t = (days - 2451545) / 36525
    node = 125.04 - 1934.136 * t
    tilt = 23.4392911 - 0.0130042 * t + 0.00256 * _cos(node)
    lon, lat = body.longitude, body.latitude
    right = np.arctan2(
        _sin(lon) * _cos(tilt) - _sin(lat) / _cos(lat) * _sin(tilt), _cos(lon)
    )
    height = _sin(lat) * _cos(tilt) + _cos(lat) * _sin(tilt) * _sin(lon)
    declination = np.arcsin(np.clip(height, -1, 1)) / _RAD
    sidereal = (
        280.46061837
        + 360.98564736629 * (days - 2451545)
        + 0.000387933 * t**2
        - 0.00478 * _sin(node) * _cos(tilt)
    )
    hour = sidereal + longitude - right / _RAD
    # As vectors in kilometres, so that the size of the Earth counts for the moon.
    flat = np.arctan(0.99664719 * np.tan(latitude * _RAD))
    down = 0.99664719 * np.sin(flat) * _sin(latitude) + np.cos(flat) * _cos(latitude)
    north_shift = 6378.14 * (
        np.cos(flat) * _sin(latitude) - 0.99664719 * np.sin(flat) * _cos(latitude)
    )
    up = _sin(latitude) * _sin(declination)
    up = up + _cos(latitude) * _cos(declination) * _cos(hour)
    north = _cos(latitude) * _sin(declination)
    north = north - _sin(latitude) * _cos(declination) * _cos(hour)
    east = -_cos(declination) * _sin(hour)
    up = up * body.distance - 6378.14 * down
    north = north * body.distance + north_shift
    east = east * body.distance
    return (
        np.arctan2(east, north) / _RAD % 360,
        np.arctan2(up, np.hypot(east, north)) / _RAD,
    )


def refraction(height: Numbers) -> Numbers:
    """Return by how much the air lifts a body, in degrees (Saemundsson)."""
    safe = np.maximum(height, -1.0)
    lifted = 1.02 / np.tan((safe + 10.3 / (safe + 5.11)) * _RAD) / 60
    return np.where(height > -1, np.maximum(lifted, 0), 0.0)


def lit_part(days: Numbers) -> Numbers:
    """Return the part of the moon's disc that is lit, from 0 to 1."""
    t = centuries(days)
    s, m = sun(t), moon(t)
    apart = np.arccos(
        np.clip(_cos(m.latitude) * _cos(m.longitude - s.longitude), -1, 1)
    )
    phase = np.arctan2(
        s.distance * np.sin(apart), m.distance - s.distance * np.cos(apart)
    )
    return (1 + np.cos(phase)) / 2


# --- tools

LAYER = Port("layer", "vector", help="Places; the middle of lines and polygons is used")
_DATE_FIELD = Param(
    "date_field",
    "field",
    None,
    help="Field with the date and time of each feature; if empty, the time below is"
    " used for all",
)
_TIME = Param(
    "date_and_time",
    "text",
    "",
    help="Such as 2026-06-21 12:30; only used without a field",
)
_ZONE = Param(
    "time_zone",
    "text",
    "UTC",
    help="Zone of the times, such as Europe/Zagreb; daylight saving time is known. Not"
    " used if the field stores a time zone",
)
_REFRACTION = Param(
    "refraction",
    "boolean",
    True,
    help="Count that the air lifts the sun and moon near the horizon, by up to half a"
    " degree",
)
_EPOCH = 2440587.5


def zone_of(t: Rows, name: str) -> sql.Composable:
    """Return a time zone for the query."""
    found = t.query(
        sql.SQL(
            "SELECT name FROM pg_timezone_names WHERE lower(name) = lower({})"
        ).format(t.values(name.strip()))
    )
    if not found:
        raise ToolError(f'Unknown time zone "{name}"; use names like Europe/Zagreb')
    return t.values(found[0][0])


def _moment(
    t: Rows, date_field: str | None, date_and_time: str, time_zone: str
) -> sql.Composable:
    """Return the time of a feature in seconds since 1970."""
    zone = zone_of(t, time_zone)
    if date_field is not None:
        value = t.date(date_field)
        column = t.column(date_field)
        if column.kind == "date":
            t.context.log("The dates have no time, so midnight is used", "warning")
        if "with time zone" not in column.type:
            value = sql.SQL("(({})::timestamp AT TIME ZONE {})").format(value, zone)
    else:
        if not date_and_time.strip():
            raise ToolError("Choose a field with dates, or enter a date and time")
        try:
            time = datetime.datetime.fromisoformat(date_and_time.strip())
        except ValueError:
            raise ToolError(
                f'"{date_and_time}" is not a date and time; write it like'
                " 2026-06-21 12:30"
            ) from None
        if time.tzinfo is not None:
            raise ToolError("Enter the time zone in its own setting")
        value = sql.SQL("({} AT TIME ZONE {})").format(
            t.values(time.isoformat(), "timestamp"), zone
        )
    return sql.SQL(
        "(CASE WHEN isfinite({v}) THEN extract(epoch FROM {v}) END)::double precision"
    ).format(v=value)


def _positions(
    context: RunContext,
    layer: Vector,
    settings: tuple[str | None, str, str],
    body: Callable[[Numbers], Body],
    word: str,
    lifted: bool,
) -> Table:
    """Store the layer with the azimuth and height of the sun or the moon."""
    t = Rows(context, layer)
    moment = _moment(t, *settings)
    place = transformed(sql.SQL("ST_Centroid(t.geom)"), layer.srid, 4326)
    found = t.query(
        sql.SQL(
            "SELECT s.fid, s.e, ST_X(s.p), ST_Y(s.p) FROM"
            " (SELECT t.fid, {} AS e, {} AS p FROM {} AS t) AS s"
            " WHERE s.e IS NOT NULL AND NOT ST_IsEmpty(s.p)"
            " AND abs(ST_X(s.p)) <= 360 AND abs(ST_Y(s.p)) <= 90"
        ).format(moment, place, t.source)
    )
    (total,) = t.counts(sql.SQL("true"))
    if missing := total - len(found):
        context.log(
            f"{missing} features without a time or a place were left empty", "warning"
        )

    def rows() -> Iterator[tuple[float | int, ...]]:
        for start in range(0, len(found), 50_000):
            context.check_cancelled()
            context.progress(0.8 * start / len(found))
            part = np.array(found[start : start + 50_000], float)
            days = part[:, 1] / 86400 + _EPOCH
            azimuth, height = horizontal(
                body(centuries(days)), days, part[:, 2], part[:, 3]
            )
            if lifted:
                height = height + refraction(height)
            values = [azimuth.round(4) % 360, height.round(4)]
            if word == "moon":
                values.append(lit_part(days).round(4))
            columns = [v.tolist() for v in values]
            for fid, *row in zip(found[start : start + 50_000], *columns, strict=True):
                yield fid[0], *row

    names = [f"{word}_azimuth", f"{word}_height"]
    if word == "moon":
        names.append("moon_lit")
    table, _ = stage(t.ws, ["bigint", *["double precision"] * len(names)], rows())
    changes = {}
    used = {"fid", "geom", *t.names}
    for number, wanted in enumerate(names, 1):
        name = unique_name(wanted, used)
        used.add(name)
        changes[name] = sql.Identifier("s", f"c{number}")
    return t.store(
        changes, joins=sql.SQL(" LEFT JOIN {} AS s ON s.c0 = t.fid").format(table)
    )


@tools.tool(
    "sun_position",
    "Sun position",
    inputs=[LAYER],
    outputs=[Port("result", "vector", follows="layer")],
    params=[_DATE_FIELD, _TIME, _ZONE, _REFRACTION],
)
def sun_position(
    context: RunContext,
    layer: Vector,
    date_field: str | None,
    date_and_time: str,
    time_zone: str,
    refraction: bool,
) -> Table:
    """Calculate where the sun is in the sky, for the time and place of each feature.

    - "sun_azimuth" is the direction in degrees, clockwise from north: 90 is east.
    - "sun_height" is the angle above the horizon in degrees; it is negative at night.
      At sunrise and sunset it is about -0.3.

    Use it for shadows in photos, or as settings for a hillshade. The results are good
    to about 0.02 degrees from 1900 to 2100, and less so in other centuries. Hills on
    the horizon are not known.
    """
    settings = (date_field, date_and_time, time_zone)
    return _positions(context, layer, settings, sun, "sun", refraction)


@tools.tool(
    "moon_position",
    "Moon position",
    inputs=[LAYER],
    outputs=[Port("result", "vector", follows="layer")],
    params=[_DATE_FIELD, _TIME, _ZONE, _REFRACTION],
)
def moon_position(
    context: RunContext,
    layer: Vector,
    date_field: str | None,
    date_and_time: str,
    time_zone: str,
    refraction: bool,
) -> Table:
    """Calculate where the moon is in the sky, and how much of it is lit.

    - "moon_azimuth" is the direction in degrees, clockwise from north: 90 is east.
    - "moon_height" is the angle above the horizon in degrees; it is negative if the
      moon has set.
    - "moon_lit" is the part of the disc that is lit: 0 at new moon, 1 at full moon.

    Use it to choose or check the light of observations at night. The results are good
    to about 0.05 degrees from 1900 to 2100, and less so in other centuries.
    """
    settings = (date_field, date_and_time, time_zone)
    return _positions(context, layer, settings, moon, "moon", refraction)
