"""Position of the sun, and how strong it shines through clear air.

The position follows the formulas of Meeus (Astronomical Algorithms, 1998) in the short
form that the solar calculator of NOAA uses. It is right to about 0.02 degrees between
1900 and 2100. The bending of light in the air is not included; it lifts the sun by half
a degree at the horizon, and by less than 0.1 degrees when it is 10 degrees high.
"""

from __future__ import annotations

import dataclasses
import datetime
import math

import numpy as np

from mapviewer.errors import ToolError
from mapviewer.library._raster_math import Cells

SOLAR_CONSTANT = 1361.0
"""Power of the sun above the air at its mean distance, in watts per square metre."""


@dataclasses.dataclass(slots=True, frozen=True)
class Sun:
    """The sun at a time, for the whole earth.

    Attributes:
        declination: Latitude above which it stands, in radians.
        offset: Minutes that sundials are ahead of clocks (equation of time).
        distance: From the earth, 1 on average.
    """

    declination: float
    offset: float
    distance: float


def sun_at(time: datetime.datetime) -> Sun:
    """Return where the sun is.

    Args:
        time: In UTC.
    """
    start = datetime.datetime(2000, 1, 1, 12, tzinfo=datetime.UTC)
    t = (time - start).total_seconds() / 86_400 / 36_525
    mean = math.radians((280.46646 + t * (36_000.76983 + t * 0.0003032)) % 360)
    anomaly = math.radians((357.52911 + t * (35_999.05029 - t * 0.0001537)) % 360)
    round_ = 0.016708634 - t * (0.000042037 + t * 0.0000001267)
    centre = math.radians(
        math.sin(anomaly) * (1.914602 - t * (0.004817 + t * 0.000014))
        + math.sin(2 * anomaly) * (0.019993 - t * 0.000101)
        + math.sin(3 * anomaly) * 0.000289
    )
    node = math.radians(125.04 - 1934.136 * t)
    longitude = mean + centre - math.radians(0.00569 + 0.00478 * math.sin(node))
    seconds = 21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))
    tilt = math.radians(23 + (26 + seconds / 60) / 60 + 0.00256 * math.cos(node))
    y = math.tan(tilt / 2) ** 2
    offset = (
        y * math.sin(2 * mean)
        - 2 * round_ * math.sin(anomaly)
        + 4 * round_ * y * math.sin(anomaly) * math.cos(2 * mean)
        - y * y * math.sin(4 * mean) / 2
        - 1.25 * round_ * round_ * math.sin(2 * anomaly)
    )
    return Sun(
        math.asin(math.sin(tilt) * math.sin(longitude)),
        4 * math.degrees(offset),
        1.000001018 * (1 - round_ * round_) / (1 + round_ * math.cos(anomaly + centre)),
    )


def altitude_and_azimuth(
    sun: Sun, hour_angle: float, latitude: float
) -> tuple[float, float]:
    """Return how high the sun is, and its direction clockwise from north.

    Args:
        sun: The sun.
        hour_angle: How far the earth has turned since noon, in radians.
        latitude: In radians.
    """
    up = math.sin(latitude) * math.sin(sun.declination) + math.cos(latitude) * math.cos(
        sun.declination
    ) * math.cos(hour_angle)
    east = -math.cos(sun.declination) * math.sin(hour_angle)
    north = math.cos(latitude) * math.sin(sun.declination) - math.sin(
        latitude
    ) * math.cos(sun.declination) * math.cos(hour_angle)
    return math.asin(max(-1.0, min(1.0, up))), math.atan2(east, north) % math.tau


def position(
    time: datetime.datetime, longitude: float, latitude: float
) -> tuple[float, float]:
    """Return altitude and azimuth of the sun in radians.

    Args:
        time: In UTC.
        longitude: In degrees.
        latitude: In degrees.
    """
    sun = sun_at(time)
    minutes = time.hour * 60 + time.minute + time.second / 60 + sun.offset
    turned = (minutes + 4 * longitude) / 4 - 180
    return altitude_and_azimuth(sun, math.radians(turned), math.radians(latitude))


@dataclasses.dataclass(slots=True, frozen=True)
class Moment:
    """A part of a day, with the sun in the middle of it.

    Attributes:
        hours: How long the part is.
        altitude: Of the sun, in radians.
        azimuth: Its direction clockwise from north, in radians.
        power: Of the sun above the air, in watts per square metre.
    """

    hours: float
    altitude: float
    azimuth: float
    power: float


def daylight(
    date: datetime.date, longitude: float, latitude: float, minutes: float
) -> list[Moment]:
    """Divide the time between sunrise and sunset into equal parts.

    Args:
        date: The day.
        longitude: In degrees.
        latitude: In degrees.
        minutes: Longest part.

    Returns:
        The parts; none if the sun does not rise.
    """
    noon = datetime.datetime(date.year, date.month, date.day, 12, tzinfo=datetime.UTC)
    sun = sun_at(noon - datetime.timedelta(minutes=4 * longitude))
    phi = math.radians(max(-89.9999, min(89.9999, latitude)))
    half = math.acos(max(-1.0, min(1.0, -math.tan(phi) * math.tan(sun.declination))))
    hours = math.degrees(half) * 2 / 15
    count = math.ceil(hours * 60 / minutes - 1e-9)
    found = []
    for number in range(count):
        turned = half * (2 * (number + 0.5) / count - 1)
        altitude, azimuth = altitude_and_azimuth(sun, turned, phi)
        if altitude > 0:
            power = SOLAR_CONSTANT / sun.distance**2
            found.append(Moment(hours / count, altitude, azimuth, power))
    return found


def air_mass(altitude: float) -> float:
    """Return how much air the light goes through, 1 if the sun is overhead.

    After Kasten and Young (1989).

    Args:
        altitude: Of the sun, in radians and not below 0.
    """
    degrees = math.degrees(altitude)
    return 1 / (math.sin(altitude) + 0.50572 * (degrees + 6.07995) ** -1.6364)


def clear_sky(moment: Moment, transmittance: float) -> tuple[float, float]:
    """Return the power of direct and of scattered light on a clear day.

    Args:
        moment: The sun.
        transmittance: Share of the light that comes through if the sun is overhead.

    Returns:
        Direct light on a surface that faces the sun, and light from the whole sky on
        level ground (Liu and Jordan, 1960), both in watts per square metre.
    """
    share = transmittance ** air_mass(moment.altitude)
    scattered = max(0.0, 0.271 - 0.294 * share) * math.sin(moment.altitude)
    return moment.power * share, moment.power * scattered


def read_date(text: str) -> datetime.date:
    """Read a date.

    Raises:
        ToolError: If it is none, or too far away for the formulas.
    """
    try:
        date = datetime.datetime.strptime(text.strip(), "%Y-%m-%d").date()
    except ValueError:
        raise ToolError(
            f'"{text.strip()}" is not a date; write for example 2026-06-21'
        ) from None
    if not 1900 <= date.year <= 2100:
        raise ToolError("The date must be between 1900 and 2100")
    return date


def read_time(text: str) -> datetime.time:
    """Read a time such as 14:30.

    Raises:
        ToolError: If it is none.
    """
    for layout in ("%H:%M", "%H:%M:%S"):
        try:
            return datetime.datetime.strptime(text.strip(), layout).time()
        except ValueError:
            continue
    raise ToolError(f'"{text.strip()}" is not a time; write for example 14:30')


def facing(p: Cells, q: Cells, altitude: float, azimuth: float) -> Cells:
    """Return the cosine of the angle between the sun and the ground, at least 0.

    Args:
        p: Rise of the ground to the east.
        q: Rise to the north.
        altitude: Of the sun, in radians.
        azimuth: Its direction in the raster, in radians.
    """
    level = math.cos(altitude)
    towards = math.sin(azimuth) * level * p + math.cos(azimuth) * level * q
    return np.maximum((math.sin(altitude) - towards) / np.sqrt(1 + p * p + q * q), 0)
