"""Horizon, sky and sun, checked against known positions, formulas and slow versions."""

from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, bands, cells, dtype_of, file_context, log, same
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _sun, _terrain, terrain_light
from scipy import integrate, ndimage

library.load()

DAY = {"date": "2026-03-20"}
EQUATOR: dict[str, Any] = {"srid": 32631, "corner": (500_000, 100)}
"""A raster at 3 degrees east on the equator, where maps point to true north."""


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def rough(rows: int = 15, columns: int = 18) -> np.ndarray:
    """Return hills with empty cells at the edge and inside."""
    rng = np.random.default_rng(2)
    values = ndimage.gaussian_filter(rng.random((rows, columns)), 2) * 900
    values[0, :3] = values[6:8, 5:7] = NAN
    return values


TOOLS: list[tuple[str, dict[str, Any]]] = [
    ("horizon_angle", {"direction": 100}),
    ("sky_view_factor", {}),
    ("terrain_openness", {}),
    ("cast_shadows", {**DAY, "time": "06:00"}),
    ("hours_of_sunlight", DAY),
    ("solar_radiation", DAY),
]
ALL = pytest.mark.parametrize(("id_", "settings"), TOOLS)


# --- rules for all of them


@ALL
def test_blocks_do_not_show(
    make: Maker,
    run: RunContext,
    monkeypatch: pytest.MonkeyPatch,
    id_: str,
    settings: dict[str, Any],
) -> None:
    raster = make(rough(), "float64")
    whole = bands(tools[id_](raster, **settings, context=run))
    write = terrain_light.write

    def in_blocks(*args: Any, **options: Any) -> Any:
        options["size"] = 7
        return write(*args, **options)

    monkeypatch.setattr(terrain_light, "write", in_blocks)
    parts = bands(tools[id_](raster, **settings, context=run))
    np.testing.assert_allclose(parts, whole, atol=1e-6)
    np.testing.assert_array_equal(np.isnan(whole[0]), np.isnan(rough()))


@ALL
def test_small_and_empty_rasters(
    make: Maker, run: RunContext, id_: str, settings: dict[str, Any]
) -> None:
    for shape in ((1, 1), (1, 5), (5, 1)):
        result = cells(tools[id_](make(np.full(shape, 9.0)), **settings, context=run))
        assert result.shape == shape
        assert np.isfinite(result).all()
        assert (result == result[0, 0]).all()  # nothing is higher
    empty = cells(tools[id_](make(np.full((2, 3), NAN)), **settings, context=run))
    assert np.isnan(empty).all()


@ALL
def test_heights_in_feet(
    make: Maker, run: RunContext, id_: str, settings: dict[str, Any]
) -> None:
    metres = tools[id_](make(rough(), "float64"), **settings, context=run)
    feet = tools[id_](
        make(rough() / 0.3048, "float64"),
        height_factor=0.3048,
        **settings,
        context=run,
    )
    same(feet, cells(metres), atol=1e-6)


@ALL
def test_too_much_work(
    make: Maker,
    run: RunContext,
    monkeypatch: pytest.MonkeyPatch,
    id_: str,
    settings: dict[str, Any],
) -> None:
    monkeypatch.setattr(_terrain, "MOST_WORK", 300)
    with pytest.raises(ToolError, match="too long"):
        tools[id_](make(rough()), **settings, context=run)


# --- horizon


def slow_horizon(
    values: np.ndarray, degrees: float, distance: float, lowest: bool = False
) -> np.ndarray:
    """Walk from each cell and read heights between the cells, one after the other."""
    east, north = math.sin(math.radians(degrees)), math.cos(math.radians(degrees))
    step = 1 / max(abs(east), abs(north))
    result = np.full(values.shape, NAN)
    for row, column in np.ndindex(values.shape):
        angles = []
        number = 1
        while number * step * 10 <= max(distance, step * 10) + 1e-6:
            r = row - number * step * north
            c = column + number * step * east
            # Cells that the point is between; empty and missing ones do not count.
            corners = {
                (round(r + dr, 6) // 1, round(c + dc, 6) // 1)
                for dr in (0, 1 if abs(r - round(r)) > 1e-6 else 0)
                for dc in (0, 1 if abs(c - round(c)) > 1e-6 else 0)
            }
            weights, heights = [], []
            for cr, cc in corners:
                if 0 <= cr < values.shape[0] and 0 <= cc < values.shape[1]:
                    height = values[int(cr), int(cc)]
                    if not np.isnan(height):
                        weights.append((1 - abs(r - cr)) * (1 - abs(c - cc)))
                        heights.append(height)
            if heights and sum(weights) > 1e-9:
                height = np.average(heights, weights=weights)
                angles.append(
                    math.degrees(
                        math.atan((height - values[row, column]) / (number * step * 10))
                    )
                )
            number += 1
        if angles and not np.isnan(values[row, column]):
            result[row, column] = min(angles) if lowest else max(angles)
    return result


@pytest.mark.parametrize("degrees", [0, 45, 90, 100, 180, 211.5, 270, 340, 360])
def test_horizon_like_a_slow_version(
    make: Maker, run: RunContext, degrees: float
) -> None:
    values = rough()
    result = tools.horizon_angle(
        make(values, "float64"), direction=degrees, maximum_distance=70, context=run
    )
    expected = np.maximum(np.nan_to_num(slow_horizon(values, degrees, 70)), 0)
    expected[np.isnan(values)] = NAN
    same(result, expected, atol=1e-4)


def test_horizon_of_a_wall(make: Maker, run: RunContext) -> None:
    """A wall of 20 m, seen from 10 to 50 m away."""
    values = np.zeros((3, 8))
    values[:, 6] = 20
    raster = make(values)
    angles = [math.degrees(math.atan(20 / (10 * n))) for n in (6, 5, 4, 3, 2, 1)]
    result = cells(tools.horizon_angle(raster, direction=90, context=run))
    np.testing.assert_allclose(result[1], [*angles, 0, 0], rtol=1e-6)
    near = tools.horizon_angle(raster, direction=90, maximum_distance=25, context=run)
    np.testing.assert_allclose(cells(near)[1], [0, 0, 0, 0, *angles[4:], 0, 0])
    # One cell at least, however short the distance.
    least = tools.horizon_angle(raster, direction=90, maximum_distance=0, context=run)
    assert cells(least)[1, 5] == pytest.approx(angles[-1])


def test_openness_like_a_slow_version(make: Maker, run: RunContext) -> None:
    values = rough(9, 10)
    raster = make(values, "float64")
    for kind, lowest, sign in (("above", False, -1), ("below", True, 1)):
        result = tools.terrain_openness(
            raster, kind=kind, directions=12, maximum_distance=50, context=run
        )
        angles = [slow_horizon(values, 30 * n, 50, lowest) for n in range(12)]
        expected = 90 + sign * np.array(
            [
                np.mean([a[place] for a in angles if not np.isnan(a[place])] or [0])
                for place in np.ndindex(values.shape)
            ]
        ).reshape(values.shape)
        same(result, np.where(np.isnan(values), NAN, expected), atol=1e-4)


def test_openness_and_sky_of_simple_shapes(make: Maker, run: RunContext) -> None:
    column = np.arange(21) - 10.0
    slope = np.tile(column * 5, (21, 1))
    ridge = np.tile(-np.abs(column) * 10, (21, 1))
    middle = (10, 10)

    def value(tool: str, values: np.ndarray, **settings: Any) -> float:
        return cells(tools[tool](make(values), context=run, **settings))[middle]

    settings: dict[str, Any] = {"directions": 4}
    assert value("terrain_openness", slope) == pytest.approx(90)
    assert value("terrain_openness", ridge, **settings) == pytest.approx(90 + 45 / 2)
    assert value("terrain_openness", ridge, kind="below", **settings) == pytest.approx(
        90 - 45 / 2
    )
    assert value("terrain_openness", -ridge, **settings) == pytest.approx(90 - 45 / 2)
    assert value("sky_view_factor", ridge) == 1
    # A valley of 45 degrees on two of four sides hides sin 45° there.
    assert value("sky_view_factor", -ridge, **settings) == pytest.approx(
        1 - math.sin(math.pi / 4) / 2
    )


def test_sky_in_a_round_pit(make: Maker, run: RunContext) -> None:
    """The same angle in all directions: 1 minus its sine."""
    row, column = np.indices((31, 31)) - 15.0
    values = np.hypot(row, column) * 10 * math.tan(math.radians(30))
    result = tools.sky_view_factor(make(values), directions=8, context=run)
    assert cells(result)[15, 15] == pytest.approx(0.5, abs=0.002)
    # Two walls that only 8 directions of 45 degrees can see: none with 4.
    values = np.zeros((9, 9))
    values[0, 0] = 100
    four = tools.sky_view_factor(make(values), directions=4, context=run)
    assert cells(four)[4, 4] == 1
    eight = tools.sky_view_factor(make(values), directions=8, context=run)
    assert cells(eight)[4, 4] < 1


# --- the sun


def test_position_of_the_sun_in_a_published_example() -> None:
    """The example of the Solar Position Algorithm of NREL (Reda and Andreas, 2004).

    Golden, Colorado, on 17 October 2003 at 12:30:30, 7 hours behind UTC. The altitude
    without the bending of light is 39.872 degrees, the azimuth 194.340.
    """
    time = datetime.datetime(2003, 10, 17, 19, 30, 30, tzinfo=datetime.UTC)
    altitude, azimuth = _sun.position(time, -105.1786, 39.742476)
    assert math.degrees(altitude) == pytest.approx(39.872, abs=0.01)
    assert math.degrees(azimuth) == pytest.approx(194.340, abs=0.01)


@pytest.mark.parametrize(
    ("time", "declination"),
    [
        ((2024, 3, 20, 3, 6), 0),
        ((2024, 6, 20, 20, 51), 23.44),
        ((2024, 9, 22, 12, 44), 0),
        ((2024, 12, 21, 9, 21), -23.44),
        ((2000, 3, 20, 7, 35), 0),
    ],
)
def test_equinoxes_and_solstices(
    time: tuple[int, int, int, int, int], declination: float
) -> None:
    sun = _sun.sun_at(datetime.datetime(*time, tzinfo=datetime.UTC))
    assert math.degrees(sun.declination) == pytest.approx(declination, abs=0.01)


def test_sundials_and_distance() -> None:
    """Sundials are 14 minutes late in February and 16 early in November."""

    def at(month: int, day: int) -> _sun.Sun:
        return _sun.sun_at(datetime.datetime(2024, month, day, 12, tzinfo=datetime.UTC))

    assert at(2, 11).offset == pytest.approx(-14.2, abs=0.1)
    assert at(11, 3).offset == pytest.approx(16.4, abs=0.1)
    assert at(1, 3).distance == pytest.approx(0.9833, abs=1e-4)
    assert at(7, 5).distance == pytest.approx(1.0167, abs=1e-4)


def test_length_of_the_day() -> None:
    def hours(date: str, latitude: float, step: float = 60) -> float:
        day = _sun.daylight(_sun.read_date(date), 15, latitude, step)
        return sum(moment.hours for moment in day)

    assert hours("2026-03-20", 0) == pytest.approx(12, abs=0.01)
    assert hours("2026-03-20", 46) == pytest.approx(12, abs=0.05)
    # cos of half the day is -tan(45°) tan(23.44°).
    longest = 2 * math.degrees(math.acos(-math.tan(math.radians(23.436)))) / 15
    assert hours("2026-06-21", 45) == pytest.approx(longest, abs=0.01)
    assert hours("2026-06-21", 45, 7) == pytest.approx(longest, abs=0.01)
    assert hours("2026-06-21", 80) == 24
    assert hours("2026-06-21", 90) == pytest.approx(24)
    assert hours("2026-12-21", 80) == 0
    morning, *_, evening = _sun.daylight(datetime.date(2026, 6, 21), 15, 45, 60)
    assert math.degrees(morning.azimuth) < 90 < 270 < math.degrees(evening.azimuth)
    assert math.degrees(morning.azimuth + evening.azimuth) == pytest.approx(360)


@pytest.mark.parametrize("text", ["", "21.6.2026", "2026-02-30", "x", "1800-01-01"])
def test_wrong_dates(make: Maker, run: RunContext, text: str) -> None:
    for tool in ("cast_shadows", "hours_of_sunlight", "solar_radiation"):
        with pytest.raises(ToolError, match=r"not a date|between 1900 and 2100"):
            tools[tool](make([[1]]), date=text, context=run)


# --- shadows


def test_shadow_of_a_tower(make: Maker, run: RunContext) -> None:
    """At the equator at an equinox, the sun goes from east to west overhead."""
    values = np.zeros((5, 21))
    values[2, 10] = 30
    raster = make(values, **EQUATOR)

    def shadow(time: str, offset: float = 0) -> list[int]:
        result = tools.cast_shadows(
            raster, **DAY, time=time, utc_offset=offset, context=run
        )
        assert dtype_of(result) == "uint8"
        found = cells(result)
        assert found[[0, 1, 3, 4]].sum() == 0
        return np.flatnonzero(found[2]).tolist()

    # Noon is at 11:55 there. Four hours earlier, the sun is 30 degrees high in the
    # east; the shadow is 30 m / tan(30°) = 52 m long.
    assert shadow("07:55") == [5, 6, 7, 8, 9]
    assert shadow("08:25") == [7, 8, 9]  # 37.5 degrees, 39 m
    assert shadow("15:55") == [11, 12, 13, 14, 15]
    assert shadow("17:55", 2) == [11, 12, 13, 14, 15]
    assert shadow("11:55") == []
    for time, offset in (("22:00", 0), ("12:00", 12)):
        with pytest.raises(ToolError, match="below the horizon"):
            shadow(time, offset)
    with pytest.raises(ToolError, match="is not a time"):
        shadow("noon")
    # A mountain further away than the distance is not seen.
    short = tools.cast_shadows(
        raster, **DAY, time="07:55", maximum_distance=35, context=run
    )
    assert np.flatnonzero(cells(short)[2]).tolist() == [7, 8, 9]


def test_slopes_in_their_own_shadow(make: Maker, run: RunContext) -> None:
    """45 degrees up to the east; the sun is in the east, 30 and 60 degrees high."""
    raster = make(np.tile(np.arange(9) * 10.0, (3, 1)), **EQUATOR)
    for time, expected in (("07:55", 1), ("09:55", 0)):
        result = cells(tools.cast_shadows(raster, **DAY, time=time, context=run))
        assert (result[:, :-1] == expected).all()


def test_true_north_is_not_up_on_every_map(make: Maker, run: RunContext) -> None:
    """At the edge of a zone, 60 degrees north, north is 2.6 degrees off."""
    raster = make([[0, 0], [0, 0]], corner=(667_000, 6_655_000))
    with _terrain.open_heights(run, raster, 1) as heights:
        place = terrain_light.Place.of(heights.grid)
    assert (place.longitude, place.latitude) == pytest.approx((18, 60), abs=0.01)
    # The usual approximation: difference to the middle meridian times sin(latitude).
    # East of it, true north is to the left of the grid.
    expected = -(place.longitude - 15) * math.sin(math.radians(60))
    assert math.degrees(place.north) == pytest.approx(expected, abs=0.02)


def test_hours_behind_a_wall(make: Maker, run: RunContext) -> None:
    """A wall as high as it is away hides the sun up to 45 degrees: 3 hours."""
    values = np.zeros((201, 5))
    values[:, 4] = 40
    raster = make(values, srid=32631, corner=(500_000, 1000))
    result = cells(tools.hours_of_sunlight(raster, **DAY, minutes=5, context=run))
    assert result[100, 0] == pytest.approx(12 - 3, abs=0.1)
    assert result[100, 4] == pytest.approx(12, abs=0.02)
    rough_steps = cells(
        tools.hours_of_sunlight(raster, **DAY, minutes=240, context=run)
    )
    # The day is a little longer than 12 hours, so there are four parts.
    assert rough_steps[100, 0] == pytest.approx(9, abs=0.01)


def test_polar_night(make: Maker, run: RunContext) -> None:
    raster = make([[1, NAN]], srid=32633, corner=(500_000, 8_900_000))
    for tool in ("hours_of_sunlight", "solar_radiation"):
        result = tools[tool](raster, date="2026-12-21", context=run)
        same(result, [[0, NAN]])


# --- energy


def by_hour_angle(function: Any) -> float:
    """Integrate a function of the altitude over a day at the equator, in kWh."""
    return integrate.quad(lambda turned: function(math.cos(turned)), -1.57, 1.57)[0] * (
        12 / math.pi / 1000
    )


def light(sine: float) -> float:
    """Return the share of light that comes through the air, written out again."""
    degrees = math.degrees(math.asin(sine))
    return 0.6 ** (1 / (sine + 0.50572 / (degrees + 6.07995) ** 1.6364))


def test_energy_on_level_ground(make: Maker, run: RunContext) -> None:
    raster = make(np.zeros((3, 3)), **EQUATOR)
    power = 1361 / 0.99597**2  # the distance of the sun on 20 March
    direct = by_hour_angle(lambda s: power * light(s) * s)
    diffuse = by_hour_angle(lambda s: power * (0.271 - 0.294 * light(s)) * s)
    settings: dict[str, Any] = {**DAY, "minutes": 5, "context": run}
    for component, expected in (
        ("direct", direct),
        ("diffuse", diffuse),
        ("total", direct + diffuse),
    ):
        result = tools.solar_radiation(raster, component=component, **settings)
        assert cells(result)[1, 1] == pytest.approx(expected, rel=2e-3)
    haze = tools.solar_radiation(
        raster, component="direct", transmittance=0.4, **settings
    )
    assert cells(haze)[1, 1] < direct * 0.75


def test_energy_on_slopes(make: Maker, run: RunContext) -> None:
    """A slope of 30 degrees to the north, with the sun overhead at the equator."""
    rows = np.indices((41, 5))[0]
    raster = make(rows * 10 * math.tan(math.radians(30)), "float64", **EQUATOR)
    level = make(np.zeros((41, 5)), **EQUATOR)
    settings: dict[str, Any] = {**DAY, "component": "direct", "context": run}
    slope = cells(tools.solar_radiation(raster, **settings))[20, 2]
    flat = cells(tools.solar_radiation(level, **settings))[20, 2]
    # The path of the sun is a half circle, so all angles change by the same factor.
    assert slope / flat == pytest.approx(math.cos(math.radians(30)), rel=0.005)


def test_slopes_that_face_south_get_more(make: Maker, run: RunContext) -> None:
    rows = np.indices((21, 21))[0]
    winter: dict[str, Any] = {"date": "2026-12-21", "context": run}
    south, north = (
        cells(tools.solar_radiation(make(sign * rows * 3.0), **winter))[10, 10]
        for sign in (-1, 1)
    )
    level = cells(tools.solar_radiation(make(rows * 0.0), **winter))[10, 10]
    assert south > level > north


def test_shadows_take_energy(make: Maker, run: RunContext) -> None:
    values = np.zeros((41, 5))
    values[:, 4] = 40
    raster = make(values, srid=32631, corner=(500_000, 200))
    settings: dict[str, Any] = {**DAY, "minutes": 5, "context": run}
    direct = cells(tools.solar_radiation(raster, component="direct", **settings))
    # The sun is hidden up to 45 degrees in the morning.
    power = 1361 / 0.99597**2
    parts = [
        integrate.quad(lambda a: light(math.cos(a)) * math.cos(a), *limits)[0]
        for limits in ((-math.pi / 4, 0), (0, 1.57))
    ]
    expected = sum(parts) * power * 12 / math.pi / 1000
    assert direct[20, 0] == pytest.approx(expected, rel=0.01)
    diffuse = cells(tools.solar_radiation(raster, component="diffuse", **settings))
    sky = cells(tools.sky_view_factor(raster, directions=36, context=run))
    assert diffuse[20, 0] / sky[20, 0] == pytest.approx(
        diffuse[20, 4] / sky[20, 4], rel=1e-6
    )
    near = tools.solar_radiation(
        raster, component="direct", maximum_distance=20, **settings
    )
    assert cells(near)[20, 0] > direct[20, 0]


def test_energy_of_a_longer_time(make: Maker, run: RunContext) -> None:
    raster = make([[0.0]])

    def energy(first: str, last: str = "", **settings: Any) -> float:
        result = tools.solar_radiation(
            raster, date=first, end_date=last, context=run, **settings
        )
        return cells(result)[0, 0]

    days = [energy(f"2026-04-{day:02}") for day in range(1, 11)]
    assert energy("2026-04-01", "2026-04-10", days=1) == pytest.approx(sum(days))
    # The middle of 5 days stands for all of them.
    assert energy("2026-04-01", "2026-04-10", days=5) == pytest.approx(
        5 * days[2] + 5 * days[7]
    )
    assert energy("2026-04-01", "2026-04-10", days=5) == pytest.approx(
        sum(days), rel=1e-3
    )
    assert energy("2026-04-01", "2026-04-01") == days[0]
    with pytest.raises(ToolError, match="must not be before"):
        energy("2026-04-02", "2026-04-01")
    with pytest.raises(ToolError, match="ten years"):
        energy("2000-01-01", "2026-04-01")


def test_periods_have_all_days() -> None:
    first, last = datetime.date(2026, 1, 1), datetime.date(2026, 12, 31)
    parts = terrain_light._periods(first, last, 14)
    assert sum(count for _, count in parts) == 365
    assert max(count for _, count in parts) <= 14
    assert first < parts[0][0] < parts[-1][0] < last


def test_the_log_says_where_the_sun_is(make: Maker, run: RunContext) -> None:
    raster = make([[0.0]], **EQUATOR)
    tools.cast_shadows(raster, **DAY, time="07:55", context=run)
    tools.hours_of_sunlight(raster, **DAY, context=run)
    text = log(run)
    assert "degrees high, in the direction 9" in text
    assert "above the horizon for 12.00 hours" in text
