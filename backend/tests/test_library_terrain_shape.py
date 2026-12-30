"""Curvature, landforms and other terrain tools, checked by hand and with formulas."""

from __future__ import annotations

import colorsys
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import (
    NAN,
    Maker,
    bands,
    brute,
    cells,
    dtype_of,
    file_context,
    log,
    same,
)
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import terrain_shape
from mapviewer.library._raster_math import footprint
from mapviewer.library._terrain import around
from mapviewer.library.terrain_shape import FORM_TABLE, FORMS

library.load()
INNER = (slice(1, -1), slice(1, -1))
DEGREES: dict[str, Any] = {"srid": 4326, "corner": (15.2, 60.1), "size": 0.001}
"""Cells of about 55 by 111 m."""


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def metres(rows: int, columns: int, size: float = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return how far cells are to the east and north of the middle."""
    row, column = np.indices((rows, columns))
    return (column - columns // 2) * size, (rows // 2 - row) * size


def rough(rows: int = 23, columns: int = 27) -> np.ndarray:
    """Return hills with empty cells at the edge and inside."""
    rng = np.random.default_rng(4)
    x, y = metres(rows, columns)
    values = 300 + 0.2 * x + 20 * np.sin(x / 40) * np.cos(y / 30)
    values = values + rng.random((rows, columns))
    values[0, :3] = values[5:8, 6:9] = values[12, 12] = NAN
    return values


FILTERS: list[tuple[str, dict[str, Any]]] = [
    ("profile_curvature", {}),
    ("plan_curvature", {}),
    ("vector_ruggedness_measure", {"radius": 2}),
    ("northness_and_eastness", {}),
    ("surface_area_ratio", {}),
    ("topographic_position_classes", {"radius": 3}),
    ("geomorphons", {"distance": 60}),
    ("filter_terrain_model", {"radius": 3}),
    ("shaded_colour_relief", {}),
]
ALL = pytest.mark.parametrize(("id_", "settings"), FILTERS)


# --- rules for all of them


@ALL
def test_blocks_do_not_show(
    make: Maker,
    run: RunContext,
    monkeypatch: pytest.MonkeyPatch,
    id_: str,
    settings: dict[str, Any],
) -> None:
    """Small blocks give the same as the whole raster at once."""
    raster = make(rough(), "float64")
    whole = bands(tools[id_](raster, **settings, context=run))
    from mapviewer.library import _raster, _terrain

    write = _raster.write

    def in_blocks(*args: Any, **options: Any) -> Any:
        options["size"] = 7
        return write(*args, **options)

    monkeypatch.setattr(_terrain, "write", in_blocks)
    monkeypatch.setattr(terrain_shape, "write", in_blocks)
    np.testing.assert_allclose(
        bands(tools[id_](raster, **settings, context=run)), whole, atol=1e-9
    )


@ALL
def test_empty_cells(
    make: Maker, run: RunContext, id_: str, settings: dict[str, Any]
) -> None:
    values = rough()
    raster = make(np.where(np.isnan(values), -99, values), nodata=-99)
    result = bands(tools[id_](raster, **settings, context=run))
    empty = np.isnan(result).any(axis=0)
    assert empty[np.isnan(values)].all()
    if id_ != "filter_terrain_model":
        assert not empty[~np.isnan(values)].any()


@ALL
def test_no_heights_at_all(
    make: Maker, run: RunContext, id_: str, settings: dict[str, Any]
) -> None:
    raster = make(np.full((4, 5), NAN))
    try:
        result = tools[id_](raster, **settings, context=run)
    except ToolError as exc:
        assert "no cells with data" in str(exc)  # noqa: PT017
    else:
        assert np.isnan(bands(result)).all()


@ALL
def test_classes_are_no_heights(
    make: Maker, run: RunContext, id_: str, settings: dict[str, Any]
) -> None:
    colours = {1: (255, 0, 0, 255), 2: (0, 255, 0, 255)}
    raster = make([[1, 2], [2, 1]], "uint8", colours=colours)
    with pytest.raises(ToolError, match="classes, not heights"):
        tools[id_](raster, **settings, context=run)


@ALL
def test_there_is_no_such_band(
    make: Maker, run: RunContext, id_: str, settings: dict[str, Any]
) -> None:
    with pytest.raises(ToolError, match="no band 2"):
        tools[id_](make([[1, 2], [3, 4]]), band=2, **settings, context=run)


@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (6, 1)])
@ALL
def test_one_row_column_or_cell(
    make: Maker,
    run: RunContext,
    id_: str,
    settings: dict[str, Any],
    shape: tuple[int, int],
) -> None:
    raster = make(np.arange(np.prod(shape), dtype=float).reshape(shape))
    result = bands(tools[id_](raster, **settings, context=run))
    assert result.shape[1:] == shape
    if id_ != "filter_terrain_model":  # a rise of 1 in 10 m is allowed there
        assert not np.isnan(result).any()


def test_a_plane_goes_on_beyond_the_edge() -> None:
    x, y = metres(4, 5)
    plane = 7 + 0.3 * x - 0.2 * y
    near = around(np.pad(plane, 1, constant_values=NAN))
    for (down, right), found in near.items():
        np.testing.assert_allclose(found, plane + 3 * right + 2 * down)


# --- curvature


@pytest.mark.parametrize("sign", [1, -1])
def test_curvature_of_a_ball(make: Maker, run: RunContext, sign: int) -> None:
    """A ball bends in the same way everywhere: 1 divided by its radius."""
    x, y = metres(41, 41)
    radius = 1000.0
    heights = sign * np.sqrt(radius**2 - x**2 - y**2)
    raster = make(heights, "float64")
    away = np.hypot(x, y)[INNER]
    side = away > 50
    profile = cells(tools.profile_curvature(raster, context=run))[INNER]
    np.testing.assert_allclose(profile[side], sign / radius, rtol=0.01)
    across = tools.plan_curvature(raster, kind="tangential", context=run)
    np.testing.assert_allclose(cells(across)[INNER][side], sign / radius, rtol=0.01)
    # Its contour lines are circles around the top.
    contour = cells(tools.plan_curvature(raster, context=run))[INNER]
    np.testing.assert_allclose(contour[side], sign / away[side], rtol=0.01)
    assert profile[19, 19] == contour[19, 19] == 0  # the top is level


def test_curvature_by_hand(make: Maker, run: RunContext) -> None:
    """z = 0.001 x² + 0.002 y² + 0.001 xy + 0.1 x + 0.2 y, in the middle."""
    x, y = metres(3, 3)
    heights = 0.001 * x**2 + 0.002 * y**2 + 0.001 * x * y + 0.1 * x + 0.2 * y
    p, q, r, t, s = 0.1, 0.2, 0.002, 0.004, 0.001
    steep = p * p + q * q
    along = p * p * r + 2 * p * q * s + q * q * t
    across = q * q * r - 2 * p * q * s + p * p * t
    raster = make(heights, "float64")
    for result, expected in (
        (tools.profile_curvature(raster, context=run), along / (1 + steep) ** 1.5),
        (tools.plan_curvature(raster, context=run), across / math.sqrt(steep)),
        (
            tools.plan_curvature(raster, kind="tangential", context=run),
            across / math.sqrt(1 + steep),
        ),
    ):
        assert cells(result)[1, 1] == pytest.approx(-expected / steep, rel=1e-6)


def test_curvature_with_feet_and_in_degrees(make: Maker, run: RunContext) -> None:
    """A round valley from north to south, 55 m wide cells in degrees."""
    _, x = np.indices((25, 41)) - 20.0
    east = x * 0.001 * 111_412 * math.cos(math.radians(60.0875))
    metric = 1e-4 * east**2 + 0.05 * east
    raster = make(metric / 0.3048, "float64", **DEGREES)
    result = tools.profile_curvature(raster, height_factor=0.3048, context=run)
    # The conversion to square cells moves single heights a little.
    values = cells(result)[12:25, 11:20]
    assert values.mean() == pytest.approx(-2e-4 / (1 + 0.05**2) ** 1.5, rel=0.03)
    assert np.abs(values + 2e-4).max() < 6e-5


@pytest.mark.parametrize("tool", ["profile_curvature", "plan_curvature"])
def test_planes_do_not_bend(make: Maker, run: RunContext, tool: str) -> None:
    x, y = metres(6, 7)
    result = tools[tool](make(9 + 0.4 * x + 0.3 * y, "float64"), context=run)
    same(result, np.zeros((6, 7)), atol=1e-12)


# --- directions and roughness


def test_ruggedness_of_a_roof(make: Maker, run: RunContext) -> None:
    """Two sides with a slope of 45 degrees and a level ridge line in between."""
    x, _ = metres(5, 9)
    result = cells(tools.vector_ruggedness_measure(make(-np.abs(x)), context=run))
    up = 1 / math.sqrt(2)
    # In the window around the ridge, 3 cells face each side and 3 face up. The
    # sideways parts cancel each other out.
    assert result[2, 4] == pytest.approx(1 - (6 * up + 3) / 9)
    # Next to it, 3 cells face up and 6 the same side.
    length = math.hypot(6 * up + 3, 6 * up) / 9
    assert result[2, 5] == pytest.approx(1 - length)
    assert result[2, 7] == 0  # an even slope


@pytest.mark.parametrize("radius", [1, 3])
def test_ruggedness_like_a_slow_version(
    make: Maker, run: RunContext, radius: int
) -> None:
    values = rough()
    p, q = np.full((2, *values.shape), NAN)
    padded = np.pad(values, 1, constant_values=NAN)
    near = around(padded)
    for place in np.argwhere(~np.isnan(values)):
        row, column = place
        z = {step: float(v[row, column]) for step, v in near.items()}
        east = z[-1, 1] + 2 * z[0, 1] + z[1, 1] - z[-1, -1] - 2 * z[0, -1] - z[1, -1]
        north = z[-1, -1] + 2 * z[-1, 0] + z[-1, 1] - z[1, -1] - 2 * z[1, 0] - z[1, 1]
        p[row, column], q[row, column] = east / 80, north / 80
    up = 1 / np.sqrt(1 + p**2 + q**2)
    means = [
        brute(part, radius, lambda v, *_: v.mean()) for part in (p * up, q * up, up)
    ]
    expected = 1 - np.sqrt(sum(part**2 for part in means))
    result = tools.vector_ruggedness_measure(
        make(values, "float64"), radius=radius, context=run
    )
    same(result, expected, atol=1e-7)


def test_ruggedness_and_height_factor(make: Maker, run: RunContext) -> None:
    raster, half = make(rough(), "float64"), make(rough() / 2, "float64")
    same(
        tools.vector_ruggedness_measure(half, height_factor=2, context=run),
        cells(tools.vector_ruggedness_measure(raster, context=run)),
        atol=1e-9,
    )


@pytest.mark.parametrize(
    ("towards", "expected"),
    [
        ((0, 1), (1, 0)),  # facing north: north is lower
        ((1, 0), (0, 1)),
        ((0, -1), (-1, 0)),
        ((-1, 0), (0, -1)),
        ((3, 4), (0.8, 0.6)),
    ],
)
def test_northness_and_eastness(
    make: Maker,
    run: RunContext,
    towards: tuple[int, int],
    expected: tuple[float, float],
) -> None:
    x, y = metres(4, 5)
    heights = -(towards[0] * x + towards[1] * y) / 10
    raster = make(heights, "float64")
    result = tools.northness_and_eastness(raster, context=run)
    steep = math.hypot(*towards) / 10
    weighted = tools.northness_and_eastness(
        raster, weight_by_slope=True, height_factor=2, context=run
    )
    sine = math.sin(math.atan(2 * steep))
    for band, share in enumerate(expected, 1):
        same(result, np.full((4, 5), share), band, atol=1e-7)
        same(weighted, np.full((4, 5), share * sine), band, atol=1e-7)


def test_level_ground_faces_nowhere(make: Maker, run: RunContext) -> None:
    result = tools.northness_and_eastness(make(np.full((3, 3), 5.3)), context=run)
    assert (bands(result) == 0).all()
    assert not np.signbit(bands(result)).any()


def test_surface_of_a_plane(make: Maker, run: RunContext) -> None:
    x, y = metres(5, 6)
    raster = make(0.6 * x - 0.8 * y, "float64")
    same(tools.surface_area_ratio(raster, context=run), np.full((5, 6), math.sqrt(2)))
    result = tools.surface_area_ratio(
        raster, unit="square metres", height_factor=math.sqrt(3), context=run
    )
    same(result, np.full((5, 6), 200.0), rtol=1e-6)


def test_surface_of_a_pyramid(make: Maker, run: RunContext) -> None:
    """A cell 10 m above its neighbours: 8 triangles with half the edges.

    Four of them have a corner 5 m to the side and 5 m down, and one 5 m further
    along: half of |(5, 0, -5) x (5, 5, -5)| = half of |(25, 0, 25)|.
    """
    values = np.zeros((3, 3))
    values[1, 1] = 10
    result = tools.surface_area_ratio(make(values), unit="square metres", context=run)
    assert cells(result)[1, 1] == pytest.approx(8 * math.hypot(25, 25) / 2)


# --- landforms


def test_position_by_hand(make: Maker, run: RunContext) -> None:
    """A row of heights: differences to the mean of up to 3 cells."""
    values = np.array([[0, 0, 0, 9, 0, 0, 0, -9, 0, 0, 0, 0]], float)
    means = [values[0, max(0, i - 1) : i + 2].mean() for i in range(values.shape[1])]
    score = values[0] - means
    score /= score.std()
    result = cells(
        tools.topographic_position_classes(
            make(values), radius=1, flat_slope=20, context=run
        )
    )[0]
    expected = [
        1 if s < -1 else 2 if s < -0.5 else 6 if s > 1 else 5 if s > 0.5 else None
        for s in score
    ]
    assert result[3] == 6
    assert result[7] == 1
    assert {2, 5} <= set(result.tolist())
    for place, wanted in enumerate(expected):
        assert result[place] == (wanted or 3) or (wanted is None and result[place] == 4)


def test_even_ground_is_flat_or_a_slope(make: Maker, run: RunContext) -> None:
    x, _ = metres(9, 9)
    level = tools.topographic_position_classes(
        make(np.full((9, 9), 812.7)), context=run
    )
    assert (cells(level) == 3).all()
    slope = make(100.1 + 0.2 * x)  # 11.3 degrees
    for limit, expected in ((5, 4), (11.4, 3), (90, 3)):
        result = tools.topographic_position_classes(
            slope, radius=1, flat_slope=limit, context=run
        )
        assert (cells(result)[INNER] == expected).all()
    result = tools.topographic_position_classes(
        slope, radius=1, height_factor=0.1, context=run
    )
    assert (cells(result)[INNER] == 3).all()
    assert "1 = valley, 2 = lower slope, 3 = flat" in log(run)
    assert dtype_of(result) == "uint8"


def test_position_with_a_larger_circle(make: Maker, run: RunContext) -> None:
    values = rough()
    inside = footprint(4, "circle")

    def difference(near: Any, down: Any, right: Any) -> float:
        kept = np.abs(right) <= np.array(inside)[down + 4]
        return near[kept].mean()

    score = values - brute(values, 4, difference)
    score /= np.nanstd(score)
    result = cells(
        tools.topographic_position_classes(
            make(values, "float64"), radius=4, context=run
        )
    )
    assert ((result == 6) == (score > 1)).all()
    assert ((result == 1) == (score < -1)).all()
    assert ((result == 2) == ((score >= -1) & (score < -0.5))).all()
    assert ((result == 5) == ((score <= 1) & (score > 0.5))).all()


def forms(make: Maker, run: RunContext, values: np.ndarray, **settings: Any) -> Any:
    """Return the name of the landform in the middle."""
    settings = {"distance": 80, **settings}
    result = cells(tools.geomorphons(make(values, "float64"), context=run, **settings))
    return FORMS[int(result[values.shape[0] // 2, values.shape[1] // 2]) - 1]


def test_landforms(make: Maker, run: RunContext) -> None:
    x, y = metres(21, 21)
    shapes = {
        "flat": 0 * x,
        "summit": -0.3 * np.hypot(x, y),
        "pit": 0.3 * np.hypot(x, y),
        "ridge": -0.3 * np.abs(x),
        "valley": 0.3 * np.abs(x),
        "slope": 0.3 * x,
        "shoulder": -0.3 * np.maximum(x, 0),
        "footslope": 0.3 * np.maximum(x, 0),
        # A nose that points downhill, and the same upside down.
        "spur": -0.6 * x - 0.3 * np.abs(y),
        "hollow": 0.6 * x + 0.3 * np.abs(y),
    }
    for name, values in shapes.items():
        assert forms(make, run, values) == name


def test_the_table_of_landforms_is_its_own_mirror() -> None:
    swapped = dict(
        zip(
            ("flat", "slope", "summit", "ridge", "shoulder", "spur"),
            ("flat", "slope", "pit", "valley", "footslope", "hollow"),
            strict=True,
        )
    )
    swapped |= {other: name for name, other in swapped.items()}
    for falls, row in enumerate(FORM_TABLE):
        assert len(row) == 9 - falls
        for rises, form in enumerate(row):
            other = FORMS[FORM_TABLE[rises][falls]]
            assert swapped[FORMS[form]] == other


def test_landform_settings(make: Maker, run: RunContext) -> None:
    x, _ = metres(21, 21)
    gentle = 0.03 * x  # 1.7 degrees
    assert forms(make, run, gentle, flatness=1) == "slope"
    assert forms(make, run, gentle, flatness=2) == "flat"
    assert forms(make, run, gentle, flatness=2, height_factor=5) == "slope"
    # A pond in the middle of a plain, with a wall 50 m away.
    wall = np.where(np.hypot(*metres(21, 21)) > 45, 20.0, 0.0)
    assert forms(make, run, wall, distance=30) == "flat"
    assert forms(make, run, wall, distance=60) == "pit"
    assert forms(make, run, wall, distance=0) == "flat"  # one cell at least


def test_landforms_refuse_too_much_work(
    make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(terrain_shape, "MOST_WORK", 1000)
    with pytest.raises(ToolError, match="too long"):
        tools.geomorphons(make(rough()), context=run)
    with pytest.raises(ToolError, match="too long"):
        tools.filter_terrain_model(make(rough()), context=run)


# --- images


def test_shaded_colours(make: Maker, run: RunContext) -> None:
    """Level ground, and a slope that turns away from the light in the west."""
    x, _ = metres(5, 9)
    raster = make(np.where(x > 0, -x, 0) + 100)
    settings: dict[str, Any] = {
        "colours": "0=#c86432; 1000=#c86432",
        "direction": 270,
        "altitude": 30,
    }
    result = bands(
        tools.shaded_colour_relief(raster, **settings, strength=50, context=run)
    )
    # The light on level ground is sin(30°); on the slope of 45° it is 0.
    for band, colour in enumerate((200, 100, 50)):
        assert result[band, 2, 1] == pytest.approx(colour * 0.75, abs=0.51)
        assert result[band, 2, 7] == pytest.approx(colour * 0.5, abs=0.51)
    plain = tools.shaded_colour_relief(raster, **settings, strength=0, context=run)
    assert bands(plain)[:, 2, 7].tolist() == [200, 100, 50]
    dark = tools.shaded_colour_relief(raster, **settings, strength=100, context=run)
    assert bands(dark)[:, 2, 7].tolist() == [0, 0, 0]
    # Facing the light at a right angle: the colour as it is.
    east = {**settings, "direction": 90, "altitude": 45}
    bright = tools.shaded_colour_relief(raster, **east, strength=100, context=run)
    assert bands(bright)[:, 2, 7].tolist() == [200, 100, 50]
    # Without heights, all is level.
    level = tools.shaded_colour_relief(
        raster, **settings, strength=100, height_factor=0, context=run
    )
    assert bands(level)[0, 2, 7] == pytest.approx(100, abs=0.51)


def test_shaded_colours_use_the_ramp(make: Maker, run: RunContext) -> None:
    raster = make([[0, 0, 100, 100]] * 3)
    found = {
        ramp: bands(tools.shaded_colour_relief(raster, ramp=ramp, context=run))
        for ramp in ("grey", "viridis")
    }
    assert (found["grey"][0] == found["grey"][1]).all()
    red, green, blue = found["viridis"][:, 1, 3] / 255
    assert colorsys.rgb_to_hsv(red, green, blue)[0] == pytest.approx(54 / 360, abs=0.02)
    with pytest.raises(ToolError, match="is not a colour"):
        tools.shaded_colour_relief(raster, colours="blue", context=run)


# --- objects


def test_objects_are_removed(make: Maker, run: RunContext) -> None:
    """A house of 5 by 5 cells and a tree on a slope of 10 percent."""
    x, _ = metres(21, 25)
    ground = 200 + 0.1 * x
    values = ground.copy()
    values[8:13, 8:13] += 6
    values[3, 18] += 4
    raster = make(values, "float64")
    settings = {"radius": 3, "slope": 10, "tolerance": 0.1}
    result = cells(tools.filter_terrain_model(raster, **settings, context=run))
    objects = values != ground
    assert (np.isnan(result) == objects).all()
    np.testing.assert_allclose(result[~objects], ground[~objects])
    # Too small a radius cannot see the ground from the middle of the house.
    small = cells(
        tools.filter_terrain_model(raster, **{**settings, "radius": 1}, context=run)
    )
    assert not np.isnan(small[9:12, 9:12]).any()
    # A slope below that of the ground removes ground, unless it is tolerated.
    strict = {**settings, "slope": 3}
    assert np.isnan(
        cells(tools.filter_terrain_model(raster, **strict, context=run))[15, 15]
    )
    # Within 30 m, 3 m of rise are 1.57 m more than 3 degrees allow.
    strict["tolerance"] = 1.6
    result = cells(tools.filter_terrain_model(raster, **strict, context=run))
    assert (np.isnan(result) == objects).all()
    # If steep slopes are allowed, everything stays.
    steep = {**settings, "slope": 60}
    assert not np.isnan(
        cells(tools.filter_terrain_model(raster, **steep, context=run))
    ).any()


def test_objects_in_feet(make: Maker, run: RunContext) -> None:
    """The heights of the ground stay in their unit."""
    values = np.full((7, 7), 100.0)
    values[3, 3] = 110  # 3.05 m; 10 m further, 20 degrees allow 3.64 m
    result = tools.filter_terrain_model(make(values), radius=2, context=run)
    assert np.isnan(cells(result)[3, 3])
    kept = tools.filter_terrain_model(
        make(values), radius=2, height_factor=0.3048, context=run
    )
    same(kept, values)
    with pytest.raises(ToolError, match="must not be 0"):
        tools.filter_terrain_model(make(values), height_factor=0, context=run)
