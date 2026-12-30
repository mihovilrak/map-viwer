"""Corrections of images: haze, temperature, slopes, radar, composites, sharpening."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rasterio
from learning_data import cells, make_raster, messages
from mapviewer import Raster, RunContext, ToolError, catalogue, library, tools
from mapviewer.library import image_corrections as ic
from mapviewer.postgis import Workspace

library.load()

NAN = math.nan
TOOLS = (
    *("dark_object_subtraction", "brightness_temperature", "land_surface_temperature"),
    *("topographic_correction", "best_pixel_composite", "pansharpening_ihs"),
    "radar_to_decibels",
)


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    """Context with a workspace that has files but no database."""
    folder = tmp_path / "run"
    folder.mkdir()
    return RunContext(resources={"workspace": Workspace(cast(Any, None), folder)})


@pytest.fixture
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the tools work in blocks of 7 cells."""
    monkeypatch.setattr(ic, "block_size", lambda _count: 7)
    original = ic.write

    def write(*args: Any, **more: Any) -> Raster:
        more["size"] = 7
        return original(*args, **more)

    monkeypatch.setattr(ic, "write", write)


@pytest.mark.parametrize("tool", TOOLS)
def test_tools_fit_the_catalogue(tool: str) -> None:
    [entry] = [e for e in catalogue() if e.id == tool]
    inputs = tuple(p.type + ("+" if p.many else "") for p in tools[tool].inputs)
    assert (tools[tool].name, inputs) == (entry.name, entry.inputs)


# --- haze


def test_dark_objects(tmp_path: Path, run: RunContext) -> None:
    """20 cells: with 5 percent the darkest one, with 10 percent the second."""
    low = np.arange(20, dtype=float).reshape(4, 5) + 30
    high = np.where(low == 30, 100, low * 10)
    image = make_raster(tmp_path, [low, high], "uint16", names=["blue", ""])
    found = cells(tools.dark_object_subtraction(image, percent=5, context=run))
    np.testing.assert_array_equal(found, [low - 30, high - 100])
    assert "Band 1 (blue): 30" in messages(run)
    assert "Band 2: 100" in messages(run)
    more = cells(
        tools.dark_object_subtraction(image, percent=5 / 2, dark_value=10, context=run)
    )
    np.testing.assert_array_equal(more, [low - 20, high - 90])
    zero = cells(tools.dark_object_subtraction(image, percent=0, context=run))
    np.testing.assert_array_equal(zero, found)


def test_share_of_dark_cells(
    tmp_path: Path, run: RunContext, small_blocks: None
) -> None:
    """The k-th smallest value is the same as if all cells were sorted."""
    values = np.random.default_rng(1).normal(100, 20, (31, 45))
    values[3, 4] = NAN
    image = make_raster(tmp_path, values, "float64")
    found = cells(tools.dark_object_subtraction(image, percent=2, context=run))
    known = np.sort(values[~np.isnan(values)])
    dark = known[math.ceil(0.02 * len(known)) - 1]
    np.testing.assert_allclose(found, np.maximum(values - dark, 0))
    empty = make_raster(tmp_path, np.full((2, 2), NAN))
    with pytest.raises(ToolError, match="no cells with data"):
        tools.dark_object_subtraction(empty, context=run)


# --- temperature


def test_brightness_temperature(tmp_path: Path, run: RunContext) -> None:
    """Numbers that were made from known temperatures with Planck's formula."""
    kelvin = np.array([[250.0, 300, 320]])
    radiance = 774.8853 / (np.exp(1321.0789 / kelvin) - 1)
    numbers = (radiance - 0.1) / 0.0003342
    image = make_raster(tmp_path, [numbers, numbers * 0], "float64")
    found = tools.brightness_temperature(image, unit="kelvin", context=run)
    np.testing.assert_allclose(cells(found), kelvin, rtol=1e-6)
    found = tools.brightness_temperature(image, context=run)
    np.testing.assert_allclose(cells(found), kelvin - 273.15, atol=1e-4)
    plain = make_raster(tmp_path, [[*radiance[0], 0, -1]], "float64")
    found = tools.brightness_temperature(
        plain, gain=1, offset=0, unit="kelvin", context=run
    )
    np.testing.assert_allclose(cells(found), [[*kelvin[0], NAN, NAN]], rtol=1e-6)
    with pytest.raises(ToolError, match="gain must not be 0"):
        tools.brightness_temperature(image, gain=0, context=run)


def test_other_thermal_constants(tmp_path: Path, run: RunContext) -> None:
    image = make_raster(tmp_path, [[7.0]])
    found = tools.brightness_temperature(
        image, gain=1, offset=0, k1=7 * (math.e - 1), k2=290, unit="kelvin", context=run
    )
    assert cells(found)[0, 0] == pytest.approx(290)


def test_emissivity() -> None:
    ndvi = np.array([-0.3, 0, 0.2, 0.35, 0.5, 0.9, NAN])
    np.testing.assert_allclose(
        ic.emissivity(ndvi, 0.96, 1.0), [0.991, 0.96, 0.96, 0.97, 1, 1, NAN]
    )


def test_land_surface_temperature(tmp_path: Path, run: RunContext) -> None:
    ndvi = make_raster(tmp_path, [[0.1, 0.5, -0.5, NAN]])
    heat = make_raster(tmp_path, [[300, 300, 300, 300]])

    def corrected(emissivity: float, wavelength: float = 10.895) -> float:
        return 300 / (1 + wavelength * 300 / 14388 * math.log(emissivity))

    found = tools.land_surface_temperature(heat, ndvi, unit="kelvin", context=run)
    wanted = [[corrected(0.97), corrected(0.99), corrected(0.991), NAN]]
    np.testing.assert_allclose(cells(found), wanted, rtol=1e-6)
    assert cells(found)[0, 0] == pytest.approx(302.1, abs=0.05)
    found = tools.land_surface_temperature(
        heat,
        ndvi,
        unit="kelvin",
        wavelength=12,
        soil_emissivity=0.9,
        vegetation_emissivity=1,
        context=run,
    )
    wanted = [[corrected(0.9, 12), 300, corrected(0.991, 12), NAN]]
    np.testing.assert_allclose(cells(found), wanted, rtol=1e-6)
    celsius = make_raster(tmp_path, [[26.85, 26.85, 26.85, -300]])
    found = tools.land_surface_temperature(celsius, ndvi, context=run)
    np.testing.assert_allclose(
        cells(found)[0, :3],
        [corrected(e) - 273.15 for e in (0.97, 0.99, 0.991)],
        atol=1e-3,
    )


# --- slopes


def test_light_on_planes() -> None:
    """Slopes of 45 degrees towards the four directions, and the sun at 45 degrees."""
    row, column = np.mgrid[0:5, 0:6].astype(float)
    zenith = math.radians(45)
    for heights, azimuth, wanted in (
        (row * 0, 77, math.cos(zenith)),
        (-column * 10, 90, 1),  # falls to the east, sun in the east
        (-column * 10, 270, 0),
        (row * 20, 0, 1),  # falls to the north
        (row * 20, 180, 0),
        (-row * 20, 180, 1),
        (column * 10, 180, 0.5),  # from the side: cos(45) * cos(45)
    ):
        found = ic.sunlight(heights, (10, 20), zenith, math.radians(azimuth))
        np.testing.assert_allclose(found, wanted, atol=1e-12)


def test_light_at_the_edge() -> None:
    """A plane stays a plane where heights are missing."""
    row, column = np.mgrid[0:6, 0:6].astype(float)
    plane = 3 * row - 4 * column
    whole = ic.sunlight(plane, (10, 10), 0.8, 2.5)
    cut = plane.copy()
    cut[0], cut[:, -1], cut[3, 2] = NAN, NAN, NAN
    found = ic.sunlight(cut, (10, 10), 0.8, 2.5)
    np.testing.assert_allclose(found, whole)
    alone = np.full((3, 3), NAN)
    alone[1, 1] = 7
    assert ic.sunlight(alone, (1, 1), 0.5, 1)[0, 0] == pytest.approx(math.cos(0.5))


def hills() -> np.ndarray:
    row, column = np.mgrid[0:24, 0:30]
    return 25 * np.sin(row / 4) * np.cos(column / 5)


def light_of(heights: np.ndarray, elevation: float, azimuth: float) -> np.ndarray:
    """The light on each cell, with NumPy's own gradient (exact for smooth hills)."""
    padded = np.pad(heights, 1, constant_values=NAN)
    return ic.sunlight(
        padded, (10, 10), math.radians(90 - elevation), math.radians(azimuth)
    )


@pytest.mark.parametrize("sky", [0.0, 0.3])
def test_the_ground_is_the_same_everywhere(
    sky: float, tmp_path: Path, run: RunContext, small_blocks: None
) -> None:
    """Bands made of one kind of ground, sunlight and light from the sky."""
    heights, sun = hills(), light_of(hills(), 40, 120)
    assert (sun > 0).all()
    flat = math.sin(math.radians(40))
    bands = [ground * (sun + sky) for ground in (100, 40)]
    image = make_raster(tmp_path, bands, "float64")
    model = make_raster(tmp_path, [heights * 0, heights], "float64")
    settings = {"sun_elevation": 40, "sun_azimuth": 120, "heights_band": 2}
    found = cells(tools.topographic_correction(image, model, context=run, **settings))
    for band, ground in zip(found, (100, 40), strict=True):
        np.testing.assert_allclose(band, ground * (flat + sky), rtol=1e-6)
    assert f"Band 1: c = {sky:g}" in messages(run) or sky == 0
    cosine = cells(
        tools.topographic_correction(
            image, model, method="cosine", context=run, **settings
        )
    )
    np.testing.assert_allclose(cosine[0], bands[0] * flat / sun, rtol=1e-6)


def test_shade_and_bands_without_light(tmp_path: Path, run: RunContext) -> None:
    _, column = np.mgrid[0:4, 0:8]
    ridge = -20.0 * np.abs(column - 3.5)  # steep to the west and to the east
    model = make_raster(tmp_path, ridge)
    image = make_raster(tmp_path, [np.full((4, 8), 50.0), 100.0 - column])
    settings = {"sun_elevation": 30, "sun_azimuth": 90}
    found = cells(tools.topographic_correction(image, model, context=run, **settings))
    sun = light_of(ridge, 30, 90)
    assert (sun < 0).any()
    np.testing.assert_array_equal(np.isnan(found[0]), sun <= 0)
    # The first band does not depend on the light.
    np.testing.assert_allclose(found[0][sun > 0], 50)
    assert "Band 1 does not get brighter" in messages(run)


def test_images_in_degrees(tmp_path: Path, run: RunContext) -> None:
    """A slope of 45 degrees to the south, measured in degrees of latitude."""
    row, _ = np.mgrid[0:5, 0:5]
    place: Any = {"srid": 4326, "corner": (16.0, 45.0), "size": 0.001}
    # A thousandth of a degree of latitude is 111.13 m at 45 degrees north.
    model = make_raster(tmp_path, -111.13 * row, "float64", **place)
    image = make_raster(tmp_path, np.ones((5, 5)), "float64", **place)
    found = tools.topographic_correction(
        image,
        model,
        sun_elevation=45,
        sun_azimuth=180,
        method="cosine",
        context=run,
    )
    np.testing.assert_allclose(cells(found), math.sqrt(0.5), rtol=1e-3)


def test_heights_elsewhere(tmp_path: Path, run: RunContext) -> None:
    image = make_raster(tmp_path, np.ones((3, 3)))
    model = make_raster(tmp_path, np.ones((3, 3)), corner=(700_000, 5_000_000))
    with pytest.raises(ToolError, match="no cells in common"):
        tools.topographic_correction(image, model, context=run)
    with pytest.raises(ToolError, match="there is no band 2"):
        tools.topographic_correction(image, model, heights_band=2, context=run)


# --- composites


def test_best_cells(tmp_path: Path, run: RunContext) -> None:
    """NDVI of the dates: 0.5 0 -, 0.2 0.6 0.5 and 0.5 empty -."""
    first = make_raster(tmp_path, [[[1.0, 5, 0]], [[3, 5, 0]], [[11, 12, 13]]])
    second = make_raster(tmp_path, [[[4.0, 1, 1]], [[6, 4, 3]], [[21, 22, 23]]])
    third = make_raster(tmp_path, [[[2.0, 1, NAN]], [[6, 9, 9]], [[31, NAN, 33]]])
    found = cells(
        tools.best_pixel_composite(
            [first, second, third],
            red=1,
            near_infrared=2,
            add_source=True,
            context=run,
        )
    )
    np.testing.assert_array_equal(
        found, [[[1, 1, 1]], [[3, 4, 3]], [[11, 22, 23]], [[1, 2, 2]]]
    )
    plain = tools.best_pixel_composite(
        [first, second, third], red=1, near_infrared=2, context=run
    )
    np.testing.assert_array_equal(cells(plain), found[:3])
    # With the bands exchanged, the least green cell wins.
    least = tools.best_pixel_composite(
        [first, second], red=2, near_infrared=1, context=run
    )
    np.testing.assert_array_equal(cells(least)[2], [[21, 12, 23]])


def test_composites_of_other_grids(tmp_path: Path, run: RunContext) -> None:
    one = make_raster(tmp_path, np.full((2, 2, 4), 5.0), nodata=5)
    wide = make_raster(tmp_path, [[[1.0, 3]], [[2.0, 9]]], size=20)
    found = {
        way: cells(
            tools.best_pixel_composite(
                [one, wide], red=1, near_infrared=2, resampling=way, context=run
            )
        )
        for way in ("nearest", "bilinear")
    }
    np.testing.assert_array_equal(found["nearest"][0], [[1, 1, 3, 3]] * 2)
    assert 1 < found["bilinear"][0, 0, 1] < 3
    other = make_raster(tmp_path, np.zeros((3, 2, 4)))
    for images, bands, match in (
        ([one, other], (1, 2), "has 3 bands, in0 has 2"),
        ([one, wide], (1, 3), "there is no band 3"),
        ([one, wide], (1, 1), "a different band"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.best_pixel_composite(
                images, red=bands[0], near_infrared=bands[1], context=run
            )


# --- sharpening


def test_sharpening_keeps_the_colours(
    tmp_path: Path, run: RunContext, small_blocks: None
) -> None:
    """The differences between the bands stay, and their average becomes the grey."""
    random = np.random.default_rng(1)
    colours = random.uniform(50, 100, (3, 6, 8))
    grey = random.uniform(1000, 3000, (24, 32))
    image = make_raster(tmp_path, [*colours, colours[0] * 0], "float64", size=40)
    sharp = make_raster(tmp_path, [grey, grey * 0], "float64")
    found = cells(tools.pansharpening_ihs(image, sharp, context=run))
    assert found.shape == (3, 24, 32)
    wide = cells(
        tools.resample_raster(image, cell_size=10, method="cubic", context=run)
    )[:3]
    np.testing.assert_allclose(found[0] - found[1], wide[0] - wide[1], atol=1e-3)
    intensity = wide.mean(axis=0)
    wanted = (grey - grey.mean()) / grey.std() * intensity.std() + intensity.mean()
    np.testing.assert_allclose(found.mean(axis=0), wanted, atol=1e-3)
    plain = cells(
        tools.pansharpening_ihs(image, sharp, bands="3, 1, 2", match=False, context=run)
    )
    np.testing.assert_allclose(plain.mean(axis=0), grey, rtol=1e-6)
    np.testing.assert_allclose(plain[0] - plain[1], wide[2] - wide[0], atol=1e-2)


def test_sharpened_pictures_stay_pictures(tmp_path: Path, run: RunContext) -> None:
    image = make_raster(tmp_path, [[[250]], [[10]], [[40]]], "uint8", size=20)
    sharp = make_raster(tmp_path, [[90, 110], [150, 0]], "uint8")
    result = tools.pansharpening_ihs(image, sharp, match=False, context=run)
    # The intensity is 100; results stop at 0 and 255.
    np.testing.assert_array_equal(
        cells(result),
        [[[240, 255], [255, 150]], [[0, 20], [60, 0]], [[30, 50], [90, 0]]],
    )
    with rasterio.open(result.path) as file:
        assert file.dtypes[0] == "uint8"


def test_images_that_cannot_be_sharpened(tmp_path: Path, run: RunContext) -> None:
    image = make_raster(tmp_path, np.ones((3, 2, 2)), size=20)
    flat = make_raster(tmp_path, np.ones((4, 4)))
    far = make_raster(tmp_path, np.ones((4, 4)), corner=(700_000, 5_000_000))
    coarse = make_raster(tmp_path, np.ones((2, 2)), size=30)
    two = make_raster(tmp_path, np.ones((2, 2, 2)), size=20)
    for colours, grey, settings, match in (
        (image, flat, {}, "the same everywhere"),
        (image, far, {}, "no cells with data in common"),
        (image, coarse, {}, "larger cells than the colour"),
        (two, flat, {}, "needs 3 bands"),
        (image, flat, {"bands": "1, 1, 2"}, "only once"),
        (image, flat, {"band": 2}, "there is no band 2"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.pansharpening_ihs(colours, grey, context=run, **settings)


# --- radar


@pytest.mark.parametrize(("values", "ten"), [("power", 10), ("amplitude", 20)])
def test_decibels(values: str, ten: int, tmp_path: Path, run: RunContext) -> None:
    image = make_raster(
        tmp_path, [[[1, 10, 0.01, 0, -5]], [[100, NAN, 1, 1, 1]]], "float64"
    )
    result = tools.radar_to_decibels(image, values=values, context=run)
    np.testing.assert_allclose(
        cells(result),
        [[[0, ten, -2 * ten, NAN, NAN]], [[2 * ten, NAN, 0, 0, 0]]],
        atol=1e-6,
    )
    shifted = tools.radar_to_decibels(
        image, values=values, calibration=-83, context=run
    )
    np.testing.assert_allclose(cells(shifted), cells(result) - 83, atol=1e-5)
    back = tools.radar_to_decibels(
        shifted,
        values=values,
        calibration=-83,
        direction="from decibels",
        context=run,
    )
    np.testing.assert_allclose(cells(back)[0, 0, :3], [1, 10, 0.01], rtol=1e-5)


def test_numbers_too_large_for_the_way_back(tmp_path: Path, run: RunContext) -> None:
    image = make_raster(tmp_path, [[1000.0, 20]])
    result = tools.radar_to_decibels(image, direction="from decibels", context=run)
    np.testing.assert_allclose(cells(result), [[NAN, 100]])
