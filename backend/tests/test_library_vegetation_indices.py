"""Indices for vegetation, water, snow, soil, towns and fire."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rasterio
from learning_data import cells, make_raster, messages
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _raster, spectral_indices
from mapviewer.postgis import Workspace

library.load()

NAN = math.nan
BANDS = {
    "blue": 0.05,
    "green": 0.08,
    "red": 0.1,
    "red_edge": 0.2,
    "near_infrared": 0.4,
    "shortwave_infrared": 0.25,
    "second_shortwave_infrared": 0.125,
}
"""Reflectance of a cell with plants, by the name of the setting."""
ORDER = list(BANDS)

# Worked out by hand from the values above.
INDICES: list[tuple[str, dict[str, Any], float]] = [
    ("evi2", {}, 2.5 * 0.3 / 1.64),
    ("msavi2", {}, (1.8 - math.sqrt(3.24 - 2.4)) / 2),
    ("osavi", {}, 0.3 / 0.66),
    ("gndvi", {}, 0.32 / 0.48),
    ("ndre", {}, 0.2 / 0.6),
    ("arvi", {}, 0.25 / 0.55),  # red corrected to 0.1 + 0.05
    ("arvi", {"haze_factor": 0}, 0.6),
    ("vari", {}, -0.02 / 0.13),
    ("excess_green", {}, 0.01 / 0.23),
    ("gli", {}, 0.01 / 0.31),
    ("dvi", {}, 0.3),
    ("ratio_vegetation_index", {}, 4),
    ("cigreen", {}, 4),
    ("cirededge", {}, 1),
    ("lai_from_evi", {}, 3.618 * (2.5 * 0.3 / 1.625) - 0.118),
    ("fractional_vegetation_cover", {}, (0.55 / 0.81) ** 2),
    ("fractional_vegetation_cover", {"squared": False}, 0.55 / 0.81),
    ("fractional_vegetation_cover", {"soil": 0.2, "vegetation": 0.7}, 0.64),
    ("fractional_vegetation_cover", {"soil": 0.7}, 0),
    ("fractional_vegetation_cover", {"vegetation": 0.5}, 1),
    ("awei", {}, 0.05 + 0.2 - 0.975 - 0.03125),
    ("awei", {"shadows": False}, 4 * -0.17 - (0.1 + 0.34375)),
    ("msi", {}, 0.625),
    ("ndsi", {}, -0.17 / 0.33),
    ("ndsi", {"result": "snow"}, 0),
    ("ndti", {}, 0.02 / 0.18),
    ("ndci", {}, 1 / 3),
    ("bsi", {}, (0.35 - 0.45) / 0.8),
    ("urban_index", {}, (0.125 - 0.4) / 0.525),
    ("iron_oxide_ratio", {}, 2),
    ("clay_minerals_ratio", {}, 2),
    ("bai", {}, 1 / 0.34**2),
]
NAMES = sorted({name for name, _, _ in INDICES})


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    """Context with a workspace that has files but no database."""
    folder = tmp_path / "run"
    folder.mkdir()
    return RunContext(resources={"workspace": Workspace(cast(Any, None), folder)})


def bands_for(tool: str) -> dict[str, int]:
    """Return the number of each band that a tool needs."""
    names = [p.name for p in tools[tool].params]
    chosen = {name: ORDER.index(name) + 1 for name in names if name in BANDS}
    if tool == "urban_index":
        # It uses the second band, but has only one.
        chosen["shortwave_infrared"] = ORDER.index("second_shortwave_infrared") + 1
    return chosen


def image(folder: Path, **changes: float) -> Any:
    """An image of one cell, with some other values."""
    values = {**BANDS, **changes}
    return make_raster(folder, [[[values[name]]] for name in ORDER], "float64")


def value(tool: str, raster: Any, run: RunContext, **settings: Any) -> float:
    result = tools[tool](raster, context=run, **bands_for(tool), **settings)
    return float(cells(result)[0, 0])


@pytest.mark.parametrize(("tool", "settings", "wanted"), INDICES)
def test_index_by_hand(
    tool: str, settings: dict[str, Any], wanted: float, tmp_path: Path, run: RunContext
) -> None:
    found = value(tool, image(tmp_path), run, **settings)
    assert found == pytest.approx(wanted, abs=1e-6)


@pytest.mark.parametrize("tool", NAMES)
def test_whole_numbers_and_the_scale(
    tool: str, tmp_path: Path, run: RunContext
) -> None:
    """Sentinel-2 stores reflectance times 10,000, here as unsigned numbers."""
    values = np.array([[[round(v * 10_000)]] for v in BANDS.values()])
    raster = make_raster(tmp_path, values, "uint16", nodata=0)
    scaled = "scale" in {p.name for p in tools[tool].params}
    found = value(tool, raster, run, **({"scale": 10_000} if scaled else {}))
    wanted = next(w for name, _, w in INDICES if name == tool)
    assert found == pytest.approx(wanted * (10_000 if tool == "dvi" else 1), rel=1e-6)


@pytest.mark.parametrize("tool", NAMES)
def test_every_band_counts_and_gaps_stay(
    tool: str, tmp_path: Path, run: RunContext
) -> None:
    """Another value in a band changes the index, and without one it is empty."""
    settings = {"result": "index"} if tool == "ndsi" else {}
    before = value(tool, image(tmp_path), run, **settings)
    for name in bands_for(tool):
        used = name
        if tool == "urban_index" and name == "shortwave_infrared":
            used = "second_shortwave_infrared"
        after = value(tool, image(tmp_path, **{used: 0.17}), run, **settings)
        # Only the map of the snow uses the near infrared band.
        same = (tool, name) == ("ndsi", "near_infrared")
        assert (after == before) == same, name
        gap = value(tool, image(tmp_path, **{used: NAN}), run, **settings)
        assert math.isnan(gap) != same, name


@pytest.mark.parametrize("tool", NAMES)
def test_dark_cells_give_no_infinite_values(
    tool: str, tmp_path: Path, run: RunContext
) -> None:
    found = value(tool, image(tmp_path, **dict.fromkeys(BANDS, 0.0)), run)
    empty = {
        *("gndvi", "ndre", "arvi", "vari", "excess_green", "gli", "ndsi", "ndti"),
        *("ratio_vegetation_index", "cigreen", "cirededge", "msi", "ndci", "bsi"),
        *("fractional_vegetation_cover", "urban_index", "iron_oxide_ratio"),
        "clay_minerals_ratio",
    }
    assert math.isnan(found) == (tool in empty)
    if tool == "bai":
        assert found == pytest.approx(1 / 0.0136)
    elif tool not in empty:
        assert found == 0


def test_limits_of_the_formulas(tmp_path: Path, run: RunContext) -> None:
    charcoal = image(tmp_path, red=0.1, near_infrared=0.06)
    assert value("bai", charcoal, run) == 1_000_000
    bare = image(tmp_path, red=0.3, near_infrared=0.3)
    assert value("lai_from_evi", bare, run) == 0
    assert value("msavi2", bare, run) == pytest.approx(0)
    # Reflectance below 0, as after a correction, has no real square root here.
    odd = image(tmp_path, red=-0.2, near_infrared=0.5)
    assert math.isnan(value("msavi2", odd, run))


@pytest.mark.parametrize(
    ("changes", "limit", "wanted"),
    [
        ({}, 0.4, 1),
        ({}, 0.95, 0),
        ({"near_infrared": 0.05}, 0.4, 0),  # water
        ({"green": 0.09, "shortwave_infrared": 0.01}, 0.4, 0),  # dark
        ({"shortwave_infrared": 0.6}, 0.4, 0),  # a cloud
        ({"near_infrared": NAN}, 0.4, NAN),
    ],
)
def test_map_of_the_snow(
    changes: dict[str, float],
    limit: float,
    wanted: float,
    tmp_path: Path,
    run: RunContext,
) -> None:
    """Snow has an index of 0.8 here."""
    snow = {"green": 0.9, "near_infrared": 0.7, "shortwave_infrared": 0.1, **changes}
    result = tools.ndsi(
        image(tmp_path, **snow),
        result="snow",
        limit=limit,
        context=run,
        **bands_for("ndsi"),
    )
    np.testing.assert_array_equal(cells(result), [[wanted]])
    with rasterio.open(result.path) as file:
        assert (file.dtypes[0], file.nodata) == ("uint8", 255)


def test_wrong_bands(tmp_path: Path, run: RunContext) -> None:
    raster = image(tmp_path)
    with pytest.raises(ToolError, match="there is no band 8"):
        tools.gndvi(raster, green=2, near_infrared=8, context=run)
    with pytest.raises(ToolError, match="a different band"):
        tools.gndvi(raster, green=2, near_infrared=2, context=run)
    with pytest.raises(ToolError, match="must be higher than that of soil"):
        tools.fractional_vegetation_cover(
            raster, red=3, near_infrared=5, soil=0.5, vegetation=0.5, context=run
        )


def test_a_forgotten_scale(tmp_path: Path, run: RunContext) -> None:
    raster = make_raster(tmp_path, [[[1000]], [[4000]]])
    tools.evi2(raster, red=1, near_infrared=2, context=run)
    assert "the scale is probably wrong" in messages(run)


def test_blocks(
    tmp_path: Path, run: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = np.random.default_rng(1).uniform(0.01, 1, (2, 23, 31))
    raster = make_raster(tmp_path, values, "float64")
    original = _raster.write

    def small(*args: Any, **more: Any) -> Any:
        more["size"] = 7
        return original(*args, **more)

    monkeypatch.setattr(spectral_indices, "write", small)
    found = cells(tools.osavi(raster, red=1, near_infrared=2, context=run))
    red, near = values
    np.testing.assert_allclose(found, (near - red) / (near + red + 0.16), rtol=1e-6)
