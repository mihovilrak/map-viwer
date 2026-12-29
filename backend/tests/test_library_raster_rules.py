"""Rules that every tool with rasters as input and result has to follow.

The values are checked in the module of each tool. Here, all tools run on the same
difficult rasters: gaps marked in different ways, small blocks, one cell, one value, no
data at all, and types at their limits.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import NAN, Maker, bands, file_context, noise
from mapviewer import Raster, RunContext, ToolError, catalogue, library, tools
from mapviewer.library import _images, _stacks

library.load()


@dataclasses.dataclass(frozen=True)
class Case:
    """A tool with settings that suit small rasters of whole numbers from 0 to 5.

    Attributes:
        id: The tool.
        params: Settings.
        inputs: How often the raster is given to each input; 0 for one raster that is
            not in a list.
        fills: The tool may put values into empty cells.
        empties: The tool may empty cells with data.
        metric: The result is in a system in metres if the raster is not.
        moves: The cells get another place.
        draws: The result of an even raster is not even.
    """

    id: str
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    inputs: tuple[int, ...] = (0,)
    fills: bool = False
    empties: bool = False
    draws: bool = False
    metric: bool = False
    moves: bool = False

    def __str__(self) -> str:
        return "-".join([self.id, *(str(v) for v in self.params.values())])

    def run(self, raster: Raster, run: RunContext, **more: Any) -> Raster:
        """Run the tool with a raster in all of its inputs."""
        data = [[raster] * n if n else raster for n in self.inputs]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = tools[self.id](*data, **self.params, **more, context=run)
        return result[0] if isinstance(result, list) else result


CASES = [
    Case("raster_ratio", inputs=(0, 0), empties=True),
    Case("logical_and", inputs=(2,)),
    Case("logical_or", inputs=(2,)),
    Case("round_raster", {"decimals": -1}),
    Case("absolute_value"),
    Case("logarithm_of_raster", {"add": 1}),
    Case("square_root_of_raster"),
    Case("trigonometric_function"),
    Case("trigonometric_function", {"function": "arctangent"}),
    Case("fuzzy_membership"),
    Case("fuzzy_membership", {"curve": "large", "midpoint": 2}),
    Case("fuzzy_membership", {"curve": "gaussian"}),
    Case("threshold_adaptive", {"radius": 2}),
    Case("threshold_adaptive", {"radius": 1, "method": "bell curve"}),
    Case("natural_breaks_slice", {"classes": 3}),
    Case("cell_percentile", inputs=(2,)),
    Case("cell_majority", inputs=(3,)),
    Case("cell_variety", inputs=(2,)),
    Case("highest_position", inputs=(2,)),
    Case("lowest_position", {"tie": "last"}, inputs=(2,)),
    Case("count_of_values_equal", {"value": 2}, inputs=(2,)),
    Case("count_of_values_above", {"value": 2}, inputs=(2,)),
    Case("count_of_values_below", {"value": 2, "unit": "percent"}, inputs=(2,)),
    Case("cell_percent_rank", inputs=(0, 2)),
    Case("pixel_trend_over_time", {"times": "1, 2, 4"}, inputs=(3,)),
    Case("pixel_trend_over_time", {"method": "Theil-Sen"}, inputs=(3,)),
    Case("pixel_correlation", inputs=(3, 3), empties=True),
    Case("fill_gaps_in_time_series", {"extend": True}, inputs=(2,)),
    Case("focal_sum", {"radius": 2}, draws=True),
    Case("focal_standard_deviation", {"shape": "circle"}),
    Case("focal_majority", {"radius": 2}),
    Case("focal_variety"),
    Case("focal_percentile", {"percentile": 20}),
    Case("rank_filter", {"radius": 2, "rank": 4}),
    Case("custom_kernel", {"weights": "1 0 -1 2 0; 3 1 0 0 1; 1 1 1 1 1"}),
    Case("custom_kernel", {"weights": "2"}),
    Case("zonal_fill", inputs=(0, 0)),
    Case("expand_regions", {"classes": "1", "cells": 2}),
    Case("expand_regions", {"classes": "1", "cells": 3, "shape": "square"}),
    Case("shrink_regions", {"classes": "1"}),
    Case("nibble", inputs=(0, 0)),
    Case("boundary_clean"),
    Case("seamless_mosaic", inputs=(2,)),
    Case("flip_raster", empties=True, draws=True, moves=True),
    Case("shift_raster", {"east": 0}),
    Case("rotate_raster", {"angle": 0}),
    Case("expand_raster_canvas", {"north": 1, "south": -1}, empties=True, moves=True),
    Case("set_band_names", {"names": "a"}),
    Case("row_and_column_raster", {"keep_empty": True}, draws=True),
    Case("latitude_and_longitude_raster", {"keep_empty": True}, draws=True),
    Case("pixel_area_raster", {"keep_empty": True}, draws=True),
    Case("core_area", {"depth": 10, "count_border": True}, empties=True, metric=True),
    Case("boundary_clean", {"priority": "lower value", "both_ways": True}),
]


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def attempt(case: Case, raster: Raster, run: RunContext) -> Raster | str:
    """Run a tool; return the message if it refuses."""
    try:
        return case.run(raster, run)
    except ToolError as exc:
        return str(exc)


def picture(height: int = 23, width: int = 31) -> np.ndarray:
    """Return three bands with areas of equal values and some noise, from 0 to 5."""
    rows, columns = np.mgrid[:height, :width]
    image = np.stack([rows // 7 + columns // 13, columns // 9, (rows + columns) // 11])
    speckles = noise(3, height, width) < 20
    return np.where(speckles, 5 - image, image)


every_tool = pytest.mark.parametrize("case", CASES, ids=str)


@every_tool
def test_empty_cells_have_no_influence(
    make: Maker, run: RunContext, case: Case
) -> None:
    image = picture()[0].astype(float)
    gaps = np.zeros(image.shape, bool)
    gaps[8:11, 10:14] = gaps[0, 0] = gaps[-3:, 5] = gaps[:, -1] = True
    results = []
    for number, dtype in ((-9999, "float32"), (99, "int16"), (1e6, "float64")):
        raster = make(np.where(gaps, number, image), dtype, nodata=number)
        results.append(bands(case.run(raster, run)))
    results.append(bands(case.run(make(np.where(gaps, NAN, image)), run)))
    for other in results[1:]:
        np.testing.assert_allclose(other, results[0], rtol=1e-5, atol=1e-6)
    if not case.fills and not case.moves:
        assert np.isnan(results[0][:, gaps]).all()
    if not case.empties:
        assert np.isfinite(results[0][0, ~gaps]).all()


@every_tool
def test_blocks_make_no_difference(
    make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch, case: Case
) -> None:
    image = np.where(noise(23, 31, seed=4) < 12, NAN, picture()[0])
    raster = make(image)
    whole = bands(case.run(raster, run))
    monkeypatch.setattr(_stacks, "BLOCK", 7)
    monkeypatch.setattr(_images, "BLOCK", 7)
    np.testing.assert_allclose(
        bands(case.run(raster, run)), whole, rtol=1e-6, atol=1e-7
    )


@every_tool
def test_position_is_kept(make: Maker, run: RunContext, case: Case) -> None:
    raster = make(picture()[0], "uint8", srid=4326, corner=(15, 45), size=0.001)
    result = case.run(raster, run)
    with rasterio.open(raster.path) as old, rasterio.open(result.path) as new:
        if case.metric:
            assert new.crs.to_epsg() == 32633
        else:
            assert new.crs == old.crs
            assert case.moves or new.transform == old.transform
            assert new.shape == old.shape
    assert result.name


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1)], ids=str)
@every_tool
def test_tiny_rasters(
    make: Maker, run: RunContext, case: Case, shape: tuple[int, int]
) -> None:
    result = attempt(case, make(noise(*shape, high=4) + 1, "uint16"), run)
    if isinstance(result, str):
        assert len(result) > 10
    else:
        assert bands(result).shape[1:] == shape
        if not case.empties:
            assert np.isfinite(bands(result)[0]).all()


@pytest.mark.parametrize("dtype", ["uint8", "int32", "float64"])
@every_tool
def test_one_value_everywhere(
    make: Maker, run: RunContext, case: Case, dtype: str
) -> None:
    result = attempt(case, make(np.full((12, 14), 1), dtype), run)
    if isinstance(result, str):
        assert any(word in result for word in ("same value", "different", "both"))
    elif not case.draws and not case.empties:
        assert np.ptp(bands(result)[0]) < 1e-9


@every_tool
def test_rasters_without_data(make: Maker, run: RunContext, case: Case) -> None:
    result = attempt(case, make(np.full((6, 7), NAN)), run)
    if isinstance(result, str):
        assert "data" in result
    else:
        assert np.isnan(bands(result)).all()


@pytest.mark.parametrize("dtype", ["uint8", "int8", "uint16", "int16", "uint32"])
@every_tool
def test_limits_of_the_types(
    make: Maker, run: RunContext, case: Case, dtype: str
) -> None:
    """The lowest and highest numbers give the same as in 64 bit, or an error."""
    info = np.iinfo(dtype)
    image = np.where(picture()[0] > 2, info.max, info.min)
    small = attempt(case, make(image, dtype), run)
    exact = attempt(case, make(image, "float64"), run)
    if isinstance(small, str) or isinstance(exact, str):
        assert isinstance(small, str)
        assert isinstance(exact, str)
    else:
        np.testing.assert_allclose(bands(small), bands(exact), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", ["uint32", "int64", "uint64"])
def test_empty_cells_in_large_types(make: Maker, run: RunContext, dtype: str) -> None:
    """The largest numbers of 64 bit cannot mark empty cells in a GeoTIFF."""
    raster = make([[1, 2, np.iinfo("uint32").max]], dtype)
    result = tools.values_to_nodata(raster, values="2", context=run)
    np.testing.assert_array_equal(bands(result), [[[1, NAN, 2**32 - 1]]])
    result = tools.top_hat(make([[5, 5, 0]], dtype, nodata=0), context=run)
    np.testing.assert_array_equal(bands(result), [[[0, 0, NAN]]])


def _has_band(case: Case) -> bool:
    return any(param.name == "band" for param in tools[case.id].params)


@pytest.mark.parametrize("case", list(filter(_has_band, CASES)), ids=str)
def test_the_chosen_band_is_used(make: Maker, run: RunContext, case: Case) -> None:
    image = picture()
    others = {
        param.name: 2
        for param in tools[case.id].params
        if param.name.endswith("_band") or param.name == "band"
    }
    alone = case.run(make(image[1], "uint8"), run)
    chosen = case.run(make(image, "uint8"), run, **others)
    np.testing.assert_array_equal(bands(chosen), bands(alone))
    with pytest.raises(ToolError, match="no band 4"):
        case.run(make(image, "uint8"), run, band=4)


@every_tool
def test_scale_factors_are_applied(make: Maker, run: RunContext, case: Case) -> None:
    image = picture()[0]
    stored = case.run(make(image * 4, "int16", scale=0.25), run)
    plain = case.run(make(image, "float64"), run)
    np.testing.assert_allclose(bands(stored), bands(plain), rtol=1e-6, atol=1e-6)


@every_tool
def test_cancelled_runs_stop(make: Maker, run: RunContext, case: Case) -> None:
    raster = make(picture()[0], "uint8")
    run.cancel()
    with pytest.raises(ToolError, match="Cancelled"):
        case.run(raster, run)


@pytest.mark.parametrize(
    "entry",
    [
        entry
        for entry in catalogue()
        if entry.category in ("Raster analysis", "Raster management")
        and entry.id in tools
    ],
    ids=lambda entry: entry.id,
)
def test_tools_fit_the_catalogue(entry: Any) -> None:
    tool = tools[entry.id]
    inputs = [p.type + ("+" if p.many else "") for p in tool.inputs]
    if entry.stage > 1:
        assert (tool.name, inputs) == (entry.name, list(entry.inputs))
        kind = tool.outputs[0].type + ("+" if tool.outputs[0].many else "")
        assert kind == entry.output
    assert len(tool.help) > 60
    if entry.stage > 1:
        assert all(param.help for param in tool.params), "a setting without help"
