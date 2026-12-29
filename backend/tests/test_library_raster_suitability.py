"""Fuzzy membership and overlay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, X, Y, file_context, log, same
from mapviewer import RunContext, ToolError, library, tools

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


VALUES = [-10, 0, 10, 20, 40, 60, NAN]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        # 0 at the lowest value -10, 1 at the highest value 60.
        ({}, [0, 1 / 7, 2 / 7, 3 / 7, 5 / 7, 1]),
        ({"zero_at": 0, "one_at": 40}, [0, 0, 0.25, 0.5, 1, 1]),
        ({"zero_at": 40, "one_at": 0}, [1, 1, 0.75, 0.5, 0, 0]),
        (
            {"zero_at": 0, "one_at": 40, "emphasis": "very"},
            [0, 0, 0.0625, 0.25, 1, 1],
        ),
        (
            {"zero_at": 0, "one_at": 40, "emphasis": "somewhat"},
            [0, 0, 0.5, np.sqrt(0.5), 1, 1],
        ),
        # Half as good for each width, by the square of the distance.
        (
            {"curve": "gaussian", "midpoint": 20, "width": 20},
            [0.5**2.25, 0.5, 0.5**0.25, 1, 0.5, 0.5**4],
        ),
        (
            {"curve": "near", "midpoint": 20, "width": 20},
            [1 / 3.25, 0.5, 0.8, 1, 0.5, 0.2],
        ),
        (
            {"curve": "small", "midpoint": 20, "steepness": 1},
            [1, 1, 1 / 1.5, 0.5, 1 / 3, 0.25],
        ),
        (
            {"curve": "large", "midpoint": 20, "steepness": 2},
            [0, 0, 0.2, 0.5, 0.8, 0.9],
        ),
        # The middle of -10 and 60 is 25, and a quarter of the range 17.5.
        (
            {"curve": "near"},
            [1 / (1 + ((v - 25) / 17.5) ** 2) for v in VALUES[:-1]],
        ),
        (
            {"curve": "large"},
            [0, 0, *(1 - 1 / (1 + (v / 25) ** 5) for v in VALUES[2:-1])],
        ),
    ],
)
def test_curves(
    make: Maker, run: RunContext, options: dict[str, Any], expected: list[float]
) -> None:
    result = tools.fuzzy_membership(make([VALUES]), **options, context=run)
    same(result, [[*expected, NAN]], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("curve", ["linear", "gaussian", "near", "large", "small"])
def test_extreme_values_stay_between_0_and_1(
    make: Maker, run: RunContext, curve: str
) -> None:
    raster = make([[-1e300, -1, 0, 1e-300, 1e300]], "float64")
    result = tools.fuzzy_membership(
        raster,
        curve=curve,
        zero_at=0,
        one_at=1,
        midpoint=1,
        width=1,
        steepness=100,
        context=run,
    )
    expected = {
        "linear": [0, 0, 0, 0, 1],
        "gaussian": [0, 0.0625, 0.5, 0.5, 0],
        "near": [0, 0.2, 0.5, 0.5, 0],
        "large": [0, 0, 0, 0, 1],
        "small": [1, 1, 1, 1, 0],
    }
    same(result, [expected[curve]], atol=1e-7)


def test_found_settings_are_in_the_log(make: Maker, run: RunContext) -> None:
    raster = make([[2, 4, 10]])
    tools.fuzzy_membership(raster, one_at=8, context=run)
    assert "2 gets 0, and 8 gets 1" in log(run)
    tools.fuzzy_membership(raster, curve="gaussian", context=run)
    assert "6 gets 1; 2 away from it is 0.5" in log(run)


@pytest.mark.parametrize(
    ("values", "options", "message"),
    [
        ([5, 5], {}, "both 5"),
        ([5, 6], {"zero_at": 3, "one_at": 3}, "both 3"),
        ([-5, 5], {"curve": "large"}, "above 0"),
        ([5, 6], {"curve": "small", "midpoint": -1}, "above 0"),
        ([5, 5], {"curve": "near"}, "enter a width above 0"),
        ([5, 6], {"curve": "gaussian", "width": 0}, "width must be above 0"),
        ([NAN, NAN], {}, "no cells with data"),
        ([5, 6], {"band": 2}, "no band 2"),
    ],
)
def test_wrong_membership(
    make: Maker,
    run: RunContext,
    values: list[float],
    options: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.fuzzy_membership(make([values]), **options, context=run)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"method": "and"}, [0.2, 0, 0, 1]),
        ({"method": "or"}, [0.8, 1, 0, 1]),
        ({"method": "product"}, [0.08, 0, 0, 1]),
        ({"method": "sum"}, [1 - 0.8 * 0.5 * 0.2, 1, 0, 1]),
        ({"method": "gamma"}, [0.92**0.9 * 0.08**0.1, 0, 0, 1]),
        ({"method": "gamma", "gamma": 0}, [0.08, 0, 0, 1]),
        ({"method": "gamma", "gamma": 1}, [0.92, 1, 0, 1]),
    ],
)
def test_overlay(
    make: Maker, run: RunContext, options: dict[str, Any], expected: list[float]
) -> None:
    rasters = [
        make([[0.2, 0, 0, 1, NAN]]),
        make([[0.5, 1, 0, 1, 1]]),
        make([[0.8, 0.5, 0, 1, 0]]),
    ]
    result = tools.fuzzy_overlay(rasters, **options, context=run)
    same(result, [[*expected, NAN]], rtol=1e-6)


def test_overlay_of_other_values(make: Maker, run: RunContext) -> None:
    good, bad = make([[0.5, 1]]), make([[0.5, 1.2]])
    with pytest.raises(ToolError, match=f"{bad.name} has the value 1.2"):
        tools.fuzzy_overlay([good, bad], context=run)
    with pytest.raises(ToolError, match="between 0 and 1"):
        tools.fuzzy_overlay([make([[-0.1]])], context=run)
    # A tiny error of rounding is no reason to stop.
    close = make([[1 + 1e-7, -1e-8]], "float64")
    same(tools.fuzzy_overlay([close], context=run), [[1, 0]])


def test_overlay_of_bands_on_other_cells(make: Maker, run: RunContext) -> None:
    first = make([[[0, 0, 0, 0]], [[1, 1, 1, 1]]])
    second = make([[[0, 0]], [[0, 1]]], size=20, corner=(X, Y))
    result = tools.fuzzy_overlay([first, second], band=2, context=run)
    same(result, [[0, 0.25, 0.75, 1]])
    result = tools.fuzzy_overlay(
        [first, second], band=2, resampling="nearest", context=run
    )
    same(result, [[0, 0, 1, 1]])
