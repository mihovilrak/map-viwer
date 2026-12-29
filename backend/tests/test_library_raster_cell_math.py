"""Simple calculations with the cells of rasters."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import (
    NAN,
    Maker,
    X,
    Y,
    bands,
    cells,
    dtype_of,
    file_context,
    log,
    same,
)
from mapviewer import RunContext, ToolError, library, tools

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


class TestRatio:
    def test_values_zero_and_empty(self, make: Maker, run: RunContext) -> None:
        first = make([[6, 1, 0, NAN, 5]])
        second = make([[4, 0, 0, 2, 255]], "uint8", nodata=255)
        result = tools.raster_ratio(first, second, context=run)
        same(result, [[1.5, NAN, NAN, NAN, NAN]])
        assert "2 cells are empty now" in log(run)

    def test_factor_and_bands(self, make: Maker, run: RunContext) -> None:
        raster = make([[[8]], [[2]]], "uint8")
        options: dict[str, Any] = {"band": 2, "divide_by_band": 1, "factor": 100}
        same(tools.raster_ratio(raster, raster, **options, context=run), [[25]])
        with pytest.raises(ToolError, match="no band 3"):
            tools.raster_ratio(raster, raster, divide_by_band=3, context=run)

    def test_another_grid(self, make: Maker, run: RunContext) -> None:
        first = make([[8, 8, 8, 8]])
        coarse = make([[2, 4]], size=20, corner=(X, Y))
        nearest = tools.raster_ratio(first, coarse, resampling="nearest", context=run)
        same(nearest, [[4, 4, 2, 2]])
        smooth = tools.raster_ratio(first, coarse, context=run)
        # Between the centres at 10 m and 30 m, 2 becomes 4: 2.5 and 3.5.
        same(smooth, [[4, 8 / 2.5, 8 / 3.5, 2]], rtol=1e-6)
        assert "bilinear" in log(run)

    def test_too_large_is_empty(self, make: Maker, run: RunContext) -> None:
        result = tools.raster_ratio(make([[1e30, 1]]), make([[1e-30, 1]]), context=run)
        same(result, [[NAN, 1]])


class TestLogic:
    """All nine combinations of true, false and empty."""

    first = (1, 1, 1, 0, 0, 0, 9, 9, 9)
    second = (5, 0, 9, 5, 0, 9, 5, 0, 9)

    @pytest.mark.parametrize(
        ("id_", "empty_is_false", "expected"),
        [
            ("logical_and", False, [1, 0, NAN, 0, 0, 0, NAN, 0, NAN]),
            ("logical_and", True, [1, 0, 0, 0, 0, 0, 0, 0, 0]),
            ("logical_or", False, [1, 1, 1, 1, 0, NAN, 1, NAN, NAN]),
            ("logical_or", True, [1, 1, 1, 1, 0, 0, 1, 0, 0]),
        ],
    )
    def test_truth_table(
        self,
        make: Maker,
        run: RunContext,
        id_: str,
        empty_is_false: bool,
        expected: list[float],
    ) -> None:
        rasters = [
            make([self.first], "uint8", nodata=9),
            make([self.second], "uint8", nodata=9),
        ]
        result = tools[id_](rasters, empty_is_false=empty_is_false, context=run)
        same(result, [expected])
        assert dtype_of(result) == "uint8"

    def test_decimals_and_negative_numbers_are_true(
        self, make: Maker, run: RunContext
    ) -> None:
        raster = make([[-1, 0.001, 0, -0.0]])
        same(tools.logical_and([raster], context=run), [[1, 1, 0, 0]])

    def test_three_rasters_and_bands(self, make: Maker, run: RunContext) -> None:
        def two(*second: int) -> Any:
            return make([[[0, 0]], [second]], "int16")

        rasters = [two(1, 1), two(1, 0), two(-1, 1)]
        same(tools.logical_and(rasters, band=2, context=run), [[1, 0]])
        same(tools.logical_or(rasters, band=1, context=run), [[0, 0]])

    def test_outside_of_the_second_raster(self, make: Maker, run: RunContext) -> None:
        rasters = [make([[1, 1]], "uint8"), make([[1]], "uint8")]
        same(tools.logical_and(rasters, context=run), [[1, NAN]])


class TestRound:
    @pytest.mark.parametrize(
        ("method", "decimals", "expected"),
        [
            ("nearest", 0, [2, 3, -3, -2, 0, 1235]),
            ("down", 0, [2, 2, -3, -3, 0, 1234]),
            ("up", 0, [3, 3, -2, -2, 1, 1235]),
            ("towards zero", 0, [2, 2, -2, -2, 0, 1234]),
            ("nearest", 1, [2.4, 2.5, -2.5, -2.4, 0.3, 1234.6]),
            ("up", 1, [2.4, 2.5, -2.5, -2.4, 0.3, 1234.6]),
            ("nearest", -2, [0, 0, 0, 0, 0, 1200]),
            ("up", -2, [100, 100, 0, 0, 100, 1300]),
        ],
    )
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_methods(
        self,
        make: Maker,
        run: RunContext,
        method: str,
        decimals: int,
        expected: list[float],
        dtype: str,
    ) -> None:
        # 0.3 is more than 0.3 in 32 bit: "up" must not make 0.4 of it.
        raster = make([[2.4, 2.5, -2.5, -2.4, 0.3, 1234.6]], dtype)
        result = tools.round_raster(
            raster, method=method, decimals=decimals, context=run
        )
        same(result, [expected], rtol=1e-6)
        assert not np.signbit(cells(result)[cells(result) == 0]).any()

    @pytest.mark.parametrize("decimals", [-9, -1, 0, 4, 9])
    def test_like_decimal_arithmetic(
        self, make: Maker, run: RunContext, decimals: int
    ) -> None:
        from decimal import ROUND_HALF_UP, Decimal

        values = np.random.default_rng(3).normal(0, 1e4, (5, 7)).round(5)
        step = Decimal(1).scaleb(-decimals)
        expected = [
            [
                float(Decimal(str(v)).quantize(step, ROUND_HALF_UP))
                if decimals >= 0
                else float((Decimal(str(v)) / step).quantize(1, ROUND_HALF_UP) * step)
                for v in row
            ]
            for row in values.tolist()
        ]
        result = tools.round_raster(
            make(values, "float64"), decimals=decimals, context=run
        )
        same(result, expected, rtol=1e-12)

    def test_whole_numbers_grow(self, make: Maker, run: RunContext) -> None:
        raster = make([[255, 0, 4, 9]], "uint8", nodata=9)
        result = tools.round_raster(raster, decimals=-1, context=run)
        same(result, [[260, 0, 0, NAN]])
        same(tools.round_raster(raster, decimals=2, context=run), [[255, 0, 4, NAN]])

    def test_huge_numbers_stay(self, make: Maker, run: RunContext) -> None:
        raster = make([[1e308, -1e308, 3e20]], "float64")
        result = tools.round_raster(raster, decimals=9, context=run)
        same(result, [[1e308, -1e308, 3e20]])


def test_absolute_value(make: Maker, run: RunContext) -> None:
    raster = make([[-128, 127, 0, 5]], "int8", nodata=5)
    same(tools.absolute_value(raster, context=run), [[128, 127, 0, NAN]])
    lowest = tools.absolute_value(make([[-32768, 1]], "int16"), context=run)
    same(lowest, [[32768, 1]])
    lowest = tools.absolute_value(make([[-(2**31), 1]], "int32"), context=run)
    same(lowest, [[2**31, 1]])
    result = tools.absolute_value(make([[7, 255]], "uint8", nodata=255), context=run)
    same(result, [[7, NAN]])
    assert dtype_of(result) == "uint8"
    two = tools.absolute_value(make([[[-1.5, NAN]], [[2, -0.0]]]), context=run)
    np.testing.assert_array_equal(bands(two), [[[1.5, NAN]], [[2, 0]]])


@pytest.mark.parametrize(
    ("base", "values", "expected"),
    [
        ("natural", [1, math.e, 0, -3], [0, 1, NAN, NAN]),
        ("10", [1, 1000, 0.01, 0], [0, 3, -2, NAN]),
        ("2", [1, 8, 0.5, -1], [0, 3, -1, NAN]),
    ],
)
def test_logarithm(
    make: Maker, run: RunContext, base: str, values: Any, expected: Any
) -> None:
    result = tools.logarithm_of_raster(make([values]), base=base, context=run)
    same(result, [expected], atol=1e-6)
    lost = np.isnan(expected).sum()
    assert f"{lost} cells are empty now" in log(run)


def test_logarithm_of_counts(make: Maker, run: RunContext) -> None:
    raster = make([[0, 9, 255]], "uint8", nodata=255)
    result = tools.logarithm_of_raster(raster, base="10", add=1, context=run)
    same(result, [[0, 1, NAN]])
    # Empty cells were empty before; nothing was lost.
    assert "empty now" not in log(run)


def test_square_root(make: Maker, run: RunContext) -> None:
    raster = make([[0, 2, 144, -4, 99]], "int16", nodata=99)
    result = tools.square_root_of_raster(raster, context=run)
    same(result, [[0, math.sqrt(2), 12, NAN, NAN]], rtol=1e-6)
    assert "1 cells are empty now" in log(run)


@pytest.mark.parametrize(
    ("function", "unit", "values", "expected"),
    [
        ("sine", "degrees", [0, 30, 90, 180, -90, 390], [0, 0.5, 1, 0, -1, 0.5]),
        ("cosine", "degrees", [0, 60, 90, 180, 270], [1, 0.5, 0, -1, 0]),
        ("tangent", "degrees", [0, 45, -45, 90, 270], [0, 1, -1, NAN, NAN]),
        ("sine", "radians", [0, math.pi / 6, math.pi / 2], [0, 0.5, 1]),
        ("cosine", "radians", [0, math.pi / 3, math.pi], [1, 0.5, -1]),
        ("tangent", "radians", [0, math.pi / 4], [0, 1]),
        ("arcsine", "degrees", [0, 0.5, -1, 1.001], [0, 30, -90, NAN]),
        ("arccosine", "degrees", [0, 0.5, -1, -2], [90, 60, 180, NAN]),
        ("arctangent", "degrees", [0, 1, -1e30], [0, 45, -90]),
        ("arcsine", "radians", [1, 0], [math.pi / 2, 0]),
        ("arccosine", "radians", [1, 0], [0, math.pi / 2]),
        ("arctangent", "radians", [1, 0], [math.pi / 4, 0]),
    ],
)
def test_trigonometry(
    make: Maker, run: RunContext, function: str, unit: str, values: Any, expected: Any
) -> None:
    result = tools.trigonometric_function(
        make([[*values, NAN]], "float64"), function=function, unit=unit, context=run
    )
    same(result, [[*expected, NAN]], atol=1e-12)
    assert ("empty now" in log(run)) == (NAN in expected)


def test_exact_zeros(make: Maker, run: RunContext) -> None:
    raster = make([[180, 360, -180]], "int16")
    result = tools.trigonometric_function(raster, function="sine", context=run)
    np.testing.assert_array_equal(np.abs(cells(result)), [[0, 0, 0]])
