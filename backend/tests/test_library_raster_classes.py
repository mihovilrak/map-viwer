"""Classes from rules, limits and combinations."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, brute, cells, dtype_of, file_context, log, same
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


# --- compared with the surroundings


class TestAdaptiveThreshold:
    def values(self) -> np.ndarray:
        values = np.random.default_rng(2).integers(0, 9, (14, 17)).astype(float)
        values += np.arange(17) * 3  # brighter to the east
        values[3:5, 4] = NAN
        return values

    @pytest.mark.parametrize("offset", [0, 1.5, -2])
    def test_like_a_slow_version(
        self, make: Maker, run: RunContext, offset: float
    ) -> None:
        values = self.values()
        result = tools.threshold_adaptive(
            make(values, "float64"), radius=2, offset=offset, context=run
        )
        means = brute(values, 2, lambda near, *_: near.mean())
        expected = np.where(np.isnan(values), NAN, values > means + offset + 1e-9)
        same(result, expected)

    def test_bell_curve(self, make: Maker, run: RunContext) -> None:
        values = self.values()
        result = tools.threshold_adaptive(
            make(values), radius=2, method="bell curve", context=run
        )

        def weighted(near: Any, down: Any, right: Any) -> float:
            weights = np.exp(-(down**2 + right**2) / 2)
            return float((near * weights).sum() / weights.sum())

        means = brute(values, 4, weighted)
        same(result, np.where(np.isnan(values), NAN, values > means + 1e-7))

    @pytest.mark.parametrize("method", ["mean", "bell curve"])
    @pytest.mark.parametrize("value", [0, 0.1, 255])
    def test_even_areas_are_0(
        self, make: Maker, run: RunContext, method: str, value: float
    ) -> None:
        values = np.full((9, 20), value)
        values[:, 15:] = value + 1000
        result = cells(
            tools.threshold_adaptive(make(values), radius=2, method=method, context=run)
        )
        assert not result[:, :10].any()

    def test_window_larger_than_the_raster(self, make: Maker, run: RunContext) -> None:
        result = tools.threshold_adaptive(make([[1, 2, 6]]), radius=250, context=run)
        same(result, [[0, 0, 1]])


# --- natural breaks


def variance_of(values: np.ndarray, classes: np.ndarray) -> float:
    return sum(
        ((values[classes == n] - values[classes == n].mean()) ** 2).sum()
        for n in np.unique(classes)
    )


class TestNaturalBreaks:
    def test_by_hand(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2, 2, 10, 11, 30, 255]], "uint8", nodata=255)
        result = tools.natural_breaks_slice(raster, classes=3, context=run)
        same(result, [[1, 1, 1, 2, 2, 3, NAN]])
        assert "Class 2: 6 to 20.5" in log(run)

    @pytest.mark.parametrize("classes", [2, 3, 4])
    @pytest.mark.parametrize("dtype", ["int16", "float64"])
    def test_no_other_limits_are_better(
        self, make: Maker, run: RunContext, classes: int, dtype: str
    ) -> None:
        values = np.random.default_rng(classes).gamma(2, 20, (6, 5)).round()
        result = cells(
            tools.natural_breaks_slice(
                make(values, dtype), classes=classes, context=run
            )
        )
        assert set(np.unique(result)) == set(range(1, classes + 1))
        ordered = np.unique(values)
        best = min(
            variance_of(values, np.searchsorted(limits, values, side="right"))
            for limits in itertools.combinations(ordered[1:], classes - 1)
        )
        assert variance_of(values, result) == pytest.approx(best)

    def test_many_different_values(self, make: Maker, run: RunContext) -> None:
        rng = np.random.default_rng(1)
        values = np.concatenate(
            [rng.normal(centre, 1, 3000) for centre in (0, 100, 250)]
        )
        raster = make(values.reshape(90, 100), "float64")
        result = cells(tools.natural_breaks_slice(raster, classes=3, context=run))
        np.testing.assert_array_equal(result.ravel(), np.repeat([1, 2, 3], 3000))

    def test_few_values(self, make: Maker, run: RunContext) -> None:
        result = tools.natural_breaks_slice(make([[3, 7]]), classes=5, context=run)
        same(result, [[1, 2]])
        assert "only 2 different values" in log(run)
        with pytest.raises(ToolError, match="fewer than two"):
            tools.natural_breaks_slice(make([[3, 3]]), context=run)
        with pytest.raises(ToolError, match="no cells with data"):
            tools.natural_breaks_slice(make([[NAN]]), context=run)


# --- with a database


@pytest.fixture
def rules(workspace: Workspace) -> Callable[..., Table]:
    """Create a table with the fields low, high, new and text."""

    def _rules(*rows: tuple[Any, ...]) -> Table:
        values = sql.SQL(", ").join(
            sql.SQL("({}, {}, {})").format(*map(sql.Literal, row)) for row in rows
        )
        return workspace.create_table(
            sql.SQL(
                'SELECT a::double precision AS "from %%", b::double precision AS "To",'
                " c::double precision AS new, 'x'::text AS label"
                " FROM (VALUES {}) AS s(a, b, c)"
            ).format(values)
        )

    return _rules


FIELDS: dict[str, Any] = {
    "from_field": "from %",
    "to_field": "To",
    "value_field": "new",
}


@pytest.mark.integration
class TestRules:
    def test_ranges(self, make: Maker, context: RunContext, rules: Any) -> None:
        table = rules((10, 20, 2), (None, 10, 1), (30, None, 4), (20, 25, None))
        raster = make([[-5, 9.99, 10, 20, 27, 30, 1e6, NAN]])
        result = tools.reclassify_by_layer(raster, table, **FIELDS, context=context)
        same(result, [[1, 1, 2, NAN, NAN, 4, 4, NAN]])
        assert dtype_of(result) == "uint8"
        kept = tools.reclassify_by_layer(
            raster, table, **FIELDS, other_values="keep", context=context
        )
        same(kept, [[1, 1, 2, NAN, 27, 4, 4, NAN]])

    def test_single_values(self, make: Maker, context: RunContext, rules: Any) -> None:
        table = rules((0.1, 0, 7.5), (3, 0, None), (5, 0, -1))
        options = FIELDS | {"to_field": None}
        raster = make([[0.1, 3, 5, 6, NAN]])
        result = tools.reclassify_by_layer(raster, table, **options, context=context)
        same(result, [[7.5, NAN, -1, NAN, NAN]])
        kept = tools.reclassify_by_layer(
            raster, table, **options, other_values="keep", context=context
        )
        same(kept, [[7.5, NAN, -1, 6, NAN]])

    def test_only_selected_rows(
        self, make: Maker, context: RunContext, rules: Any
    ) -> None:
        table = rules((0, 5, 1), (0, 10, 2))
        one = Table(table.table, table.name, fids=(2,))
        result = tools.reclassify_by_layer(
            make([[1, 7]]), one, **FIELDS, context=context
        )
        same(result, [[2, 2]])
        with pytest.raises(ToolError, match="0 to 5 and 0 to 10 overlap"):
            tools.reclassify_by_layer(make([[1]]), table, **FIELDS, context=context)

    @pytest.mark.parametrize(
        ("rows", "options", "message"),
        [
            ([(5, 5, 1)], {}, "from 5 to 5 is empty"),
            ([(5, 1, 1)], {}, "must be below its end"),
            ([(1, 0, 1), (1, 0, 2)], {"to_field": None}, "1 is listed twice"),
            ([(None, 0, 1)], {"to_field": None}, "no value in"),
            ([(1, 2, 1)], {"value_field": "label"}, "does not hold numbers"),
            ([(1, 2, 1)], {"value_field": "nothing"}, "nothing"),
            ([(1, 2, "inf")], {}, "infinite"),
        ],
    )
    def test_wrong_rules(
        self,
        make: Maker,
        context: RunContext,
        rules: Any,
        rows: Any,
        options: dict[str, Any],
        message: str,
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.reclassify_by_layer(
                make([[1]]), rules(*rows), **FIELDS | options, context=context
            )

    def test_no_rules(self, make: Maker, context: RunContext, rules: Any) -> None:
        table = Table(rules((1, 2, 3)).table, "Rules", fids=())
        with pytest.raises(ToolError, match="Rules has no rows"):
            tools.reclassify_by_layer(make([[1]]), table, **FIELDS, context=context)


@pytest.mark.integration
class TestCombine:
    def test_numbers_and_table(self, make: Maker, context: RunContext) -> None:
        first = make([[1, 1, 2, 2], [1, 2, 9, 1]], "uint8", nodata=9)
        second = make([[5, 5, 5, -7], [-7, NAN, 5, 5]])
        result = tools.combine_rasters([first, second], context=context)
        # Sorted: (1, -7), (1, 5), (2, -7), (2, 5).
        same(result["result"], [[2, 2, 4, 3], [1, NAN, NAN, 2]])
        fields = f"combination, {first.name}, {second.name}, cells, area"
        rows = read_rows(Workspace.of(context), result["combinations"], fields)
        assert rows == approx(
            [
                (1, 1, -7, 1, 100),
                (2, 1, 5, 3, 300),
                (3, 2, -7, 1, 100),
                (4, 2, 5, 1, 100),
            ]
        )

    def test_true_areas(self, make: Maker, context: RunContext) -> None:
        # At 60 degrees north, a cell in degrees is about half as wide as long.
        raster = make([[1], [2]], "uint8", srid=4326, corner=(15, 60.01), size=0.01)
        result = tools.combine_rasters([raster, raster], context=context)
        areas = [
            row[0]
            for row in read_rows(Workspace.of(context), result["combinations"], "area")
        ]
        assert areas == pytest.approx([1114.12 * 557.97] * 2, rel=2e-3)
        assert areas[0] < areas[1]

    def test_blocks_and_names(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dataclasses import replace

        from mapviewer.library import _stacks

        rng = np.random.default_rng(3)
        values = rng.integers(0, 3, (3, 9, 11))
        rasters = [
            replace(make(layer, "int16"), name=name)
            for layer, name in zip(values, ("area", "Š 1", "Š 1"), strict=True)
        ]
        monkeypatch.setattr(_stacks, "BLOCK", 4)
        result = tools.combine_rasters(rasters, context=context)
        rows = read_rows(
            Workspace.of(context),
            result["combinations"],
            'combination, area_2, "Š 1", "Š 1_2", cells, area',
        )
        by_values = {row[1:4]: row[0] for row in rows}
        number = cells(result["result"])
        for row, column in np.ndindex(number.shape):
            key = tuple(values[:, row, column].tolist())
            assert number[row, column] == by_values[key]
        assert sum(row[4] for row in rows) == 99

    def test_nothing_in_common(self, make: Maker, context: RunContext) -> None:
        with pytest.raises(ToolError, match="no cells in common"):
            tools.combine_rasters([make([[1, NAN]]), make([[NAN, 1]])], context=context)
        with pytest.raises(ToolError, match="At least two"):
            tools.combine_rasters([make([[1]])], context=context)

    def test_too_many(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mapviewer.library import raster_classes

        monkeypatch.setattr(raster_classes, "_COMBINATIONS", 3)
        raster = make([[1, 2, 3, 4]])
        with pytest.raises(ToolError, match="more than 3 combinations"):
            tools.combine_rasters([raster, raster], context=context)
