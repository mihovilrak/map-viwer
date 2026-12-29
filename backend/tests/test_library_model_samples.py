"""Integration: splitting and balancing samples, and forecasts."""

from __future__ import annotations

import collections
import dataclasses
from typing import Any

import numpy as np
import pytest
from learning_data import column_types, messages, read, table_of, train
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library import _models as m
from mapviewer.library import model_forecasts as f
from mapviewer.postgis import Workspace
from psycopg import sql

pytestmark = pytest.mark.integration
library.load()


# --- training and test


@pytest.fixture
def kinds(workspace: Workspace) -> Table:
    """40 a, 9 b, 1 c and 4 rows without a class."""
    return table_of(
        workspace,
        n=range(54),
        kind=["a"] * 40 + ["b"] * 9 + ["c"] + [None] * 4,
    )


@pytest.mark.parametrize(
    ("share", "wanted"),
    [(0.25, (10, 2, 0, 1)), (0.5, (20, 5, 0, 2)), (0.99, (39, 8, 0, 3))],
)
def test_split_by_class(
    share: float,
    wanted: tuple[int, ...],
    kinds: Table,
    workspace: Workspace,
    context: RunContext,
) -> None:
    result = tools.split_training_and_test_data(
        kinds, test_share=share, class_field="kind", seed=3, context=context
    )
    training, test = (
        read(workspace, result[name], "fid", "n", "kind")
        for name in ("training", "test")
    )
    assert sorted(training + test) == read(workspace, kinds, "fid", "n", "kind")
    counts = collections.Counter(kind for *_, kind in test)
    assert tuple(counts[k] for k in ("a", "b", "c", None)) == wanted
    assert (result["training"].name, result["test"].name) == (
        "samples training",
        "samples test",
    )


def test_split_at_random(
    kinds: Table, workspace: Workspace, context: RunContext
) -> None:
    def chosen(seed: int) -> list[int]:
        result = tools.split_training_and_test_data(
            kinds, test_share=0.5, seed=seed, context=context
        )
        return read(workspace, result["test"], "n")

    assert len(chosen(1)) == 27
    assert chosen(1) == chosen(1) != chosen(2)
    part = dataclasses.replace(kinds, fids=(1, 2, 3, 4))
    result = tools.split_training_and_test_data(part, test_share=0.5, context=context)
    both = read(workspace, result["training"], "n") + read(
        workspace, result["test"], "n"
    )
    assert sorted(both) == [0, 1, 2, 3]
    for fids in ((), (1,)):
        with pytest.raises(ToolError, match="At least two rows"):
            tools.split_training_and_test_data(
                dataclasses.replace(kinds, fids=fids), context=context
            )
    with pytest.raises(ToolError, match="share is too small"):
        tools.split_training_and_test_data(part, test_share=0.01, context=context)


def points(
    ws: Workspace, *places: tuple[float, float] | None, srid: int = 3765
) -> Vector:
    values = sql.SQL(", ").join(
        sql.SQL("({}, {}::geometry)").format(
            sql.Literal(i),
            sql.Literal(None if p is None else f"POINT({p[0]} {p[1]})"),
        )
        for i, p in enumerate(places)
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT n, 'old' AS part, ST_SetSRID(g, {}) AS geom"
            " FROM (VALUES {}) AS s(n, g)"
        ).format(sql.Literal(srid), values),
        srid=srid,
        name="points",
        keep_empty=True,
    )


def test_split_by_area(workspace: Workspace, context: RunContext) -> None:
    """Six squares of 100 m with 1 to 6 points go to three parts of seven."""
    places = [
        (500_000 + 100 * i + 10.0 * k, 5_000_050.0)
        for i in range(6)
        for k in range(i + 1)
    ]
    layer = points(workspace, *places, None)
    result = tools.split_samples_by_area(
        layer, size=100, parts=3, new_field="fold", seed=1, context=context
    )
    rows = read(workspace, result, "n", "fold")
    assert [n for n, _ in rows] == list(range(22))
    assert rows[-1][1] is None
    counts = collections.Counter(fold for _, fold in rows[:-1])
    assert counts == {1: 7, 2: 7, 3: 7}
    squares = collections.defaultdict(set)
    for (x, _), (_, fold) in zip(places, rows[:-1], strict=True):
        squares[int(x // 100)].add(fold)
    assert all(len(folds) == 1 for folds in squares.values())
    assert "6 squares; samples in each part: 7, 7, 7" in messages(context)
    with pytest.raises(ToolError, match="in only 6 areas"):
        tools.split_samples_by_area(
            layer, size=100, parts=7, new_field="x", context=context
        )
    with pytest.raises(ToolError, match='"part" already exists'):
        tools.split_samples_by_area(layer, context=context)


def test_split_by_area_in_degrees(workspace: Workspace, context: RunContext) -> None:
    """Points 0.01 degrees (788 m at 45 degrees north) apart, in UTM metres."""
    layer = points(
        workspace, *[(16.005 + 0.01 * i, 45.001) for i in range(8)], srid=4326
    )
    result = tools.split_samples_by_area(
        layer, size=1600, parts=2, new_field="p", seed=1, context=context
    )
    parts = read(workspace, result, "p")
    assert set(parts) == {1, 2}
    changes = np.count_nonzero(np.diff(parts))
    assert changes < 7
    fine = tools.split_samples_by_area(
        layer, size=500, parts=8, new_field="p", seed=1, context=context
    )
    assert sorted(read(workspace, fine, "p")) == list(range(1, 9))
    wide = points(workspace, (0, 0), (100, 0), srid=4326)
    with pytest.raises(ToolError, match="too wide"):
        tools.split_samples_by_area(wide, parts=2, new_field="p", context=context)
    with pytest.raises(ToolError, match="no features"):
        tools.split_samples_by_area(
            points(workspace, None), parts=2, new_field="p", context=context
        )


# --- balance


@pytest.mark.parametrize(
    ("method", "rows", "wanted"),
    [
        ("leave rows out", None, (1, 1, 1)),
        ("leave rows out", 5, (5, 5, 1)),
        ("repeat rows", None, (40, 40, 40)),
        ("repeat rows", 12, (12, 12, 12)),
    ],
)
def test_balance(
    method: str,
    rows: int | None,
    wanted: tuple[int, ...],
    kinds: Table,
    workspace: Workspace,
    context: RunContext,
) -> None:
    result = tools.balance_classes(
        kinds,
        class_field="kind",
        method=method,
        rows_per_class=rows,
        seed=2,
        context=context,
    )
    found = read(workspace, result, "n", "kind")
    counts = collections.Counter(kind for _, kind in found)
    assert tuple(counts[k] for k in "abc") == wanted
    assert None not in counts
    # Every row is used equally often, give or take one.
    for kind, size in (("a", 40), ("b", 9), ("c", 1)):
        times = collections.Counter(n for n, k in found if k == kind)
        assert max(times.values()) - min(times.values()) <= 1
        if sum(times.values()) >= size:
            assert len(times) == size
    fids = read(workspace, result, "fid")
    assert len(set(fids)) == len(fids)


def test_balance_keeps_shapes_and_needs_classes(
    workspace: Workspace, context: RunContext
) -> None:
    layer = points(workspace, (1, 1), (2, 2), None)
    result = tools.balance_classes(
        layer, class_field="n", method="repeat rows", rows_per_class=2, context=context
    )
    assert isinstance(result, Vector)
    assert sorted(read(workspace, result, "n")) == [0, 0, 1, 1, 2, 2]
    with pytest.raises(ToolError, match="at least two classes"):
        tools.balance_classes(layer, class_field="part", context=context)
    with pytest.raises(ToolError, match="too many rows"):
        tools.balance_classes(
            table_of(workspace, k=range(60)),
            class_field="k",
            method="repeat rows",
            rows_per_class=100_000,
            context=context,
        )


# --- forecasts


def series(ws: Workspace, values: Any, *, start: str = "2024-01-31") -> Table:
    """Store values for the last day of each month, in a mixed order."""
    listed = sql.SQL(", ").join(
        sql.SQL("({}, {}::double precision)").format(
            sql.Literal(i), sql.Literal(float(v))
        )
        for i, v in enumerate(values)
    )
    return ws.create_table(
        sql.SQL(
            "SELECT (date_trunc('month', {}::date) + (i + 1) * interval '1 month'"
            " - interval '1 day')::date AS day, v AS value FROM (VALUES {}) AS s(i, v)"
            " ORDER BY i %% 7"
        ).format(sql.Literal(start), listed),
        name="level",
    )


@pytest.mark.parametrize("method", ["trees", "straight"])
def test_a_cycle_and_a_trend_go_on(
    method: str, workspace: Workspace, context: RunContext
) -> None:
    """A cycle of 4 steps on a slope: the changes repeat exactly."""
    truth = [2.0 * i + [0, 5, -3, 1][i % 4] for i in range(68)]
    table = series(workspace, truth[:60])
    model = train(
        "train_forecast_model",
        table,
        context,
        time_field="day",
        value_field="value",
        steps_back=4,
        method=method,
    )
    quality = m.read(model).quality
    assert quality["Mean absolute error"] < 0.05 * quality["Error if nothing changes"]
    result = tools.forecast_time_series(table, model, steps=8, context=context)
    found = read(workspace, result, "day", "value", "forecast")
    np.testing.assert_allclose([v for _, v, _ in found], truth[60:], atol=0.2)
    assert [str(day) for day, *_ in found[:3]] == [
        "2029-01-31",
        "2029-02-28",
        "2029-03-31",
    ]
    assert all(flag for *_, flag in found)
    assert column_types(workspace, result) == {
        "day": "date",
        "value": "double precision",
        "forecast": "boolean",
    }
    whole = tools.forecast_time_series(
        table, model, steps=8, keep_known=True, context=context
    )
    assert len(read(workspace, whole, "value")) == 68
    assert read(workspace, whole, "value")[:60] == truth[:60]
    assert "do not have the same distance" not in messages(context)


def test_several_series(workspace: Workspace, context: RunContext) -> None:
    """Each goes on by its own slope; a short one is left out."""
    table = table_of(
        workspace,
        t=[*range(20), *range(100, 120), 1, 2],
        station=["đ"] * 20 + ["b"] * 20 + ["short"] * 2,
        v=[3.0 * i for i in range(20)] + [50.0 - i for i in range(20)] + [1.0, 2.0],
    )
    model = train(
        "train_forecast_model",
        table,
        context,
        time_field="t",
        value_field="v",
        group_field="station",
        steps_back=3,
        method="straight",
    )
    assert "1 series are too short" in messages(context)
    result = tools.forecast_time_series(table, model, steps=2, context=context)
    found = read(workspace, result, "station", "t", "v")
    assert [row[:2] for row in found] == [
        ("b", 120),
        ("b", 121),
        ("đ", 20),
        ("đ", 21),
    ]
    assert [row[2] for row in found] == pytest.approx([30, 29, 60, 63], abs=1e-3)
    assert column_types(workspace, result)["t"] == "bigint"
    assert "left out: short" in messages(context)


def test_times_and_names(workspace: Workspace, context: RunContext) -> None:
    table = workspace.create_table(
        sql.SQL(
            "SELECT '2026-03-28 22:20+00'::timestamptz + i * interval '20 minutes'"
            " AS zoned, '2026-03-28 22:20'::timestamp + i * interval '20 minutes'"
            " AS plain, i::float8 AS forecast FROM generate_series(0, 11) AS s(i)"
        )
    )
    for field, wanted in (
        ("zoned", "2026-03-29 02:20:00+00"),
        ("plain", "2026-03-29 02:20:00"),
    ):
        model = train(
            "train_forecast_model",
            table,
            context,
            time_field=field,
            value_field="forecast",
            steps_back=2,
            method="straight",
        )
        result = tools.forecast_time_series(table, model, steps=1, context=context)
        with workspace.connection() as conn:
            conn.execute("SET LOCAL TimeZone = 'UTC'")
            [(time, flag)] = conn.execute(
                sql.SQL("SELECT {}::text, forecast_2 FROM {}").format(
                    sql.Identifier(field), workspace.relation(result)
                )
            ).fetchall()
        assert (time, flag) == (wanted, True)


def test_next_times() -> None:
    def days(*texts: str) -> np.ndarray:
        return np.array(texts, "datetime64[D]").astype(int).astype(float)

    def following(times: np.ndarray, count: int = 3) -> list[str]:
        found = f.next_times(times, count, True)
        return found.astype(int).astype("datetime64[D]").astype(str).tolist()

    assert following(days("2023-10-31", "2023-11-30", "2023-12-31")) == [
        "2024-01-31",
        "2024-02-29",
        "2024-03-31",
    ]
    assert following(days("2024-01-15", "2024-04-15")) == [
        "2024-07-15",
        "2024-10-15",
        "2025-01-15",
    ]
    assert following(days("2020-02-29", "2024-02-29"), 1) == ["2028-02-29"]
    assert following(days("2023-02-01", "2024-02-01"), 1) == ["2025-02-01"]
    assert following(days("2026-01-01", "2026-01-08"), 2) == [
        "2026-01-15",
        "2026-01-22",
    ]
    # Not on the same day: the usual step.
    assert following(days("2026-01-01", "2026-02-02", "2026-03-06"), 1) == [
        "2026-04-07"
    ]
    assert f.next_times(np.array([1.0, 1.5, 2]), 2, False).tolist() == [2.5, 3]


def test_lagged_by_hand() -> None:
    x, y = f.lagged(np.array([1.0, 2, 4, 7, 11]), 2)
    assert x.tolist() == [[1, 2], [2, 3]]
    assert y.tolist() == [3, 4]


def test_forecast_problems(workspace: Workspace, context: RunContext) -> None:
    table = table_of(
        workspace, t=range(12), v=[float(i) for i in range(12)], g=["a", "b"] * 6
    )
    fine = {
        "time_field": "t",
        "value_field": "v",
        "steps_back": 2,
        "method": "straight",
    }

    def make(data: Table = table, **changes: Any) -> Any:
        return train("train_forecast_model", data, context, **{**fine, **changes})

    with pytest.raises(ToolError, match="different fields"):
        make(value_field="t")
    with pytest.raises(ToolError, match="13 values that are needed to look 11"):
        make(steps_back=11)
    twice = table_of(workspace, t=[1, 1, 2], v=[1.0, 2, 3], g=["a", "b", "a"])
    with pytest.raises(ToolError, match="occurs twice in the series;"):
        make(twice)
    with pytest.raises(ToolError, match="does not hold numbers"):
        make(value_field="g")
    empty = table_of(workspace, t=[1.0, None], v=[None, 1.0])
    with pytest.raises(ToolError, match="No row has a time and a value"):
        make(empty)
    gaps = table_of(workspace, t=[1, 2, 3, 9, 10, 11], v=[1.0, 2, 3, 4, 5, 6])
    model = make(gaps)
    assert "do not have the same distance" in messages(context)
    with pytest.raises(ToolError, match="needs a forecast model"):
        tools.forecast_time_series(
            table,
            train("train_decision_tree", table, context, class_field="g"),
            context=context,
        )
    with pytest.raises(ToolError, match=r"needs a classifier .* or a regression"):
        tools.predict_to_layer_or_table(table, model, context=context)
    other = table_of(workspace, "other", x=[1])
    with pytest.raises(ToolError, match="other does not have the field t, v"):
        tools.forecast_time_series(other, model, context=context)
    short = dataclasses.replace(table, fids=(1, 2))
    with pytest.raises(ToolError, match="no series has 3 values"):
        tools.forecast_time_series(short, model, context=context)
    # Doubling values soon have more digits than there are.
    double = table_of(workspace, t=range(20), v=[2.0**i for i in range(20)])
    model = make(double)
    with pytest.raises(ToolError, match="grows without limit"):
        tools.forecast_time_series(double, model, steps=1000, context=context)
    late = workspace.create_table(
        sql.SQL(
            "SELECT ('9990-12-31'::date + i * 365) AS t, i::float8 AS v"
            " FROM generate_series(0, 6) AS s(i)"
        )
    )
    with pytest.raises(ToolError, match="beyond the year 9999"):
        tools.forecast_time_series(late, make(late), steps=9, context=context)


def test_many_samples_of_a_forecast(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "MAX_ROWS", 20)
    table = table_of(workspace, t=range(50), v=[float(i) for i in range(50)])
    model = train(
        "train_forecast_model",
        table,
        context,
        time_field="t",
        value_field="v",
        steps_back=2,
        test_share=0,
    )
    known = m.read(model)
    assert (len(known.y), known.rows) == (20, 47)
    assert known.quality == {}
    information = tools.model_information(model, context=context)
    assert information.values["Kind of model"] == "forecast model"
