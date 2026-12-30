"""Integration: fitting a formula to two fields."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library import table_curves
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

E = math.e


def points(
    ws: Workspace, x: Sequence[float | None], y: Sequence[float | None]
) -> Table:
    return ws.create_table(
        sql.SQL("SELECT * FROM unnest({}::float8[], {}::float8[]) AS s(x, y)").format(
            *(
                sql.Literal([None if v is None else float(v) for v in values])
                for values in (x, y)
            )
        ),
        name="t",
    )


def formula(context: RunContext) -> str:
    return next(e.message for e in context.entries if e.message.startswith("y = "))


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def value_of(text: str, x: float) -> float:
    """Calculate the formula in the log, as a user would."""
    code = text.removeprefix("y = ").replace("^", "**").replace("ln(", "log(")
    names = {n: getattr(math, n) for n in ("exp", "log", "sin", "cos")}
    return float(eval(code, {"__builtins__": {}}, {**names, "x": x}))  # noqa: S307


TRUTH: list[tuple[str, Callable[[float], float], Sequence[float]]] = [
    ("straight line", lambda x: 3 - 2 * x, range(5)),
    ("straight line", lambda x: 1e-9 * x + 1e6, range(1990, 2020)),
    ("parabola", lambda x: 4 - 3 * x + 0.5 * x * x, range(-5, 6)),
    ("cubic curve", lambda x: 1 + x - 2 * x**2 + 0.1 * x**3, range(-4, 12)),
    ("logarithm", lambda x: 5 + 2 * math.log(x), [0.1, 1, 2, 5, 40]),
    ("power", lambda x: 3 * x**0.7, [1, 2, 5, 40, 100]),
    ("power", lambda x: -20 / x**2, [0.5, 1, 2, 5]),
    ("exponential", lambda x: 7 * math.exp(0.03 * (x - 1950)), range(1950, 2021, 5)),
    ("exponential", lambda x: -2 * math.exp(-x), range(6)),
    ("exponential with a limit", lambda x: 20 - 15 * math.exp(-x / 9), range(0, 60, 4)),
    ("exponential with a limit", lambda x: 3 + math.exp(x / 4), range(12)),
    ("S-curve", lambda x: 90 / (1 + math.exp(-0.3 * (x - 1980))), range(1950, 2010, 3)),
    ("S-curve", lambda x: 5 / (1 + math.exp(2 * (x - 4))), range(10)),
    ("wave", lambda x: 11 + 9 * math.sin(2 * math.pi * (x - 4) / 12), range(36)),
    ("wave", lambda x: 1000 * math.cos(x * 5), np.linspace(0, 100, 900).tolist()),
]


@pytest.mark.parametrize(("curve", "truth", "x"), TRUTH)
def test_the_right_formula_is_found(
    workspace: Workspace,
    context: RunContext,
    curve: str,
    truth: Callable[[float], float],
    x: Sequence[float],
) -> None:
    """Exact values give the formula back, in the field and in the log."""
    y = [truth(v) for v in x]
    size = max(map(abs, y))
    result = tools.curve_fitting(
        points(workspace, x, y),
        **{"x_field": "x", "y_field": "y", "curve": curve},
        context=context,
    )
    found = read_rows(workspace, result, "fitted, difference")
    assert [v for v, _ in found] == pytest.approx(y, abs=1e-6 * size)
    assert [v for _, v in found] == pytest.approx([0] * len(y), abs=1e-6 * size)
    text = formula(context)
    # The formula is written with eight digits.
    assert [value_of(text, v) for v in x] == pytest.approx(y, abs=1e-4 * size)


def test_numbers_of_the_formula(workspace: Workspace, context: RunContext) -> None:
    tools.curve_fitting(
        points(workspace, [1, 2, 4], [3, 6, 12]),
        **{"x_field": "x", "y_field": "y", "curve": "power"},
        context=context,
    )
    numbers = [float(v) for v in re.findall(r"-?[\d.]+(?:e-?\d+)?", formula(context))]
    assert numbers == pytest.approx([3, 1])


def test_line_with_noise(workspace: Workspace, context: RunContext) -> None:
    """The example of Anscombe: y = 3.0001 + 0.5001 x, with R squared 0.6665."""
    x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    y = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
    result = tools.curve_fitting(
        points(workspace, x, y), x_field="x", y_field="y", context=context
    )
    [(first, difference)] = read_rows(workspace, result, "fitted, difference")[:1]
    assert first == pytest.approx(3.00009 + 5.00091, abs=1e-4)
    assert difference == pytest.approx(8.04 - first)
    assert "R squared: 0.666542" in log(context)
    assert "Standard deviation of the differences: 1.2366" in log(context)


def test_noise_is_smoothed(workspace: Workspace, context: RunContext) -> None:
    """No other numbers of the S-curve are better than those found."""
    x = np.arange(40.0)
    noise = np.random.default_rng(1).normal(0, 3, 40)
    y = 80 / (1 + np.exp(-0.25 * (x - 21))) + noise
    result = tools.curve_fitting(
        points(workspace, x.tolist(), y.tolist()),
        **{"x_field": "x", "y_field": "y", "curve": "S-curve"},
        context=context,
    )
    rest = np.array([d for (d,) in read_rows(workspace, result, "difference")])
    best = float(rest @ rest)
    assert best < float(noise @ noise)
    found = re.fullmatch(
        r"y = ([\d.]+) / \(1 \+ exp\(-([\d.]+) \* \(x - ([\d.]+)\)\)\)",
        formula(context),
    )
    assert found
    limit, rate, middle = map(float, found.groups())
    for change in (0.99, 1.01):
        for a, b, c in (
            (limit * change, rate, middle),
            (limit, rate * change, middle),
            (limit, rate, middle * change),
        ):
            other = y - a / (1 + np.exp(-b * (x - c)))
            assert float(other @ other) > best


def test_gaps_and_the_future(workspace: Workspace, context: RunContext) -> None:
    """Rows with x only are filled; those without x are not."""
    result = tools.curve_fitting(
        points(workspace, [1, 2, 3, None, 10, 4], [2, 4, None, 7, None, 8]),
        x_field="x",
        y_field="y",
        context=context,
    )
    assert read_rows(workspace, result, "fitted, difference") == [
        *((pytest.approx(2), pytest.approx(0)), (pytest.approx(4), pytest.approx(0))),
        *((pytest.approx(6), None), (None, None)),
        *((pytest.approx(20), None), (pytest.approx(8), pytest.approx(0, abs=1e-9))),
    ]


def test_positive_x_only(workspace: Workspace, context: RunContext) -> None:
    result = tools.curve_fitting(
        points(workspace, [0, -1, 1, E, E * E], [9, 9, 0, 1, 2]),
        **{"x_field": "x", "y_field": "y", "curve": "logarithm"},
        context=context,
    )
    found = [v for (v,) in read_rows(workspace, result, "fitted")]
    assert found[:2] == [None, None]
    assert found[2:] == pytest.approx([0, 1, 2], abs=1e-9)
    assert '2 values in "x" are not positive' in log(context)


@pytest.mark.parametrize("curve", list(table_curves._CURVES))
@pytest.mark.parametrize("y", [0, 5])
def test_constant_values(
    workspace: Workspace, context: RunContext, curve: str, y: float
) -> None:
    """A level line, for every curve; the S-curve is only level at its limit."""
    result = tools.curve_fitting(
        points(workspace, range(1, 9), [y] * 8),
        **{"x_field": "x", "y_field": "y", "curve": curve},
        context=context,
    )
    assert [v for (v,) in read_rows(workspace, result, "fitted")] == pytest.approx(
        [y] * 8, abs=0.01
    )


@pytest.mark.parametrize(
    ("x", "y", "settings", "message"),
    [
        ([1], [1], {}, "at least 2 rows with different values of x; there are 1"),
        ([1, 1], [1, 2], {}, "at least 2 rows"),
        ([], [], {}, "at least 2 rows"),
        ([1, 2, 3], [1, 2, 3], {"curve": "cubic curve"}, "at least 4 rows"),
        ([1, 2, 3], [1, 2, 3], {"curve": "wave"}, "at least 4 rows"),
        ([1, 2], [1, 2], {"curve": "S-curve"}, "at least 3 rows"),
        ([-1, -2, 3], [1, 2, 3], {"curve": "power"}, "there are 1"),
        ([1, 1e200], [1, 2], {}, "too large to calculate"),
        ([1, 2], [1, 2], {"x_field": "q"}, 'no field "q"'),
        ([1, 2], [1, 2], {"new_field": "x"}, "already exists"),
    ],
)
def test_errors(
    workspace: Workspace,
    context: RunContext,
    x: list[Any],
    y: list[Any],
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.curve_fitting(
            points(workspace, x, y),
            **{"x_field": "x", "y_field": "y", **settings},
            context=context,
        )


def test_too_many_rows(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(table_curves, "_MOST_ROWS", 2)
    with pytest.raises(ToolError, match="more than 2 rows with both"):
        tools.curve_fitting(
            points(workspace, [1, 2, 3], [1, 2, 3]),
            x_field="x",
            y_field="y",
            context=context,
        )
