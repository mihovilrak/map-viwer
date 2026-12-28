"""Formulas of the raster calculator."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from mapviewer import ToolError
from mapviewer.library._formula import parse_formula

A = np.array([1.0, 4.0, 9.0, -7.0])
B = np.array([2.0, 2.0, 0.5, 2.0])
NAMES = {"a": "v0", "b": "v1", "red": "v2"}


def calculate(text: str) -> Any:
    formula = parse_formula(text, NAMES)
    functions = {
        name: getattr(np, name)
        for name in ("where", "sqrt", "abs", "floor", "log", "arctan2", "arcsin")
    }
    scope = {"v0": A, "v1": B, "v2": A * 10, **functions, "__builtins__": {}}
    # The text comes from the tree that was checked, not from the user.
    return eval(formula.text, scope)  # noqa: S307


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A + B * 2", A + B * 2),
        ("(a - b) / (a + b)", (A - B) / (A + B)),
        ("A / 2 ** 2", A / 4),
        ("-A ** 2", -(A**2)),
        ("A % 4", A % 4),
        ("A // 2", A // 2),
        ("1 / 2 * A", A / 2),
        ("sqrt(A * A) + pi", np.abs(A) + math.pi),
        ("(A > 3) * B", (A > 3) * B),
        ("min(A, B, 1)", np.minimum(np.minimum(A, B), 1)),
        ("max(A, 0)", np.maximum(A, 0)),
        ("where(A > 3 and B < 3, 1, 0)", (A > 3) & (B < 3)),
        ("IF(A, 1, 0)", np.ones(4)),
        ("red + 1", A * 10 + 1),
        ("round(B)", [2, 2, 1, 2]),
        ("ln(red * red) \n + atan2(B, 1)", np.log(A * A * 100) + np.arctan2(B, 1)),
    ],
)
def test_numbers(text: str, expected: Any) -> None:
    np.testing.assert_allclose(calculate(text), expected)
    assert not parse_formula(text, NAMES).condition


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A > 3", A > 3),
        ("0 < A <= 4", (A > 0) & (A <= 4)),
        ("NOT (A = 4)".replace("=", "=="), A != 4),
        ("A <> 4 OR B == 2", (A != 4) | (B == 2)),
    ],
)
def test_conditions(text: str, expected: Any) -> None:
    np.testing.assert_array_equal(calculate(text), expected)
    formula = parse_formula(text, NAMES)
    assert formula.condition


def test_names_that_are_used() -> None:
    assert parse_formula("A * 2 + red", NAMES).names == {"a", "red"}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1 + 1",
        "A +",
        "C + 1",
        "A ^ 2",
        "A = 1",
        "A | B",
        "A.real",
        "A[0]",
        "'x' + A",
        "__import__('os').system('ls')",
        "(lambda: A)()",
        "eval(A)",
        "sqrt(A, B)",
        "sqrt(x=A)",
        "where(*A)",
        "[A for A in B]",
        "A if B else 1",
        "A := 1",
        "A is B",
        "A + 1e999",
        "A + 1j",
        "A + True",
        "f'{A}'",
        "A; B",
        "v0",
        "A" + "+1" * 1500,
        "(" * 300 + "A" + ")" * 300,
        "-" * 200 + "A",
        "min(" * 12 + "A" + ", B)" * 12,
    ],
)
def test_everything_else_is_refused(text: str) -> None:
    with pytest.raises(ToolError):
        parse_formula(text, NAMES)
