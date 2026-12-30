"""Expressions about points mean the same as in the attribute table."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from mapviewer import ToolError
from mapviewer.expressions import compile_condition, compile_value
from mapviewer.library._point_expressions import Expression
from mapviewer.postgis import Workspace
from psycopg import sql

NAN = math.nan
FIELDS = {
    "a": np.array([0.0, 1, -2.5, 3, NAN, 7]),
    "b": np.array([1.0, 0, 2, -3, 5, NAN]),
    "my field": np.array([10.0, 20, 30, 40, 50, 60]),
}
CONDITIONS = [
    "a > 1",
    "a >= 1 AND b < 1",
    "a = 0 OR b = 0",
    "NOT a > 1",
    "NOT (a > 1 AND b > 1)",
    "NOT NOT a > 1",
    "a <> b",
    "a != 3",
    "a IS NULL",
    "a IS NOT NULL AND b IS NULL",
    "(a > 1) IS NULL",
    "a IN (0, 3, 9)",
    "a NOT IN (0, 3)",
    "a IN (0, NULL)",
    "a NOT IN (0, NULL)",
    "a BETWEEN 0 AND 3",
    "a NOT BETWEEN 0 AND b",
    '"my field" > 25 AND a < 5',
    "TRUE",
    "NOT FALSE",
    "(a > 0) = (b > 0)",
    "NULL",
    "a > NULL",
    "a / b > 0.5",
    "a % 2 = 1",
    "CASE WHEN a > 1 THEN b > 0 ELSE b < 1 END",
    "if(a > 0, TRUE, b > 1)",
    "a > 0 AND NULL",
    "a > 0 OR NULL",
]
VALUES = [
    "a + b * 2 - 1",
    "-a",
    "- - a",
    "(a + 1) * (b - 1)",
    "a / 2",
    "a / 0",
    "7 / b",
    "b % 2",
    "a % -2",
    "a % 0",
    "abs(a) + floor(a / 2) + ceil(a / 2)",
    "round(a)",
    "round(a * 1.234, 2)",
    "round(2.675, 2)",
    "sqrt(abs(b))",
    "min(a, b, 1)",
    "max(a, b)",
    "coalesce(a, b, 0)",
    "coalesce(a, -1)",
    "CASE WHEN a > 1 THEN 10 WHEN a > 0 THEN 5 END",
    "if(a > b, a, b)",
    "to_int(a * 1.1)",
    "to_real(a)",
    "1.5e2",
    "NULL",
]


def field(name: str) -> np.ndarray[Any, Any]:
    return FIELDS[name]


def test_by_hand() -> None:
    def true(text: str) -> list[int]:
        return np.flatnonzero(
            Expression(text, FIELDS, "condition").true(field, 6)
        ).tolist()

    assert true("a > 1") == [3, 5]
    # Comparisons with an unknown value are neither true nor false.
    assert true("NOT a > 1") == [0, 1, 2]
    assert true("a > 1 OR b > 1") == [2, 3, 4, 5]
    assert true("a IS NULL") == [4]
    assert true("true") == [0, 1, 2, 3, 4, 5]
    values = Expression("a / b + 1", FIELDS, "number").values(field, 6)
    np.testing.assert_allclose(values, [1, NAN, -0.25, 0, NAN, NAN])
    np.testing.assert_allclose(
        Expression("5", FIELDS, "number").values(field, 2), [5, 5]
    )


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["condition", "number"])
def test_same_as_in_the_database(workspace: Workspace, kind: Any) -> None:
    rows = ", ".join(
        "(" + ", ".join("NULL" if math.isnan(v) else repr(float(v)) for v in row) + ")"
        for row in zip(*FIELDS.values(), strict=True)
    )
    with workspace.connection() as conn:
        for text in CONDITIONS if kind == "condition" else VALUES:
            types: Any = dict.fromkeys(FIELDS, "number")
            compiled = (
                compile_condition(text, types)
                if kind == "condition"
                else compile_value(text, types, "number")
            )
            query = sql.SQL(
                'SELECT ({})::float8 FROM (VALUES {}) AS t(a, b, "my field")'
            ).format(
                sql.SQL("({})::int").format(compiled.sql)
                if kind == "condition"
                else compiled.sql,
                sql.SQL(rows),  # ty: ignore[invalid-argument-type]
            )
            wanted = [row[0] for row in conn.execute(query, compiled.params)]
            expression = Expression(text, FIELDS, kind)
            if kind == "condition":
                found: Any = expression.true(field, 6).tolist()
                assert found == [value == 1 for value in wanted], text
            else:
                numbers = [NAN if value is None else value for value in wanted]
                np.testing.assert_allclose(
                    expression.values(field, 6), numbers, atol=1e-12, err_msg=text
                )


@pytest.mark.parametrize(
    ("text", "kind", "message"),
    [
        ("", "condition", "empty"),
        ("a >", "condition", "incomplete"),
        ("a > 1)", "condition", "expected an operator"),
        ("c > 1", "condition", 'Unknown field "c"'),
        ("A > 1", "condition", 'did you mean "a"'),
        ("a", "condition", "must be a condition"),
        ("a > 1", "number", "Expected a number"),
        ("a = 'x'", "condition", "Expected a number|only have numbers"),
        ("'x' = 'y'", "condition", "only have numbers"),
        ("a || 'x' = 'y'", "condition", "no text"),
        ("$area > 1", "condition", "not known for points"),
        ("$id", "number", "not known for points"),
        ("a LIKE 1", "condition", "no text"),
        ("length(a)", "number", r"length\(\) cannot be used for points"),
        ("year(now())", "number", "cannot be used for points"),
        ("to_int(a > 1)", "number", "cannot be used for points"),
        ("(" * 40 + "a" + ")" * 40, "number", "nested too deeply"),
        ("a" * 5000, "number", "too long"),
        ("a; import os", "condition", "Unexpected character"),
        ("__import__('os')", "number", "Unknown function"),
        ("a\0", "number", "invalid character"),
    ],
)
def test_wrong_expressions(text: str, kind: Any, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        Expression(text, FIELDS, kind)
