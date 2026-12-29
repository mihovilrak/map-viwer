"""Integration: tools that select features."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, Selection, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
FIVE = [f"POINT({x} 0)" for x in range(5)]


@pytest.fixture
def layer(workspace: Workspace, make_vector: MakeVector) -> Vector:
    """Five points at x = 0 to 4 with the values 1, 2, 3, 3 and none."""
    data = make_vector(*FIVE)
    statements: list[Any] = [
        "ALTER TABLE {} ADD COLUMN day date DEFAULT '2026-05-01',"
        " ADD COLUMN done boolean",
        "UPDATE {} SET done = fid < 3,"
        " value = CASE fid WHEN 4 THEN 3 WHEN 5 THEN NULL ELSE value END,"
        " name = CASE fid WHEN 5 THEN '' WHEN 4 THEN 'F%' ELSE name END",
    ]
    with workspace.connection() as conn:
        for statement in statements:
            conn.execute(sql.SQL(statement).format(workspace.relation(data)))
    return dataclasses.replace(data, layer_id="stored")


@pytest.mark.parametrize(
    ("field", "operator", "value", "expected"),
    [
        ("value", "equals", "3", [3, 4]),
        ("value", "is not", "3", [1, 2]),
        ("value", "is greater than", " 1.5 ", [2, 3, 4]),
        ("value", "is at least", "2", [2, 3, 4]),
        ("value", "is less than", "2", [1]),
        ("value", "is at most", "2", [1, 2]),
        ("value", "is empty", "", [5]),
        ("value", "is not empty", "", [1, 2, 3, 4]),
        ("name", "equals", "f1", [1]),
        ("name", "contains", "%", [4]),
        ("name", "starts with", "f", [1, 2, 3]),
        ("name", "ends with", "2", [2]),
        ("name", "is empty", "", [5]),
        ("day", "equals", "2026-05-01", [1, 2, 3, 4, 5]),
        ("day", "is less than", "2026-05-01", []),
        ("done", "equals", "true", [1, 2]),
    ],
)
def test_by_attribute(
    layer: Vector,
    context: RunContext,
    field: str,
    operator: str,
    value: str,
    expected: list[int],
) -> None:
    result = tools.select_by_attribute(
        layer, field=field, operator=operator, value=value, context=context
    )
    assert result == Selection("stored", expected)


def test_by_attribute_without_case(layer: Vector, context: RunContext) -> None:
    result = tools.select_by_attribute(
        layer,
        field="name",
        operator="starts with",
        value="F",
        match_case=False,
        context=context,
    )
    assert result.fids == [1, 2, 3, 4]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("value", "many", "needs a number"),
        ("value", "nan", "needs a number"),
        ("day", "yesterday", "needs a date"),
        ("done", "maybe", "true or false"),
        ("missing", "1", "no field"),
    ],
)
def test_values_that_do_not_fit(
    layer: Vector, context: RunContext, field: str, value: str, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.select_by_attribute(layer, field=field, value=value, context=context)


def test_by_expression(layer: Vector, context: RunContext) -> None:
    result = tools.select_by_expression(
        layer, expression='"value" > 1 AND "name" LIKE \'f%\'', context=context
    )
    assert result.fids == [2, 3]
    assert "2 of 5 features selected" in [e.message for e in context.entries]


@pytest.mark.parametrize(
    ("relation", "expected"),
    [
        ("intersects", [1, 2, 3]),
        ("within", [2]),
        ("touches", [1, 3]),
        ("disjoint", [4, 5]),
        ("contains", []),
    ],
)
def test_by_location(
    layer: Vector,
    make_vector: MakeVector,
    context: RunContext,
    relation: str,
    expected: list[int],
) -> None:
    other = make_vector(
        "POLYGON((0 -1, 2 -1, 2 1, 0 1, 0 -1))",
        "POLYGON((50 50, 51 50, 51 51, 50 51, 50 50))",
    )
    result = tools.select_by_location(layer, other, relation=relation, context=context)
    assert result.fids == expected


def test_by_location_in_the_same_layer(
    make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(0 0)", "POINT(1 1)")
    assert tools.select_by_location(layer, layer, context=context).fids == [1, 2]


def test_within_distance(
    layer: Vector, make_vector: MakeVector, context: RunContext
) -> None:
    other = make_vector("POINT(0 3)")
    result = tools.select_within_distance(layer, other, distance=3.5, context=context)
    assert result.fids == [1, 2]


def test_within_distance_in_degrees(
    make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(10 60)", "POINT(12 60)", "POINT(10 62)", srid=4326)
    other = make_vector("POINT(10 60)", srid=4326)
    result = tools.select_within_distance(
        layer, other, distance=150_000, context=context
    )
    assert result.fids == [1, 2]


def test_duplicates(layer: Vector, context: RunContext) -> None:
    assert tools.select_duplicates(layer, fields="value", context=context).fids == [4]
    result = tools.select_duplicates(
        layer, fields="value", select="all copies", context=context
    )
    assert result.fids == [3, 4]
    result = tools.select_duplicates(layer, fields="value, name", context=context)
    assert result.fids == []


def test_random_sample(layer: Vector, context: RunContext) -> None:
    first = tools.select_by_random_sample(layer, amount=3, seed=7, context=context)
    again = tools.select_by_random_sample(layer, amount=3, seed=7, context=context)
    assert first == again
    assert len(first.fids) == 3
    share = tools.select_by_random_sample(
        layer, method="percent", amount=40, context=context
    )
    assert len(share.fids) == 2
    assert any(entry.message.startswith("Seed: ") for entry in context.entries)
    with pytest.raises(ToolError, match="100"):
        tools.select_by_random_sample(
            layer, method="percent", amount=101, context=context
        )


def test_random_within_groups(
    workspace: Workspace, layer: Vector, context: RunContext
) -> None:
    result = tools.random_selection_within_groups(
        layer, group_field="done", amount=1, context=context
    )
    chosen = dataclasses.replace(layer, fids=tuple(result.fids))
    assert sorted(read_rows(workspace, chosen, "done")) == [(False,), (True,)]


def test_minimum_and_maximum(layer: Vector, context: RunContext) -> None:
    result = tools.select_minimum_or_maximum(layer, field="value", context=context)
    assert result.fids == [3, 4]
    result = tools.select_minimum_or_maximum(
        layer, field="value", value="minimum", group_field="done", context=context
    )
    assert result.fids == [1, 3, 4]


def test_invert(layer: Vector, context: RunContext) -> None:
    some = dataclasses.replace(layer, fids=(1, 2))
    assert tools.invert_selection(some, context=context).fids == [3, 4, 5]
    assert tools.invert_selection(layer, context=context).fids == [1, 2, 3, 4, 5]


def test_only_selected_features_are_searched(
    layer: Vector, context: RunContext
) -> None:
    some = dataclasses.replace(layer, fids=(1, 4))
    result = tools.select_by_attribute(some, field="value", value="3", context=context)
    assert result.fids == [4]
