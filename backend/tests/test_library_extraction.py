"""Integration: tools that extract, combine and compare layers."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import extraction
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
SQUARE = "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))"


def run(ws: Workspace, statement: str, layer: Vector) -> None:
    """Change a test layer; ``{}`` is its table."""
    text: Any = statement
    with ws.connection() as conn:
        conn.execute(sql.SQL(text).format(ws.relation(layer)))


@pytest.fixture
def layer(make_vector: MakeVector) -> Vector:
    """Points at x = 0, 1, 2 and 3."""
    return make_vector(*(f"POINT({x} 0)" for x in range(4)))


def test_by_attribute_and_expression(
    workspace: Workspace, layer: Vector, context: RunContext
) -> None:
    result = tools.extract_by_attribute(
        layer, field="value", operator="is at least", value="3", context=context
    )
    assert read_rows(workspace, result, "fid, name") == [(3, "f3"), (4, "f4")]
    result = tools.extract_by_expression(
        layer, expression="\"name\" LIKE '%2'", context=context
    )
    assert read_rows(workspace, result, "fid, name") == [(2, "f2")]
    empty = tools.extract_by_expression(layer, expression="FALSE", context=context)
    assert read_rows(workspace, empty, "fid") == []


def test_by_location_and_distance(
    workspace: Workspace, layer: Vector, make_vector: MakeVector, context: RunContext
) -> None:
    square = make_vector(SQUARE)
    result = tools.extract_by_location(layer, square, context=context)
    assert read_rows(workspace, result, "fid") == [(1,), (2,), (3,)]
    result = tools.extract_by_location(
        layer, square, relation="disjoint", context=context
    )
    assert read_rows(workspace, result, "fid") == [(4,)]
    result = tools.extract_within_distance(
        layer, make_vector("POINT(4 0)"), distance=2, context=context
    )
    assert read_rows(workspace, result, "fid") == [(3,), (4,)]


def test_by_extent(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(SQUARE, "POLYGON((3 0, 9 0, 9 2, 3 2, 3 0))", srid=3857)
    box = (-1, -1, 5, 5)
    result = tools.extract_by_extent(layer, extent=box, context=context)
    assert read_rows(workspace, result, "fid, ST_Area(geom)") == [(1, 4.0), (2, 12.0)]
    result = tools.extract_by_extent(
        layer, extent=box, completely_inside=True, context=context
    )
    assert read_rows(workspace, result, "fid") == [(1,)]


def test_by_extent_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 0)", "POINT(3 0)", srid=4326)
    extent = (0, -100, 222_639, 100)  # to 2 degrees east
    result = tools.extract_by_extent(layer, extent=extent, context=context)
    assert read_rows(workspace, result, "fid") == [(1,)]


def test_selected_features(
    workspace: Workspace, layer: Vector, context: RunContext
) -> None:
    some = dataclasses.replace(layer, fids=(2, 3))
    result = tools.extract_selected_features(some, context=context)
    assert read_rows(workspace, result, "fid") == [(2,), (3,)]
    result = tools.delete_selected_features(some, context=context)
    assert read_rows(workspace, result, "fid, name") == [(1, "f1"), (4, "f4")]
    for tool in (tools.extract_selected_features, tools.delete_selected_features):
        with pytest.raises(ToolError, match="Select features first"):
            tool(layer, context=context)


def test_truncate(workspace: Workspace, layer: Vector, context: RunContext) -> None:
    result = tools.truncate_layer(layer, context=context)
    assert read_rows(workspace, result, "fid") == []
    assert [c.name for c in workspace.columns(result)] == ["name", "value"]


@pytest.mark.parametrize(
    ("kind", "expected"), [("points", 1), ("lines", 2), ("polygons", 3)]
)
def test_by_geometry_type(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    kind: str,
    expected: int,
) -> None:
    mixed = make_vector("POINT(0 0)", "LINESTRING(0 0, 1 0)", SQUARE)
    result = tools.extract_by_geometry_type(mixed, geometry_type=kind, context=context)
    assert read_rows(workspace, result, "fid") == [(expected,)]


def test_random_extracts(
    workspace: Workspace, layer: Vector, context: RunContext
) -> None:
    result = tools.random_extract(layer, amount=3, seed=1, context=context)
    assert len(read_rows(workspace, result, "fid")) == 3
    run(workspace, "UPDATE {} SET value = mod(fid, 2)", layer)
    result = tools.random_extract_within_groups(
        layer, group_field="value", method="percent", amount=50, context=context
    )
    assert sorted(read_rows(workspace, result, "value")) == [(0.0,), (1.0,)]


@pytest.mark.parametrize(
    ("order", "keep", "expected"),
    [
        (None, "first", [1, 3]),
        (None, "last", [2, 4]),
        ("value", "first", [2, 4]),
        ("value", "last", [1, 4]),
    ],
)
def test_first_or_last_per_group(
    workspace: Workspace,
    layer: Vector,
    context: RunContext,
    order: str | None,
    keep: str,
    expected: list[int],
) -> None:
    run(
        workspace,
        "UPDATE {} SET name = CASE WHEN fid < 3 THEN 'a' ELSE 'b' END,"
        " value = CASE fid WHEN 1 THEN 9 WHEN 3 THEN NULL ELSE 5 END",
        layer,
    )
    result = tools.extract_first_or_last_per_group(
        layer, group_field="name", order_field=order, keep=keep, context=context
    )
    assert read_rows(workspace, result, "fid") == [(fid,) for fid in expected]


def test_split_by_field(
    workspace: Workspace,
    layer: Vector,
    context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run(
        workspace,
        "UPDATE {} SET value = CASE WHEN fid < 3 THEN 7.5 WHEN fid = 3 THEN 8 END",
        layer,
    )
    results = tools.split_layer_by_field(layer, field="value", context=context)
    assert [r.name for r in results] == [
        "layer 7.5",
        "layer 8",
        "layer without value",
    ]
    assert [len(read_rows(workspace, r, "fid")) for r in results] == [2, 1, 1]
    monkeypatch.setattr(extraction, "MAX_LAYERS", 3)
    with pytest.raises(ToolError, match="more than 3"):
        tools.split_layer_by_field(layer, field="name", context=context)


def test_merge(
    workspace: Workspace, layer: Vector, make_vector: MakeVector, context: RunContext
) -> None:
    other = make_vector("POINT(16 45)", srid=4326, name="50% other")
    run(workspace, "ALTER TABLE {} ALTER value TYPE text", other)
    run(workspace, 'ALTER TABLE {} RENAME name TO "extra %"', other)
    result = tools.merge_vector_layers([layer, other], context=context)
    assert result.srid == 3765
    assert [(c.name, c.type) for c in workspace.columns(result)] == [
        ("name", "text"),
        ("value", "text"),
        ("extra %", "text"),
        ("layer", "text"),
    ]
    rows = read_rows(workspace, result, "name, value, layer")
    assert len(rows) == 5
    assert (None, "1", "50% other") in rows
    with pytest.raises(ToolError, match="different types"):
        tools.merge_vector_layers([layer, make_vector(SQUARE)], context=context)


def test_append(
    workspace: Workspace, layer: Vector, make_vector: MakeVector, context: RunContext
) -> None:
    run(workspace, "ALTER TABLE {} ALTER value TYPE integer", layer)
    other = make_vector("POINT(8 0)", "POINT(9 0)")
    run(workspace, "ALTER TABLE {} ADD COLUMN extra text", other)
    result = tools.append_to_layer(layer, other, context=context)
    assert read_rows(workspace, result, "fid, name, value")[3:] == [
        (4, "f4", 4),
        (5, "f1", 1),
        (6, "f2", 2),
    ]
    assert [c.type for c in workspace.columns(result)] == ["text", "integer"]
    assert any("extra" in entry.message for entry in context.entries)
    run(workspace, "ALTER TABLE {} ALTER value TYPE text USING 'many'", other)
    with pytest.raises(ToolError):
        tools.append_to_layer(layer, other, context=context)


def test_detect_changes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    old = make_vector("POINT(0 0)", "POINT(1 0)", "POINT(2 0)", "POINT(3 0)")
    new = make_vector("POINT(0 0)", "POINT(1 0)", "POINT(2 5)", "POINT(4 0)")
    run(workspace, "UPDATE {} SET value = 20 WHERE fid = 2", new)
    run(workspace, "UPDATE {} SET name = 'f9' WHERE fid = 4", new)
    result = tools.detect_changes(old, new, key_field="name", context=context)
    rows = read_rows(workspace, result, "name, value, change, changed_fields")
    assert sorted(rows) == [
        ("f2", 20.0, "modified", "value"),
        ("f3", 3.0, "modified", "geometry"),
        ("f4", 4.0, "removed", None),
        ("f9", 4.0, "added", None),
    ]
    result = tools.detect_changes(
        old, new, key_field="name", compare_shapes=False, context=context
    )
    assert len(read_rows(workspace, result, "fid")) == 3
    run(workspace, "UPDATE {} SET name = 'f1'", new)
    with pytest.raises(ToolError, match="more than once"):
        tools.detect_changes(old, new, key_field="name", context=context)


def test_update_features(
    workspace: Workspace, layer: Vector, make_vector: MakeVector, context: RunContext
) -> None:
    updates = make_vector("POINT(50 0)", "POINT(60 0)")
    run(workspace, "UPDATE {} SET name = 'f' || fid + 2, value = 70", updates)
    result = tools.update_features_from_layer(
        layer, updates, layer_key="name", updates_key="name", context=context
    )
    columns = "fid, name, value, ST_X(ST_Centroid(geom))"
    assert read_rows(workspace, result, columns) == [
        (1, "f1", 1.0, 0.0),
        (2, "f2", 2.0, 1.0),
        (3, "f3", 70.0, 50.0),
        (4, "f4", 70.0, 60.0),
    ]
    result = tools.update_features_from_layer(
        layer,
        updates,
        layer_key="name",
        updates_key="name",
        update_shapes=False,
        context=context,
    )
    assert read_rows(workspace, result, columns)[2] == (3, "f3", 70.0, 2.0)


def test_sort(workspace: Workspace, layer: Vector, context: RunContext) -> None:
    run(workspace, "UPDATE {} SET value = NULL WHERE fid = 4", layer)
    result = tools.sort_features(layer, field="value", descending=True, context=context)
    assert read_rows(workspace, result, "fid, name") == [
        (1, "f3"),
        (2, "f2"),
        (3, "f1"),
        (4, "f4"),
    ]
