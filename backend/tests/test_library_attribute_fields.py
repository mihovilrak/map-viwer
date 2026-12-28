"""Integration: tools that add, calculate and convert fields."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def make_table(ws: Workspace, query: str, name: str = "table") -> Table:
    """Create a plain table from a query."""
    return ws.create_table(sql.SQL(cast(Any, query.replace("%", "%%"))), name=name)


def messages(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


PLACES = """
    SELECT * FROM (VALUES
        ('Zagreb', 'HR', 800000, '12'), ('Split', 'HR', 160000, 'x'),
        ('Graz', 'AT', 290000, ' 7.5 '), (NULL, 'AT', NULL, '')
    ) AS s(name, country, pop, code)
"""


@pytest.mark.parametrize(
    ("tool", "settings", "columns", "expected"),
    [
        (
            "field_calculator",
            {"field_name": "half", "expression": "pop / 2"},
            "half",
            [(400000,), (80000,), (145000,), (None,)],
        ),
        (
            "field_calculator",
            {"field_name": "pop", "expression": "pop / 0"},
            "pop, pg_typeof(pop)::text",
            [(None, "integer")] * 4,
        ),
        (
            "field_calculator",
            {
                "field_name": "pop",
                "expression": "1",
                "condition": "country = 'AT'",
            },
            "pop",
            [(800000,), (160000,), (1,), (1,)],
        ),
        (
            "field_calculator",
            {
                "field_name": "big",
                "expression": "pop > 200000",
                "type": "boolean",
                "condition": "country = 'HR'",
            },
            "big",
            [(True,), (False,), (None,), (None,)],
        ),
        (
            "add_field",
            {"new_field": "note", "type": "date"},
            "note, pg_typeof(note)::text",
            [(None, "date")] * 4,
        ),
        (
            "add_incremental_field",
            {"new_field": "n", "start": 10, "step": 5, "order_field": "pop"},
            "n",
            [(20,), (10,), (15,), (25,)],
        ),
        (
            "add_incremental_field",
            {"group_field": "country", "descending": True},
            "number",
            [(2,), (1,), (2,), (1,)],
        ),
        (
            "refactor_fields",
            {
                "fields": "pop: decimal; title: text = upper(name);"
                " \"a;b\" = 'x;' || country; code: integer"
            },
            'pop, title, "a;b", code, pg_typeof(code)::text',
            [
                (800000, "ZAGREB", "x;HR", 12, "bigint"),
                (160000, "SPLIT", "x;HR", None, "bigint"),
                (290000, "GRAZ", "x;AT", 8, "bigint"),
                (None, None, "x;AT", None, "bigint"),
            ],
        ),
        (
            "copy_field",
            {"field": "pop", "to_field": "code"},
            "code",
            [("800000",), ("160000",), ("290000",), (None,)],
        ),
        (
            "copy_field",
            {"field": "pop", "to_field": "pop2"},
            "pop2",
            [(800000,), (160000,), (290000,), (None,)],
        ),
    ],
)
def test_values(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    columns: str,
    expected: list[tuple[Any, ...]],
) -> None:
    result = tools[tool](make_table(workspace, PLACES), context=context, **settings)
    assert read_rows(workspace, result, columns) == expected


@pytest.mark.parametrize(
    ("tool", "settings", "names"),
    [
        ("drop_fields", {"fields": "code, name"}, ["country", "pop"]),
        ("keep_fields", {"fields": "pop, name"}, ["name", "pop"]),
        (
            "rename_fields",
            {"names": "name = country, country = name, pop = Population"},
            ["country", "name", "Population", "code"],
        ),
        ("copy_field", {"field": "pop", "to_field": "name"}, None),
        ("add_unique_id_field", {}, ["name", "country", "pop", "code", "uuid"]),
    ],
)
def test_names(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    names: list[str] | None,
) -> None:
    table = make_table(workspace, PLACES)
    result = tools[tool](table, context=context, **settings)
    found = [c.name for c in workspace.columns(result)]
    assert found == (names or [c.name for c in workspace.columns(table)])


def test_unique_ids(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, PLACES)
    result = tools.add_unique_id_field(table, context=context)
    assert len(set(read_rows(workspace, result, "uuid"))) == 4


def test_clean_field_names(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        """SELECT 1 AS "Površina (m²)", 2 AS "površina_m2", 3 AS "2020", 4 AS "Đ",
           5 AS "名", 6 AS "ok" """,
    )
    result = tools.clean_field_names(table, context=context)
    assert [c.name for c in workspace.columns(result)] == [
        "povrsina_m2",
        "povrsina_m2_2",
        "f_2020",
        "d",
        "field",
        "ok",
    ]
    result = tools.clean_field_names(table, maximum_length=10, context=context)
    assert [c.name for c in workspace.columns(result)][:2] == [
        "povrsina_m",
        "povrsina_2",
    ]


@pytest.mark.parametrize(
    ("source", "type_", "expected", "lost"),
    [
        ("text", "integer", [12, None, 8, None, None, 0], 2),
        ("text", "decimal", [12.0, None, 7.5, None, None, 0.4], 2),
        ("text", "boolean", [None, None, None, None, True, None], 4),
        ("number", "integer", [3, -3, 12345678901, None, None, 0], 1),
        ("number", "text", ["2.5", "-2.5", "12345678901", None, "NaN", "0"], 0),
        ("number", "boolean", [True, True, True, None, True, False], 0),
        ("moment", "date", ["2026-05-31", None, None, None, None, None], 0),
        ("moment", "text", ["2026-05-31 10:00:00", None, None, None, None, None], 0),
        ("iso", "date", ["2026-05-31", None, None, None, None, None], 2),
        (
            "iso",
            "datetime",
            ["2026-05-31 00:00:00", None, None, None, None, None],
            2,
        ),
        ("flag", "integer", [1, 0, None, None, None, None], 0),
        ("digits", "text", ["1.5", "2", "100", None, None, None], 0),
        ("digits", "integer", [2, 2, 100, None, None, None], 0),
    ],
)
def test_change_field_type(
    workspace: Workspace,
    context: RunContext,
    source: str,
    type_: str,
    expected: list[object],
    lost: int,
) -> None:
    table = make_table(
        workspace,
        """
        SELECT t AS "text", n::double precision AS number, m::timestamp AS moment,
            i AS iso, f::boolean AS flag, d::numeric(10, 2) AS digits FROM (VALUES
            ('12', '2.5', '2026-05-31 10:00', '2026-05-31', 'true', '1.50'),
            ('a1', '-2.5', NULL, '31.5.2026', 'false', '2'),
            (' 7.5', '12345678901', NULL, '2026-02-30', NULL, '100'),
            ('', NULL, NULL, ' ', NULL, NULL),
            ('yes', 'NaN', NULL, NULL, NULL, NULL),
            ('4e-1', '0', NULL, NULL, NULL, NULL)
        ) AS s(t, n, m, i, f, d)
        """,
    )
    result = tools.change_field_type(table, fields=source, type=type_, context=context)
    text = type_ in ("date", "datetime")
    values = read_rows(workspace, result, f'"{source}"' + ("::text" if text else ""))
    assert [v for (v,) in values] == expected
    logged = f"{lost} value" in messages(context)
    assert logged == bool(lost)


def test_layer_keeps_its_geometry(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 2)", "POINT(3 4)")
    result = tools.field_calculator(
        layer, field_name="value", expression="value * 10", context=context
    )
    assert isinstance(result, Vector)
    assert (result.srid, result.geom_type) == (3765, "MultiPoint")
    assert [c.name for c in workspace.columns(result)] == ["name", "value"]
    assert read_rows(workspace, result, "fid, value, geom") == [
        (fid, value * 10, geom)
        for fid, value, geom in read_rows(workspace, layer, "fid, value, geom")
    ]


def test_awkward_names(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, """SELECT 5 AS "50% ""x"", y" """)
    result = tools.rename_fields(
        table, names='"50% ""x"", y" = a%s {}', context=context
    )
    result = tools.copy_field(result, field="a%s {}", to_field="b%", context=context)
    assert [c.name for c in workspace.columns(result)] == ["a%s {}", "b%"]


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("field_calculator", {"field_name": "fid", "expression": "1"}, "reserved"),
        ("field_calculator", {"field_name": "x", "expression": "nope"}, "nope"),
        ("add_field", {"new_field": "pop"}, "exists"),
        ("add_field", {"new_field": " "}, "empty"),
        ("add_field", {"new_field": "x" * 64}, "too long"),
        ("drop_fields", {"fields": "nope"}, "no field"),
        ("keep_fields", {"fields": ""}, "Enter"),
        ("rename_fields", {"names": "name = pop"}, "Two fields"),
        ("rename_fields", {"names": "name"}, "old name"),
        ("refactor_fields", {"fields": "x: text"}, "expression"),
        ("refactor_fields", {"fields": "x: thing = 1"}, "Unknown type"),
        ("change_field_type", {"fields": "pop", "type": "date"}, "cannot"),
        ("copy_field", {"field": "name", "to_field": "pop"}, "cannot take"),
    ],
)
def test_errors(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_table(workspace, PLACES), context=context, **settings)
