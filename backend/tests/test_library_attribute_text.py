"""Integration: tools that change text and read structured values."""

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


def rows_of(values: list[str | None]) -> str:
    """Return a query with one text field ``v``."""
    cells = ", ".join(
        "(NULL)" if v is None else "('" + v.replace("'", "''") + "')" for v in values
    )
    return f"SELECT * FROM (VALUES {cells}, (NULL)) AS s(v)"  # noqa: S608


@pytest.mark.parametrize(
    ("tool", "settings", "values", "expected"),
    [
        (
            "find_and_replace",
            {"find": "a.b", "replace_with": r"\1&"},
            ["xa.bx", "axb", "A.B"],
            [r"x\1&x", "axb", "A.B"],
        ),
        (
            "find_and_replace",
            {"find": "a.(b", "replace_with": r"\1&", "ignore_case": True},
            ["xA.(Bxa.(b", "axb"],
            [r"x\1&x\1&", "axb"],
        ),
        (
            "find_and_replace",
            {"find": "ab", "replace_with": "", "whole_value": True},
            ["ab", "abc", "AB"],
            ["", "abc", "AB"],
        ),
        (
            "find_and_replace",
            {
                "find": "ab",
                "replace_with": "x",
                "whole_value": True,
                "ignore_case": True,
            },
            ["aB", "abc"],
            ["x", "abc"],
        ),
        (
            "replace_with_pattern",
            {"field": "v", "pattern": "([0-9]+)", "replace_with": r"<\1>"},
            ["a1b22", "x"],
            ["a<1>b<22>", "x"],
        ),
        (
            "replace_with_pattern",
            {"field": "v", "pattern": "[a-z]", "all_matches": False},
            ["1ab", "AB"],
            ["1b", "AB"],
        ),
        ("change_case", {}, ["novi ZAGREB", "šibenik"], ["Novi Zagreb", "Šibenik"]),
        ("change_case", {"case": "sentence case"}, ["novi ZAGREB"], ["Novi zagreb"]),
        ("change_case", {"case": "upper case"}, ["đak"], ["ĐAK"]),
        (
            "trim_spaces",
            {},
            ["  a \t b\u00a0 ", " ", "ok"],
            ["a b", "", "ok"],
        ),
        (
            "trim_spaces",
            {"repeated_spaces": False, "empty_to_null": True},
            [" a  b ", " "],
            ["a  b", None],
        ),
        (
            "pad_text",
            {"field": "v", "length": 5},
            ["42", "123456"],
            ["00042", "123456"],
        ),
        (
            "pad_text",
            {"field": "v", "length": 4, "fill_with": "ab", "side": "end"},
            ["1"],
            ["1aba"],
        ),
        (
            "extract_part_of_text",
            {"field": "v", "start": 2},
            ["čabc", "a"],
            ["abc", ""],
        ),
        (
            "extract_part_of_text",
            {"field": "v", "start": -3, "length": 2},
            ["abcde", "ab"],
            ["cd", "ab"],
        ),
        (
            "remove_accents",
            {},
            ["Čakovec Đurđevac", "Straße œuvre Łódź é"],
            ["Cakovec Durdevac", "Strasse oeuvre Lodz e"],
        ),
        (
            "text_to_number",
            {"field": "v"},
            [
                "1,250.5 m²",
                "12",
                "-3.5",
                "\u22124",
                "A-5",
                "1 234 567",
                ".5",
                "2e3 x",
                "1,23",
                "1.2.3",
                "none",
            ],
            [1250.5, 12, -3.5, -4, 5, 1234567, 0.5, 2000, None, None, None],
        ),
        (
            "text_to_number",
            {"field": "v", "decimal_separator": "comma"},
            ["1.250,5 kn", "3,14", "1.5", "2000"],
            [1250.5, 3.14, None, 2000],
        ),
    ],
)
def test_overwrites_the_field(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    values: list[str | None],
    expected: list[Any],
) -> None:
    table = make_table(workspace, rows_of(values))
    result = tools[tool](table, context=context, **settings)
    assert [c.name for c in workspace.columns(result)] == ["v"]
    found = [v for (v,) in read_rows(workspace, result, "v")]
    assert found == [*expected, None]


@pytest.mark.parametrize(
    ("tool", "settings", "values", "columns", "expected"),
    [
        (
            "extract_with_pattern",
            {"pattern": "([a-z])([0-9])", "group": 2, "match": 2},
            ["a1b2", "a1"],
            "extracted",
            [("2",), (None,), (None,)],
        ),
        (
            "extract_with_pattern",
            {"pattern": "[A-Z]+", "ignore_case": True},
            ["12ab3"],
            "extracted",
            [("ab",), (None,)],
        ),
        (
            "validate_with_pattern",
            {"pattern": "[0-9]{5}|x"},
            ["10000", "100001", "x"],
            "valid",
            [(True,), (False,), (True,), (None,)],
        ),
        ("text_length", {}, ["čž ", ""], "length", [(3,), (0,), (None,)]),
        (
            "split_text_to_fields",
            {"parts": 2},
            ["a, b", "a", "a,b,c", ","],
            "v, v_1, v_2",
            [
                ("a, b", "a", "b"),
                ("a", "a", None),
                ("a,b,c", "a", "b"),
                (",", "", ""),
                (None, None, None),
            ],
        ),
        (
            "extract_numbers_from_text",
            {"position": 2},
            ["12 of 30", "5"],
            "number",
            [(30,), (None,), (None,)],
        ),
        (
            "get_json_value",
            {"path": "a.b[1]"},
            ['{"a": {"b": [1, "x"]}}', '{"a": 1}', "{bad"],
            "json_value",
            [("x",), (None,), (None,), (None,)],
        ),
    ],
)
def test_adds_a_field(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    values: list[str | None],
    columns: str,
    expected: list[tuple[Any, ...]],
) -> None:
    table = make_table(workspace, rows_of(values))
    result = tools[tool](table, field="v", context=context, **settings)
    assert read_rows(workspace, result, columns) == expected


def test_split_text_to_rows(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(1 1)", "POINT(2 2)", "POINT(3 3)")
    layer = tools.field_calculator(
        layer,
        field_name="name",
        expression="CASE WHEN value = 1 THEN 'a; b' WHEN value = 2 THEN 'c' END",
        context=context,
    )
    result = tools.split_text_to_rows(
        layer, field="name", separator=";", context=context
    )
    assert isinstance(result, Vector)
    assert read_rows(workspace, result, "fid, name, value") == [
        (1, "a", 1),
        (2, "b", 1),
        (3, "c", 2),
        (4, None, 3),
    ]


def test_join_fields(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES ('a', 1, 1.50), ('', 2, NULL), (NULL, NULL, NULL))"
        " AS s(a, b, c)",
    )
    joined = tools.join_fields(table, fields="c, a, b", separator="-", context=context)
    assert read_rows(workspace, joined, "joined") == [("1.5-a-1",), ("2",), (None,)]
    joined = tools.join_fields(
        table, fields="a, b", separator="-", skip_empty=False, context=context
    )
    assert read_rows(workspace, joined, "joined") == [("a-1",), ("-2",), ("-",)]


def test_number_to_text(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        "SELECT * FROM (VALUES (1234567.005::numeric), (-1234.5), (12), (NULL))"
        " AS s(n)",
    )
    result = tools.number_to_text(
        table,
        field="n",
        decimal_separator="comma",
        thousands_separator="point",
        after=" m",
        context=context,
    )
    assert read_rows(workspace, result, "n") == [
        ("1.234.567,01 m",),
        ("-1.234,50 m",),
        ("12,00 m",),
        (None,),
    ]
    result = tools.number_to_text(table, field="n", decimals=0, context=context)
    assert read_rows(workspace, result, "n")[:2] == [("1234567",), ("-1235",)]


def test_expand_json_field(workspace: Workspace, context: RunContext) -> None:
    table = make_table(
        workspace,
        rows_of(
            ['{"n": 1.5, "s": "x", "b": true, "o": {"k": 1}}', '{"n": null}', "[1]"]
        ),
    )
    result = tools.expand_json_field(table, field="v", prefix="j_", context=context)
    assert [(c.name, c.type) for c in workspace.columns(result)] == [
        ("j_b", "boolean"),
        ("j_n", "double precision"),
        ("j_o", "text"),
        ("j_s", "text"),
    ]
    assert read_rows(workspace, result, "j_b, j_n, j_o, j_s") == [
        (True, 1.5, '{"k": 1}', "x"),
        (None, None, None, None),
        (None, None, None, None),
        (None, None, None, None),
    ]


def test_lists_to_rows(workspace: Workspace, context: RunContext) -> None:
    table = make_table(workspace, rows_of(['[1, "a"]', "[]", '{"a": 1}']))
    result = tools.json_list_to_rows(table, field="v", context=context)
    assert read_rows(workspace, result, "v") == [
        ("1",),
        ("a",),
        (None,),
        (None,),
        (None,),
    ]
    table = make_table(
        workspace, "SELECT * FROM (VALUES (1, ARRAY[5, 6]), (2, NULL)) AS s(id, v)"
    )
    result = tools.list_to_rows(table, field="v", context=context)
    assert read_rows(workspace, result, "id, v") == [(1, 5), (1, 6), (2, None)]


def test_unreadable_numbers_are_counted(
    workspace: Workspace, context: RunContext
) -> None:
    table = make_table(workspace, rows_of(["1", "x", "", "y"]))
    tools.text_to_number(table, field="v", context=context)
    assert "2 values" in messages(context)


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("find_and_replace", {"find": ""}, "Enter"),
        ("find_and_replace", {"find": "a", "fields": "n"}, "does not hold text"),
        ("replace_with_pattern", {"field": "v", "pattern": "("}, "regular expression"),
        ("extract_with_pattern", {"field": "v", "pattern": "[a"}, "regular expression"),
        ("split_text_to_rows", {"field": "v", "separator": ""}, "separator"),
        ("extract_part_of_text", {"field": "v", "start": 0}, "first character"),
        ("get_json_value", {"field": "v", "path": "a["}, "valid path"),
        ("list_to_rows", {"field": "v"}, "not a list"),
        ("expand_json_field", {"field": "v"}, "no JSON"),
        (
            "number_to_text",
            {
                "field": "n",
                "decimal_separator": "point",
                "thousands_separator": "point",
            },
            "different",
        ),
    ],
)
def test_errors(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    table = make_table(workspace, "SELECT 'a'::text AS v, 1 AS n")
    with pytest.raises(ToolError, match=message):
        tools[tool](table, context=context, **settings)


def test_text_length_counts_characters(
    workspace: Workspace, context: RunContext
) -> None:
    """Characters of Unicode and not bytes; spaces count, and NULL has no length."""
    values = ["", " a ", "č", "c\u030c", "Straße", "😀", "שלום", "a\nb", None]
    result = tools.text_length(
        make_table(workspace, rows_of(values)), field="v", context=context
    )
    assert [n for (n,) in read_rows(workspace, result, "length")] == [
        *(0, 3, 1, 2, 6, 1, 4, 3, None, None),
    ]
    numbers = make_table(workspace, "SELECT -12.50::numeric AS v, true AS b")
    for field, length in (("v", 5), ("b", 4)):  # -12.5 and true
        result = tools.text_length(numbers, field=field, context=context)
        assert read_rows(workspace, result, "length") == [(length,)]


def test_json_list_to_rows_of_a_layer(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Items of all types, with the geometry and the other fields repeated."""
    points = make_vector("POINT(1 2)", "POINT(3 4)", "POINT(5 6)")
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT t.fid, geom, name, l AS list FROM {} AS t JOIN (VALUES"
            " (1, '[\"č\", 1.50, null, true, {{\"a\": [1]}}, []]'), (2, '[]'),"
            " (3, '{{\"a\": 1}}')) AS s(fid, l) USING (fid)"
        ).format(workspace.relation(points)),
        srid=points.srid,
    )
    result = tools.json_list_to_rows(layer, field="list", context=context)
    assert read_rows(workspace, result, "fid, name, list, ST_X(ST_Centroid(geom))") == [
        *((1, "f1", "č", 1), (2, "f1", "1.50", 1), (3, "f1", None, 1)),
        *((4, "f1", "true", 1), (5, "f1", '{"a": [1]}', 1), (6, "f1", "[]", 1)),
        *((7, "f2", None, 3), (8, "f3", None, 5)),
    ]
    assert result.srid == 3765
