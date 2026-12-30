"""Integration: fingerprints, addresses, and several values in one field."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, cast

import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library import attribute_structures
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()


def make(ws: Workspace, query: str, **params: Any) -> Table:
    return ws.create_table(sql.SQL(cast(Any, query)), params, name="t")


def of_texts(ws: Workspace, *values: str | None) -> Table:
    """Return a table with one text field ``v``."""
    return make(
        ws,
        "SELECT n::integer AS fid, v FROM unnest(%(v)s::text[])"
        " WITH ORDINALITY AS s(v, n)",
        v=list(values),
    )


def column(ws: Workspace, data: Table, name: str) -> list[Any]:
    return [v for (v,) in read_rows(ws, data, name)]


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


# --- fingerprints


@pytest.mark.parametrize(("method", "name"), [("MD5", "md5"), ("SHA-256", "sha256")])
def test_hash_of_one_field(
    workspace: Workspace, context: RunContext, method: str, name: str
) -> None:
    """The same as other programs calculate; empty text has one, NULL has none."""
    values = ["abc", "Čakovec 😀", "", None, " abc", "ab\\c%s"]
    result = tools.hash_values(
        of_texts(workspace, *values), fields="v", method=method, context=context
    )
    assert column(workspace, result, "hash") == [
        None if v is None else hashlib.new(name, v.encode()).hexdigest() for v in values
    ]


def test_hash_of_several_fields(workspace: Workspace, context: RunContext) -> None:
    """Values do not run into each other, and NULL is not an empty text."""
    table = make(
        workspace,
        "SELECT * FROM (VALUES ('a', 'bc', 1.50), ('ab', 'c', 1.5), ('a', 'bc', 1.5),"
        " ('a', NULL, 1), ('a', '', 1), ('a\",\"b', '', 1), (NULL, NULL, NULL))"
        " AS s(x, y, z)",
    )
    result = tools.hash_values(table, context=context)
    found = column(workspace, result, "hash")
    assert found[0] == hashlib.md5(b'["a","bc","1.5"]').hexdigest()  # noqa: S324
    assert found[2] == found[0]  # 1.50 and 1.5 are the same number
    assert len(set(found)) == 6
    assert None not in found
    only = tools.hash_values(table, fields="x, y", context=context)
    assert column(workspace, only, "hash")[0] != found[0]


def test_hash_with_the_geometry(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(0 0)", "POINT(0 0.001)", "POINT EMPTY")
    for with_geometry, different in ((False, 1), (True, 2)):
        same = tools.keep_fields(
            tools.field_calculator(
                layer, field_name="k", expression="1", context=context
            ),
            fields="k",
            context=context,
        )
        result = tools.hash_values(same, with_geometry=with_geometry, context=context)
        found = column(workspace, result, "hash")
        assert len(set(found)) == different
        assert found[0] == found[1]
    with pytest.raises(ToolError, match="has no geometry"):
        tools.hash_values(of_texts(workspace, "a"), with_geometry=True, context=context)


# --- addresses

PARTS = (
    "SELECT * FROM (VALUES ('Ilica', '10', '10000', 'Zagreb', 'Hrvatska'),"
    " (' Ilica ', NULL, '', 'Zagreb', NULL), (NULL, '5', '49217', 'Žutnica', NULL),"
    " ('', '5', '49217', NULL, 'HR'), (NULL, '5', NULL, ' ', NULL))"
    " AS s(st, nr, pc, ci, co)"
)
ALL = {
    **{"street_field": "st", "number_field": "nr", "postcode_field": "pc"},
    **{"city_field": "ci", "country_field": "co"},
}
SECOND = "10 High Street, London N1 9GU"


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            ALL,
            [
                "Ilica 10, 10000 Zagreb, Hrvatska",
                "Ilica, Zagreb",
                "49217 Žutnica 5",
                "49217, HR",
                None,
            ],
        ),
        (
            {**ALL, "style": SECOND},
            [
                "10 Ilica, Zagreb 10000, Hrvatska",
                "Ilica, Zagreb",
                "5 Žutnica 49217",
                "49217, HR",
                None,
            ],
        ),
        (
            {**ALL, "lines": "several lines"},
            [
                "Ilica 10\n10000 Zagreb\nHrvatska",
                "Ilica\nZagreb",
                "49217 Žutnica 5",
                "49217\nHR",
                None,
            ],
        ),
        ({"city_field": "ci"}, ["Zagreb", "Zagreb", "Žutnica", None, None]),
        ({"number_field": "nr"}, [None] * 5),
    ],
)
def test_format_address(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    expected: list[Any],
) -> None:
    result = tools.format_address(make(workspace, PARTS), **settings, context=context)
    assert column(workspace, result, "address") == expected


def test_address_with_numbers(workspace: Workspace, context: RunContext) -> None:
    table = make(workspace, "SELECT 'Ulica 100%%' AS s, 7 AS n, 'x' AS address")
    result = tools.format_address(
        table, street_field="s", number_field="n", new_field="adr", context=context
    )
    assert column(workspace, result, "adr") == ["Ulica 100% 7"]


# --- JSON

VALUES = (
    "SELECT * FROM (VALUES ('a \"b\" č', 1.5::float8, 3, true, date '2024-02-29',"
    " ARRAY['x', NULL]), (NULL, 'NaN', NULL, NULL, NULL, NULL))"
    ' AS s("naziv %%", x, n, b, d, l)'
)


def test_fields_to_json(workspace: Workspace, context: RunContext) -> None:
    result = tools.fields_to_json(make(workspace, VALUES), context=context)
    first, second = (json.loads(v) for v in column(workspace, result, "json"))
    assert first == {
        **{"naziv %": 'a "b" č', "x": 1.5, "n": 3, "b": True, "d": "2024-02-29"},
        "l": ["x", None],
    }
    assert list(first) == ["naziv %", "x", "n", "b", "d", "l"]
    assert second == dict.fromkeys(first)


def test_fields_to_json_choices(workspace: Workspace, context: RunContext) -> None:
    result = tools.fields_to_json(
        make(workspace, VALUES),
        **{"fields": "n, x", "skip_empty": True, "drop_original": True},
        **{"new_field": "x"},
        context=context,
    )
    assert [c.name for c in workspace.columns(result)] == [
        "naziv %",
        "x",
        "b",
        "d",
        "l",
    ]
    found = column(workspace, result, "x")
    assert [json.loads(v) for v in found] == [{"n": 3, "x": 1.5}, {}]
    assert list(json.loads(found[0])) == ["n", "x"]


def test_there_and_back(workspace: Workspace, context: RunContext) -> None:
    packed = tools.fields_to_json(
        make(workspace, VALUES), drop_original=True, context=context
    )
    result = tools.expand_json_field(packed, field="json", context=context)
    assert read_rows(workspace, result, '"naziv %", x, n, b, d')[0] == (
        *('a "b" č', 1.5, 3, True, "2024-02-29"),
    )


def test_many_fields(workspace: Workspace, context: RunContext) -> None:
    """More than the 100 values that a function of PostgreSQL takes."""
    names = ", ".join(f"{i} AS f{i}" for i in range(150))
    result = tools.fields_to_json(make(workspace, f"SELECT {names}"), context=context)
    assert json.loads(column(workspace, result, "json")[0]) == {
        f"f{i}": i for i in range(150)
    }


# --- keys and values


def test_expand_hstore_field(workspace: Workspace, context: RunContext) -> None:
    table = of_texts(
        workspace,
        '"surface"=>"gravel","lanes"=>"2"',
        '"surface"=>"asphalt", "name:hr"=>"Šetalište \\"A\\" \\\\ B, 5=>6"',
        '"lanes"=>NULL,"note"=>"NULL"',
        "lanes=>3, note=>null",
        '"lanes"=>""',
        "",
        "no keys here",
        None,
    )
    result = tools.expand_hstore_field(table, field="v", context=context)
    assert [c.name for c in workspace.columns(result)] == [
        *("lanes", "name:hr", "note", "surface"),
    ]
    assert read_rows(workspace, result, 'fid, surface, lanes, note, "name:hr"') == [
        (1, "gravel", "2", None, None),
        (2, "asphalt", None, None, 'Šetalište "A" \\ B, 5=>6'),
        (3, None, None, "NULL", None),
        (4, None, "3", None, None),
        (5, None, "", None, None),
        (6, None, None, None, None),
        (7, None, None, None, None),
        (8, None, None, None, None),
    ]
    assert '1 value in "v" hold no keys' in log(context)


def test_as_the_extension_writes_it(workspace: Workspace, context: RunContext) -> None:
    """Texts made by PostgreSQL itself, with every special character."""
    pairs = {'a"b': "\\", "=>": ",", "č ž": "%s", "": "x", "fid": "1", "v": "2"}
    with workspace.pool.connection() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS hstore")
        row = conn.execute(
            "SELECT hstore(%s::text[], %s::text[])::text",
            (list(pairs), list(pairs.values())),
        ).fetchone()
        conn.rollback()
    assert row is not None
    result = tools.expand_hstore_field(
        of_texts(workspace, row[0]), field="v", keep_field=True, context=context
    )
    with workspace.connection() as conn:
        cursor = conn.execute(
            sql.SQL("SELECT * FROM {}").format(workspace.relation(result))
        )
        [values] = cursor.fetchall()
        found = dict(
            zip([c.name for c in cursor.description or []], values, strict=True)
        )
    assert found == {
        **{"fid": 1, "v": row[0], 'a"b': "\\", "=>": ",", "č ž": "%s"},
        **{"(empty)": "x", "fid_": "1", "v_2": "2"},
    }


@pytest.mark.parametrize(
    ("settings", "names"),
    [
        ({}, ["a", "b", "v"]),
        ({"prefix": "t_"}, ["t_a", "t_b", "t_v"]),
        ({"keep_field": True}, ["v", "a", "b", "v_2"]),
        ({"keys": "b, zz"}, ["b", "zz"]),
        ({"keys": "v"}, ["v"]),
    ],
)
def test_expand_hstore_choices(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    names: list[str],
) -> None:
    result = tools.expand_hstore_field(
        of_texts(workspace, "a=>1,b=>2,v=>3"), field="v", **settings, context=context
    )
    found = [c.name for c in workspace.columns(result)]
    assert sorted(found) == sorted(names)
    values = {"a": "1", "b": "2", "v": "3", "zz": None}
    for name in found:
        key = name.removeprefix("t_").removesuffix("_2")
        whole = settings.get("keep_field") and name == "v"
        expected = "a=>1,b=>2,v=>3" if whole else values[key]
        assert column(workspace, result, f'"{name}"') == [expected]


def test_too_many_keys(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(attribute_structures, "MAX_NEW_FIELDS", 2)
    table = of_texts(workspace, "a=>1,b=>2,c=>3", "c=>1")
    with pytest.raises(ToolError, match=r"more than 2 different keys.*ones: c, a, b"):
        tools.expand_hstore_field(table, field="v", context=context)
    with pytest.raises(ToolError, match="at most 2 keys"):
        tools.expand_hstore_field(table, field="v", keys="a,b,c", context=context)
    result = tools.expand_hstore_field(table, field="v", keys="c", context=context)
    assert column(workspace, result, "c") == ["3", "1"]


@pytest.mark.parametrize(
    "nasty",
    [
        '"' * 20_000,
        '"' + "\\" * 20_000,
        "a=>" * 7_000,
        '"a"=' * 5_000 + ">",
        " " * 20_000 + '"a"=>"' + "x" * 20_000,
    ],
)
def test_nasty_texts_are_read_quickly(
    workspace: Workspace, context: RunContext, nasty: str
) -> None:
    workspace.timeout = 5
    start = time.monotonic()
    tools.expand_hstore_field(
        of_texts(workspace, nasty, "a=>1"), field="v", keys="a", context=context
    )
    assert time.monotonic() - start < 2


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("hash_values", {"fields": "x"}, 'no field "x"'),
        ("hash_values", {"new_field": "v"}, "already exists"),
        ("format_address", {}, "at least one field"),
        ("fields_to_json", {"fields": "x"}, 'no field "x"'),
        ("fields_to_json", {"new_field": "geom"}, "reserved name"),
        ("expand_hstore_field", {"field": "v"}, "no keys and values"),
        ("expand_hstore_field", {"field": "x"}, 'no field "x"'),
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
        tools[tool](of_texts(workspace, "abc"), **settings, context=context)
