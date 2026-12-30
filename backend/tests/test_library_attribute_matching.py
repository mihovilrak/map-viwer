"""Tools that find texts that are nearly the same."""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence
from typing import Any, cast

import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library import attribute_matching as matching
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

library.load()
integration = pytest.mark.integration


def texts(ws: Workspace, *columns: Sequence[str | None], names: str = "a b c") -> Table:
    """Return a table with a text field for each list."""
    chosen = names.split()[: len(columns)]
    query = sql.SQL("SELECT i::integer AS fid, {} FROM unnest({}) {} AS s({})").format(
        sql.SQL(", ").join(map(sql.Identifier, chosen)),
        sql.SQL(", ").join(
            sql.SQL("{}::text[]").format(sql.Literal(list(c))) for c in columns
        ),
        sql.SQL("WITH ORDINALITY"),
        sql.SQL(", ").join(map(sql.Identifier, [*chosen, "i"])),
    )
    return ws.create_table(
        sql.SQL(cast(Any, query.as_string().replace("%", "%%"))), name="t"
    )


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


# --- comparing


def slow_distance(a: str, b: str) -> int:
    """Levenshtein distance by its definition, for short texts."""
    if not a or not b:
        return len(a) + len(b)
    return min(
        slow_distance(a[1:], b) + 1,
        slow_distance(a, b[1:]) + 1,
        slow_distance(a[1:], b[1:]) + (a[0] != b[0]),
    )


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("kitten", "sitting", 3),
        ("saturday", "sunday", 3),
        ("", "", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("ab", "ba", 2),
        ("đak", "dak", 1),
        ("😀a", "a", 1),
        ("שלום", "שלומ", 1),
    ],
)
def test_distances(a: str, b: str, expected: int) -> None:
    assert matching.distances([a], [b]).tolist() == [expected]


def test_distances_by_definition(monkeypatch: pytest.MonkeyPatch) -> None:
    """Many pairs at once, also when they do not fit in one block."""
    source = random.Random(4)  # noqa: S311
    words = ["".join(source.choices("abč", k=source.randint(0, 5))) for _ in range(60)]
    pairs = list(itertools.pairwise(words))
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    expected = [slow_distance(x, y) for x, y in pairs]
    assert matching.distances(a, b).tolist() == expected
    monkeypatch.setattr(matching, "_BLOCK", 10)
    assert matching.distances(a, b).tolist() == expected
    compare = matching._SingleLetters(words)
    for i, places, values in compare.rows(words, 0.5):
        shares = [
            1 - slow_distance(words[i], w) / max(len(words[i]), len(w), 1)
            for w in words
        ]
        wanted = [j for j, share in enumerate(shares) if share >= 0.5]
        assert places.tolist() == wanted
        assert values.tolist() == pytest.approx([shares[j] for j in wanted])


def test_letter_groups() -> None:
    """The example in the documentation of pg_trgm."""
    a, b = matching.letter_groups("word"), matching.letter_groups("two words")
    assert a == {"  w", " wo", "wor", "ord", "rd "}
    assert len(a & b) / len(a | b) == pytest.approx(4 / 11)
    assert matching.letter_groups("😀") == {"  😀", " 😀 "}
    assert matching.letter_groups("") == set()


@integration
def test_as_the_extensions_of_postgresql(workspace: Workspace) -> None:
    """The same numbers as pg_trgm and fuzzystrmatch, which the app does not need."""
    names = ["Sveti Ivan Zelina", "Sv. Ivan Zelina", "Zelina", "Ivanić-Grad", "č, ž"]
    pairs = [p for p in itertools.product(names, names) if p[0] < p[1]]
    with workspace.pool.connection() as conn:
        for name in ("pg_trgm", "fuzzystrmatch"):
            conn.execute(f"CREATE EXTENSION IF NOT EXISTS {name}")
        found = [
            conn.execute("SELECT similarity(%s, %s), levenshtein(%s, %s)", p * 2)
            for p in pairs
        ]
        rows: list[Any] = [cursor.fetchone() for cursor in found]
        conn.rollback()
    groups = [
        [matching.letter_groups(matching.simplified(t, True, False)) for t in p]
        for p in pairs
    ]
    assert [row[0] for row in rows] == pytest.approx(
        [len(a & b) / len(a | b) for a, b in groups], abs=1e-6
    )
    assert [row[1] for row in rows] == matching.distances(
        [a for a, _ in pairs], [b for _, b in pairs]
    ).tolist()


@pytest.mark.parametrize(
    ("text", "case", "accents", "expected"),
    [
        ("Čakovec", True, True, "cakovec"),
        ("Čakovec", False, True, "Cakovec"),
        ("Čakovec", True, False, "čakovec"),
        ("C\u030cakovec", False, False, "Čakovec"),
        ("Đurđevac Straße", True, True, "durdevac strasse"),
        ("Straße", True, False, "strasse"),
        ("İzmir \u0131s\u0131", True, True, "izmir isi"),
        ("שָׁלוֹם", True, True, "שלום"),
        ("😀", True, True, "😀"),
    ],
)
def test_simplified(text: str, case: bool, accents: bool, expected: str) -> None:
    assert matching.simplified(text, case, accents) == expected


# --- fuzzy match


@integration
def test_fuzzy_match(workspace: Workspace, context: RunContext) -> None:
    rows = texts(
        workspace,
        ["Sv. Ivan Zelina", "čakovec", "Zagreb", "Rijeka", None, "  ", "Zagreb"],
    )
    other = texts(
        workspace,
        ["Sveti Ivan Zelina", "Cakovec", "Zagreb-Sesvete", "ZAGREB", None, "zagreb"],
        ["1", "2", "3", "4", "5", "6"],
    )
    result = tools.fuzzy_match(rows, other, field="a", other_field="a", context=context)
    found = read_rows(workspace, result, "a, a_2, b, similarity")
    # "sv", "ivan" and "zelina" have 3 + 5 + 7 groups, "sveti ivan zelina" 6 + 5 + 7;
    # 14 are in both.
    assert found[0] == (
        *("Sv. Ivan Zelina", "Sveti Ivan Zelina", "1"),
        pytest.approx(14 / 19, abs=1e-6),
    )
    assert found[1:] == [
        ("čakovec", "Cakovec", "2", 1.0),
        ("Zagreb", "ZAGREB", "4", 1.0),
        ("Rijeka", None, None, None),
        (None, None, None, None),
        ("  ", None, None, None),
        ("Zagreb", "ZAGREB", "4", 1.0),
    ]
    assert "4 of 7 rows have a similar name" in log(context)


@integration
@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, [("Cakovec", 1.0), ("AB-12", 1.0)]),
        (
            {"ignore_accents": False},
            [("Cakovec", pytest.approx(5 / 11, abs=1e-6)), ("AB-12", 1.0)],
        ),
        (
            {"ignore_case": False},
            [("Cakovec", 1.0), ("AB-12", pytest.approx(3 / 9, abs=1e-6))],
        ),
        (
            {"ignore_case": False, "minimum_similarity": 0.34},
            [("Cakovec", 1.0), (None, None)],
        ),
        (
            {"ignore_accents": False, "method": "single letters"},
            [("Cakovec", pytest.approx(6 / 7, abs=1e-6)), ("AB-12", 1.0)],
        ),
        (
            {"method": "single letters", "ignore_case": False},
            [("Cakovec", 1.0), ("AB-12", 0.6)],
        ),
    ],
)
def test_fuzzy_match_settings(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    expected: list[Any],
) -> None:
    """The names are in the order of the alphabet, so "Cakovec" wins if they are equal.

    With accents, "čakovec" and "cakovec" have 5 of 11 groups in common; "ab-12" and
    "AB-12" have 3 of 9, if capitals matter.
    """
    rows = texts(workspace, ["Čakovec", "ab-12"])
    other = texts(workspace, ["Cakovec", "cakovec", "AB-12"])
    result = tools.fuzzy_match(
        rows,
        other,
        **{"field": "a", "other_field": "a", "minimum_similarity": 0.05, **settings},
        context=context,
    )
    assert read_rows(workspace, result, "a_2, similarity") == expected


@integration
def test_fuzzy_match_of_layers(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """Geometries and ids stay, and only selected features and fields are used."""
    layer = make_vector("POINT(0 0)", "POINT(1 1)", "POINT(2 2)")
    other = texts(workspace, ["F1", "F2"], ["x", "y"])
    result = tools.fuzzy_match(
        layer,
        other,
        **{"field": "name", "other_field": "a", "fields_to_add": "b", "prefix": "o_"},
        context=context,
    )
    assert read_rows(workspace, result, "fid, ST_AsText(geom), o_b, similarity") == [
        (1, "MULTIPOINT((0 0))", "x", 1.0),
        (2, "MULTIPOINT((1 1))", "y", 1.0),
        (3, "MULTIPOINT((2 2))", None, None),
    ]
    assert result.srid == 3765
    assert "a" not in [c.name for c in workspace.columns(result)]


@integration
def test_fuzzy_match_with_an_empty_table(
    workspace: Workspace, context: RunContext
) -> None:
    rows, empty = texts(workspace, ["x"]), texts(workspace, [None])
    result = tools.fuzzy_match(rows, empty, field="a", other_field="a", context=context)
    assert read_rows(workspace, result, "a, a_2, similarity") == [("x", None, None)]


@integration
@pytest.mark.parametrize("tool", ["fuzzy_match", "group_similar_values"])
@pytest.mark.parametrize(
    ("limit", "value", "method", "message"),
    [
        ("MAX_TEXTS", 2, "groups of letters", "more than 2 different texts"),
        ("MAX_LETTERS", 2, "single letters", "more than 2 characters"),
        ("_MOST_TOGETHER", 5, "groups of letters", "too long to compare"),
        ("_MOST_STEPS", 5, "single letters", "too many different texts"),
    ],
)
def test_limits(
    workspace: Workspace,
    context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    limit: str,
    value: int,
    method: str,
    message: str,
) -> None:
    monkeypatch.setattr(matching, limit, value)
    rows = texts(workspace, ["abc", "abd", "xyz"])
    inputs = [rows, rows] if tool == "fuzzy_match" else [rows]
    settings = {"other_field": "a"} if tool == "fuzzy_match" else {}
    with pytest.raises(ToolError, match=message):
        tools[tool](*inputs, field="a", method=method, **settings, context=context)


# --- spelling variants


@integration
def test_group_similar_values(workspace: Workspace, context: RunContext) -> None:
    values = ["Zagreb", "zagreb", "Zagrebb", "Zagreb", "Split", "Spilt", None, "Split "]
    result = tools.group_similar_values(
        texts(workspace, values), field="a", method="single letters", context=context
    )
    assert read_rows(workspace, result, "a, main_spelling, similarity") == [
        ("Zagreb", "Zagreb", 1.0),
        ("zagreb", "Zagreb", 1.0),
        ("Zagrebb", "Zagreb", pytest.approx(6 / 7, abs=1e-6)),
        ("Zagreb", "Zagreb", 1.0),
        # All are there once, so the first one by its characters is the main spelling.
        ("Split", "Spilt", pytest.approx(3 / 5)),
        ("Spilt", "Spilt", 1.0),
        (None, None, None),
        ("Split ", "Spilt", pytest.approx(3 / 5)),
    ]
    assert "6 different texts, 2 main spellings" in log(context)
    assert "Zagreb: Zagrebb, zagreb" in log(context)


@integration
@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        # A chain: every text is like the next one. The ends are not in one group.
        ({"minimum_similarity": 0.75}, ["abcd", "abcd", "xbcz", "xbcz"]),
        ({"minimum_similarity": 0.5}, ["abcd"] * 3 + ["xycz"]),
        ({"minimum_similarity": 1}, ["abcd", "xbcd", "xbcz", "xycz"]),
    ],
)
def test_variants_are_like_their_main_spelling(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    expected: list[str],
) -> None:
    result = tools.group_similar_values(
        texts(workspace, ["abcd", "xbcd", "xbcz", "xycz"]),
        **{"field": "a", "method": "single letters", "new_field": "m", **settings},
        context=context,
    )
    assert [m for (m,) in read_rows(workspace, result, "m")] == expected


@integration
def test_the_most_similar_main_spelling(
    workspace: Workspace, context: RunContext
) -> None:
    """A variant goes to the closer one of two main spellings, not to the first."""
    values = ["aaaaaa"] * 3 + ["bbbbbb"] * 2 + ["aabbbb"]
    result = tools.group_similar_values(
        texts(workspace, values),
        **{"field": "a", "method": "single letters", "minimum_similarity": 0.3},
        context=context,
    )
    assert read_rows(workspace, result, "main_spelling, similarity")[-1] == (
        "bbbbbb",
        pytest.approx(4 / 6, abs=1e-6),
    )


@integration
@pytest.mark.parametrize(
    ("settings", "same"),
    [
        ({}, True),
        ({"ignore_case": False}, False),
        ({"ignore_accents": False}, False),
    ],
)
def test_group_similar_values_choices(
    workspace: Workspace, context: RunContext, settings: dict[str, Any], same: bool
) -> None:
    rows = texts(workspace, ["ČAČKO", "cacko"])
    result = tools.group_similar_values(
        rows, field="a", minimum_similarity=1, **settings, context=context
    )
    found = {m for (m,) in read_rows(workspace, result, "main_spelling")}
    assert (len(found) == 1) == same


# --- distance between two fields


@integration
@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, [3, 1, 1, 4, 0, None, None, 2]),
        ({"ignore_case": True}, [3, 0, 1, 4, 0, None, None, 2]),
        ({"ignore_accents": True}, [3, 1, 0, 4, 0, None, None, 2]),
        (
            {"result": "similarity from 0 to 1"},
            [pytest.approx(4 / 7, abs=1e-6), 0.5, 0.75, 0, 1, None, None, 0.5],
        ),
    ],
)
def test_edit_distance(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    expected: list[Any],
) -> None:
    rows = texts(
        workspace,
        ["kitten", "Ab", "Šime", "", "", None, "x", "a  b"],
        ["sitting", "ab", "Sime", "abcd", "", "x", None, "ab"],
    )
    result = tools.edit_distance(
        rows, field="a", other_field="b", **settings, context=context
    )
    assert [d for (d,) in read_rows(workspace, result, "distance")] == expected


@integration
def test_edit_distance_of_long_texts(workspace: Workspace, context: RunContext) -> None:
    rows = texts(
        workspace, ["x" * 2000, "x" * 2001, "x" * 2001], ["y" * 1999, "x", None]
    )
    result = tools.edit_distance(rows, field="a", other_field="b", context=context)
    assert read_rows(workspace, result, "distance") == [(2000,), (None,), (None,)]
    assert "1 value are longer than 2,000 characters" in log(context)


@integration
def test_edit_distance_of_numbers(workspace: Workspace, context: RunContext) -> None:
    table = workspace.create_table(sql.SQL("SELECT 100 AS n, 1.10 AS m"), name="t")
    result = tools.edit_distance(table, field="n", other_field="m", context=context)
    assert read_rows(workspace, result, "distance") == [(2,)]  # 100 and 1.1


# --- sounds


@pytest.mark.parametrize(
    ("name", "code"),
    [
        # The examples of the National Archives of the United States.
        *[("Washington", "W252"), ("Lee", "L000"), ("Gutierrez", "G362")],
        *[("Pfister", "P236"), ("Jackson", "J250"), ("Tymczak", "T522")],
        *[("VanDeusen", "V532"), ("Ashcraft", "A261")],
        *[("Robert", "R163"), ("Rupert", "R163"), ("Rubin", "R150")],
        *[("Čakovec", "C212"), ("C\u030cakovec", "C212"), ("Šimić", "S520")],
        *[("", ""), ("123", ""), ("Јован", ""), ("  o'Brien", "O165")],
    ],
)
def test_soundex(name: str, code: str) -> None:
    assert matching.soundex(name) == code


@pytest.mark.parametrize(
    ("name", "code"),
    [
        # The examples of Wikipedia (Kölner Phonetik), and the rules one by one.
        *[("Müller-Lüdenscheidt", "65752682"), ("Wikipedia", "3412")],
        *[("Breschnew", "17863"), ("Müller", "657"), ("Meyer", "67")],
        *[("Heinz", "068"), ("Phillip", "351"), ("Schmidt", "862")],
        *[("Xaver", "4837"), ("Max", "648"), ("Ackxa", "048")],
        *[("Cäsar", "487"), ("Christian", "47826"), ("Celle", "85")],
        *[("Ascher", "087"), ("Ecke", "04"), ("Acta", "082")],
        *[("Tzar", "87"), ("Strauß", "8278"), ("", ""), ("Јован", ""), ("H", "")],
    ],
)
def test_cologne(name: str, code: str) -> None:
    assert matching.cologne(name) == code


@integration
@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, ["R163", "S115", None, None, None]),
        ({"each_word": True}, ["R163", "S100 I150", None, None, None]),
        (
            {"method": "Cologne phonetics (German)", "each_word": True},
            ["7172", "83 036", None, None, None],
        ),
    ],
)
def test_phonetic_code(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    expected: list[Any],
) -> None:
    rows = texts(workspace, ["Robert", "Sv. Ivan", "123", "", None])
    result = tools.phonetic_code(rows, field="a", **settings, context=context)
    assert [s for (s,) in read_rows(workspace, result, "sound")] == expected


@integration
@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("phonetic_code", {"field": "x"}, 'no field "x"'),
        ("phonetic_code", {"field": "a", "new_field": "a"}, "already exists"),
        ("edit_distance", {"field": "a", "other_field": "x"}, 'no field "x"'),
        ("group_similar_values", {"field": "a", "new_field": ""}, "must not be empty"),
        (
            "group_similar_values",
            {"field": "a", "minimum_similarity": 0},
            "at least 0.05",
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
    with pytest.raises(ToolError, match=message):
        tools[tool](texts(workspace, ["x"]), **settings, context=context)


@integration
@pytest.mark.parametrize("tool", ["phonetic_code", "edit_distance"])
def test_too_many_texts(
    workspace: Workspace,
    context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
) -> None:
    monkeypatch.setattr(matching, "_MOST_PAIRS", 1)
    settings = {"other_field": "a"} if tool == "edit_distance" else {}
    with pytest.raises(ToolError, match="more than 1 different"):
        tools[tool](
            texts(workspace, ["x", "y"]), field="a", **settings, context=context
        )
