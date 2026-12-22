"""Unit tests for the attribute table expression language."""

from __future__ import annotations

import pytest

from app.services import expressions
from app.services.expressions import ExpressionError, ValueType

FIELDS: dict[str, ValueType] = {
    "fid": "number",
    "pop": "number",
    "name": "text",
    "capital": "boolean",
    "founded": "date",
    "seen": "datetime",
    "tags": "other",
    '50%"x': "number",
}


def _sql(text: str) -> str:
    return expressions.compile_expression(text, FIELDS).sql.as_string(None)


def _error(text: str) -> str:
    with pytest.raises(ExpressionError) as info:
        expressions.compile_expression(text, FIELDS)
    return str(info.value)


def test_values_are_parameters_and_fields_are_quoted() -> None:
    compiled = expressions.compile_condition("\"name\" = 'O''Brien'", FIELDS)
    assert compiled.sql.as_string(None) == '("t"."name" = %(e0)s::text)'
    assert compiled.params == {"e0": "O'Brien"}
    assert compiled.type == "boolean"


def test_precedence() -> None:
    assert _sql("fid + fid * fid") == '("t"."fid" + ("t"."fid" * "t"."fid"))'
    assert _sql("(fid + fid) * fid") == '(("t"."fid" + "t"."fid") * "t"."fid")'
    assert _sql("fid - fid - fid") == '(("t"."fid" - "t"."fid") - "t"."fid")'
    assert (
        _sql("capital OR capital AND NOT capital")
        == '("t"."capital" OR ("t"."capital" AND (NOT "t"."capital")))'
    )


def test_percent_in_field_name_is_escaped() -> None:
    assert _sql('"50%""x"') == '"t"."50%%""x"'


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("pop / 2", "number"),
        ("5 % 2", "number"),
        ("-pop", "number"),
        ("1.5e3", "number"),
        ("name || pop", "text"),
        ("upper(name)", "text"),
        ("pop between 1 and 2 and capital", "boolean"),
        ("pop NOT IN (1, 2, NULL)", "boolean"),
        ("name NOT LIKE 'Z%' OR name ILIKE 'z_'", "boolean"),
        ("tags IS NOT NULL", "boolean"),
        ("NULL IS NULL", "boolean"),
        ("founded > '2020-01-01'", "boolean"),
        ("founded + 7", "date"),
        ("founded - founded", "number"),
        ("seen - 1", "datetime"),
        ("now()", "datetime"),
        ("year(founded)", "number"),
        ("to_date('2020-01-01')", "date"),
        ("to_int(name) + to_real(capital)", "number"),
        ("to_string(tags)", "text"),
        ("round(pop / 3, 2)", "number"),
        ("min(pop, 1, NULL)", "number"),
        ("concat(name, NULL, pop)", "text"),
        ("replace(substr(name, 1, 2), 'a', 'b')", "text"),
        ("CASE WHEN pop > 1 THEN 'a' WHEN capital THEN name END", "text"),
        ("if(capital, 1, NULL)", "number"),
        ("coalesce(NULL, NULL)", "text"),
        ("$area + $length + $x + $y + $id", "number"),
        ("NULL", "null"),
    ],
)
def test_result_types(text: str, kind: str) -> None:
    assert expressions.compile_expression(text, FIELDS).type == kind


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("pop >", "incomplete"),
        ("pop > )", "Unexpected ): expected a field, value or function (at character"),
        ("pop pop", "expected an operator or the end"),
        ("name = 'a", "Missing closing '"),
        ('"name', 'Missing closing "'),
        ("nope = 1", 'Unknown field "nope"'),
        ("POP = 1", 'did you mean "pop"?'),
        ("geom IS NULL", 'Unknown field "geom"'),
        ("pg_sleep(10)", "Unknown function pg_sleep()"),
        ("$foo", "Unknown variable $foo"),
        ("round(1, 2, 3)", "takes 1 to 2"),
        ("if(capital, 1)", "takes 3 argument"),
        ("pop = 'a'", "to_int() or to_real()"),
        ("name + 1", "Use || to join text"),
        ("name AND capital", "Expected true/false, found text"),
        ("tags = 'a'", "use to_string()"),
        ("pop IN ()", "at least one value"),
        ("CASE END", "expected WHEN"),
        ("1e999", "too large"),
        ("name = 'a\x00'", "invalid character"),
        ("(" * 100 + "1" + ")" * 100, "nested too deeply"),
        ("1" + "+1" * 500, "too complex"),
        ("1" * 5000, "too long"),
    ],
)
def test_errors(text: str, message: str) -> None:
    assert message in _error(text)


@pytest.mark.parametrize(
    "text",
    [
        "1; DROP TABLE layers",
        "name = 'a' -- comment",
        "(SELECT 1)",
        "name::text",
        "name = $$a$$",
        "public.layers",
        "E'\\x27'",
        "/* */ 1",
        "capital UNION SELECT 1",
    ],
)
def test_sql_is_rejected(text: str) -> None:
    _error(text)


def test_quotes_cannot_leave_an_identifier_or_string() -> None:
    assert 'Unknown field "a"; DROP' in _error('"a""; DROP TABLE layers; --"')
    compiled = expressions.compile_expression("'''; DROP TABLE layers; --'", FIELDS)
    assert "DROP" not in compiled.sql.as_string(None)


def test_condition_must_be_boolean() -> None:
    with pytest.raises(ExpressionError, match="its result is a number"):
        expressions.compile_condition("pop + 1", FIELDS)
    compiled = expressions.compile_condition("NULL", FIELDS)
    assert compiled.sql.as_string(None) == "NULL::boolean"


def test_value_is_converted_to_the_target() -> None:
    compiled = expressions.compile_value("pop", FIELDS, "text")
    assert compiled.sql.as_string(None) == '("t"."pop")::text'
    with pytest.raises(ExpressionError, match="Expected a number, found text"):
        expressions.compile_value("name", FIELDS, "number")
    with pytest.raises(ExpressionError, match="cannot be calculated"):
        expressions.compile_value("name", FIELDS, "other")
