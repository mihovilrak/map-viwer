"""Small QGIS-like expression language, compiled to parameterised SQL.

Used by the attribute table for filters, selections and the field calculator::

    "population" > 100000 AND "name" LIKE 'Z%'
    round("population" / $area * 1000000, 1)
    CASE WHEN "capital" THEN 'capital' ELSE 'other' END

The text is tokenised and parsed here. Only known fields, operators and
functions are accepted: names are emitted as quoted identifiers and values as
query parameters, so user text never becomes SQL. Every sub-expression has a
type, and mismatches are reported before anything reaches the database.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, LiteralString

from psycopg import sql

MAX_LENGTH = 4000
"""Longest accepted expression, in characters."""

MAX_NESTING = 30
"""Deepest accepted nesting of parentheses, functions and NOT/minus signs."""

MAX_DEPTH = 100
"""Longest accepted chain of dependent operations (``1 + 2 + 3 ...``)."""

ROW_ALIAS = "t"
"""Alias the queried table must have in the surrounding statement."""

ValueType = Literal["number", "text", "boolean", "date", "datetime", "null", "other"]

_NULL_CASTS: dict[ValueType, LiteralString] = {
    "number": "NULL::double precision",
    "text": "NULL::text",
    "boolean": "NULL::boolean",
    "date": "NULL::date",
    "datetime": "NULL::timestamp",
}
_KEYWORDS = frozenset(
    (
        *("AND", "OR", "NOT", "IN", "LIKE", "ILIKE", "IS", "NULL", "BETWEEN"),
        *("CASE", "WHEN", "THEN", "ELSE", "END", "TRUE", "FALSE"),
    )
)
_TOKEN = re.compile(
    r"""(?P<space>\s+)
    |(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)
    |(?P<string>'(?:[^']|'')*')
    |(?P<field>"(?:[^"]|"")*")
    |(?P<variable>\$[A-Za-z]+)
    |(?P<word>[^\W\d]\w*)
    |(?P<op>\|\||<>|!=|<=|>=|[-+*/%=<>(),])""",
    re.VERBOSE,
)
_LON_LAT: LiteralString = "ST_Transform(ST_Centroid({t}.geom), 4326)"
_GEOGRAPHY: LiteralString = "ST_Transform({t}.geom, 4326)::geography"
_VARIABLES: dict[str, LiteralString] = {
    "$id": "{t}.fid",
    "$area": f"ST_Area({_GEOGRAPHY})",
    "$length": f"ST_Length({_GEOGRAPHY})",
    "$x": f"ST_X({_LON_LAT})",
    "$y": f"ST_Y({_LON_LAT})",
}


class ExpressionError(ValueError):
    """An expression is invalid; the message is meant for the user."""

    def __init__(self, message: str, position: int | None = None) -> None:
        """Create the error.

        Args:
            message: What is wrong.
            position: Zero-based offset in the expression, if known.
        """
        where = "" if position is None else f" (at character {position + 1})"
        super().__init__(message + where)


@dataclasses.dataclass(slots=True, frozen=True)
class Compiled:
    """A compiled expression.

    Attributes:
        sql: SQL for the value; refers to the row as :data:`ROW_ALIAS`.
        type: Static type of the value.
        params: Named query parameters used in ``sql``.
    """

    sql: sql.Composable
    type: ValueType
    params: dict[str, Any]


@dataclasses.dataclass(slots=True, frozen=True)
class _Token:
    kind: str
    text: str
    pos: int


@dataclasses.dataclass(slots=True, frozen=True)
class _Value:
    sql: sql.Composable
    type: ValueType
    pos: int
    depth: int = 1
    literal: bool = False


def identifier(*names: str) -> sql.Identifier:
    """Quote names for a statement that is run with parameters.

    psycopg treats ``%`` as the start of a placeholder even inside a quoted
    name, so it is doubled here. The statement must be executed with a
    parameter mapping (an empty one is fine) for it to be undoubled.

    Args:
        *names: Name parts, for example table alias and column.

    Returns:
        The quoted identifier.
    """
    return sql.Identifier(*(name.replace("%", "%%") for name in names))


def compile_expression(
    text: str,
    fields: Mapping[str, ValueType],
    *,
    prefix: str = "e",
    target: ValueType | None = None,
) -> Compiled:
    """Parse an expression and compile it to SQL.

    Args:
        text: The expression.
        fields: Fields that may be used, with their types.
        prefix: Prefix of the parameter names, to combine several expressions
            in one statement.
        target: Type to convert the result to, if any.

    Returns:
        The compiled expression.

    Raises:
        ExpressionError: If the expression is not valid.
    """
    if not text.strip():
        raise ExpressionError("The expression is empty")
    if len(text) > MAX_LENGTH:
        raise ExpressionError(
            f"The expression is too long (at most {MAX_LENGTH} characters)"
        )
    if "\x00" in text:
        raise ExpressionError("The expression contains an invalid character")
    parser = _Parser(_tokenize(text), fields, prefix)
    value = parser.parse(target)
    return Compiled(value.sql, value.type, parser.params)


def compile_value(
    text: str,
    fields: Mapping[str, ValueType],
    target: ValueType,
    *,
    prefix: str = "e",
) -> Compiled:
    """Compile an expression whose result is stored in a field.

    Args:
        text: The expression.
        fields: Fields that may be used, with their types.
        target: Type of the field that receives the value.
        prefix: Prefix of the parameter names.

    Returns:
        The compiled value, converted to ``target`` where that is safe.

    Raises:
        ExpressionError: If it is not valid or has the wrong type.
    """
    if target in ("null", "other"):
        raise ExpressionError("Fields of this type cannot be calculated")
    return compile_expression(text, fields, prefix=prefix, target=target)


def compile_condition(
    text: str, fields: Mapping[str, ValueType], *, prefix: str = "e"
) -> Compiled:
    """Compile an expression that must be true or false.

    Args:
        text: The expression.
        fields: Fields that may be used, with their types.
        prefix: Prefix of the parameter names.

    Returns:
        The compiled condition.

    Raises:
        ExpressionError: If it is not valid or not a condition.
    """
    compiled = compile_expression(text, fields, prefix=prefix)
    if compiled.type not in ("boolean", "null"):
        raise ExpressionError(
            "The expression must be a condition that is true or false, "
            f"but its result is {_describe(compiled.type)}"
        )
    if compiled.type == "null":
        return dataclasses.replace(compiled, sql=sql.SQL("NULL::boolean"))
    return compiled


def _describe(kind: ValueType) -> str:
    return {
        "number": "a number",
        "text": "text",
        "boolean": "true/false",
        "date": "a date",
        "datetime": "a date and time",
        "null": "NULL",
        "other": "an unsupported type",
    }[kind]


def _tokenize(text: str) -> list[_Token]:
    tokens = []
    pos = 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if match is None:
            char = text[pos]
            if char in "'\"":
                raise ExpressionError(f"Missing closing {char}", pos)
            raise ExpressionError(f"Unexpected character {char!r}", pos)
        kind = str(match.lastgroup)
        value = match.group()
        if kind == "word" and value.upper() in _KEYWORDS:
            kind, value = "keyword", value.upper()
        if kind != "space":
            tokens.append(_Token(kind, value, pos))
        pos = match.end()
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    """Recursive-descent parser that emits typed SQL as it goes."""

    def __init__(
        self, tokens: list[_Token], fields: Mapping[str, ValueType], prefix: str
    ) -> None:
        self._tokens = tokens
        self._index = 0
        self._fields = fields
        self._prefix = prefix
        self._nesting = 0
        self.params: dict[str, Any] = {}

    # --- token helpers

    @property
    def _token(self) -> _Token:
        return self._tokens[self._index]

    def _next(self) -> _Token:
        token = self._token
        if token.kind != "end":
            self._index += 1
        return token

    def _accept(self, *texts: str) -> _Token | None:
        token = self._token
        if token.kind in ("op", "keyword") and token.text in texts:
            return self._next()
        return None

    def _expect(self, text: str) -> None:
        if not self._accept(text):
            raise self._unexpected(f"expected {text}")

    def _unexpected(self, hint: str) -> ExpressionError:
        token = self._token
        if token.kind == "end":
            return ExpressionError(f"The expression is incomplete: {hint}")
        return ExpressionError(f"Unexpected {token.text}: {hint}", token.pos)

    # --- value helpers

    def _make(
        self,
        template: LiteralString,
        kind: ValueType,
        pos: int,
        *args: _Value,
    ) -> _Value:
        """Fill ``{}`` in a template with sub-expressions."""
        depth = 1 + max((a.depth for a in args), default=0)
        if depth > MAX_DEPTH:
            raise ExpressionError("The expression is too complex", pos)
        return _Value(
            sql.SQL(template).format(*(a.sql for a in args)), kind, pos, depth
        )

    def _param(self, value: object, cast: LiteralString) -> sql.Composable:
        name = f"{self._prefix}{len(self.params)}"
        self.params[name] = value
        return sql.SQL("{}::" + cast).format(sql.Placeholder(name))

    def _as(self, value: _Value, kind: ValueType) -> _Value:
        """Convert to ``kind`` where that is safe and obvious, or fail."""
        if value.type == kind:
            return value
        if value.type == "null":
            return dataclasses.replace(value, sql=sql.SQL(_NULL_CASTS[kind]), type=kind)
        if kind == "text":
            return self._make("({})::text", "text", value.pos, value)
        is_date = value.type in ("date", "datetime")
        is_date = is_date or (value.literal and value.type == "text")
        if kind == "date" and is_date:
            return self._make("({})::date", "date", value.pos, value)
        if kind == "datetime" and is_date:
            return self._make("({})::timestamp", "datetime", value.pos, value)
        hint = ""
        if value.type == "text" and kind == "number":
            hint = "; use to_int() or to_real() to convert text"
        elif value.type == "text" and kind == "date":
            hint = "; use to_date() to convert text"
        raise ExpressionError(
            f"Expected {_describe(kind)}, found {_describe(value.type)}{hint}",
            value.pos,
        )

    def _unify(self, values: Sequence[_Value]) -> list[_Value]:
        """Give values that are compared or returned together one type."""
        kinds = {v.type for v in values} - {"null"}
        dates = kinds & {"date", "datetime"}
        if "other" in kinds:
            bad = next(v for v in values if v.type == "other")
            raise ExpressionError(
                "This field type cannot be used directly; use to_string()", bad.pos
            )
        target: ValueType
        if dates:
            target = "datetime" if "datetime" in dates else "date"
            if any(v.type == "text" and v.literal for v in values):
                # '2020-01-01 12:00' must not lose its time.
                target = "datetime"
        elif len(kinds) == 1:
            target = next(iter(kinds))
        elif not kinds:
            target = "text"
        else:
            target = next(v.type for v in values if v.type != "null")
        return [self._as(v, target) for v in values]

    # --- grammar, loosest binding first

    def parse(self, target: ValueType | None = None) -> _Value:
        value = self._expression()
        if self._token.kind != "end":
            raise self._unexpected("expected an operator or the end")
        return value if target is None else self._as(value, target)

    def _expression(self) -> _Value:
        self._nesting += 1
        if self._nesting > MAX_NESTING:
            raise ExpressionError(
                "The expression is nested too deeply", self._token.pos
            )
        value = self._logical("OR", lambda: self._logical("AND", self._not))
        self._nesting -= 1
        return value

    def _logical(
        self, keyword: Literal["AND", "OR"], operand: Callable[[], _Value]
    ) -> _Value:
        first = operand()
        if self._token.kind != "keyword" or self._token.text != keyword:
            return first
        parts = [self._as(first, "boolean")]
        while self._accept(keyword):
            parts.append(self._as(operand(), "boolean"))
        return self._joined(f" {keyword} ", "boolean", parts)

    def _joined(
        self, separator: LiteralString, kind: ValueType, parts: Sequence[_Value]
    ) -> _Value:
        """Join operands of an associative operator without nesting them."""
        body = sql.SQL(separator).join(p.sql for p in parts)
        return _Value(
            sql.SQL("({})").format(body),
            kind,
            parts[0].pos,
            1 + max(p.depth for p in parts),
        )

    def _not(self) -> _Value:
        negations = 0
        pos = self._token.pos
        while self._accept("NOT"):
            negations += 1
        value = self._comparison()
        if negations:
            value = self._as(value, "boolean")
        if negations % 2:
            value = self._make("(NOT {})", "boolean", pos, value)
        return value

    def _comparison(self) -> _Value:
        left = self._concat()
        while True:
            pos = self._token.pos
            if op := self._accept("=", "<>", "!=", "<", "<=", ">", ">="):
                a, b = self._unify([left, self._concat()])
                left = self._make(_COMPARE[op.text], "boolean", pos, a, b)
            elif self._accept("IS"):
                negated = self._accept("NOT")
                self._expect("NULL")
                left = self._make(
                    "({} IS NOT NULL)" if negated else "({} IS NULL)",
                    "boolean",
                    pos,
                    self._as(left, "text") if left.type == "null" else left,
                )
            elif self._token.text in ("NOT", "IN", "LIKE", "ILIKE", "BETWEEN") and (
                self._token.kind == "keyword"
            ):
                negated = self._accept("NOT")
                left = self._predicate(left, pos)
                if negated:
                    left = self._make("(NOT {})", "boolean", pos, left)
            else:
                return left

    def _predicate(self, left: _Value, pos: int) -> _Value:
        """``IN``, ``LIKE``, ``ILIKE`` and ``BETWEEN`` after the left operand."""
        if self._accept("IN"):
            self._expect("(")
            items = self._arguments()
            if not items:
                raise ExpressionError("IN needs at least one value", pos)
            first, *rest = self._unify([left, *items])
            options = self._joined(", ", "other", rest)
            return self._make("({} IN {})", "boolean", pos, first, options)
        if op := self._accept("LIKE", "ILIKE"):
            pattern = self._as(self._concat(), "text")
            template: LiteralString = (
                "({} LIKE {})" if op.text == "LIKE" else "({} ILIKE {})"
            )
            return self._make(template, "boolean", pos, self._as(left, "text"), pattern)
        if self._accept("BETWEEN"):
            low = self._concat()
            self._expect("AND")
            values = self._unify([left, low, self._concat()])
            return self._make("({} BETWEEN {} AND {})", "boolean", pos, *values)
        raise self._unexpected("expected IN, LIKE, ILIKE or BETWEEN")

    def _concat(self) -> _Value:
        first = self._additive()
        if self._token.text != "||" or self._token.kind != "op":
            return first
        parts = [self._as(first, "text")]
        while self._accept("||"):
            parts.append(self._as(self._additive(), "text"))
        return self._joined(" || ", "text", parts)

    def _additive(self) -> _Value:
        left = self._multiplicative()
        while op := self._accept("+", "-"):
            right = self._multiplicative()
            left = self._add(op, left, right)
        return left

    def _add(self, op: _Token, left: _Value, right: _Value) -> _Value:
        dates = ("date", "datetime")
        if left.type in dates and right.type in dates and op.text == "-":
            a, b = self._as(left, "date"), self._as(right, "date")
            return self._make("({} - {})", "number", op.pos, a, b)
        if left.type in dates:
            days = self._as(right, "number")
            template: LiteralString = (
                "({} + {}::integer)" if op.text == "+" else "({} - {}::integer)"
            )
            if left.type == "datetime":
                template = (
                    "({} + make_interval(days => {}::integer))"
                    if op.text == "+"
                    else "({} - make_interval(days => {}::integer))"
                )
            return self._make(template, left.type, op.pos, left, days)
        if op.text == "+" and "text" in (left.type, right.type):
            raise ExpressionError("Use || to join text", op.pos)
        a, b = self._as(left, "number"), self._as(right, "number")
        return self._make(
            "({} + {})" if op.text == "+" else "({} - {})", "number", op.pos, a, b
        )

    def _multiplicative(self) -> _Value:
        left = self._unary()
        while op := self._accept("*", "/", "%"):
            a = self._as(left, "number")
            b = self._as(self._unary(), "number")
            left = self._make(_MULTIPLY[op.text], "number", op.pos, a, b)
        return left

    def _unary(self) -> _Value:
        sign = 1
        pos = self._token.pos
        signed = False
        while op := self._accept("-", "+"):
            signed = True
            sign = -sign if op.text == "-" else sign
        value = self._primary()
        if signed:
            value = self._as(value, "number")
        return value if sign > 0 else self._make("(- {})", "number", pos, value)

    def _primary(self) -> _Value:
        token = self._next()
        match token.kind:
            case "number":
                return self._number(token)
            case "string":
                text = token.text[1:-1].replace("''", "'")
                return _Value(self._param(text, "text"), "text", token.pos, 1, True)
            case "field":
                return self._field(token.text[1:-1].replace('""', '"'), token.pos)
            case "variable":
                template = _VARIABLES.get(token.text.lower())
                if template is None:
                    raise ExpressionError(
                        f"Unknown variable {token.text}; "
                        f"available: {', '.join(_VARIABLES)}",
                        token.pos,
                    )
                body = sql.SQL(template).format(t=sql.Identifier(ROW_ALIAS))
                return _Value(body, "number", token.pos)
            case "word":
                if self._accept("("):
                    return self._function(token)
                return self._field(token.text, token.pos)
            case "keyword" if token.text in ("TRUE", "FALSE"):
                literal = sql.SQL("TRUE" if token.text == "TRUE" else "FALSE")
                return _Value(literal, "boolean", token.pos)
            case "keyword" if token.text == "NULL":
                return _Value(sql.SQL("NULL"), "null", token.pos)
            case "keyword" if token.text == "CASE":
                return self._case(token.pos)
            case "op" if token.text == "(":
                value = self._expression()
                self._expect(")")
                return value
        if token.kind != "end":
            self._index -= 1
        raise self._unexpected("expected a field, value or function")

    def _number(self, token: _Token) -> _Value:
        if token.text.isdecimal() and int(token.text) < 2**63:
            number = self._param(int(token.text), "bigint")
        else:
            value = float(token.text)
            if value == float("inf"):
                raise ExpressionError("The number is too large", token.pos)
            number = self._param(value, "double precision")
        return _Value(number, "number", token.pos)

    def _field(self, name: str, pos: int) -> _Value:
        kind = self._fields.get(name)
        if kind is None:
            hint = ""
            similar = [f for f in self._fields if f.lower() == name.lower()]
            if similar:
                hint = f'; did you mean "{similar[0]}"?'
            raise ExpressionError(f'Unknown field "{name}"{hint}', pos)
        return _Value(identifier(ROW_ALIAS, name), kind, pos)

    def _case(self, pos: int) -> _Value:
        conditions: list[_Value] = []
        results: list[_Value] = []
        while self._accept("WHEN"):
            conditions.append(self._as(self._expression(), "boolean"))
            self._expect("THEN")
            results.append(self._expression())
        if not conditions:
            raise self._unexpected("expected WHEN")
        if self._accept("ELSE"):
            results.append(self._expression())
        else:
            results.append(_Value(sql.SQL("NULL"), "null", pos))
        self._expect("END")
        return self._cases(pos, conditions, results)

    def _cases(
        self, pos: int, conditions: Sequence[_Value], results: Sequence[_Value]
    ) -> _Value:
        """``CASE`` from conditions and one more result (the ``ELSE``)."""
        results = self._unify(results)
        branches = sql.SQL(" ").join(
            sql.SQL("WHEN {} THEN {}").format(c.sql, r.sql)
            for c, r in zip(conditions, results, strict=False)
        )
        return _Value(
            sql.SQL("(CASE {} ELSE {} END)").format(branches, results[-1].sql),
            results[-1].type,
            pos,
            1 + max(v.depth for v in (*conditions, *results)),
        )

    # --- functions

    def _arguments(self) -> list[_Value]:
        """Comma-separated values up to and including the closing bracket."""
        args: list[_Value] = []
        if self._accept(")"):
            return args
        while True:
            args.append(self._expression())
            if self._accept(")"):
                return args
            if not self._accept(","):
                raise self._unexpected("expected , or )")

    def _function(self, token: _Token) -> _Value:
        name = token.text.lower()
        args = self._arguments()
        spec = _FUNCTIONS.get(name)
        if spec is None:
            raise ExpressionError(f"Unknown function {token.text}()", token.pos)
        low, high = spec
        if len(args) < low or (high is not None and len(args) > high):
            expected = str(low) if low == high else f"{low} or more"
            if high is not None and high != low:
                expected = f"{low} to {high}"
            raise ExpressionError(
                f"{name}() takes {expected} argument(s), got {len(args)}", token.pos
            )
        return self._call(name, args, token.pos)

    def _call(self, name: str, args: list[_Value], pos: int) -> _Value:
        if name in _NUMERIC:
            values = [self._as(a, "number") for a in args]
            template = _NUMERIC[name]
            if name == "round" and len(args) == 2:
                template = "round({}::numeric, {}::integer)::double precision"
            return self._make(template, "number", pos, *values)
        if name in _TEXTUAL:
            kind, template = _TEXTUAL[name]
            text = self._as(args[0], "text")
            return self._make(template, kind, pos, text)
        if name in _DATE_PARTS:
            value = args[0]
            if value.type != "datetime":
                value = self._as(value, "date")
            return self._make(_DATE_PARTS[name], "number", pos, value)
        return self._special(name, args, pos)

    def _special(self, name: str, args: list[_Value], pos: int) -> _Value:
        match name:
            case "min" | "max" | "coalesce":
                values = self._unify(args)
                word: LiteralString = {
                    "min": "LEAST",
                    "max": "GREATEST",
                    "coalesce": "COALESCE",
                }[name]
                joined = self._joined(", ", values[0].type, values)
                return self._make(word + "{}", values[0].type, pos, joined)
            case "if":
                return self._cases(pos, [self._as(args[0], "boolean")], args[1:])
            case "concat":
                parts = [self._as(a, "text") for a in args]
                joined = self._joined(", ", "text", parts)
                return self._make("concat{}", "text", pos, joined)
            case "substr":
                text, *numbers = args
                values = [
                    self._as(text, "text"),
                    *(self._as(n, "number") for n in numbers),
                ]
                template: LiteralString = (
                    "substr({}, {}::integer)"
                    if len(values) == 2
                    else "substr({}, {}::integer, {}::integer)"
                )
                return self._make(template, "text", pos, *values)
            case "replace":
                values = [self._as(a, "text") for a in args]
                return self._make("replace({}, {}, {})", "text", pos, *values)
            case "to_int" | "to_real":
                return self._to_number(name, args[0], pos)
            case "to_date":
                value = args[0]
                if value.type == "text":
                    return self._make("NULLIF(trim({}), '')::date", "date", pos, value)
                return self._as(value, "date")
            case _:  # now
                return _Value(sql.SQL("LOCALTIMESTAMP"), "datetime", pos)

    def _to_number(self, name: str, value: _Value, pos: int) -> _Value:
        if value.type == "text":
            value = self._make("NULLIF(trim({}), '')::numeric", "number", pos, value)
        elif value.type == "boolean":
            value = self._make("({})::integer", "number", pos, value)
        else:
            value = self._as(value, "number")
        if name == "to_int":
            return self._make("round({}::numeric)::bigint", "number", pos, value)
        return self._make("({})::double precision", "number", pos, value)


_COMPARE: dict[str, LiteralString] = {
    "=": "({} = {})",
    "<>": "({} <> {})",
    "!=": "({} <> {})",
    "<": "({} < {})",
    "<=": "({} <= {})",
    ">": "({} > {})",
    ">=": "({} >= {})",
}
_MULTIPLY: dict[str, LiteralString] = {
    "*": "({} * {})",
    # Always a decimal division, and NULL instead of a division by zero.
    "/": "({}::double precision / NULLIF({}::double precision, 0))",
    "%": "mod({}::numeric, NULLIF({}::numeric, 0))",
}
_NUMERIC: dict[str, LiteralString] = {
    "round": "round({}::numeric)::double precision",
    "abs": "abs({})",
    "floor": "floor({})",
    "ceil": "ceil({})",
    "sqrt": "sqrt({}::double precision)",
}
_TEXTUAL: dict[str, tuple[ValueType, LiteralString]] = {
    "lower": ("text", "lower({})"),
    "upper": ("text", "upper({})"),
    "trim": ("text", "trim({})"),
    "length": ("number", "length({})"),
    "to_string": ("text", "{}"),
}
_DATE_PARTS: dict[str, LiteralString] = {
    "year": "extract(year FROM {})::integer",
    "month": "extract(month FROM {})::integer",
    "day": "extract(day FROM {})::integer",
}
# Minimum and maximum (None: any) number of arguments.
_FUNCTIONS: dict[str, tuple[int, int | None]] = {
    **dict.fromkeys([*_NUMERIC, *_TEXTUAL, *_DATE_PARTS], (1, 1)),
    "round": (1, 2),
    "min": (1, None),
    "max": (1, None),
    "coalesce": (1, None),
    "if": (3, 3),
    "concat": (1, None),
    "substr": (2, 3),
    "replace": (3, 3),
    "to_int": (1, 1),
    "to_real": (1, 1),
    "to_date": (1, 1),
    "now": (0, 0),
}
