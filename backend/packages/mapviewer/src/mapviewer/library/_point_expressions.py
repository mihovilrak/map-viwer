"""Expressions about the points of a cloud, calculated with NumPy.

The language is that of the attribute table (see :mod:`mapviewer.expressions`), and its
parser checks the text first: names, types, brackets and length. Points only have
numbers, so the parts for text and dates are not there. As in the database, a value
can be unknown: a division by zero, the root of a negative number (an error there), or
a field that is not a number. Comparisons with an unknown value are not true.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np

from mapviewer.errors import ToolError
from mapviewer.expressions import (
    ExpressionError,
    _Token,
    _tokenize,
    compile_condition,
    compile_value,
)

Numbers = np.ndarray[Any, np.dtype[Any]]
Fields = Callable[[str], Numbers]
"""Returns the values of a field by its name."""

_COMPARE: dict[str, Callable[[Any, Any], Any]] = {
    "=": np.equal,
    "<>": np.not_equal,
    "!=": np.not_equal,
    "<": np.less,
    "<=": np.less_equal,
    ">": np.greater,
    ">=": np.greater_equal,
}


def _round(values: Any, digits: Any = 0) -> Any:
    """Round halves away from zero, as the database does."""
    factor = 10.0 ** np.trunc(digits)
    scaled = np.abs(values) * factor
    # 2.675 * 100 is a tiny bit less than 267.5.
    whole = np.floor(scaled + 0.5 + 1e-12 * scaled)
    return np.sign(values) * whole / factor


_NUMERIC: dict[str, Callable[..., Any]] = {
    "round": _round,
    "abs": np.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "sqrt": np.sqrt,
    "to_real": lambda values: values,
    "to_int": _round,
}


@dataclasses.dataclass(slots=True, frozen=True)
class _Truth:
    """True, false or neither, for each point."""

    true: Any
    false: Any

    def __invert__(self) -> _Truth:
        return _Truth(self.false, self.true)


_Value = Any
"""Numbers with NaN where they are not known, or :class:`_Truth`."""


class Expression:
    """An expression that was checked and can be calculated for points."""

    def __init__(
        self, text: str, fields: Mapping[str, Any], kind: Literal["condition", "number"]
    ) -> None:
        """Check an expression.

        Args:
            text: What the user typed.
            fields: The fields that can be used, by name.
            kind: What the result has to be.

        Raises:
            ToolError: If it is not valid.
        """
        try:
            types: dict[str, Any] = dict.fromkeys(fields, "number")
            if kind == "condition":
                compile_condition(text, types)
            else:
                compile_value(text, types, "number")
            self._tokens = _tokenize(text)
            self._index = 0
            # Without points: finds everything that only works in the database.
            self._run(lambda _: np.empty(0))
        except ExpressionError as exc:
            raise ToolError(str(exc)) from None

    def _run(self, fields: Fields) -> _Value:
        self._index = 0
        self._fields = fields
        with np.errstate(all="ignore"):
            return self._expression()

    def true(self, fields: Fields, count: int) -> Numbers:
        """Return for which points a condition is true.

        Args:
            fields: Returns the values of a field.
            count: Number of points.
        """
        value = self._run(fields)
        # The whole condition can be NULL.
        found = value.true if isinstance(value, _Truth) else False
        return np.broadcast_to(np.asarray(found, bool), count)

    def values(self, fields: Fields, count: int) -> Numbers:
        """Return a number for each point; NaN where it is not known."""
        value = np.broadcast_to(np.asarray(self._run(fields), float), count)
        return np.where(np.isfinite(value), value, np.nan)

    # --- tokens; the parser has checked them already

    @property
    def _token(self) -> _Token:
        return self._tokens[self._index]

    def _next(self) -> _Token:
        token = self._token
        self._index += token.kind != "end"
        return token

    def _accept(self, *texts: str) -> str:
        token = self._token
        if token.kind in ("op", "keyword") and token.text in texts:
            return self._next().text
        return ""

    # --- grammar, loosest binding first

    def _expression(self) -> _Value:
        value = self._all()
        while self._accept("OR"):
            other = _truth(self._all())
            value = _truth(value)
            value = _Truth(value.true | other.true, value.false & other.false)
        return value

    def _all(self) -> _Value:
        value = self._not()
        while self._accept("AND"):
            other = _truth(self._not())
            value = _truth(value)
            value = _Truth(value.true & other.true, value.false | other.false)
        return value

    def _not(self) -> _Value:
        if self._accept("NOT"):
            return ~_truth(self._not())
        return self._comparison()

    def _comparison(self) -> _Value:
        left = self._sum()
        while True:
            if op := self._accept(*_COMPARE):
                left = _compared(op, left, self._sum())
            elif self._accept("IS"):
                negated = self._accept("NOT")
                self._accept("NULL")
                unknown = (
                    ~(left.true | left.false)
                    if isinstance(left, _Truth)
                    else np.isnan(left)
                )
                left = _Truth(unknown, ~unknown)
                left = ~left if negated else left
            elif self._token.kind == "keyword" and self._token.text in (
                *("NOT", "IN", "LIKE", "ILIKE", "BETWEEN"),
            ):
                negated = self._accept("NOT")
                left = self._predicate(left)
                left = ~left if negated else left
            else:
                return left

    def _predicate(self, left: _Value) -> _Truth:
        if self._accept("IN"):
            self._accept("(")
            found = [_compared("=", left, item) for item in self._arguments()]
            result = found[0]
            for one in found[1:]:
                result = _Truth(result.true | one.true, result.false & one.false)
            return result
        if self._accept("BETWEEN"):
            low = _compared(">=", left, self._sum())
            self._accept("AND")
            high = _compared("<=", left, self._sum())
            return _Truth(low.true & high.true, low.false | high.false)
        raise ExpressionError("Points have no text to compare", self._token.pos)

    def _sum(self) -> _Value:
        value = self._product()
        while op := self._accept("+", "-"):
            other = self._product()
            value = value + other if op == "+" else value - other
        if self._token.text == "||":
            raise ExpressionError("Points have no text to join", self._token.pos)
        return value

    def _product(self) -> _Value:
        value = self._sign()
        while op := self._accept("*", "/", "%"):
            other = self._sign()
            if op == "*":
                value = value * other
            else:
                divisor = np.where(np.equal(other, 0), np.nan, other)
                value = (
                    np.divide(value, divisor) if op == "/" else np.fmod(value, divisor)
                )
        return value

    def _sign(self) -> _Value:
        if op := self._accept("-", "+"):
            value = self._sign()
            return -value if op == "-" else value
        return self._primary()

    def _primary(self) -> _Value:
        token = self._next()
        match token.kind:
            case "number":
                return np.float64(token.text)
            case "field":
                return self._field(token.text[1:-1].replace('""', '"'))
            case "word":
                if self._accept("("):
                    return self._function(token)
                return self._field(token.text)
            case "keyword" if token.text in ("TRUE", "FALSE"):
                true = np.bool_(token.text == "TRUE")
                return _Truth(true, ~true)
            case "keyword" if token.text == "NULL":
                return np.float64(np.nan)
            case "keyword" if token.text == "CASE":
                return self._case()
            case "op" if token.text == "(":
                value = self._expression()
                self._accept(")")
                return value
            case "variable":
                raise ExpressionError(
                    f"{token.text} is not known for points", token.pos
                )
        raise ExpressionError("Points only have numbers", token.pos)

    def _field(self, name: str) -> Numbers:
        values = self._fields(name).astype(float)
        return np.where(np.isfinite(values), values, np.nan)

    def _case(self) -> _Value:
        branches = []
        while self._accept("WHEN"):
            condition = self._expression()
            self._accept("THEN")
            branches.append((condition, self._expression()))
        other = self._expression() if self._accept("ELSE") else np.float64(np.nan)
        self._accept("END")
        return _cases(branches, other)

    def _arguments(self) -> list[_Value]:
        found: list[_Value] = []
        while not self._accept(")"):
            found.append(self._expression())
            self._accept(",")
        return found

    def _function(self, token: _Token) -> _Value:
        name = token.text.lower()
        values = self._arguments()
        if name in _NUMERIC and not isinstance(values[0], _Truth):
            return _NUMERIC[name](*values)
        if name == "if":
            return _cases([(values[0], values[1])], values[2])
        if name in ("min", "max", "coalesce") and not any(
            isinstance(v, _Truth) for v in values
        ):
            result = values[0]
            for value in values[1:]:
                if name == "coalesce":
                    result = np.where(np.isnan(result), value, result)
                else:
                    # Values that are not known are left out.
                    result = (np.fmin if name == "min" else np.fmax)(result, value)
            return result
        raise ExpressionError(f"{name}() cannot be used for points", token.pos)


def _truth(value: _Value) -> _Truth:
    if isinstance(value, _Truth):
        return value
    # Only NULL gets here: the parser refuses numbers.
    return _Truth(np.bool_(False), np.bool_(False))


def _compared(op: str, left: _Value, right: _Value) -> _Truth:
    if isinstance(left, _Truth) or isinstance(right, _Truth):
        a, b = _truth(left), _truth(right)
        known = (a.true | a.false) & (b.true | b.false)
        true = _COMPARE[op](a.true, b.true)
    else:
        known = ~(np.isnan(left) | np.isnan(right))
        true = _COMPARE[op](left, right)
    return _Truth(known & true, known & ~true)


def _cases(branches: list[tuple[_Value, _Value]], other: _Value) -> _Value:
    """Return the value of the first branch whose condition is true."""
    truths = isinstance(other, _Truth) or any(
        isinstance(value, _Truth) for _, value in branches
    )
    result = _truth(other) if truths else other
    for condition, value in reversed(branches):
        chosen = _truth(condition).true
        if truths:
            part = _truth(value)
            result = _Truth(
                np.where(chosen, part.true, result.true),
                np.where(chosen, part.false, result.false),
            )
        else:
            result = np.where(chosen, value, result)
    return result
