"""Formulas on rasters, checked and rewritten before numexpr sees them.

The text of the user is parsed with :mod:`ast`; only names of rasters, numbers,
operators and the listed functions are accepted. The formula for numexpr is then
written from that tree, so nothing of the original text is passed on.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import re
from collections.abc import Mapping

from mapviewer.errors import ToolError

MAX_LENGTH = 2000
"""Longest accepted formula, in characters."""

_MAX_OUTPUT = 20_000
_MAX_DEPTH = 60

FUNCTIONS = {
    "abs": "abs",
    "sqrt": "sqrt",
    "exp": "exp",
    "ln": "log",
    "log": "log",
    "log10": "log10",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "floor": "floor",
    "ceil": "ceil",
}
"""Functions of one number, and what they are called in numexpr."""

OTHER_FUNCTIONS = ("where", "if", "min", "max", "atan2", "round")
_CONSTANTS = {"pi": math.pi, "e": math.e}
_OPERATORS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Pow: "**",
}
_COMPARISONS: dict[type[ast.cmpop], str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}

HELP = (
    "Operators + - * / // % ** ( ), comparisons, and, or, not; functions "
    + ", ".join(sorted({*FUNCTIONS, *OTHER_FUNCTIONS} - {"if"}))
    + "; constants pi and e"
)


@dataclasses.dataclass(slots=True, frozen=True)
class Formula:
    """A checked formula.

    Attributes:
        text: Formula for numexpr.
        names: Names of rasters it uses, in lower case.
        condition: Whether the result is yes or no.
    """

    text: str
    names: frozenset[str]
    condition: bool


@dataclasses.dataclass(slots=True, frozen=True)
class _Part:
    text: str
    condition: bool = False


def parse_formula(text: str, names: Mapping[str, str]) -> Formula:
    """Check a formula.

    Args:
        text: What the user typed.
        names: Accepted names in lower case, and the variable for each.

    Raises:
        ToolError: If it is not valid.
    """
    if not text.strip():
        raise ToolError("Enter a formula")
    if len(text) > MAX_LENGTH:
        raise ToolError(f"The formula is longer than {MAX_LENGTH} characters")
    cleaned = re.sub(r"\bif\s*\(", "where(", text, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(and|or|not)\b", lambda m: m[0].lower(), cleaned, flags=re.IGNORECASE
    )
    cleaned = " ".join(cleaned.replace("<>", "!=").split())
    try:
        tree = ast.parse(cleaned, mode="eval")
        writer = _Writer(names)
        part = writer.write(tree.body, 0)
    except SyntaxError as exc:
        raise ToolError(f"The formula is not valid: {exc.msg}") from None
    except (RecursionError, MemoryError, ValueError):
        raise ToolError("The formula is not valid") from None
    if not writer.used:
        raise ToolError("The formula does not use any raster")
    return Formula(part.text, frozenset(writer.used), part.condition)


class _Writer:
    def __init__(self, names: Mapping[str, str]) -> None:
        self.names = names
        self.used: set[str] = set()

    def write(self, node: ast.expr, depth: int) -> _Part:
        if depth > _MAX_DEPTH:
            raise ToolError("The formula has too many levels of brackets")
        part = self._write(node, depth + 1)
        if len(part.text) > _MAX_OUTPUT:
            raise ToolError("The formula is too long")
        return part

    def number(self, node: ast.expr, depth: int) -> str:
        part = self.write(node, depth)
        return f"where({part.text}, 1.0, 0.0)" if part.condition else part.text

    def condition(self, node: ast.expr, depth: int) -> str:
        part = self.write(node, depth)
        return part.text if part.condition else f"({part.text} != 0.0)"

    def _write(self, node: ast.expr, depth: int) -> _Part:
        match node:
            case ast.Constant(value=value):
                return _Part(_constant(value))
            case ast.Name(id=name):
                return self._name(name)
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return _Part(f"(~{self.condition(operand, depth)})", True)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return _Part(f"(-{self.number(operand, depth)})")
            case ast.UnaryOp(op=ast.UAdd(), operand=operand):
                return _Part(self.number(operand, depth))
            case ast.BinOp(left=left, op=op, right=right):
                return self._operation(left, op, right, depth)
            case ast.BoolOp(op=op, values=values):
                sign = " & " if isinstance(op, ast.And) else " | "
                parts = [self.condition(value, depth) for value in values]
                return _Part(f"({sign.join(parts)})", True)
            case ast.Compare():
                return self._comparison(node, depth)
            case ast.Call(func=ast.Name(id=name), args=arguments, keywords=[]):
                return self._call(name.lower(), arguments, depth)
        raise ToolError("The formula has a part that is not allowed. " + HELP)

    def _name(self, name: str) -> _Part:
        key = name.lower()
        if key in self.names:
            self.used.add(key)
            return _Part(self.names[key])
        if key in _CONSTANTS:
            return _Part(repr(_CONSTANTS[key]))
        known = ", ".join(sorted(self.names)[:30])
        raise ToolError(f'"{name}" is not known. Names of rasters: {known}')

    def _operation(
        self, left: ast.expr, op: ast.operator, right: ast.expr, depth: int
    ) -> _Part:
        a, b = self.number(left, depth), self.number(right, depth)
        if isinstance(op, ast.FloorDiv):
            return _Part(f"floor({a} / {b})")
        if isinstance(op, ast.Mod):
            return _Part(f"({a} - {b} * floor({a} / {b}))")
        sign = _OPERATORS.get(type(op))
        if sign is None:
            hint = "; use ** for powers" if isinstance(op, ast.BitXor) else ""
            raise ToolError("The formula has an operator that is not known" + hint)
        return _Part(f"({a} {sign} {b})")

    def _comparison(self, node: ast.Compare, depth: int) -> _Part:
        values = [self.number(v, depth) for v in (node.left, *node.comparators)]
        parts = []
        for number, op in enumerate(node.ops):
            sign = _COMPARISONS.get(type(op))
            if sign is None:
                raise ToolError("The formula has a comparison that is not known")
            parts.append(f"({values[number]} {sign} {values[number + 1]})")
        text = parts[0] if len(parts) == 1 else f"({' & '.join(parts)})"
        return _Part(text, True)

    def _call(self, name: str, arguments: list[ast.expr], depth: int) -> _Part:
        def need(count: int, more: bool = False) -> None:
            if len(arguments) < count or (len(arguments) > count and not more):
                least = "at least " if more else ""
                raise ToolError(f"{name}() needs {least}{count} values")

        if name in FUNCTIONS:
            need(1)
            return _Part(f"{FUNCTIONS[name]}({self.number(arguments[0], depth)})")
        if name in ("where", "if"):
            need(3)
            chosen = self.condition(arguments[0], depth)
            first, second = (self.number(a, depth) for a in arguments[1:])
            return _Part(f"where({chosen}, {first}, {second})")
        if name in ("min", "max"):
            need(2, more=True)
            sign = "<" if name == "min" else ">"
            text = self.number(arguments[0], depth)
            for argument in arguments[1:]:
                other = self.number(argument, depth)
                text = f"where({text} {sign} {other}, {text}, {other})"
                if len(text) > _MAX_OUTPUT:
                    raise ToolError("The formula is too long")
            return _Part(text)
        if name == "atan2":
            need(2)
            first, second = (self.number(a, depth) for a in arguments)
            return _Part(f"arctan2({first}, {second})")
        if name == "round":
            need(1)
            return _Part(f"floor({self.number(arguments[0], depth)} + 0.5)")
        raise ToolError(f"There is no function {name}(). {HELP}")


def _constant(value: object) -> str:
    # Whole numbers are written with a decimal point, so that 1 / 2 is 0.5.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ToolError("The formula can only hold numbers, not text")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ToolError("The formula has a number that is too large")
    return repr(number)
