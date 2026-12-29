"""Tools: what they are called, what goes in and out, and how to run them."""

from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, get_args

from mapviewer.context import RunContext
from mapviewer.errors import ToolError

if TYPE_CHECKING:
    from mapviewer.pipeline import Pipeline

DataType = Literal[
    "vector",
    "raster",
    "table",
    "point_cloud",
    "file",
    "url",
    "model",
    "selection",
    "report",
    "any",
]
"""Kinds of data that tools exchange. ``model`` is a trained model."""

ParamKind = Literal[
    "number",
    "integer",
    "text",
    "boolean",
    "choice",
    "field",
    "expression",
    "crs",
    "extent",
]
"""Kinds of settings; the dialog has one control for each."""

REQUIRED: Any = type("Required", (), {"__repr__": lambda _self: "REQUIRED"})()
"""Default of a parameter that has to be given."""


_LARGEST = 2**63 - 1
"""Largest whole number that a database can store."""


def accepts(input_type: str, output_type: str) -> bool:
    """Whether an output can be connected to an input.

    A vector layer also counts as a table: its attributes are used.
    """
    return (
        input_type == output_type
        or "any" in (input_type, output_type)
        or (input_type == "table" and output_type == "vector")
    )


@dataclasses.dataclass(slots=True, frozen=True)
class Port:
    """An input or output of a tool.

    Attributes:
        name: Argument name of the function, or key of its result.
        type: Kind of data.
        many: Holds several data sets, as a list.
        optional: The input can be left out; the function then gets ``None``.
        help: Text for the dialog.
        follows: For outputs: name of an input. If a vector layer is given
            there, the output is a vector layer too, whatever its type says.
    """

    name: str
    type: DataType
    many: bool = False
    optional: bool = False
    help: str = ""
    follows: str = ""


@dataclasses.dataclass(slots=True, frozen=True)
class Param:
    """A setting of a tool.

    Attributes:
        name: Argument name of the function.
        kind: Kind of value.
        default: Value if none is given; :data:`REQUIRED` if there is none.
        choices: Allowed values of a ``choice``.
        minimum: Smallest allowed number.
        maximum: Largest allowed number.
        help: Text for the dialog.
    """

    name: str
    kind: ParamKind
    default: Any = REQUIRED
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    help: str = ""

    def check(self, value: Any) -> Any:
        """Return the value in its proper type.

        Raises:
            ToolError: If the value does not fit.
        """
        if value is None and self.default is None:
            return None
        match self.kind:
            case "number" | "integer":
                return self._check_number(value)
            case "boolean":
                if not isinstance(value, bool):
                    raise ToolError(f"{self.name}: expected true or false")
            case "choice":
                if value not in self.choices:
                    raise ToolError(
                        f"{self.name}: expected one of {', '.join(self.choices)}"
                    )
            case "extent":
                return self._check_extent(value)
            case "crs":
                if isinstance(value, bool) or not isinstance(value, int | str):
                    raise ToolError(f"{self.name}: expected an EPSG code or WKT")
            case _:
                if not isinstance(value, str):
                    raise ToolError(f"{self.name}: expected text")
                if "\0" in value:
                    raise ToolError(f"{self.name}: contains an invalid character")
        return value

    def _check_number(self, value: Any) -> float | int:
        whole = self.kind == "integer"
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or (whole and value != int(value))
        ):
            wanted = "a whole number" if whole else "a number"
            raise ToolError(f"{self.name}: expected {wanted}")
        if self.minimum is not None and value < self.minimum:
            raise ToolError(f"{self.name}: must be at least {self.minimum:g}")
        if self.maximum is not None and value > self.maximum:
            raise ToolError(f"{self.name}: must be at most {self.maximum:g}")
        if whole and abs(value) > _LARGEST:
            raise ToolError(f"{self.name}: the number is too large")
        return int(value) if whole else float(value)

    def _check_extent(self, value: Any) -> tuple[float, ...]:
        try:
            box = tuple(float(v) for v in value)
        except (TypeError, ValueError):
            box = ()
        if (
            len(box) != 4
            or not all(map(math.isfinite, box))
            or box[0] > box[2]
            or box[1] > box[3]
        ):
            raise ToolError(f"{self.name}: expected minx, miny, maxx, maxy")
        return box


@dataclasses.dataclass(slots=True, frozen=True)
class Tool:
    """A tool that can be run, piped and used in batches.

    Attributes:
        id: Unique id; the same as in the catalogue, if the tool is listed.
        name: Name for the user.
        function: Called as ``function(context, **inputs, **params)``. Returns
            the output, or a mapping by port name if there are several.
        inputs: Data that goes in.
        outputs: Data that comes out.
        params: Settings.
        help: Description for the help section of the dialog.
    """

    id: str
    name: str
    function: Callable[..., Any]
    inputs: tuple[Port, ...] = ()
    outputs: tuple[Port, ...] = (Port("result", "any"),)
    params: tuple[Param, ...] = ()
    help: str = ""

    def __post_init__(self) -> None:
        """Check that the names can be told apart."""
        names = [p.name for p in (*self.inputs, *self.params)]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.id}: two inputs or parameters share a name")
        if not self.outputs or len({p.name for p in self.outputs}) != len(self.outputs):
            raise ValueError(f"{self.id}: outputs need different names")
        inputs = {p.name for p in self.inputs}
        if any(p.follows and p.follows not in inputs for p in self.outputs):
            raise ValueError(f"{self.id}: an output follows an unknown input")

    def check_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Check settings and add defaults.

        Raises:
            ToolError: If one is unknown, missing or does not fit.
        """
        unknown = params.keys() - {p.name for p in self.params}
        if unknown:
            raise ToolError(f"Unknown parameter {', '.join(sorted(unknown))}")
        checked = {}
        for param in self.params:
            value = params.get(param.name, param.default)
            if value is REQUIRED:
                raise ToolError(f"{param.name}: a value is needed")
            checked[param.name] = param.check(value)
        return checked

    def _check_inputs(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        unknown = inputs.keys() - {p.name for p in self.inputs}
        if unknown:
            raise ToolError(f"Unknown input {', '.join(sorted(unknown))}")
        checked = {}
        for port in self.inputs:
            value = inputs.get(port.name)
            if port.many and value is not None:
                value = list(value) if isinstance(value, list | tuple) else [value]
                value = value or None
            if value is None and not port.optional:
                raise ToolError(f"{port.name}: an input is needed")
            checked[port.name] = value
        return checked

    def run(
        self,
        inputs: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        context: RunContext | None = None,
    ) -> dict[str, Any]:
        """Run the tool.

        Args:
            inputs: Data by input name.
            params: Settings by name; defaults are used for the others.
            context: Log, progress and resources.

        Returns:
            The outputs by name.

        Raises:
            ToolError: If inputs or settings do not fit, or the tool fails.
        """
        context = context or RunContext()
        arguments = self._check_inputs(inputs or {}) | self.check_params(params or {})
        context.check_cancelled()
        result = self.function(context, **arguments)
        if len(self.outputs) == 1:
            return {self.outputs[0].name: result}
        wanted = {p.name for p in self.outputs}
        if not isinstance(result, Mapping) or result.keys() != wanted:
            raise ToolError(f"{self.id} did not return {', '.join(sorted(wanted))}")
        return dict(result)

    def split(self, values: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Separate values by name into inputs and settings."""
        names = {p.name for p in self.inputs}
        return (
            {k: v for k, v in values.items() if k in names},
            {k: v for k, v in values.items() if k not in names},
        )

    def __call__(
        self, *data: Any, context: RunContext | None = None, **values: Any
    ) -> Any:
        """Run the tool from a script.

        Args:
            data: Inputs in the order of :attr:`inputs`.
            context: Log, progress and resources.
            values: Other inputs, and settings, by name.

        Returns:
            The output, or a dictionary if there are several.
        """
        if len(data) > len(self.inputs):
            raise ToolError(f"{self.id} takes at most {len(self.inputs)} inputs")
        named = {
            port.name: value for port, value in zip(self.inputs, data, strict=False)
        }
        if twice := named.keys() & values.keys():
            raise ToolError(f"{', '.join(sorted(twice))}: given twice")
        inputs, params = self.split(named | values)
        outputs = self.run(inputs, params, context)
        return next(iter(outputs.values())) if len(outputs) == 1 else outputs

    def step(self, **params: Any) -> ToolStep:
        """Prepare the tool for a pipe: ``a.step(x=1) | b.step()``."""
        return ToolStep(self, params)

    def describe(self) -> dict[str, Any]:
        """Describe the tool as JSON data, for the dialog and the API."""

        def port(p: Port) -> dict[str, Any]:
            return dataclasses.asdict(p)

        def param(p: Param) -> dict[str, Any]:
            data = dataclasses.asdict(p)
            data["required"] = p.default is REQUIRED
            data["choices"] = list(p.choices)
            if data["required"]:
                data["default"] = None
            return data

        return {
            "id": self.id,
            "name": self.name,
            "help": self.help,
            "inputs": [port(p) for p in self.inputs],
            "outputs": [port(p) for p in self.outputs],
            "params": [param(p) for p in self.params],
        }


@dataclasses.dataclass(slots=True, frozen=True)
class ToolStep:
    """A tool with its settings, ready to be piped with ``|``."""

    tool: Tool
    params: Mapping[str, Any]

    def __or__(self, other: ToolStep) -> Pipeline:
        """Send the first output of this tool to the first input of the next."""
        from mapviewer.pipeline import Pipeline

        if not isinstance(other, ToolStep):
            return NotImplemented
        return Pipeline.of(self) | other


class Registry(Mapping[str, Tool]):
    """Tools by id. ``registry.buffer`` is short for ``registry["buffer"]``."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._tools: dict[str, Tool] = {}

    def __getitem__(self, id_: str) -> Tool:
        """Return a tool."""
        return self._tools[id_]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the ids, in the order the tools were added."""
        return iter(self._tools)

    def __len__(self) -> int:
        """Return the number of tools."""
        return len(self._tools)

    def __getattr__(self, name: str) -> Tool:
        """Return a tool as an attribute."""
        if not name.startswith("_") and name in self._tools:
            return self._tools[name]
        raise AttributeError(f"There is no tool {name!r}")

    def add(self, tool: Tool) -> Tool:
        """Add a tool.

        Raises:
            ValueError: If the id is already used, or hidden by a method of
                the registry, as ``registry.items`` would be.
        """
        if hasattr(type(self), tool.id):
            raise ValueError(f"A tool cannot be called {tool.id!r}")
        if tool.id in self._tools:
            raise ValueError(f"The tool {tool.id!r} already exists")
        self._tools[tool.id] = tool
        return tool

    def tool(
        self,
        id_: str,
        name: str,
        *,
        inputs: Sequence[Port] = (),
        outputs: Sequence[Port] = (Port("result", "any"),),
        params: Sequence[Param] = (),
    ) -> Callable[[Callable[..., Any]], Tool]:
        """Turn a function into a tool; its docstring becomes the help."""

        def register(function: Callable[..., Any]) -> Tool:
            return self.add(
                Tool(
                    id=id_,
                    name=name,
                    function=function,
                    inputs=tuple(inputs),
                    outputs=tuple(outputs),
                    params=tuple(params),
                    help=inspect.getdoc(function) or "",
                )
            )

        return register


tools = Registry()
"""The tools that come with the package, and those that scripts add."""

DATA_TYPES: tuple[str, ...] = get_args(DataType)
PARAM_KINDS: tuple[str, ...] = get_args(ParamKind)
