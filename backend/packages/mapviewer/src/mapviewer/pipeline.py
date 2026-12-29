"""Pipelines: tools connected to each other, as in a model builder.

A pipeline is a graph without loops. One output can feed several steps, and an
input that takes several data sets can be fed by several outputs. Pipelines are
saved as JSON, and can be used like a tool: in batches and in other pipelines.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import graphlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from mapviewer.context import RunContext
from mapviewer.errors import CancelledError, PipelineError, StepError, ToolError
from mapviewer.tools import (
    DATA_TYPES,
    PARAM_KINDS,
    REQUIRED,
    Param,
    Port,
    Registry,
    Tool,
    ToolStep,
    accepts,
)
from mapviewer.tools import tools as default_tools

VERSION = 1
"""Version of the JSON format."""


@dataclasses.dataclass(slots=True, frozen=True)
class Ref:
    """Where data comes from: an output of a step, or an input of the pipeline.

    Attributes:
        port: Name of the output or input.
        step: Id of the step; ``None`` for an input of the pipeline.
    """

    port: str
    step: str | None = None


@dataclasses.dataclass(slots=True, frozen=True)
class ParamRef:
    """Use a parameter of the pipeline as a setting of a step."""

    name: str


@dataclasses.dataclass(slots=True)
class Step:
    """One tool in a pipeline.

    Attributes:
        id: Unique within the pipeline.
        tool: Id of the tool.
        inputs: Sources of each input.
        params: Settings; a value or a :class:`ParamRef`.
        meta: Anything a model builder wants to keep, such as the position.
    """

    id: str
    tool: str
    inputs: dict[str, list[Ref]] = dataclasses.field(default_factory=dict)
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __getitem__(self, port: str) -> Ref:
        """Refer to an output: ``step["result"]``."""
        return Ref(port, self.id)


class Pipeline:
    """Connected tools with inputs, parameters and outputs of their own."""

    def __init__(self, name: str = "", *, registry: Registry | None = None) -> None:
        """Create an empty pipeline.

        Args:
            name: Name for the user.
            registry: Where the tools are looked up.
        """
        self.name = name
        self.registry = default_tools if registry is None else registry
        self.inputs: dict[str, Port] = {}
        self.params: dict[str, Param] = {}
        self.steps: dict[str, Step] = {}
        self.outputs: dict[str, Ref] = {}

    # --- building

    def add_input(self, port: Port) -> Ref:
        """Add an input that is given when the pipeline runs."""
        self._check_new(port.name)
        self.inputs[port.name] = port
        return Ref(port.name)

    def add_param(self, param: Param) -> ParamRef:
        """Add a setting that is given when the pipeline runs."""
        self._check_new(param.name)
        self.params[param.name] = param
        return ParamRef(param.name)

    def _check_new(self, name: str) -> None:
        if name in self.inputs or name in self.params:
            raise ValueError(f"{name!r} already exists in the pipeline")

    def add(
        self,
        tool: Tool | str,
        *,
        id: str | None = None,
        **values: Any,
    ) -> Step:
        """Add a step.

        Args:
            tool: The tool or its id.
            id: Id of the step; made from the id of the tool if left out.
            values: Settings, and sources of inputs: a :class:`Ref`, a step
                (its first output) or a list of these.
        """
        tool_id = tool if isinstance(tool, str) else tool.id
        found = self.registry.get(tool_id)
        if found is None:
            raise ToolError(f"Unknown tool {tool_id!r}")
        if id is None:
            id = _unique(tool_id, self.steps)
        elif id in self.steps:
            raise ValueError(f"The step {id!r} already exists")
        inputs, params = found.split(values)
        step = Step(id, tool_id, params=params)
        for name, sources in inputs.items():
            sources = sources if isinstance(sources, list | tuple) else [sources]
            step.inputs[name] = [self._ref(source) for source in sources]
        self.steps[id] = step
        return step

    def _ref(self, source: Ref | Step) -> Ref:
        if isinstance(source, Ref):
            return source
        if isinstance(source, Step):
            return source[self.registry[source.tool].outputs[0].name]
        raise TypeError("Connect a step, one of its outputs or an input")

    def set_output(self, name: str, source: Ref | Step) -> None:
        """Return data under this name when the pipeline runs."""
        self.outputs[name] = self._ref(source)

    @classmethod
    def of(cls, step: ToolStep) -> Pipeline:
        """Start a pipe with one tool."""
        registry = Registry()
        registry.add(step.tool)
        pipeline = cls(registry=registry)
        pipeline._append(step, None)
        return pipeline

    def __or__(self, other: ToolStep) -> Pipeline:
        """Return a longer pipe; this one stays as it is.

        The next tool reads the first output of the pipe. Its other inputs
        become inputs of the pipeline.
        """
        if not isinstance(other, ToolStep):
            return NotImplemented
        if not self.outputs:
            raise PipelineError(["The pipeline has no output to pipe"])
        pipeline = self.copy()
        if other.tool.id not in pipeline.registry:
            pipeline.registry.add(other.tool)
        pipeline._append(other, next(iter(self.outputs.values())))
        return pipeline

    def copy(self) -> Pipeline:
        """Return an independent copy."""
        new = Pipeline(self.name)
        new.registry = Registry()
        for tool in self.registry.values():
            new.registry.add(tool)
        new.inputs, new.params = dict(self.inputs), dict(self.params)
        new.steps = copy.deepcopy(self.steps)
        new.outputs = dict(self.outputs)
        return new

    def _append(self, item: ToolStep, source: Ref | None) -> None:
        tool = item.tool
        if unknown := item.params.keys() - {p.name for p in tool.params}:
            raise ToolError(f"{tool.id}: unknown parameter {', '.join(unknown)}")
        if source is not None and not tool.inputs:
            raise ToolError(f"{tool.id} has no input, so nothing can be piped to it")
        step = self.add(tool, **item.params)
        for index, port in enumerate(tool.inputs):
            if index == 0 and source is not None:
                step.inputs[port.name] = [source]
            elif index == 0 or not port.optional:
                name = port.name
                if name in self.inputs or name in self.params:
                    name = _unique(f"{step.id}_{port.name}", self.inputs)
                step.inputs[port.name] = [
                    self.add_input(dataclasses.replace(port, name=name))
                ]
        self.outputs = {p.name: step[p.name] for p in tool.outputs}

    # --- checking

    def problems(self) -> list[str]:
        """List everything that keeps the pipeline from running."""
        found: list[str] = []
        if not self.steps:
            found.append("The pipeline has no steps")
        for step in self.steps.values():
            tool = self.registry.get(step.tool)
            if tool is None:
                found.append(f"{step.id}: unknown tool {step.tool!r}")
                continue
            found += self._input_problems(step, tool)
            found += self._param_problems(step, tool)
        if not self.outputs:
            found.append("The pipeline has no output")
        for name, ref in self.outputs.items():
            if ref.step is None or self._source(ref) is None:
                found.append(f"Output {name}: {_text(ref)} does not exist")
        try:
            self._order()
        except graphlib.CycleError as exc:
            found.append(f"The steps form a loop: {' > '.join(exc.args[1])}")
        return found

    def check(self) -> None:
        """Raise :class:`PipelineError` if the pipeline cannot run."""
        if problems := self.problems():
            raise PipelineError(problems)

    def _source(self, ref: Ref, seen: frozenset[str] = frozenset()) -> Port | None:
        """Return what a reference points to, with its type in this pipeline."""
        if ref.step is None:
            return self.inputs.get(ref.port)
        step = self.steps.get(ref.step)
        tool = self.registry.get(step.tool) if step else None
        if step is None or tool is None:
            return None
        port = next((p for p in tool.outputs if p.name == ref.port), None)
        if port is None or not port.follows or step.id in seen:
            return port
        sources = [
            self._source(r, seen | {step.id}) for r in step.inputs.get(port.follows, [])
        ]
        vector = bool(sources) and all(s and s.type == "vector" for s in sources)
        return dataclasses.replace(
            port, type="vector" if vector else port.type, follows=""
        )

    def _input_problems(self, step: Step, tool: Tool) -> list[str]:
        found = []
        ports = {p.name: p for p in tool.inputs}
        for name in step.inputs.keys() - ports.keys():
            found.append(f"{step.id}: there is no input {name!r}")
        for port in tool.inputs:
            refs = step.inputs.get(port.name, [])
            if not refs and not port.optional:
                found.append(f"{step.id}: the input {port.name} is not connected")
            if len(refs) > 1 and not port.many:
                found.append(f"{step.id}: the input {port.name} takes only one source")
            for ref in refs:
                source = self._source(ref)
                if source is None:
                    # The unknown tool of the other step is reported there.
                    other = self.steps.get(ref.step or "")
                    if other is None or other.tool in self.registry:
                        found.append(f"{step.id}: {_text(ref)} does not exist")
                    continue
                if not accepts(port.type, source.type):
                    found.append(
                        f"{step.id}: the input {port.name} needs {port.type},"
                        f" but {_text(ref)} is {source.type}"
                    )
                if source.many and not port.many:
                    found.append(
                        f"{step.id}: the input {port.name} takes only one data set,"
                        f" but {_text(ref)} can hold several"
                    )
        return found

    def _param_problems(self, step: Step, tool: Tool) -> list[str]:
        found = []
        params = {p.name: p for p in tool.params}
        for name in step.params.keys() - params.keys():
            found.append(f"{step.id}: there is no parameter {name!r}")
        for param in tool.params:
            value = step.params.get(param.name, param.default)
            if isinstance(value, ParamRef):
                if value.name not in self.params:
                    found.append(
                        f"{step.id}: the pipeline has no parameter {value.name!r}"
                    )
            elif value is REQUIRED:
                found.append(f"{step.id}: {param.name} needs a value")
            else:
                try:
                    param.check(value)
                except ToolError as exc:
                    found.append(f"{step.id}: {exc}")
        return found

    def _order(self) -> list[str]:
        """Return the steps so that each comes after its sources."""
        sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()
        for step in self.steps.values():
            sources = [
                ref.step
                for refs in step.inputs.values()
                for ref in refs
                if ref.step in self.steps
            ]
            sorter.add(step.id, *(s for s in sources if s is not None))
        return list(sorter.static_order())

    # --- running

    def run(
        self,
        inputs: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        context: RunContext | None = None,
    ) -> dict[str, Any]:
        """Run all steps.

        Results between steps are dropped as soon as no later step needs them.

        Args:
            inputs: Data by name of the input.
            params: Settings by name.
            context: Log, progress and resources.

        Returns:
            The outputs by name.

        Raises:
            PipelineError: If the pipeline is not complete.
            StepError: If a step fails.
            CancelledError: If the run is cancelled.
        """
        return self.as_tool().run(inputs, params, context)

    def as_tool(self, id_: str = "pipeline", name: str | None = None) -> Tool:
        """Return the pipeline as a tool, for batches and other pipelines.

        Later changes to the pipeline do not affect the tool.

        Raises:
            PipelineError: If the pipeline is not complete.
        """
        self.check()
        frozen = self.copy()

        def function(context: RunContext, **values: Any) -> Any:
            outputs = frozen._run(context, values)
            return next(iter(outputs.values())) if len(outputs) == 1 else outputs

        outputs = []
        for output, ref in frozen.outputs.items():
            source = frozen._source(ref)
            assert source is not None  # noqa: S101 - checked above
            outputs.append(dataclasses.replace(source, name=output))
        return Tool(
            id=id_,
            name=name or self.name or "Pipeline",
            function=function,
            inputs=tuple(frozen.inputs.values()),
            outputs=tuple(outputs),
            params=tuple(frozen.params.values()),
        )

    def __call__(
        self, *data: Any, context: RunContext | None = None, **values: Any
    ) -> Any:
        """Run the pipeline from a script, as :meth:`Tool.__call__`."""
        return self.as_tool()(*data, context=context, **values)

    def _run(self, context: RunContext, values: Mapping[str, Any]) -> dict[str, Any]:
        order = self._order()
        uses = collections.Counter(
            ref
            for step in self.steps.values()
            for refs in step.inputs.values()
            for ref in refs
        )
        uses.update(self.outputs.values())
        data: dict[Ref, Any] = {Ref(name): values[name] for name in self.inputs}
        for number, id_ in enumerate(order):
            step, tool = self.steps[id_], self.registry[self.steps[id_].tool]

            def report(fraction: float, done: int = number) -> None:
                context.progress((done + fraction) / len(order))

            child = context.child(id_, report)
            child.log(f"{tool.name} started")
            try:
                results = tool.run(
                    self._gather(step, tool, data),
                    {
                        key: values[v.name] if isinstance(v, ParamRef) else v
                        for key, v in step.params.items()
                    },
                    child,
                )
            except CancelledError:
                raise
            except StepError as exc:  # from a pipeline used as a tool
                raise StepError(f"{id_}/{exc.step}", str(exc.__cause__)) from (
                    exc.__cause__
                )
            except Exception as exc:
                child.log(str(exc) or type(exc).__name__, "error")
                raise StepError(id_, str(exc) or type(exc).__name__) from exc
            child.log(f"{tool.name} finished")
            report(1)
            for port, result in results.items():
                if uses[Ref(port, id_)]:
                    data[Ref(port, id_)] = result
            for refs in step.inputs.values():
                for ref in refs:
                    uses[ref] -= 1
                    if not uses[ref]:
                        data.pop(ref, None)
        return {name: data[ref] for name, ref in self.outputs.items()}

    def _gather(
        self, step: Step, tool: Tool, data: Mapping[Ref, Any]
    ) -> dict[str, Any]:
        gathered: dict[str, Any] = {}
        for port in tool.inputs:
            refs = step.inputs.get(port.name, [])
            if port.many:
                values: list[Any] = []
                for ref in refs:
                    source = self._source(ref)
                    if source is not None and source.many:
                        values += data[ref] or []
                    elif data[ref] is not None:
                        values.append(data[ref])
                gathered[port.name] = values
            elif refs:
                gathered[port.name] = data[refs[0]]
        return gathered

    # --- saving

    def to_dict(self) -> dict[str, Any]:
        """Return the pipeline as JSON data."""

        def param(p: Param) -> dict[str, Any]:
            data = {k: v for k, v in dataclasses.asdict(p).items() if v or v == 0}
            data.pop("default", None)
            if p.default is not REQUIRED:
                data["default"] = p.default
            return data

        return {
            "version": VERSION,
            "name": self.name,
            "inputs": [
                {k: v for k, v in dataclasses.asdict(p).items() if v}
                for p in self.inputs.values()
            ],
            "params": [param(p) for p in self.params.values()],
            "steps": [
                {
                    "id": s.id,
                    "tool": s.tool,
                    "inputs": {
                        k: [_ref_to_dict(r) for r in refs]
                        for k, refs in s.inputs.items()
                    },
                    "params": {
                        k: {"param": v.name}
                        if isinstance(v, ParamRef)
                        else {"value": v}
                        for k, v in s.params.items()
                    },
                    **({"meta": s.meta} if s.meta else {}),
                }
                for s in self.steps.values()
            ],
            "outputs": {k: _ref_to_dict(r) for k, r in self.outputs.items()},
        }

    def to_json(self) -> str:
        """Return the pipeline as JSON text."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, registry: Registry | None = None
    ) -> Pipeline:
        """Read a pipeline from JSON data.

        Only the format is checked, so that an unfinished pipeline can be
        opened again. Use :meth:`problems` before running it.

        Raises:
            PipelineError: If the data has the wrong format.
        """
        try:
            if data["version"] != VERSION:
                raise PipelineError([f"Unknown version {data['version']!r}"])
            pipeline = cls(data.get("name", ""), registry=registry)
            for item in data.get("inputs", []):
                port = Port(**item)
                if port.type not in DATA_TYPES:
                    raise PipelineError([f"Unknown data type {port.type!r}"])
                pipeline.add_input(port)
            for item in data.get("params", []):
                param = Param(**{**item, "choices": tuple(item.get("choices", ()))})
                if param.kind not in PARAM_KINDS:
                    raise PipelineError([f"Unknown parameter type {param.kind!r}"])
                pipeline.add_param(param)
            for item in data["steps"]:
                step = Step(
                    id=item["id"],
                    tool=item["tool"],
                    inputs={
                        k: [Ref(**r) for r in refs]
                        for k, refs in item.get("inputs", {}).items()
                    },
                    params={
                        k: ParamRef(v["param"]) if "param" in v else v["value"]
                        for k, v in item.get("params", {}).items()
                    },
                    meta=dict(item.get("meta", {})),
                )
                if step.id in pipeline.steps:
                    raise PipelineError([f"Two steps have the id {step.id!r}"])
                pipeline.steps[step.id] = step
            pipeline.outputs = {k: Ref(**r) for k, r in data.get("outputs", {}).items()}
        except KeyError as exc:
            raise PipelineError([f"{exc.args[0]!r} is missing"]) from exc
        except (TypeError, ValueError, AttributeError) as exc:
            raise PipelineError([f"Not a pipeline: {exc}"]) from exc
        return pipeline

    @classmethod
    def from_json(cls, text: str, *, registry: Registry | None = None) -> Pipeline:
        """Read a pipeline from JSON text."""
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise PipelineError([f"Not JSON: {exc}"]) from exc
        return cls.from_dict(data, registry=registry)


def _unique(name: str, taken: Mapping[str, Any] | Sequence[str]) -> str:
    if name not in taken:
        return name
    number = 2
    while f"{name}_{number}" in taken:
        number += 1
    return f"{name}_{number}"


def _text(ref: Ref) -> str:
    return f"{ref.step}.{ref.port}" if ref.step else f"the input {ref.port}"


def _ref_to_dict(ref: Ref) -> dict[str, str]:
    return {"port": ref.port} | ({"step": ref.step} if ref.step else {})
