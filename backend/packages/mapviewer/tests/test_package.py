"""Tools, pipelines and batches, with small tools that work on numbers."""

from __future__ import annotations

import json
import threading
import weakref
from typing import Any

import pytest

from mapviewer import (
    BatchResult,
    CancelledError,
    Param,
    ParamRef,
    Pipeline,
    PipelineError,
    Port,
    Ref,
    Registry,
    RunContext,
    StepError,
    ToolError,
    expand,
    run_batch,
)
from mapviewer import tools as builtin_tools

LAYER = Port("layer", "vector")
RESULT = Port("result", "vector")


@pytest.fixture
def tools() -> Registry:
    """Layers are lists of numbers here."""
    registry = Registry()

    @registry.tool(
        "plus",
        "Plus",
        inputs=[LAYER],
        outputs=[RESULT],
        params=[Param("amount", "number", minimum=0)],
    )
    def add(ctx: RunContext, layer: list[float], amount: float) -> list[float]:
        """Add an amount to every number."""
        ctx.log(f"adding {amount:g}")
        ctx.progress(0.5)
        return [v + amount for v in layer]

    @registry.tool(
        "split",
        "Split",
        inputs=[LAYER],
        outputs=[Port("small", "vector"), Port("large", "vector")],
        params=[Param("limit", "number", default=10)],
    )
    def split(_ctx: RunContext, layer: list[float], limit: float) -> dict[str, Any]:
        return {
            "small": [v for v in layer if v < limit],
            "large": [v for v in layer if v >= limit],
        }

    @registry.tool(
        "merge",
        "Merge",
        inputs=[Port("layers", "vector", many=True)],
        outputs=[RESULT],
    )
    def merge(_ctx: RunContext, layers: list[Any]) -> tuple[float, ...]:
        return tuple(v for layer in layers for v in layer)

    @registry.tool(
        "clip", "Clip", inputs=[LAYER, Port("overlay", "vector")], outputs=[RESULT]
    )
    def clip(_ctx: RunContext, layer: Any, overlay: Any) -> list[float]:
        return [v for v in layer if v in overlay]

    @registry.tool(
        "count", "Count", inputs=[Port("rows", "table")], outputs=[Port("n", "report")]
    )
    def count(_ctx: RunContext, rows: Any) -> int:
        return len(rows)

    @registry.tool("fail", "Fail", inputs=[LAYER], outputs=[RESULT])
    def fail(_ctx: RunContext, layer: Any) -> Any:
        raise ValueError(f"cannot read {layer}")

    return registry


class TestTool:
    def test_call_from_a_script(self, tools: Registry) -> None:
        assert tools.plus([1, 2], amount=1) == [2, 3]
        assert tools["plus"](layer=[1], amount=1) == [2]
        assert tools.split([1, 20]) == {"small": [1], "large": [20]}

    def test_run_returns_outputs_by_name(self, tools: Registry) -> None:
        assert tools.plus.run({"layer": [1]}, {"amount": 2}) == {"result": [3]}

    @pytest.mark.parametrize(
        ("inputs", "params", "message"),
        [
            ({}, {"amount": 1}, "layer: an input is needed"),
            ({"layer": [1]}, {}, "amount: a value is needed"),
            ({"layer": [1]}, {"amount": -1}, "at least 0"),
            ({"layer": [1]}, {"amount": "1"}, "expected a number"),
            ({"layer": [1]}, {"amount": True}, "expected a number"),
            ({"layer": [1]}, {"amount": float("nan")}, "expected a number"),
            ({"layer": [1]}, {"amount": 1, "x": 1}, "Unknown parameter x"),
            ({"layer": [1], "y": 1}, {"amount": 1}, "Unknown input y"),
        ],
    )
    def test_wrong_values(
        self, tools: Registry, inputs: Any, params: Any, message: str
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.plus.run(inputs, params)

    def test_arrays_are_not_compared(self, tools: Registry) -> None:
        class Array:
            def __eq__(self, _other: object) -> bool:
                raise ValueError("ambiguous, as in NumPy")

            __hash__ = None  # type: ignore[assignment]

            def __len__(self) -> int:
                return 7

        assert tools.count(Array()) == 7
        with pytest.raises(ToolError, match="layers: an input is needed"):
            tools.merge([])

    def test_input_given_twice(self, tools: Registry) -> None:
        with pytest.raises(ToolError, match="given twice"):
            tools.plus([1], layer=[2], amount=1)

    def test_describe_is_json(self, tools: Registry) -> None:
        described = json.loads(json.dumps(tools.plus.describe()))
        assert described["help"] == "Add an amount to every number."
        assert described["params"][0]["required"] is True
        assert described["inputs"][0]["type"] == "vector"

    def test_registry(self, tools: Registry) -> None:
        assert "plus" in tools
        with pytest.raises(AttributeError):
            _ = tools.nothing
        with pytest.raises(ValueError, match="already exists"):
            tools.tool("plus", "Again")(lambda _ctx: None)
        with pytest.raises(ValueError, match="cannot be called"):
            tools.tool("items", "Hidden by a method")(lambda _ctx: None)
        assert isinstance(builtin_tools, Registry)


@pytest.mark.parametrize(
    ("param", "good", "bad"),
    [
        (Param("p", "integer"), 3.0, 3.5),
        (Param("p", "choice", choices=("a", "b")), "a", "c"),
        (Param("p", "boolean"), True, 1),
        (Param("p", "crs"), 3765, 1.5),
        (Param("p", "field"), "name", 5),
        (Param("p", "extent"), [0, 0, 1, 1], [1, 0, 0, 1]),
        (Param("p", "extent"), [0, 0, 1, 1], None),
        (Param("p", "number", maximum=5), 5, 6),
        (Param("p", "integer"), 2**63 - 1, 2**63),
        (Param("p", "text"), "č 'x' %", "a\0b"),
        (Param("p", "expression"), "1 + 1", "'\0'"),
    ],
)
def test_param_kinds(param: Param, good: Any, bad: Any) -> None:
    param.check(good)
    with pytest.raises(ToolError, match=r"^p: "):
        param.check(bad)


class TestPipe:
    def test_pipe_operator(self, tools: Registry) -> None:
        pipe = (
            tools.plus.step(amount=1) | tools.plus.step(amount=2) | tools.count.step()
        )
        assert pipe([1, 2, 3]) == 3
        assert list(pipe.steps) == ["plus", "plus_2", "count"]

    def test_a_pipe_can_be_continued_twice(self, tools: Registry) -> None:
        start = tools.plus.step(amount=1) | tools.plus.step(amount=1)
        a, b = start | tools.plus.step(amount=10), start | tools.count.step()
        assert start([0]) == [2]
        assert a([0]) == [12]
        assert b([0]) == 1

    def test_other_inputs_become_inputs_of_the_pipe(self, tools: Registry) -> None:
        pipe = tools.plus.step(amount=1) | tools.clip.step() | tools.clip.step()
        assert list(pipe.inputs) == ["layer", "overlay", "clip_2_overlay"]
        assert pipe([1, 2, 3], [2, 3], [3]) == [3]


def _branching(tools: Registry) -> Pipeline:
    """Split a layer, change one part, and put both together again."""
    p = Pipeline("Branch", registry=tools)
    layer = p.add_input(LAYER)
    amount = p.add_param(Param("amount", "number", default=100))
    split = p.add("split", layer=layer)
    raised = p.add("plus", id="raise", layer=split["large"], amount=amount)
    merged = p.add("merge", layers=[split["small"], raised])
    p.set_output("result", merged)
    p.set_output("rest", split["small"])
    return p


class TestPipeline:
    def test_branches_and_joins(self, tools: Registry) -> None:
        p = _branching(tools)
        assert p.run({"layer": [1, 20]}) == {"result": (1, 120), "rest": [1]}
        assert p([1, 20], amount=0)["result"] == (1, 20)

    def test_json_round_trip(self, tools: Registry) -> None:
        p = _branching(tools)
        p.steps["merge"].meta["position"] = [10, 20]
        again = Pipeline.from_json(p.to_json(), registry=tools)
        assert again.to_dict() == p.to_dict()
        assert again.steps["raise"].params["amount"] == ParamRef("amount")
        assert again.steps["merge"].meta == {"position": [10, 20]}
        assert again([1, 20]) == p([1, 20])

    def test_steps_can_be_listed_in_any_order(self, tools: Registry) -> None:
        data = _branching(tools).to_dict()
        data["steps"].reverse()
        assert Pipeline.from_dict(data, registry=tools)([20])["result"] == (120,)

    def test_all_problems_are_reported(self, tools: Registry) -> None:
        p = _branching(tools)
        p.steps["raise"].params["amount"] = -5
        p.steps["merge"].tool = "missing"
        p.steps["split"].inputs = {}
        problems = "\n".join(p.problems())
        assert "raise: amount: must be at least 0" in problems
        assert "merge: unknown tool 'missing'" in problems
        assert "split: the input layer is not connected" in problems
        with pytest.raises(PipelineError) as info:
            p.run({"layer": [1]})
        assert len(info.value.problems) >= 3

    def test_loop(self, tools: Registry) -> None:
        p = Pipeline(registry=tools)
        a = p.add("plus", amount=1, layer=Ref("result", "plus_2"))
        b = p.add("plus", amount=1, layer=a)
        p.set_output("result", b)
        assert any("form a loop" in text for text in p.problems())

    def test_types_must_fit(self, tools: Registry) -> None:
        p = Pipeline(registry=tools)
        n = p.add("count", rows=p.add_input(LAYER))  # a vector is also a table
        assert not any("needs" in text for text in p.problems())
        p.set_output("result", p.add("plus", layer=n, amount=1))
        assert (
            "plus: the input layer needs vector, but count.n is report" in p.problems()
        )

    def test_output_that_follows_an_input(self, tools: Registry) -> None:
        @tools.tool(
            "calc",
            "Calculate",
            inputs=[Port("rows", "table")],
            outputs=[Port("result", "table", follows="rows")],
        )
        def calc(_ctx: RunContext, rows: Any) -> Any:
            return rows

        for type_, problems in (("vector", 0), ("table", 1)):
            p = Pipeline(registry=tools)
            source = p.add_input(Port("source", type_))
            twice = p.add("calc", rows=p.add("calc", rows=source))
            p.set_output("result", p.add("plus", layer=twice, amount=1))
            assert len(p.problems()) == problems
        assert (tools.calc.step() | tools.calc.step()).as_tool().outputs[0] == Port(
            "result", "table"
        )

    def test_one_source_per_input(self, tools: Registry) -> None:
        p = Pipeline(registry=tools)
        layer = p.add_input(LAYER)
        p.set_output("result", p.add("plus", layer=[layer, layer], amount=1))
        assert p.problems() == ["plus: the input layer takes only one source"]

    def test_several_data_sets_in_one_connection(self, tools: Registry) -> None:
        @tools.tool(
            "tiles",
            "Tiles",
            inputs=[LAYER],
            outputs=[Port("tiles", "vector", many=True)],
        )
        def tiles(_ctx: RunContext, layer: Any) -> Any:
            return [[v] for v in layer]

        assert (tools.tiles.step() | tools.merge.step())([1, 2]) == (1, 2)
        wrong = tools.tiles.step() | tools.plus.step(amount=1)
        assert "takes only one data set" in wrong.problems()[0]

    def test_failure_names_the_step(self, tools: Registry) -> None:
        pipe = tools.plus.step(amount=1) | tools.fail.step()
        context = RunContext()
        with pytest.raises(StepError, match=r"fail: cannot read \[2.0\]") as info:
            pipe([1], context=context)
        assert info.value.step == "fail"
        assert isinstance(info.value.__cause__, ValueError)
        assert context.entries[-1].level == "error"

    def test_pipeline_in_a_pipeline(self, tools: Registry) -> None:
        inner = (tools.plus.step(amount=1) | tools.fail.step()).as_tool("inner", "In")
        outer = tools.plus.step(amount=1) | inner.step()
        with pytest.raises(StepError, match=r"^inner/fail: cannot read \[3.0\]"):
            outer([1])
        good = _branching(tools).as_tool("branch")
        assert good([20])["result"] == (120,)

    def test_log_and_progress(self, tools: Registry) -> None:
        seen: list[float] = []
        context = RunContext(on_progress=seen.append)
        (tools.plus.step(amount=1) | tools.plus.step(amount=2))([1], context=context)
        assert seen == [0.25, 0.5, 0.75, 1.0]
        assert [(e.source, e.message) for e in context.entries][1] == (
            "plus",
            "adding 1",
        )

    def test_cancel(self, tools: Registry) -> None:
        context = RunContext(on_progress=lambda _f: context.cancel())
        with pytest.raises(CancelledError):
            (tools.plus.step(amount=1) | tools.plus.step(amount=2))(
                [1], context=context
            )

    def test_results_are_released(self, tools: Registry) -> None:
        class Layer(list):
            pass

        refs = []

        @tools.tool("make", "Make", inputs=[LAYER], outputs=[RESULT])
        def make(_ctx: RunContext, layer: Any) -> Any:
            refs.append(weakref.ref(made := Layer(layer)))
            return made

        @tools.tool("look", "Look", inputs=[LAYER], outputs=[RESULT])
        def look(_ctx: RunContext, layer: Any) -> Any:
            alive.append(refs[0]() is not None)
            return list(layer)

        alive: list[bool] = []
        (tools.make.step() | tools.look.step() | tools.look.step())([1])
        assert alive == [True, False]

    @pytest.mark.parametrize(
        "text",
        [
            "nope",
            "[]",
            "{}",
            '{"version": 2, "steps": []}',
            '{"version": 1, "steps": [{"id": "a"}]}',
            '{"version": 1, "steps": [], "inputs": [{"name": "x", "type": "y"}]}',
            '{"version": 1, "steps": [], "inputs": [{"nam": "x"}]}',
            '{"version": 1, "steps": [{"id":"a","tool":"t"},{"id":"a","tool":"t"}]}',
        ],
    )
    def test_wrong_json(self, text: str) -> None:
        with pytest.raises(PipelineError):
            Pipeline.from_json(text)

    def test_unfinished_pipeline_can_be_opened(self, tools: Registry) -> None:
        text = '{"version": 1, "steps": [{"id": "a", "tool": "plus"}]}'
        p = Pipeline.from_json(text, registry=tools)
        assert p.problems()


class TestBatch:
    def test_expand(self) -> None:
        assert expand(layer=["a", "b"], amount=1) == [
            {"layer": "a", "amount": 1},
            {"layer": "b", "amount": 1},
        ]
        assert len(expand("product", a=[1, 2], b=[1, 2, 3])) == 6
        assert expand(layers=[["a", "b"]]) == [{"layers": ["a", "b"]}]
        with pytest.raises(ToolError, match="same length"):
            expand(a=[1, 2], b=[1, 2, 3])

    @pytest.mark.parametrize("workers", [1, 4])
    def test_errors_do_not_stop_the_batch(self, tools: Registry, workers: int) -> None:
        items = expand(layer=[[1], [2], [3]], amount=[1, -1, 1])
        seen: list[BatchResult] = []
        results = run_batch(tools.plus, items, workers=workers, on_result=seen.append)
        assert [r.status for r in results] == ["completed", "failed", "completed"]
        assert [r.index for r in results] == [0, 1, 2]
        assert results[2].outputs == {"result": [4]}
        assert results[1].error == "amount: must be at least 0"
        assert len(seen) == 3
        assert all("adding" in r.log[0].message for r in results if r.outputs)

    def test_stop_on_error(self, tools: Registry) -> None:
        context = RunContext()
        results = run_batch(
            tools.plus,
            expand(layer=[[1], [2], [3]], amount=[1, -1, 1]),
            stop_on_error=True,
            context=context,
        )
        assert [r.status for r in results] == ["completed", "failed", "cancelled"]
        assert not context.cancelled  # the caller can go on

    def test_pipeline_in_a_batch(self, tools: Registry) -> None:
        progress: list[float] = []
        context = RunContext(on_progress=progress.append)
        results = run_batch(
            _branching(tools),
            expand("product", layer=[[1], [20]], amount=[0, 5]),
            context=context,
        )
        assert [r.outputs["result"] for r in results] == [(1,), (1,), (20,), (25,)]
        assert progress[-1] == 1
        assert progress == sorted(progress)
        assert context.entries[0].source == "batch/1/split"

    def test_workers_run_at_the_same_time(self, tools: Registry) -> None:
        barrier = threading.Barrier(3, timeout=5)

        @tools.tool("wait", "Wait", inputs=[LAYER], outputs=[RESULT])
        def wait(_ctx: RunContext, layer: Any) -> Any:
            barrier.wait()
            return layer

        results = run_batch(tools.wait, expand(layer=["a", "b", "c"]), workers=3)
        assert {r.status for r in results} == {"completed"}

    def test_empty_and_wrong(self, tools: Registry) -> None:
        assert run_batch(tools.plus, []) == []
        with pytest.raises(ValueError, match="workers"):
            run_batch(tools.plus, [], workers=0)
