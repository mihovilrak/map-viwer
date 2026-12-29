"""Batches: the same tool or pipeline for many inputs or settings."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import itertools
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal

from mapviewer.context import LogEntry, RunContext
from mapviewer.errors import CancelledError, ToolError
from mapviewer.pipeline import Pipeline
from mapviewer.tools import Tool

BatchStatus = Literal["completed", "failed", "cancelled"]


@dataclasses.dataclass(slots=True, frozen=True)
class BatchResult:
    """What came out of one item.

    Attributes:
        index: Position of the item, from 0.
        values: The inputs and settings of the item.
        status: How it ended.
        outputs: Outputs by name; empty unless it completed.
        error: Message for the user, if it failed.
        log: Log entries of this item.
    """

    index: int
    values: Mapping[str, Any]
    status: BatchStatus
    outputs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    error: str | None = None
    log: list[LogEntry] = dataclasses.field(default_factory=list)


def expand(
    mode: Literal["zip", "product"] = "zip", /, **values: Any
) -> list[dict[str, Any]]:
    """Make batch items from lists of values.

    Args:
        mode: ``zip`` pairs the lists item by item; ``product`` makes every
            combination.
        values: A list varies from item to item; anything else, and a list of
            one, is the same for all. Put a list that is one value (an input
            with several data sets) in a list of its own.

    Example:
        >>> expand(layer=["roads", "rivers"], distance=10)
        [{'layer': 'roads', 'distance': 10}, {'layer': 'rivers', 'distance': 10}]
        >>> len(expand("product", layer=["a", "b"], distance=[1, 2, 3]))
        6

    Raises:
        ToolError: If lists to be paired have different lengths.
    """
    lists = {k: v if isinstance(v, list) else [v] for k, v in values.items()}
    if mode == "product":
        rows = itertools.product(*lists.values())
        return [dict(zip(lists, row, strict=True)) for row in rows]
    lengths = {len(v) for v in lists.values() if len(v) != 1}
    if len(lengths) > 1:
        raise ToolError("The lists of a batch need the same length")
    count = lengths.pop() if lengths else 1
    return [
        {k: v[0] if len(v) == 1 else v[i] for k, v in lists.items()}
        for i in range(count)
    ]


def run_batch(
    target: Tool | Pipeline,
    items: Iterable[Mapping[str, Any]],
    *,
    workers: int = 1,
    stop_on_error: bool = False,
    context: RunContext | None = None,
    on_result: Callable[[BatchResult], None] | None = None,
) -> list[BatchResult]:
    """Run a tool or pipeline for each item.

    One item that fails does not stop the others, unless asked to.

    Args:
        target: What to run.
        items: Inputs and settings of each item, by name; see :func:`expand`.
        workers: Items to run at the same time, in threads.
        stop_on_error: Cancel the remaining items after the first failure.
        context: Log, progress and resources, shared by all items.
        on_result: Called for each item when it ends.

    Returns:
        One result per item, in the order of the items.

    Raises:
        PipelineError: If the pipeline is not complete.
        ValueError: If ``workers`` is less than 1.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    tool = target.as_tool() if isinstance(target, Pipeline) else target
    # A part of its own, so that stopping the batch leaves the caller's
    # context usable.
    parent = context or RunContext()
    batch = parent.child("batch")
    jobs = [dict(item) for item in items]
    lock = threading.Lock()
    fractions = [0.0] * len(jobs)

    def run_one(index: int) -> BatchResult:
        values = jobs[index]

        def report(fraction: float) -> None:
            with lock:
                fractions[index] = fraction
                total = sum(fractions) / len(jobs)
            parent.progress(total)

        child = batch.child(str(index + 1), report)
        try:
            inputs, params = tool.split(values)
            outputs = tool.run(inputs, params, child)
        except CancelledError:
            result = BatchResult(index, values, "cancelled", log=child.entries)
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            child.log(message, "error")
            if stop_on_error:
                batch.cancel()
            result = BatchResult(
                index, values, "failed", error=message, log=child.entries
            )
        else:
            result = BatchResult(index, values, "completed", outputs, log=child.entries)
        with lock:
            fractions[index] = 1.0
            total = sum(fractions) / len(jobs)
        with contextlib.suppress(CancelledError):
            parent.progress(total)
        if on_result is not None:
            on_result(result)
        return result

    if workers == 1:
        return [run_one(i) for i in range(len(jobs))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_one, range(len(jobs))))
