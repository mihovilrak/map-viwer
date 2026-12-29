"""Errors whose messages are meant for the user."""

from __future__ import annotations

from collections.abc import Sequence


class ToolError(Exception):
    """A tool cannot run, or failed."""


class ProgramError(ToolError):
    """A program stopped with an error; its message is part of the text."""


class CancelledError(ToolError):
    """The run was cancelled."""


class StepError(ToolError):
    """A step of a pipeline failed; the original error is ``__cause__``.

    Attributes:
        step: Id of the step.
    """

    def __init__(self, step: str, message: str) -> None:
        """Create the error for a step."""
        super().__init__(f"{step}: {message}")
        self.step = step


class PipelineError(ToolError):
    """A pipeline is not complete or not consistent.

    Attributes:
        problems: Every problem found, not only the first.
    """

    def __init__(self, problems: Sequence[str]) -> None:
        """Create the error from a list of problems."""
        super().__init__("; ".join(problems))
        self.problems = list(problems)
