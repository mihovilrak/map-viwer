"""Run Map Viewer's tools from Python: single, piped or in batches."""

from mapviewer.batch import BatchResult, expand, run_batch
from mapviewer.catalogue import CatalogueEntry, catalogue
from mapviewer.context import LogEntry, RunContext
from mapviewer.errors import CancelledError, PipelineError, StepError, ToolError
from mapviewer.pipeline import ParamRef, Pipeline, Ref, Step
from mapviewer.tools import REQUIRED, Param, Port, Registry, Tool, ToolStep, tools

__version__ = "0.1.0"

__all__ = [
    "REQUIRED",
    "BatchResult",
    "CancelledError",
    "CatalogueEntry",
    "LogEntry",
    "Param",
    "ParamRef",
    "Pipeline",
    "PipelineError",
    "Port",
    "Ref",
    "Registry",
    "RunContext",
    "Step",
    "StepError",
    "Tool",
    "ToolError",
    "ToolStep",
    "catalogue",
    "expand",
    "run_batch",
    "tools",
]
