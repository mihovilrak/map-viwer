"""Run Map Viewer's tools from Python: single, piped or in batches."""

from mapviewer.batch import BatchResult, expand, run_batch
from mapviewer.catalogue import CatalogueEntry, catalogue
from mapviewer.context import LogEntry, RunContext
from mapviewer.data import (
    File,
    Raster,
    Report,
    ReportChart,
    ReportTable,
    Selection,
    Table,
    Vector,
)
from mapviewer.errors import CancelledError, PipelineError, StepError, ToolError
from mapviewer.pipeline import ParamRef, Pipeline, Ref, Step
from mapviewer.tools import REQUIRED, Param, Port, Registry, Tool, ToolStep, tools

__version__ = "0.1.0"

__all__ = [
    "REQUIRED",
    "BatchResult",
    "CancelledError",
    "CatalogueEntry",
    "File",
    "LogEntry",
    "Param",
    "ParamRef",
    "Pipeline",
    "PipelineError",
    "Port",
    "Raster",
    "Ref",
    "Registry",
    "Report",
    "ReportChart",
    "ReportTable",
    "RunContext",
    "Selection",
    "Step",
    "StepError",
    "Table",
    "Tool",
    "ToolError",
    "ToolStep",
    "Vector",
    "catalogue",
    "expand",
    "run_batch",
    "tools",
]
