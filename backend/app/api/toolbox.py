"""GIS and table tools: list, describe, run, and get the results.

Tools run in the background. A request to run one returns a run, which clients
poll until its status is ``completed``, ``failed`` or ``cancelled``.
"""

from __future__ import annotations

import dataclasses
from typing import Annotated, Any, Literal

import fastapi
import pydantic
from fastapi.responses import FileResponse
from mapviewer import Pipeline, PipelineError
from psycopg_pool import ConnectionPool

from app.api import deps
from app.api.layer_data import Fid
from app.core import config
from app.db.database import LayerRepository
from app.schemas import LayerOut
from app.services.toolbox.listing import Toolbox
from app.services.toolbox.requests import (
    Item,
    LayerSource,
    Output,
    RequestChecker,
    RunRequest,
    UploadSource,
)
from app.services.toolbox.runner import BusyError, ToolRunner
from app.services.toolbox.uploads import UploadType
from app.services.upload_storage import UploadTooLargeError

router = fastapi.APIRouter(prefix="/api/tools", tags=["tools"])
pipelines_router = fastapi.APIRouter(prefix="/api/pipelines", tags=["tools"])

MAX_BATCH_ITEMS = 1000
MAX_STEPS = 200

_RUN_RESPONSES: dict[int | str, dict[str, Any]] = {400: {}, 503: {}}


# --- models


class ToolSummary(pydantic.BaseModel):
    """A tool in the list."""

    id: str
    name: str
    category: str
    group: str
    description: str
    stage: int = pydantic.Field(description="1 essential, 2 regular, 3 specialist")
    available: bool = pydantic.Field(description="Whether it can run already")


class PortOut(pydantic.BaseModel):
    """An input or output of a tool."""

    name: str
    type: str
    many: bool = pydantic.Field(description="Holds several data sets")
    optional: bool
    help: str
    follows: str = pydantic.Field(
        description="Outputs: a vector layer if this input is one"
    )


class ParamOut(pydantic.BaseModel):
    """A setting of a tool."""

    name: str
    kind: str
    default: Any
    required: bool
    choices: list[str]
    minimum: float | None
    maximum: float | None
    help: str


class FormatOut(pydantic.BaseModel):
    """An export format."""

    id: str
    name: str
    types: list[str] = pydantic.Field(description="Kinds of data it can hold")


class ToolOut(pydantic.BaseModel):
    """Everything a dialog needs to know about a tool."""

    id: str
    name: str
    category: str
    group: str
    description: str
    engine: str
    functions: list[str]
    help: str
    inputs: list[PortOut]
    outputs: list[PortOut]
    params: list[ParamOut]
    delivery: list[str]
    formats: list[FormatOut] = pydantic.Field(
        description="Export formats of the first output; none if it is a file"
    )


class ToolUploadOut(pydantic.BaseModel):
    """A temporary input."""

    upload_id: str
    filename: str
    type: UploadType


class _Strict(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")


class LayerSourceIn(_Strict):
    """A layer, or some of its features."""

    layer: str
    fids: list[Fid] | None = None


class UploadSourceIn(_Strict):
    """An uploaded file."""

    upload: str


SourceIn = LayerSourceIn | UploadSourceIn


class NewOutputIn(_Strict):
    """Save the results as new layers."""

    mode: Literal["new"]
    name: str | None = None


class InPlaceOutputIn(_Strict):
    """Replace the data of the layer given to the first input."""

    mode: Literal["in_place"]


class ExportOutputIn(_Strict):
    """Make files to download."""

    mode: Literal["export"]
    format: str = pydantic.Field(
        default="", description="Not needed if the result is a file already"
    )


class AutoOutputIn(_Strict):
    """Return reports and selections."""

    mode: Literal["auto"]


OutputIn = Annotated[
    NewOutputIn | InPlaceOutputIn | ExportOutputIn | AutoOutputIn,
    pydantic.Field(discriminator="mode"),
]


class ItemIn(pydantic.BaseModel):
    """Inputs and settings by name."""

    inputs: dict[str, SourceIn | list[SourceIn] | None] = {}
    params: dict[str, Any] = {}


class RunIn(ItemIn):
    """A tool to run once."""

    output: OutputIn


class BatchIn(pydantic.BaseModel):
    """A tool to run several times."""

    items: list[ItemIn] = pydantic.Field(min_length=1, max_length=MAX_BATCH_ITEMS)
    output: OutputIn


class PipelineIn(pydantic.BaseModel):
    """A pipeline as saved by ``mapviewer.Pipeline.to_json``."""

    pipeline: dict[str, Any]


class PipelineRunIn(RunIn, PipelineIn):
    """A pipeline to run once."""


class ProblemsOut(pydantic.BaseModel):
    """What keeps a pipeline from running."""

    problems: list[str]


class LogLine(pydantic.BaseModel):
    """A line of the log."""

    time: str
    level: Literal["info", "warning", "error"]
    message: str
    source: str = pydantic.Field(description="Step or batch item; often empty")


class RunFile(pydantic.BaseModel):
    """A file to download."""

    name: str
    size: int


class ReportTableOut(pydantic.BaseModel):
    """A table of a report."""

    title: str
    columns: list[Any]
    rows: list[list[Any]]


class ReportChartOut(pydantic.BaseModel):
    """A chart of a report."""

    title: str
    kind: str
    x: list[Any]
    series: dict[str, list[float | None]]


class ReportOut(pydantic.BaseModel):
    """A result to read."""

    name: str
    values: dict[str, Any]
    tables: list[ReportTableOut]
    charts: list[ReportChartOut]


class SelectionOut(pydantic.BaseModel):
    """Features to select."""

    layer_id: str
    fids: list[int]


class ItemOut(pydantic.BaseModel):
    """How far an item of a batch is."""

    index: int
    status: str
    error: str | None = None


class RunOut(pydantic.BaseModel):
    """A run of a tool, a batch or a pipeline."""

    id: str
    tool: str = pydantic.Field(description="Id of the tool, or pipeline")
    name: str
    status: Literal["pending", "processing", "completed", "failed", "cancelled"]
    progress: float
    log: list[LogLine]
    error: str | None = None
    layers: list[LayerOut] = pydantic.Field(description="New or changed layers")
    files: list[RunFile]
    reports: list[ReportOut]
    selections: list[SelectionOut]
    items: list[ItemOut] = pydantic.Field(description="Empty unless it is a batch")
    created_at: str
    updated_at: str


# --- helpers


def _item(item: ItemIn) -> Item:
    inputs = {}
    for name, given in item.inputs.items():
        sources = given if isinstance(given, list) else [given] if given else []
        inputs[name] = tuple(
            UploadSource(s.upload)
            if isinstance(s, UploadSourceIn)
            else LayerSource(
                s.layer, None if s.fids is None else tuple(dict.fromkeys(s.fids))
            )
            for s in sources
        )
    return Item(inputs, item.params)


def _output(output: OutputIn) -> Output:
    match output:
        case NewOutputIn():
            return Output("new", name=(output.name or "").strip())
        case ExportOutputIn():
            return Output("export", format=output.format)
        case _:
            return Output(output.mode)


def _run_not_found() -> fastapi.HTTPException:
    return fastapi.HTTPException(status_code=404, detail="Run not found")


@dataclasses.dataclass(slots=True, frozen=True)
class Starter:
    """Checks and queues runs with the services of a request."""

    runner: ToolRunner
    pool: ConnectionPool
    repo: LayerRepository
    settings: config.Settings

    def start(self, request: RunRequest) -> RunOut:
        """Queue a run, or raise 400 or 503."""
        checker = RequestChecker(self.repo, self.runner.uploads, self.settings)
        try:
            checker.check(request)
            run = self.runner.submit(request, pool=self.pool, repo=self.repo)
        except ValueError as exc:
            raise fastapi.HTTPException(status_code=400, detail=str(exc)) from None
        except BusyError as exc:
            raise fastapi.HTTPException(status_code=503, detail=str(exc)) from None
        return RunOut.model_validate(run)


def get_starter(
    runner: deps.RunnerDep,
    pool: deps.PoolDep,
    repo: deps.RepoDep,
    settings: deps.SettingsDep,
) -> Starter:
    """Return what is needed to start runs."""
    return Starter(runner, pool, repo, settings)


StarterDep = Annotated[Starter, fastapi.Depends(get_starter)]


def _start_tool(
    toolbox: Toolbox,
    starter: Starter,
    tool_id: str,
    items: list[ItemIn],
    output: OutputIn,
    *,
    batch: bool,
) -> RunOut:
    found = toolbox.get(tool_id)
    if found is None:
        raise fastapi.HTTPException(status_code=404, detail="Tool not found")
    return starter.start(
        RunRequest(
            id=tool_id,
            tool=found.tool,
            delivery=found.entry.delivery,
            items=tuple(_item(item) for item in items),
            batch=batch,
            output=_output(output),
        )
    )


def _read_pipeline(toolbox: Toolbox, data: dict[str, Any]) -> Pipeline:
    """Read a pipeline that can run.

    Raises:
        PipelineError: If it has problems.
    """
    try:
        pipeline = Pipeline.from_dict(data, registry=toolbox.registry)
        if len(pipeline.steps) > MAX_STEPS:
            raise PipelineError([f"The pipeline has more than {MAX_STEPS} steps"])
        pipeline.check()
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        # Data of the right structure, but with values of the wrong kind in it.
        raise PipelineError([f"Not a pipeline: {exc}"]) from None
    return pipeline


# --- tools


@router.get("")
def list_tools(toolbox: deps.ToolboxDep) -> list[ToolSummary]:
    """List all tools in the order of the sidebar, also those only planned."""
    return [ToolSummary(**tool) for tool in toolbox.summaries()]


@router.get("/{tool_id}", responses={404: {}})
def get_tool(tool_id: str, toolbox: deps.ToolboxDep) -> ToolOut:
    """Describe a tool: its inputs, settings, results and help."""
    description = toolbox.describe(tool_id)
    if description is None:
        raise fastapi.HTTPException(status_code=404, detail="Tool not found")
    return ToolOut.model_validate(description)


@router.post(
    "/uploads",
    status_code=fastapi.status.HTTP_201_CREATED,
    responses={413: {}},
)
def upload_input(
    file: Annotated[fastapi.UploadFile, fastapi.File()], runner: deps.RunnerDep
) -> ToolUploadOut:
    """Upload a file that is only used as input of tools.

    It does not become a layer, and is deleted after 24 hours.
    """
    try:
        upload = runner.uploads.save(file.file, file.filename)
    except UploadTooLargeError as exc:
        raise fastapi.HTTPException(status_code=413, detail=str(exc)) from None
    return ToolUploadOut(
        upload_id=upload.id, filename=upload.filename, type=upload.type
    )


@router.post(
    "/{tool_id}/run",
    status_code=fastapi.status.HTTP_202_ACCEPTED,
    responses={**_RUN_RESPONSES, 404: {}},
)
def run_tool(
    tool_id: str, body: RunIn, toolbox: deps.ToolboxDep, starter: StarterDep
) -> RunOut:
    """Start a tool in the background."""
    return _start_tool(toolbox, starter, tool_id, [body], body.output, batch=False)


@router.post(
    "/{tool_id}/batch",
    status_code=fastapi.status.HTTP_202_ACCEPTED,
    responses={**_RUN_RESPONSES, 404: {}},
)
def run_batch(
    tool_id: str, body: BatchIn, toolbox: deps.ToolboxDep, starter: StarterDep
) -> RunOut:
    """Start a tool for several inputs or settings, one after the other.

    An item that fails does not stop the others.
    """
    return _start_tool(toolbox, starter, tool_id, body.items, body.output, batch=True)


# --- runs


@router.get("/runs/{run_id}", responses={404: {}})
def get_run(run_id: str, runner: deps.RunnerDep) -> RunOut:
    """Return the state, log and results of a run."""
    run = runner.store.get(run_id)
    if run is None:
        raise _run_not_found()
    return RunOut.model_validate(run)


@router.post(
    "/runs/{run_id}/cancel",
    status_code=fastapi.status.HTTP_202_ACCEPTED,
    responses={404: {}},
)
def cancel_run(run_id: str, runner: deps.RunnerDep) -> RunOut:
    """Cancel a run; its status changes once the tool has stopped."""
    run = runner.cancel(run_id)
    if run is None:
        raise _run_not_found()
    return RunOut.model_validate(run)


@router.get(
    "/runs/{run_id}/files/{name}",
    response_class=FileResponse,
    responses={200: {"content": {"application/octet-stream": {}}}, 404: {}},
)
def download_file(run_id: str, name: str, runner: deps.RunnerDep) -> FileResponse:
    """Download a result."""
    path = runner.store.file(run_id, name)
    if path is None:
        raise fastapi.HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


# --- pipelines


@pipelines_router.post("/check")
def check_pipeline(body: PipelineIn, toolbox: deps.ToolboxDep) -> ProblemsOut:
    """List everything that keeps a pipeline from running."""
    try:
        _read_pipeline(toolbox, body.pipeline)
    except PipelineError as exc:
        return ProblemsOut(problems=exc.problems)
    return ProblemsOut(problems=[])


@pipelines_router.post(
    "/run", status_code=fastapi.status.HTTP_202_ACCEPTED, responses=_RUN_RESPONSES
)
def run_pipeline(
    body: PipelineRunIn, toolbox: deps.ToolboxDep, starter: StarterDep
) -> RunOut:
    """Start a pipeline in the background; all its outputs are delivered."""
    try:
        tool = _read_pipeline(toolbox, body.pipeline).as_tool()
        return starter.start(
            RunRequest(
                id="pipeline",
                tool=tool,
                delivery=None,
                items=(_item(body),),
                batch=False,
                output=_output(body.output),
            )
        )
    except (PipelineError, TypeError, ValueError) as exc:
        raise fastapi.HTTPException(status_code=400, detail=str(exc)) from None
