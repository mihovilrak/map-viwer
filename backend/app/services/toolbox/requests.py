"""What a client asks for when it runs a tool, and the checks before the start."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from mapviewer import Port, Tool, ToolError
from mapviewer.files import MODEL_SUFFIX, POINT_CLOUD_SUFFIXES
from mapviewer.tools import accepts

from app.core.config import Settings
from app.db.database import LayerRepository
from app.services.ingestion import validate_layer_name
from app.services.toolbox.listing import formats_for, output_type
from app.services.toolbox.uploads import ToolUploads

FILE_TYPES = ("file", "model", "point_cloud")
"""Kinds of input that are given as an uploaded file, whatever is in it."""

_SUFFIXES = {
    "model": ("a model file", (MODEL_SUFFIX,)),
    "point_cloud": ("a point cloud", POINT_CLOUD_SUFFIXES),
}
"""What the files of some kinds of input are called, and their extensions."""

_PROVIDER_TYPES = {"postgis": "vector", "table": "table", "cog": "raster"}
_TYPE_NAMES = {
    "vector": "a vector layer",
    "raster": "a raster layer",
    "table": "a table or vector layer",
    "url": "a web address",
}

Mode = Literal["new", "in_place", "export", "auto"]


class RequestError(ValueError):
    """A run cannot be started; the message is meant for the user."""


@dataclasses.dataclass(slots=True, frozen=True)
class LayerSource:
    """A stored layer as input.

    Attributes:
        layer: Id of the layer.
        fids: Only these features; ``None`` for all.
    """

    layer: str
    fids: tuple[int, ...] | None = None


@dataclasses.dataclass(slots=True, frozen=True)
class UploadSource:
    """An uploaded file as input.

    Attributes:
        upload: Id of the upload.
    """

    upload: str


Source = LayerSource | UploadSource


@dataclasses.dataclass(slots=True, frozen=True)
class Item:
    """Inputs and settings of one call of the tool.

    Attributes:
        inputs: Sources by name of the input.
        params: Settings by name.
    """

    inputs: Mapping[str, Sequence[Source]]
    params: Mapping[str, Any]


@dataclasses.dataclass(slots=True, frozen=True)
class Output:
    """What to do with the results.

    Attributes:
        mode: ``new`` saves layers, ``in_place`` replaces the data of the first
            input, ``export`` makes files, ``auto`` suits reports and selections.
        name: Name of new layers; made from the tool and its input if empty.
        format: Id of the file format of an export.
    """

    mode: Mode
    name: str = ""
    format: str = ""


@dataclasses.dataclass(slots=True, frozen=True)
class RunRequest:
    """A checked or unchecked request to run a tool.

    Attributes:
        id: Id of the tool, or ``pipeline``.
        tool: What to run.
        delivery: What the catalogue offers for the results; ``None`` for
            pipelines, where anything goes that fits.
        items: One item, or several for a batch.
        batch: Whether it is a batch, even with one item.
        output: What to do with the results.
    """

    id: str
    tool: Tool
    delivery: tuple[str, ...] | None
    items: tuple[Item, ...]
    batch: bool
    output: Output


class RequestChecker:
    """Checks requests against the stored layers and uploaded files."""

    def __init__(
        self, repo: LayerRepository, uploads: ToolUploads, settings: Settings
    ) -> None:
        """Create a checker.

        Args:
            repo: The stored layers.
            uploads: The uploaded files.
            settings: Application settings.
        """
        self._repo = repo
        self._uploads = uploads
        self._settings = settings

    def check(self, request: RunRequest) -> None:
        """Check everything that can be checked without reading data.

        Raises:
            RequestError: If the run cannot work.
        """
        if request.output.mode == "new" and request.output.name:
            validate_layer_name(request.output.name)
        replaced: set[str] = set()
        for number, item in enumerate(request.items, 1):
            try:
                types = self._check_inputs(request.tool, item)
                request.tool.check_params(item.params)
                self._check_output(request, item, types)
                if request.output.mode == "in_place":
                    layer = _first_layer(request.tool, item)
                    if layer in replaced:
                        raise RequestError(
                            "A layer can only be changed by one item of a batch"
                        )
                    replaced.add(layer)
            except (RequestError, ToolError) as exc:
                prefix = f"Item {number}: " if request.batch else ""
                raise RequestError(f"{prefix}{exc}") from None

    def _check_inputs(self, tool: Tool, item: Item) -> dict[str, list[str]]:
        """Check the inputs and return their kinds of data by name."""
        ports = {port.name: port for port in tool.inputs}
        if unknown := item.inputs.keys() - ports.keys():
            raise RequestError(f"Unknown input {', '.join(sorted(unknown))}")
        types = {}
        for port in tool.inputs:
            sources = item.inputs.get(port.name, ())
            if not sources and not port.optional:
                raise RequestError(f"{port.name}: an input is needed")
            if len(sources) > 1 and not port.many:
                raise RequestError(f"{port.name}: takes only one input")
            types[port.name] = [self._check_source(port, s) for s in sources]
        return types

    def _check_source(self, port: Port, source: Source) -> str:
        """Check that a source exists and fits, and return its kind of data."""
        wanted = _TYPE_NAMES.get(port.type, "a file")
        if isinstance(source, UploadSource):
            upload = self._uploads.get(source.upload)
            if upload is None:
                raise RequestError(
                    f"{port.name}: the uploaded file does not exist any more"
                )
            kind, suffixes = _SUFFIXES.get(port.type, ("", ()))
            if suffixes and upload.path.suffix.lower() not in suffixes:
                raise RequestError(
                    f"{port.name}: needs {kind} ({', '.join(suffixes)}), which"
                    f" {upload.filename} is not"
                )
            type_ = "file" if port.type in FILE_TYPES else upload.type
            if port.type not in FILE_TYPES and not accepts(port.type, type_):
                raise RequestError(
                    f"{port.name}: needs {wanted}, which {upload.filename} is not"
                )
            return type_
        layer = self._repo.get(source.layer)
        if layer is None:
            raise RequestError(f"{port.name}: the layer does not exist")
        type_ = _PROVIDER_TYPES[layer.provider]
        if not accepts(port.type, type_):
            raise RequestError(
                f"{port.name}: needs {wanted}, which {layer.name} is not"
            )
        if source.fids is not None:
            limit = self._settings.max_selected_features
            if type_ == "raster":
                raise RequestError(f"{port.name}: a raster has no features to select")
            if not source.fids:
                raise RequestError(f"{port.name}: no features are selected")
            if len(source.fids) > limit:
                raise RequestError(
                    f"{port.name}: at most {limit:,} features can be selected"
                )
        return type_

    def _check_output(
        self, request: RunRequest, item: Item, types: Mapping[str, list[str]]
    ) -> None:
        tool, mode, delivery = request.tool, request.output.mode, request.delivery
        first = tool.outputs[0]
        type_ = output_type(first, lambda name: types.get(name, []))
        if delivery is not None:
            offered = {
                "auto" if way in ("report", "selection") else way for way in delivery
            }
            if first.type in FILE_TYPES and "export" in offered:
                offered.add("auto")
            if mode not in offered:
                raise RequestError(
                    {
                        "new": "The result of this tool cannot be saved as a layer",
                        "in_place": "This tool cannot change the layer itself",
                        "export": "The result of this tool cannot be exported",
                        "auto": "Choose what to do with the result",
                    }[mode]
                )
        if mode == "export":
            formats = [f.id for f in formats_for(type_)]
            # Results that are files already, and "any", have no formats.
            if formats and request.output.format not in formats:
                raise RequestError(f"Choose one of these formats: {', '.join(formats)}")
        if mode == "in_place":
            if len(tool.outputs) > 1 or first.many:
                raise RequestError("Several results cannot replace one layer")
            _first_layer(tool, item)
        if type_ == "selection" and tool.inputs:
            sources = item.inputs.get(tool.inputs[0].name, ())
            if any(isinstance(s, UploadSource) for s in sources):
                raise RequestError("Features can only be selected in a stored layer")


def _first_layer(tool: Tool, item: Item) -> str:
    """Return the id of the layer whose data is replaced."""
    sources = item.inputs.get(tool.inputs[0].name, ()) if tool.inputs else ()
    if len(sources) != 1 or not isinstance(sources[0], LayerSource):
        raise RequestError("Only a stored layer can be changed itself")
    if sources[0].fids is not None:
        raise RequestError(
            "A layer cannot be replaced by the result for selected features only"
        )
    return sources[0].layer
