"""What tools there are, and how the API describes them."""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import mapviewer
import psycopg
from mapviewer import (
    CancelledError,
    CatalogueEntry,
    Port,
    Registry,
    RunContext,
    Tool,
    ToolError,
    library,
)
from rasterio.errors import RasterioError

from app.utils.gdal_helpers import CommandError

logger = logging.getLogger(__name__)

INTERNAL_ERROR = "Internal error"


@dataclasses.dataclass(slots=True, frozen=True)
class ExportFormat:
    """A file format for results.

    Attributes:
        id: File extension; ``shp`` files are packed in a zip archive.
        name: Name for the user.
        types: Kinds of data it can hold.
    """

    id: str
    name: str
    types: tuple[str, ...]


FORMATS = (
    ExportFormat("gpkg", "GeoPackage", ("vector",)),
    ExportFormat("geojson", "GeoJSON", ("vector",)),
    ExportFormat("shp", "Shapefile (zipped)", ("vector",)),
    ExportFormat("kml", "KML", ("vector",)),
    ExportFormat("fgb", "FlatGeobuf", ("vector",)),
    ExportFormat("json", "JSON", ("report",)),
    ExportFormat("csv", "CSV (attributes only)", ("vector", "table", "report")),
    ExportFormat("dxf", "DXF (geometry only)", ("vector",)),
    ExportFormat("xlsx", "Excel", ("table",)),
    ExportFormat("tif", "GeoTIFF", ("raster",)),
    ExportFormat("png", "PNG picture", ("raster",)),
)
"""Export formats; the first that fits is the default."""


def formats_for(*types: str) -> list[ExportFormat]:
    """Return the formats that can hold at least one of some kinds of data."""
    return [f for f in FORMATS if set(types) & set(f.types)]


def user_message(exc: BaseException) -> str:
    """Turn an error into a message that is safe to show to users."""
    if isinstance(exc, (ToolError, CommandError, ValueError)):
        return str(exc) or INTERNAL_ERROR
    if isinstance(exc, RasterioError):
        return "The raster cannot be read"
    if isinstance(exc, psycopg.errors.UndefinedTable):
        return "The data of a layer does not exist any more"
    if isinstance(exc, MemoryError):
        return "There is not enough memory for this much data"
    return INTERNAL_ERROR


def _guarded(tool: Tool) -> Tool:
    """Return a tool that only raises errors whose text is meant for the user.

    Pipelines and batches put the text of every error in the log of the run.
    """

    def function(context: RunContext, /, **values: Any) -> Any:
        try:
            return tool.function(context, **values)
        except CancelledError:
            raise
        except Exception as exc:
            text = user_message(exc)
            if not isinstance(exc, (ToolError, CommandError)):
                logger.exception("Tool %s failed", tool.id)
            raise ToolError(text) from exc

    return dataclasses.replace(tool, function=function)


class ListedTool(NamedTuple):
    """A tool that can run, with its entry in the catalogue."""

    tool: Tool
    entry: CatalogueEntry


class Toolbox:
    """The tools that the API offers.

    Attributes:
        registry: All tools that can run, for pipelines.
    """

    def __init__(self, tools: Registry, entries: Sequence[CatalogueEntry]) -> None:
        """Combine tools with the catalogue.

        Args:
            tools: Tools that can run.
            entries: The catalogue; tools that are not in it are not listed.
        """
        self.registry = Registry()
        for tool in tools.values():
            self.registry.add(_guarded(tool))
        self._entries = tuple(entries)
        self._by_id = {entry.id: entry for entry in entries}

    def summaries(self) -> list[dict[str, Any]]:
        """List all tools in the order of the catalogue, also planned ones."""
        return [
            {
                "id": e.id,
                "name": e.name,
                "category": e.category,
                "group": e.group,
                "description": e.description,
                "stage": e.stage,
                "available": e.id in self.registry,
            }
            for e in self._entries
        ]

    def get(self, tool_id: str) -> ListedTool | None:
        """Return a tool, or ``None`` if it is not listed or cannot run yet."""
        entry = self._by_id.get(tool_id)
        tool = self.registry.get(tool_id)
        return ListedTool(tool, entry) if tool and entry else None

    def describe(self, tool_id: str) -> dict[str, Any] | None:
        """Describe a tool for its dialog, or return ``None``, as :meth:`get`."""
        found = self.get(tool_id)
        if found is None:
            return None
        tool, entry = found
        return {
            **tool.describe(),
            "name": entry.name,
            "category": entry.category,
            "group": entry.group,
            "description": entry.description,
            "engine": entry.engine,
            "functions": [f for f in entry.functions if f],
            "delivery": list(entry.delivery),
            "formats": [
                dataclasses.asdict(f) for f in formats_for(*_types(tool.outputs[0]))
            ],
        }


def _types(port: Port) -> tuple[str, ...]:
    """Return the kinds of data that an output can hold."""
    return (port.type, "vector") if port.follows else (port.type,)


def output_type(port: Port, input_types: Callable[[str], Sequence[str]]) -> str:
    """Return the kind of data of an output for the given inputs.

    Args:
        port: The output.
        input_types: Returns the kinds of data given to an input.
    """
    if port.follows:
        found = input_types(port.follows)
        if found and all(type_ == "vector" for type_ in found):
            return "vector"
    return port.type


@functools.cache
def default_toolbox() -> Toolbox:
    """Return the tools of the ``mapviewer`` package; they are loaded once."""
    library.load()
    return Toolbox(mapviewer.tools, mapviewer.catalogue())
