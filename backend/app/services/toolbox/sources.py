"""Stored layers and uploaded files as the data that tools work with."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import rasterio
from mapviewer import File, Raster, RunContext, Table, Tool, ToolError, Vector

from app.core.config import Settings
from app.db.database import LayerRepository
from app.db.models import LayerMetadata
from app.services import ingest_table, ingest_vector
from app.services.ingestion import resolve_zip_source
from app.services.toolbox.requests import FILE_TYPES, Item, LayerSource
from app.services.toolbox.uploads import ToolUploads, Upload
from app.services.toolbox.workspace import RunWorkspace
from app.utils.gdal_helpers import input_driver

Data = Table | Raster | File


@dataclasses.dataclass(slots=True, frozen=True)
class Inputs:
    """The inputs of one call of a tool.

    Attributes:
        values: Data by name of the input; a list where several are possible.
        first: The layer of the first input, as it was before its data was read.
        label: Name of the data of the first input.
    """

    values: Mapping[str, Any]
    first: LayerMetadata | None = None
    label: str = ""


class Sources:
    """Finds the data of a run. Uploaded files are loaded once for the whole run."""

    def __init__(
        self,
        workspace: RunWorkspace,
        context: RunContext,
        repo: LayerRepository,
        uploads: ToolUploads,
        settings: Settings,
    ) -> None:
        """Prepare the inputs of a run.

        Args:
            workspace: Gets the temporary tables of uploaded files.
            context: Log of the run.
            repo: The stored layers.
            uploads: The uploaded files.
            settings: Application settings.
        """
        self._ws = workspace
        self._context = context
        self._repo = repo
        self._uploads = uploads
        self._settings = settings
        self._loaded: dict[tuple[str, bool], Data] = {}

    def resolve(self, tool: Tool, item: Item) -> Inputs:
        """Return the data for one call of a tool.

        Raises:
            CommandError: If GDAL cannot read an uploaded file.
            ToolError: If a layer or file does not exist any more.
            ValueError: If an uploaded file holds no usable data.
        """
        values: dict[str, Any] = {}
        first: LayerMetadata | None = None
        label = ""
        for number, port in enumerate(tool.inputs):
            found: list[Data] = []
            for source in item.inputs.get(port.name, ()):
                self._context.check_cancelled()
                if isinstance(source, LayerSource):
                    layer = self._layer(source.layer)
                    found.append(_layer_data(layer, source))
                    if number == 0:
                        first = first or layer
                else:
                    found.append(
                        self._upload(source.upload, as_file=port.type in FILE_TYPES)
                    )
            if number == 0 and len(found) == 1:
                label = found[0].name
            if port.many:
                values[port.name] = found or None
            else:
                values[port.name] = found[0] if found else None
        return Inputs(values, first, label)

    def _layer(self, layer_id: str) -> LayerMetadata:
        layer = self._repo.get(layer_id)
        if layer is None:
            raise ToolError("A layer was deleted before the tool started")
        return layer

    def _upload(self, upload_id: str, *, as_file: bool) -> Data:
        key = (upload_id, as_file)
        if key not in self._loaded:
            upload = self._uploads.get(upload_id)
            if upload is None:
                raise ToolError("An uploaded file does not exist any more")
            if as_file or upload.type == "file":
                self._loaded[key] = File(upload.path, upload.filename)
            else:
                self._context.log(f"Reading {upload.filename}")
                self._loaded[key] = self._load(upload)
        return self._loaded[key]

    def _load(self, upload: Upload) -> Data:
        """Load an uploaded data set."""
        path, name = upload.path, upload.path.stem
        if upload.type == "raster":
            # Fails if the file is not what its name says, see input_options.
            with rasterio.open(path, driver=input_driver(str(path))):
                return Raster(path, name)
        table = self._ws.new_table()

        def stopped() -> bool:
            return self._context.cancelled

        if upload.type == "table":
            ingest_table.load_table(
                path,
                table,
                workdir=self._ws.directory,
                settings=self._settings,
                pool=self._ws.pool,
                stopped=stopped,
            )
            return Table(table, name)
        source = (
            resolve_zip_source(path, self._settings)
            if path.suffix.lower() == ".zip"
            else str(path)
        )
        geom_type, srid, _ = ingest_vector.load_vector(
            source,
            table,
            settings=self._settings,
            pool=self._ws.pool,
            stopped=stopped,
        )
        return Vector(table, name, srid=srid, geom_type=_geometry_type(geom_type))


def _geometry_type(name: str | None) -> str:
    """Return the type as tools write it; the database has ``GEOMETRY`` for mixed."""
    return "Geometry" if name is None or name.upper() == "GEOMETRY" else name


def _layer_data(layer: LayerMetadata, source: LayerSource) -> Data:
    """Return the data of a stored layer."""
    fids = source.fids
    if layer.provider == "cog":
        if layer.local_path is None:
            raise ToolError(f"The data of {layer.name} does not exist any more")
        return Raster(Path(layer.local_path), layer.name, layer.id)
    if layer.table_name is None:
        raise ToolError(f"The data of {layer.name} does not exist any more")
    if layer.provider == "table":
        return Table(layer.table_name, layer.name, layer.id, fids)
    return Vector(
        layer.table_name,
        layer.name,
        layer.id,
        fids,
        srid=layer.srid or 0,
        geom_type=_geometry_type(layer.geom_type),
    )
