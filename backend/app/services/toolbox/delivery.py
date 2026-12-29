"""What happens with the results of a tool: new layers, changed layers, files."""

from __future__ import annotations

import dataclasses
import logging
import re
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mapviewer import (
    File,
    Raster,
    Report,
    RunContext,
    Selection,
    Table,
    Tool,
    ToolError,
    Vector,
)
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.database import LayerRepository
from app.db.models import BBox, LayerMetadata
from app.schemas import LayerOut
from app.services import ingest_raster
from app.services.ingest_vector import SCHEMA, table_extent
from app.services.layer_tables import change, set_timeout
from app.services.toolbox.exports import Exporter
from app.services.toolbox.listing import formats_for
from app.services.toolbox.requests import Output
from app.services.toolbox.runs import RunRecord, json_safe
from app.services.toolbox.workspace import RunWorkspace

logger = logging.getLogger(__name__)

_NAME_SIZE = 100
_NOT_IN_NAMES = re.compile(r"[^\w .\-()]+")

Changed = tuple[str | None, int | None, BBox | None]
"""New geometry type, coordinate system and extent of a layer."""


def layer_name(text: str, taken: set[str]) -> str:
    """Return a name that a layer can have and no other layer has.

    Args:
        text: The wanted name.
        taken: Names of the other layers.

    Example:
        >>> layer_name("roads/rivers buffer", {"roads_rivers buffer"})
        'roads_rivers buffer (2)'
    """
    base = _NOT_IN_NAMES.sub("_", text).lstrip(" .-()").rstrip() or "Result"
    name = base[:_NAME_SIZE].rstrip()
    number = 1
    while name in taken:
        number += 1
        suffix = f" ({number})"
        name = base[: _NAME_SIZE - len(suffix)].rstrip() + suffix
    return name


class Delivery:
    """Delivers the results of one call of a tool."""

    def __init__(
        self,
        *,
        record: RunRecord,
        workspace: RunWorkspace,
        context: RunContext,
        repo: LayerRepository,
        settings: Settings,
        output: Output,
    ) -> None:
        """Prepare the delivery.

        Args:
            record: The run; gets the results.
            workspace: Where the results are.
            context: Log of the run.
            repo: The stored layers.
            settings: Application settings.
            output: What the user wants to have done with the results.
        """
        self._record = record
        self._ws = workspace
        self._context = context
        self._repo = repo
        self._settings = settings
        self._output = output
        self._exporter = Exporter(workspace, context, settings)

    def deliver(
        self,
        tool: Tool,
        outputs: Mapping[str, Any],
        *,
        target: LayerMetadata | None = None,
        label: str = "",
    ) -> None:
        """Deliver all outputs.

        Args:
            tool: The tool that made them.
            outputs: Results by name of the output.
            target: The layer to replace, as it was when the tool started.
            label: Tells the results of a batch item from the others.

        Raises:
            ToolError: If a result cannot be delivered as wanted.
        """
        results: list[tuple[str, Any]] = []
        for port in tool.outputs:
            value = outputs[port.name]
            text = port.name.replace("_", " ") if len(tool.outputs) > 1 else ""
            if isinstance(value, list | tuple):
                for number, part in enumerate(value, 1):
                    results.append((f"{text} {number}".strip(), part))
            elif value is not None:
                results.append((text, value))
        if not results:
            self._context.log("There is no result", "warning")
        if target is not None and len(results) != 1:
            raise ToolError("There is not exactly one result to replace the layer with")
        for part, value in results:
            self._context.check_cancelled()
            self._deliver(tool, value, self._title(tool, value, part, label), target)

    def _title(self, tool: Tool, value: Any, part: str, label: str) -> str:
        """Return a name for a result."""
        if self._output.name:
            return " ".join(filter(None, (self._output.name, label, part)))
        name = getattr(value, "name", "").strip()
        return name or " ".join(filter(None, (tool.name, label, part)))

    def _deliver(
        self, tool: Tool, value: Any, title: str, target: LayerMetadata | None
    ) -> None:
        export = self._output.mode == "export"
        if target is not None:
            if not isinstance(value, Table | Raster):
                raise ToolError("The result cannot replace a layer")
            layer = self._replace(target, value)
        else:
            match value:
                case Report():
                    self._report(value, title, export=export)
                    return
                case Selection():
                    self._select(value)
                    return
                case File():
                    self._add_file(value.path, value.name or title)
                    return
                case Table() | Raster() if export:
                    self._export(value, title)
                    return
                case Table() | Raster():
                    layer = self._save(tool, value, title)
                case _:
                    raise ToolError("The tool returned something that cannot be used")
        self._record.add(
            "layers", LayerOut.from_metadata(layer).model_dump(mode="json")
        )

    # --- layers

    def _save(self, tool: Tool, data: Table | Raster, title: str) -> LayerMetadata:
        """Save a result as a new layer."""
        name = layer_name(title, {layer.name for layer in self._repo.all()})
        source = f"Made with {tool.name}"
        if isinstance(data, Raster):
            id_ = uuid.uuid4().hex
            path = self._settings.raster_cache_dir / f"{id_}.tif"
            srid, bbox = self._make_cog(data, path)
            layer = LayerMetadata(
                id=id_,
                name=name,
                source=source,
                provider="cog",
                geom_type="raster",
                srid=srid,
                bbox=bbox,
                local_path=str(path),
            )
            try:
                self._repo.add(layer)
            except Exception:
                path.unlink(missing_ok=True)
                raise
        else:
            table = self._ws.owned(data)
            geom_type, srid, bbox = self._describe(table)
            layer = LayerMetadata(
                id=table.table.removeprefix("vec_"),
                name=name,
                source=source,
                provider="table" if srid is None else "postgis",
                table_name=table.table,
                geom_type=geom_type,
                srid=srid,
                bbox=bbox,
            )
            self._repo.add(layer)
            self._ws.keep(table)
        self._context.log(f"Saved as {name}")
        return layer

    def _make_cog(self, data: Raster, dest: Path) -> tuple[int | None, BBox]:
        return ingest_raster.make_cog(
            str(data.path),
            dest,
            settings=self._settings,
            stopped=lambda: self._context.cancelled,
        )

    def _describe(self, data: Table) -> Changed:
        if not isinstance(data, Vector):
            return None, None, None
        with self._ws.connection() as conn:
            bbox = table_extent(conn, data.table)
        if bbox is None:
            self._context.log("The result has no features", "warning")
        return data.geom_type, data.srid, bbox

    def _replace(self, layer: LayerMetadata, data: Table | Raster) -> LayerMetadata:
        """Replace the data of a layer by a result."""
        kind = "cog" if isinstance(data, Raster) else "table"
        if isinstance(data, Vector):
            kind = "postgis"
        if kind != layer.provider:
            raise ToolError(
                "The result is another kind of data than the layer, so it cannot"
                " replace it"
            )
        if isinstance(data, Raster):
            changed = self._replace_raster(layer, data)
        else:
            changed = replace_table(
                self._ws.pool, layer, self._ws.owned(data), timeout=self._ws.timeout
            )
        self._context.log(f"Changed {layer.name}")
        return changed

    def _replace_raster(self, layer: LayerMetadata, data: Raster) -> LayerMetadata:
        # A new file name, so that the layer changes in the moment the
        # transaction ends, and running tile requests can finish.
        folder = self._settings.raster_cache_dir
        dest = folder / f"{layer.id}_{uuid.uuid4().hex}.tif"
        srid, bbox = self._make_cog(data, dest)
        try:
            changed = replace_raster(
                self._ws.pool,
                dataclasses.replace(layer, srid=srid, bbox=bbox, local_path=str(dest)),
            )
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        if layer.local_path:
            Path(layer.local_path).unlink(missing_ok=True)
        return changed

    # --- files, reports and selections

    def _export(self, data: Table | Raster, title: str) -> None:
        """Write a result to a file."""
        type_ = "raster" if isinstance(data, Raster) else "table"
        if isinstance(data, Vector):
            type_ = "vector"
        stem = layer_name(title, set())
        format_ = self._format(type_)
        if isinstance(data, Raster):
            path = self._exporter.raster(data, format_, stem)
        else:
            path = self._exporter.table(self._ws.owned(data), format_, stem)
        self._add_file(path, path.name)

    def _format(self, type_: str) -> str:
        """Return the wanted format, or the usual one if it does not fit.

        Pipelines can have results of several kinds, but only one format is chosen.
        """
        formats = [f.id for f in formats_for(type_)]
        return self._output.format if self._output.format in formats else formats[0]

    def _report(self, report: Report, title: str, *, export: bool) -> None:
        values = json_safe(report.to_dict())
        if export:
            path = self._exporter.report(
                values, self._format("report"), layer_name(title, set())
            )
            self._add_file(path, path.name)
        else:
            self._record.add("reports", {"name": title, **values})

    def _select(self, selection: Selection) -> None:
        if selection.layer_id is None:
            raise ToolError("Features can only be selected in a stored layer")
        limit = self._settings.max_selected_features
        if len(selection.fids) > limit:
            raise ToolError(
                f"{len(selection.fids):,} features match, but at most {limit:,} can"
                " be selected"
            )
        fids = [int(fid) for fid in selection.fids]
        self._context.log(f"{len(fids)} features selected")
        self._record.add("selections", {"layer_id": selection.layer_id, "fids": fids})

    def _add_file(self, path: Path, name: str) -> None:
        """Offer a file for download."""
        wanted = Path(name)
        suffix = _NOT_IN_NAMES.sub("", wanted.suffix) or path.suffix
        stem = wanted.stem if wanted.suffix else name
        folder = self._record.files_dir
        taken = {p.name.removesuffix(suffix) for p in folder.iterdir()}
        dest = folder / f"{layer_name(stem, taken)}{suffix}"
        if path.is_relative_to(self._ws.directory):
            path.replace(dest)
        else:  # a tool returned its input
            shutil.copyfile(path, dest)
        size = dest.stat().st_size
        self._record.add("files", {"name": dest.name, "size": size})
        self._context.log(f"{dest.name} is ready")


def _lock_unchanged(conn: Any, layer: LayerMetadata) -> None:
    """Lock a layer, and raise if it changed since the tool read it."""
    row = conn.execute(
        "SELECT data_version FROM layers WHERE id = %s FOR UPDATE", (layer.id,)
    ).fetchone()
    if row is None:
        raise ToolError("The layer was deleted while the tool was running")
    if row[0] != layer.data_version:
        raise ToolError(
            "The layer was changed while the tool was running, so it was left as it"
            " is; run the tool again"
        )


def replace_table(
    pool: ConnectionPool, layer: LayerMetadata, data: Table, *, timeout: float
) -> LayerMetadata:
    """Put a new table in the place of the table of a layer, in one transaction.

    Args:
        pool: Database connection pool.
        layer: The layer, as it was when the tool read it.
        data: The new data; its table is renamed.
        timeout: Seconds it may take.

    Returns:
        The changed layer.

    Raises:
        ToolError: If the layer was changed or deleted in the meantime.
        ConflictError: If the layer is locked by another change.
    """
    old = sql.Identifier(SCHEMA, layer.table_name or "")
    with change(pool) as conn:
        set_timeout(conn, timeout)
        _lock_unchanged(conn, layer)
        conn.execute(sql.SQL("DROP TABLE {}").format(old))
        conn.execute(
            sql.SQL("ALTER TABLE {} RENAME TO {}").format(
                sql.Identifier(SCHEMA, data.table),
                sql.Identifier(layer.table_name or ""),
            )
        )
        geom_type, srid, bbox = None, None, None
        if isinstance(data, Vector):
            geom_type, srid = data.geom_type, data.srid
            bbox = table_extent(conn, layer.table_name or "")
        changed = dataclasses.replace(
            layer,
            geom_type=geom_type,
            srid=srid,
            bbox=bbox,
            data_version=layer.data_version + 1,
        )
        _update(conn, changed)
    return changed


def replace_raster(pool: ConnectionPool, layer: LayerMetadata) -> LayerMetadata:
    """Point a raster layer to a new file.

    Args:
        pool: Database connection pool.
        layer: The layer with its old version, but the new path, coordinate system
            and extent.

    Returns:
        The changed layer.

    Raises:
        ToolError: If the layer was changed or deleted in the meantime.
        ConflictError: If the layer is locked by another change.
    """
    changed = dataclasses.replace(layer, data_version=layer.data_version + 1)
    with change(pool) as conn:
        _lock_unchanged(conn, layer)
        _update(conn, changed)
    return changed


def _update(conn: Any, layer: LayerMetadata) -> None:
    conn.execute(
        "UPDATE layers SET geom_type = %s, srid = %s, bbox_minx = %s, bbox_miny = %s,"
        " bbox_maxx = %s, bbox_maxy = %s, local_path = %s, data_version = %s"
        " WHERE id = %s",
        (
            layer.geom_type,
            layer.srid,
            *(layer.bbox or (None,) * 4),
            layer.local_path,
            layer.data_version,
            layer.id,
        ),
    )
