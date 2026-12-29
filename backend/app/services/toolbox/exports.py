"""Results as files to download."""

from __future__ import annotations

import csv
import json
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import rasterio
from mapviewer import Raster, RunContext, Table, ToolError, Vector
from mapviewer.library._exports import (
    OGR_OPTIONS,
    SHAPES,
    save_dxf,
    save_excel,
    save_shapefile,
    save_zip,
)
from rasterio.enums import ColorInterp

from app.services import attributes
from app.services.toolbox.workspace import RunWorkspace


class Exporter:
    """Writes results to the temporary folder of a run."""

    def __init__(self, workspace: RunWorkspace, context: RunContext) -> None:
        """Create the exporter of a run.

        Args:
            workspace: Where the results are.
            context: Gets the warnings of the programs.
        """
        self._ws = workspace
        self._context = context

    def _new_path(self, name: str) -> Path:
        """Return a path in a new folder, so that the file can have its own name."""
        folder = self._ws.directory / uuid.uuid4().hex
        folder.mkdir()
        return folder / name

    # --- tables and vector layers

    def table(self, data: Table, format_: str, stem: str) -> Path:
        """Write a table or vector layer.

        Args:
            data: The table; it must belong to the workspace.
            format_: Id of the format.
            stem: File name without extension.

        Returns:
            The file, named after ``stem``.

        Raises:
            ToolError: If the format cannot hold the data.
        """
        if format_ == "csv":
            dest = self._new_path(f"{stem}.csv")
            source = attributes.export_csv(
                self._ws.pool,
                data.table,
                attributes.RowQuery(),
                timeout=self._ws.timeout,
            )
            with source, dest.open("wb") as file:
                shutil.copyfileobj(source, file)
            return dest
        if format_ == "xlsx":
            dest = self._new_path(f"{stem}.xlsx")
            save_excel(self._ws, self._context, data, dest, stem)
            return dest
        if not isinstance(data, Vector):
            raise ToolError("A table without geometry can be exported as csv or xlsx")
        if format_ == "shp":
            return self._shapefile(data, stem)
        dest = self._new_path(f"{stem}.{format_}")
        if format_ == "dxf":
            save_dxf(self._ws, self._context, data, dest)
        else:
            options = [*OGR_OPTIONS[format_], "-nln", stem]
            self._ws.write_ogr(data, dest, options, self._context)
        return dest

    def _shapefile(self, data: Vector, stem: str) -> Path:
        if data.geom_type not in {type_ for _, type_ in SHAPES.values()}:
            raise ToolError(
                "A Shapefile holds only one kind of geometry, but the result has"
                " several; choose another format"
            )
        folder = self._new_path("")
        dest = self._new_path(f"{stem}.zip")
        save_zip(save_shapefile(self._ws, self._context, data, folder, stem), dest)
        return dest

    # --- rasters

    def raster(self, data: Raster, format_: str, stem: str) -> Path:
        """Write a raster as GeoTIFF or PNG.

        Returns:
            The file, named after ``stem``.
        """
        dest = self._new_path(f"{stem}.{format_}")
        if format_ == "png":
            options = self._png_options(data.path)
        else:
            options = [
                *("-of", "GTiff", "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES"),
                *("-co", "BIGTIFF=IF_SAFER"),
            ]
        self._ws.run_program(
            ["gdal_translate", *options, str(data.path), str(dest)], self._context
        )
        return dest

    def _png_options(self, path: Path) -> list[str]:
        """Return options for a picture that looks like the layer on the map."""
        with rasterio.open(path) as src:
            colours, types = src.colorinterp, src.dtypes
        bands = [1]
        if len(colours) >= 3:
            bands = [1, 2, 3]
            if len(colours) > 3 and colours[3] == ColorInterp.alpha:
                bands.append(4)
        options = ["-of", "PNG", *(p for b in bands for p in ("-b", str(b)))]
        if any(types[b - 1] != "uint8" for b in bands):
            self._context.log("Values were stretched to 0-255 for the picture")
            options += ["-ot", "Byte", "-scale", "-a_nodata", "none"]
        return options

    # --- reports

    def report(self, values: Mapping[str, Any], format_: str, stem: str) -> Path:
        """Write a report as JSON or CSV.

        Args:
            values: The report as JSON data.
            format_: ``json`` or ``csv``.
            stem: File name without extension.

        Returns:
            The file, named after ``stem``.
        """
        dest = self._new_path(f"{stem}.{format_}")
        if format_ == "json":
            text = json.dumps(values, indent=2, ensure_ascii=False)
            dest.write_text(text, encoding="utf-8")
            return dest
        # With a byte order mark, or spreadsheets misread accented letters.
        with dest.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(values["values"].items())
            for table in values["tables"]:
                writer.writerows([[], [table["title"]], table["columns"]])
                writer.writerows(table["rows"])
        return dest
