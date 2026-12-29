"""Results as files to download."""

from __future__ import annotations

import csv
import json
import shutil
import uuid
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import rasterio
from mapviewer import Raster, RunContext, Table, ToolError, Vector
from psycopg import sql
from rasterio.enums import ColorInterp

from app.core.config import Settings
from app.services import attributes
from app.services.ingest_vector import SCHEMA, ogr_pg_target
from app.services.toolbox.workspace import RunWorkspace

EXCEL_ROWS = 1_048_575
"""Rows of an Excel sheet, without the header."""

_SHAPEFILE_TYPES = ("MultiPoint", "MultiLineString", "MultiPolygon")
_SHAPEFILE_PARTS = (".shp", ".shx", ".dbf", ".prj", ".cpg")
_SHEET_NAME = 31

# Driver, extra options and layer options of the formats made from a whole table.
_OGR: dict[str, tuple[str, ...]] = {
    "gpkg": ("-f", "GPKG", "-preserve_fid"),
    "geojson": (
        *("-f", "GeoJSON", "-preserve_fid", "-t_srs", "EPSG:4326"),
        *("-lco", "RFC7946=YES"),
    ),
    "shp": ("-f", "ESRI Shapefile", "-lco", "ENCODING=UTF-8"),
    "kml": ("-f", "LIBKML", "-t_srs", "EPSG:4326"),
    "fgb": ("-f", "FlatGeobuf"),
}


class Exporter:
    """Writes results to the temporary folder of a run."""

    def __init__(
        self, workspace: RunWorkspace, context: RunContext, settings: Settings
    ) -> None:
        """Create the exporter of a run.

        Args:
            workspace: Where the results are.
            context: Gets the warnings of the programs.
            settings: Application settings.
        """
        self._ws = workspace
        self._context = context
        self._settings = settings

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
            return self._excel(data, stem)
        if not isinstance(data, Vector):
            raise ToolError("A table without geometry can be exported as csv or xlsx")
        if format_ == "dxf":
            return self._dxf(data, stem)
        if format_ == "shp":
            return self._shapefile(data, stem)
        dest = self._new_path(f"{stem}.{format_}")
        self._ogr2ogr(data, dest, *_OGR[format_], "-nln", stem)
        return dest

    def _ogr2ogr(
        self,
        data: Table,
        dest: Path,
        *options: str,
        query: sql.Composable | None = None,
    ) -> None:
        """Copy a table, or the result of a query, to a file."""
        target, env = ogr_pg_target(self._settings.database_url)
        source = (
            [f"{SCHEMA}.{data.table}"]
            if query is None
            else ["-sql", query.as_string(None)]
        )
        self._ws.run_with_env(
            ["ogr2ogr", *options, str(dest), target, *source], self._context, env
        )

    def _shapefile(self, data: Vector, stem: str) -> Path:
        if data.geom_type not in _SHAPEFILE_TYPES:
            raise ToolError(
                "A Shapefile holds only one kind of geometry, but the result has"
                " several; choose another format"
            )
        main = self._new_path(f"{stem}.shp")
        self._ogr2ogr(data, main, *_OGR["shp"])
        dest = self._new_path(f"{stem}.zip")
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as archive:
            for part in sorted(main.parent.iterdir()):
                if part.suffix in _SHAPEFILE_PARTS:
                    archive.write(part, part.name)
        return dest

    def _dxf(self, data: Vector, stem: str) -> Path:
        dest = self._new_path(f"{stem}.dxf")
        # DXF has no attributes and no multi-geometries.
        query = sql.SQL("SELECT (ST_Dump(geom)).geom AS geom FROM {}").format(
            sql.Identifier(SCHEMA, data.table)
        )
        self._ogr2ogr(data, dest, "-f", "DXF", query=query)
        return dest

    def _excel(self, data: Table, stem: str) -> Path:
        columns = self._ws.columns(data)
        with self._ws.connection() as conn:
            row = conn.execute(
                sql.SQL("SELECT count(*) FROM {}").format(
                    sql.Identifier(SCHEMA, data.table)
                )
            ).fetchone()
        if row and row[0] > EXCEL_ROWS:
            raise ToolError(
                f"An Excel sheet holds at most {EXCEL_ROWS:,} rows; export as CSV"
            )
        names: list[sql.Composable] = [sql.Identifier("fid")]
        for column in columns:
            name = sql.Identifier(column.name)
            # Lists, JSON and the like have no counterpart in Excel.
            names.append(
                sql.SQL("{}::text AS {}").format(name, name)
                if column.kind == "other"
                else name
            )
        query = sql.SQL("SELECT {} FROM {} ORDER BY fid").format(
            sql.SQL(", ").join(names), sql.Identifier(SCHEMA, data.table)
        )
        dest = self._new_path(f"{stem}.xlsx")
        sheet = stem[:_SHEET_NAME].strip() or "Sheet1"
        self._ogr2ogr(data, dest, "-f", "XLSX", "-nln", sheet, query=query)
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
