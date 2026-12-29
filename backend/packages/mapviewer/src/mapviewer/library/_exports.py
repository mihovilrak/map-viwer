"""Writing layers and tables to files. The app uses this for its exports too."""

from __future__ import annotations

import re
import unicodedata
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector, unique_name
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._fields import Rows
from mapviewer.library._shapes import transformed
from mapviewer.postgis import Workspace

EXCEL_ROWS = 1_048_575
"""Rows of an Excel sheet, without the header."""

OGR_OPTIONS: dict[str, tuple[str, ...]] = {
    "gpkg": ("-f", "GPKG", "-preserve_fid"),
    "geojson": (
        *("-f", "GeoJSON", "-preserve_fid", "-t_srs", "EPSG:4326"),
        *("-lco", "RFC7946=YES"),
    ),
    "shp": ("-f", "ESRI Shapefile", "-lco", "ENCODING=UTF-8"),
    "kml": ("-f", "LIBKML", "-t_srs", "EPSG:4326"),
    "fgb": ("-f", "FlatGeobuf"),
}
"""Options for ``ogr2ogr`` by file format, for formats made from a whole table."""

SHAPES = {1: ("points", "MultiPoint"), 2: ("lines", "MultiLineString")}
SHAPES[3] = ("polygons", "MultiPolygon")
"""Kinds of geometry that a Shapefile can hold, by the number of PostGIS."""

_SHAPEFILE_PARTS = (".shp", ".shx", ".dbf", ".prj", ".cpg")
_SHEET_NAME = 31
_NOT_IN_NAMES = re.compile(r"[^\w .\-()]+")
_NAME_SIZE = 100


def file_stem(name: str, taken: Iterable[str] = ()) -> str:
    """Return a name for a file or layer, without characters that cause trouble.

    It never starts with a dash, which programs would take for an option.

    Args:
        name: The wanted name.
        taken: Names in use; a number is added to a name that is one of them.
    """
    base = _NOT_IN_NAMES.sub("_", name).lstrip(" .-()").rstrip(" .") or "layer"
    base = base[:_NAME_SIZE].rstrip(" .")
    used = {t.casefold() for t in taken}
    stem, number = base, 1
    while stem.casefold() in used:
        number += 1
        stem = f"{base}_{number}"
    return stem


# --- choosing what is written


def prepare(
    context: RunContext,
    data: Table,
    *,
    fields: str = "",
    srid: int | None = None,
    names: Callable[[Sequence[str]], Mapping[str, str]] | None = None,
    dates_as_text: bool = False,
) -> Table:
    """Return a table with only what is to be written.

    This is the input itself, if there is nothing to change.

    Args:
        context: The run.
        data: Input of the tool; only its selected rows are used.
        fields: Names of the wanted fields, separated by commas; all if empty.
        srid: Coordinate system to transform to.
        names: Returns new names for the fields, by their old names.
        dates_as_text: Turn times into text, for formats that do not know them.
    """
    rows = Rows(context, data)
    chosen = rows.fields(fields)
    new = {name: name for name in chosen} | dict(names(chosen) if names else {})
    source = data.srid if isinstance(data, Vector) else 0
    move = isinstance(data, Vector) and srid is not None and srid != source
    timed = [
        name
        for name in chosen
        if dates_as_text and rows.column(name).kind in ("datetime", "other")
    ]
    if (
        data.fids is None
        and not move
        and not timed
        and chosen == rows.names
        and all(old == name for old, name in new.items())
    ):
        return data
    parts: list[sql.Composable] = [sql.SQL("t.fid")]
    if isinstance(data, Vector):
        geometry: sql.Composable = identifier("t", "geom")
        if move and srid is not None:
            geometry = transformed(geometry, source, srid)
        parts.append(sql.SQL("{} AS geom").format(geometry))
    for old in chosen:
        value = rows.text(old) if old in timed else rows.ref(old)
        parts.append(sql.SQL("{} AS {}").format(value, identifier(new[old])))
    query = sql.SQL("SELECT {} FROM {} AS t").format(
        sql.SQL(", ").join(parts), rows.source
    )
    if isinstance(data, Vector):
        return rows.ws.create_vector(
            query, srid=srid or source, name=data.name, keep_empty=True
        )
    return rows.ws.create_table(query, name=data.name)


def of_one_shape(context: RunContext, layer: Vector) -> dict[str, Vector]:
    """Split a layer with mixed geometries, for formats that hold only one kind.

    Returns:
        The layers by a word for their kind, or the layer itself under an empty one.
    """
    if layer.geom_type in {type_ for _, type_ in SHAPES.values()}:
        return {"": layer}
    ws = Workspace.of(context)
    result = {}
    kept = sql.SQL("ST_CollectionExtract(t.geom, {})")
    attributes, _ = ws.attributes(layer, "t")
    for number, (word, _type) in SHAPES.items():
        geometry = kept.format(sql.Literal(number))
        with ws.connection() as conn:
            found = conn.execute(
                sql.SQL(
                    "SELECT 1 FROM {} AS t WHERE NOT ST_IsEmpty({}) LIMIT 1"
                ).format(ws.relation(layer), geometry)
            ).fetchone()
        if found:
            result[word] = ws.create_vector(
                sql.SQL("SELECT t.fid, {} AS geom {} FROM {} AS t").format(
                    geometry, attributes, ws.relation(layer)
                ),
                srid=layer.srid,
                name=f"{layer.name} {word}".strip(),
            )
    if not result:
        raise ToolError(f"{layer.name or 'The layer'} has no features with a geometry")
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT count(*) FROM {} AS t WHERE geom IS NULL OR ST_IsEmpty(geom)"
            ).format(ws.relation(layer))
        ).fetchone()
    if row and row[0]:
        context.log(f"{row[0]} features without a geometry were left out", "warning")
    return result


def short_names(names: Sequence[str]) -> dict[str, str]:
    """Return names of at most ten plain letters, digits and ``_`` for dBase files.

    Example:
        >>> short_names(["Površina km2", "površina km"])
        {'Površina km2': 'Povrsina_k', 'površina km': 'povrsina_2'}
    """
    result: dict[str, str] = {}
    used: set[str] = set()
    for name in names:
        text = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
        text = "".join(c for c in text if not unicodedata.combining(c))
        base = re.sub(r"[^A-Za-z0-9_]+", "_", text)[:10] or "field"
        short, number = base, 1
        while short.lower() in used:
            number += 1
            short = f"{base[: 9 - len(str(number))]}_{number}"
        used.add(short.lower())
        result[name] = short
    return result


# --- writing


def save_shapefile(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    folder: Path,
    stem: str,
    *,
    encoding: str = "UTF-8",
) -> list[Path]:
    """Write a layer with one kind of geometry as a Shapefile.

    Returns:
        The files it consists of.
    """
    main = folder / f"{stem}.shp"
    options = [*OGR_OPTIONS["shp"][:-1], f"ENCODING={encoding}"]
    ws.write_ogr(layer, main, options, context)
    parts = (main.with_name(stem + suffix) for suffix in _SHAPEFILE_PARTS)
    return [part for part in parts if part.exists()]


def save_zip(files: Iterable[Path], dest: Path) -> None:
    """Put files into a new zip archive, without folders."""
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.name)


def save_dxf(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    dest: Path,
    *,
    drawing_layer: sql.Composable | None = None,
    options: Sequence[str] = (),
) -> None:
    """Write the geometries of a layer as DXF.

    Args:
        ws: Where the layer is.
        context: Gets the warnings.
        layer: All its rows are written.
        dest: The file.
        drawing_layer: SQL for the name of the CAD layer of the row ``t``. The query
            has no parameters, so names go through ``sql.Identifier``.
        options: More options for ``ogr2ogr``.
    """
    name = (
        sql.SQL("")
        if drawing_layer is None
        else sql.SQL('{} AS "Layer", ').format(drawing_layer)
    )
    # DXF has no attributes and no multi-geometries.
    query = sql.SQL("SELECT {}(ST_Dump(geom)).geom AS geom FROM {} AS t").format(
        name, sql.Identifier(ws.schema, layer.table)
    )
    ws.write_ogr(layer, dest, ["-f", "DXF", *options], context, query=query)


def save_excel(
    ws: Workspace, context: RunContext, data: Table, dest: Path, sheet: str
) -> None:
    """Write the attributes of a table to a sheet of a new workbook.

    Raises:
        ToolError: If there are too many rows.
    """
    source = sql.Identifier(ws.schema, data.table)
    with ws.connection() as conn:
        row = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(source)).fetchone()
    if row and row[0] > EXCEL_ROWS:
        raise ToolError(
            f"An Excel sheet holds at most {EXCEL_ROWS:,} rows; export as CSV"
        )
    names: list[sql.Composable] = [sql.Identifier("fid")]
    for column in ws.columns(data):
        name = sql.Identifier(column.name)
        # Lists, JSON and the like have no counterpart in Excel.
        names.append(
            sql.SQL("{}::text AS {}").format(name, name)
            if column.kind == "other"
            else name
        )
    query = sql.SQL("SELECT {} FROM {} ORDER BY fid").format(
        sql.SQL(", ").join(names), source
    )
    name = sheet[:_SHEET_NAME].strip() or "Sheet1"
    ws.write_ogr(data, dest, ["-f", "XLSX", "-nln", name], context, query=query)


def with_coordinates(
    context: RunContext, data: Table, *, srid: int, digits: int | None
) -> Table:
    """Add the fields ``x`` and ``y`` with the position of each feature.

    For lines and polygons this is a point on them.
    """
    if not isinstance(data, Vector):
        raise ToolError("A table has no coordinates; choose a layer")
    ws = Workspace.of(context)
    attributes, names = ws.attributes(data, "t")
    x = unique_name("x", set(names))
    y = unique_name("y", {*names, x})
    value: LiteralString = "ST_{axis}(p.geom)"
    if digits is not None:
        value = "round(ST_{axis}(p.geom)::numeric, {digits})"
    template = sql.SQL(value)
    rounded = sql.Literal(digits)
    return ws.create_table(
        sql.SQL(
            "SELECT t.fid, {} AS {}, {} AS {} {} FROM {} AS t CROSS JOIN LATERAL"
            " (SELECT {} AS geom) AS p"
        ).format(
            template.format(axis=sql.SQL("X"), digits=rounded),
            identifier(x),
            template.format(axis=sql.SQL("Y"), digits=rounded),
            identifier(y),
            attributes,
            ws.relation(data),
            transformed(sql.SQL("ST_PointOnSurface(t.geom)"), data.srid, srid),
        ),
        name=data.name,
    )
