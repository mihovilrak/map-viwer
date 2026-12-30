"""Import, export and web: layers and tables as files, with more choices."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import File, Table, Vector, unique_name
from mapviewer.errors import ToolError
from mapviewer.library._exports import (
    OGR_OPTIONS,
    file_stem,
    of_one_shape,
    ogr_options,
    position,
    prepare,
    save_csv,
    save_dxf,
    save_excel,
    save_shapefile,
    save_zip,
    short_names,
)
from mapviewer.library._fields import FIELDS_HELP, Rows
from mapviewer.library._shapes import LAYER, is_geographic, srid_of
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port, tools

ROWS = Port("rows", "table", help="Table or layer")
LAYERS = Port("layers", "vector", many=True, help="Layers to save")
RESULT = Port("result", "file")
FIELDS = Param("fields", "text", "", help=f"{FIELDS_HELP}; all if empty")
CRS = Param("crs", "crs", None, help="System of the file; that of the layer if empty")
FILE_NAME = Param(
    "file_name", "text", "", help="Name without ending; made from the layers if empty"
)
DEGREES = 4326
_DEGREE_DIGITS = 7
_METRE_DIGITS = 3


def _target(ws: Workspace, layer: Table, crs: int | str | None) -> int:
    """Return the coordinate system to write."""
    if crs is None:
        return layer.srid if isinstance(layer, Vector) else 0
    return srid_of(ws, crs)


def _digits(ws: Workspace, srid: int, decimals: int | None) -> int:
    """Return the number of decimals of coordinates: about 1 cm or 1 mm."""
    if decimals is not None:
        return decimals
    return _DEGREE_DIGITS if is_geographic(ws, srid) else _METRE_DIGITS


def _folder(ws: Workspace) -> Path:
    """Return a new folder, so that a file can have its own name."""
    folder = ws.new_file("")
    folder.mkdir()
    return folder


# --- maps


@tools.tool(
    "export_to_geopackage",
    "Export to GeoPackage",
    inputs=[LAYERS],
    outputs=[RESULT],
    params=[CRS, FILE_NAME],
)
def export_to_geopackage(
    context: RunContext, layers: Sequence[Vector], crs: int | str | None, file_name: str
) -> File:
    """Save one or more layers in one GeoPackage, the best format to keep all data.

    Every layer keeps its name, fields and ids, and its coordinate system unless you
    choose one for all.
    """
    ws = Workspace.of(context)
    names: list[str] = []
    stem = file_stem(file_name.strip() or (layers[0].name if len(layers) == 1 else ""))
    if stem == "layer" and len(layers) > 1:
        stem = "layers"
    dest = _folder(ws) / f"{stem}.gpkg"
    for number, layer in enumerate(layers):
        context.progress(number / len(layers))
        name = file_stem(layer.name, names)
        names.append(name)
        data = prepare(context, layer, srid=_target(ws, layer, crs))
        update = ["-update"] if number else []
        ws.write_ogr(data, dest, [*OGR_OPTIONS["gpkg"], *update, "-nln", name], context)
        context.log(f"{name} was added")
    return File(dest, dest.name)


@tools.tool(
    "export_to_shapefile",
    "Export to Shapefile",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        FIELDS,
        CRS,
        Param(
            "encoding",
            "choice",
            "UTF-8",
            choices=("UTF-8", "Windows-1250"),
            help="Of the texts; some old programs only read Windows-1250",
        ),
    ],
)
def export_to_shapefile(
    context: RunContext,
    layer: Vector,
    fields: str,
    crs: int | str | None,
    encoding: str,
) -> File:
    """Save a layer as a Shapefile in a zip archive.

    Names of fields are shortened to ten plain letters, digits and _, because the format
    allows no more; the log lists the new names. Texts are cut after 254 bytes, and
    dates with a time become text. A layer with several kinds of geometry gives one
    Shapefile for each. GeoPackage has none of these limits.
    """
    ws = Workspace.of(context)
    folder = _folder(ws)
    files = shapefiles(
        context,
        layer,
        folder,
        file_stem(layer.name),
        fields=fields,
        srid=_target(ws, layer, crs),
        encoding=encoding,
    )
    dest = _folder(ws) / f"{file_stem(layer.name)}.zip"
    save_zip(files, dest)
    return File(dest, dest.name)


def shapefiles(
    context: RunContext,
    layer: Vector,
    folder: Path,
    stem: str,
    *,
    fields: str = "",
    srid: int | None = None,
    encoding: str = "UTF-8",
) -> list[Path]:
    """Write a Shapefile for each kind of geometry in a layer."""
    rows = Rows(context, layer)
    chosen = rows.fields(fields)
    names = short_names(chosen)
    for old, new in names.items():
        if old != new:
            context.log(f'The field "{old}" is saved as "{new}"')
    data = prepare(
        context,
        layer,
        fields=chosen,
        srid=srid,
        names=names,
        as_text=[n for n in chosen if rows.column(n).kind in ("datetime", "other")],
    )
    if not isinstance(data, Vector):
        raise ToolError("The layer has no geometry")
    code = "CP1250" if encoding == "Windows-1250" else "UTF-8"
    files = []
    for word, part in of_one_shape(context, data).items():
        name = f"{stem}_{word}" if word else stem
        files += save_shapefile(
            Workspace.of(context), context, part, folder, name, encoding=code
        )
    return files


@tools.tool(
    "export_to_geojson",
    "Export to GeoJSON",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        FIELDS,
        Param(
            "crs",
            "crs",
            DEGREES,
            help="The standard only allows EPSG:4326; other systems do not work in all"
            " programs",
        ),
        Param(
            "decimals",
            "integer",
            None,
            minimum=0,
            maximum=15,
            help="Of the coordinates; 7 for degrees and 3 for metres if empty",
        ),
    ],
)
def export_to_geojson(
    context: RunContext,
    layer: Vector,
    fields: str,
    crs: int | str,
    decimals: int | None,
) -> File:
    """Save a layer as GeoJSON, a text format for web maps.

    With fewer decimals the file gets smaller: 5 decimals of a degree are about 1 m. In
    EPSG:4326 the file follows the current standard (RFC 7946).
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    chosen = Rows(context, layer).fields(fields)
    data = prepare(context, layer, fields=chosen, srid=srid)
    options = list(OGR_OPTIONS["geojson"])
    if srid != DEGREES:
        options = ["-f", "GeoJSON", "-preserve_fid", "-lco", "RFC7946=NO"]
        context.log(f"Coordinates are in EPSG:{srid}, which is not standard GeoJSON")
    options += ["-lco", f"COORDINATE_PRECISION={_digits(ws, srid, decimals)}"]
    dest = _folder(ws) / f"{file_stem(layer.name)}.geojson"
    ws.write_ogr(data, dest, [*options, "-nln", dest.stem], context)
    return File(dest, dest.name)


@tools.tool(
    "export_to_kml",
    "Export to KML",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("name_field", "field", None, help="Field with the label of each feature"),
        Param(
            "description_field",
            "field",
            None,
            help="Field with the text that is shown when a feature is clicked",
        ),
        FIELDS,
    ],
)
def export_to_kml(
    context: RunContext,
    layer: Vector,
    name_field: str | None,
    description_field: str | None,
    fields: str,
) -> File:
    """Save a layer for Google Earth and other viewers.

    Coordinates are written in EPSG:4326, as the format demands. Invalid polygons are
    repaired in the file. Without a field for the label, a field called name is used if
    there is one.
    """
    rows = Rows(context, layer)
    chosen = rows.fields(fields)
    names: dict[str, str] = {}
    for field, special in ((name_field, "Name"), (description_field, "description")):
        if field is None:
            continue
        rows.column(field)
        if field in names:
            raise ToolError("The label and the description need different fields")
        chosen += [field] if field not in chosen else []
        names[field] = special
    # Other fields with these names would be taken instead.
    special = {name.lower() for name in names.values()}
    used = {*chosen, *names.values()}
    for field in chosen:
        if field not in names and field.lower() in special:
            names[field] = unique_name(f"{field}_1", used)
            used.add(names[field])
    ws = Workspace.of(context)
    texts = [f for f in (name_field, description_field) if f is not None]
    data = prepare(
        context, layer, fields=chosen, srid=DEGREES, names=names, as_text=texts
    )
    dest = _folder(ws) / f"{file_stem(layer.name)}.kml"
    ws.write_ogr(data, dest, [*OGR_OPTIONS["kml"], "-nln", dest.stem], context)
    return File(dest, dest.name)


@tools.tool(
    "export_to_dxf",
    "Export to DXF",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "layer_field",
            "field",
            None,
            help="Field with the name of the CAD layer of each feature; all are on"
            " layer 0 if empty",
        ),
        Param(
            "polygons",
            "choice",
            "outlines",
            choices=("outlines", "filled"),
            help="Draw polygons as closed lines or as hatches",
        ),
        CRS,
    ],
)
def export_to_dxf(
    context: RunContext,
    layer: Vector,
    layer_field: str | None,
    polygons: str,
    crs: int | str | None,
) -> File:
    """Save the geometries of a layer for CAD programs.

    A DXF file holds no fields and no coordinate system, so tell the recipient which one
    it is. Use a system in metres: drawings in degrees are distorted.
    """
    ws = Workspace.of(context)
    srid = _target(ws, layer, crs)
    context.log(f"Coordinates are in EPSG:{srid}")
    if is_geographic(ws, srid) or srid == WEB_SRID:
        context.log("Lengths in the drawing are not metres in this system", "warning")
    drawing_layer = None
    if layer_field is not None:
        rows = Rows(context, layer)
        rows.column(layer_field)
        drawing_layer = sql.SQL(
            "coalesce(nullif(left(btrim(regexp_replace(t.{}::text,"
            " '[<>/\\\\\":;?*|=,`[:cntrl:]]', '_', 'g')), 200), ''), '0')"
        ).format(sql.Identifier(layer_field))
    data = prepare(
        context, layer, fields=[layer_field] if layer_field else [], srid=srid
    )
    if not isinstance(data, Vector):
        raise ToolError("The layer has no geometry")
    dest = _folder(ws) / f"{file_stem(layer.name)}.dxf"
    save_dxf(
        ws,
        context,
        data,
        dest,
        drawing_layer=drawing_layer,
        options=[
            "--config",
            "DXF_WRITE_HATCH",
            "YES" if polygons == "filled" else "NO",
        ],
    )
    return File(dest, dest.name)


# --- tables

_DELIMITERS = {"comma": ",", "semicolon": ";", "tab": "\t"}
# Name in PostgreSQL, and whether to write a byte order mark.
_ENCODINGS = {
    "UTF-8 for Excel": ("UTF8", True),
    "UTF-8": ("UTF8", False),
    "Windows-1250": ("WIN1250", False),
}


@tools.tool(
    "export_to_csv",
    "Export to CSV",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELDS,
        Param(
            "coordinates",
            "choice",
            "none",
            choices=("none", "x and y", "WKT"),
            help="Add columns x and y, or one with the whole geometry as text; only for"
            " layers",
        ),
        Param(
            "crs",
            "crs",
            None,
            help="System of the coordinates; that of the layer if empty",
        ),
        Param(
            "decimals",
            "integer",
            None,
            minimum=0,
            maximum=15,
            help="Of the coordinates; 7 for degrees and 3 for metres if empty",
        ),
        Param(
            "delimiter",
            "choice",
            "comma",
            choices=tuple(_DELIMITERS),
            help="Character between the columns",
        ),
        Param(
            "decimal_comma",
            "boolean",
            False,
            help="Write 1,5 and not 1.5; choose the semicolon as delimiter too",
        ),
        Param(
            "encoding",
            "choice",
            "UTF-8 for Excel",
            choices=tuple(_ENCODINGS),
            help="How letters such as č are stored; Excel needs a mark for UTF-8",
        ),
    ],
)
def export_to_csv(
    context: RunContext,
    rows: Table,
    fields: str,
    coordinates: str,
    crs: int | str | None,
    decimals: int | None,
    delimiter: str,
    decimal_comma: bool,
    encoding: str,
) -> File:
    """Save the fields of a table or layer as text, with coordinates if you like.

    The first column is the id. For lines and polygons, x and y are a point on them. For
    Excel with Croatian or German settings choose the semicolon and the decimal comma.
    """
    ws = Workspace.of(context)
    if decimal_comma and delimiter == "comma":
        raise ToolError("Choose another delimiter than the comma for decimal commas")
    extra: dict[str, sql.Composable] = {}
    if coordinates != "none":
        if not isinstance(rows, Vector):
            raise ToolError("A table has no coordinates; choose a layer")
        srid = _target(ws, rows, crs)
        digits = _digits(ws, srid, decimals)
        if coordinates == "WKT":
            moved = prepare(context, rows, srid=srid)
            rows = Vector(moved.table, rows.name, srid=srid)
            extra["wkt"] = sql.SQL("ST_AsText(t.geom, {})").format(sql.Literal(digits))
        else:
            extra["x"], extra["y"] = position(rows, srid, digits)
        context.log(f"Coordinates are in EPSG:{srid}")
    code, mark = _ENCODINGS[encoding]
    dest = _folder(ws) / f"{file_stem(rows.name)}.csv"
    save_csv(
        context,
        rows,
        dest,
        fields=Rows(context, rows).fields(fields),
        extra=extra,
        delimiter=_DELIMITERS[delimiter],
        decimal_comma=decimal_comma,
        encoding=code,
        mark=mark,
    )
    return File(dest, dest.name)


@tools.tool(
    "export_to_excel",
    "Export to Excel",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELDS,
        Param(
            "coordinates",
            "boolean",
            False,
            help="Add columns x and y; only for layers",
        ),
        Param(
            "crs",
            "crs",
            None,
            help="System of the coordinates; that of the layer if empty",
        ),
    ],
)
def export_to_excel(
    context: RunContext,
    rows: Table,
    fields: str,
    coordinates: bool,
    crs: int | str | None,
) -> File:
    """Save the fields of a table or layer as an Excel workbook (XLSX).

    The first column is the id. For lines and polygons, x and y are a point on them. A
    sheet holds at most 1,048,575 rows. Formulas in texts are not calculated.
    """
    return _workbook(context, rows, fields, coordinates, crs, "XLSX", ".xlsx")


@tools.tool(
    "export_to_opendocument",
    "Export to OpenDocument",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELDS,
        Param(
            "coordinates",
            "boolean",
            False,
            help="Add columns x and y; only for layers",
        ),
        Param(
            "crs",
            "crs",
            None,
            help="System of the coordinates; that of the layer if empty",
        ),
    ],
)
def export_to_opendocument(
    context: RunContext,
    rows: Table,
    fields: str,
    coordinates: bool,
    crs: int | str | None,
) -> File:
    """Save the fields of a table or layer as an OpenDocument spreadsheet (ODS).

    This is the format of LibreOffice; new versions of Excel read it too. The first
    column is the id. For lines and polygons, x and y are a point on them. A sheet holds
    at most 1,048,575 rows. Formulas in texts are not calculated.
    """
    return _workbook(context, rows, fields, coordinates, crs, "ODS", ".ods")


def _workbook(
    context: RunContext,
    rows: Table,
    fields: str,
    coordinates: bool,
    crs: int | str | None,
    driver: str,
    suffix: str,
) -> File:
    """Write a spreadsheet with one sheet."""
    ws = Workspace.of(context)
    source = Rows(context, rows)
    chosen = source.fields(fields)
    parts: list[sql.Composable] = [sql.SQL("t.fid")]
    if coordinates:
        srid = _target(ws, rows, crs)
        x, y = position(rows, srid, None)
        for wanted, value in (("x", x), ("y", y)):
            name = unique_name(wanted, {"fid", *source.names})
            parts.append(sql.SQL("{} AS {}").format(value, sql.Identifier(name)))
        context.log(f"Coordinates are in EPSG:{srid}")
    parts += [source.ref(name) for name in chosen]
    data = ws.create_table(
        sql.SQL("SELECT {} FROM {} AS t").format(
            sql.SQL(", ").join(parts), source.source
        ),
        name=rows.name,
    )
    dest = _folder(ws) / f"{file_stem(rows.name)}{suffix}"
    save_excel(ws, context, data, dest, dest.stem, driver=driver)
    return File(dest, dest.name)


# --- several layers

_FORMATS = {
    "GeoPackage": "gpkg",
    "Shapefile": "shp",
    "GeoJSON": "geojson",
    "KML": "kml",
    "FlatGeobuf": "fgb",
    "DXF": "dxf",
    "CSV": "csv",
}


@tools.tool(
    "export_selected_layers",
    "Export selected layers",
    inputs=[LAYERS],
    outputs=[RESULT],
    params=[
        Param(
            "format",
            "choice",
            "GeoPackage",
            choices=tuple(_FORMATS),
            help="DXF has no fields, and CSV no geometries",
        ),
        CRS,
        FILE_NAME,
    ],
)
def export_selected_layers(
    context: RunContext,
    layers: Sequence[Vector],
    format: str,
    crs: int | str | None,
    file_name: str,
) -> File:
    """Save several layers as files of the same format, in one zip archive.

    GeoJSON and KML are always in EPSG:4326. For all layers in one file use "Export to
    GeoPackage".
    """
    ws = Workspace.of(context)
    kind = _FORMATS[format]
    if crs is not None and kind in ("geojson", "kml", "csv"):
        context.log(f"The coordinate system is not used for {format}", "warning")
        crs = None
    folder = _folder(ws)
    files: list[Path] = []
    names: list[str] = []
    for number, layer in enumerate(layers):
        context.progress(number / len(layers))
        name = file_stem(layer.name, names)
        names.append(name)
        srid = _target(ws, layer, crs)
        dest = folder / f"{name}.{kind}"
        if kind == "shp":
            files += shapefiles(context, layer, folder, name, srid=srid)
            continue
        files.append(dest)
        if kind == "csv":
            save_csv(context, layer, dest)
            continue
        data = prepare(context, layer, srid=srid)
        if kind == "dxf" and isinstance(data, Vector):
            save_dxf(ws, context, data, dest)
        else:
            options = ogr_options(ws, kind, data)
            ws.write_ogr(data, dest, [*options, "-nln", name], context)
    stem = file_stem(file_name) if file_name.strip() else "layers"
    archive = _folder(ws) / f"{stem}.zip"
    save_zip(files, archive)
    context.log(f"{len(layers)} layers were saved")
    return File(archive, archive.name)
