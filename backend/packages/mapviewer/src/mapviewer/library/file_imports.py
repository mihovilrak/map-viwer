"""Import, export and web: layers and tables from files."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import rasterio
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Report, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.files import input_driver, input_options
from mapviewer.library._fields import FIELDS_HELP, Rows, field_names, split_items
from mapviewer.library._files import (
    CRS,
    ENCODINGS,
    FILE,
    RASTER_FILES,
    VECTOR_FILES,
    Source,
    encoding_param,
    find_layer,
    find_sources,
    load_layer,
    load_text_table,
    read_layers,
)
from mapviewer.library._raster import crs_name, read_crs
from mapviewer.library.vector_creation import (
    geometry_from_wkt_column,
    points_from_table,
)
from mapviewer.postgis import Workspace
from mapviewer.text_tables import column_names
from mapviewer.tools import Param, Port, tools

VECTOR = Port("result", "vector")
LAYER_NAME = Param(
    "layer_name",
    "text",
    "",
    help='The first one if empty; "List layers in file" shows the names',
)
DELIMITERS = {
    "automatic": "",
    "comma": ",",
    "semicolon": ";",
    "tab": "\t",
    "vertical bar": "|",
}
DELIMITER = Param(
    "delimiter",
    "choice",
    "automatic",
    choices=tuple(DELIMITERS),
    help="Character between the values of a text file",
)
SKIP = Param(
    "skip_lines",
    "integer",
    0,
    minimum=0,
    maximum=10_000,
    help="Lines of a text file above the one with the column names",
)
_REPORTED_FIELDS = 30


def _named(source: Source, layer: str) -> str:
    """Return a name for a result: the layer, or the file if that says more."""
    stem = Path(source.label).stem
    # GDAL names a layer after the file, if the format has no names for layers.
    unnamed = ("", "layer", "layer1", "OGRGeoJSON", Path(source.path).stem)
    return stem if layer in unnamed else layer


def store(
    context: RunContext,
    raw: Vector,
    *,
    fields: str = "",
    shape: sql.Composable | None = None,
    where: sql.Composable | None = None,
    params: Mapping[str, Any] | None = None,
    drop_empty: bool = False,
) -> Vector:
    """Make a layer from a table as it was read from a file.

    Args:
        context: The run.
        raw: The table; it has the alias ``t`` in the query.
        fields: Names of the fields to keep, separated by commas; all if empty.
        shape: The geometry, if it is not the one of the table.
        where: Only these rows are kept.
        params: Values for the query.
        drop_empty: Leave out fields without any value.
    """
    rows = Rows(context, raw)
    names = rows.fields(fields)
    condition = where or sql.SQL("true")
    ws = Workspace.of(context)
    if drop_empty and names:
        with ws.connection() as conn:
            filled = conn.execute(
                sql.SQL("SELECT {} FROM {} AS t WHERE {}").format(
                    sql.SQL(", ").join(
                        sql.SQL("count({})").format(rows.ref(n)) for n in names
                    ),
                    rows.source,
                    condition,
                ),
                params or {},
            ).fetchone()
        names = [n for n, count in zip(names, filled or (), strict=True) if count]
    result = ws.create_vector(
        sql.SQL("SELECT t.fid, {} AS geom {} FROM {} AS t WHERE {}").format(
            shape or sql.SQL("t.geom"),
            sql.Composed(
                sql.SQL(", {} AS {}").format(rows.ref(n), identifier(n)) for n in names
            ),
            rows.source,
            condition,
        ),
        params,
        srid=raw.srid,
        name=raw.name,
        context=context,
        keep_empty=shape is None,
    )
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {} AS t").format(ws.relation(result))
        ).fetchone()
    context.log(f"{row[0] if row else 0} features were imported")
    return result


# --- vector files


@tools.tool(
    "import_vector_file",
    "Import vector file",
    inputs=[FILE],
    outputs=[VECTOR],
    params=[
        LAYER_NAME,
        CRS,
        Param("fields", "text", "", help=f"{FIELDS_HELP}; all if empty"),
        encoding_param("only for Shapefiles"),
    ],
)
def import_vector_file(
    context: RunContext,
    file: File,
    layer_name: str,
    crs: int | str | None,
    fields: str,
    encoding: str,
) -> Vector:
    """Save one layer of a file: any layer, and with the coordinate system you choose.

    Reads GeoPackage, GeoJSON, KML, KMZ, GML, GPX, DXF and FlatGeobuf, and zip archives
    with such files or a Shapefile. If a file has several layers, enter the name of the
    one you want; in an archive also as "folder/file.gpkg/layer".

    The coordinates stay as they are. Features without a geometry are kept.
    """
    ws = Workspace.of(context)
    options: list[str] = []
    if code := ENCODINGS[encoding][1]:
        options = ["-oo", f"ENCODING={code}"]
        if file.path.suffix.lower() not in (".shp", ".zip"):
            raise ToolError("The encoding can only be chosen for Shapefiles")
    sources = find_sources(ws, file, VECTOR_FILES)
    if options:
        sources = [s for s in sources if s.path.lower().endswith(".shp")]
    layer = find_layer(ws, context, sources, layer_name, options=options)
    raw = load_layer(
        ws,
        context,
        layer,
        name=_named(layer.source, layer.name),
        crs=crs,
        options=options,
    )
    return store(context, raw, fields=fields)


# --- tables


@tools.tool(
    "import_csv_with_coordinates",
    "Import CSV with coordinates",
    inputs=[FILE],
    outputs=[VECTOR],
    params=[
        Param(
            "x_field",
            "text",
            "",
            help="Column with easting or longitude; found by its name if empty",
        ),
        Param(
            "y_field",
            "text",
            "",
            help="Column with northing or latitude; found by its name if empty",
        ),
        Param("z_field", "text", "", help="Column with the height, if there is one"),
        Param(
            "wkt_field",
            "text",
            "",
            help="Column with shapes as text such as POINT(15.98 45.81), instead of X"
            " and Y",
        ),
        Param(
            "crs",
            "crs",
            4326,
            help="Coordinate system of the coordinates; EPSG:4326 is longitude and"
            " latitude",
        ),
        DELIMITER,
        encoding_param("for text files"),
        SKIP,
    ],
)
def import_csv_with_coordinates(
    context: RunContext,
    file: File,
    x_field: str,
    y_field: str,
    z_field: str,
    wkt_field: str,
    crs: int | str,
    delimiter: str,
    encoding: str,
    skip_lines: int,
) -> Vector:
    """Make a layer from a text file or spreadsheet with coordinates in its columns.

    There is one point for each row, or any shape if a column holds it as WKT text.
    Without column names, the tool looks for usual ones: x and y, lon and lat, longitude
    and latitude, easting and northing, or wkt. All columns become fields.

    Numbers may have a decimal comma. Rows without coordinates are left out; the log has
    their number. The first row must hold the column names.
    """
    return points_from_file(
        context,
        file,
        columns={"x": x_field, "y": y_field, "z": z_field, "wkt": wkt_field},
        crs=crs,
        delimiter=DELIMITERS[delimiter],
        encoding=encoding,
        skip=skip_lines,
    )


_USUAL_NAMES = {
    "x": ("x", "lon", "long", "lng", "longitude", "easting", "e", "xcoord"),
    "y": ("y", "lat", "latitude", "northing", "n", "ycoord"),
    "wkt": ("wkt", "geom", "geometry", "the_geom", "wkt_geom"),
}


def points_from_file(
    context: RunContext,
    file: File,
    *,
    columns: Mapping[str, str],
    crs: int | str,
    **options: Any,
) -> Vector:
    """Load a table and make features from its coordinates.

    Args:
        context: The run.
        file: Text file or spreadsheet.
        columns: Column names for ``x``, ``y``, ``z`` and ``wkt``; empty to search.
        crs: Coordinate system of the coordinates.
        options: For :func:`mapviewer.library._files.load_text_table`.
    """
    ws = Workspace.of(context)
    rows, header = load_text_table(ws, context, file, **options)
    given = {k: v.strip() for k, v in columns.items() if v.strip()}
    for name in given.values():
        if name not in header:
            raise ToolError(
                f'There is no column "{name}" in the file, but: {", ".join(header)}'
            )
    if "wkt" in given and len(given) > 1:
        raise ToolError("Choose either a WKT column, or columns with X and Y")
    if ("x" in given) != ("y" in given):
        raise ToolError("Choose both the X and the Y column")
    if "x" not in given and "wkt" not in given:
        usual = {name.strip().lower(): name for name in reversed(header)}
        for key, names in _USUAL_NAMES.items():
            if found := next((usual[n] for n in names if n in usual), None):
                given[key] = found
        if "x" in given and "y" in given:
            given.pop("wkt", None)
        elif "wkt" not in given:
            raise ToolError(
                "The columns with the coordinates were not found; choose them from:"
                f" {', '.join(header)}"
            )
        used = [given[k] for k in ("x", "y", "wkt") if k in given]
        context.log(f"Coordinates are read from: {', '.join(used)}")
    if "wkt" in given:
        result = geometry_from_wkt_column(
            rows, wkt_field=header[given["wkt"]], crs=crs, context=context
        )
    else:
        result = points_from_table(
            rows,
            x_field=header[given["x"]],
            y_field=header[given["y"]],
            z_field=header[given["z"]] if "z" in given else None,
            crs=crs,
            context=context,
        )
    return Vector(result.table, rows.name, srid=result.srid, geom_type=result.geom_type)


@tools.tool(
    "import_table",
    "Import table",
    inputs=[FILE],
    outputs=[Port("result", "table")],
    params=[
        Param(
            "sheet",
            "text",
            "",
            help="Name of the sheet or table; the first one if empty",
        ),
        DELIMITER,
        encoding_param("for text files and dBase"),
        SKIP,
        Param(
            "everything_as_text",
            "boolean",
            False,
            help="Keep every value as it is written, also numbers and dates",
        ),
    ],
)
def import_table(
    context: RunContext,
    file: File,
    sheet: str,
    delimiter: str,
    encoding: str,
    skip_lines: int,
    everything_as_text: bool,
) -> Table:
    """Save a table without geometry: any sheet, delimiter or encoding.

    Reads text files (CSV, TSV), Excel (XLSX), OpenDocument (ODS), dBase (DBF), and
    tables without geometry in a GeoPackage. The first row must hold the column names.

    A column becomes a number or date field if all its values fit. Codes with leading
    zeros, such as 00123, stay text.
    """
    ws = Workspace.of(context)
    if file.path.suffix.lower() == ".gpkg":
        layer = find_layer(
            ws, context, find_sources(ws, file, (".gpkg",)), sheet, geometry=False
        )
        with layer.source.errors():
            raw = ws.read_ogr(layer.source.path, layer.name, context)
        rows = Rows(context, raw)
        parts = [
            sql.SQL("{} AS {}").format(
                rows.text(n) if everything_as_text else rows.ref(n), identifier(n)
            )
            for n in rows.names
        ]
        return ws.create_table(
            sql.SQL("SELECT {} FROM {} AS t").format(
                sql.SQL(", ").join([sql.SQL("t.fid"), *parts]), rows.source
            ),
            name=layer.name,
        )
    table, _ = load_text_table(
        ws,
        context,
        file,
        sheet=sheet,
        encoding=encoding,
        delimiter=DELIMITERS[delimiter],
        skip=skip_lines,
        all_text=everything_as_text,
    )
    return table


# --- drawings, tracks and OpenStreetMap


@tools.tool(
    "import_dxf",
    "Import DXF",
    inputs=[FILE],
    outputs=[VECTOR],
    params=[
        Param(
            "crs",
            "crs",
            help="Coordinate system of the drawing; a DXF file does not say it",
        ),
        Param(
            "drawing_layers",
            "text",
            "",
            help="Names of CAD layers, separated by commas; all if empty",
        ),
        Param(
            "shapes",
            "choice",
            "all",
            choices=("all", "points", "lines", "polygons"),
            help="Which kind of geometry to keep",
        ),
        Param(
            "closed_lines",
            "choice",
            "keep",
            choices=("keep", "polygons"),
            help="Turn closed lines, such as parcels, into polygons",
        ),
        Param(
            "blocks",
            "choice",
            "shapes",
            choices=("shapes", "points"),
            help="Draw what is in the blocks, or only a point where each one is"
            " inserted",
        ),
        encoding_param("for texts in old drawings"),
    ],
)
def import_dxf(
    context: RunContext,
    file: File,
    crs: int | str,
    drawing_layers: str,
    shapes: str,
    closed_lines: str,
    blocks: str,
    encoding: str,
) -> Vector:
    """Save a CAD drawing as one layer.

    The name of the CAD layer, the line type and the text of labels become fields.
    Splines, circles and arcs become lines with many points. If the drawing holds
    several kinds of geometry, choose one of them, because many tools need that.

    With blocks as points, their names, scales and angles become fields too. DWG files
    cannot be read; save them as DXF first.
    """
    ws = Workspace.of(context)
    options = ["--config", "DXF_INLINE_BLOCKS", "NO" if blocks == "points" else "YES"]
    if code := ENCODINGS[encoding][1]:
        options += ["--config", "DXF_ENCODING", code]
    sources = find_sources(ws, file, (".dxf",))
    layer = find_layer(ws, context, sources, "entities", options=options)
    raw = load_layer(
        ws,
        context,
        layer,
        name=Path(layer.source.label).stem,
        crs=crs,
        options=options,
    )
    params: dict[str, Any] = {}
    where = [sql.SQL("t.geom IS NOT NULL")]
    names = field_names(drawing_layers)
    if names:
        _check_drawing_layers(ws, raw, names)
        params["names"] = [n.lower() for n in names]
        where.append(sql.SQL('lower(t."Layer") = ANY(%(names)s)'))
    shape = sql.SQL("t.geom")
    if closed_lines == "polygons":
        shape = sql.SQL(
            "CASE WHEN GeometryType(t.geom) = 'MULTILINESTRING'"
            " AND ST_NumGeometries(t.geom) = 1 AND ST_NPoints(t.geom) > 3"
            " AND ST_IsClosed(t.geom)"
            " THEN ST_Multi(ST_MakePolygon(ST_GeometryN(t.geom, 1))) ELSE t.geom END"
        )
    if shapes != "all":
        dimension = ("points", "lines", "polygons").index(shapes)
        where.append(
            sql.SQL("ST_Dimension({}) = {}").format(shape, sql.Literal(dimension))
        )
    return store(
        context,
        raw,
        shape=shape,
        where=sql.SQL(" AND ").join(where),
        params=params,
        drop_empty=True,
    )


def _check_drawing_layers(ws: Workspace, raw: Vector, names: Sequence[str]) -> None:
    with ws.connection() as conn:
        found = [
            row[0]
            for row in conn.execute(
                sql.SQL(
                    'SELECT DISTINCT "Layer" FROM {} WHERE "Layer" IS NOT NULL'
                    " ORDER BY 1"
                ).format(ws.relation(raw))
            )
        ]
    known = {name.lower() for name in found}
    if missing := [name for name in names if name.lower() not in known]:
        raise ToolError(
            f"The drawing has no layer {', '.join(missing)}, but:"
            f" {', '.join(found[:50])}"
        )


_GPX_LAYERS = {
    "tracks": "tracks",
    "routes": "routes",
    "waypoints": "waypoints",
    "track points": "track_points",
    "route points": "route_points",
}


@tools.tool(
    "import_gpx",
    "Import GPX",
    inputs=[FILE],
    outputs=[VECTOR],
    params=[
        Param(
            "content",
            "choice",
            "tracks",
            choices=tuple(_GPX_LAYERS),
            help="Tracks are recorded, routes are planned. Track points have the time"
            " and height as fields",
        ),
        Param("heights", "boolean", True, help="Store heights in the geometry too"),
    ],
)
def import_gpx(context: RunContext, file: File, content: str, heights: bool) -> Vector:
    """Save the tracks, routes or waypoints of a GPS device.

    Choose what to take from the file; run the tool again for the rest. Fields without
    any value are left out, and parts of tracks with only one point as well. The
    coordinate system is EPSG:4326.
    """
    ws = Workspace.of(context)
    options = ["--config", "GPX_ELE_AS_25D", "YES" if heights else "NO"]
    [source, *_] = find_sources(ws, file, (".gpx",))
    layers = read_layers(ws, context, source, count=True)
    counts = {layer.name: layer.count or 0 for layer in layers}
    wanted = _GPX_LAYERS[content]
    if not counts.get(wanted):
        found = [
            f"{counts[layer]} {name}"
            for name, layer in _GPX_LAYERS.items()
            if counts.get(layer)
        ]
        raise ToolError(
            f"There are no {content} in the file, but {', '.join(found)}"
            if found
            else "The file is empty"
        )
    layer = next(x for x in layers if x.name == wanted)
    raw = load_layer(
        ws,
        context,
        layer,
        name=f"{Path(source.label).stem} {content}",
        options=options,
    )
    shape = None
    if content in ("tracks", "routes"):
        shape = sql.SQL(
            "(SELECT ST_Collect(d.geom ORDER BY d.path) FROM ST_Dump(t.geom) AS d"
            " WHERE ST_NPoints(d.geom) > 1)"
        )
    return store(context, raw, shape=shape, drop_empty=True)


_OSM_LAYERS = {
    "points": "points",
    "lines": "lines",
    "areas": "multipolygons",
    "route relations": "multilinestrings",
    "other relations": "other_relations",
}


@tools.tool(
    "import_openstreetmap_file",
    "Import OpenStreetMap file",
    inputs=[FILE],
    outputs=[VECTOR],
    params=[
        Param(
            "content",
            "choice",
            "points",
            choices=tuple(_OSM_LAYERS),
            help="Areas are closed ways and multipolygons, such as buildings and lakes",
        ),
        Param(
            "only_with",
            "text",
            "",
            help="Keep features with one of these tags, separated by semicolons:"
            " highway; amenity=school. All if empty",
        ),
        Param(
            "more_tags",
            "text",
            "",
            help="Tags that get a field of their own, separated by commas, such as"
            " addr:street, lanes",
        ),
    ],
)
def import_openstreetmap_file(
    context: RunContext, file: File, content: str, only_with: str, more_tags: str
) -> Vector:
    """Save points, lines or areas from OpenStreetMap (.osm or .osm.pbf).

    Points are only those with tags of their own. The most common tags become fields;
    all others are in other_tags as JSON, unless you ask for a field. Fields without any
    value are left out. The coordinate system is EPSG:4326.

    Use an extract of the area you need: the file of a country takes long and may be
    larger than uploads are allowed to be.
    """
    ws = Workspace.of(context)
    [source] = find_sources(ws, file, (".osm", ".pbf"), zipped=False)
    options = ["-oo", "TAGS_FORMAT=JSON"]
    if source.path.lower().endswith(".osm"):
        # Files from editors are not sorted by id, which the fast index needs.
        options += ["-oo", "USE_CUSTOM_INDEXING=NO"]
    layer = find_layer(ws, context, [source], _OSM_LAYERS[content], options=options)
    stem = Path(source.label).stem.removesuffix(".osm")
    raw = load_layer(ws, context, layer, name=f"{stem} {content}", options=options)

    rows = Rows(context, raw)
    params: dict[str, Any] = {}

    def tag(key: str) -> sql.Composable:
        if key in rows.names and key != "other_tags":
            return rows.ref(key)
        name = f"tag{len(params)}"
        params[name] = key
        return sql.SQL("(t.other_tags::jsonb ->> {})").format(sql.Placeholder(name))

    conditions = []
    for item in split_items(only_with):
        key, equals, value = (part.strip() for part in item.partition("="))
        if not key or (equals and not value):
            raise ToolError(f'only_with: "{item}" is not a tag such as amenity=school')
        condition = sql.SQL("{} IS NOT NULL").format(tag(key))
        if value:
            name = f"value{len(params)}"
            params[name] = value
            condition = sql.SQL("{} = {}").format(tag(key), sql.Placeholder(name))
        conditions.append(condition)
    extra = {key: tag(key) for key in field_names(more_tags) if key not in rows.names}
    parts = [
        sql.SQL("{} AS {}").format(
            # As text, so that it can be edited.
            rows.text(n) if n == "other_tags" else rows.ref(n),
            identifier(n),
        )
        for n in rows.names
    ]
    names = column_names([*rows.names, *extra])[len(rows.names) :]
    parts += [
        sql.SQL("{} AS {}").format(value, identifier(name))
        for name, value in zip(names, extra.values(), strict=True)
    ]
    chosen = ws.create_table(
        sql.SQL("SELECT {} FROM {} AS t WHERE {}").format(
            sql.SQL(", ").join([sql.SQL("t.fid"), sql.SQL("t.geom"), *parts]),
            rows.source,
            sql.SQL(" OR ").join(conditions) if conditions else sql.SQL("true"),
        ),
        params,
    )
    return store(
        context,
        Vector(chosen.table, raw.name, srid=raw.srid),
        drop_empty=True,
    )


# --- rasters


@tools.tool(
    "import_raster_file",
    "Import raster file",
    inputs=[FILE],
    outputs=[Port("result", "raster")],
    params=[
        CRS,
        Param(
            "empty_value",
            "number",
            None,
            help="Value of cells without data, if the file does not say it",
        ),
        Param(
            "bands",
            "text",
            "",
            help="Numbers of the bands to keep, such as 4, 3, 2; all if empty",
        ),
    ],
)
def import_raster_file(
    context: RunContext,
    file: File,
    crs: int | str | None,
    empty_value: float | None,
    bands: str,
) -> Raster:
    """Save a raster, also without a coordinate system or with bands in another order.

    Reads GeoTIFF, JPEG 2000, Erdas Imagine, Esri ASCII grids, SRTM heights (HGT), and
    PNG and JPEG pictures. A picture needs a world file (such as .jgw or .pgw) with its
    position: put both into a zip archive.

    The cells stay as they are.
    """
    ws = Workspace.of(context)
    [source, *others] = find_sources(ws, file, RASTER_FILES)
    if others:
        context.log(
            f"The archive holds several rasters; {source.label} is taken", "warning"
        )
    _check_files(ws, context, source)
    with rasterio.open(source.path, driver=input_driver(source.path)) as src:
        if src.crs is None and crs is None:
            raise ToolError(
                "The file does not say which coordinate system it has; choose it"
            )
        if src.transform.is_identity and not src.gcps[0]:
            raise ToolError(
                "The file does not say where the raster is; add its world file and put"
                " both into a zip archive"
            )
        count = src.count
    options = []
    for number in split_bands(bands, count):
        options += ["-b", str(number)]
    if crs is not None:
        system = read_crs(crs)
        options += ["-a_srs", crs_name(system) if system.to_epsg() else system.to_wkt()]
    if empty_value is not None:
        options += ["-a_nodata", repr(empty_value)]
    path = ws.new_file(".tif")
    with source.errors():
        ws.run_program(
            [
                *("gdal_translate", "-q", *input_options(source.path)),
                *("-of", "GTiff", "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES"),
                *("-co", "BIGTIFF=IF_SAFER", *options, source.path, str(path)),
            ],
            context,
        )
    return Raster(path, Path(source.label).stem)


def _check_files(ws: Workspace, context: RunContext, source: Source) -> None:
    """Refuse a raster that keeps its cells in a file elsewhere on the server."""
    command = ["gdalinfo", "-json", "-nomd", "-norat", "-noct"]
    with source.errors():
        text = ws.run_program(
            [*command, *input_options(source.path), source.path], context
        )
    folder = os.path.normpath(source.path.rpartition("/")[0])
    for name in json.loads(text).get("files", []):
        if not Path(os.path.normpath(name)).is_relative_to(folder):
            raise ToolError("The raster refers to other files, which is not allowed")


def split_bands(text: str, count: int) -> list[int]:
    """Read a list of band numbers.

    Raises:
        ToolError: If there is no such band.
    """
    numbers = []
    for part in text.replace(";", ",").split(","):
        if not part.strip():
            continue
        if not part.strip().isdecimal() or not 1 <= int(part) <= count:
            raise ToolError(
                f'bands: "{part.strip()}" is not a number from 1 to {count}'
            )
        numbers.append(int(part))
    return numbers


# --- contents


@tools.tool(
    "list_layers_in_file",
    "List layers in file",
    inputs=[FILE],
    outputs=[Port("result", "report")],
)
def list_layers_in_file(context: RunContext, file: File) -> Report:
    """Show what is in a file before you import it.

    For each layer you get its name, kind of geometry, number of features, coordinate
    system and fields. It also works for zip archives, spreadsheets and rasters.
    Nothing is saved.
    """
    ws = Workspace.of(context)
    vector = (*VECTOR_FILES, ".osm", ".pbf", ".xlsx", ".ods", ".dbf")
    sources = find_sources(ws, file, (*vector, *RASTER_FILES))
    shapefiles = {s.path[:-4] for s in sources if s.path.lower().endswith(".shp")}
    layers: list[list[Any]] = []
    rasters: list[list[Any]] = []
    for number, source in enumerate(sources):
        context.progress(number / len(sources))
        suffix = Path(source.path).suffix.lower()
        if suffix == ".dbf" and source.path[:-4] in shapefiles:
            continue
        if suffix in RASTER_FILES:
            rasters.append(_describe_raster(source))
            continue
        try:
            found = read_layers(ws, context, source, count=suffix != ".pbf")
        except ToolError as exc:
            if len(sources) == 1:
                raise
            context.log(str(exc), "warning")
            continue
        for layer in found:
            names = ", ".join(layer.fields[:_REPORTED_FIELDS])
            if len(layer.fields) > _REPORTED_FIELDS:
                names += f" and {len(layer.fields) - _REPORTED_FIELDS} more"
            layers.append(
                [
                    source.label,
                    layer.name,
                    layer.geometry or "none (table)",
                    layer.count,
                    layer.crs or ("not given" if layer.geometry else ""),
                    names,
                ]
            )
    tables = []
    if layers:
        columns = ["File", "Layer", "Geometry", "Features", "Coordinate system"]
        tables.append(ReportTable("Layers", [*columns, "Fields"], layers))
    if rasters:
        columns = ["File", "Width", "Height", "Bands", "Type", "Coordinate system"]
        tables.append(ReportTable("Rasters", columns, rasters))
    if not tables:
        raise ToolError("There are no layers in the file")
    return Report(
        values={"Layers": len(layers) + len(rasters)},
        tables=tables,
    )


def _describe_raster(source: Source) -> list[Any]:
    with rasterio.open(source.path, driver=input_driver(source.path)) as src:
        crs = crs_name(src.crs) if src.crs else "not given"
        types = ", ".join(sorted(set(src.dtypes)))
        return [source.label, src.width, src.height, src.count, types, crs]
