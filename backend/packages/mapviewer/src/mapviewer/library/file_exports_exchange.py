"""Import, export and web: layers as files for other programs and databases."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from pathlib import Path

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import File, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._exports import (
    file_stem,
    ogr_options,
    prepare,
    save_zip,
)
from mapviewer.library._fields import Rows
from mapviewer.library._shapes import LAYER
from mapviewer.library.file_exports import CRS, FIELDS, RESULT, ROWS, _folder, _target
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools


def _ready(
    context: RunContext,
    data: Table,
    fields: str,
    crs: int | str | None,
    *,
    names: dict[str, str] | None = None,
    lists: bool = False,
    also_text: Collection[str] = (),
) -> Table:
    """Return a table with the chosen fields, in the chosen system.

    Args:
        context: The run.
        data: Input of the tool.
        fields: What the user typed.
        crs: The same.
        names: New names of fields.
        lists: The format has lists and JSON; they become text otherwise.
        also_text: Kinds of other fields that become text.
    """
    rows = Rows(context, data)
    chosen = rows.fields(fields)
    kinds = {*also_text, *(() if lists else ("other",))}
    return prepare(
        context,
        data,
        fields=chosen,
        srid=_target(rows.ws, data, crs),
        names=names,
        as_text=[n for n in chosen if rows.column(n).kind in kinds],
    )


def _write(
    context: RunContext, data: Table, suffix: str, options: Sequence[str]
) -> Path:
    """Write a table to a file with its name."""
    ws = Workspace.of(context)
    dest = _folder(ws) / f"{file_stem(data.name)}{suffix}"
    ws.write_ogr(data, dest, [*options, "-nln", dest.stem], context)
    return dest


@tools.tool(
    "export_to_gml",
    "Export to GML",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        FIELDS,
        CRS,
        Param(
            "version",
            "choice",
            "3.2",
            choices=("3.2", "3.1", "2.1"),
            help="Of the standard; older programs may need an old one",
        ),
    ],
)
def export_to_gml(
    context: RunContext,
    layer: Vector,
    fields: str,
    crs: int | str | None,
    version: str,
) -> File:
    """Save a layer as GML, the format that many offices demand for data exchange.

    The zip archive has the data (.gml) and its description (.xsd), which tells other
    programs the types of the fields. Spaces and signs in the names of fields become _,
    because XML does not allow them. For the forms of INSPIRE or a national standard,
    the file still has to be converted.
    """
    data = _ready(context, layer, fields, crs)
    form = {"3.2": "GML3.2", "3.1": "GML3", "2.1": "GML2"}[version]
    main = _write(context, data, ".gml", ["-f", "GML", "-dsco", f"FORMAT={form}"])
    dest = _folder(Workspace.of(context)) / f"{main.stem}.zip"
    save_zip(sorted(main.parent.iterdir()), dest)
    return File(dest, dest.name)


@tools.tool(
    "export_to_flatgeobuf",
    "Export to FlatGeobuf",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[FIELDS, CRS],
)
def export_to_flatgeobuf(
    context: RunContext, layer: Vector, fields: str, crs: int | str | None
) -> File:
    """Save a layer as FlatGeobuf, a small and fast format for large layers.

    The file has an index, so that programs, also web maps, can read only the part that
    they show; but not if there are features without a geometry. The ids of the features
    are not stored, and dates get the time midnight.
    """
    ws = Workspace.of(context)
    data = _ready(context, layer, fields, crs)
    dest = _write(context, data, ".fgb", ogr_options(ws, "fgb", data))
    return File(dest, dest.name)


_ENCODINGS = {"UTF-8": "UTF-8", "Windows-1250": "CP1250"}


def mapinfo_names(names: Sequence[str]) -> dict[str, str]:
    """Return names of at most 31 letters, digits and ``_`` that start with a letter."""
    result: dict[str, str] = {}
    used: set[str] = set()
    for name in names:
        base = re.sub(r"[^0-9A-Za-z_\u00c0-\u017f]+", "_", name).strip("_") or "field"
        if base[0].isdigit():
            base = f"_{base}"
        base = base[:31]
        short, number = base, 1
        while short.casefold() in used:
            number += 1
            short = f"{base[: 30 - len(str(number))]}_{number}"
        used.add(short.casefold())
        result[name] = short
    return result


@tools.tool(
    "export_to_mapinfo",
    "Export to MapInfo",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "format",
            "choice",
            "TAB",
            choices=("TAB", "MIF"),
            help="TAB is the format that MapInfo works with; MIF is a text format that"
            " other programs read more often",
        ),
        FIELDS,
        CRS,
        Param(
            "encoding",
            "choice",
            "UTF-8",
            choices=tuple(_ENCODINGS),
            help="Of the texts; versions before MapInfo 15 only read Windows-1250",
        ),
    ],
)
def export_to_mapinfo(
    context: RunContext,
    layer: Vector,
    format: str,
    fields: str,
    crs: int | str | None,
    encoding: str,
) -> File:
    """Save a layer for MapInfo, as TAB or MIF files in a zip archive.

    Names of fields can have 31 letters, digits and _; the log lists the new names.
    Texts are cut after 254 bytes. In a TAB file, coordinates are rounded to a grid that
    fits the extent of the layer, with steps of less than a thousandth of a millimetre
    for a town.
    """
    ws = Workspace.of(context)
    names = mapinfo_names(Rows(context, layer).fields(fields))
    for old, new in names.items():
        if old != new:
            context.log(f'The field "{old}" is saved as "{new}"')
    data = _ready(context, layer, fields, crs, names=names)
    options = ["-f", "MapInfo File", "-dsco", f"FORMAT={format}"]
    options += ["-lco", f"ENCODING={_ENCODINGS[encoding]}"]
    options += ["-lco", "STRICT_FIELDS_NAME_LAUNDERING=NO"]
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e), n FROM"
                " (SELECT ST_Extent(geom) AS e,"
                " count(*) FILTER (WHERE ST_IsEmpty(geom)) AS n FROM {} AS t) AS s"
            ).format(ws.relation(data))
        ).fetchone()
    if row and row[4]:
        # The format knows features without a shape, but no empty shapes.
        attributes, _ = ws.attributes(data, "t")
        data = ws.create_vector(
            sql.SQL(
                "SELECT t.fid, CASE WHEN NOT ST_IsEmpty(geom) THEN geom END AS geom {}"
                " FROM {} AS t"
            ).format(attributes, ws.relation(data)),
            srid=data.srid if isinstance(data, Vector) else 0,
            name=data.name,
            keep_empty=True,
        )
    if row and row[0] is not None:
        west, south, east, north, _ = row
        margin = max(east - west, north - south, 1.0) / 100
        bounds = (west - margin, south - margin, east + margin, north + margin)
        options += ["-lco", f"BOUNDS={','.join(repr(float(v)) for v in bounds)}"]
    main = _write(context, data, f".{format.lower()}", options)
    dest = _folder(ws) / f"{main.stem}.zip"
    save_zip(sorted(main.parent.iterdir()), dest)
    return File(dest, dest.name)


@tools.tool(
    "export_to_spatialite",
    "Export to SpatiaLite",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[FIELDS, CRS],
)
def export_to_spatialite(
    context: RunContext, layer: Vector, fields: str, crs: int | str | None
) -> File:
    """Save a layer as a SpatiaLite database, a file for calculations with SQL.

    The file can be opened in QGIS, or in a program for SQLite with the extension
    SpatiaLite. If you only want to pass a layer on, GeoPackage is the better known
    format.
    """
    data = _ready(context, layer, fields, crs)
    try:
        dest = _write(
            context,
            data,
            ".sqlite",
            [
                *("-f", "SQLite", "-dsco", "SPATIALITE=YES", "-preserve_fid"),
                *("-lco", "FID=fid", "-lco", "GEOMETRY_NAME=geom"),
                *("-lco", "LAUNDER=NO"),
            ],
        )
    except ToolError as exc:
        if "spatialite" in str(exc).lower():
            raise ToolError(
                "This server cannot write files of the type SpatiaLite; choose"
                " GeoPackage"
            ) from exc
        raise
    return File(dest, dest.name)


@tools.tool(
    "export_to_sql",
    "Export to SQL",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        FIELDS,
        CRS,
        Param(
            "table_name",
            "text",
            "",
            help="Name of the new table; made from the layer if empty",
        ),
        Param(
            "replace_table",
            "boolean",
            False,
            help="Delete a table with this name first, if there is one",
        ),
    ],
)
def export_to_sql(
    context: RunContext,
    rows: Table,
    fields: str,
    crs: int | str | None,
    table_name: str,
    replace_table: bool,
) -> File:
    """Save a table or layer as SQL statements for another PostgreSQL database.

    The file makes a table with all rows and ids. Run it with
    psql -d database -f file.sql. A layer needs the extension PostGIS there, and the
    coordinate system has to be known.

    Without a name, the table is called like the layer, in small letters and without
    spaces.
    """
    ws = Workspace.of(context)
    name = table_name.strip()
    if not name:
        name = (
            re.sub(r"[\W_]+", "_", file_stem(rows.name).lower()).strip("_") or "layer"
        )
        name = name.encode()[:63].decode(errors="ignore")
    if len(name.encode()) > 63 or not name.isprintable():
        raise ToolError("table_name: use at most 63 bytes, without line breaks")
    data = _ready(context, rows, fields, crs, lists=True)
    options = [
        *("-f", "PGDUMP", "-nln", name, "-preserve_fid"),
        *("--config", "PG_USE_COPY", "NO"),
    ]
    for key, value in {
        "LAUNDER": "NO",
        "EXTRACT_SCHEMA_FROM_LAYER_NAME": "NO",
        "CREATE_SCHEMA": "NO",
        "GEOMETRY_NAME": "geom",
        "FID": "fid",
        "DROP_TABLE": "IF_EXISTS" if replace_table else "NO",
    }.items():
        options += ["-lco", f"{key}={value}"]
    dest = _folder(ws) / f"{file_stem(name)}.sql"
    ws.write_ogr(data, dest, options, context)
    return File(dest, dest.name)
