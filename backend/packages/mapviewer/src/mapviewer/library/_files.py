"""Reading uploaded files: what is in them, and how to get a layer out."""

from __future__ import annotations

import contextlib
import dataclasses
import json
from collections.abc import Generator, Iterator, Sequence
from pathlib import Path
from typing import Any

from mapviewer.context import RunContext
from mapviewer.data import File, Table, Vector
from mapviewer.errors import CancelledError, ProgramError, ToolError
from mapviewer.files import (
    ZIP_DATASETS,
    check_zip,
    input_options,
    zip_datasets,
    zip_source,
)
from mapviewer.library._shapes import srid_of
from mapviewer.postgis import Workspace
from mapviewer.text_tables import MAX_COLUMNS, inspect_csv, to_csv
from mapviewer.tools import Param, Port

FILE = Port("file", "file", help="Uploaded file to read")

VECTOR_FILES = (*ZIP_DATASETS, ".kmz")
RASTER_FILES = (".tif", ".tiff", ".geotiff", ".img", ".jp2", ".asc", ".hgt")
RASTER_FILES += (".png", ".jpg", ".jpeg")
SHEET_FILES = (".xlsx", ".ods", ".dbf")
TABLE_FILES = (".csv", ".txt", ".tsv", *SHEET_FILES)
_ARCHIVES = (".kmz", ".xlsx", ".ods")
"""Formats that are zip archives themselves."""

_MOST_NAMES = 20
"""Names listed in an error message."""

AUTOMATIC = "automatic"
# Names of the encodings for Python and for GDAL.
ENCODINGS = {
    AUTOMATIC: ("", ""),
    "UTF-8": ("utf-8-sig", "UTF-8"),
    "Windows-1250": ("cp1250", "CP1250"),
    "Windows-1252": ("cp1252", "CP1252"),
    "ISO-8859-2": ("iso8859-2", "ISO-8859-2"),
}
CRS = Param(
    "crs",
    "crs",
    None,
    help="Only if the file does not say it, or says a wrong one. Coordinates are not"
    " changed",
)


def encoding_param(what: str) -> Param:
    """Return the setting for the encoding of letters."""
    return Param(
        "encoding",
        "choice",
        AUTOMATIC,
        choices=tuple(ENCODINGS),
        help=f"Change it if letters such as č and ž are wrong; {what}",
    )


@dataclasses.dataclass(slots=True, frozen=True)
class Source:
    """A data set that GDAL can open.

    Attributes:
        path: Its name for GDAL.
        label: Its name for the user.
        shown: What to write instead of ``path`` in messages.
    """

    path: str
    label: str
    shown: tuple[tuple[str, str], ...] = ()

    @contextlib.contextmanager
    def errors(self) -> Generator[None]:
        """Leave the folders of the server out of error messages."""
        try:
            yield
        except CancelledError:
            raise
        except ToolError as exc:
            text = str(exc)
            for path, name in ((self.path, self.label), *self.shown):
                text = text.replace(path, name)
            if isinstance(exc, ProgramError):
                text = (
                    f"{self.label} cannot be read; it may be damaged, or another kind"
                    " of file than its name says"
                )
            raise ToolError(text) from exc


@dataclasses.dataclass(slots=True, frozen=True)
class LayerInfo:
    """A layer in a file.

    Attributes:
        source: The data set it is in.
        name: Its name there.
        geometry: Type of its geometries; empty for a plain table.
        count: Number of features, if it is known.
        crs: Name of the coordinate system; empty if the file does not say it.
        fields: Names of the fields.
    """

    source: Source
    name: str
    geometry: str
    count: int | None
    crs: str
    fields: tuple[str, ...]


def local_path(file: File, extensions: Sequence[str]) -> Path:
    """Return the full path of a file, if it is one of the wanted types.

    Raises:
        ToolError: If it is not, or does not exist.
    """
    path = file.path.resolve()
    if path.suffix.lower() not in extensions:
        raise ToolError(
            f"This tool cannot read {path.name}; it reads files with the endings"
            f" {', '.join(extensions)}"
        )
    if not path.is_file():
        raise ToolError(f"{path.name} does not exist")
    return path


def find_sources(
    ws: Workspace, file: File, extensions: Sequence[str], *, zipped: bool = True
) -> list[Source]:
    """Return the data sets in a file: itself, or those in a zip archive.

    Args:
        ws: Knows the limits of archives.
        file: The file.
        extensions: Types to look for, the best first.
        zipped: Whether an archive is accepted.
    """
    path = local_path(file, (*extensions, ".zip") if zipped else extensions)
    suffix = path.suffix.lower()
    if suffix != ".zip":
        if suffix in _ARCHIVES:
            check_zip(path, ws.limits)
        return [Source(str(path), file.name or path.name)]
    # An archive in an archive would get around the limits.
    wanted = [e for e in extensions if e not in _ARCHIVES]
    found = zip_datasets(path, ws.limits, wanted)
    if not found:
        raise ToolError(f"There is no file in the archive with {', '.join(wanted)}")
    shown = ((str(path), path.name),)
    return [Source(zip_source(path, member), member, shown) for member in found]


def read_layers(
    ws: Workspace,
    context: RunContext,
    source: Source,
    *,
    options: Sequence[str] = (),
    count: bool = False,
) -> list[LayerInfo]:
    """List the layers in a vector file or spreadsheet.

    Args:
        ws: Runs the program.
        context: Gets its warnings.
        source: The file.
        options: More options for ``ogrinfo``.
        count: Count the features, which can take long.
    """
    command = ["ogrinfo", "-json", "-so", "-nomd", *input_options(source.path)]
    if not count:
        command.append("-nocount")
    with source.errors():
        text = ws.run_program([*command, *options, source.path], context)
    layers = []
    for layer in json.loads(text).get("layers", []):
        geometry = (layer.get("geometryFields") or [{}])[0]
        number = layer.get("featureCount")
        layers.append(
            LayerInfo(
                source,
                layer["name"],
                geometry.get("type") or "",
                number if number is not None and number >= 0 else None,
                _crs_name(geometry.get("coordinateSystem")),
                tuple(f["name"] for f in layer.get("fields", [])),
            )
        )
    return layers


def _crs_name(system: Any) -> str:
    """Return ``EPSG:3765 - HTRS96 / Croatia TM`` or the like."""
    data = (system or {}).get("projjson") or {}
    id_, name = data.get("id") or {}, data.get("name") or ""
    code = f"{id_['authority']}:{id_['code']}" if id_.get("code") else ""
    if system and not (code or name):
        return "without a name"
    return " - ".join(filter(None, (code, name)))


def _all_layers(
    ws: Workspace,
    context: RunContext,
    sources: Sequence[Source],
    wanted: str,
    options: Sequence[str],
) -> Iterator[LayerInfo]:
    # A layer often has the name of its file, so those files are opened first.
    first = [s for s in sources if wanted and wanted.startswith(Path(s.label).stem)]
    for source in (*first, *(s for s in sources if s not in first)):
        yield from read_layers(ws, context, source, options=options)


def find_layer(
    ws: Workspace,
    context: RunContext,
    sources: Sequence[Source],
    wanted: str,
    *,
    options: Sequence[str] = (),
    geometry: bool = True,
) -> LayerInfo:
    """Find a layer by its name.

    Args:
        ws: Runs the program.
        context: Gets its warnings.
        sources: Files to look in.
        wanted: Name, also with its file in front: ``folder/a.gpkg/roads``. The
            first layer is taken if it is empty.
        options: More options for ``ogrinfo``.
        geometry: Look for layers with geometries, and not for plain tables.

    Raises:
        ToolError: If there is none.
    """
    wanted = wanted.strip()
    others = []
    for layer in _all_layers(ws, context, sources, wanted, options):
        names = (layer.name, f"{layer.source.label}/{layer.name}")
        if bool(layer.geometry) == geometry:
            if not wanted or wanted in names:
                return layer
            others.append(names[1] if len(sources) > 1 else names[0])
        elif wanted and wanted in names:
            raise ToolError(
                f'"{layer.name}" is a table without geometry; use "Import table"'
                if geometry
                else f'"{layer.name}" has geometries; use "Import vector file"'
            )
    kind = "layer" if geometry else "table"
    if not others:
        raise ToolError(f"The file contains no {kind}")
    more = f" and {len(others) - _MOST_NAMES} more" if len(others) > _MOST_NAMES else ""
    raise ToolError(
        f'There is no {kind} "{wanted}" in the file, but:'
        f" {', '.join(others[:_MOST_NAMES])}{more}"
    )


def load_layer(
    ws: Workspace,
    context: RunContext,
    layer: LayerInfo,
    *,
    name: str,
    crs: int | str | None = None,
    options: Sequence[str] = (),
) -> Vector:
    """Copy a layer to the database; see :meth:`Workspace.read_ogr`."""
    srid = None if crs is None else srid_of(ws, crs)
    if len({name.encode()[:63] for name in layer.fields}) < len(layer.fields):
        raise ToolError(
            "Two fields have the same name, or the same first 63 characters; rename one"
        )
    context.log(f"Reading {layer.name}")
    with layer.source.errors():
        raw = ws.read_ogr(
            layer.source.path,
            layer.name,
            context,
            name=name,
            srid=srid,
            options=options,
        )
    if not isinstance(raw, Vector):
        raise ToolError(f'"{layer.name}" has no geometry')
    if srid is None:
        context.log(f"Coordinate system: EPSG:{raw.srid}")
    return raw


def load_text_table(
    ws: Workspace,
    context: RunContext,
    file: File,
    *,
    sheet: str = "",
    encoding: str = AUTOMATIC,
    delimiter: str = "",
    skip: int = 0,
    all_text: bool = False,
) -> tuple[Table, dict[str, str]]:
    """Copy a CSV file or a sheet of a spreadsheet to the database.

    Args:
        ws: Where the table goes.
        context: Log of the run.
        file: The file.
        sheet: Name of the sheet; the first one if empty.
        encoding: One of :data:`ENCODINGS`.
        delimiter: Character between the values; found out if empty.
        skip: Lines to leave out at the start of a text file.
        all_text: Do not look for numbers and dates.

    Returns:
        The table, and its fields by the names that they have in the file.
    """
    path = local_path(file, TABLE_FILES)
    suffix = path.suffix.lower()
    source = Source(str(path), file.name or path.name)
    text_columns: set[int] | range = set()
    with source.errors():
        if suffix in SHEET_FILES:
            if skip:
                raise ToolError("Lines can only be skipped in text files")
            if suffix in _ARCHIVES:
                check_zip(path, ws.limits)
            code = ENCODINGS[encoding][1]
            env = {"SHAPE_ENCODING": code} if code else {}
            path, text_columns = to_csv(
                path,
                ws.directory,
                lambda command: ws.run_program(command, context, env=env),
                sheet.strip(),
            )
            encoding, delimiter = "UTF-8", ","
        elif sheet.strip():
            raise ToolError("A text file has no sheets")
        layout = inspect_csv(
            path,
            range(MAX_COLUMNS) if all_text else text_columns,
            encoding=ENCODINGS[encoding][0],
            delimiter=delimiter,
            skip=skip,
            check=context.check_cancelled,
        )
    table = ws.create_text_table(layout, context, name=Path(source.label).stem)
    return table, dict(zip(layout.header, layout.names, strict=True))
