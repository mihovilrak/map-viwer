"""Files from users: how to open them safely. Needs only the standard library.

Files are not trusted. GDAL looks at the content of a file, not at its name, and some
formats can refer to other files or to web addresses. So a file is only opened
with the drivers of its extension, and GDAL gets no way to the network.
"""

from __future__ import annotations

import dataclasses
import zipfile
from collections.abc import Collection
from pathlib import Path, PurePosixPath

from mapviewer.errors import ToolError

GDAL_ENV = {
    "GDAL_HTTP_PROXY": "http://127.0.0.1:1",
    "GDAL_HTTPS_PROXY": "http://127.0.0.1:1",
    "no_proxy": "",
    "NO_PROXY": "",
}
"""Environment of GDAL programs. A proxy that does not exist keeps them off the network.

A GeoJSON file can name an address for its coordinate system, and a GML file one for
its schema. GDAL would load them, also from servers that only this one can reach.
"""

_DRIVERS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        (".geojson", ".json"), ("GeoJSON", "GeoJSONSeq", "ESRIJSON", "TopoJSON")
    ),
    ".shp": ("ESRI Shapefile",),
    ".dbf": ("ESRI Shapefile",),
    ".gpkg": ("GPKG",),
    ".kml": ("LIBKML", "KML"),
    ".kmz": ("LIBKML",),
    ".gml": ("GML",),
    ".gpx": ("GPX",),
    ".dxf": ("DXF",),
    ".fgb": ("FlatGeobuf",),
    ".osm": ("OSM",),
    ".pbf": ("OSM",),
    ".xlsx": ("XLSX",),
    ".ods": ("ODS",),
    **dict.fromkeys((".tif", ".tiff", ".geotiff"), ("GTiff",)),
    ".img": ("HFA",),
    ".jp2": ("JP2OpenJPEG",),
    ".asc": ("AAIGrid",),
    ".png": ("PNG",),
    **dict.fromkeys((".jpg", ".jpeg"), ("JPEG",)),
    ".hgt": ("SRTMHGT",),
}
"""GDAL drivers by file extension."""

MODEL_SUFFIX = ".mvmodel"
"""Extension of model files, which the machine learning tools make and read."""

POINT_CLOUD_SUFFIXES = (".las", ".laz")
"""Extensions of point clouds; tools write the compressed kind."""

ZIP_DATASETS = (".shp", ".gpkg", ".fgb", ".geojson", ".json", ".kml", ".gml")
ZIP_DATASETS += (".gpx", ".dxf")
"""Vector files that are looked for in a zip archive, the best first."""


class FileError(ToolError, ValueError):
    """A file cannot be used."""


@dataclasses.dataclass(slots=True, frozen=True)
class FileLimits:
    """How large files from users may be.

    Attributes:
        zip_members: Files in a zip archive.
        zip_bytes: Size of all files in an archive together, uncompressed.
    """

    zip_members: int = 1000
    zip_bytes: int = 2 * 1024**3


def input_driver(path: str) -> str | None:
    """Return the main GDAL driver of a file type, ``None`` if it is not known.

    Example:
        >>> input_driver("/data/dem.TIF")
        'GTiff'
    """
    drivers = _DRIVERS.get(Path(path).suffix.lower())
    return drivers[0] if drivers else None


def input_options(path: str) -> list[str]:
    """Return options that open an uploaded file only as what it claims to be.

    GDAL looks at the content of a file, not at its name. Without this, a
    "GeoJSON" file could be a virtual dataset that reads other files of the
    server or addresses in its network.

    Example:
        >>> input_options("/data/dem.tif")
        ['-if', 'GTiff']
    """
    drivers = _DRIVERS.get(Path(path).suffix.lower(), ())
    return [part for driver in drivers for part in ("-if", driver)]


def layer_argument(name: str) -> str:
    """Check the name of a layer in a file before it goes to a GDAL program.

    Raises:
        FileError: If the program would take it for an option.
    """
    if name.startswith("-"):
        raise FileError(
            f'The layer "{name}" cannot be read, because its name starts with a dash'
        )
    return name


def check_zip(path: Path, limits: FileLimits) -> list[zipfile.ZipInfo]:
    """List the files in a zip archive that is not a zip bomb.

    Args:
        path: The archive.
        limits: What it may hold.

    Returns:
        The files, without folders.

    Raises:
        FileError: If the archive is invalid or too large.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            infos = [i for i in archive.infolist() if not i.is_dir()]
    except (zipfile.BadZipFile, NotImplementedError) as exc:
        raise FileError("Uploaded file is not a valid zip archive") from exc
    if len(infos) > limits.zip_members:
        raise FileError(f"Zip archive has more than {limits.zip_members} files")
    if sum(i.file_size for i in infos) > limits.zip_bytes:
        raise FileError("Zip archive is too large when uncompressed")
    return infos


def zip_datasets(
    path: Path, limits: FileLimits, extensions: Collection[str] = ZIP_DATASETS
) -> list[str]:
    """Find the data sets in a zip archive.

    Nothing is extracted: GDAL reads them in place, see :func:`zip_source`. Hidden
    files are left out, and those whose path leads out of the archive.

    Args:
        path: The archive.
        limits: What it may hold.
        extensions: What to look for, the best first.

    Returns:
        Names in the archive, by extension and then the shortest first.

    Raises:
        FileError: If the archive is invalid or too large.
    """
    names = [i.filename for i in check_zip(path, limits) if _is_visible(i.filename)]
    names.sort(key=len)
    return [n for ext in extensions for n in names if n.lower().endswith(ext)]


def zip_source(path: Path, member: str) -> str:
    """Return the name under which GDAL reads a file in an archive."""
    return f"/vsizip/{path}/{member}"


def _is_visible(name: str) -> bool:
    if name.startswith("/") or "\\" in name or not name.isprintable():
        return False
    parts = PurePosixPath(name).parts
    return not any(p.startswith(".") or p == "__MACOSX" for p in parts)
