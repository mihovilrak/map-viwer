"""Import, export and web: pictures and cells from map services.

As in ``web_imports``, all requests go through :class:`mapviewer.web.WebClient`. GDAL
only sees the pictures that were saved, with the driver of their type.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import re
import urllib.parse
import warnings
import xml.etree.ElementTree as ET  # with the checks of _parse_xml
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
from pyproj.exceptions import CRSError
from rasterio import Affine
from rasterio.enums import ColorInterp
from rasterio.errors import RasterioError

from mapviewer.context import RunContext
from mapviewer.data import File, Raster
from mapviewer.errors import ToolError
from mapviewer.library._exports import file_stem
from mapviewer.library._raster import Grid, Layout, read_crs, write_array
from mapviewer.library.file_imports import import_raster_file
from mapviewer.library.web_imports import (
    _choose,
    _client,
    _folder,
    _parse_xml,
    _raise_exception,
)
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port, tools
from mapviewer.web import WebClient, WebError, parse_url, with_query, without_query

RASTER = Port("result", "raster")
_DOCUMENT_BYTES = 32 * 1024**2
_PICTURE_BYTES = 64 * 1024**2
_MOST_PIXELS = 25_000_000
_PART = 2000
"""Most pixels on each side of a picture that a service is asked for."""
_MOST_TILES = 600
_WORLD = 20037508.342789244

URL = Param(
    "url",
    "text",
    help="Address of the service, with https:// at the start",
)
EXTENT = Param(
    "extent",
    "extent",
    None,
    help="West, south, east and north in EPSG:3857, the system of the map; everything"
    " that the service has if empty",
)
WIDTH = Param(
    "width",
    "integer",
    2000,
    minimum=1,
    maximum=10_000,
    help="Of the picture, in pixels; it can have 25 million of them altogether",
)


# --- shared


def _direct(element: ET.Element, name: str) -> str:
    return (element.findtext(f"{{*}}{name}") or "").strip()


def _system(name: str) -> pyproj.CRS | None:
    """Return the system in names such as EPSG:3765, CRS:84 or a URN; or nothing."""
    name = name.strip()
    if name.upper().endswith(("CRS84", "CRS:84")):
        return pyproj.CRS.from_authority("OGC", "CRS84")
    found = re.search(r"EPSG.*?(\d+)$", name, re.IGNORECASE)
    if found is None:
        return None
    code = {"900913": "3857", "102100": "3857"}.get(found[1], found[1])
    try:
        return pyproj.CRS.from_epsg(int(code))
    except CRSError:
        return None


def _north_first(system: pyproj.CRS) -> bool:
    """Whether the standards give north or latitude before east or longitude."""
    return bool(system.axis_info) and system.axis_info[0].direction == "north"


def _transform_box(
    box: Sequence[float], source: pyproj.CRS, target: pyproj.CRS
) -> tuple[float, float, float, float]:
    transformer = pyproj.Transformer.from_crs(source, target, always_xy=True)
    found = transformer.transform_bounds(*box, densify_pts=21)
    if not all(map(math.isfinite, found)) or found[0] >= found[2]:
        raise ToolError("The area cannot be shown in the system of the service")
    west, south, east, north = found
    return west, south, east, north


_WEB = pyproj.CRS.from_epsg(WEB_SRID)
_DEGREES = pyproj.CRS.from_authority("OGC", "CRS84")


def _wanted_box(
    extent: Sequence[float] | None,
    offered: Sequence[float] | None,
    system: pyproj.CRS,
) -> tuple[float, float, float, float]:
    """Return the area to load, in the system of the service.

    Args:
        extent: What the user chose, in EPSG:3857.
        offered: What the service has, in degrees; ``None`` if it does not say.
        system: Coordinate system of the result.
    """
    if extent is not None:
        if extent[0] == extent[2] or extent[1] == extent[3]:
            raise ToolError("The extent has no area")
        return _transform_box(extent, _WEB, system)
    if offered is None:
        raise ToolError("The service does not say which area it has; enter an extent")
    west, south, east, north = offered
    if not system.is_geographic:
        # The poles are infinitely far away on the map.
        south, north = max(south, -85.05), min(north, 85.05)
    return _transform_box((west, south, east, north), _DEGREES, system)


def _overlap(
    context: RunContext,
    box: Sequence[float],
    offered: Sequence[float] | None,
    system: pyproj.CRS,
) -> None:
    """Warn if a chosen area is outside of what the service has."""
    if offered is None:
        return
    west, south, east, north = _transform_box(box, system, _DEGREES)
    a, b, c, d = offered
    if west > c or east < a or south > d or north < b:
        context.log("The extent is outside of the area of the layer", "warning")


def _read_picture(path: Path, size: tuple[int, int]) -> np.ndarray:
    """Return a downloaded picture as red, green, blue and opacity.

    Args:
        path: The file.
        size: Its expected width and height.

    Raises:
        WebError: If it is not a picture of this size.
    """
    with path.open("rb") as file:
        start = file.read(12)
    driver = next(
        (
            name
            for mark, name in (
                (b"\x89PNG", "PNG"),
                (b"\xff\xd8", "JPEG"),
                (b"II*\0", "GTiff"),
                (b"MM\0*", "GTiff"),
            )
            if start.startswith(mark)
        ),
        None,
    )
    if driver is None:
        raise WebError("The service did not answer with a PNG, JPEG or TIFF picture")
    try:
        with (
            warnings.catch_warnings(action="ignore"),  # it has no position
            rasterio.open(path, driver=driver) as source,
        ):
            if (source.width, source.height) != size:
                raise WebError(
                    f"The service sent a picture of {source.width} x {source.height}"
                    f" pixels instead of {size[0]} x {size[1]}"
                )
            if any(kind != "uint8" for kind in source.dtypes):
                raise WebError("The service sent values that are not colours")
            cells = source.read()
            kinds = source.colorinterp
            table = source.colormap(1) if kinds[0] == ColorInterp.palette else None
            mask = source.dataset_mask()
    except RasterioError:
        raise WebError("The service sent a damaged picture") from None
    if table is not None:
        colours = np.zeros((256, 4), "uint8")
        for value, colour in table.items():
            colours[value] = colour
        return np.moveaxis(colours[cells[0]], -1, 0)
    if len(cells) >= 3:
        opacity = cells[3] if len(cells) > 3 else mask
        return np.concatenate([cells[:3], opacity[None]])
    opacity = cells[1] if len(cells) == 2 else mask
    return np.concatenate([cells[:1]] * 3 + [opacity[None]])


def _load_picture(
    client: WebClient, folder: Path, address: str, size: tuple[int, int]
) -> np.ndarray:
    """Load a picture; an error message of the service is passed on."""
    path = folder / "picture"
    with path.open("wb") as file:
        client.save(address, file, accept="image/*", limit=_PICTURE_BYTES)
    if path.stat().st_size < 1024**2:
        start = path.read_bytes().lstrip()
        if start.startswith(b"<"):
            _raise_exception(_parse_xml(start))
    return _read_picture(path, size)


def _store_picture(
    context: RunContext,
    image: np.ndarray,
    system: pyproj.CRS,
    transform: Affine,
    name: str,
) -> Raster:
    """Store red, green, blue and opacity as a raster."""
    code = system.to_epsg()
    if system.to_authority() == ("OGC", "CRS84"):
        code = 4326
    grid = Grid(
        read_crs(code or system.to_wkt()), transform, image.shape[2], image.shape[1]
    )
    opacity = image[3]
    clear = bool((opacity < 255).any())
    return write_array(
        Workspace.of(context),
        context,
        grid,
        Layout("uint8", None, alpha=clear, descriptions=("red", "green", "blue")),
        (image[:3], np.broadcast_to(opacity >= 128, image[:3].shape)),
        file_stem(name),
    )


# --- WMS

_WMS_PARAMETERS = dict.fromkeys(
    (
        *("service", "request", "version", "layers", "styles", "crs", "srs", "bbox"),
        *("width", "height", "format", "transparent", "bgcolor", "exceptions"),
        *("layer", "query_layers", "sld", "time", "elevation"),
    ),
    "",
)


@dataclasses.dataclass(slots=True, frozen=True)
class MapLayer:
    """A layer of a WMS.

    Attributes:
        title: Its title.
        systems: Names of its coordinate systems.
        box: Its area in degrees: west, south, east and north.
        styles: Titles of its styles by name.
    """

    title: str
    systems: tuple[str, ...]
    box: tuple[float, float, float, float] | None
    styles: dict[str, str]


@dataclasses.dataclass(slots=True, frozen=True)
class MapService:
    """What a WMS offers.

    Attributes:
        version: Version of the standard.
        layers: Its layers by name.
        formats: Types of pictures.
        largest: Most pixels on each side of a picture.
    """

    version: str
    layers: dict[str, MapLayer]
    formats: tuple[str, ...]
    largest: int

    @classmethod
    def parse(cls, data: bytes) -> MapService:
        """Read the capabilities document of a service.

        Raises:
            WebError: If it is not one.
        """
        # Version 1.1 names its grammar at the start of the document.
        root = _parse_xml(
            re.sub(
                rb"<!DOCTYPE[^\[>]*(\[\s*(<!ELEMENT[^>]*>\s*)*\])?\s*>",
                b"",
                data,
                count=1,
            )
        )
        _raise_exception(root)
        if root.tag.rpartition("}")[2] not in (
            "WMS_Capabilities",
            "WMT_MS_Capabilities",
        ):
            raise WebError("There is no WMS at this address")
        version = root.get("version", "1.3.0")
        layers: dict[str, MapLayer] = {}

        def visit(
            element: ET.Element,
            systems: tuple[str, ...],
            box: Any,
            styles: dict[str, str],
        ) -> None:
            own = [
                e.text or ""
                for tag in ("CRS", "SRS")
                for e in element.iterfind(f"{{*}}{tag}")
            ]
            names = [part for text in own for part in text.split()]
            systems = tuple(dict.fromkeys((*systems, *names)))
            box = _map_box(element) or box
            styles = styles | {
                _direct(s, "Name"): _direct(s, "Title")
                for s in element.iterfind("{*}Style")
            }
            name = _direct(element, "Name")
            if name:
                layers[name] = MapLayer(_direct(element, "Title"), systems, box, styles)
            for child in element.iterfind("{*}Layer"):
                visit(child, systems, box, styles)

        for top in root.iterfind("{*}Capability/{*}Layer"):
            visit(top, (), None, {})
        formats = tuple(
            (e.text or "").strip()
            for e in root.iterfind("{*}Capability/{*}Request/{*}GetMap/{*}Format")
        )
        sides = [
            _direct(e, tag)
            for e in root.iterfind("{*}Service")
            for tag in ("MaxWidth", "MaxHeight")
        ]
        limits = [int(v) for v in sides if v.isdecimal() and int(v) > 0]
        return cls(version, layers, formats, min([_PART, *limits]))


def _map_box(element: ET.Element) -> tuple[float, float, float, float] | None:
    """Return the area of a layer in degrees, in the form of either version."""
    texts: list[str] = []
    if (box := element.find("{*}EX_GeographicBoundingBox")) is not None:
        names = ("westBoundLongitude", "southBoundLatitude", "eastBoundLongitude")
        texts = [_direct(box, n) for n in (*names, "northBoundLatitude")]
    elif (box := element.find("{*}LatLonBoundingBox")) is not None:
        texts = [box.get(n, "") for n in ("minx", "miny", "maxx", "maxy")]
    return _numbers(texts)


def _numbers(texts: Sequence[str]) -> tuple[float, float, float, float] | None:
    """Return a box in degrees, or nothing if it makes no sense."""
    try:
        west, south, east, north = (float(t) for t in texts)
    except ValueError:
        return None
    west, east = max(west, -180.0), min(east, 180.0)
    south, north = max(south, -90.0), min(north, 90.0)
    return (west, south, east, north) if west < east and south < north else None


@tools.tool(
    "import_from_wms",
    "Import from WMS",
    outputs=[RASTER],
    params=[
        URL,
        Param(
            "layer_name",
            "text",
            "",
            help="Name of the layer; if it is missing, the message lists all. Several"
            " names, separated by commas, are drawn on top of each other",
        ),
        EXTENT,
        WIDTH,
        Param(
            "crs",
            "crs",
            WEB_SRID,
            help="Coordinate system of the picture; the service has to offer it",
        ),
        Param(
            "style",
            "text",
            "",
            help="Name of a style of the service; the usual if empty",
        ),
    ],
)
def import_from_wms(
    context: RunContext,
    url: str,
    layer_name: str,
    extent: tuple[float, ...] | None,
    width: int,
    crs: int | str,
    style: str,
) -> Raster:
    """Save a picture of a map service (WMS 1.1 or 1.3) as a raster.

    The result has the colours of the map and not the values behind them. For values use
    "Import from WCS", and for features "Import from WFS". Large pictures are loaded in
    parts; labels can then appear twice at their edges.

    Look at the terms of the service before you save much. Only public addresses work,
    without a password in them.
    """
    parse_url(url)
    base = with_query(url, **_WMS_PARAMETERS)
    client = _client(context)
    context.log(f"Loading {without_query(base)}")
    _, data = client.read(
        with_query(base, SERVICE="WMS", REQUEST="GetCapabilities", VERSION="1.3.0"),
        limit=_DOCUMENT_BYTES,
    )
    service = MapService.parse(data)
    titles = {name: layer.title for name, layer in service.layers.items()}
    wanted = [n for n in layer_name.split(",") if n.strip()]
    if layer_name.strip() in titles or not wanted:
        wanted = [layer_name]
    names = [_choose("layer", name, titles) for name in wanted]
    first = service.layers[names[0]]
    if style.strip() and style.strip() not in first.styles:
        raise ToolError(
            f'There is no style "{style.strip()}"; choose one of:'
            f" {', '.join(filter(None, first.styles)) or 'none'}"
        )
    system, code = _offered_system(first, crs)
    box = _wanted_box(extent, first.box, system)
    if extent is not None:
        _overlap(context, box, first.box, system)
    size = (box[2] - box[0]) / width
    height = max(1, round((box[3] - box[1]) / size))
    if width * height > _MOST_PIXELS:
        raise ToolError(
            f"The picture would have {width} x {height} pixels; choose a smaller width"
        )
    format_ = next(
        (f for f in ("image/png", "image/png8", "image/jpeg") if f in service.formats),
        "image/png",
    )
    new = service.version.startswith("1.3")
    query: dict[str, str | int] = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0" if new else "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": ",".join(names),
        "CRS" if new else "SRS": code,
        "FORMAT": format_,
        "TRANSPARENT": "FALSE" if format_ == "image/jpeg" else "TRUE",
    }
    styles = ",".join([style.strip(), *[""] * (len(names) - 1)])
    swapped = new and _north_first(system)
    image = np.zeros((4, height, width), "uint8")
    side = service.largest
    parts = [
        (top, left) for top in range(0, height, side) for left in range(0, width, side)
    ]
    folder = _folder(context)
    vertical = (box[3] - box[1]) / height
    for number, (top, left) in enumerate(parts):
        context.progress(0.9 * number / len(parts))
        rows, columns = min(side, height - top), min(side, width - left)
        sides = [
            box[0] + left * size,
            box[3] - (top + rows) * vertical,
            box[0] + (left + columns) * size,
            box[3] - top * vertical,
        ]
        if swapped:
            sides = [sides[1], sides[0], sides[3], sides[2]]
        address = with_query(base, **query, WIDTH=columns, HEIGHT=rows)
        # The styles are needed too if they are empty, and commas have to stay.
        address += f"&STYLES={urllib.parse.quote(styles, safe=',')}"
        address += "&BBOX=" + ",".join(f"{v:.9f}" for v in sides)
        image[:, top : top + rows, left : left + columns] = _load_picture(
            client, folder, address, (columns, rows)
        )
    if not image[3].any():
        context.log("The picture is empty", "warning")
    transform = Affine(size, 0, box[0], 0, -vertical, box[3])
    return _store_picture(context, image, system, transform, first.title or names[0])


def _offered_system(layer: MapLayer, crs: int | str) -> tuple[pyproj.CRS, str]:
    """Return the chosen system, and its name at the service."""
    text = str(crs).strip()
    wanted = _system(text if not text.isdecimal() else f"EPSG:{text}")
    if wanted is None:
        raise ToolError(f"Enter the EPSG code of a system; {text[:60]} is not one")
    for name in layer.systems:
        if _system(name) == wanted:
            return wanted, name
    listed = ", ".join(layer.systems[:20]) or "none"
    raise ToolError(f"The service does not offer {text}; choose one of: {listed}")


# --- WMTS and other tiles


@dataclasses.dataclass(slots=True, frozen=True)
class Matrix:
    """A zoom level.

    Attributes:
        name: Its name at the service.
        size: Units of a pixel.
        west: Left side of the first tile.
        north: Upper side of the first tile.
        tile: Width and height of a tile in pixels.
        count: Number of columns and rows.
    """

    name: str
    size: float
    west: float
    north: float
    tile: tuple[int, int]
    count: tuple[int, int]


@dataclasses.dataclass(slots=True, frozen=True)
class TileLayer:
    """A layer of a service with tiles.

    Attributes:
        title: Its title.
        box: Its area in degrees.
        sets: Names of the sets of zoom levels.
        formats: Types of pictures.
        style: Name of the usual style.
        template: Address of a tile with names in curly brackets; can be empty.
    """

    title: str
    box: tuple[float, float, float, float] | None
    sets: tuple[str, ...]
    formats: tuple[str, ...]
    style: str
    template: str


@dataclasses.dataclass(slots=True, frozen=True)
class TileService:
    """What a WMTS offers: layers, and zoom levels with their systems."""

    layers: dict[str, TileLayer]
    sets: dict[str, tuple[pyproj.CRS, tuple[Matrix, ...]]]

    @classmethod
    def parse(cls, data: bytes) -> TileService:
        """Read the capabilities document of a service.

        Raises:
            WebError: If it is not one.
        """
        root = _parse_xml(data)
        _raise_exception(root)
        contents = root.find("{*}Contents")
        if root.tag.rpartition("}")[2] != "Capabilities" or contents is None:
            raise WebError("There is no WMTS at this address")
        sets = {}
        for element in contents.iterfind("{*}TileMatrixSet"):
            system = _system(_direct(element, "SupportedCRS"))
            levels = _matrices(element, system) if system is not None else ()
            if system is not None and levels:
                sets[_direct(element, "Identifier")] = (system, levels)
        layers = {}
        for element in contents.iterfind("{*}Layer"):
            corners = [
                part
                for tag in ("LowerCorner", "UpperCorner")
                for part in (
                    element.findtext(f"{{*}}WGS84BoundingBox/{{*}}{tag}") or ""
                ).split()
            ]
            styles = sorted(
                element.iterfind("{*}Style"), key=lambda s: s.get("isDefault") != "true"
            )
            templates = [
                e.get("template", "")
                for e in element.iterfind("{*}ResourceURL")
                if e.get("resourceType") == "tile"
            ]
            layers[_direct(element, "Identifier")] = TileLayer(
                _direct(element, "Title"),
                _numbers(corners),
                tuple(
                    name
                    for link in element.iterfind("{*}TileMatrixSetLink")
                    if (name := _direct(link, "TileMatrixSet")) in sets
                ),
                tuple((e.text or "").strip() for e in element.iterfind("{*}Format")),
                _direct(styles[0], "Identifier") if styles else "",
                templates[0] if templates else "",
            )
        return cls(layers, sets)


def _matrices(element: ET.Element, system: pyproj.CRS) -> tuple[Matrix, ...]:
    """Return the zoom levels of a set, the largest pixels first."""
    unit = float(system.axis_info[0].unit_conversion_factor)
    metres = unit * 6378137 if system.is_geographic else unit
    # Old names such as EPSG:4326 always have x first; URNs follow the definition.
    name = _direct(element, "SupportedCRS")
    swapped = name.lower().startswith("urn:") and _north_first(system)
    found = []
    for level in element.iterfind("{*}TileMatrix"):
        try:
            corner = [float(v) for v in _direct(level, "TopLeftCorner").split()]
            west, north = corner[::-1] if swapped else corner
            size = float(_direct(level, "ScaleDenominator")) * 0.00028 / metres
            tile = (int(_direct(level, "TileWidth")), int(_direct(level, "TileHeight")))
            count = (
                int(_direct(level, "MatrixWidth")),
                int(_direct(level, "MatrixHeight")),
            )
        except ValueError:
            continue
        good = math.isfinite(west) and math.isfinite(north) and 0 < size < 1e9
        if good and all(0 < v <= 4096 for v in tile) and all(v > 0 for v in count):
            matrix = Matrix(
                _direct(level, "Identifier"), size, west, north, tile, count
            )
            found.append(matrix)
    return tuple(sorted(found, key=lambda m: -m.size))


def _web_levels() -> tuple[Matrix, ...]:
    """Return the zoom levels of ordinary web maps."""
    return tuple(
        Matrix(
            str(z), 2 * _WORLD / 256 / 2**z, -_WORLD, _WORLD, (256, 256), (2**z, 2**z)
        )
        for z in range(23)
    )


@tools.tool(
    "import_from_wmts",
    "Import from WMTS",
    outputs=[RASTER],
    params=[
        Param(
            "url",
            "text",
            help="Address of a WMTS service, or of tiles with {z}, {x} and {y} in it,"
            " such as https://example.com/{z}/{x}/{y}.png",
        ),
        Param(
            "layer_name",
            "text",
            "",
            help="Name of the layer; if it is missing, the message lists all. Not used"
            " for an address with {z}",
        ),
        Param(
            "extent",
            "extent",
            None,
            help="West, south, east and north in EPSG:3857, the system of the map; the"
            " area of the layer if empty",
        ),
        Param(
            "width",
            "integer",
            2000,
            minimum=1,
            maximum=10_000,
            help="Wanted width in pixels. The next zoom level with at least as many is"
            " used, so the picture can be up to about twice as wide",
        ),
    ],
)
def import_from_wmts(
    context: RunContext,
    url: str,
    layer_name: str,
    extent: tuple[float, ...] | None,
    width: int,
) -> Raster:
    """Save a part of a map with tiles as a raster.

    The tiles are put together and cut to the extent; their pixels are not changed. If
    the service has several systems, that of the map (EPSG:3857) is used. Up to 600
    tiles are loaded. Tiles that the service does not have stay empty.

    Many services forbid to save larger areas, among them that of OpenStreetMap: look at
    their terms first. Only public addresses work, without a password in them.
    """
    client = _client(context)
    if "{z}" in url.lower():
        layer = TileLayer("tiles", (-180.0, -85.05, 180.0, 85.05), (), (), "", url)
        system, levels, set_ = _WEB, _web_levels(), ""
        if not all(f"{{{name}}}" in url.lower() for name in ("x", "y")):
            raise ToolError("The address also needs {x} and {y}")
        parse_url(_filled(url, dict.fromkeys(("z", "x", "y"), "0")))
        name = "tiles"
        base = url
    else:
        parse_url(url)
        base = with_query(url, service="", request="", version="", layer="")
        context.log(f"Loading {without_query(base)}")
        address = base
        if not re.search(r"\.xml$", urllib.parse.urlsplit(url).path, re.IGNORECASE):
            address = with_query(base, SERVICE="WMTS", REQUEST="GetCapabilities")
        _, data = client.read(address, limit=_DOCUMENT_BYTES)
        service = TileService.parse(data)
        titles = {name: layer.title for name, layer in service.layers.items()}
        name = _choose("layer", layer_name, titles)
        layer = service.layers[name]
        if not layer.sets:
            raise ToolError("The layer has no zoom levels that can be used")
        set_ = min(layer.sets, key=lambda n: service.sets[n][0] != _WEB)
        system, levels = service.sets[set_]
    box = _wanted_box(extent, layer.box, system)
    if extent is not None:
        _overlap(context, box, layer.box, system)
    fine = [m for m in levels if (box[2] - box[0]) / m.size >= width - 1e-6]
    level = fine[0] if fine else levels[-1]
    left, right = _pixels(box[0] - level.west, box[2] - level.west, level, 0)
    top, bottom = _pixels(level.north - box[3], level.north - box[1], level, 1)
    if left >= right or top >= bottom:
        raise ToolError("The extent is outside of the tiles")
    tile_width, tile_height = level.tile
    columns = range(left // tile_width, (right - 1) // tile_width + 1)
    rows = range(top // tile_height, (bottom - 1) // tile_height + 1)
    count = len(columns) * len(rows)
    if count > _MOST_TILES or (right - left) * (bottom - top) > _MOST_PIXELS:
        raise ToolError(
            f"This needs {count} tiles; choose a smaller width or extent (at most"
            f" {_MOST_TILES} tiles)"
        )
    context.log(f"Zoom level {level.name}: {count} tiles")
    format_ = next(
        (f for f in ("image/png", "image/jpeg") if f in layer.formats),
        layer.formats[0] if layer.formats else "image/png",
    )
    address_of = functools.partial(
        _tile_address, base, layer, name, set_, level.name, format_
    )
    image = _mosaic(
        context, client, address_of, level, columns, rows, (left, top, right, bottom)
    )
    transform = Affine(
        *(level.size, 0, level.west + left * level.size),
        *(0, -level.size, level.north - top * level.size),
    )
    return _store_picture(context, image, system, transform, layer.title or name)


def _pixels(low: float, high: float, level: Matrix, axis: int) -> tuple[int, int]:
    """Return the first pixel and the one after the last that a range touches."""
    most = level.count[axis] * level.tile[axis]
    first = math.floor(low / level.size + 1e-6)
    last = math.ceil(high / level.size - 1e-6)
    return min(max(first, 0), most), min(max(last, 0), most)


def _filled(template: str, values: Mapping[str, str]) -> str:
    """Fill the names in curly brackets; upper and lower case are the same."""
    known = {key.lower(): value for key, value in values.items()}
    return re.sub(
        r"\{([^{}]+)\}",
        lambda found: urllib.parse.quote(known.get(found[1].lower(), ""), safe=":"),
        template,
    )


def _tile_address(
    base: str,
    layer: TileLayer,
    name: str,
    set_: str,
    level: str,
    format_: str,
    column: int,
    row: int,
) -> str:
    """Return the address of a tile."""
    if layer.template:
        values = {
            **{"z": level, "x": str(column), "y": str(row), "s": "a"},
            **{"TileMatrix": level, "TileCol": str(column), "TileRow": str(row)},
            **{"TileMatrixSet": set_, "Style": layer.style, "Layer": name},
        }
        return urllib.parse.urljoin(base, _filled(layer.template, values))
    return with_query(
        base,
        SERVICE="WMTS",
        REQUEST="GetTile",
        VERSION="1.0.0",
        LAYER=name,
        STYLE=layer.style or "default",
        FORMAT=format_,
        TILEMATRIXSET=set_,
        TILEMATRIX=level,
        TILEROW=row,
        TILECOL=column,
    )


def _mosaic(
    context: RunContext,
    client: WebClient,
    address_of: Callable[[int, int], str],
    level: Matrix,
    columns: range,
    rows: range,
    area: tuple[int, int, int, int],
) -> np.ndarray:
    """Load tiles and put them together.

    Args:
        context: The run.
        client: Loads them.
        address_of: Returns the address of a column and row.
        level: The zoom level.
        columns: Columns to load.
        rows: Rows to load.
        area: Pixels of the result: first column and row, and those after the last.
    """
    left, top, right, bottom = area
    width, height = level.tile
    image = np.zeros((4, bottom - top, right - left), "uint8")
    folder = _folder(context)
    missing = 0
    problem: WebError | None = None
    for number, row in enumerate(rows):
        context.progress(0.9 * number / len(rows))
        for column in columns:
            try:
                tile = _load_picture(
                    client, folder, address_of(column, row), level.tile
                )
            except WebError as exc:
                if not re.search(r"error (204|400|404)$", str(exc)):
                    raise
                problem = exc
                missing += 1
                continue
            x, y = column * width - left, row * height - top
            a, b = max(0, -x), max(0, -y)
            part = tile[:, b : bottom - top - y, a : right - left - x]
            y, x = y + b, x + a
            image[:, y : y + part.shape[1], x : x + part.shape[2]] = part
    if problem is not None:
        if missing == len(rows) * len(columns):
            raise problem
        context.log(f"The service does not have {missing} of the tiles", "warning")
    return image


# --- WCS

_WCS_PARAMETERS = dict.fromkeys(
    (
        *("service", "request", "version", "acceptversions", "coverage", "format"),
        *("coverageid", "identifier", "subset", "crs", "bbox", "width", "height"),
        *("scalesize", "scalefactor", "sections", "response_crs"),
    ),
    "",
)


@tools.tool(
    "import_from_wcs",
    "Import from WCS",
    outputs=[RASTER],
    params=[
        URL,
        Param(
            "coverage",
            "text",
            "",
            help="Name of the raster; if it is missing, the message lists all",
        ),
        EXTENT,
        Param(
            "width",
            "integer",
            None,
            minimum=1,
            maximum=20_000,
            help="Of the result, in cells; the original cells if empty. Services of"
            " version 1.0 always need it",
        ),
    ],
)
def import_from_wcs(
    context: RunContext,
    url: str,
    coverage: str,
    extent: tuple[float, ...] | None,
    width: int | None,
) -> Raster:
    """Save values such as heights from a service (WCS 1.0 or 2.0) as a raster.

    Unlike a picture of a WMS, the cells have the real values. They come in the system
    that the service uses for this raster, and as GeoTIFF. Large rasters need an extent:
    at most 512 MB are loaded.

    Only public addresses work, without a password in them.
    """
    parse_url(url)
    base = with_query(url, **_WCS_PARAMETERS)
    client = _client(context)
    context.log(f"Loading {without_query(base)}")
    _, data = client.read(
        with_query(
            base,
            SERVICE="WCS",
            REQUEST="GetCapabilities",
            ACCEPTVERSIONS="2.0.1,2.0.0,1.0.0",
        ),
        limit=_DOCUMENT_BYTES,
    )
    root = _parse_xml(data)
    _raise_exception(root)
    kind = root.tag.rpartition("}")[2]
    version = root.get("version", "")
    if kind == "Capabilities" and version.startswith("2."):
        names = {
            _direct(e, "CoverageId"): _direct(e, "Title")
            for e in root.iterfind("{*}Contents/{*}CoverageSummary")
        }
        name = _choose("coverage", coverage, names)
        address = _new_coverage(context, client, base, version, name, extent, width)
    elif kind == "WCS_Capabilities":
        names = {
            _direct(e, "name"): _direct(e, "label")
            for e in root.iterfind(".//{*}CoverageOfferingBrief")
        }
        name = _choose("coverage", coverage, names)
        address = _old_coverage(context, client, base, name, extent, width)
    elif kind == "Capabilities":
        raise ToolError(f"The service only has version {version or '1.1'} of WCS")
    else:
        raise WebError("There is no WCS at this address")
    path = _folder(context) / f"{file_stem(name)}.tif"
    with path.open("wb") as file:
        client.save(address, file, accept="image/tiff")
    with path.open("rb") as file:
        start = file.read(4)
    if start.lstrip()[:1] == b"<" and path.stat().st_size < _DOCUMENT_BYTES:
        _raise_exception(_parse_xml(path.read_bytes()))
    if start not in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"):
        raise WebError("The service did not answer with a GeoTIFF")
    context.progress(0.8)
    return import_raster_file(File(path, path.name), context=context)


def _new_coverage(
    context: RunContext,
    client: WebClient,
    base: str,
    version: str,
    name: str,
    extent: Sequence[float] | None,
    width: int | None,
) -> str:
    """Return the address of the cells at a service of version 2.0."""
    base = with_query(base, SERVICE="WCS", VERSION=version, COVERAGEID=name)
    _, data = client.read(
        with_query(base, REQUEST="DescribeCoverage"), limit=_DOCUMENT_BYTES
    )
    root = _parse_xml(data)
    _raise_exception(root)
    envelope = root.find(".//{*}boundedBy/{*}Envelope")
    system = _system(envelope.get("srsName", "")) if envelope is not None else None
    if envelope is None or system is None:
        raise ToolError("The service does not say which coordinate system it uses")
    labels = envelope.get("axisLabels", "").split()
    try:
        low = [float(v) for v in _direct(envelope, "lowerCorner").split()]
        high = [float(v) for v in _direct(envelope, "upperCorner").split()]
    except ValueError:
        low, high = [], []
    if not len(labels) == len(low) == len(high) == 2:
        raise ToolError(
            "Only rasters with two axes can be loaded, without time or depth"
        )
    swapped = _north_first(system)
    x, y = (1, 0) if swapped else (0, 1)
    whole = (low[x], low[y], high[x], high[y])
    box = whole
    address = with_query(base, REQUEST="GetCoverage", FORMAT="image/tiff")
    if extent is not None:
        chosen = _wanted_box(extent, None, system)
        box = (
            *(max(a, b) for a, b in zip(chosen[:2], whole[:2], strict=True)),
            *(min(a, b) for a, b in zip(chosen[2:], whole[2:], strict=True)),
        )
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ToolError("The extent is outside of the raster")
        for label, first, last in (
            (labels[x], box[0], box[2]),
            (labels[y], box[1], box[3]),
        ):
            value = urllib.parse.quote(f"{label}({first:.10g},{last:.10g})", safe="(),")
            address += f"&SUBSET={value}"
    if width is not None:
        height = max(1, round(width * (box[3] - box[1]) / (box[2] - box[0])))
        _check_cells(width, height)
        value = urllib.parse.quote(
            f"{labels[x]}({width}),{labels[y]}({height})", safe="(),"
        )
        address += f"&SCALESIZE={value}"
    return address


def _check_cells(width: int, height: int) -> None:
    if width * height > 100_000_000:
        raise ToolError(
            f"The raster would have {width} x {height} cells; choose a smaller width"
        )


def _old_coverage(
    context: RunContext,
    client: WebClient,
    base: str,
    name: str,
    extent: Sequence[float] | None,
    width: int | None,
) -> str:
    """Return the address of the cells at a service of version 1.0."""
    base = with_query(base, SERVICE="WCS", VERSION="1.0.0", COVERAGE=name)
    _, data = client.read(
        with_query(base, REQUEST="DescribeCoverage"), limit=_DOCUMENT_BYTES
    )
    root = _parse_xml(data)
    _raise_exception(root)
    names = [
        part
        for tag in ("requestResponseCRSs", "nativeCRSs", "requestCRSs")
        for e in root.iterfind(f".//{{*}}{tag}")
        for part in (e.text or "").split()
    ]
    systems = [(n, found) for n in names if (found := _system(n)) is not None]
    corners = [
        float(v)
        for e in root.iterfind(".//{*}lonLatEnvelope/{*}pos")
        for v in (e.text or "").split()[:2]
        if re.fullmatch(r"[-+]?[\d.]+(e[-+]?\d+)?", v, re.IGNORECASE)
    ]
    if not systems or len(corners) != 4:
        raise ToolError("The service does not say where the raster is")
    # Degrees are the last choice, because their cells are not square.
    code, system = min(systems, key=lambda item: item[1].is_geographic)
    formats = [(e.text or "").strip() for e in root.iterfind(".//{*}formats")]
    format_ = next((f for f in formats if "tif" in f.lower()), "GeoTIFF")
    box = _wanted_box(extent, _numbers([str(v) for v in corners]), system)
    if extent is not None:
        _overlap(context, box, _numbers([str(v) for v in corners]), system)
    width = width or 1000
    height = max(1, round(width * (box[3] - box[1]) / (box[2] - box[0])))
    _check_cells(width, height)
    address = with_query(
        base,
        REQUEST="GetCoverage",
        CRS=code,
        FORMAT=format_,
        WIDTH=width,
        HEIGHT=height,
    )
    return address + "&BBOX=" + ",".join(f"{v:.9f}" for v in box)
