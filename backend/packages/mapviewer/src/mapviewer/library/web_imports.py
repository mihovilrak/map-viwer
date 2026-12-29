"""Import, export and web: layers from web addresses.

All requests go through :class:`mapviewer.web.WebClient`, which keeps them out of the
internal network. GDAL only sees the files that were saved.
"""

from __future__ import annotations

import dataclasses
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET  # with the checks of _parse_xml
import xml.parsers.expat
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any, Self

import pyproj

from mapviewer.context import RunContext
from mapviewer.data import File, Vector
from mapviewer.errors import ToolError
from mapviewer.library._exports import file_stem
from mapviewer.library._files import (
    CRS,
    VECTOR_FILES,
    find_layer,
    find_sources,
    load_layer,
)
from mapviewer.library.file_imports import (
    LAYER_NAME,
    import_vector_file,
    points_from_file,
    store,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools
from mapviewer.web import WebClient, WebError, parse_url, with_query, without_query

VECTOR = Port("result", "vector")
EXTENT = Param(
    "extent",
    "extent",
    None,
    help="Only features in this rectangle: west, south, east and north in EPSG:3857,"
    " the system of the map",
)
MAXIMUM = Param(
    "maximum_features",
    "integer",
    100_000,
    minimum=1,
    maximum=1_000_000,
    help="Stop after this many",
)
_PAGE = 1000
"""Features to ask for at once."""

_MOST_PAGES = 2000
_DOCUMENT_BYTES = 16 * 1024**2
_PAGE_BYTES = 128 * 1024**2
_MOST_NAMES = 30
_DEGREES = 4326


def _client(context: RunContext) -> WebClient:
    return WebClient(Workspace.of(context).web, context)


def _folder(context: RunContext) -> Path:
    folder = Workspace.of(context).new_file("")
    folder.mkdir()
    return folder


def _choose(what: str, wanted: str, found: Mapping[str, str]) -> str:
    """Return the id of the wanted data set, or the only one.

    Args:
        what: Word for the message.
        wanted: Id, also without its prefix, or title.
        found: Titles by id.

    Raises:
        ToolError: If there is none, or a choice is needed.
    """
    wanted = wanted.strip()
    if wanted in found:
        return wanted
    if not found:
        raise ToolError(f"The service offers no {what}")
    if wanted:
        text = wanted.casefold()
        same = [
            id_
            for id_, title in found.items()
            if text in (id_.casefold(), id_.casefold().partition(":")[2])
            or text == title.casefold()
        ]
        if len(same) == 1:
            return same[0]
    elif len(found) == 1:
        return next(iter(found))
    names = ", ".join(_plain(id_) for id_ in list(found)[:_MOST_NAMES])
    if len(found) > _MOST_NAMES:
        names += f" and {len(found) - _MOST_NAMES} more"
    start = f'There is no {what} "{wanted}"; choose' if wanted else f"Choose a {what}:"
    raise ToolError(f"{start} one of: {names}" if wanted else f"{start} {names}")


def _plain(text: str, size: int = 200) -> str:
    """Return text from a server that is safe and short enough for a message."""
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text if len(text) <= size else text[: size - 1] + "…"


def _box(extent: Sequence[float], target: int) -> list[float]:
    """Transform a rectangle from EPSG:3857; the order is always x, y."""
    transformer = pyproj.Transformer.from_crs(3857, target, always_xy=True)
    west, south, east, north = extent
    return list(transformer.transform_bounds(west, south, east, north))


# --- GeoJSON in pages


def _parse_json(data: bytes) -> dict[str, Any]:
    try:
        result = json.loads(data, parse_constant=lambda _name: None)
    except (ValueError, RecursionError):
        result = None
    if not isinstance(result, dict):
        raise WebError("The server did not answer with valid JSON")
    return result


class FeatureFile:
    """Collects the features of several GeoJSON documents in one file.

    Only the parts of a feature that are needed are copied. All pages have to be in
    one file: GDAL finds out from all features whether a field holds numbers.
    """

    def __init__(self, path: Path, limit: int) -> None:
        """Create the file.

        Args:
            path: Where to write.
            limit: Most features.
        """
        self.path = path
        self.count = 0
        self.crs: int | None = None
        """EPSG code named by the first document; ``None`` for degrees."""
        self._limit = limit
        self._outside = False
        self._file = path.open("w", encoding="utf-8")
        self._file.write('{"type": "FeatureCollection", "features": [')

    def __enter__(self) -> Self:
        """Return the file itself."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Finish the file."""
        self._file.write("]}")
        self._file.close()

    @property
    def full(self) -> bool:
        """Whether the limit is reached."""
        return self.count >= self._limit

    def add(self, document: Mapping[str, Any]) -> int:
        """Add the features of a document, up to the limit.

        Returns:
            How many it has.

        Raises:
            WebError: If it is not a list of features.
        """
        features = document.get("features")
        if not isinstance(features, list):
            raise WebError("The server did not answer with GeoJSON features")
        if self.crs is None:
            self.crs = _named_crs(document.get("crs"))
        for feature in features:
            if self.full:
                break
            if not isinstance(feature, dict) or feature.get("type") != "Feature":
                continue
            kept = {"type": "Feature", "geometry": feature.get("geometry")}
            kept["properties"] = feature.get("properties") or {}
            if isinstance(feature.get("id"), str | int):
                kept["id"] = feature["id"]
            self._outside |= _is_outside(kept["geometry"])
            self._file.write(",\n" if self.count else "\n")
            json.dump(kept, self._file, ensure_ascii=False)
            self.count += 1
        return len(features)

    def system(self, usual: int | None) -> int:
        """Return the coordinate system of the features.

        Args:
            usual: That of the layer according to the service. It is used if none is
                named and the coordinates cannot be degrees, as the standard demands.
        """
        if self.crs is None and self._outside and usual:
            return usual
        return self.crs or _DEGREES


def _named_crs(member: Any) -> int | None:
    """Return the EPSG code in the old ``crs`` member of GeoJSON."""
    try:
        name = member["properties"]["name"]
    except (KeyError, TypeError):
        return None
    return _epsg(name) if isinstance(name, str) else None


def _epsg(name: str) -> int | None:
    """Return the number in names such as ``urn:ogc:def:crs:EPSG::3765``."""
    if name.upper().endswith("CRS84"):
        return _DEGREES
    found = re.search(r"EPSG[^+]*?(?<!\d)(\d{4,6})$", name, re.IGNORECASE)
    return int(found[1]) if found else None


def _is_outside(geometry: Any) -> bool:
    """Whether the first position of a geometry cannot be degrees."""
    place = geometry.get("coordinates") if isinstance(geometry, dict) else None
    while isinstance(place, list) and place and isinstance(place[0], list):
        place = place[0]
    if not isinstance(place, list) or len(place) < 2:
        return False
    return any(
        isinstance(v, int | float) and abs(v) > most
        for v, most in zip(place, (360, 90), strict=False)
    )


def _load_features(
    context: RunContext, features: FeatureFile, name: str, usual: int | None = None
) -> Vector:
    """Make a layer from the collected features."""
    if not features.count:
        raise ToolError("The service returned no features")
    if features.full:
        context.log(
            f"Stopped after {features.count} features; there may be more", "warning"
        )
    return import_vector_file(
        File(features.path, f"{file_stem(name)}.geojson"),
        crs=features.system(usual),
        context=context,
    )


# --- files


_FORMATS = {
    "GeoJSON": ".geojson",
    "GeoPackage": ".gpkg",
    "Shapefile (zip)": ".zip",
    "KML": ".kml",
    "KMZ": ".kmz",
    "GML": ".gml",
    "GPX": ".gpx",
    "DXF": ".dxf",
    "FlatGeobuf": ".fgb",
    "CSV": ".csv",
    "Excel": ".xlsx",
}
_TYPES = {
    "application/geo+json": ".geojson",
    "application/vnd.geo+json": ".geojson",
    "application/json": ".geojson",
    "application/geopackage+sqlite3": ".gpkg",
    "application/vnd.google-earth.kml+xml": ".kml",
    "application/vnd.google-earth.kmz": ".kmz",
    "application/gml+xml": ".gml",
    "application/gpx+xml": ".gpx",
    "application/zip": ".zip",
    "application/x-zip-compressed": ".zip",
    "application/vnd.flatgeobuf": ".fgb",
    "image/vnd.dxf": ".dxf",
    "text/csv": ".csv",
}


@tools.tool(
    "import_from_url",
    "Import from URL",
    outputs=[VECTOR],
    params=[
        Param("url", "text", help="Address of a file, with https:// at the start"),
        LAYER_NAME,
        CRS,
        Param(
            "format",
            "choice",
            "automatic",
            choices=("automatic", *_FORMATS),
            help="Choose it if the address does not end like a file name",
        ),
    ],
)
def import_from_url(
    context: RunContext, url: str, layer_name: str, crs: int | str | None, format: str
) -> Vector:
    """Load a file from the web and save one of its layers.

    Reads the same files as "Import vector file", and text files and spreadsheets with
    coordinates in columns such as x and y, or lon and lat. The file may be as large as
    an upload.

    Only public addresses work, without a password in them. For map services use "Import
    from WFS" or "Import from OGC API".
    """
    path = _folder(context) / "download"
    context.log(f"Loading {without_query(url)}")
    with path.open("wb") as file:
        page = _client(context).save(url, file)
    context.log(f"{page.size / 1e6:.2f} MB were loaded")
    names = (page.filename, urllib.parse.unquote(urllib.parse.urlsplit(page.url).path))
    known = (*VECTOR_FILES, ".zip", ".csv", ".xlsx")
    suffix = _FORMATS.get(format, "")
    stem = ""
    for name in names:
        found = PurePosixPath(name.replace("\\", "/"))
        stem = stem or found.stem
        if not suffix and found.suffix.lower() in known:
            suffix = found.suffix.lower()
    suffix = suffix or _TYPES.get(page.content_type, "")
    if not suffix:
        raise ToolError(
            "The address leads to a web page, not to a file"
            if page.content_type == "text/html"
            else "The type of the file is not clear from its address; choose the format"
        )
    path = path.rename(path.with_suffix(suffix))
    file_ = File(path, f"{file_stem(stem)}{suffix}")
    if suffix in (".csv", ".xlsx"):
        sheet = {"sheet": layer_name} if suffix == ".xlsx" else {}
        return points_from_file(
            context, file_, columns={}, crs=_DEGREES if crs is None else crs, **sheet
        )
    return import_vector_file(file_, layer_name=layer_name, crs=crs, context=context)


# --- OGC API


_JSON = "application/geo+json, application/json;q=0.9"
_ITEM_PARAMETERS = dict.fromkeys(
    ("f", "limit", "offset", "bbox", "bbox-crs", "crs", "datetime"), ""
)


def _load_json(client: WebClient, url: str) -> tuple[str, dict[str, Any]]:
    """Load a JSON document; returns its address too, for the links in it."""
    page, data = client.read(url, accept=_JSON, limit=_PAGE_BYTES)
    if "html" in page.content_type:
        # Some servers look at this parameter, and not at the header.
        page, data = client.read(
            with_query(url, f="json"), accept=_JSON, limit=_PAGE_BYTES
        )
    return page.url, _parse_json(data)


@tools.tool(
    "import_from_ogc_api",
    "Import from OGC API",
    outputs=[VECTOR],
    params=[
        Param(
            "url",
            "text",
            help="Address of the service or of one of its collections, with https:// at"
            " the start",
        ),
        Param(
            "collection",
            "text",
            "",
            help="Name of the collection; if it is missing, the message lists all",
        ),
        EXTENT,
        MAXIMUM,
    ],
)
def import_from_ogc_api(
    context: RunContext,
    url: str,
    collection: str,
    extent: tuple[float, ...] | None,
    maximum_features: int,
) -> Vector:
    """Save the features of a collection from a service with OGC API - Features.

    The features are loaded in pages until all are there or the limit is reached. They
    come in EPSG:4326, which every such service offers; use "Reproject vector" for
    another system.

    Only public addresses work, without a password in them.
    """
    client = _client(context)
    base, in_url = _split_collection(url)
    collection = collection.strip() or in_url
    context.log(f"Loading {without_query(base)}")
    if not collection:
        _, document = _load_json(client, _below(base, "collections"))
        found = {
            str(c["id"]): str(c.get("title") or "")
            for c in _dicts(document.get("collections"))
            if "id" in c and c.get("itemType", "feature") == "feature"
        }
        collection = _choose("collection", "", found)
    box = _box(extent, _DEGREES) if extent else []
    path = _folder(context) / "features.geojson"
    address = with_query(
        _below(base, "collections", collection, "items"),
        limit=min(_PAGE, maximum_features),
        bbox=",".join(f"{v:.7f}" for v in box),
    )
    visited: set[str] = set()
    with FeatureFile(path, maximum_features) as features:
        while address and not features.full and len(visited) < _MOST_PAGES:
            visited.add(address)
            place, document = _load_json(client, address)
            features.add(document)
            matched = document.get("numberMatched")
            wanted = maximum_features
            if isinstance(matched, int) and 0 < matched < wanted:
                wanted = matched
            context.progress(min(0.8, 0.8 * features.count / wanted))
            address = _next_page(place, document)
            if address in visited:
                break
    return _load_features(context, features, collection)


def _split_collection(url: str) -> tuple[str, str]:
    """Return the address of a service, and the collection named in it if any."""
    parse_url(url)
    url = with_query(url, **_ITEM_PARAMETERS)
    parts = urllib.parse.urlsplit(url)
    found = re.fullmatch(
        r"(.*)/collections(?:/([^/]+)(?:/items(?:/[^/]*)?)?)?/?", parts.path
    )
    if found is None:
        return url, ""
    name = urllib.parse.unquote(found[2] or "")
    return parts._replace(path=found[1] or "/").geturl(), name


def _below(base: str, *names: str) -> str:
    """Return an address below that of a service, with the same parameters."""
    parts = urllib.parse.urlsplit(base)
    path = "/".join(
        [parts.path.rstrip("/"), *(urllib.parse.quote(n, safe=":") for n in names)]
    )
    return parts._replace(path=path).geturl()


def _dicts(values: Any) -> Iterable[dict[str, Any]]:
    return (
        [v for v in values if isinstance(v, dict)] if isinstance(values, list) else []
    )


def _next_page(place: str, document: Mapping[str, Any]) -> str:
    """Return the address of the next page; the client checks it like any other."""
    for link in _dicts(document.get("links")):
        type_ = str(link.get("type") or "json")
        if link.get("rel") == "next" and "json" in type_ and link.get("href"):
            address = urllib.parse.urljoin(place, str(link["href"]))
            # A server behind a proxy often does not know that it is encrypted.
            if place.startswith("https:") and address.startswith("http:"):
                address = "https:" + address.removeprefix("http:")
            return address
    return ""


# --- WFS


def _parse_xml(data: bytes) -> ET.Element:
    """Read an XML document from the web.

    Python's parser never loads external entities. Documents that declare any are
    refused all the same, as they could unfold to a huge size.
    """

    def refuse(*_args: object) -> None:
        raise WebError("The server answered with XML that is not accepted")

    checker = xml.parsers.expat.ParserCreate()
    checker.StartDoctypeDeclHandler = refuse
    try:
        checker.Parse(data, True)
        return ET.fromstring(data)  # noqa: S314
    except (xml.parsers.expat.ExpatError, ET.ParseError, ValueError, LookupError):
        raise WebError("The server did not answer with valid XML") from None


def _raise_exception(root: ET.Element) -> None:
    """Raise if the document is an error message of a map service."""
    if root.tag.rpartition("}")[2] in ("ExceptionReport", "ServiceExceptionReport"):
        texts = [*root.iterfind(".//{*}ExceptionText")]
        texts += root.iterfind(".//{*}ServiceException")
        text = _plain(" ".join(e.text or "" for e in texts)) or "no reason given"
        raise WebError(f"The service answered with an error: {text}")


@dataclasses.dataclass(slots=True, frozen=True)
class FeatureService:
    """What a WFS offers.

    Attributes:
        version: Version of the standard.
        types: Titles of the layers by name.
        systems: EPSG codes of the layers by name, if they are known.
        formats: Names of the output formats.
        paging: Whether features can be asked for in parts.
    """

    version: tuple[int, ...]
    types: dict[str, str]
    systems: dict[str, int | None]
    formats: list[str]
    paging: bool

    @classmethod
    def parse(cls, data: bytes) -> FeatureService:
        """Read the capabilities document of a service.

        The addresses in it are not used: all requests go to the one that the user
        typed.

        Raises:
            WebError: If it is not one.
        """
        root = _parse_xml(data)
        _raise_exception(root)
        version = re.fullmatch(r"([12])\.(\d)\.(\d+)", root.get("version", ""))
        if version is None or "WFS_Capabilities" not in root.tag:
            raise WebError("There is no WFS at this address")
        types: dict[str, str] = {}
        systems: dict[str, int | None] = {}
        for item in root.iterfind(".//{*}FeatureTypeList/{*}FeatureType"):
            name = (item.findtext("{*}Name") or "").strip()
            if name:
                types[name] = (item.findtext("{*}Title") or "").strip()
                system = next(
                    (
                        text
                        for tag in ("DefaultCRS", "DefaultSRS", "SRS")
                        if (text := item.findtext(f"{{*}}{tag}"))
                    ),
                    "",
                )
                systems[name] = _epsg(system.strip())
        formats = [
            (value.text or "").strip()
            for operation in root.iterfind(".//{*}Operation[@name='GetFeature']")
            for parameter in operation.iterfind("{*}Parameter[@name='outputFormat']")
            for value in parameter.iterfind(".//{*}Value")
        ]
        formats += [
            element.tag.rpartition("}")[2]
            for element in root.iterfind(".//{*}GetFeature/{*}ResultFormat/*")
        ]
        paging = any(
            (c.findtext("{*}DefaultValue") or "").strip().upper() == "TRUE"
            for c in root.iterfind(".//{*}Constraint[@name='ImplementsResultPaging']")
        )
        numbers = tuple(int(n) for n in version.groups())
        return cls(numbers, types, systems, formats, paging)

    @property
    def json_format(self) -> str:
        """Name of the GeoJSON format; empty if there is none."""
        found = [
            f
            for f in self.formats
            if "json" in f.lower() and not re.search("jsonp|javascript|topo", f.lower())
        ]
        # Shorter names are plain ones; others are versions or zipped.
        return min(found, key=len, default="")


_WFS_PARAMETERS = dict.fromkeys(
    (
        *("service", "request", "version", "acceptversions", "typename", "typenames"),
        *("outputformat", "srsname", "count", "maxfeatures", "startindex", "bbox"),
        *("resulttype", "sections", "propertyname", "featureid", "resourceid"),
    ),
    "",
)


@tools.tool(
    "import_from_wfs",
    "Import from WFS",
    outputs=[VECTOR],
    params=[
        Param("url", "text", help="Address of the service, with https:// at the start"),
        Param(
            "layer_name",
            "text",
            "",
            help="Name of the layer; if it is missing, the message lists all",
        ),
        EXTENT,
        MAXIMUM,
    ],
)
def import_from_wfs(
    context: RunContext,
    url: str,
    layer_name: str,
    extent: tuple[float, ...] | None,
    maximum_features: int,
) -> Vector:
    """Save the features of a layer from a map service (WFS 1.0, 1.1 or 2.0).

    The layer keeps the coordinate system the service uses for it. Many services limit
    how many features they send; the log says so if they tell. An extent
    needs version 1.1 or later.

    Only public addresses work, without a password in them.
    """
    parse_url(url)
    base = with_query(url, **_WFS_PARAMETERS)
    client = _client(context)
    context.log(f"Loading {without_query(base)}")
    _, data = client.read(
        with_query(
            base,
            SERVICE="WFS",
            REQUEST="GetCapabilities",
            ACCEPTVERSIONS="2.0.0,1.1.0,1.0.0",
        ),
        limit=_DOCUMENT_BYTES,
    )
    service = FeatureService.parse(data)
    name = _choose("layer", layer_name, service.types)
    new = service.version[0] == 2
    type_ = {"TYPENAMES" if new else "TYPENAME": name}
    version = ".".join(map(str, service.version))
    base = with_query(base, SERVICE="WFS", VERSION=version, **type_)
    query = {"REQUEST": "GetFeature"}
    if extent:
        if service.version < (1, 1):
            raise ToolError("The service is too old to limit the features to an extent")
        box = ",".join(f"{v:.3f}" for v in extent)
        query["BBOX"] = f"{box},urn:ogc:def:crs:EPSG::3857"
    context.progress(0.1)
    features = with_query(base, **query)
    limit = "COUNT" if new else "MAXFEATURES"
    if service.json_format:
        features = with_query(features, OUTPUTFORMAT=service.json_format)
        return _wfs_json(
            context, client, features, limit, service, name, maximum_features
        )
    schema = with_query(base, REQUEST="DescribeFeatureType")
    address = with_query(features, **{limit: maximum_features})
    return _wfs_gml(context, client, address, schema, name, service.systems[name])


def _wfs_json(
    context: RunContext,
    client: WebClient,
    address: str,
    limit: str,
    service: FeatureService,
    name: str,
    maximum: int,
) -> Vector:
    """Load features as GeoJSON, in pages if the service can do that."""
    path = _folder(context) / "features.geojson"
    before = b""
    received = 0
    with FeatureFile(path, maximum) as features:
        for _ in range(_MOST_PAGES):
            wanted = maximum - features.count
            page: dict[str, str | int] = {limit: wanted}
            if service.paging:
                wanted = min(_PAGE, wanted)
                page = {limit: wanted, "STARTINDEX": received or ""}
            _, data = client.read(
                with_query(address, **page), accept="*/*", limit=_PAGE_BYTES
            )
            if data == before:
                context.log("The service sends the same features again", "warning")
                break
            before = data
            if data.lstrip()[:1] == b"<":
                _raise_exception(_parse_xml(data))
            document = _parse_json(data)
            count = features.add(document)
            received += count
            total = document.get("numberMatched", document.get("totalFeatures"))
            total = total if isinstance(total, int) else None
            context.progress(
                min(0.8, 0.1 + 0.7 * received / max(1, min(maximum, total or maximum)))
            )
            if features.full or not count or (total is not None and received >= total):
                break
            if not service.paging:
                if total is not None:
                    context.log(
                        f"The service sent {received} of {total} features", "warning"
                    )
                break
            if total is None and count < wanted:
                break
    return _load_features(context, features, name, service.systems[name])


def _wfs_gml(
    context: RunContext,
    client: WebClient,
    address: str,
    schema: str,
    name: str,
    system: int | None,
) -> Vector:
    """Load features as GML, with the schema that says which fields hold numbers."""
    path = _folder(context) / "features.gml"
    with path.open("wb") as file:
        client.save(address, file)
    with path.open("rb") as file:
        start = file.read(4000)
    if b"Exception" in start and path.stat().st_size < _DOCUMENT_BYTES:
        _raise_exception(_parse_xml(path.read_bytes()))
    try:
        _, data = client.read(schema, limit=_DOCUMENT_BYTES)
        _raise_exception(_parse_xml(data))
        path.with_suffix(".xsd").write_bytes(data)
    except WebError as exc:
        context.log(f"The types of the fields are guessed: {exc}", "warning")
    if found := re.search(
        rb'numberMatched="(\d+)"[^>]*numberReturned="(\d+)"'
        rb'|numberReturned="(\d+)"[^>]*numberMatched="(\d+)"',
        start,
    ):
        matched, returned = (int(found[1] or found[4]), int(found[2] or found[3]))
        if returned < matched:
            context.log(f"The service sent {returned} of {matched} features", "warning")
    ws = Workspace.of(context)
    file_ = File(path, f"{file_stem(name)}.gml")
    layer = find_layer(ws, context, find_sources(ws, file_, (".gml",)), "")
    raw = load_layer(
        ws,
        context,
        layer,
        name=file_stem(name),
        crs=None if layer.crs else system,
    )
    return store(context, raw)
