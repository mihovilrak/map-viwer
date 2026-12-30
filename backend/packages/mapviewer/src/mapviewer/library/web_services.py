"""Import, export and web: features from ArcGIS services."""

from __future__ import annotations

import datetime
import re
import urllib.parse
from collections.abc import Mapping
from typing import Any

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library.web_imports import (
    _MOST_PAGES,
    _PAGE,
    _PAGE_BYTES,
    EXTENT,
    MAXIMUM,
    VECTOR,
    FeatureFile,
    _choose,
    _client,
    _dicts,
    _folder,
    _load_features,
    _parse_json,
    _plain,
)
from mapviewer.tools import Param, tools
from mapviewer.web import WebClient, WebError, parse_url, with_query, without_query

_PARAMETERS = dict.fromkeys(
    (
        *("f", "where", "outfields", "outsr", "insr", "geometry", "geometrytype"),
        *("resultoffset", "resultrecordcount", "orderbyfields", "objectids"),
        *("returngeometry", "returncountonly", "returnidsonly", "spatialrel"),
    ),
    "",
)
_EPOCH = datetime.datetime(1970, 1, 1)


@tools.tool(
    "import_from_arcgis_service",
    "Import from ArcGIS service",
    outputs=[VECTOR],
    params=[
        Param(
            "url",
            "text",
            help="Address of a FeatureServer or MapServer, or of one of its layers,"
            " such as https://example.com/arcgis/rest/services/Roads/FeatureServer/0",
        ),
        Param(
            "layer_name",
            "text",
            "",
            help="Name or number of the layer; if it is missing, the message lists all."
            " Not used if the address ends with a number",
        ),
        EXTENT,
        MAXIMUM,
    ],
)
def import_from_arcgis_service(
    context: RunContext,
    url: str,
    layer_name: str,
    extent: tuple[float, ...] | None,
    maximum_features: int,
) -> Vector:
    """Save the features of a layer from an ArcGIS server or ArcGIS Online.

    The features are loaded in pages until all are there or the limit is reached. They
    come in EPSG:4326. Dates are in UTC. The server has to offer GeoJSON, as all do
    since version 10.4 of ArcGIS.

    Only public addresses work, without a password in them.
    """
    client = _client(context)
    address = _layer_address(context, client, url, layer_name)
    layer = _ask(client, with_query(address, f="json"))
    name = _plain(str(layer.get("name") or "layer"))
    if not layer.get("geometryType"):
        raise ToolError(f'"{name}" has no geometries')
    formats = str(layer.get("supportedQueryFormats") or "")
    if formats and "geojson" not in formats.lower():
        raise ToolError("The server is too old: it does not offer GeoJSON")
    dates = [
        str(field.get("name"))
        for field in _dicts(layer.get("fields"))
        if field.get("type") == "esriFieldTypeDate"
    ]
    more = layer.get("advancedQueryCapabilities")
    paging = isinstance(more, Mapping) and more.get("supportsPagination") is True
    query: dict[str, str | int] = {
        "where": "1=1",
        "outFields": "*",
        "outSR": 4326,
        "f": "geojson",
    }
    if paging:
        # Pages only fit together if the order is always the same.
        query["orderByFields"] = _id_field(layer)
    if extent is not None:
        query |= {
            "geometry": ",".join(f"{v:.3f}" for v in extent),
            "geometryType": "esriGeometryEnvelope",
            "inSR": 3857,
            "spatialRel": "esriSpatialRelIntersects",
        }
    # The address can have parameters of its own, such as a token.
    place = urllib.parse.urlsplit(address)
    items = place._replace(path=f"{place.path}/query").geturl()
    path = _folder(context) / "features.geojson"
    size = layer.get("maxRecordCount")
    page = min(_PAGE, size) if isinstance(size, int) and size > 0 else _PAGE
    received = 0
    before = None
    with FeatureFile(path, maximum_features) as features:
        for _ in range(_MOST_PAGES):
            parts = {"resultRecordCount": min(page, maximum_features - received)}
            if paging:
                parts["resultOffset"] = received
            document = _ask(client, with_query(items, **query, **parts))
            if document == before:
                context.log("The service sends the same features again", "warning")
                break
            before = document
            count = features.add(_with_dates(document, dates))
            received += count
            context.progress(min(0.8, 0.8 * received / maximum_features))
            if features.full or not count or not _has_more(document, count, page):
                break
            if not paging:
                context.log(
                    f"The service only sent the first {received} features", "warning"
                )
                break
    return _load_features(context, features, name)


def _ask(client: WebClient, address: str) -> dict[str, Any]:
    """Load a document; the server sends its errors like any other answer."""
    _, data = client.read(address, accept="*/*", limit=_PAGE_BYTES)
    if data.lstrip()[:1] == b"<":
        raise WebError("There is no ArcGIS service at this address")
    document = _parse_json(data)
    error = document.get("error")
    if isinstance(error, Mapping):
        if error.get("code") in (498, 499):
            raise WebError("The service needs a password, which is not supported")
        text = _plain(str(error.get("message") or "no reason given"))
        raise WebError(f"The service answered with an error: {text}")
    return document


def _layer_address(
    context: RunContext, client: WebClient, url: str, layer_name: str
) -> str:
    """Return the address of a layer, without parameters for a query.

    Raises:
        ToolError: If the address is not one of a service, or a choice is needed.
    """
    parse_url(url)
    parts = urllib.parse.urlsplit(with_query(url, **_PARAMETERS))
    found = re.fullmatch(
        r"(.*/(?:Feature|Map)Server)(?:/(\d+)(?:/query)?)?/?", parts.path, re.IGNORECASE
    )
    if found is None:
        raise ToolError(
            "The address must be that of a FeatureServer or MapServer, or of one of its"
            " layers"
        )
    base = parts._replace(path=found[1])
    context.log(f"Loading {without_query(base.geturl())}")
    number = found[2]
    if number is None:
        document = _ask(client, with_query(base.geturl(), f="json"))
        layers = {
            str(item["id"]): _plain(str(item.get("name") or ""))
            for item in _dicts(document.get("layers"))
            if isinstance(item.get("id"), int) and not item.get("subLayerIds")
        }
        # The message is easier to read with names.
        wanted = layer_name.strip()
        if wanted not in layers:
            names = {title: id_ for id_, title in layers.items()}
            if len(names) == len(layers):
                chosen = _choose("layer", wanted, dict.fromkeys(names, ""))
                wanted = names[chosen]
            else:
                wanted = _choose("layer", wanted, layers)
        number = wanted
    return base._replace(path=f"{found[1]}/{number}").geturl()


def _id_field(layer: Mapping[str, Any]) -> str:
    """Return the field with the ids; empty if the server does not say it."""
    name = layer.get("objectIdField")
    if not isinstance(name, str):
        name = next(
            (
                str(field.get("name"))
                for field in _dicts(layer.get("fields"))
                if field.get("type") == "esriFieldTypeOID"
            ),
            "",
        )
    return name


def _has_more(document: Mapping[str, Any], count: int, page: int) -> bool:
    """Whether the server says that there are more features, or sent a full page."""
    properties = document.get("properties")
    inner = properties if isinstance(properties, Mapping) else {}
    said = document.get("exceededTransferLimit", inner.get("exceededTransferLimit"))
    return said is True or (said is None and count >= page)


def _with_dates(document: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Write dates as text; the server sends milliseconds since 1970."""
    for feature in _dicts(document.get("features")):
        values = feature.get("properties")
        if not isinstance(values, dict):
            continue
        for name in names:
            value = values.get(name)
            if isinstance(value, int | float) and not isinstance(value, bool):
                try:
                    time = _EPOCH + datetime.timedelta(milliseconds=value)
                    values[name] = time.isoformat(timespec="seconds")
                except (OverflowError, ValueError):
                    values[name] = None
    return document
