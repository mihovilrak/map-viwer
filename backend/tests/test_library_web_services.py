"""Integration: features from ArcGIS services, with a server in the test."""

from __future__ import annotations

import datetime
import json
from collections.abc import Iterator
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.postgis import Workspace
from mapviewer.web import WebRules
from web_server import Answer, WebServer, serve

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

SERVICE = "/arcgis/rest/services/Čvor/FeatureServer"
PATH = "/arcgis/rest/services/%C4%8Cvor/FeatureServer"
"""The same as it is sent."""


@pytest.fixture
def site(workspace: Workspace) -> Iterator[WebServer]:
    with serve() as server:
        workspace.web = server.rules()
        yield server


def reply(data: Any) -> Answer:
    return Answer(json.dumps(data).encode())


def feature(number: int, **more: Any) -> dict[str, Any]:
    return {
        "type": "Feature",
        "id": number,
        "geometry": {"type": "Point", "coordinates": [16 + number / 1000, 45]},
        "properties": {"OBJECTID": number, "Ime": f"č{number}", **more},
    }


def layer(**changes: Any) -> dict[str, Any]:
    return {
        "name": "Roads / ceste",
        "geometryType": "esriGeometryPoint",
        "objectIdField": "OBJECTID",
        "maxRecordCount": 400,
        "supportedQueryFormats": "JSON, geoJSON, PBF",
        "advancedQueryCapabilities": {"supportsPagination": True},
        "fields": [
            {"name": "OBJECTID", "type": "esriFieldTypeOID"},
            {"name": "when", "type": "esriFieldTypeDate"},
        ],
        **changes,
    }


def serve_layer(
    site: WebServer, total: int, *, said: bool = True, **changes: Any
) -> list[dict[str, str]]:
    """Answer as a server with so many features; returns the queries."""
    asked: list[dict[str, str]] = []

    def query(values: dict[str, str]) -> Answer:
        asked.append(values)
        start = int(values.get("resultoffset", 0))
        count = min(
            int(values["resultrecordcount"]), layer(**changes)["maxRecordCount"]
        )
        numbers = range(start, min(total, start + count))
        document: dict[str, Any] = {
            "type": "FeatureCollection",
            "features": [feature(n + 1) for n in numbers],
        }
        if said:
            document["properties"] = {
                "exceededTransferLimit": start + count < total,
            }
        return reply(document)

    site.routes[f"{PATH}/3"] = reply(layer(**changes))
    site.routes[f"{PATH}/3/query"] = query
    return asked


@pytest.mark.parametrize("said", [True, False])
@pytest.mark.parametrize("total", [1, 400, 950])
def test_pages(
    workspace: Workspace, context: RunContext, site: WebServer, total: int, said: bool
) -> None:
    asked = serve_layer(site, total, said=said)
    result = tools.import_from_arcgis_service(
        url=site.url(f"{SERVICE}/3/query?where=x&token=t"), context=context
    )
    found = read_rows(workspace, result, '"OBJECTID", "Ime"')
    assert found == [(n, f"č{n}") for n in range(1, total + 1)]
    assert (result.name, result.srid) == ("Roads _ ceste", 4326)
    assert {(q["where"], q["orderbyfields"], q["token"]) for q in asked} == {
        ("1=1", "OBJECTID", "t")
    }
    pages = total // 400 + 1 if not said or total % 400 else total // 400
    assert len(asked) == pages
    assert not any("=t" in e.message for e in context.entries)


def test_limit_and_extent(
    workspace: Workspace, context: RunContext, site: WebServer
) -> None:
    asked = serve_layer(site, 950)
    result = tools.import_from_arcgis_service(
        url=site.url(f"{SERVICE}/3/"),
        maximum_features=450,
        extent=(1, 2, 3, 4.5),
        context=context,
    )
    assert len(read_rows(workspace, result, "fid")) == 450
    assert [q["resultrecordcount"] for q in asked] == ["400", "50"]
    assert asked[0]["geometry"] == "1.000,2.000,3.000,4.500"
    assert (asked[0]["insr"], asked[0]["outsr"]) == ("3857", "4326")
    assert any("Stopped after 450 features" in e.message for e in context.entries)


def test_server_without_pages(
    workspace: Workspace, context: RunContext, site: WebServer
) -> None:
    asked = serve_layer(site, 950, advancedQueryCapabilities=None)
    result = tools.import_from_arcgis_service(
        url=site.url(f"{SERVICE}/3"), context=context
    )
    assert len(read_rows(workspace, result, "fid")) == 400
    assert len(asked) == 1
    assert "resultoffset" not in asked[0]
    assert any("only sent the first 400" in e.message for e in context.entries)


def test_dates(workspace: Workspace, context: RunContext, site: WebServer) -> None:
    """Milliseconds since 1970, also before that; nonsense becomes empty."""
    serve_layer(site, 1)
    values = [1_767_225_600_000, -86_400_000, None, 10**30]
    features = [feature(i, when=v, n=v) for i, v in enumerate(values, 1)]
    site.routes[f"{PATH}/3/query"] = reply(
        {"type": "FeatureCollection", "features": features}
    )
    result = tools.import_from_arcgis_service(
        url=site.url(f"{SERVICE}/3"), context=context
    )
    assert read_rows(workspace, result, '"when"::timestamp') == [
        (datetime.datetime(2026, 1, 1),),
        (datetime.datetime(1969, 12, 31),),
        *((None,), (None,)),
    ]


def test_choice_of_layers(
    workspace: Workspace, context: RunContext, site: WebServer
) -> None:
    serve_layer(site, 2)
    site.routes[PATH] = reply(
        {
            "layers": [
                {"id": 0, "name": "All", "subLayerIds": [3, 4]},
                {"id": 3, "name": "Ceste"},
                {"id": 4, "name": "Rijeke"},
            ]
        }
    )
    url = site.url(SERVICE)
    for wanted in ("Ceste", "ceste", "3"):
        result = tools.import_from_arcgis_service(
            url=url, layer_name=wanted, context=context
        )
        assert len(read_rows(workspace, result, "fid")) == 2
    with pytest.raises(ToolError, match="Choose a layer: Ceste, Rijeke"):
        tools.import_from_arcgis_service(url=url, context=context)
    with pytest.raises(ToolError, match='no layer "x"'):
        tools.import_from_arcgis_service(url=url, layer_name="x", context=context)
    # Two layers with the same name can only be told apart by their numbers.
    site.routes[PATH] = reply(
        {"layers": [{"id": 3, "name": "Same"}, {"id": 4, "name": "Same"}]}
    )
    with pytest.raises(ToolError, match="Choose a layer: 3, 4"):
        tools.import_from_arcgis_service(url=url, context=context)
    assert tools.import_from_arcgis_service(url=url, layer_name="3", context=context)


def test_repeated_pages(
    workspace: Workspace, context: RunContext, site: WebServer
) -> None:
    """A server that ignores the page does not keep the tool busy for ever."""
    serve_layer(site, 1)
    page = {
        "type": "FeatureCollection",
        "features": [feature(1)],
        "exceededTransferLimit": True,
    }
    site.routes[f"{PATH}/3/query"] = reply(page)
    result = tools.import_from_arcgis_service(
        url=site.url(f"{SERVICE}/3"), context=context
    )
    assert len(read_rows(workspace, result, "fid")) == 1
    assert len(site.requests) == 3
    assert any("same features again" in e.message for e in context.entries)


@pytest.mark.parametrize(
    ("changes", "answer", "message"),
    [
        ({"geometryType": None}, None, "has no geometries"),
        ({"supportedQueryFormats": "JSON, AMF"}, None, "too old"),
        (
            {},
            reply({"error": {"code": 400, "message": "Bad\n field"}}),
            "error: Bad field",
        ),
        ({}, reply({"error": {"code": 499, "message": "Token"}}), "needs a password"),
        ({}, reply({"features": 5}), "did not answer with GeoJSON"),
        ({}, reply([1]), "valid JSON"),
        ({}, Answer(b"<html/>", "text/html"), "no ArcGIS service"),
        ({}, Answer(status=503), "error 503"),
        ({}, reply({"type": "FeatureCollection", "features": []}), "no features"),
    ],
)
def test_wrong_answers(
    context: RunContext, site: WebServer, changes: Any, answer: Any, message: str
) -> None:
    serve_layer(site, 1, **changes)
    if answer is not None:
        site.routes[f"{PATH}/3/query"] = answer
    with pytest.raises(ToolError, match=message):
        tools.import_from_arcgis_service(url=site.url(f"{SERVICE}/3"), context=context)


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("https://example.com/other", "must be that of a FeatureServer"),
        ("http://127.0.0.1/a/FeatureServer/0", "no such public web server"),
        ("file:///a/FeatureServer/0", "must start with"),
    ],
)
def test_addresses(
    workspace: Workspace, context: RunContext, url: str, message: str
) -> None:
    workspace.web = WebRules()
    with pytest.raises(ToolError, match=message):
        tools.import_from_arcgis_service(url=url, context=context)
