"""Integration: layers from web addresses, with a server in the test."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library.web_imports import FeatureService, _epsg
from mapviewer.postgis import Workspace
from mapviewer.web import WebRules
from web_server import HOST, Answer, WebServer, serve

from conftest import SAMPLE_DIR, TESTDATA_DIR, approx, read_rows

pytestmark = pytest.mark.integration
library.load()

XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
WEB_TOOLS = ("import_from_url", "import_from_ogc_api", "import_from_wfs")


@pytest.fixture
def site(workspace: Workspace) -> Iterator[WebServer]:
    """A server that the tools may reach, under any host name but one."""
    with serve() as server:
        workspace.web = server.rules(
            resolve=lambda host, _p: ["10.0.0.1" if "internal" in host else "127.0.0.1"]
        )
        yield server


def warnings(context: RunContext) -> list[str]:
    return [e.message for e in context.entries if e.level == "warning"]


def names(workspace: Workspace, data: Table) -> list[str]:
    return [c.name for c in workspace.columns(data)]


def _feature(number: int, x: float = 16, y: float = 45, **more: Any) -> dict[str, Any]:
    return {
        "type": "Feature",
        "id": f"grad.{number}",
        "geometry": {"type": "Point", "coordinates": [x, y]},
        "properties": {"code": f"{number:05}", "name": "Šćž", "n": number},
        **more,
    }


def _json(data: Any, type_: str = "application/geo+json") -> Answer:
    return Answer(json.dumps(data).encode(), type_)


def _collection(*features: Any, **more: Any) -> Answer:
    return _json({"type": "FeatureCollection", "features": features, **more})


# --- all tools


@pytest.mark.parametrize("tool", WEB_TOOLS)
@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://127.0.0.1/a.geojson", "no such public web server"),
        ("http://169.254.169.254/latest/meta-data/", "no such public web server"),
        ("http://[::1]/a.geojson", "no such public web server"),
        ("file:///etc/passwd", "must start with"),
        ("/vsicurl/http://127.0.0.1/a.geojson", "must start with"),
        ("https://a:b@example.com/", "user name or password"),
    ],
)
def test_addresses_are_checked(
    workspace: Workspace, context: RunContext, tool: str, url: str, message: str
) -> None:
    workspace.web = WebRules()
    with pytest.raises(ToolError, match=message):
        tools[tool](url=url, context=context)


@pytest.mark.parametrize("tool", WEB_TOOLS)
def test_no_redirect_into_the_network(
    context: RunContext, site: WebServer, tool: str
) -> None:
    place = {"Location": f"http://internal.example:{site.port}/secret"}
    for path in ("/x", "/x/collections"):
        site.routes[path] = Answer(status=302, headers=place)
    with pytest.raises(ToolError, match=r"internal\.example cannot be used"):
        tools[tool](url=site.url("/x"), context=context)
    assert len(site.requests) == 1


# --- files


def test_url(workspace: Workspace, context: RunContext, site: WebServer) -> None:
    site.routes["/data/towns.geojson"] = Answer(
        (SAMPLE_DIR / "points_wgs84.geojson").read_bytes(), "text/plain"
    )
    url = site.url("/data/towns.geojson?key=secret")
    layer = tools.import_from_url(url=url, context=context)
    assert (layer.name, layer.srid) == ("towns", 4326)
    assert read_rows(workspace, layer, "name")[0] == ("Zagreb",)
    assert not any("secret" in e.message for e in context.entries)


def test_types_of_files(
    workspace: Workspace, context: RunContext, site: WebServer
) -> None:
    shapes = (TESTDATA_DIR / "sample_shapefile.zip").read_bytes()
    named = {"Content-Disposition": "attachment; filename=luke.zip"}
    site.routes["/named"] = Answer(shapes, "application/octet-stream", headers=named)
    assert tools.import_from_url(url=site.url("/named"), context=context).srid == 4326
    site.routes["/typed"] = Answer(shapes, "application/zip")
    assert tools.import_from_url(url=site.url("/typed"), context=context)
    site.routes["/unknown"] = Answer(shapes, "application/octet-stream")
    with pytest.raises(ToolError, match="choose the format"):
        tools.import_from_url(url=site.url("/unknown"), context=context)
    assert tools.import_from_url(
        url=site.url("/unknown"), format="Shapefile (zip)", context=context
    )
    site.routes["/page"] = Answer(b"<html>", "text/html")
    with pytest.raises(ToolError, match="leads to a web page"):
        tools.import_from_url(url=site.url("/page"), context=context)

    site.routes["/a.csv"] = Answer("ime;X;Y\nČ;459000,5;5074000\n".encode("cp1250"))
    layer = tools.import_from_url(url=site.url("/a.csv"), crs=3765, context=context)
    assert (layer.name, layer.srid) == ("a", 3765)
    assert read_rows(workspace, layer, f"ime, {XY}") == approx(
        [("Č", 459000.5, 5074000)]
    )


FORMATS: dict[str, tuple[tuple[str, ...], str, str]] = {
    # How GDAL writes it, its ending, and its type on the web.
    "GeoJSON": (("-f", "GeoJSON"), ".geojson", "application/geo+json"),
    "GeoPackage": (("-f", "GPKG"), ".gpkg", "application/geopackage+sqlite3"),
    "KML": (("-f", "LIBKML"), ".kml", "application/vnd.google-earth.kml+xml"),
    "KMZ": (("-f", "LIBKML"), ".kmz", "application/vnd.google-earth.kmz"),
    "GML": (("-f", "GML"), ".gml", "application/gml+xml"),
    "GPX": (("-f", "GPX"), ".gpx", "application/gpx+xml"),
    "DXF": (("-f", "DXF"), ".dxf", "image/vnd.dxf"),
    "FlatGeobuf": (("-f", "FlatGeobuf"), ".fgb", "application/vnd.flatgeobuf"),
    "CSV": (("-f", "CSV", "-lco", "GEOMETRY=AS_XY"), ".csv", "text/csv"),
    "Excel": (("-f", "XLSX"), ".xlsx", ""),
}


@pytest.mark.parametrize("format_", list(FORMATS))
def test_every_format(
    workspace: Workspace,
    context: RunContext,
    site: WebServer,
    tmp_path: Path,
    format_: str,
) -> None:
    options, ending, type_ = FORMATS[format_]
    point = _feature(1, 16.5, 45.25)
    point["properties"] = {"name": "Šćž"}
    if format_ == "Excel":
        point["properties"] |= {"x": 16.5, "y": 45.25}
    if format_ == "DXF":
        point["properties"] = {}
    source = tmp_path / "source.geojson"
    source.write_text(json.dumps({"type": "FeatureCollection", "features": [point]}))
    path = tmp_path / f"a{ending}"
    subprocess.run(
        ["ogr2ogr", *options, str(path), str(source), "-nln", "waypoints"],
        check=True,
        capture_output=True,
    )
    settings: dict[str, Any] = {"context": context}
    if format_ == "GPX":
        settings["layer_name"] = "waypoints"
    if format_ == "DXF":
        settings["crs"] = 4326
    site.routes["/unknown"] = Answer(path.read_bytes(), "application/octet-stream")
    url = site.url("/unknown")
    results = [tools.import_from_url(url=url, format=format_, **settings)]
    if type_:
        site.routes["/typed"] = Answer(path.read_bytes(), type_)
        results.append(tools.import_from_url(url=site.url("/typed"), **settings))
    for layer in results:
        assert layer.srid == 4326
        assert read_rows(workspace, layer, XY) == approx([(16.5, 45.25)])
        if format_ != "DXF":
            [(text,)] = read_rows(workspace, layer, "t::text")
            assert "Šćž" in text


def test_layer_of_a_file(
    workspace: Workspace, context: RunContext, site: WebServer, tmp_path: Path
) -> None:
    path = tmp_path / "a.gpkg"
    for number, name in enumerate(("ceste", "rijeke")):
        source = tmp_path / f"{name}.geojson"
        data = {"type": "FeatureCollection", "features": [_feature(number)]}
        source.write_text(json.dumps(data))
        subprocess.run(
            ["ogr2ogr", "-f", "GPKG", "-update", "-append", path, source, "-nln", name],
            check=True,
            capture_output=True,
        )
    site.routes["/a.gpkg"] = Answer(path.read_bytes())
    url = site.url("/a.gpkg")
    layer = tools.import_from_url(url=url, layer_name="rijeke", context=context)
    assert read_rows(workspace, layer, "n") == [(1,)]
    layer = tools.import_from_url(url=url, context=context)
    assert read_rows(workspace, layer, "n") == [(0,)]
    assert "rijeke" in " ".join(e.message for e in context.entries)


def test_hostile_downloads(
    workspace: Workspace, context: RunContext, site: WebServer, tmp_path: Path
) -> None:
    """What was loaded is treated like an upload."""
    secret = tmp_path / "secret.geojson"
    secret.write_bytes((SAMPLE_DIR / "points_wgs84.geojson").read_bytes())
    vrt = (
        f'<OGRVRTDataSource><OGRVRTLayer name="a"><SrcDataSource>{secret}'
        "</SrcDataSource></OGRVRTLayer></OGRVRTDataSource>"
    )
    site.routes["/a.geojson"] = Answer(vrt.encode())
    with pytest.raises(ToolError):
        tools.import_from_url(url=site.url("/a.geojson"), context=context)
    # GDAL itself has no way to this server.
    href = site.url("/crs", host="127.0.0.1")
    crs = {"type": "link", "properties": {"href": href, "type": "esriwkt"}}
    site.routes["/b.geojson"] = _collection(_feature(1), crs=crs)
    tools.import_from_url(url=site.url("/b.geojson"), context=context)
    assert site.requests == ["/a.geojson", "/b.geojson"]

    workspace.web = site.rules(max_bytes=10)
    with pytest.raises(ToolError, match="larger than"):
        tools.import_from_url(url=site.url("/a.geojson"), context=context)


# --- OGC API


def _pages(site: WebServer, total: int, **more: Any) -> None:
    """Serve a collection with two features on each page."""

    def items(query: dict[str, str]) -> Answer:
        start = int(query.get("offset", 0))
        end = min(total, start + 2)
        links = [{"rel": "self", "href": "x"}]
        if end < total:
            links.append({"rel": "next", "href": f"items?offset={end}"})
        features = [_feature(i) for i in range(start, end)]
        return _collection(*features, links=links, **more)

    site.routes["/api/collections/gradovi/items"] = items


def test_ogc_api(workspace: Workspace, context: RunContext, site: WebServer) -> None:
    _pages(site, 5, numberMatched=5)
    site.routes["/api/collections"] = _json(
        {"collections": [{"id": "gradovi", "title": "Gradovi"}]}, "application/json"
    )
    layer = tools.import_from_ogc_api(url=site.url("/api/?key=1"), context=context)
    assert (layer.name, layer.srid) == ("gradovi", 4326)
    rows = read_rows(workspace, layer, "code, name, n")
    assert rows == [(f"{i:05}", "Šćž", i) for i in range(5)]
    assert site.requests[:2] == [
        "/api/collections?key=1",
        "/api/collections/gradovi/items?key=1&limit=1000",
    ]
    assert len(site.requests) == 4
    assert warnings(context) == []


@pytest.mark.parametrize(
    "path",
    [
        "/api/collections/gradovi",
        "/api/collections/gradovi/items?f=html&limit=1",
        "/api/collections/gradovi/items/grad.1",
    ],
)
def test_address_of_a_collection(
    workspace: Workspace, context: RunContext, site: WebServer, path: str
) -> None:
    _pages(site, 5)
    layer = tools.import_from_ogc_api(
        url=site.url(path),
        extent=(1780000, 5620000, 1790000, 5630000),
        maximum_features=3,
        context=context,
    )
    assert len(read_rows(workspace, layer, "fid")) == 3
    assert "limit=3&bbox=15.99" in site.requests[0]
    assert "Stopped after 3 features" in warnings(context)[0]


def test_choice_of_collections(context: RunContext, site: WebServer) -> None:
    many = [{"id": f"c{i}"} for i in range(40)]
    site.routes["/collections"] = _json({"collections": many})
    with pytest.raises(ToolError, match=r"Choose a collection: c0, c1, .* and 10 more"):
        tools.import_from_ogc_api(url=site.url(""), context=context)
    site.routes["/collections/c3/items"] = _collection(_feature(3))
    layer = tools.import_from_ogc_api(
        url=site.url(""), collection="c3", context=context
    )
    assert layer.name == "c3"
    with pytest.raises(ToolError, match="404"):
        tools.import_from_ogc_api(url=site.url(""), collection="c99", context=context)
    site.routes["/collections"] = _json({"collections": "x"})
    with pytest.raises(ToolError, match="offers no collection"):
        tools.import_from_ogc_api(url=site.url(""), context=context)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (Answer(b"<html>", "text/html"), "valid JSON"),
        (Answer(b"[" * 100_000), "valid JSON"),
        (_json([1]), "valid JSON"),
        (_json({"type": "Feature"}), "GeoJSON features"),
        (_collection(), "no features"),
        (_collection(1, {"type": "x"}, None), "no features"),
        (Answer(status=500), "error 500"),
    ],
)
def test_wrong_answers(
    context: RunContext, site: WebServer, answer: Answer, message: str
) -> None:
    site.routes["/collections/a/items"] = answer
    with pytest.raises(ToolError, match=message):
        tools.import_from_ogc_api(url=site.url("/collections/a"), context=context)


def test_links_to_other_pages(context: RunContext, site: WebServer) -> None:
    path = "/collections/a/items"

    def page(href: str) -> Answer:
        return _collection(_feature(1), links=[{"rel": "next", "href": href}])

    for href, message in (
        ("http://internal.example/items", "internal.example cannot be used"),
        ("http://a:b@maps.example.com/", "user name or password"),
        ("file:///etc/passwd", "must start with"),
    ):
        site.routes[path] = page(href)
        with pytest.raises(ToolError, match=message):
            tools.import_from_ogc_api(url=site.url("/collections/a"), context=context)
    site.requests.clear()
    # A page that leads to itself does not go on for ever.
    site.routes[path] = page("items?limit=1000")
    tools.import_from_ogc_api(url=site.url("/collections/a"), context=context)
    assert len(site.requests) == 1


# --- WFS


def _capabilities(
    version: str = "2.0.0", *, json_: bool = True, paging: bool = True
) -> bytes:
    formats = "<ows:Value>application/gml+xml; version=3.2</ows:Value>"
    if json_:
        formats += "<ows:Value>text/javascript</ows:Value>"
        formats += "<ows:Value>application/json</ows:Value>"
    tag = "DefaultCRS" if version == "2.0.0" else "DefaultSRS"
    internal = "http://internal.example/wfs"
    return f"""<?xml version="1.0"?>
<wfs:WFS_Capabilities version="{version}" xmlns:wfs="http://www.opengis.net/wfs/2.0"
 xmlns:ows="http://www.opengis.net/ows/1.1" xmlns:xlink="http://www.w3.org/1999/xlink">
<ows:OperationsMetadata><ows:Operation name="GetFeature"><ows:DCP><ows:HTTP>
<ows:Get xlink:href="{internal}"/></ows:HTTP></ows:DCP>
<ows:Parameter name="outputFormat"><ows:AllowedValues>{formats}</ows:AllowedValues>
</ows:Parameter></ows:Operation>
<ows:Constraint name="ImplementsResultPaging"><ows:NoValues/>
<ows:DefaultValue>{str(paging).upper()}</ows:DefaultValue></ows:Constraint>
</ows:OperationsMetadata><wfs:FeatureTypeList>
<wfs:FeatureType><wfs:Name>rh:gradovi</wfs:Name><wfs:Title>Gradovi</wfs:Title>
<wfs:{tag}>urn:ogc:def:crs:EPSG::3765</wfs:{tag}></wfs:FeatureType>
<wfs:FeatureType><wfs:Name>rh:ceste</wfs:Name></wfs:FeatureType>
</wfs:FeatureTypeList></wfs:WFS_Capabilities>""".encode()


GML = """<?xml version="1.0"?>
<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0"
 xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:rh="http://rh"
 numberMatched="9" numberReturned="1">
<wfs:member><rh:gradovi gml:id="g.1"><rh:code>00123</rh:code><rh:n>5</rh:n>
<rh:geom><gml:Point {srs}gml:id="p.1"><gml:pos>459000 5074000</gml:pos></gml:Point>
</rh:geom></rh:gradovi></wfs:member></wfs:FeatureCollection>"""
SCHEMA = b"""<?xml version="1.0"?>
<xsd:schema xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:rh="http://rh"
 xmlns:xsd="http://www.w3.org/2001/XMLSchema" elementFormDefault="qualified"
 targetNamespace="http://rh"><xsd:import namespace="http://www.opengis.net/gml/3.2"
 schemaLocation="http://internal.example/gml.xsd"/>
<xsd:complexType name="gradoviType"><xsd:complexContent>
<xsd:extension base="gml:AbstractFeatureType"><xsd:sequence>
<xsd:element name="code" type="xsd:string"/><xsd:element name="n" type="xsd:int"/>
<xsd:element name="geom" type="gml:PointPropertyType"/>
</xsd:sequence></xsd:extension></xsd:complexContent></xsd:complexType>
<xsd:element name="gradovi" substitutionGroup="gml:AbstractFeature"
 type="rh:gradoviType"/></xsd:schema>"""


def _wfs(site: WebServer, capabilities: bytes, **answers: Any) -> list[dict[str, str]]:
    """Serve a WFS; returns the parameters of the requests for features."""
    asked: list[dict[str, str]] = []

    def answer(query: dict[str, str]) -> Answer:
        if query["request"] == "GetCapabilities":
            return Answer(capabilities, "text/xml")
        if query["request"] == "GetFeature":
            asked.append(query)
        found = answers[query["request"]]
        return found(query) if callable(found) else found

    site.routes["/wfs"] = answer
    return asked


def _numbered(total: int, **more: Any) -> Any:
    def page(query: dict[str, str]) -> Answer:
        start = int(query.get("startindex", 0))
        end = min(total, start + int(query.get("count", query.get("maxfeatures", 0))))
        features = [_feature(i, 459000 + i, 5074000) for i in range(start, end)]
        return _collection(*features, **more)

    return page


def test_wfs(workspace: Workspace, context: RunContext, site: WebServer) -> None:
    asked = _wfs(site, _capabilities(), GetFeature=_numbered(2500, numberMatched=2500))
    layer = tools.import_from_wfs(
        url=site.url("/wfs?map=a&SERVICE=WMS&request=GetMap"),
        layer_name="gradovi",
        extent=(1700000, 5500000, 1800000, 5700000),
        context=context,
    )
    assert (layer.name, layer.srid) == ("rh_gradovi", 3765)
    rows = read_rows(workspace, layer, f"code, {XY}")
    assert rows == approx([(f"{i:05}", 459000 + i, 5074000) for i in range(2500)])
    assert [q.get("startindex") for q in asked] == [None, "1000", "2000"]
    assert {q["map"] for q in asked} == {"a"}
    assert asked[0]["typenames"] == "rh:gradovi"
    assert asked[0]["outputformat"] == "application/json"
    assert asked[0]["bbox"].endswith(",urn:ogc:def:crs:EPSG::3857")
    # The address in the capabilities is not used.
    assert {h.partition(":")[0] for h in site.hosts} == {HOST}


def test_wfs_choice_of_layers(context: RunContext, site: WebServer) -> None:
    _wfs(site, _capabilities())
    url = site.url("/wfs")
    with pytest.raises(ToolError, match="Choose a layer: rh:gradovi, rh:ceste"):
        tools.import_from_wfs(url=url, context=context)
    with pytest.raises(ToolError, match='no layer "x"; choose one of: rh:gradovi'):
        tools.import_from_wfs(url=url, layer_name="x", context=context)


def test_wfs_with_a_limit(
    workspace: Workspace, context: RunContext, site: WebServer
) -> None:
    asked = _wfs(site, _capabilities(), GetFeature=_numbered(2500, numberMatched=2500))
    layer = tools.import_from_wfs(
        url=site.url("/wfs"),
        layer_name="gradovi",
        maximum_features=1200,
        context=context,
    )
    assert len(read_rows(workspace, layer, "fid")) == 1200
    assert len(asked) == 2
    assert "1200" in warnings(context)[0].replace(",", "")


def test_wfs_without_paging(
    workspace: Workspace, context: RunContext, site: WebServer
) -> None:
    crs = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3765"}}
    asked = _wfs(
        site,
        _capabilities("1.1.0", paging=False),
        GetFeature=lambda _q: _collection(_feature(1, 1, 2), totalFeatures=7, crs=crs),
    )
    layer = tools.import_from_wfs(
        url=site.url("/wfs"), layer_name="Gradovi", context=context
    )
    assert layer.srid == 3765
    assert read_rows(workspace, layer, XY) == approx([(1, 2)])
    assert len(asked) == 1
    assert (asked[0]["typename"], asked[0]["maxfeatures"]) == ("rh:gradovi", "100000")
    assert warnings(context) == ["The service sent 1 of 7 features"]


def test_wfs_that_repeats_itself(context: RunContext, site: WebServer) -> None:
    asked = _wfs(
        site,
        _capabilities(),
        GetFeature=lambda _q: _collection(*(_feature(i) for i in range(1000))),
    )
    tools.import_from_wfs(url=site.url("/wfs"), layer_name="ceste", context=context)
    assert len(asked) == 2
    assert "same features again" in warnings(context)[0]


@pytest.mark.parametrize("srs", ['srsName="urn:ogc:def:crs:EPSG::3765" ', ""])
def test_wfs_with_gml(
    workspace: Workspace, context: RunContext, site: WebServer, srs: str
) -> None:
    _wfs(
        site,
        _capabilities(json_=False),
        GetFeature=Answer(GML.format(srs=srs).encode(), "text/xml"),
        DescribeFeatureType=Answer(SCHEMA, "text/xml"),
    )
    layer = tools.import_from_wfs(
        url=site.url("/wfs"), layer_name="gradovi", context=context
    )
    assert layer.srid == 3765
    assert read_rows(workspace, layer, f"code, n, {XY}") == approx(
        [("00123", 5, 459000, 5074000)]
    )
    assert "The service sent 1 of 9 features" in warnings(context)


ERROR = """<ows:ExceptionReport xmlns:ows="http://www.opengis.net/ows/1.1">
<ows:Exception><ows:ExceptionText>Bad
thing</ows:ExceptionText></ows:Exception></ows:ExceptionReport>"""


@pytest.mark.parametrize("json_", [True, False])
def test_errors_of_a_wfs(context: RunContext, site: WebServer, json_: bool) -> None:
    answer = Answer(ERROR.encode(), "text/xml")
    _wfs(site, _capabilities(json_=json_), GetFeature=answer)
    settings: dict[str, Any] = {"layer_name": "ceste", "context": context}
    with pytest.raises(ToolError, match="with an error: Bad thing"):
        tools.import_from_wfs(url=site.url("/wfs"), **settings)
    for body, message in (
        (ERROR.encode(), "Bad thing"),
        (b"<html/>", "no WFS at this address"),
        (b"not xml", "valid XML"),
        (
            b'<!DOCTYPE a [<!ENTITY b SYSTEM "file:///etc/passwd">]><a>&b;</a>',
            "not acc",
        ),
    ):
        site.routes["/wfs"] = Answer(body, "text/xml")
        with pytest.raises(ToolError, match=message):
            tools.import_from_wfs(url=site.url("/wfs"), **settings)


def test_old_wfs(context: RunContext, site: WebServer) -> None:
    old = b"""<WFS_Capabilities version="1.0.0" xmlns="http://www.opengis.net/wfs">
<Capability><Request><GetFeature><ResultFormat><GML2/></ResultFormat></GetFeature>
</Request></Capability><FeatureTypeList><FeatureType><Name>a</Name><SRS>EPSG:3765</SRS>
</FeatureType></FeatureTypeList></WFS_Capabilities>"""
    service = FeatureService.parse(old)
    assert (service.version, service.types) == ((1, 0, 0), {"a": ""})
    assert (service.systems, service.formats) == ({"a": 3765}, ["GML2"])
    assert service.json_format == ""
    _wfs(site, old)
    with pytest.raises(ToolError, match="too old"):
        tools.import_from_wfs(
            url=site.url("/wfs"), extent=(0, 0, 1, 1), context=context
        )


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("EPSG:3765", 3765),
        ("urn:ogc:def:crs:EPSG::3765", 3765),
        ("urn:x-ogc:def:crs:EPSG:6.9:31275", 31275),
        ("http://www.opengis.net/def/crs/EPSG/0/3765", 3765),
        ("http://www.opengis.net/gml/srs/epsg.xml#4326", 4326),
        ("urn:ogc:def:crs:OGC:1.3:CRS84", 4326),
        ("EPSG:3857+5773", None),
        ("", None),
    ],
)
def test_names_of_systems(name: str, code: int | None) -> None:
    assert _epsg(name) == code
