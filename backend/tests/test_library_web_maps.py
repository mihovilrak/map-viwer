"""Integration: pictures and cells from map services, with a server in the test.

The server draws a map of its own: red tells the x and green the y of a pixel, so that a
picture shows whether it is at the right place.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np
import pyproj
import pytest
import rasterio
from mapviewer import Raster, RunContext, ToolError, library, tools
from mapviewer.library import web_maps
from mapviewer.postgis import Workspace
from mapviewer.web import WebRules
from rasterio import Affine
from rasterio.io import MemoryFile
from web_server import Answer, WebServer, serve

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning"),
]
library.load()

WORLD = 20037508.342789244
CELL = 1000.0
"""Units of the map for one step of a colour."""
WEB_TOOLS = ("import_from_wms", "import_from_wmts", "import_from_wcs")


@pytest.fixture
def site(workspace: Workspace) -> Iterator[WebServer]:
    with serve() as server:
        workspace.web = server.rules(
            resolve=lambda host, _p: ["10.0.0.1" if "internal" in host else "127.0.0.1"]
        )
        yield server


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def colours(
    box: tuple[float, ...], width: int, height: int, cell: float = CELL
) -> np.ndarray:
    """Return the map in a box as red, green, blue and opacity by row and column."""
    west, south, east, north = box
    x = west + (np.arange(width) + 0.5) * (east - west) / width
    y = north - (np.arange(height) + 0.5) * (north - south) / height
    image = np.zeros((height, width, 4), "uint8")
    image[..., 0] = (np.floor(x / cell) % 256)[None, :]
    image[..., 1] = (np.floor(y / cell) % 256)[:, None]
    image[..., 2:] = 77, 255
    return image


def png(image: np.ndarray) -> bytes:
    order = [2, 1, 0, 3][: image.shape[-1]]
    good, data = cv2.imencode(".png", np.ascontiguousarray(image[..., order]))
    assert good
    return data.tobytes()


def read(raster: Raster) -> tuple[np.ndarray, Any]:
    with rasterio.open(raster.path) as file:
        return np.moveaxis(file.read(), 0, -1), file


def is_right(raster: Raster, cell: float = CELL) -> bool:
    """Whether every pixel has the colour of its place."""
    image, file = read(raster)
    expected = colours(tuple(file.bounds), file.width, file.height, cell)
    # Limits between colours can be off by a rounding of the last digit.
    return bool((image[..., :3] == expected[..., :3]).all(axis=2).mean() > 0.98)


# --- WMS


def wms_document(version: str = "1.3.0", **changes: str) -> bytes:
    new = version == "1.3.0"
    system = "CRS" if new else "SRS"
    if new:
        box = (
            "<EX_GeographicBoundingBox><westBoundLongitude>13</westBoundLongitude>"
            "<eastBoundLongitude>20</eastBoundLongitude><southBoundLatitude>42"
            "</southBoundLatitude><northBoundLatitude>47</northBoundLatitude>"
            "</EX_GeographicBoundingBox>"
        )
    else:
        box = '<LatLonBoundingBox minx="13" miny="42" maxx="20" maxy="47"/>'
    root = "WMS_Capabilities" if new else "WMT_MS_Capabilities"
    space = ' xmlns="http://www.opengis.net/wms"' if new else ""
    doctype = (
        ""
        if new
        else '<!DOCTYPE WMT_MS_Capabilities SYSTEM "http://x.example/a.dtd"'
        " [ <!ELEMENT VendorSpecificCapabilities EMPTY> ]>"
    )
    values = {"formats": "<Format>image/png</Format>", "limits": "", **changes}
    return f"""<?xml version="1.0"?>{doctype}
<{root} version="{version}"{space}>
<Service><Title>t</Title>{values["limits"]}</Service>
<Capability><Request><GetMap>{values["formats"]}</GetMap></Request>
<Layer><Title>All</Title><{system}>EPSG:3857</{system}><{system}>EPSG:4326</{system}>{box}
<Layer><Name>roads</Name><Title>Ceste č</Title><{system}>EPSG:3765</{system}>
<Style><Name>dark</Name><Title>Dark</Title></Style></Layer>
<Layer><Name>rivers</Name><Title>Rijeke</Title></Layer>
</Layer></Capability></{root}>""".encode()


def serve_wms(site: WebServer, document: bytes, **more: Any) -> list[dict[str, str]]:
    """Answer as a map server would; returns the requests for pictures."""
    asked: list[dict[str, str]] = []

    def answer(query: dict[str, str]) -> Answer:
        if query["request"] == "GetCapabilities":
            return Answer(document, "text/xml")
        asked.append(query)
        if "answer" in more:
            return more["answer"]
        box = [float(v) for v in query["bbox"].split(",")]
        if query.get("crs") == "EPSG:4326":
            box = [box[1], box[0], box[3], box[2]]
        cell = 0.01 if "4326" in query.get("crs", query.get("srs", "")) else CELL
        image = colours(tuple(box), int(query["width"]), int(query["height"]), cell)
        return Answer(png(image), "image/png")

    site.routes["/wms"] = answer
    return asked


AREA = (1_700_000.0, 5_500_000.0, 1_800_000.0, 5_550_000.0)


@pytest.mark.parametrize("version", ["1.3.0", "1.1.1"])
def test_wms(context: RunContext, site: WebServer, version: str) -> None:
    asked = serve_wms(site, wms_document(version))
    raster = tools.import_from_wms(
        url=site.url("/wms?map=/a.map&service=WMS&request=x"),
        layer_name="roads",
        extent=AREA,
        width=400,
        context=context,
    )
    image, file = read(raster)
    assert image.shape == (200, 400, 3)
    assert file.crs.to_epsg() == 3857
    assert tuple(file.bounds) == pytest.approx(AREA)
    assert is_right(raster)
    assert raster.name == "Ceste č"
    [query] = asked
    assert (query["version"], query["layers"], query["map"]) == (
        version,
        "roads",
        "/a.map",
    )
    assert "STYLES=&" in site.requests[-1]


def test_wms_in_parts(context: RunContext, site: WebServer) -> None:
    """A service with small pictures is asked several times, without seams."""
    limits = "<MaxWidth>150</MaxWidth><MaxHeight>170</MaxHeight>"
    asked = serve_wms(site, wms_document(limits=limits))
    raster = tools.import_from_wms(
        url=site.url("/wms"),
        layer_name="roads,rivers",
        extent=AREA,
        width=400,
        style="dark",
        context=context,
    )
    assert is_right(raster)
    assert len(asked) == 6
    assert {(q["width"], q["height"]) for q in asked} == {
        *(("150", "150"), ("100", "150"), ("150", "50"), ("100", "50")),
    }
    assert {(q["layers"], q["styles"]) for q in asked} == {("roads,rivers", "dark,")}


def test_wms_in_other_systems(context: RunContext, site: WebServer) -> None:
    """Latitude comes first in EPSG:4326, but only for the new version."""
    for version in ("1.3.0", "1.1.1"):
        asked = serve_wms(site, wms_document(version))
        raster = tools.import_from_wms(
            url=site.url("/wms"),
            layer_name="roads",
            crs=4326,
            width=700,
            context=context,
        )
        image, file = read(raster)
        # Without an extent, the area of the layer: 7 by 5 degrees.
        assert tuple(file.bounds) == pytest.approx((13, 42, 20, 47))
        assert image.shape[:2] == (500, 700)
        assert file.crs.to_epsg() == 4326
        assert is_right(raster, 0.01)
        first = float(asked[-1]["bbox"].split(",")[0])
        assert first == (42 if version == "1.3.0" else 13)
    serve_wms(site, wms_document())
    raster = tools.import_from_wms(
        url=site.url("/wms"),
        layer_name="ceste č",
        crs=3765,
        extent=AREA,
        context=context,
    )
    _, file = read(raster)
    assert file.crs.to_epsg() == 3765
    corner = pyproj.Transformer.from_crs(3857, 3765, always_xy=True).transform(
        *AREA[:2]
    )
    assert file.bounds.left == pytest.approx(corner[0], abs=1500)
    assert is_right(raster)


def test_transparent_pictures(context: RunContext, site: WebServer) -> None:
    image = colours(AREA, 40, 20)
    image[:, :10, 3] = 0
    serve_wms(site, wms_document(), answer=Answer(png(image), "image/png"))
    settings: dict[str, Any] = {
        **{"url": site.url("/wms"), "layer_name": "roads", "extent": AREA, "width": 40},
        "context": context,
    }
    found, _ = read(tools.import_from_wms(**settings))
    assert found.shape == (20, 40, 4)
    assert (found[..., 3] == image[..., 3]).all()
    assert (found[:, 10:, :3] == image[:, 10:, :3]).all()
    # With a colour table, as many servers send it.
    with MemoryFile() as memory:
        with memory.open(
            driver="PNG", width=40, height=20, count=1, dtype="uint8"
        ) as file:
            file.write_colormap(1, {0: (10, 20, 30, 0), 1: (200, 100, 50, 255)})
            file.write(np.repeat([[0, 1]], 20, axis=0).repeat(20, axis=1)[None])
        data = memory.read()
    serve_wms(site, wms_document(), answer=Answer(data, "image/png"))
    found, _ = read(tools.import_from_wms(**settings))
    assert found[3, 30].tolist() == [200, 100, 50, 255]
    assert found[3, 3, 3] == 0
    # Grey pictures.
    serve_wms(
        site, wms_document(), answer=Answer(png(np.full((20, 40, 3), 9, "uint8")))
    )
    found, _ = read(tools.import_from_wms(**settings))
    assert found[3, 3].tolist() == [9, 9, 9]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (
            Answer(
                b'<?xml version="1.0"?><ServiceExceptionReport><ServiceException>'
                b"Layer broken</ServiceException></ServiceExceptionReport>",
                "text/xml",
            ),
            "answered with an error: Layer broken",
        ),
        (Answer(b"<html></html>", "text/html"), "did not answer with a PNG"),
        (Answer(b"GIF89a" + bytes(50), "image/gif"), "did not answer with a PNG"),
        (Answer(b"\x89PNG\r\n\x1a\n" + bytes(50), "image/png"), "damaged picture"),
        (Answer(b"", "image/png"), "did not answer with a PNG"),
        (Answer(status=500), "error 500"),
        (
            Answer(png(np.zeros((9, 9, 3), "uint8")), "image/png"),
            "9 x 9 pixels instead of 40 x 20",
        ),
    ],
)
def test_wrong_pictures(
    context: RunContext, site: WebServer, answer: Answer, message: str
) -> None:
    serve_wms(site, wms_document(), answer=answer)
    with pytest.raises(ToolError, match=message):
        tools.import_from_wms(
            url=site.url("/wms"),
            layer_name="roads",
            extent=AREA,
            width=40,
            context=context,
        )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"layer_name": ""}, "Choose a layer: roads, rivers"),
        ({"layer_name": "x"}, 'no layer "x"; choose one of: roads, rivers'),
        ({"crs": 32633}, "does not offer 32633; choose one of: EPSG:3857, EPSG:4326"),
        ({"crs": "nonsense"}, "Enter the EPSG code"),
        ({"style": "x"}, 'no style "x"; choose one of: dark'),
        ({"extent": (5, 5, 5, 9)}, "extent has no area"),
        ({"width": 10_000}, "choose a smaller width"),
    ],
)
def test_wms_settings(
    context: RunContext, site: WebServer, settings: Any, message: str
) -> None:
    serve_wms(site, wms_document())
    with pytest.raises(ToolError, match=message):
        tools.import_from_wms(
            **{"url": site.url("/wms"), "layer_name": "roads", **settings},
            context=context,
        )


def test_far_extent(context: RunContext, site: WebServer) -> None:
    serve_wms(site, wms_document())
    tools.import_from_wms(
        url=site.url("/wms"),
        layer_name="roads",
        extent=(0, 0, 1000, 1000),
        width=10,
        context=context,
    )
    assert "outside of the area of the layer" in log(context)


@pytest.mark.parametrize(
    "document",
    [
        b'<!DOCTYPE x [<!ENTITY a "b">]><WMS_Capabilities/>',
        b'<!DOCTYPE WMT_MS_Capabilities [<!ELEMENT a ANY><!ENTITY b SYSTEM "file:///etc/'
        b'passwd">]><WMT_MS_Capabilities version="1.1.1"/>',
        b"<!DOCTYPE " + b"[<!ELEMENT a>" * 5000,
    ],
)
def test_hostile_documents(
    context: RunContext, site: WebServer, document: bytes
) -> None:
    site.routes["/wms"] = Answer(document, "text/xml")
    with pytest.raises(ToolError, match=r"not accepted|valid XML"):
        tools.import_from_wms(url=site.url("/wms"), context=context)


# --- WMTS

DEGREES_SET = """<TileMatrixSet><ows:Identifier>degrees</ows:Identifier>
<ows:SupportedCRS>urn:ogc:def:crs:EPSG::4326</ows:SupportedCRS>
<TileMatrix><ows:Identifier>d6</ows:Identifier>
<ScaleDenominator>4367830.187</ScaleDenominator>
<TopLeftCorner>90.0 -180.0</TopLeftCorner>
<TileWidth>256</TileWidth><TileHeight>256</TileHeight>
<MatrixWidth>128</MatrixWidth><MatrixHeight>64</MatrixHeight></TileMatrix>
</TileMatrixSet>"""


def web_set(levels: range = range(12)) -> str:
    matrices = "".join(
        f"<TileMatrix><ows:Identifier>m{z}</ows:Identifier><ScaleDenominator>"
        f"{2 * WORLD / 256 / 2**z / 0.00028!r}</ScaleDenominator>"
        f"<TopLeftCorner>{-WORLD!r} {WORLD!r}</TopLeftCorner><TileWidth>256</TileWidth>"
        f"<TileHeight>256</TileHeight><MatrixWidth>{2**z}</MatrixWidth>"
        f"<MatrixHeight>{2**z}</MatrixHeight></TileMatrix>"
        for z in levels
    )
    return (
        "<TileMatrixSet><ows:Identifier>web</ows:Identifier><ows:SupportedCRS>"
        f"urn:ogc:def:crs:EPSG::3857</ows:SupportedCRS>{matrices}</TileMatrixSet>"
    )


def wmts_document(
    template: str = "", sets: tuple[str, ...] = ("degrees", "web")
) -> bytes:
    links = "".join(
        f"<TileMatrixSetLink><TileMatrixSet>{s}</TileMatrixSet></TileMatrixSetLink>"
        for s in sets
    )
    resource = (
        f'<ResourceURL format="image/png" resourceType="tile" template="{template}"/>'
        if template
        else ""
    )
    return f"""<?xml version="1.0"?><Capabilities version="1.0.0"
 xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1">
<Contents><Layer><ows:Title>Karta</ows:Title><ows:WGS84BoundingBox>
<ows:LowerCorner>13 42</ows:LowerCorner><ows:UpperCorner>20 47</ows:UpperCorner>
</ows:WGS84BoundingBox><ows:Identifier>map</ows:Identifier>
<Style><ows:Identifier>other</ows:Identifier></Style>
<Style isDefault="true"><ows:Identifier>usual</ows:Identifier></Style>
<Format>image/jpeg</Format><Format>image/png</Format>{links}{resource}</Layer>
{DEGREES_SET}{web_set()}</Contents></Capabilities>""".encode()


def web_tile(zoom: int, column: int, row: int) -> Answer:
    size = 2 * WORLD / 2**zoom
    west, north = column * size - WORLD, WORLD - row * size
    return Answer(png(colours((west, north - size, west + size, north), 256, 256)))


def serve_wmts(site: WebServer, document: bytes) -> list[dict[str, str]]:
    asked: list[dict[str, str]] = []

    def answer(query: dict[str, str]) -> Answer:
        if query["request"] == "GetCapabilities":
            return Answer(document, "text/xml")
        asked.append(query)
        column, row = int(query["tilecol"]), int(query["tilerow"])
        if query["tilematrixset"] == "web":
            return web_tile(int(query["tilematrix"][1:]), column, row)
        size = 360 / 128
        west, north = column * size - 180, 90 - row * size
        box = (west, north - size, west + size, north)
        return Answer(png(colours(box, 256, 256, 0.02)))

    site.routes["/wmts"] = answer
    return asked


def test_wmts(context: RunContext, site: WebServer) -> None:
    asked = serve_wmts(site, wmts_document())
    raster = tools.import_from_wmts(
        url=site.url("/wmts?key=a"), extent=AREA, width=300, context=context
    )
    image, file = read(raster)
    # 100 km in at least 300 pixels: 305.7 m at zoom level 9.
    size = 2 * WORLD / 256 / 2**9
    assert file.transform.a == pytest.approx(size)
    assert image.shape[1] in (328, 329)
    assert file.crs.to_epsg() == 3857
    box = file.bounds
    assert box.left <= AREA[0] < box.left + size
    assert box.right - size < AREA[2] <= box.right
    assert box.top - size < AREA[3] <= box.top
    assert is_right(raster)
    assert {(q["layer"], q["style"], q["format"], q["key"]) for q in asked} == {
        ("map", "usual", "image/png", "a")
    }
    assert {q["tilematrix"] for q in asked} == {"m9"}
    assert raster.name == "Karta"


def test_wmts_with_addresses(context: RunContext, site: WebServer) -> None:
    """Tiles at the addresses of the document, also below the one of the service."""
    template = (
        "/tiles/{Layer}/{style}/{TileMatrixSet}/{TileMatrix}/{TileRow}/{TileCol}.png"
    )
    site.routes["/caps.xml"] = Answer(wmts_document(template), "text/xml")
    for column in range(270, 290):
        for row in range(180, 200):
            site.routes[f"/tiles/map/usual/web/m9/{row}/{column}.png"] = web_tile(
                9, column, row
            )
    raster = tools.import_from_wmts(
        url=site.url("/caps.xml"), extent=AREA, width=300, context=context
    )
    assert is_right(raster)
    outside = wmts_document("http://internal.example/{TileMatrix}/{TileRow}/{TileCol}")
    site.routes["/caps.xml"] = Answer(outside, "text/xml")
    with pytest.raises(ToolError, match=r"internal\.example cannot be used"):
        tools.import_from_wmts(url=site.url("/caps.xml"), extent=AREA, context=context)


def test_wmts_in_degrees(context: RunContext, site: WebServer) -> None:
    """Only one set, whose corners have the latitude first."""
    serve_wmts(site, wmts_document(sets=("degrees",)))
    raster = tools.import_from_wmts(url=site.url("/wmts"), width=300, context=context)
    _, file = read(raster)
    assert file.crs.to_epsg() == 4326
    size = 360 / 128 / 256
    assert file.transform.a == pytest.approx(size, rel=1e-6)
    assert tuple(file.bounds) == pytest.approx((13, 42, 20, 47), abs=2 * size)
    assert is_right(raster, 0.02)


def test_ordinary_tiles(context: RunContext, site: WebServer) -> None:
    for column in range(270, 290):
        for row in range(180, 200):
            site.routes[f"/osm/9/{column}/{row}.png"] = web_tile(9, column, row)
    url = site.url("/osm/{z}/{X}/{y}.png")
    raster = tools.import_from_wmts(url=url, extent=AREA, width=300, context=context)
    assert is_right(raster)
    # A tile that is not there stays empty.
    size = 2 * WORLD / 2**9
    column, row = (int((v + WORLD) // size) for v in (AREA[0], -AREA[3]))
    del site.routes[f"/osm/9/{column}/{row}.png"]
    raster = tools.import_from_wmts(url=url, extent=AREA, width=300, context=context)
    image, _ = read(raster)
    assert image.shape[2] == 4
    assert image[0, 0, 3] == 0
    assert image[-1, -1, 3] == 255
    assert "does not have 1 of the tiles" in log(context)
    site.routes.clear()
    with pytest.raises(ToolError, match="error 404"):
        tools.import_from_wmts(url=url, extent=AREA, width=300, context=context)


@pytest.mark.parametrize(
    ("url", "settings", "message"),
    [
        ("/wmts", {"layer_name": "x"}, 'no layer "x"; choose one of: map'),
        ("/wmts", {"width": 10_000}, "tiles; choose a smaller width"),
        ("/tiles/{z}/{x}.png", {}, "also needs {x} and {y}"),
        ("/none", {}, "error 404"),
    ],
)
def test_wmts_settings(
    context: RunContext, site: WebServer, url: str, settings: Any, message: str
) -> None:
    serve_wmts(site, wmts_document())
    with pytest.raises(ToolError, match=re.escape(message)):
        tools.import_from_wmts(url=site.url(url), **settings, context=context)


def test_strange_levels() -> None:
    """Numbers that make no sense are left out."""
    broken = web_set(range(3)).replace("<TileWidth>256", "<TileWidth>999999", 1)
    document = wmts_document(sets=("web",)).replace(web_set().encode(), broken.encode())
    service = web_maps.TileService.parse(document)
    assert [m.name for m in service.sets["web"][1]] == ["m1", "m2"]


# --- WCS


def geotiff(
    box: tuple[float, ...], width: int, height: int, crs: int
) -> tuple[bytes, np.ndarray]:
    """Return heights that rise to the north-east, as a file and as cells."""
    west, south, east, north = box
    x = west + (np.arange(width) + 0.5) * (east - west) / width
    y = north - (np.arange(height) + 0.5) * (north - south) / height
    cells = (x[None, :] + 2 * y[:, None]).astype("float64")
    transform = Affine(
        *((east - west) / width, 0, west, 0, -(north - south) / height, north)
    )
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=width,
            height=height,
            count=1,
            dtype="float64",
            crs=f"EPSG:{crs}",
            transform=transform,
        ) as file:
            file.write(cells[None])
        return memory.read(), cells


WCS_2 = b"""<wcs:Capabilities version="2.0.1" xmlns:wcs="http://www.opengis.net/wcs/2.0">
<wcs:Contents><wcs:CoverageSummary><wcs:CoverageId>dem</wcs:CoverageId>
</wcs:CoverageSummary><wcs:CoverageSummary><wcs:CoverageId>slope</wcs:CoverageId>
</wcs:CoverageSummary></wcs:Contents></wcs:Capabilities>"""


def describe(code: int, labels: str, low: str, high: str) -> bytes:
    return f"""<wcs:CoverageDescriptions xmlns:wcs="http://www.opengis.net/wcs/2.0"
 xmlns:gml="http://www.opengis.net/gml/3.2"><wcs:CoverageDescription><gml:boundedBy>
<gml:Envelope srsName="http://www.opengis.net/def/crs/EPSG/0/{code}"
 axisLabels="{labels}">
<gml:lowerCorner>{low}</gml:lowerCorner><gml:upperCorner>{high}</gml:upperCorner>
</gml:Envelope></gml:boundedBy></wcs:CoverageDescription></wcs:CoverageDescriptions>
""".encode()


def serve_wcs(site: WebServer, documents: dict[str, bytes], data: Any) -> None:
    site.routes["/wcs"] = lambda query: (
        Answer(documents[query["request"]], "text/xml")
        if query["request"] in documents
        else (data if isinstance(data, Answer) else Answer(data, "image/tiff"))
    )


def test_wcs(context: RunContext, site: WebServer) -> None:
    whole = (500_000.0, 5_000_000.0, 500_900.0, 5_000_600.0)
    data, cells = geotiff(whole, 90, 60, 3765)
    documents = {
        "GetCapabilities": WCS_2,
        "DescribeCoverage": describe(3765, "E N", "500000 5000000", "500900 5000600"),
    }
    serve_wcs(site, documents, data)
    url = site.url("/wcs?service=WCS&coverageid=old")
    raster = tools.import_from_wcs(url=url, coverage="dem", context=context)
    with rasterio.open(raster.path) as file:
        assert (file.read(1) == cells).all()
        assert file.crs.to_epsg() == 3765
        assert tuple(file.bounds) == whole
    assert raster.name == "dem"
    assert "COVERAGEID=dem" in site.requests[-1]
    assert "SUBSET" not in site.requests[-1]
    # A part, in the system and with the axes of the service.
    move = pyproj.Transformer.from_crs(3765, 3857, always_xy=True)
    corners = move.transform_bounds(500_300, 5_000_200, 600_000, 5_000_400)
    tools.import_from_wcs(
        url=url, coverage="dem", extent=corners, width=30, context=context
    )
    request = site.requests[-1]
    found = {
        label: [float(v) for v in numbers.split(",")]
        for label, numbers in re.findall(r"SUBSET=(\w)\(([^)]*)\)", request)
    }
    assert found["E"][0] == pytest.approx(500_300, abs=60)
    assert found["E"][1] == 500_900  # cut to the raster
    size = re.search(r"SCALESIZE=E\((\d+)\),N\((\d+)\)", request)
    assert size
    assert int(size[1]) == 30
    ratio = (found["N"][1] - found["N"][0]) / (found["E"][1] - found["E"][0])
    assert int(size[2]) == pytest.approx(30 * ratio, abs=1)


def test_wcs_with_north_first(context: RunContext, site: WebServer) -> None:
    data, cells = geotiff((13, 42, 20, 47), 70, 50, 4326)
    documents = {
        "GetCapabilities": WCS_2,
        "DescribeCoverage": describe(4326, "Lat Long", "42 13", "47 20"),
    }
    serve_wcs(site, documents, data)
    raster = tools.import_from_wcs(
        url=site.url("/wcs"), coverage="dem", extent=AREA, context=context
    )
    request = site.requests[-1]
    west, south = (AREA[0] / WORLD * 180, 44.25)
    found = dict(re.findall(r"SUBSET=(\w+)\(([-\d.]+),", request))
    assert float(found["Long"]) == pytest.approx(west)
    assert float(found["Lat"]) == pytest.approx(south, abs=0.05)
    with rasterio.open(raster.path) as file:
        assert (file.read(1) == cells).all()


OLD = b"""<WCS_Capabilities version="1.0.0" xmlns="http://www.opengis.net/wcs">
<ContentMetadata><CoverageOfferingBrief><name>dem</name><label>Heights</label>
</CoverageOfferingBrief></ContentMetadata></WCS_Capabilities>"""
OLD_DESCRIPTION = b"""<CoverageDescription version="1.0.0"
 xmlns="http://www.opengis.net/wcs" xmlns:gml="http://www.opengis.net/gml">
<CoverageOffering><name>dem</name><lonLatEnvelope><gml:pos>13 42</gml:pos>
<gml:pos>20 47</gml:pos></lonLatEnvelope><supportedCRSs><requestResponseCRSs>EPSG:4326
EPSG:3765</requestResponseCRSs></supportedCRSs><supportedFormats><formats>PNG</formats>
<formats>GeoTIFF_Float</formats></supportedFormats></CoverageOffering>
</CoverageDescription>"""


def test_old_wcs(context: RunContext, site: WebServer) -> None:
    data, cells = geotiff((0, 0, 300, 200), 30, 20, 3765)
    documents = {"GetCapabilities": OLD, "DescribeCoverage": OLD_DESCRIPTION}
    serve_wcs(site, documents, data)
    raster = tools.import_from_wcs(
        url=site.url("/wcs"), extent=AREA, width=300, context=context
    )
    with rasterio.open(raster.path) as file:
        assert (file.read(1) == cells).all()
    request = site.requests[-1]
    assert "CRS=EPSG:3765" in request
    assert "FORMAT=GeoTIFF_Float" in request
    assert "WIDTH=300" in request
    box = [float(v) for v in request.partition("BBOX=")[2].split(",")]
    expected = pyproj.Transformer.from_crs(3857, 3765, always_xy=True).transform_bounds(
        *AREA, densify_pts=21
    )
    assert box == pytest.approx(expected, abs=0.01)
    height = re.search(r"HEIGHT=(\d+)", request)
    assert height
    ratio = (box[3] - box[1]) / (box[2] - box[0])
    assert int(height[1]) == round(300 * ratio)


@pytest.mark.parametrize(
    ("documents", "data", "settings", "message"),
    [
        ({"GetCapabilities": WCS_2}, b"", {"coverage": ""}, "Choose a coverage: dem"),
        (
            {"GetCapabilities": WCS_2.replace(b"2.0.1", b"1.1.1")},
            *(b"", {}, "only has version 1.1.1"),
        ),
        ({"GetCapabilities": b"<html/>"}, b"", {}, "There is no WCS"),
        ({}, b"II*\0" + bytes(50), {}, "cannot be read"),
        ({}, b"\x89PNG", {}, "did not answer with a GeoTIFF"),
        (
            {},
            b"<ExceptionReport><Exception><ExceptionText>Too large</ExceptionText>"
            b"</Exception></ExceptionReport>",
            {},
            "answered with an error: Too large",
        ),
        ({}, b"", {"extent": (0, 0, 10, 10)}, "outside of the raster"),
        ({}, b"", {"width": 20_000}, "choose a smaller width"),
        (
            {"DescribeCoverage": describe(3765, "E N t", "0 0 0", "1 1 1")},
            *(b"", {}, "Only rasters with two axes"),
        ),
        (
            {"DescribeCoverage": b"<CoverageDescriptions/>"},
            *(b"", {}, "does not say which coordinate system"),
        ),
    ],
)
def test_wcs_errors(
    context: RunContext,
    site: WebServer,
    documents: dict[str, bytes],
    data: bytes,
    settings: Any,
    message: str,
) -> None:
    usual = {
        "GetCapabilities": WCS_2,
        "DescribeCoverage": describe(3765, "E N", "500000 5000000", "500900 5000600"),
    }
    serve_wcs(site, usual | documents, data)
    with pytest.raises(ToolError, match=message):
        tools.import_from_wcs(
            url=site.url("/wcs"), **{"coverage": "dem", **settings}, context=context
        )


# --- all of them


@pytest.mark.parametrize("tool", WEB_TOOLS)
@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://127.0.0.1/a", "no such public web server"),
        ("http://169.254.169.254/latest/", "no such public web server"),
        ("file:///etc/passwd", "must start with"),
        ("https://a:b@example.com/", "user name or password"),
        ("", "must start with"),
    ],
)
def test_addresses_are_checked(
    workspace: Workspace, context: RunContext, tool: str, url: str, message: str
) -> None:
    workspace.web = WebRules()
    with pytest.raises(ToolError, match=message):
        tools[tool](url=url, context=context)


def test_tiles_in_the_network(workspace: Workspace, context: RunContext) -> None:
    workspace.web = WebRules()
    for url in ("http://127.0.0.1/{z}/{x}/{y}", "file:///{z}/{x}/{y}"):
        with pytest.raises(
            ToolError, match=r"no such public web server|must start with"
        ):
            tools.import_from_wmts(url=url, extent=AREA, context=context)


@pytest.mark.parametrize("tool", WEB_TOOLS)
def test_other_pages(context: RunContext, site: WebServer, tool: str) -> None:
    site.routes["/page"] = Answer(b"<html><body/></html>", "text/html")
    with pytest.raises(ToolError, match="There is no W"):
        tools[tool](url=site.url("/page"), context=context)
    site.routes["/page"] = Answer(b"hello", "text/plain")
    with pytest.raises(ToolError, match="valid XML"):
        tools[tool](url=site.url("/page"), context=context)
