"""Opening files that are not to be trusted."""

from __future__ import annotations

import contextlib
import http.server
import json
import threading
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from mapviewer import ToolError
from mapviewer.files import (
    FileError,
    FileLimits,
    check_zip,
    input_options,
    layer_argument,
    zip_datasets,
)

from app.utils.gdal_helpers import CommandError, run_command
from conftest import requires_gdal

GML = """<?xml version="1.0"?>
<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs"
 xmlns:gml="http://www.opengis.net/gml" xmlns:t="http://t"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
 xsi:schemaLocation="http://t {url}/wfs?SERVICE=WFS&amp;VERSION=1.0.0&amp;\
REQUEST=DescribeFeatureType&amp;TYPENAME=t:p">
<gml:featureMember><t:p fid="1"><t:code>00123</t:code><t:g>
<gml:Point srsName="EPSG:3765"><gml:coordinates>1,2</gml:coordinates></gml:Point>
</t:g></t:p></gml:featureMember></wfs:FeatureCollection>"""
SCHEMA = """<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
 targetNamespace="http://t"><xs:include schemaLocation="{url}/a.xsd"/></xs:schema>"""


@pytest.fixture
def visits() -> Iterator[tuple[str, list[str]]]:
    """A web server in the local network: its address and the requests it got."""
    paths: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            paths.append(self.path)
            self.send_error(404)

        do_HEAD = do_GET  # noqa: N815

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", paths
    server.shutdown()
    server.server_close()


@requires_gdal
def test_files_cannot_make_gdal_use_the_network(
    tmp_path: Path, visits: tuple[str, list[str]]
) -> None:
    url, paths = visits
    crs = {"type": "link", "properties": {"href": f"{url}/crs", "type": "esriwkt"}}
    feature = {
        "type": "Feature",
        "properties": {},
        "geometry": {"type": "Point", "coordinates": [1, 2]},
    }
    linked = tmp_path / "linked.geojson"
    linked.write_text(
        json.dumps({"type": "FeatureCollection", "crs": crs, "features": [feature]})
    )
    remote = tmp_path / "remote.gml"
    remote.write_text(GML.format(url=url))
    included = tmp_path / "included.gml"
    included.write_text(GML.format(url=url).replace("schemaLocation=", "other="))
    included.with_suffix(".xsd").write_text(SCHEMA.format(url=url))
    files = (linked, remote, included)

    for file in files:
        command = ["ogrinfo", "-json", "-so", *input_options(str(file)), str(file)]
        with contextlib.suppress(CommandError):
            run_command(command)
    # GDAL 3.8 asks for all three addresses if it can.
    assert paths == []


def _zip(path: Path, *names: str) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, b"x")
    return path


def test_names_in_archives(tmp_path: Path) -> None:
    path = _zip(
        tmp_path / "a.zip",
        *("../up.shp", "a/../../up.shp", "/root.shp", "a\\b.shp", ".x.shp", "a\nb.shp"),
        *("inner.zip", "inner.kmz", "deep/čvor.shp", "b.gpkg", "b.vrt", "B.SHP"),
    )
    assert zip_datasets(path, FileLimits()) == ["B.SHP", "deep/čvor.shp", "b.gpkg"]
    assert zip_datasets(path, FileLimits(), (".gpkg",)) == ["b.gpkg"]


def test_limits_of_archives(tmp_path: Path) -> None:
    path = _zip(tmp_path / "a.zip", "a", "b")
    assert len(check_zip(path, FileLimits(2, 2))) == 2
    for limits in (FileLimits(zip_members=1), FileLimits(zip_bytes=1)):
        with pytest.raises(FileError):
            check_zip(path, limits)
    # The app catches one of them, tools the other.
    assert issubclass(FileError, ValueError)
    assert issubclass(FileError, ToolError)


def test_layer_names_are_no_options() -> None:
    assert layer_argument("a - b") == "a - b"
    with pytest.raises(FileError, match="dash"):
        layer_argument("-overwrite")
