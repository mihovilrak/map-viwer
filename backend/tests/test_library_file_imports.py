"""Integration: layers, tables and rasters from files."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from mapviewer import File, Report, RunContext, Table, ToolError, library, tools
from mapviewer.files import FileLimits
from mapviewer.postgis import Workspace
from rasterio.transform import from_origin

from conftest import TESTDATA_DIR, approx, read_rows

pytestmark = pytest.mark.integration
library.load()

XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
SHAPEFILE = TESTDATA_DIR / "sample_shapefile.zip"


def warnings(context: RunContext) -> list[str]:
    return [e.message for e in context.entries if e.level == "warning"]


def names(workspace: Workspace, data: Table) -> list[str]:
    return [c.name for c in workspace.columns(data)]


def types(workspace: Workspace, data: Table) -> dict[str, str]:
    return {c.name: c.kind for c in workspace.columns(data)}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Folder for uploads, apart from the one of the workspace."""
    path = tmp_path / "in put"
    path.mkdir()
    return path


def _write(path: Path, text: str, encoding: str = "utf-8") -> File:
    path.write_bytes(text.encode(encoding))
    return File(path, path.name)


def _feature(geometry: Any, **properties: Any) -> dict[str, Any]:
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def _geojson(path: Path, *features: dict[str, Any], **more: Any) -> File:
    data = {"type": "FeatureCollection", "features": features, **more}
    return _write(path, json.dumps(data))


def _point(x: float, y: float, *z: float) -> dict[str, Any]:
    return {"type": "Point", "coordinates": [x, y, *z]}


def _ogr(*args: object) -> None:
    subprocess.run(["ogr2ogr", *map(str, args)], check=True, capture_output=True)


# --- vector files

ENCODED = [
    ("UTF-8", "utf-8", "Čakovec ж"),
    ("Windows-1250", "cp1250", "Čakovec ž ű"),
    ("Windows-1252", "cp1252", "Façade ÷ €"),
    ("ISO-8859-2", "iso8859-2", "Čakovec ž ű"),
]


def test_values_stay_as_they_are(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    file = _geojson(
        folder / "mjesta.geojson",
        _feature(
            _point(18.7, 45.1), Šifra="00123", n=1.5, fid="a", geom=7, d="2026-01-02"
        ),
        _feature(None, Šifra="Čazma ž", n=None, fid=None, geom=None, d=None),
        _feature({"type": "LineString", "coordinates": [[1, 2], [3, 4]]}, Šifra=""),
    )
    layer = tools.import_vector_file(file, context=context)
    assert (layer.name, layer.srid, layer.geom_type) == ("mjesta", 4326, "Geometry")
    assert names(workspace, layer) == ["Šifra", "n", "fid_1", "geom_1", "d"]
    assert read_rows(
        workspace, layer, '"Šifra", n, fid_1, geom_1, d::text, GeometryType(geom)'
    ) == [
        ("00123", 1.5, "a", 7, "2026-01-02", "MULTIPOINT"),
        ("Čazma ž", None, None, None, None, None),
        ("", None, None, None, None, "MULTILINESTRING"),
    ]
    assert context.entries[-1].message == "3 features were imported"


def test_choose_layer_and_fields(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    path = folder / "a.gpkg"
    one = _geojson(folder / "one.geojson", _feature(_point(1, 2), a=1, b=2))
    two = _geojson(folder / "two.geojson", _feature(_point(3, 4), c="x", d="y"))
    table = _write(folder / "t.csv", "k,v\n1,00x\n")
    _ogr("-f", "GPKG", path, one.path, "-nln", "Prvi sloj")
    _ogr("-f", "GPKG", "-update", path, two.path, "-nln", "drugi")
    _ogr("-f", "GPKG", "-update", path, table.path, "-nln", "popis")
    file = File(path, "a.gpkg")

    layer = tools.import_vector_file(file, context=context)
    assert (layer.name, names(workspace, layer)) == ("Prvi sloj", ["a", "b"])
    layer = tools.import_vector_file(
        file, layer_name="drugi", fields="d", context=context
    )
    assert (layer.name, names(workspace, layer)) == ("drugi", ["d"])
    assert layer.geom_type == "MultiPoint"
    with pytest.raises(ToolError, match='no layer "x" in the file, but: Prvi sloj, dr'):
        tools.import_vector_file(file, layer_name="x", context=context)
    with pytest.raises(ToolError, match='no field "z"'):
        tools.import_vector_file(file, fields="z", context=context)
    with pytest.raises(ToolError, match="Import table"):
        tools.import_vector_file(file, layer_name="popis", context=context)
    with pytest.raises(ToolError, match="Import vector file"):
        tools.import_table(file, sheet="drugi", context=context)
    rows = tools.import_table(file, context=context)
    assert rows.name == "popis"
    assert read_rows(workspace, rows, "k::text, v") == [("1", "00x")]


def test_coordinate_systems(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    source = _geojson(folder / "p.geojson", _feature(_point(500000, 5000000), a=1))
    # GeoJSON means degrees, unless it says otherwise.
    with pytest.raises(ToolError, match="not degrees"):
        tools.import_vector_file(source, context=context)
    layer = tools.import_vector_file(source, crs="EPSG:3765", context=context)
    assert layer.srid == 3765
    assert read_rows(workspace, layer, XY) == approx([(500000, 5000000)])

    path = folder / "without.gpkg"
    _ogr("-f", "GPKG", "-a_srs", "", path, source.path)
    # As GDAL 3.9 and later read it, or as earlier versions do.
    unknown = File(path, "without.gpkg")
    layer = tools.import_vector_file(unknown, crs=3765, context=context)
    assert layer.srid == 3765
    with pytest.raises(ToolError, match="not known"):
        tools.import_vector_file(unknown, crs=99, context=context)

    shape = folder / "shp"
    shape.mkdir()
    _ogr("-f", "ESRI Shapefile", "-a_srs", "", shape / "a.shp", source.path)
    archive = folder / "a.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for part in shape.iterdir():
            if part.suffix != ".prj":
                zipped.write(part, part.name)
    with pytest.raises(ToolError, match="does not say which coordinate system"):
        tools.import_vector_file(File(archive), context=context)
    assert tools.import_vector_file(File(archive), crs=3765, context=context)


def test_encoding_of_shapefiles(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    source = _geojson(folder / "p.geojson", _feature(_point(16, 45), grad="Čakovec ž"))
    main = folder / "a.shp"
    _ogr("-f", "ESRI Shapefile", "-lco", "ENCODING=CP1250", main, source.path)
    archive = folder / "a.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for suffix in (".shp", ".shx", ".dbf", ".prj"):  # without .cpg
            zipped.write(main.with_suffix(suffix), f"podaci č/a{suffix}")
    settings: dict[str, Any] = {"encoding": "Windows-1250", "context": context}
    layer = tools.import_vector_file(File(archive), **settings)
    assert read_rows(workspace, layer, "grad") == [("Čakovec ž",)]
    with pytest.raises(ToolError, match="only be chosen for Shapefiles"):
        tools.import_vector_file(source, **settings)


@pytest.mark.parametrize(("encoding", "codec", "text"), ENCODED[1:])
def test_other_encodings_of_shapefiles(
    workspace: Workspace,
    context: RunContext,
    folder: Path,
    encoding: str,
    codec: str,
    text: str,
) -> None:
    source = _geojson(folder / "p.geojson", _feature(_point(16, 45), t=text))
    main = folder / "a.shp"
    name = codec.upper().replace("ISO8859", "ISO-8859")
    _ogr("-f", "ESRI Shapefile", "-lco", f"ENCODING={name}", main, source.path)
    main.with_suffix(".cpg").unlink(missing_ok=True)
    # The table says itself which encoding it has, at byte 29.
    table = main.with_suffix(".dbf")
    data = bytearray(table.read_bytes())
    data[29] = 0
    table.write_bytes(data)
    assert text.encode(codec) in data
    archive = folder / "a.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for suffix in (".shp", ".shx", ".dbf", ".prj"):
            zipped.write(main.with_suffix(suffix), f"a{suffix}")
    layer = tools.import_vector_file(File(archive), encoding=encoding, context=context)
    assert read_rows(workspace, layer, "t") == [(text,)]


def test_archives(context: RunContext, workspace: Workspace, folder: Path) -> None:
    path = folder / "a.zip"
    for name in ("x", "y"):
        source = _geojson(folder / f"{name}.geojson", _feature(_point(1, 2), v=name))
        _ogr("-f", "GPKG", folder / f"{name}.gpkg", source.path, "-nln", "roads")
    with zipfile.ZipFile(path, "w") as archive:
        archive.write(folder / "x.gpkg", "x.gpkg")
        archive.write(folder / "y.gpkg", "deep/y.gpkg")
        archive.writestr("inner.zip", b"")
    layer = tools.import_vector_file(
        File(path), layer_name="deep/y.gpkg/roads", context=context
    )
    assert read_rows(workspace, layer, "v") == [("y",)]

    workspace.limits = FileLimits(zip_members=2)
    with pytest.raises(ToolError, match="more than 2 files"):
        tools.import_vector_file(File(path), context=context)
    with pytest.raises(ToolError, match="more than 2 files"):
        tools.list_layers_in_file(File(path), context=context)


def test_unknown_heights_in_a_file(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    """QGIS writes NaN for them, and such points would not be found on the map."""
    source = _write(
        folder / "a.csv",
        'WKT\n"LINESTRING Z (459000 5074000 nan, 459100 5074000 5)"\n',
    )
    path = folder / "a.gpkg"
    options = ("-a_srs", "EPSG:3765", "-oo", "GEOM_POSSIBLE_NAMES=WKT")
    _ogr("-f", "GPKG", path, source.path, *options, "-nlt", "LINESTRINGZ")
    layer = tools.import_vector_file(File(path), context=context)
    columns = "ST_ZMin(geom), ST_ZMax(geom), ST_XMin(ST_Transform(geom, 3857))"
    assert read_rows(workspace, layer, columns) == [
        (5, 5, pytest.approx(1778052, abs=1))
    ]


def test_empty_and_long_names(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    long = "duljina" * 12
    file = _geojson(
        folder / "a.geojson",
        _feature(_point(1, 2), **{long: 1, "a%b": 3, 'q"q': 4}),
    )
    layer = tools.import_vector_file(file, context=context)
    assert names(workspace, layer) == [long[:63], "a%b", 'q"q']
    assert read_rows(workspace, layer, '"a%b"') == [(3,)]
    same = _geojson(
        folder / "b.geojson", _feature(_point(1, 2), **{long: 1, long + "x": 2})
    )
    with pytest.raises(ToolError, match="same first 63"):
        tools.import_vector_file(same, context=context)
    empty = tools.import_vector_file(_geojson(folder / "e.geojson"), context=context)
    assert read_rows(workspace, empty, "fid") == []


@pytest.mark.parametrize(
    ("name", "content"),
    [
        (
            "a.geojson",
            "<OGRVRTDataSource><OGRVRTLayer name='a'><SrcDataSource>{secret}"
            "</SrcDataSource></OGRVRTLayer></OGRVRTDataSource>",
        ),
        (
            "a.gml",
            '<!DOCTYPE x [<!ENTITY e SYSTEM "file://{secret}">]><x><a>&e;</a></x>',
        ),
        ("a.vrt", "<OGRVRTDataSource/>"),
        ("a.gpkg", "PG:dbname=gis"),
    ],
)
def test_hostile_files(
    context: RunContext, folder: Path, name: str, content: str
) -> None:
    secret = folder / "secret.geojson"
    secret.write_bytes((TESTDATA_DIR / "sample.geojson").read_bytes())
    file = _write(folder / name, content.format(secret=secret))
    for tool in (tools.import_vector_file, tools.list_layers_in_file):
        with pytest.raises(ToolError) as error:
            tool(file, context=context)
        assert str(folder) not in str(error.value)


def test_entities_are_not_read(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    secret = folder / "secret.txt"
    secret.write_text("hunter2")
    gpx = (
        f'<!DOCTYPE gpx [<!ENTITY e SYSTEM "file://{secret}">]>'
        '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">'
        '<wpt lat="45" lon="16"><name>a&e;b</name></wpt></gpx>'
    )
    try:
        layer = tools.import_gpx(
            _write(folder / "a.gpx", gpx), content="waypoints", context=context
        )
    except ToolError:
        return
    assert "hunter2" not in str(read_rows(workspace, layer, "t::text"))


# --- tables


def test_csv_with_coordinates(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    text = "Izvoz 2026\n\nNaziv;kod;Lon;LAT;geom\nŽepče;00123;18,03;44,42;a\nB;7;;;b\n"
    file = _write(folder / "Mjesta.csv", text, "cp1250")
    layer = tools.import_csv_with_coordinates(file, skip_lines=1, context=context)
    assert (layer.name, layer.srid, layer.geom_type) == ("Mjesta", 4326, "MultiPoint")
    assert read_rows(workspace, layer, f'"Naziv", kod, geom_1, {XY}') == approx(
        [("Žepče", "00123", "a", 18.03, 44.42)]
    )
    assert warnings(context) == [
        "1 rows were left out: a coordinate is missing or not a number"
    ]


def test_chosen_columns(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    file = _write(folder / "a.txt", "a|b|h\n459000|5074000|12.5\n")
    layer = tools.import_csv_with_coordinates(
        file, x_field="a", y_field="b", z_field="h", crs=3765, context=context
    )
    assert read_rows(workspace, layer, f"{XY}, ST_ZMin(geom), h") == approx(
        [(459000, 5074000, 12.5, 12.5)]
    )
    for settings, message in (
        ({"x_field": "a"}, "both the X and the Y"),
        ({"x_field": "a", "y_field": "c"}, 'no column "c" in the file, but: a, b, h'),
        ({"x_field": "a", "y_field": "b", "wkt_field": "h"}, "either"),
        ({}, "were not found; choose them from: a, b, h"),
        ({"x_field": "a", "y_field": "b"}, "not degrees"),
        ({"x_field": "a", "y_field": "b", "encoding": "UTF-8", "delimiter": "tab"}, ""),
    ):
        with pytest.raises(ToolError, match=message):
            tools.import_csv_with_coordinates(file, context=context, **settings)


def test_shapes_as_text(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    file = _write(
        folder / "a.csv",
        'WKT,name\n"POLYGON((0 0, 1 0, 1 1, 0 0))",a\n"LINESTRING(0 0, 1 1)",b\n,c\n',
    )
    layer = tools.import_csv_with_coordinates(file, crs=3765, context=context)
    assert (layer.name, layer.srid) == ("a", 3765)
    assert read_rows(workspace, layer, "name, GeometryType(geom)") == [
        ("a", "POLYGON"),
        ("b", "LINESTRING"),
    ]


def test_tables(workspace: Workspace, context: RunContext, folder: Path) -> None:
    file = _write(folder / "a.csv", "kod,n,d\n00123,1,2026-01-02\n7,,\n")
    table = tools.import_table(file, context=context)
    assert type(table) is Table
    assert types(workspace, table) == {"kod": "text", "n": "number", "d": "date"}
    text = tools.import_table(file, everything_as_text=True, context=context)
    assert set(types(workspace, text).values()) == {"text"}
    assert read_rows(workspace, text, "kod, n, d") == [
        ("00123", "1", "2026-01-02"),
        ("7", None, None),
    ]
    one = tools.import_table(file, delimiter="semicolon", context=context)
    assert names(workspace, one) == ["kod,n,d"]
    with pytest.raises(ToolError, match="encoding"):
        tools.import_table(
            _write(folder / "b.csv", "č\nž\n", "cp1250"),
            encoding="UTF-8",
            context=context,
        )
    with pytest.raises(ToolError, match="no sheets"):
        tools.import_table(file, sheet="x", context=context)


@pytest.mark.parametrize(("encoding", "codec", "text"), ENCODED)
def test_encodings(
    workspace: Workspace,
    context: RunContext,
    folder: Path,
    encoding: str,
    codec: str,
    text: str,
) -> None:
    file = _write(folder / "a.csv", f"x;y;t\n1;2;{text}\n", codec)
    settings: dict[str, Any] = {"encoding": encoding, "context": context}
    table = tools.import_table(file, **settings)
    assert read_rows(workspace, table, "t") == [(text,)]
    layer = tools.import_csv_with_coordinates(file, **settings)
    assert read_rows(workspace, layer, "t") == [(text,)]


@pytest.mark.parametrize(
    ("delimiter", "sign"),
    [("comma", ","), ("semicolon", ";"), ("tab", "\t"), ("vertical bar", "|")],
)
def test_delimiters(
    workspace: Workspace, context: RunContext, folder: Path, delimiter: str, sign: str
) -> None:
    """The other signs stay part of the text, also where they are more common."""
    others = ",;\t|".replace(sign, "")
    rows = [["x", "y", "a"], ["1.5", "2.5", f"b{others * 3}c"]]
    file = _write(
        folder / "a.csv", "a note\n" + "".join(sign.join(r) + "\n" for r in rows)
    )
    settings: dict[str, Any] = {
        "delimiter": delimiter,
        "skip_lines": 1,
        "context": context,
    }
    table = tools.import_table(file, **settings)
    assert read_rows(workspace, table, "x, y, a") == [(1.5, 2.5, rows[1][2])]
    layer = tools.import_csv_with_coordinates(file, **settings)
    assert read_rows(workspace, layer, f"{XY}, a") == [(1.5, 2.5, rows[1][2])]
    with pytest.raises(ToolError, match=r"empty|no rows"):
        tools.import_table(file, delimiter=delimiter, skip_lines=9, context=context)


def test_sheets(workspace: Workspace, context: RunContext, folder: Path) -> None:
    path = folder / "a.xlsx"
    one = _write(folder / "one.csv", "a,b\n1,x\n")
    two = _write(folder / "two.csv", "x,y,Grad\n16.5,45.5,Žminj\n")
    _ogr("-f", "XLSX", path, one.path, "-nln", "Prvi")
    _ogr("-f", "XLSX", "-update", path, two.path, "-nln", "Drugi list")
    file = File(path, "a.xlsx")
    assert names(workspace, tools.import_table(file, context=context)) == ["a", "b"]
    table = tools.import_table(file, sheet="Drugi list", context=context)
    assert read_rows(workspace, table, '"Grad"') == [("Žminj",)]
    with pytest.raises(ToolError, match='no sheet "x" in the file, but: Prvi, Drugi'):
        tools.import_table(file, sheet="x", context=context)
    with pytest.raises(ToolError, match="valid zip"):
        tools.import_table(_write(folder / "b.xlsx", "x"), context=context)


# --- drawings, tracks, OpenStreetMap


def _dxf(folder: Path) -> File:
    square = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    source = _geojson(
        folder / "d.geojson",
        _feature({"type": "LineString", "coordinates": square}, Layer="Čestice"),
        _feature({"type": "LineString", "coordinates": [[0, 0], [5, 5]]}, Layer="Os"),
        _feature(_point(1, 2), Layer="Os"),
    )
    path = folder / "plan.dxf"
    _ogr("-f", "DXF", path, source.path)
    return File(path, "plan.dxf")


def test_dxf(workspace: Workspace, context: RunContext, folder: Path) -> None:
    file = _dxf(folder)
    layer = tools.import_dxf(file, crs=3765, context=context)
    assert (layer.name, layer.srid, layer.geom_type) == ("plan", 3765, "Geometry")
    assert len(read_rows(workspace, layer, "fid")) == 3
    layer = tools.import_dxf(
        file,
        crs=3765,
        shapes="polygons",
        closed_lines="polygons",
        context=context,
    )
    assert layer.geom_type == "MultiPolygon"
    assert read_rows(workspace, layer, "ST_Area(geom)") == [(100,)]
    layer = tools.import_dxf(
        file, crs=3765, drawing_layers="os", shapes="lines", context=context
    )
    assert read_rows(workspace, layer, '"Layer", GeometryType(geom)') == [
        ("Os", "MULTILINESTRING")
    ]
    with pytest.raises(ToolError, match="no layer x, but"):
        tools.import_dxf(file, crs=3765, drawing_layers="x, os", context=context)
    points = tools.import_dxf(file, crs=3765, shapes="points", context=context)
    assert read_rows(workspace, points, XY) == [(1, 2)]
    with pytest.raises(ToolError, match="crs"):
        tools.import_dxf(file, context=context)


def _pairs(*values: object) -> str:
    return "".join(f"{value}\n" for value in values)


def test_blocks_of_a_drawing(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    """A tree, drawn once as a line of 2 m and inserted twice, once larger."""
    text = _pairs(
        *(0, "SECTION", 2, "HEADER", 9, "$ACADVER", 1, "AC1009"),
        *(9, "$DWGCODEPAGE", 3, "ANSI_1250", 0, "ENDSEC"),
        *(0, "SECTION", 2, "BLOCKS", 0, "BLOCK", 8, 0, 2, "STABLO", 70, 0),
        *(10, 0, 20, 0, 30, 0, 0, "LINE", 8, 0, 10, 0, 20, 0, 11, 2, 21, 0),
        *(0, "ENDBLK", 8, 0, 0, "ENDSEC", 0, "SECTION", 2, "ENTITIES"),
        *(0, "INSERT", 8, "Drveće", 2, "STABLO", 10, 100, 20, 200),
        *(0, "INSERT", 8, "Drveće", 2, "STABLO", 10, 300, 20, 400),
        *(41, 3, 42, 3, 50, 90, 0, "ENDSEC", 0, "EOF"),
    )
    file = _write(folder / "a.dxf", text, "cp1250")
    lines = tools.import_dxf(file, crs=3765, encoding="Windows-1250", context=context)
    found = read_rows(workspace, lines, '"Layer", ST_AsText(ST_SnapToGrid(geom, 0.01))')
    assert found == [
        ("Drveće", "MULTILINESTRING((100 200,102 200))"),
        ("Drveće", "MULTILINESTRING((300 400,300 406))"),
    ]
    points = tools.import_dxf(
        file, crs=3765, blocks="points", encoding="Windows-1250", context=context
    )
    rows = read_rows(workspace, points, f'"BlockName", {XY}, "BlockAngle"')
    assert rows == [("STABLO", 100, 200, 0), ("STABLO", 300, 400, 90)]


GPX = """<?xml version="1.0"?>
<gpx version="1.1" creator="x" xmlns="http://www.topografix.com/GPX/1/1">
<wpt lat="45.5" lon="16.5"><ele>100</ele><name>Čazma</name></wpt>
<trk><name>Šetnja</name><trkseg>
<trkpt lat="45" lon="16"><ele>10</ele><time>2026-01-01T00:00:00Z</time></trkpt>
<trkpt lat="45.1" lon="16.1"><ele>11</ele></trkpt></trkseg>
<trkseg><trkpt lat="45" lon="16"/></trkseg></trk></gpx>"""


def test_gpx(workspace: Workspace, context: RunContext, folder: Path) -> None:
    file = _write(folder / "izlet.gpx", GPX)
    tracks = tools.import_gpx(file, context=context)
    assert (tracks.name, tracks.srid) == ("izlet tracks", 4326)
    assert names(workspace, tracks) == ["name"]
    assert read_rows(
        workspace, tracks, "name, ST_NPoints(geom), ST_NumGeometries(geom)"
    ) == [("Šetnja", 2, 1)]
    points = tools.import_gpx(file, content="waypoints", context=context)
    assert read_rows(workspace, points, "name, ele, ST_ZMin(geom)") == [
        ("Čazma", 100, 100)
    ]
    points = tools.import_gpx(
        file, content="track points", heights=False, context=context
    )
    assert read_rows(workspace, points, "ST_NDims(geom), ele")[0] == (2, 10)
    assert types(workspace, points)["time"] == "datetime"
    with pytest.raises(ToolError, match="no routes in the file, but 1 tracks, 1 way"):
        tools.import_gpx(file, content="routes", context=context)


def test_routes_of_a_gps(
    workspace: Workspace, context: RunContext, folder: Path
) -> None:
    text = """<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
<rte><name>Ruta</name><rtept lat="45" lon="16"><name>A</name></rtept>
<rtept lat="46" lon="17"><name>B</name></rtept></rte></gpx>"""
    file = _write(folder / "a.gpx", text)
    routes = tools.import_gpx(file, content="routes", context=context)
    assert read_rows(workspace, routes, "name, ST_AsText(ST_Force2D(geom))") == [
        ("Ruta", "MULTILINESTRING((16 45,17 46))")
    ]
    points = tools.import_gpx(file, content="route points", context=context)
    assert read_rows(workspace, points, f"name, {XY}") == [("A", 16, 45), ("B", 17, 46)]


OSM = """<?xml version="1.0"?><osm version="0.6">
<node id="12000000001" lat="45" lon="16" version="1"><tag k="amenity" v="school"/>
<tag k="name" v="Škola"/><tag k="addr:street" v="Ilica"/></node>
<node id="4" lat="45.2" lon="16" version="1"><tag k="place" v="village"/></node>
<node id="2" lat="45" lon="16.1" version="1"/>
<node id="3" lat="45.1" lon="16.1" version="1"/>
<way id="10" version="1"><nd ref="12000000001"/><nd ref="2"/><nd ref="3"/>
<tag k="highway" v="residential"/><tag k="lanes" v="2"/></way>
<way id="11" version="1"><nd ref="12000000001"/><nd ref="2"/><nd ref="3"/>
<nd ref="12000000001"/><tag k="building" v="yes"/></way>
<relation id="20" version="1"><member type="way" ref="10" role=""/>
<tag k="type" v="route"/><tag k="name" v="Linija 6"/></relation>
<relation id="21" version="1"><member type="way" ref="10" role="from"/>
<member type="node" ref="2" role="via"/><member type="way" ref="11" role="to"/>
<tag k="type" v="restriction"/></relation></osm>"""


def test_openstreetmap(workspace: Workspace, context: RunContext, folder: Path) -> None:
    file = _write(folder / "zagreb.osm", OSM)
    points = tools.import_openstreetmap_file(file, context=context)
    assert (points.name, points.srid) == ("zagreb points", 4326)
    assert names(workspace, points) == ["osm_id", "name", "place", "other_tags"]
    schools = tools.import_openstreetmap_file(
        file,
        only_with="amenity=school; shop",
        more_tags="addr:street, fid",
        context=context,
    )
    assert read_rows(workspace, schools, 'osm_id, name, "addr:street"') == [
        ("12000000001", "Škola", "Ilica")
    ]
    lines = tools.import_openstreetmap_file(
        file, content="lines", only_with="highway", more_tags="lanes", context=context
    )
    assert read_rows(workspace, lines, "highway, lanes, ST_NPoints(geom)") == [
        ("residential", "2", 3)
    ]
    areas = tools.import_openstreetmap_file(file, content="areas", context=context)
    assert areas.geom_type == "MultiPolygon"
    assert read_rows(workspace, areas, "building") == [("yes",)]
    for content, number, dimensions in (
        ("route relations", "20", 1),
        ("other relations", "21", 2),
    ):
        layer = tools.import_openstreetmap_file(file, content=content, context=context)
        assert read_rows(workspace, layer, "osm_id, ST_Dimension(geom)") == [
            (number, dimensions)
        ]
    with pytest.raises(ToolError, match="not a tag"):
        tools.import_openstreetmap_file(file, only_with="a=", context=context)


# --- rasters


def _raster(path: Path, **profile: Any) -> File:
    profile = {
        "driver": "GTiff",
        "width": 3,
        "height": 2,
        "count": 2,
        "dtype": "uint8",
        **profile,
    }
    values = np.arange(profile["count"] * 6, dtype="uint8")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values.reshape(profile["count"], 2, 3))
    return File(path, path.name)


GRID = from_origin(500000, 5000000, 10, 10)


def test_raster(context: RunContext, folder: Path) -> None:
    file = _raster(folder / "a.tif", transform=GRID)
    with pytest.raises(ToolError, match="which coordinate system"):
        tools.import_raster_file(file, context=context)
    result = tools.import_raster_file(
        file, crs=3765, empty_value=0, bands="2, 1", context=context
    )
    assert result.name == "a"
    with rasterio.open(result.path) as src:
        assert (src.crs.to_epsg(), src.nodata, src.transform) == (3765, 0, GRID)
        assert src.read()[:, 0, 0].tolist() == [6, 0]
    for bands in ("3", "0", "x", "-1"):
        with pytest.raises(ToolError, match="is not a number from 1 to 2"):
            tools.import_raster_file(file, crs=3765, bands=bands, context=context)
    nowhere = _raster(folder / "b.tif", crs="EPSG:3765")
    with pytest.raises(ToolError, match="where the raster is"):
        tools.import_raster_file(nowhere, context=context)


def test_raster_with_cells_elsewhere(context: RunContext, folder: Path) -> None:
    """An Erdas file can keep its cells in another file."""
    settings: dict[str, Any] = {"driver": "HFA", "transform": GRID, "crs": "EPSG:3765"}
    file = _raster(folder / "abcd.img", USE_SPILL="YES", **settings)
    (folder / "abcd.ige").rename(folder.parent / "x.ige")
    file.path.write_bytes(file.path.read_bytes().replace(b"abcd.ige", b"../x.ige"))
    # Newer versions of GDAL do not open it at all.
    with pytest.raises(ToolError):
        tools.import_raster_file(file, context=context)


def test_picture_with_world_file(context: RunContext, folder: Path) -> None:
    _raster(folder / "slika.png", driver="PNG", count=3)
    path = folder / "slika.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.write(folder / "slika.png", "karta/slika.png")
        archive.writestr("karta/slika.pgw", "10\n0\n0\n-10\n500005\n4999995\n")
    result = tools.import_raster_file(File(path), crs=3765, context=context)
    with rasterio.open(result.path) as src:
        assert (src.transform, src.count) == (GRID, 3)


# --- contents


def _rows(report: Report, title: str) -> list[list[Any]]:
    [table] = [t for t in report.tables if t.title == title]
    return table.rows


def test_list_layers(context: RunContext, folder: Path) -> None:
    [row] = _rows(tools.list_layers_in_file(File(SHAPEFILE), context=context), "Layers")
    assert row[1:3] == ["airports", "Point"]
    assert row[3] > 0
    assert row[4].startswith("EPSG:4326")

    gpx = _write(folder / "a.gpx", GPX)
    rows = _rows(tools.list_layers_in_file(gpx, context=context), "Layers")
    assert {r[1]: r[3] for r in rows}["waypoints"] == 1

    path = folder / "a.zip"
    with zipfile.ZipFile(path, "w") as archive:
        tif = _raster(folder / "a.tif", transform=GRID, crs="EPSG:3765")
        archive.write(tif.path, "a.tif")
        archive.writestr("t.gpx", GPX)
        archive.writestr("broken.gpkg", b"x")
    report = tools.list_layers_in_file(File(path), context=context)
    assert _rows(report, "Rasters") == [["a.tif", 3, 2, 2, "uint8", "EPSG:3765"]]
    assert len(_rows(report, "Layers")) == 5
    assert "broken.gpkg" in warnings(context)[0]
    with pytest.raises(ToolError, match=r"cannot read a\.exe"):
        tools.list_layers_in_file(_write(folder / "a.exe", "x"), context=context)
