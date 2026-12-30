"""Integration: files for other programs and databases, read back again."""

from __future__ import annotations

import dataclasses
import datetime
import json
import subprocess
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import psycopg
import pyproj
import pytest
from mapviewer import File, RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library.file_exports_exchange import mapinfo_names
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

ZIPPED = ("export_to_gml", "export_to_mapinfo")
LAYER_TOOLS = (*ZIPPED, "export_to_flatgeobuf", "export_to_spatialite", "export_to_sql")


@pytest.fixture
def places(workspace: Workspace) -> Vector:
    """Points with all kinds of values, and one row with nothing."""
    return workspace.create_vector(
        sql.SQL(
            "SELECT * FROM (VALUES"
            " (3, ST_GeomFromText('POINT(459000.125 5074000)', 3765), 'Čakovec, ž <&>',"
            "  '00123', 1.5, true, '2026-01-02'::date,"
            "  '2026-01-02 03:04:05'::timestamp, ARRAY['a', 'b'], 9007199254740993),"
            " (7, NULL, NULL, '', NULL, NULL, NULL, NULL, NULL, NULL))"
            ' AS t(fid, geom, "Naziv mjesta", kod, "Površina km2", "a%%b", dan, "when",'
            ' "lista", velik)'
        ),
        srid=3765,
        name="Mjesta / gradovi",
        keep_empty=True,
    )


def read(file: Path | str, *options: str) -> list[dict[str, Any]]:
    """Read a file with GDAL; the coordinates stay as they are."""
    out = subprocess.run(
        [
            *("ogr2ogr", "-f", "GeoJSON", "-lco", "RFC7946=NO"),
            *("-lco", "COORDINATE_PRECISION=6", *options, "/vsistdout/", str(file)),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)["features"]


def place(feature: dict[str, Any]) -> list[float]:
    """Return the first position of a point or several points."""
    found = feature["geometry"]["coordinates"]
    return found[0] if isinstance(found[0], list) else found


def system(file: Path | str) -> dict[str, Any]:
    """Return the name and code of the coordinate system."""
    out = subprocess.run(
        ["ogrinfo", "-json", "-so", "-al", str(file)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    [layer] = json.loads(out)["layers"]
    return layer["geometryFields"][0]["coordinateSystem"]["projjson"]


def unzip(file: File, folder: Path) -> dict[str, Path]:
    """Unpack an archive and return its files by ending."""
    with zipfile.ZipFile(file.path) as archive:
        archive.extractall(folder)
        return {Path(n).suffix: folder / n for n in archive.namelist()}


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


# --- GML


@pytest.mark.parametrize(
    ("version", "namespace"),
    [
        ("3.2", "http://www.opengis.net/gml/3.2"),
        ("3.1", "http://www.opengis.net/gml"),
        ("2.1", "http://www.opengis.net/gml"),
    ],
)
def test_gml(
    tmp_path: Path, context: RunContext, places: Vector, version: str, namespace: str
) -> None:
    file = tools.export_to_gml(places, version=version, context=context)
    assert file.name == "Mjesta _ gradovi.zip"
    parts = unzip(file, tmp_path / "out")
    assert set(parts) == {".gml", ".xsd"}
    root = ET.fromstring(parts[".gml"].read_text(encoding="utf-8"))  # noqa: S314
    assert root.find(f".//{{{namespace}}}Point") is not None
    has_list = root.find(f".//{{{namespace}}}pos") is not None
    assert has_list == (version != "2.1")
    first, second = read(parts[".gml"])
    values = first["properties"]
    assert place(first) == [459000.125, 5074000]
    assert values["Naziv_mjesta"] == "Čakovec, ž <&>"
    assert values["kod"] == "00123"  # a text, because the .xsd says so
    assert values["dan"].replace("/", "-") == "2026-01-02"
    assert 1.5 in values.values()
    assert second["geometry"] is None


def test_gml_with_north_first(
    tmp_path: Path, context: RunContext, make_vector: Any
) -> None:
    """The standard wants latitude first in EPSG:4326, and programs know that."""
    file = tools.export_to_gml(make_vector("POINT(16 45)", srid=4326), context=context)
    path = unzip(file, tmp_path / "out")[".gml"]
    assert "<gml:pos>45 16</gml:pos>" in path.read_text()
    assert place(read(path)[0]) == [16, 45]


# --- FlatGeobuf


def test_flatgeobuf(workspace: Workspace, context: RunContext, places: Vector) -> None:
    file = tools.export_to_flatgeobuf(places, context=context)
    assert file.path.read_bytes().startswith(b"fgb")
    layer = tools.import_vector_file(file, context=context)
    assert layer.srid == 3765
    columns = (
        '"Naziv mjesta", kod, "Površina km2", "a%b", dan::date, "when"::timestamp,'
        " velik"
    )
    found = read_rows(workspace, layer, columns)
    expected = (
        *("Čakovec, ž <&>", "00123", 1.5, True, datetime.date(2026, 1, 2)),
        *(datetime.datetime(2026, 1, 2, 3, 4, 5), 9007199254740993),
    )
    assert expected in found
    assert len(found) == 2
    assert read(file.path)[0]["properties"]["lista"] == "{a,b}"


def test_several_layers_without_geometries(
    tmp_path: Path, context: RunContext, places: Vector
) -> None:
    """The tool for several layers can write them too."""
    file = tools.export_selected_layers([places], format="FlatGeobuf", context=context)
    found = read(unzip(file, tmp_path / "out")[".fgb"])
    assert sorted(f["properties"]["kod"] for f in found) == ["", "00123"]


def test_flatgeobuf_has_an_index(context: RunContext, make_vector: Any) -> None:
    layer = make_vector(*[f"POINT({i} {i})" for i in range(50)])
    file = tools.export_to_flatgeobuf(layer, context=context)
    text = subprocess.run(
        ["ogrinfo", "-json", "-so", "-al", str(file.path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert json.loads(text)["layers"][0]["featureCount"] == 50
    assert len(read(file.path, "-spat", "9.5", "9.5", "12.5", "12.5")) == 3


# --- MapInfo


def test_names_for_mapinfo() -> None:
    names = ["Naziv mjesta", "2x", "a" * 40, "a" * 41, "NAZIV_MJESTA", "%%", "日本"]
    assert mapinfo_names(names) == {
        "Naziv mjesta": "Naziv_mjesta",
        "2x": "_2x",
        "a" * 40: "a" * 31,
        "a" * 41: "a" * 29 + "_2",
        "NAZIV_MJESTA": "NAZIV_MJESTA_2",
        "%%": "field",
        "日本": "field_2",
    }


@pytest.mark.parametrize(
    ("format", "endings"),
    [("TAB", {".tab", ".dat", ".map", ".id"}), ("MIF", {".mif", ".mid"})],
)
@pytest.mark.parametrize(
    ("encoding", "charset"), [("UTF-8", "UTF-8"), ("Windows-1250", "WindowsLatin2")]
)
def test_mapinfo(
    tmp_path: Path,
    context: RunContext,
    places: Vector,
    format: str,
    endings: set[str],
    encoding: str,
    charset: str,
) -> None:
    file = tools.export_to_mapinfo(
        places, format=format, encoding=encoding, context=context
    )
    parts = unzip(file, tmp_path / "out")
    assert set(parts) == endings
    main = parts[f".{format.lower()}"]
    assert charset in main.read_bytes().decode("latin-1")
    first = read(main)[0]
    x, y = place(first)
    assert (x, y) == (pytest.approx(459000.125, abs=1e-6), pytest.approx(5074000))
    values = first["properties"]
    assert values["Naziv_mjesta"] == "Čakovec, ž <&>"
    assert values["Površina_km2"] == 1.5
    assert values["dan"].replace("/", "-") == "2026-01-02"
    assert '"Naziv mjesta" is saved as "Naziv_mjesta"' in log(context)


def test_mapinfo_keeps_shapes_and_system(
    tmp_path: Path, workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """All kinds of shapes in one file, with the numbers of the projection."""
    layer = make_vector(
        "POINT(500000 5000000)",
        "LINESTRING(400000 4900000, 400000.123456 4900001)",
        "POLYGON((0 0, 9 0, 9 9, 0 0), (3 2, 4 3, 4 2, 3 2))",
    )
    path = unzip(tools.export_to_mapinfo(layer, context=context), tmp_path / "o")
    crs = system(path[".tab"])
    numbers = {p["name"]: p["value"] for p in crs["conversion"]["parameters"]}
    assert numbers["Longitude of natural origin"] == 16.5
    assert numbers["Scale factor at natural origin"] == 0.9999
    found = [f["geometry"] for f in read(path[".tab"])]
    assert [g["type"] for g in found] == ["Point", "LineString", "Polygon"]
    assert found[1]["coordinates"][1] == pytest.approx(
        [400000.123456, 4900001], abs=0.01
    )
    assert len(found[2]["coordinates"]) == 2


@pytest.mark.parametrize("format", ["TAB", "MIF"])
def test_mapinfo_without_shapes(
    tmp_path: Path, workspace: Workspace, context: RunContext, format: str
) -> None:
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT ST_GeomFromText(w, 3765) AS geom, n FROM (VALUES"
            " ('POLYGON EMPTY', 1), (NULL, 2), ('POLYGON((0 0, 1 0, 1 1, 0 0))', 3))"
            " AS s(w, n)"
        ),
        srid=3765,
        name="a",
        keep_empty=True,
    )
    file = tools.export_to_mapinfo(layer, format=format, context=context)
    found = read(unzip(file, tmp_path / "out")[f".{format.lower()}"])
    assert [(f["properties"]["n"], f["geometry"] is None) for f in found] == [
        *((1, True), (2, True), (3, False)),
    ]


# --- SpatiaLite


def test_spatialite(tmp_path: Path, context: RunContext, places: Vector) -> None:
    try:
        file = tools.export_to_spatialite(places, context=context)
    except ToolError as exc:
        assert "SpatiaLite; choose GeoPackage" in str(exc)  # noqa: PT017
        pytest.skip("GDAL was built without SpatiaLite")
    assert file.name == "Mjesta _ gradovi.sqlite"
    first, second = read(file.path)
    query = f'SELECT fid AS nr FROM "{file.path.stem}"'  # noqa: S608
    ids = [f["properties"]["nr"] for f in read(file.path, "-sql", query)]
    assert ids == [3, 7]
    assert second["geometry"] is None
    assert place(first) == [459000.125, 5074000]
    assert first["properties"]["Naziv mjesta"] == "Čakovec, ž <&>"
    assert first["properties"]["velik"] == 9007199254740993
    assert system(file.path)["id"]["code"] == 3765
    tables = subprocess.run(
        [
            *("ogrinfo", "-q", "-sql", "SELECT count(*) AS n FROM geometry_columns"),
            str(file.path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "n (Integer) = 1" in tables


# --- SQL


@pytest.fixture
def elsewhere(postgis_url: str) -> Iterator[psycopg.Connection]:
    """Another place in the database, where a file can be run."""
    with psycopg.connect(postgis_url, autocommit=True) as conn:
        conn.execute("CREATE SCHEMA other")
        conn.execute("SET search_path TO other, public")
        try:
            yield conn
        finally:
            conn.execute("DROP SCHEMA other CASCADE")


def run(conn: psycopg.Connection, file: File) -> None:
    conn.execute(sql.SQL(file.path.read_text(encoding="utf-8")))  # ty: ignore[invalid-argument-type]


def test_sql_of_a_layer(
    workspace: Workspace,
    context: RunContext,
    places: Vector,
    elsewhere: psycopg.Connection,
) -> None:
    file = tools.export_to_sql(places, context=context)
    assert file.name == "mjesta_gradovi.sql"
    run(elsewhere, file)
    columns = (
        'fid, ST_AsText(geom), ST_SRID(geom), "Naziv mjesta", kod, "Površina km2",'
        ' "a%b", dan, "when"::timestamp, lista::text[], velik'
    )
    found = elsewhere.execute(
        sql.SQL("SELECT {} FROM mjesta_gradovi ORDER BY fid").format(sql.SQL(columns))
    ).fetchall()
    assert found == read_rows(workspace, places, columns)
    assert found[0][0] == 3


def test_sql_of_a_table(
    workspace: Workspace, context: RunContext, elsewhere: psycopg.Connection
) -> None:
    """Quotes and statements in values and names are only text."""
    nasty = "'; DROP TABLE x; -- \\ \n %s"
    table = workspace.create_table(
        sql.SQL('SELECT {} AS "a\'b ""c""", 1.25::numeric(6,3) AS n').format(
            sql.Literal(nasty.replace("%", "%%"))
        ),
        name="Tablica",
    )
    name = "Moja 'tablica'; x"
    for replace_table in (False, True):
        file = tools.export_to_sql(
            table, table_name=name, replace_table=replace_table, context=context
        )
        run(elsewhere, file)
        rows = elsewhere.execute(
            sql.SQL("SELECT * FROM {}").format(sql.Identifier(name))
        ).fetchall()
        assert [(row[0], row[1], float(row[2])) for row in rows] == [(1, nasty, 1.25)]
    with pytest.raises(psycopg.errors.DuplicateTable):
        run(elsewhere, tools.export_to_sql(table, table_name=name, context=context))
    elsewhere.execute("ROLLBACK")


@pytest.mark.parametrize("name", ["ž" * 32, "a\nb"])
def test_sql_names(workspace: Workspace, context: RunContext, name: str) -> None:
    table = workspace.create_table(sql.SQL("SELECT 1 AS a"), name="t")
    with pytest.raises(ToolError, match="at most 63 bytes"):
        tools.export_to_sql(table, table_name=name, context=context)


# --- OpenDocument


def test_opendocument(
    workspace: Workspace, context: RunContext, places: Vector
) -> None:
    file = tools.export_to_opendocument(
        places,
        fields='"Naziv mjesta", kod, "Površina km2", dan',
        coordinates=True,
        crs=4326,
        context=context,
    )
    assert file.name == "Mjesta _ gradovi.ods"
    with zipfile.ZipFile(file.path) as archive:
        kind = archive.read("mimetype")
    assert kind == b"application/vnd.oasis.opendocument.spreadsheet"
    table = tools.import_table(file, context=context)
    first, second = read_rows(
        workspace, table, 'x::float8, "Naziv mjesta", kod, "Površina km2"::text'
    )
    assert first == (pytest.approx(16, abs=0.05), "Čakovec, ž <&>", "00123", "1.5")
    assert second == (None, None, None, None)
    with pytest.raises(ToolError, match="A table has no coordinates"):
        tools.export_to_opendocument(table, coordinates=True, context=context)


# --- all formats


def content(file: File, tool: str, folder: Path) -> list[dict[str, Any]]:
    if tool in ZIPPED:
        parts = unzip(file, folder / "unpacked")
        return read(parts.get(".gml") or parts[".tab"])
    return read(file.path)


@pytest.mark.parametrize("tool", [t for t in LAYER_TOOLS if t != "export_to_sql"])
def test_fields_system_and_selection(
    tmp_path: Path, context: RunContext, make_vector: Any, tool: str
) -> None:
    layer = make_vector("POINT(500000 5000000)", "POINT(400000 5000000)", "POINT(1 1)")
    some = dataclasses.replace(layer, fids=(1,))
    file = tools[tool](some, fields="value", crs=4326, context=context)
    [feature] = content(file, tool, tmp_path)
    assert {"value"} == set(feature["properties"]) - {"gml_id", "fid"}
    assert feature["properties"]["value"] == 1
    degrees = pyproj.Transformer.from_crs(3765, 4326, always_xy=True)
    expected = degrees.transform(500000, 5000000)
    assert place(feature) == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("tool", LAYER_TOOLS)
@pytest.mark.parametrize(
    ("settings", "message"),
    [({"fields": "x"}, 'no field "x"'), ({"crs": 999999}, "system is not known")],
)
def test_errors(
    context: RunContext, make_vector: Any, tool: str, settings: Any, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_vector("POINT(1 1)"), **settings, context=context)


@pytest.mark.parametrize("tool", LAYER_TOOLS)
def test_layers_without_features(
    tmp_path: Path,
    workspace: Workspace,
    context: RunContext,
    make_vector: Any,
    tool: str,
) -> None:
    empty: Table = tools.extract_by_expression(
        make_vector("POINT(1 1)"), expression="false", context=context
    )
    file = tools[tool](empty, context=context)
    assert file.path.stat().st_size > 0
    if tool == "export_to_flatgeobuf":
        assert content(file, tool, tmp_path) == []
