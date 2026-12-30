"""Integration: files from layers and tables."""

from __future__ import annotations

import json
import subprocess
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library._exports import file_stem, short_names
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
ZAGREB = "POINT(459000 5074000)"


@pytest.fixture
def places(workspace: Workspace) -> Vector:
    """Points with all kinds of values."""
    return workspace.create_vector(
        sql.SQL(
            "SELECT * FROM (VALUES"
            " (3, ST_GeomFromText('POINT(459000.12345 5074000)', 3765), 'Čakovec, ž',"
            "  '00123', 1.5, true, '2026-01-02'::date,"
            "  '2026-01-02 03:04:05'::timestamp, '{\"a\": 1}'::json),"
            " (7, NULL, NULL, '=1+1', NULL, NULL, NULL, NULL, NULL))"
            ' AS t(fid, geom, "Naziv mjesta", kod, "Površina km2", "a%%b", dan, "when",'
            " more)"
        ),
        srid=3765,
        name="Mjesta / gradovi",
        keep_empty=True,
    )


def warnings(context: RunContext) -> list[str]:
    return [e.message for e in context.entries if e.level == "warning"]


def names(workspace: Workspace, data: Table) -> list[str]:
    return [c.name for c in workspace.columns(data)]


def _features(path: Path | str) -> list[dict[str, Any]]:
    out = subprocess.run(
        ["ogr2ogr", "-f", "GeoJSON", "/vsistdout/", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)["features"]


def test_names_of_files() -> None:
    assert file_stem("Ceste/putevi 2026 (č).") == "Ceste_putevi 2026 (č)"
    assert file_stem("-overwrite") == "overwrite"
    assert file_stem("...") == "layer"
    assert file_stem("a", ["A", "a_2"]) == "a_3"
    assert file_stem("/vsicurl/http://x") == "_vsicurl_http_x"


def test_short_names() -> None:
    names = ["Đuro šćž", "a very long name", "a very long one", "A_VERY_LON"]
    assert short_names(names) == dict(
        zip(names, ["Duro_scz", "a_very_lon", "a_very_l_2", "A_VERY_L_3"], strict=True)
    )
    many = short_names([f"population {i}" for i in range(120)])
    assert len(set(many.values())) == 120
    assert max(map(len, many.values())) == 10
    assert short_names(["日本"]) == {"日本": "_"}


def test_password_is_not_on_the_command_line(
    workspace: Workspace,
    context: RunContext,
    make_vector: MakeVector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []
    run = workspace.run_program

    def spy(command: Any, context: RunContext, *, env: Any = None) -> str:
        calls.append((list(command), dict(env or {})))
        return run(command, context, env=env)

    monkeypatch.setattr(workspace, "run_program", spy)
    file = tools.export_to_geopackage(make_vector(ZAGREB), context=context)
    tools.import_vector_file(file, context=context)
    used = [(command, env) for command, env in calls if "PG:" in " ".join(command)]
    assert len(used) == 2
    for command, env in used:
        assert "PGPASSWORD" in env
        assert "password=" not in " ".join(command)


# --- maps


def test_geopackage(
    workspace: Workspace, context: RunContext, places: Vector, make_vector: MakeVector
) -> None:
    roads = make_vector("LINESTRING(0 0, 1 1)", srid=3857, name="-sql")
    file = tools.export_to_geopackage([places, roads, roads], context=context)
    assert file.name == "layers.gpkg"
    layer = tools.import_vector_file(
        file, layer_name="Mjesta _ gradovi", context=context
    )
    assert layer.srid == 3765
    assert names(workspace, layer) == names(workspace, places)
    columns = 'fid, "Naziv mjesta", kod, "Površina km2", "a%b", dan'
    assert read_rows(workspace, layer, columns) == read_rows(workspace, places, columns)
    assert read_rows(workspace, layer, XY) == read_rows(workspace, places, XY)
    for name in ("sql", "sql_2"):
        layer = tools.import_vector_file(file, layer_name=name, context=context)
        assert (layer.srid, layer.geom_type) == (3857, "MultiLineString")

    file = tools.export_to_geopackage(
        places, crs=4326, file_name="../a", context=context
    )
    assert file.name == "_a.gpkg"
    layer = tools.import_vector_file(file, context=context)
    assert layer.srid == 4326
    assert read_rows(workspace, layer, XY)[0] == pytest.approx((15.97, 45.8), abs=0.05)


def test_only_selected_rows(
    workspace: Workspace, context: RunContext, make_vector: MakeVector
) -> None:
    all_ = make_vector(ZAGREB, "POINT(1 1)", "POINT(2 2)")
    layer = Vector(all_.table, "a", fids=(2,), srid=3765, geom_type="MultiPoint")
    for tool in (
        tools.export_to_geopackage,
        tools.export_to_geojson,
        tools.export_to_shapefile,
        tools.export_to_kml,
        tools.export_to_dxf,
        tools.export_to_csv,
        tools.export_to_excel,
    ):
        file = tool(layer, context=context)
        path = f"/vsizip/{file.path}" if file.name.endswith(".zip") else file.path
        assert len(_features(path)) == 1, tool.id


def test_geojson(workspace: Workspace, context: RunContext, places: Vector) -> None:
    file = tools.export_to_geojson(
        places, fields="kod, a%b", decimals=4, context=context
    )
    data = json.loads(file.path.read_text("utf-8"))
    first, second = data["features"]
    assert (first["id"], first["properties"]) == (3, {"kod": "00123", "a%b": True})
    place = first["geometry"]["coordinates"]
    while isinstance(place[0], list):
        [place] = place
    assert all(round(c, 4) == c for c in place)
    assert place == pytest.approx([15.97, 45.8], abs=0.05)
    assert second["geometry"] is None
    assert "crs" not in data

    file = tools.export_to_geojson(places, crs=3765, context=context)
    data = json.loads(file.path.read_text("utf-8"))
    assert "3765" in data["crs"]["properties"]["name"]
    assert data["features"][0]["geometry"]["coordinates"] == [[459000.123, 5074000.0]]
    assert tools.import_vector_file(file, context=context).srid == 3765


def test_shapefile(workspace: Workspace, context: RunContext, places: Vector) -> None:
    for encoding in ("UTF-8", "Windows-1250"):
        file = tools.export_to_shapefile(places, encoding=encoding, context=context)
        assert file.name == "Mjesta _ gradovi.zip"
        layer = tools.import_vector_file(file, context=context)
        assert layer.srid == 3765
        fields = ["Naziv_mjes", "kod", "Povrsina_k", "a_b", "dan", "when", "more"]
        assert names(workspace, layer) == fields
        columns = '"Naziv_mjes", kod, "Povrsina_k", dan::text, "when"'
        assert read_rows(workspace, layer, columns) == [
            ("Čakovec, ž", "00123", 1.5, "2026-01-02", "2026-01-02 03:04:05"),
            (None, "=1+1", None, None, None),
        ]
    messages = [e.message for e in context.entries]
    assert 'The field "Površina km2" is saved as "Povrsina_k"' in messages


def test_fields_and_system_of_a_shapefile(
    workspace: Workspace, context: RunContext, places: Vector
) -> None:
    file = tools.export_to_shapefile(
        places, fields="kod, dan", crs=32633, context=context
    )
    layer = tools.import_vector_file(file, context=context)
    assert (layer.srid, names(workspace, layer)) == (32633, ["kod", "dan"])
    # The same place, back in the system of the layer.
    x = "ST_X(ST_Transform(ST_GeometryN(geom, 1), 3765))"
    assert read_rows(workspace, layer, f"kod, {x}") == [
        ("00123", pytest.approx(459000.123, abs=0.01)),
        ("=1+1", None),
    ]


def test_shapefile_with_several_shapes(
    context: RunContext, make_vector: MakeVector
) -> None:
    layer = make_vector(
        "POINT(1 1)",
        "LINESTRING(0 0, 1 1)",
        "GEOMETRYCOLLECTION(POINT(5 5), POLYGON((0 0, 1 0, 1 1, 0 0)))",
        name="sve",
    )
    file = tools.export_to_shapefile(layer, context=context)
    with zipfile.ZipFile(file.path) as archive:
        found = {n for n in archive.namelist() if n.endswith(".shp")}
    assert found == {"sve_points.shp", "sve_lines.shp", "sve_polygons.shp"}
    points = tools.import_vector_file(file, layer_name="sve_points", context=context)
    assert points.geom_type == "MultiPoint"
    assert warnings(context) == []


def test_kml(context: RunContext, workspace: Workspace) -> None:
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT 'x' AS name, 5 AS n, 'Žminj <b>' AS info,"
            " ST_GeomFromText('POINT(459000 5074000)', 3765) AS geom"
        ),
        srid=3765,
        name="a",
    )
    file = tools.export_to_kml(
        layer, name_field="n", description_field="info", fields="name", context=context
    )
    text = file.path.read_text("utf-8")
    assert "<name>5</name>" in text
    assert "Žminj" in text
    assert "<coordinates>\n" in text or "<coordinates>15.9" in text
    [feature] = _features(file.path)
    assert "x" in feature["properties"].values()
    with pytest.raises(ToolError, match="different fields"):
        tools.export_to_kml(
            layer, name_field="n", description_field="n", context=context
        )


def test_kml_with_invalid_polygons(
    context: RunContext, workspace: Workspace, make_vector: MakeVector
) -> None:
    """GDAL refuses these; a bow tie of two triangles is two polygons."""
    layer = make_vector(
        "POLYGON((15 45, 16 46, 16 45, 15 46, 15 45))",
        "POLYGON((15 45, 15 45, 15 45, 15 45))",
        srid=4326,
    )
    features = _features(tools.export_to_kml(layer, context=context).path)
    assert len(features) == 2
    [tie] = [f for f in features if f["properties"]["Name"] == "f1"]
    assert tie["geometry"]["type"] == "MultiPolygon"
    assert len(tie["geometry"]["coordinates"]) == 2


def test_dxf(
    workspace: Workspace, context: RunContext, make_vector: MakeVector
) -> None:
    layer = make_vector("POLYGON((0 0, 10 0, 10 10, 0 0))", ZAGREB, name="plan")
    file = tools.export_to_dxf(layer, layer_field="name", context=context)
    result = tools.import_dxf(file, crs=3765, shapes="lines", context=context)
    assert read_rows(workspace, result, '"Layer", ST_IsClosed(geom)') == [("f1", True)]
    assert warnings(context) == []
    tools.export_to_dxf(layer, polygons="filled", crs=4326, context=context)
    assert "not metres" in warnings(context)[0]


# --- tables


def test_csv(workspace: Workspace, context: RunContext, places: Vector) -> None:
    file = tools.export_to_csv(
        places, fields="Naziv mjesta, kod, a%b", coordinates="x and y", context=context
    )
    data = file.path.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert data.decode("utf-8-sig").splitlines() == [
        "fid,x,y,Naziv mjesta,kod,a%b",
        '3,459000.123,5074000.000,"Čakovec, ž",00123,true',
        "7,,,,=1+1,",
    ]
    file = tools.export_to_csv(
        places,
        fields="Površina km2",
        coordinates="WKT",
        decimals=1,
        crs=3765,
        delimiter="semicolon",
        decimal_comma=True,
        encoding="Windows-1250",
        context=context,
    )
    assert file.path.read_text("cp1250").splitlines() == [
        "fid;wkt;Površina km2",
        "3;MULTIPOINT((459000.1 5074000));1,5",
        "7;;",
    ]
    again = tools.import_csv_with_coordinates(file, crs=3765, context=context)
    assert read_rows(workspace, again, XY) == approx([(459000.1, 5074000)])


def test_csv_with_tabs(workspace: Workspace, context: RunContext) -> None:
    table = workspace.create_table(sql.SQL("SELECT E'a\\tb' AS a, 'c,d' AS b"))
    file = tools.export_to_csv(
        table, delimiter="tab", encoding="UTF-8", context=context
    )
    assert file.path.read_text("utf-8") == 'fid\ta\tb\n1\t"a\tb"\tc,d\n'


def test_csv_of_tables(workspace: Workspace, context: RunContext) -> None:
    table = workspace.create_table(
        sql.SQL("SELECT 'ж' AS a, 1.5 AS x, ARRAY[1, 2] AS l"), name="popis"
    )
    file = tools.export_to_csv(table, encoding="UTF-8", context=context)
    assert file.path.read_text("utf-8") == 'fid,a,x,l\n1,ж,1.5,"{1,2}"\n'
    for settings, message in (
        ({"coordinates": "WKT"}, "no coordinates"),
        ({"decimal_comma": True}, "another delimiter"),
        ({"encoding": "Windows-1250"}, "WIN1250"),
        ({"fields": "z"}, "no field"),
    ):
        with pytest.raises(ToolError, match=message):
            tools.export_to_csv(table, context=context, **settings)
    with pytest.raises(ToolError, match="no coordinates"):
        tools.export_to_excel(table, coordinates=True, context=context)


def test_excel(workspace: Workspace, context: RunContext, places: Vector) -> None:
    file = tools.export_to_excel(places, coordinates=True, crs=4326, context=context)
    assert file.name == "Mjesta _ gradovi.xlsx"
    table = tools.import_table(file, context=context)
    assert names(workspace, table)[:4] == ["fid_1", "x", "y", "Naziv mjesta"]
    [row, empty] = read_rows(
        workspace, table, 'fid_1, x, y, "Naziv mjesta", kod, dan::text'
    )
    assert row == (3, *approx([(row[1], row[2])])[0], "Čakovec, ž", "00123", row[5])
    assert (row[1], row[2]) == pytest.approx((15.97, 45.8), abs=0.05)
    assert empty == (7, None, None, None, "=1+1", None)


# --- several layers


@pytest.mark.parametrize(
    ("format_", "endings"),
    [
        ("GeoPackage", {"gpkg"}),
        ("Shapefile", {"shp", "shx", "dbf", "prj", "cpg"}),
        ("GeoJSON", {"geojson"}),
        ("KML", {"kml"}),
        ("FlatGeobuf", {"fgb"}),
        ("DXF", {"dxf"}),
        ("CSV", {"csv"}),
    ],
)
def test_several_layers(
    context: RunContext, make_vector: MakeVector, format_: str, endings: set[str]
) -> None:
    layers = [
        make_vector(ZAGREB, name="a"),
        make_vector("LINESTRING(0 0, 1 1)", srid=3857, name="A"),
    ]
    file = tools.export_selected_layers(layers, format=format_, context=context)
    assert file.name == "layers.zip"
    with zipfile.ZipFile(file.path) as archive:
        found = {tuple(name.rsplit(".", 1)) for name in archive.namelist()}
    assert found == {(name, ending) for name in ("a", "A_2") for ending in endings}


def test_name_and_system_of_several_layers(
    workspace: Workspace, context: RunContext, make_vector: MakeVector
) -> None:
    layers = [
        make_vector(ZAGREB, name="a"),
        make_vector("POINT(16 45)", srid=4326, name="b"),
    ]
    file = tools.export_selected_layers(
        layers, crs=32633, file_name="Moji / slojevi", context=context
    )
    assert file.name == "Moji _ slojevi.zip"
    for name, layer in zip("ab", layers, strict=True):
        again = tools.import_vector_file(
            file, layer_name=f"{name}.gpkg/{name}", context=context
        )
        assert again.srid == 32633
        [(expected,)] = read_rows(
            workspace,
            layer,
            "ST_X(ST_Transform(geom, 32633))".replace("geom", "ST_GeometryN(geom, 1)"),
        )
        [(x,)] = read_rows(workspace, again, "ST_X(ST_GeometryN(geom, 1))")
        assert x == pytest.approx(expected, abs=0.001)
    tools.export_selected_layers(layers, format="KML", crs=32633, context=context)
    assert "not used for KML" in warnings(context)[-1]


def test_lists_in_flatgeobuf(workspace: Workspace, context: RunContext) -> None:
    """The format has no lists; the export failed because of them."""
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT 'SRID=3765;POINT(1 2)'::geometry AS geom, ARRAY['a', 'č'] AS list"
        ),
        srid=3765,
        name="popis",
    )
    file = tools.export_selected_layers([layer], format="FlatGeobuf", context=context)
    info = subprocess.run(
        ["ogrinfo", "-al", f"/vsizip/{file.path}/popis.fgb"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "list (String)" in info
    assert "a,č" in info
