"""Integration: layers for GPS devices, as drawings and as pictures."""

from __future__ import annotations

import dataclasses
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pyproj
import pytest
import rasterio
from mapviewer import File, RunContext, ToolError, Vector, library, tools
from mapviewer.library import file_exports_drawings as drawings
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings("ignore:You will likely lose:UserWarning"),
]
library.load()

GPX = "{http://www.topografix.com/GPX/1/1}"
SVG = "{http://www.w3.org/2000/svg}"


def with_fields(
    ws: Workspace, layer: Vector, columns: str, values: list[tuple[Any, ...]]
) -> Vector:
    """Return a copy of a layer with more fields; ``columns`` as for a table."""
    names = [c.strip().rsplit(" ", 1)[0] for c in columns.split(",")]
    rows = sql.SQL(", ").join(
        sql.SQL("({})").format(sql.SQL(", ").join(map(sql.Literal, (i, *row))))
        for i, row in enumerate(values, 1)
    )
    casts = [c.strip().rsplit(" ", 1) for c in columns.split(",")]
    chosen = sql.SQL(", ").join(
        sql.SQL("s.{}::" + kind + " AS {}").format(  # ty: ignore[invalid-argument-type]
            sql.Identifier(name), sql.Identifier(name)
        )
        for name, kind in casts
    )
    query = sql.SQL(
        "SELECT t.fid, t.geom, {} FROM {} AS t JOIN (VALUES {}) AS s({}) USING (fid)"
    ).format(
        chosen,
        ws.relation(layer),
        rows,
        sql.SQL(", ").join(map(sql.Identifier, ("fid", *names))),
    )
    text = query.as_string().replace("%", "%%")
    return ws.create_vector(
        sql.SQL(text),  # ty: ignore[invalid-argument-type]
        srid=layer.srid,
        name=layer.name,
        keep_empty=True,
    )


def parse(file: File) -> ET.Element:
    return ET.fromstring(file.path.read_text(encoding="utf-8"))  # noqa: S314


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


# --- GPX


def test_waypoints(workspace: Workspace, context: RunContext, make_vector: Any) -> None:
    layer = with_fields(
        workspace,
        make_vector(
            "POINT Z (16.5 45.25 120.5)",
            "POINT Z (190 -10 0)",
            "MULTIPOINT Z (1 2 3, 4 5 6)",
            srid=4326,
        ),
        "n text, d text, t timestamp",
        [
            ('Č <&> \x07"q"', "opis", "2026-07-01 12:00"),
            (None, "", "infinity"),
            ("two", None, None),
        ],
    )
    file = tools.export_to_gpx(
        layer,
        **{"name_field": "n", "description_field": "d", "time_field": "t"},
        time_zone="Europe/Zagreb",
        context=context,
    )
    assert file.name == "layer.gpx"
    root = parse(file)
    assert root.get("version") == "1.1"
    points = root.findall(f"{GPX}wpt")
    assert [(float(p.get("lat", "")), float(p.get("lon", ""))) for p in points] == [
        *((45.25, 16.5), (-10, -170), (2, 1), (5, 4)),
    ]
    first = [(c.tag.removeprefix(GPX), c.text) for c in points[0]]
    # In the order that the format demands; noon in Zagreb is 10:00 in summer.
    assert first == [
        *(("ele", "120.5"), ("time", "2026-07-01T10:00:00Z")),
        *(("name", 'Č <&> "q"'), ("desc", "opis")),
    ]
    assert [c.tag.removeprefix(GPX) for c in points[1]] == ["ele"]
    assert [p.findtext(f"{GPX}name") for p in points[2:]] == ["two", "two"]
    assert "4 waypoints, 0 features" in log(context)


def test_tracks_and_routes(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """Lines of all kinds of a mixed layer come after the points."""
    layer = make_vector(
        "MULTILINESTRING((16 45, 17 46), (18 45, 19 45))",
        "POLYGON((0 0, 1 0, 1 1, 0 0), (0.5 0.1, 0.6 0.1, 0.6 0.2, 0.5 0.1))",
        "POINT(5 5)",
        srid=4326,
    )
    root = parse(tools.export_to_gpx(layer, name_field="name", context=context))
    assert [c.tag.removeprefix(GPX) for c in root] == ["wpt", "trk", "trk"]
    line, area = root.findall(f"{GPX}trk")
    assert line.findtext(f"{GPX}name") == "f1"
    assert [len(s) for s in line.findall(f"{GPX}trkseg")] == [2, 2]
    assert [len(s) for s in area.findall(f"{GPX}trkseg")] == [4, 4]
    file = tools.export_to_gpx(
        layer, name_field="name", lines_as="routes", context=context
    )
    routes = parse(file).findall(f"{GPX}rte")
    assert [len(r.findall(f"{GPX}rtept")) for r in routes] == [2, 2, 4, 4]
    assert [r.findtext(f"{GPX}name") for r in routes] == ["f1", "f1", "f2", "f2"]
    back = tools.import_gpx(file, content="waypoints", context=context)
    assert read_rows(workspace, back, "ST_AsText(ST_Force2D(geom)), name") == [
        ("MULTIPOINT((5 5))", "f3")
    ]


def test_there_and_back(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """A projected layer comes back in degrees, with its heights."""
    x, y = pyproj.Transformer.from_crs(4326, 3765, always_xy=True).transform(16, 45)
    layer = make_vector(f"LINESTRING Z ({x} {y} 7.5, {x + 9} {y} 8)")
    file = tools.export_to_gpx(layer, context=context)
    back = tools.import_gpx(file, context=context)
    line = "ST_StartPoint(ST_GeometryN(geom, 1))"
    [found] = read_rows(workspace, back, f"ST_X({line}), ST_Y({line}), ST_Z({line})")
    assert found == (pytest.approx(16), pytest.approx(45), 7.5)


def test_times_in_measures(context: RunContext, make_vector: Any) -> None:
    layer = make_vector("LINESTRING M (16 45 0, 17 46 1767225600.4)", srid=4326)
    root = parse(tools.export_to_gpx(layer, times_in_measures=True, context=context))
    assert [e.text for e in root.iter(f"{GPX}time")] == [
        *("1970-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
    ]
    assert not list(root.iter(f"{GPX}ele"))
    assert not list(
        parse(tools.export_to_gpx(layer, context=context)).iter(f"{GPX}time")
    )
    with pytest.raises(ToolError, match="has no measures"):
        tools.export_to_gpx(
            make_vector("LINESTRING(0 0, 1 1)"), times_in_measures=True, context=context
        )


# --- SVG


def test_svg(workspace: Workspace, context: RunContext, make_vector: Any) -> None:
    """A square of 100 m in a drawing 110 pixels wide, with a border of 5 pixels."""
    layer = with_fields(
        workspace,
        make_vector(
            "POLYGON((0 0, 100 0, 100 100, 0 100, 0 0), (25 25, 50 25, 50 50, 25 25))",
            "LINESTRING(0 0, 33.333 100)",
            "MULTIPOINT(50 50, 100 0)",
            "GEOMETRYCOLLECTION(POINT(0 0), LINESTRING(0 0, 1 1))",
            "POINT EMPTY",
        ),
        "c text, t text",
        [("#F80", "Č <b>"), (" ", None), ("orange", "x"), ("nocolour", ""), ("", "e")],
    )
    file = tools.export_to_svg(
        layer,
        **{"width": 110, "colour_field": "c", "title_field": "t", "fill": "none"},
        **{"line": "red", "line_width": 2, "point_size": 4},
        context=context,
    )
    assert file.name == "layer.svg"
    root = parse(file)
    assert root.get("viewBox") == "-5 -5 110 110"
    assert (root.get("width"), root.get("height")) == ("110", "110")
    [group] = root
    assert group.get("fill") == "none"
    assert group.get("stroke") == "#ff0000"
    assert group.get("stroke-width") == "2"
    area, line, dots, both = list(group)
    assert area.findtext(f"{SVG}title") == "Č <b>"
    path = area.find(f"{SVG}path")
    assert path is not None
    # The drawing starts at the top, so y is turned.
    assert path.get("d") == ("M0 100L100 100L100 0L0 0L0 100ZM25 75L50 75L50 50L25 75Z")
    assert path.get("fill") == "#ff8800"
    path = line.find(f"{SVG}path")
    assert path is not None
    assert path.attrib == {"fill": "none", "d": "M0 100L33.33 0"}
    found = [c.attrib for c in dots.findall(f"{SVG}circle")]
    assert found == [
        {"fill": "#ffa500", "cx": "50", "cy": "50", "r": "4"},
        {"fill": "#ffa500", "cx": "100", "cy": "100", "r": "4"},
    ]
    assert [c.tag.removeprefix(SVG) for c in both] == ["path", "circle"]
    assert '1 value in "c" are not colours' in log(context)
    assert "One pixel is 1 units of EPSG:3765" in log(context)


def test_svg_in_another_system(context: RunContext, make_vector: Any) -> None:
    """Degrees are drawn like the map, where 60 degrees north are stretched twice."""
    layer = make_vector("LINESTRING(0 60, 1 60)", "LINESTRING(0 60, 0 60.5)", srid=4326)
    root = parse(
        tools.export_to_svg(
            layer, width=1000, line_width=1, point_size=1, context=context
        )
    )
    height = float(root.get("height", "")) - 4
    assert height == pytest.approx(996 * 0.5 / np.cos(np.radians(60.25)), abs=1.5)
    assert "EPSG:3857" in log(context)
    tools.export_to_svg(layer, crs=32631, context=context)
    assert "EPSG:32631" in log(context)


def test_svg_of_one_point(context: RunContext, make_vector: Any) -> None:
    root = parse(tools.export_to_svg(make_vector("POINT(5 5)"), context=context))
    assert len(list(root.iter(f"{SVG}circle"))) == 1


# --- pictures


def pixels(file: File) -> tuple[np.ndarray, Any]:
    with rasterio.open(file.path) as source:
        return np.moveaxis(source.read(), 0, -1), source.profile


BOX = "POLYGON((0 0, 50 0, 50 100, 0 100, 0 0), (10 10, 30 10, 30 30, 10 30, 10 10))"
AROUND = "LINESTRING(0 0, 100 100)"


def test_picture(context: RunContext, make_vector: Any) -> None:
    """Colours are mixed with those below, and the place on the map is right."""
    area = make_vector(BOX, srid=3857, name="a")
    line = make_vector("LINESTRING(40 50, 100 50)", "POINT(80 80)", srid=3857)
    file = tools.map_to_image(
        [area, line],
        **{"width": 106, "colours": "#ff0000, blue", "opacity": 50, "line_width": 1},
        **{"point_size": 5, "background": "#ffff00"},
        extent=(-3, -3, 103, 103),
        context=context,
    )
    assert file.name == "map.tif"
    image, profile = pixels(file)
    assert image.shape == (106, 106, 3)
    assert profile["crs"].to_epsg() == 3857
    transform = profile["transform"]
    assert (transform.a, transform.e, transform.c, transform.f) == (1, -1, -3, 103)

    def at(x: float, y: float) -> tuple[int, ...]:
        column, row = ~transform * (x, y)
        return tuple(int(v) for v in image[int(row), int(column)])

    assert at(-2.5, -2.5) == (255, 255, 0)  # the background
    assert at(40.5, 20.5) == (255, 128, 0)  # half red, half yellow
    assert at(20.5, 20.5) == (255, 255, 0)  # the hole
    assert at(80.5, 80.5) == (0, 0, 255)  # the point
    assert at(84.5, 80.5) != (255, 255, 0)
    assert at(87.5, 80.5) == (255, 255, 0)
    assert at(0, 60)[1] < 80  # the border of the polygon
    assert at(70.5, 50)[2] > 100  # the line, which lies between two rows
    assert at(70.5, 53) == (255, 255, 0)


def test_size_and_system(context: RunContext, make_vector: Any) -> None:
    layer = make_vector("LINESTRING(0 0, 200 100)", name="Cesta č")
    file = tools.map_to_image(layer, width=212, crs=3765, context=context)
    assert file.name == "Cesta č.tif"
    image, profile = pixels(file)
    # 3 % of 200 m on each side: 212 m wide and 112 m high.
    assert image.shape == (112, 212, 3)
    assert profile["crs"].to_epsg() == 3765
    assert tuple(profile["transform"])[:6] == pytest.approx((1, 0, -6, 0, -1, 106))
    assert (image == 255).all(axis=2).mean() > 0.9
    # The line goes from the lower left to the upper right corner.
    dark = np.argwhere(~(image == 255).all(axis=2))
    assert dark.min(axis=0).tolist() == pytest.approx([6, 6], abs=3)
    assert dark.max(axis=0).tolist() == pytest.approx([106, 206], abs=3)


@pytest.mark.parametrize("background", ["none", ""])
def test_transparent_picture(
    context: RunContext, make_vector: Any, background: str
) -> None:
    area = make_vector(BOX, srid=3857)
    settings: dict[str, Any] = {
        **{"width": 106, "colours": "#ff0000", "opacity": 50, "background": background},
        **{"extent": (-3, -3, 103, 103), "context": context},
    }
    image, _ = pixels(tools.map_to_image(area, **settings))
    assert image.shape == (106, 106, 4)
    assert image[1, 104].tolist() == [0, 0, 0, 0]
    assert image[82, 43].tolist() == [255, 0, 0, 128]
    file = tools.map_to_image(area, format="PNG with world file (zip)", **settings)
    with zipfile.ZipFile(file.path) as archive:
        data = np.frombuffer(archive.read("layer.png"), "uint8")
    png = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    assert png is not None
    assert (png[..., [2, 1, 0, 3]] == image).all()


def test_png_with_a_position(
    tmp_path: Path, context: RunContext, make_vector: Any
) -> None:
    layer = make_vector(AROUND, name="Karta")
    settings: dict[str, Any] = {"width": 100, "crs": 3765, "context": context}
    file = tools.map_to_image(layer, format="PNG with world file (zip)", **settings)
    assert file.name == "Karta.zip"
    with zipfile.ZipFile(file.path) as archive:
        assert set(archive.namelist()) == {"Karta.png", "Karta.pgw", "Karta.prj"}
        archive.extractall(tmp_path / "out")
    image, profile = pixels(tools.map_to_image(layer, **settings))
    found, other = pixels(File(tmp_path / "out" / "Karta.png"))
    assert (found == image).all()
    assert other["transform"].almost_equals(profile["transform"])
    prj = (tmp_path / "out" / "Karta.prj").read_text()
    assert pyproj.CRS.from_wkt(prj).to_dict()["lon_0"] == 16.5


def test_far_shapes_do_not_disturb(context: RunContext, make_vector: Any) -> None:
    """Shapes that are much larger than the picture, or far away from it."""
    far = "LINESTRING(1000000000 0, 1000000000 9)"
    huge = "POLYGON((-1e9 -1e9, 1e9 -1e9, 1e9 1e9, -1e9 1e9, -1e9 -1e9))"
    file = tools.map_to_image(
        make_vector(far, huge, srid=3857),
        **{"width": 50, "colours": "#000000", "opacity": 100},
        extent=(1836828, 5643641, 1837111, 5643783),
        context=context,
    )
    image, _ = pixels(file)
    assert not image.any()


def test_only_selected_features(context: RunContext, make_vector: Any) -> None:
    layer = make_vector("POINT(10 10)", "POINT(90 90)", srid=3857)
    some = dataclasses.replace(layer, fids=(1,))
    settings: dict[str, Any] = {
        **{"width": 100, "extent": (0, 0, 100, 100), "context": context}
    }
    image, _ = pixels(tools.map_to_image(some, **settings))
    assert (image[90, 10] < 255).any()
    assert (image[10, 90] == 255).all()


def test_too_many_pixels(
    context: RunContext, make_vector: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drawings, "_MOST_PIXELS", 1000)
    with pytest.raises(ToolError, match="100 x 100 pixels; choose a smaller width"):
        tools.map_to_image(make_vector(AROUND), width=100, crs=3765, context=context)


def test_narrow_pictures(context: RunContext, make_vector: Any) -> None:
    """A line to the north does not give an endless picture."""
    layer = make_vector("LINESTRING(5 0, 5 10000)")
    image, _ = pixels(tools.map_to_image(layer, width=20, crs=3765, context=context))
    assert 100 < image.shape[0] <= 200
    assert (image[60, 9:11] < 255).any()
    root = parse(tools.export_to_svg(layer, width=110, context=context))
    assert (root.get("width"), root.get("height")) == ("110", "1010")
    [path] = root.iter(f"{SVG}path")
    assert path.get("d") == "M50 1000L50 0"


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("export_to_gpx", {"name_field": "x"}, 'no field "x"'),
        ("export_to_gpx", {"time_field": "name"}, "does not hold dates"),
        ("export_to_svg", {"fill": "#12"}, 'fill: "#12" is not a colour'),
        ("export_to_svg", {"line": "none", "fill": ""}, "Choose a colour"),
        ("export_to_svg", {"width": 1}, "at least 10"),
        ("map_to_image", {"colours": "red, blue"}, "2 colours for 1 layers"),
        ("map_to_image", {"colours": "reddish"}, "is not a colour"),
        ("map_to_image", {"extent": (0, 0, 0, 5)}, "extent has no area"),
        ("map_to_image", {"crs": 999999}, "system is not known"),
    ],
)
def test_errors(
    context: RunContext, make_vector: Any, tool: str, settings: Any, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_vector(AROUND), **settings, context=context)


@pytest.mark.parametrize("tool", ["export_to_gpx", "export_to_svg", "map_to_image"])
def test_nothing_to_draw(context: RunContext, make_vector: Any, tool: str) -> None:
    empty = tools.extract_by_expression(
        make_vector("POINT(1 1)"), expression="false", context=context
    )
    with pytest.raises(ToolError, match="no features with a geometry"):
        tools[tool](empty, context=context)
