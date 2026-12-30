"""Shapes from text, photos and codes."""

from __future__ import annotations

import datetime
import math
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mapviewer import File, RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library.vector_text_shapes import (
    plain_letters,
    read_degrees,
    read_pair,
    read_polyline,
)
from mapviewer.postgis import Workspace
from photo_files import Position, photo
from psycopg import sql

from conftest import approx, read_rows

library.load()

MakeTable = Callable[..., Table]
MakeVector = Callable[..., Vector]


@pytest.fixture
def make_table(workspace: Workspace) -> MakeTable:
    """Create a table with the text fields ``a %`` and ``b``."""

    def _make(*rows: tuple[str | None, ...]) -> Table:
        values = sql.SQL(", ").join(
            sql.SQL("({}, {})").format(
                *(sql.SQL("%({})s::text").format(sql.SQL(f"v{i}_{j}")) for j in (0, 1))  # ty: ignore[invalid-argument-type]
            )
            for i in range(len(rows))
        )
        return workspace.create_table(
            sql.SQL('SELECT v.a AS "a %%", v.b FROM (VALUES {}) AS v(a, b)').format(
                values
            ),
            {
                f"v{i}_{j}": (*row, None)[j]
                for i, row in enumerate(rows)
                for j in (0, 1)
            },
            name="rows",
        )

    return _make


# --- angles

WANTED = [(15 + 58 / 60 + 40 / 3600, 45.81)]


@pytest.mark.parametrize(
    "text",
    [
        "45° 48' 36\" N, 15° 58' 40\" E",
        "45°48\N{PRIME}36\N{DOUBLE PRIME}N 15°58\N{PRIME}40\N{DOUBLE PRIME}E",
        "N45 48 36 E15 58 40",
        "n 45 48 36, e 15 58 40",
        "45-48-36N, 15-58-40E",
        "45:48:36 N / 15:58:40 E",
        "15° 58' 40\" E, 45° 48' 36\" N",
        "45 48 36 15 58 40",
        "+45 48 36.00 +15 58 40.00",
        "45°48'36,0\"N 15°58'40,0\"E",
    ],
)
def test_ways_to_write_a_place(text: str) -> None:
    [place] = read_pair(text) or [(0, 0)]
    assert place == pytest.approx(WANTED[0])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("45.81, 15.98", (15.98, 45.81)),
        ("45.81,-15.98", (-15.98, 45.81)),
        ("-45,81 -15,98", (-15.98, -45.81)),
        ("\u221245.81 15.98", (15.98, -45.81)),
        ("45,81;15,98", (15.98, 45.81)),
        ("45 48.6 S 15 30 W", (-15.5, -45.81)),
        ("0 30 S 0 30 W", (-0.5, -0.5)),
        ("-0 30, -0 30", (-0.5, -0.5)),
        ("90 180", (180, 90)),
        ("0, 0", (0, 0)),
    ],
)
def test_angles_of_a_pair(text: str, expected: tuple[float, float]) -> None:
    [place] = read_pair(text) or [(999, 999)]
    assert place == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        *("", " ", "nothing", "45.81", "45 48 36", "45 48 36 15 58", "45,15"),
        *("91, 15", "45, 181", "45 60, 15 0", "45 48 60 N 15 58 40 E"),
        *("45.5 48 N, 15.5 58 E", "45 -48, 15 58", "-45 N, 15 E", "45 N 15 N"),
        *("45 E 15 N 3", "45 N, 15", "45 48 36 7 15 58 40 7", "45d48m N 15d58m E"),
        "45 N 15 E 0 W",
    ],
)
def test_text_that_is_no_place(text: str) -> None:
    """What cannot be read without doubt is not read at all."""
    assert read_pair(text) is None


def test_order_and_two_texts() -> None:
    assert read_pair("15.98 45.81", latitude_first=False) == [(15.98, 45.81)]
    # letters are stronger than the setting
    assert read_pair("45.81 N 15.98 E", latitude_first=False) == [(15.98, 45.81)]
    assert read_degrees("45 30", "W 15 30") == [(-15.5, 45.5)]
    for pair in (
        ("45 E", "15 N"),
        ("45", ""),
        ("x", "15"),
        ("45", "15 y"),
        ("91", "1"),
    ):
        assert read_degrees(*pair) is None


@pytest.mark.integration
def test_points_from_text(
    workspace: Workspace, make_table: MakeTable, context: RunContext
) -> None:
    rows = make_table(
        ("45 30 N", "15 30 E"), ("45,5", None), ("x", "15"), ("-45.5", "15.5 W")
    )
    result = tools.points_from_latitude_and_longitude_text(
        rows, latitude_field="a %", longitude_field="b", context=context
    )
    assert result.srid == 4326
    columns = 'fid, "a %%", ST_AsText(geom)'
    assert read_rows(workspace, result, columns.replace("%%", "%")) == [
        (1, "45 30 N", "MULTIPOINT((15.5 45.5))"),
        (4, "-45.5", "MULTIPOINT((-15.5 -45.5))"),
    ]
    assert context.entries[-1].message.startswith("2 rows were left out: the text")

    pairs = make_table(("16.5 45.5",), (None,))
    for order, wanted in (
        ("latitude first", (45.5, 16.5)),
        ("longitude first", (16.5, 45.5)),
    ):
        result = tools.points_from_latitude_and_longitude_text(
            pairs, latitude_field="a %", order=order, context=context
        )
        assert read_rows(workspace, result, "ST_XMin(geom), ST_YMin(geom)") == [wanted]


# --- encoded lines


def encoded(places: list[tuple[float, float]], digits: int) -> str:
    """Encode latitudes and longitudes as the description by Google says."""
    text, before = "", (0, 0)
    for place in places:
        now = tuple(round(v * 10**digits) for v in place)
        for value in (now[0] - before[0], now[1] - before[1]):
            rest = value << 1 if value >= 0 else ~(value << 1)
            while rest >= 32:
                text += chr((32 | (rest & 31)) + 63)
                rest >>= 5
            text += chr(rest + 63)
        before = (now[0], now[1])
    return text


def test_the_published_example() -> None:
    assert read_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@", 5) == approx(
        [(-120.2, 38.5), (-120.95, 40.7), (-126.453, 43.252)]
    )


@pytest.mark.parametrize("digits", [5, 6])
def test_polylines_there_and_back(digits: int) -> None:
    rng = np.random.default_rng(digits)
    places = np.column_stack(
        [rng.uniform(-90, 90, 30), rng.uniform(-180, 180, 30)]
    ).round(digits)
    found = read_polyline(encoded(places.tolist(), digits), digits)
    assert found is not None
    assert np.array(found)[:, ::-1] == pytest.approx(places, abs=10**-digits / 100)


@pytest.mark.parametrize(
    "text", ["", "x", "_p~iF~ps|U", "_p~iF~ps|U_ulLnnq", "čž", "_p~iF ~ps|U", "~" * 80]
)
def test_text_that_is_no_polyline(text: str) -> None:
    assert read_polyline(text, 5) is None


@pytest.mark.integration
def test_lines_from_text(
    workspace: Workspace, make_table: MakeTable, context: RunContext
) -> None:
    text = encoded([(45, 16), (45.5, 16.5)], 6)
    rows = make_table((text,), ("nonsense!",), (None,))
    result = tools.lines_from_encoded_polyline(
        rows, polyline_field="a %", digits="6", context=context
    )
    assert read_rows(workspace, result, "fid, ST_AsText(geom)") == [
        (1, "MULTILINESTRING((16 45,16.5 45.5))")
    ]
    # Ten times too large is outside of the world.
    wrong = tools.lines_from_encoded_polyline(
        rows, polyline_field="a %", context=context
    )
    assert read_rows(workspace, wrong, "fid") == []


# --- letters


def test_plain_letters() -> None:
    assert plain_letters("Čćžšđ ĐŁ é") == "Cczsd DL e"
    with pytest.raises(ToolError, match=r"cannot be drawn: \# я"):
        plain_letters("a #я")


@pytest.mark.integration
def test_letters(workspace: Workspace, context: RunContext) -> None:
    """The letter H is as high as wanted, stands on the line and starts at the place."""
    result = tools.letters_as_polygons(
        text="H", x=500, y=1000, crs=3765, height=50, context=context
    )
    box = "ST_XMin(geom), ST_YMin(geom), ST_YMax(geom), text"
    assert read_rows(workspace, result, box) == approx([(500, 1000, 1050, "H")])
    turned = tools.letters_as_polygons(
        text="H", x=500, y=1000, crs=3765, height=50, angle=90, context=context
    )
    box = "ST_XMin(geom), ST_XMax(geom), ST_YMin(geom)"
    assert read_rows(workspace, turned, box) == approx([(450, 500, 1000)])
    longer = tools.letters_as_polygons(
        text="Žaba?", x=500, y=1000, crs=3765, context=context
    )
    [(text, parts, valid)] = read_rows(
        workspace, longer, "text, ST_NumGeometries(geom), ST_IsValid(geom)"
    )
    assert (text, parts, valid) == ("Žaba?", 6, True)  # the ? has two parts
    assert "Accents were left out" in "".join(e.message for e in context.entries)


@pytest.mark.integration
def test_letters_in_degrees(workspace: Workspace, context: RunContext) -> None:
    result = tools.letters_as_polygons(text="H", x=16, y=60, context=context)
    corner = "ST_SetSRID(ST_MakePoint(ST_XMin(geom), {}(geom)), 4326)::geography"
    height = f"ST_Distance({corner.format('ST_YMin')}, {corner.format('ST_YMax')})"
    [(size,)] = read_rows(workspace, result, height)
    assert size == pytest.approx(100, rel=0.02)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"text": "  "}, "enter some letters"),
        ({"text": "#"}, "cannot be drawn"),
        ({"text": "a", "x": 500, "y": 10}, "not degrees"),
        ({"text": "a", "height": 0}, "at least"),
    ],
)
def test_wrong_letters(
    context: RunContext, settings: dict[str, Any], message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.letters_as_polygons(**{"x": 16, "y": 45, **settings}, context=context)


# --- photos


@pytest.mark.integration
def test_photos(workspace: Workspace, context: RunContext, tmp_path: Path) -> None:
    folder = tmp_path / "in"
    folder.mkdir()
    pictures = {
        "a č.jpg": photo(
            Position((45, 48, 36.5), (15, 58, 40), "NE", 122.4, 271.25),
            taken="2026:05:01 10:20:30",
            camera="Kamera 5",
        ),
        "b.JPEG": photo(Position((45.5, 0, 0), (15, 30.5, 0), "SW", -3)),
        "none.jpg": photo(None, taken="2026:05:01 10:20:30"),
        "zero.jpg": photo(Position((0, 0, 0), (0, 0, 0))),
    }
    for name, data in pictures.items():
        (folder / name).write_bytes(data)
    files = [File(folder / name, name) for name in pictures]
    result = tools.import_geotagged_photos(files, context=context)
    assert result.srid == 4326
    columns = "photo, ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1)),"
    columns += " altitude, direction, camera, taken"
    first = (15 + 58 / 60 + 40 / 3600, 45 + 48 / 60 + 36.5 / 3600)
    second = (-15 - 30.5 / 60, -45.5)
    rows = read_rows(workspace, result, columns)
    assert rows == approx(
        [
            (
                *("a č.jpg", *first, 122.4, 271.25, "Kamera 5"),
                datetime.datetime(2026, 5, 1, 10, 20, 30),
            ),
            ("b.JPEG", *second, -3, None, None, None),
        ]
    )
    message = "Photos without a place: none.jpg, zero.jpg"
    assert message in [entry.message for entry in context.entries]

    with pytest.raises(ToolError, match="None of the photos"):
        tools.import_geotagged_photos(files[2:], context=context)


@pytest.mark.integration
def test_photos_in_an_archive(
    workspace: Workspace, context: RunContext, tmp_path: Path
) -> None:
    path = tmp_path / "photos.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("trip/1.jpg", photo(Position((45, 0, 0), (16, 0, 0))))
        archive.writestr("notes.txt", "hello")
    result = tools.import_geotagged_photos([File(path, "photos.zip")], context=context)
    assert read_rows(workspace, result, "photo, ST_AsText(geom)") == [
        ("trip/1.jpg", "MULTIPOINT((16 45))")
    ]


@pytest.mark.integration
def test_files_that_are_no_photos(context: RunContext, tmp_path: Path) -> None:
    (tmp_path / "broken.jpg").write_bytes(b"this is text")
    (tmp_path / "text.txt").write_bytes(b"this is text")
    with pytest.raises(ToolError, match=r"broken\.jpg cannot be read"):
        tools.import_geotagged_photos([File(tmp_path / "broken.jpg")], context=context)
    with pytest.raises(ToolError, match=r"cannot read text\.txt"):
        tools.import_geotagged_photos([File(tmp_path / "text.txt")], context=context)


def test_degrees_are_not_radians() -> None:
    """The seconds count: one is about 31 m of latitude."""
    [(_, one)] = read_degrees("45 0 0", "15") or [(0, 0)]
    [(_, two)] = read_degrees("45 0 1", "15") or [(0, 0)]
    assert math.radians(two - one) * 6_371_000 == pytest.approx(30.9, abs=0.1)
