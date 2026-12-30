"""Vector creation: shapes from text, photos and codes that need reading in Python."""

from __future__ import annotations

import contextlib
import datetime
import re
import unicodedata
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import rasterio
from psycopg import sql
from rasterio.errors import NotGeoreferencedWarning, RasterioError

from mapviewer.context import RunContext
from mapviewer.data import File, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.files import input_driver
from mapviewer.library._files import Source, find_sources
from mapviewer.library._relations import fetch
from mapviewer.library._shapes import (
    RESULT,
    metric_of,
    number,
    transformed,
)
from mapviewer.library._vertices import store_shapes, write_part
from mapviewer.library.vector_creation import (
    ROWS,
    from_rows,
    point_from_coordinates,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

Places = list[tuple[float, float]]


def _shapes_from_text(
    context: RunContext,
    rows: Table,
    fields: Sequence[str],
    read: Callable[..., Places | None],
    *,
    name: str,
    reason: str,
) -> Vector:
    """Create a point or line in degrees for each row, from what its text says.

    Args:
        context: Context of the run.
        rows: The table.
        fields: Fields whose text goes to ``read``, in this order.
        read: Returns longitudes and latitudes, or ``None`` if the text is wrong.
        name: Put after the name of the table.
        reason: Why rows are left out, for the log.
    """
    ws = Workspace.of(context)
    texts = sql.SQL(", ").join(
        sql.SQL("{}::text").format(identifier("r", field))
        for field in fields
        if ws.column(rows, field)
    )
    found = fetch(
        ws,
        sql.SQL("SELECT r.fid, {} FROM {} AS r ORDER BY r.fid").format(
            texts, ws.relation(rows)
        ),
    )

    def shapes() -> Any:
        for start in range(0, len(found), 10_000):
            context.progress(0.8 * start / len(found))
            block = []
            for fid, *values in found[start : start + 10_000]:
                places = None if None in values else read(*values)
                if places:
                    kind = "point" if len(places) == 1 else "line"
                    block.append((fid, write_part(kind, [np.array(places)]), ()))
            yield block

    stored = store_shapes(context, shapes())
    shape = sql.SQL(
        "(SELECT ST_SetSRID(s.shape, 4326) FROM {} AS s WHERE s.id = r.fid)"
    ).format(stored)
    return from_rows(context, rows, shape, srid=4326, name=name, reason=reason)


# --- degrees, minutes and seconds


def _tokens(text: str) -> list[str] | None:
    """Return the numbers and the letters N, S, E and W of a text, in their order.

    Symbols are skipped. With any other letter there is nothing that can be read.
    """
    # A comma is only a decimal one if there is no point in the text.
    mark = r"\." if "." in text else "[.,]"
    pattern = rf"(?:(?<!\d)[-+\u2212])?\d+(?:{mark}\d+)?|[^\W\d_]"
    tokens = [
        t.upper().replace("\u2212", "-").replace(",", ".")
        for t in re.findall(pattern, text)
    ]
    if any(t.isalpha() and t not in "NSEW" for t in tokens):
        return None
    return tokens


def _angle(tokens: list[str], letters: str) -> float | None:
    """Return an angle in degrees, from degrees, minutes, seconds and a letter.

    Args:
        tokens: One to three numbers, with a letter before, after or not at all.
        letters: The letter for positive and the one for negative angles.
    """
    named = [t for t in tokens if t.isalpha()]
    numbers = [t for t in tokens if not t.isalpha()]
    if (
        len(named) > 1
        or not 1 <= len(numbers) <= 3
        or (named and named[0] not in letters)
    ):
        return None
    if any("." in t for t in numbers[:-1]) or any(t[0] in "+-" for t in numbers[1:]):
        return None
    size, *parts = (abs(float(t)) for t in numbers)
    if any(part >= 60 for part in parts):
        return None
    size += sum(part / 60**i for i, part in enumerate(parts, 1))
    negative = numbers[0][0] == "-"
    if named and negative:
        return None
    limit = 90 if letters == "NS" else 180
    if size > limit:
        return None
    return -size if negative or named == [letters[1]] else size


def read_degrees(latitude: str, longitude: str) -> Places | None:
    """Return a place from two texts; nothing if they are not angles."""
    parts = _tokens(latitude), _tokens(longitude)
    if parts[0] is None or parts[1] is None:
        return None
    y, x = _angle(parts[0], "NS"), _angle(parts[1], "EW")
    return None if x is None or y is None else [(x, y)]


def read_pair(text: str, latitude_first: bool = True) -> Places | None:
    """Return a place from one text with both angles; nothing if there are not two.

    Args:
        text: Such as ``45° 48' 36" N, 15° 58' 40" E`` or ``45.81, 15.98``.
        latitude_first: The order, if there are no letters that tell it.
    """
    tokens = _tokens(text)
    if not tokens:
        return None
    named = [i for i, t in enumerate(tokens) if t.isalpha()]
    middle = len(tokens) // 2
    if len(named) == 2:
        # The letters are before or after their numbers.
        middle = named[1] if named[0] == 0 else named[0] + 1
    elif named:
        return None
    first, second = tokens[:middle], tokens[middle:]
    if len(first) != len(second):
        return None
    if named:
        latitude_first = tokens[named[0]] in "NS"
    y, x = (first, second) if latitude_first else (second, first)
    latitude, longitude = _angle(y, "NS"), _angle(x, "EW")
    if latitude is None or longitude is None:
        return None
    return [(longitude, latitude)]


@tools.tool(
    "points_from_latitude_and_longitude_text",
    "Points from latitude and longitude text",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "latitude_field",
            "field",
            help="Field with the latitude as text, or with latitude and longitude",
        ),
        Param(
            "longitude_field",
            "field",
            None,
            help="Field with the longitude; empty if both are in the first field",
        ),
        Param(
            "order",
            "choice",
            "latitude first",
            choices=("latitude first", "longitude first"),
            help="Only for one field without the letters N, S, E and W",
        ),
    ],
)
def points_from_latitude_and_longitude_text(
    context: RunContext,
    rows: Table,
    latitude_field: str,
    longitude_field: str | None,
    order: str,
) -> Vector:
    """Create a point for each row, from angles written as text.

    Degrees, minutes and seconds can be written in many ways: 45° 48' 36.5" N,
    N 45 48.6, 45-48-36 or -15.98. The letters N, S, E and W can be before or after the
    numbers; without letters, negative angles are south and west. A decimal comma is
    understood, if there is no point in the same text.

    The result is in EPSG:4326. Rows whose text cannot be read without doubt are left
    out; the log has their number. Use "Points from table" for columns with numbers.
    """
    reason = "the text is not a latitude and longitude"
    if longitude_field is not None:
        return _shapes_from_text(
            context,
            rows,
            (latitude_field, longitude_field),
            read_degrees,
            name="points",
            reason=reason,
        )
    return _shapes_from_text(
        context,
        rows,
        (latitude_field,),
        lambda text: read_pair(text, order == "latitude first"),
        name="points",
        reason=reason,
    )


# --- encoded lines


def read_polyline(text: str, digits: int) -> Places | None:
    """Return the vertices of an encoded polyline; nothing if it is not one.

    Args:
        text: Differences between coordinates, five bits in each letter.
        digits: Digits after the point that were kept.
    """
    values = []
    value = shift = 0
    for letter in text.strip():
        bits = ord(letter) - 63
        if not 0 <= bits < 64 or shift > 60:
            return None
        value |= (bits & 31) << shift
        shift += 5
        if bits < 32:
            values.append(~(value >> 1) if value & 1 else value >> 1)
            value = shift = 0
    if shift or len(values) < 4 or len(values) % 2:
        return None
    places = np.cumsum(np.array(values, float).reshape(-1, 2), axis=0) / 10**digits
    if np.abs(places[:, 0]).max() > 90 or np.abs(places[:, 1]).max() > 360:
        return None
    return [(x, y) for y, x in places.tolist()]


@tools.tool(
    "lines_from_encoded_polyline",
    "Lines from encoded polyline",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "polyline_field", "field", help="Field of the table with the encoded lines"
        ),
        Param(
            "digits",
            "choice",
            "5",
            choices=("5", "6"),
            help="Digits after the point: 5 for Google and OSRM, 6 for Valhalla and"
            " OSRM's polyline6. With the wrong one, lines are ten times too large or"
            " small",
        ),
    ],
)
def lines_from_encoded_polyline(
    context: RunContext, rows: Table, polyline_field: str, digits: str
) -> Vector:
    """Create a line for each row, from the compact text that routing services give.

    Such text looks like _p~iF~ps|U_ulLnnqC. The result is in EPSG:4326. Rows whose text
    is not an encoded line with two vertices or more are left out; the log has their
    number.
    """
    return _shapes_from_text(
        context,
        rows,
        (polyline_field,),
        lambda text: read_polyline(text, int(digits)),
        name="lines",
        reason="the text is not an encoded line",
    )


# --- letters

LETTERS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 !\"&'()+,-./:;=?`|"
)
"""What the font of PostGIS has."""
_WITHOUT = str.maketrans({"đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ß": "ss", "ø": "o"})
_CAPITAL = 73.8
"""Height of a capital letter in that font."""


def plain_letters(text: str) -> str:
    """Return a text without accents.

    Raises:
        ToolError: If it has letters that cannot be drawn.
    """
    found = unicodedata.normalize("NFD", text.translate(_WITHOUT))
    plain = "".join(c for c in found if not unicodedata.combining(c))
    if missing := sorted(set(plain) - LETTERS):
        raise ToolError(f"These characters cannot be drawn: {' '.join(missing)}")
    return plain


@tools.tool(
    "letters_as_polygons",
    "Letters as polygons",
    outputs=[RESULT],
    params=[
        Param("text", "text", help="One line of text"),
        Param("x", "number", help="Easting or longitude of the start of the text"),
        Param("y", "number", help="Northing or latitude of the line it stands on"),
        Param("crs", "crs", 4326, help="Coordinate system of the place and the result"),
        Param(
            "height",
            "number",
            100.0,
            minimum=0.001,
            maximum=1_000_000,
            help="Metres of a capital letter",
        ),
        Param(
            "angle",
            "number",
            0.0,
            minimum=-360,
            maximum=360,
            help="Degrees, counter-clockwise; 90 runs from south to north",
        ),
    ],
)
def letters_as_polygons(
    context: RunContext,
    text: str,
    x: float,
    y: float,
    crs: int | str,
    height: float,
    angle: float,
) -> Vector:
    """Draw a text as polygons that lie on the map and grow with it.

    This suits titles and labels that have to stay at their size and place on the
    ground, or be cut out of other layers. The result is one feature with the field
    ``text``. The font has the letters A to Z, digits and common signs; accents are left
    out, so Č becomes C.
    """
    plain = plain_letters(text).strip()
    if not plain:
        raise ToolError("text: enter some letters")
    if plain != text.strip():
        context.log("Accents were left out, because the font does not have them")
    ws = Workspace.of(context)
    place = point_from_coordinates.function(context, x, y, crs, text)
    metric = metric_of(context, place)
    start = transformed(sql.SQL("ST_GeometryN(p.geom, 1)"), place.srid, metric)
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom, %(text)s::text AS text FROM {} AS p").format(
            transformed(
                sql.SQL(
                    "ST_SetSRID(ST_Translate(ST_Rotate(ST_Scale(ST_SetSRID("
                    "ST_Letters(%(plain)s::text), 0), {scale}, {scale}),"
                    " radians({angle})), ST_X({start}), ST_Y({start})), {metric})"
                ).format(
                    scale=number(height / _CAPITAL),
                    angle=number(angle),
                    start=start,
                    metric=sql.Literal(metric),
                ),
                metric,
                place.srid,
            ),
            ws.relation(place),
        ),
        {"text": text, "plain": plain},
        srid=place.srid,
        name=text[:60],
        context=context,
    )


# --- photos

PHOTOS = (".jpg", ".jpeg", ".tif", ".tiff")
_VALUE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def photo_position(tags: Mapping[str, str]) -> dict[str, Any] | None:
    """Return where a photo was taken; nothing if it does not say so.

    Args:
        tags: EXIF entries as GDAL gives them, such as ``(45) (48) (36.5)``.
    """

    def values(name: str) -> list[float]:
        return [float(v) for v in _VALUE.findall(tags.get(f"EXIF_{name}", ""))]

    place = {}
    for name, letter, limit in (("Latitude", "S", 90), ("Longitude", "W", 180)):
        angle = values(f"GPS{name}")
        if not 1 <= len(angle) <= 3:
            return None
        size = sum(part / 60**i for i, part in enumerate(angle))
        if not 0 <= size <= limit:
            return None
        mark = tags.get(f"EXIF_GPS{name}Ref", "").strip().upper()
        place[name.lower()] = -size if mark == letter else size
    if place["latitude"] == place["longitude"] == 0:
        return None  # what cameras write if they do not know the place
    altitude = values("GPSAltitude")[:1]
    if altitude and "1" in tags.get("EXIF_GPSAltitudeRef", ""):
        altitude = [-altitude[0]]
    direction = values("GPSImgDirection")[:1]
    time = None
    text = tags.get("EXIF_DateTimeOriginal") or tags.get("EXIF_DateTime") or ""
    with contextlib.suppress(ValueError):
        time = datetime.datetime.strptime(text.strip(), "%Y:%m:%d %H:%M:%S")
    return {
        **place,
        "taken": time,
        "altitude": altitude[0] if altitude else None,
        "direction": direction[0] % 360 if direction else None,
        "camera": tags.get("EXIF_Model", "").strip("\0 ") or None,
    }


def _photo_tags(source: Source) -> dict[str, str]:
    """Return the EXIF entries of a photo."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        try:
            with (
                source.errors(),
                rasterio.open(source.path, driver=input_driver(source.path)) as file,
            ):
                return {**file.tags(), **file.tags(ns="EXIF")}
        except RasterioError:
            raise ToolError(
                f"{source.label} cannot be read; it may be damaged, or no photo"
            ) from None


@tools.tool(
    "import_geotagged_photos",
    "Import geotagged photos",
    inputs=[
        Port(
            "photos",
            "file",
            many=True,
            help="Photos (JPEG or TIFF), or zip archives with photos",
        )
    ],
    outputs=[RESULT],
)
def import_geotagged_photos(context: RunContext, photos: list[File]) -> Vector:
    """Create a point where each photo was taken.

    The place comes from the photo itself (EXIF), if the camera or phone stored it.
    Fields: ``photo`` (name of the file), ``taken`` (date and time of the camera),
    ``altitude`` in metres, ``direction`` in degrees clockwise from north, and
    ``camera``; they are empty if the photo does not have them. The pictures themselves
    are not stored.

    The result is in EPSG:4326. Photos without a place are left out; the log lists them.
    Many programs and services remove the place when they send or edit a photo.
    """
    ws = Workspace.of(context)
    sources = [s for photo in photos for s in find_sources(ws, photo, PHOTOS)]
    found, without = [], []
    for i, source in enumerate(sources):
        context.progress(0.9 * i / len(sources))
        position = photo_position(_photo_tags(source))
        if position is None:
            without.append(source.label)
        else:
            found.append({"photo": source.label, **position})
    if without:
        more = f" and {len(without) - 10} more" if len(without) > 10 else ""
        context.log(
            f"Photos without a place: {', '.join(without[:10])}{more}", "warning"
        )
    if not found:
        raise ToolError("None of the photos says where it was taken")
    types = {
        "photo": "text[]",
        "longitude": "double precision[]",
        "latitude": "double precision[]",
        "taken": "timestamp[]",
        "altitude": "double precision[]",
        "direction": "double precision[]",
        "camera": "text[]",
    }
    lists = sql.SQL(", ").join(
        sql.SQL("{}::{}").format(
            sql.Placeholder(name),
            sql.SQL(type_),  # type: ignore[arg-type]
        )
        for name, type_ in types.items()
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT ST_SetSRID(ST_MakePoint(s.x, s.y), 4326) AS geom, s.photo, s.taken,"
            " s.altitude, s.direction, s.camera FROM unnest({}) WITH ORDINALITY"
            " AS s(photo, x, y, taken, altitude, direction, camera, n) ORDER BY s.n"
        ).format(lists),
        {name: [row[name] for row in found] for name in types},
        srid=4326,
        name="Photos",
        context=context,
    )
