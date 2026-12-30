"""Import, export and web: layers for GPS devices, and as drawings and pictures."""

from __future__ import annotations

import dataclasses
import math
import re
import shutil
import zipfile
from collections.abc import Iterator, Sequence
from typing import Any
from xml.sax.saxutils import escape

import cv2
import numpy as np
import rasterio
from psycopg import sql
from rasterio import Affine

from mapviewer.context import RunContext
from mapviewer.data import File, Vector
from mapviewer.errors import ToolError
from mapviewer.library._exports import file_stem
from mapviewer.library._fields import Rows
from mapviewer.library._raster import read_crs
from mapviewer.library._shapes import (
    LAYER,
    is_geographic,
    number,
    srid_of,
    transformed,
)
from mapviewer.library._vertices import read_parts, stream
from mapviewer.library.attribute_sky import zone_of
from mapviewer.library.file_exports import DEGREES, LAYERS, RESULT, _folder
from mapviewer.library.raster_bands import read_colour
from mapviewer.library.raster_files import _prj
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, tools

_NOT_IN_XML = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _xml(text: str) -> str:
    """Return a text for XML; characters that it cannot hold are left out."""
    return escape(_NOT_IN_XML.sub("", text), {'"': "&quot;"})


def _texts(
    t: Rows, values: Sequence[sql.Composable], ids: Sequence[int]
) -> dict[int, tuple[Any, ...]]:
    """Return values of some features by their ids."""
    if not values:
        return {}
    found = t.query(
        sql.SQL("SELECT t.fid, {} FROM {} AS t WHERE t.fid = ANY({}::bigint[])").format(
            sql.SQL(", ").join(values), t.source, sql.Literal(list(ids))
        )
    )
    return {row[0]: row[1:] for row in found}


# --- GPS


@tools.tool(
    "export_to_gpx",
    "Export to GPX",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("name_field", "field", None, help="Field with the name of each feature"),
        Param(
            "description_field",
            "field",
            None,
            help="Field with the text that the device shows for a feature",
        ),
        Param(
            "time_field",
            "field",
            None,
            help="Field with the date and time of each point; only for points",
        ),
        Param(
            "time_zone",
            "text",
            "UTC",
            help="Zone of these times, such as Europe/Zagreb. Not used if the field"
            " stores a time zone",
        ),
        Param(
            "lines_as",
            "choice",
            "tracks",
            choices=("tracks", "routes"),
            help="Tracks are drawn on the map. A route is a list of turning points that"
            " the device guides you along; many devices take at most 250",
        ),
        Param(
            "times_in_measures",
            "boolean",
            False,
            help="The measures (M) of the lines are seconds since 1970, as in tracks"
            " made from points; write them as times",
        ),
    ],
)
def export_to_gpx(
    context: RunContext,
    layer: Vector,
    name_field: str | None,
    description_field: str | None,
    time_field: str | None,
    time_zone: str,
    lines_as: str,
    times_in_measures: bool,
) -> File:
    """Save a layer for GPS devices, sports watches and hiking apps.

    Points become waypoints, and lines tracks or routes. The borders of polygons are
    saved like lines. Heights are kept, and coordinates are written in EPSG:4326, as the
    format demands. Other fields are not saved.
    """
    ws = Workspace.of(context)
    t = Rows(context, layer)
    values = [
        t.text(field) if field else sql.SQL("NULL")
        for field in (name_field, description_field)
    ]
    if time_field is None:
        values.append(sql.SQL("NULL"))
    else:
        time = t.date(time_field)
        if "with time zone" not in t.column(time_field).type:
            zone = zone_of(t, time_zone)
            time = sql.SQL("(({})::timestamp AT TIME ZONE {})").format(time, zone)
        values.append(
            sql.SQL(
                "CASE WHEN isfinite({v}) AND {v} >= '0002-01-01' AND"
                " {v} < '9999-12-31' THEN to_char({v} AT TIME ZONE 'UTC',"
                ' \'YYYY-MM-DD"T"HH24:MI:SS"Z"\') END'
            ).format(v=time)
        )
    dest = _folder(ws) / f"{file_stem(layer.name)}.gpx"
    # The order of the parts is fixed, so the lines wait in a second file.
    rest = ws.new_file(".xml")
    flags = _Dimensions.of(ws, layer)
    if times_in_measures and not flags.m:
        raise ToolError("The layer has no measures")
    points = lines = 0
    with (
        dest.open("w", encoding="utf-8") as first,
        rest.open("w", encoding="utf-8") as second,
    ):
        first.write(
            '<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1"'
            ' creator="Map Viewer" xmlns="http://www.topografix.com/GPX/1/1">\n'
        )
        for rows in stream(context, layer, DEGREES):
            texts = _texts(t, values, [fid for fid, _ in rows])
            for fid, shape in rows:
                name, description, moment = texts[fid]
                about = "".join(
                    f"<{tag}>{_xml(text)}</{tag}>"
                    for tag, text in (("name", name), ("desc", description))
                    if text
                )
                paths = []
                for kind, parts in read_parts(shape):
                    if kind != "point":
                        paths += parts
                        continue
                    points += 1
                    first.write(
                        _place("wpt", parts[0][0], flags, moment, about, False) + "\n"
                    )
                if not paths:
                    continue
                lines += 1
                tag = "trkpt" if lines_as == "tracks" else "rtept"
                texts_ = [
                    "".join(
                        _place(tag, v, flags, None, "", times_in_measures) for v in path
                    )
                    for path in paths
                ]
                if lines_as == "tracks":
                    inner = "".join(f"<trkseg>{text}</trkseg>" for text in texts_)
                    second.write(f"<trk>{about}{inner}</trk>\n")
                else:
                    second.writelines(f"<rte>{about}{text}</rte>\n" for text in texts_)
    with dest.open("a", encoding="utf-8") as first, rest.open(encoding="utf-8") as more:
        shutil.copyfileobj(more, first)
        first.write("</gpx>\n")
    if not points and not lines:
        raise ToolError(f"{layer.name or 'The layer'} has no features with a geometry")
    context.log(f"{points} waypoints, {lines} features as {lines_as}")
    return File(dest, dest.name)


@dataclasses.dataclass(slots=True, frozen=True)
class _Dimensions:
    """Whether a layer has heights and measures."""

    z: bool
    m: bool

    @classmethod
    def of(cls, ws: Workspace, layer: Vector) -> _Dimensions:
        with ws.connection() as conn:
            row = conn.execute(
                sql.SQL(
                    "SELECT ST_HasZ(geom), ST_HasM(geom) FROM {} AS t"
                    " WHERE geom IS NOT NULL LIMIT 1"
                ).format(ws.relation(layer))
            ).fetchone()
        return cls(*(row or (False, False)))


def _place(
    tag: str,
    vertex: np.ndarray,
    flags: _Dimensions,
    moment: str | None,
    about: str,
    measured: bool,
) -> str:
    """Return a point for GPX."""
    x, y = float(vertex[0]), float(vertex[1])
    if not abs(y) <= 90 or not abs(x) <= 540:
        raise ToolError("Some coordinates are outside of the earth")
    # Longitudes go up to, but not including 180.
    x = (x + 180) % 360 - 180 if not -180 <= x < 180 else x
    inner = f"<ele>{float(vertex[2]):.12g}</ele>" if flags.z else ""
    if measured:
        seconds = float(vertex[-1])
        if -62e9 < seconds < 253e9:
            time = np.datetime64("1970-01-01T00:00:00") + np.timedelta64(
                round(seconds), "s"
            )
            moment = f"{time}Z"
    if moment:
        inner += f"<time>{moment}</time>"
    return f'<{tag} lat="{y:.9f}" lon="{x:.9f}">{inner}{about}</{tag}>'


# --- what is drawn


@dataclasses.dataclass(slots=True, frozen=True)
class _Frame:
    """The part of the world that is drawn.

    Attributes:
        srid: Coordinate system.
        west: Left side.
        north: Upper side.
        size: Units of a pixel.
        width: Pixels.
        height: Pixels.
    """

    srid: int
    west: float
    north: float
    size: float
    width: int
    height: int

    @property
    def box(self) -> tuple[float, float, float, float]:
        """West, south, east and north."""
        return (
            self.west,
            self.north - self.height * self.size,
            self.west + self.width * self.size,
            self.north,
        )

    def pixels(self, path: np.ndarray) -> np.ndarray:
        """Return vertices in pixels from the upper left corner."""
        return np.column_stack(
            [(path[:, 0] - self.west), (self.north - path[:, 1])]
        ) / np.float64(self.size)


def _frame(
    ws: Workspace,
    layers: Sequence[Vector],
    srid: int,
    width: int,
    extent: Sequence[float] | None,
    margin: float,
) -> _Frame:
    """Return the area of the layers, or the rectangle that the user chose."""
    boxes = []
    with ws.connection() as conn:
        for layer in layers:
            row = conn.execute(
                sql.SQL(
                    "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM"
                    " (SELECT ST_Extent({}) AS e FROM {} AS t) AS s"
                ).format(
                    transformed(sql.SQL("t.geom"), layer.srid, srid),
                    ws.relation(layer),
                )
            ).fetchone()
            if row and row[0] is not None:
                boxes.append(row)
        if extent is not None:
            row = conn.execute(
                sql.SQL(
                    "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM"
                    " (SELECT {} AS e) AS s"
                ).format(
                    transformed(
                        sql.SQL("ST_Segmentize(ST_MakeEnvelope({}, {}), {})").format(
                            sql.SQL(", ").join(number(v) for v in extent),
                            sql.Literal(WEB_SRID),
                            number(
                                max(extent[2] - extent[0], extent[3] - extent[1], 1.0)
                                / 20
                            ),
                        ),
                        WEB_SRID,
                        srid,
                    )
                )
            ).fetchone()
            if not row or not row[2] > row[0] or not row[3] > row[1]:
                raise ToolError("The extent has no area")
            boxes, margin = [row], 0.0
    if not boxes:
        raise ToolError("There are no features with a geometry")
    west, south = min(b[0] for b in boxes), min(b[1] for b in boxes)
    east, north = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if not all(map(math.isfinite, (west, south, east, north))):
        raise ToolError("Some features cannot be shown in this coordinate system")
    # A single point gets some surroundings, and a line to the north too.
    wide = max(east - west, (north - south) / 10)
    wide = wide or 100.0
    room = max(wide, north - south) * margin
    middle = (west + east) / 2
    west, east = middle - wide / 2 - room, middle + wide / 2 + room
    size = (east - west) / width
    if north == south:
        room = max(room, size / 2)
    south, north = south - room, north + room
    height = math.ceil((north - south) / size - 1e-9)
    return _Frame(srid, west, north, size, width, max(1, height))


# --- SVG


def _colour(name: str, text: str) -> str:
    """Return a colour for SVG, or ``none``."""
    if text.strip().lower() in ("", "none"):
        return "none"
    try:
        red, green, blue, _ = read_colour(text)
    except ToolError as exc:
        raise ToolError(f"{name}: {exc}") from None
    return f"#{red:02x}{green:02x}{blue:02x}"


@tools.tool(
    "export_to_svg",
    "Export to SVG",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "width",
            "integer",
            1000,
            minimum=10,
            maximum=100_000,
            help="Of the drawing, in pixels; the height follows from the layer",
        ),
        Param("fill", "text", "#a6cee3", help="Colour of polygons and points, or none"),
        Param("line", "text", "#1f78b4", help="Colour of lines and borders, or none"),
        Param(
            "line_width",
            "number",
            1,
            minimum=0,
            maximum=1000,
            help="In pixels",
        ),
        Param(
            "point_size",
            "number",
            4,
            minimum=0.1,
            maximum=1000,
            help="Radius of points, in pixels",
        ),
        Param(
            "colour_field",
            "field",
            None,
            help="Field with a colour for each feature, such as #ff8800 or orange;"
            " it is used for polygons and points, and for lines",
        ),
        Param(
            "title_field",
            "field",
            None,
            help="Field with the text that a browser shows under the mouse",
        ),
        Param(
            "crs",
            "crs",
            None,
            help="System of the drawing; if empty that of the layer, or EPSG:3857 for"
            " degrees",
        ),
    ],
)
def export_to_svg(
    context: RunContext,
    layer: Vector,
    width: int,
    fill: str,
    line: str,
    line_width: float,
    point_size: float,
    colour_field: str | None,
    title_field: str | None,
    crs: int | str | None,
) -> File:
    """Save a layer as a drawing for graphics programs and web pages.

    An SVG file stays sharp at any size, and every feature is a shape of its own that
    can be changed in Inkscape or Illustrator. It has no coordinates of the real world;
    the log tells the scale. Coordinates are rounded to a hundredth of a pixel.
    """
    ws = Workspace.of(context)
    if crs is not None:
        srid = srid_of(ws, crs)
    else:
        srid = WEB_SRID if is_geographic(ws, layer.srid) else layer.srid
    usual = {"fill": _colour("fill", fill), "line": _colour("line", line)}
    if usual["fill"] == usual["line"] == "none":
        raise ToolError("Choose a colour for the fill or for the lines")
    t = Rows(context, layer)
    values = [
        t.text(field) if field else sql.SQL("NULL")
        for field in (colour_field, title_field)
    ]
    border = max(point_size, line_width) + 1
    frame = _frame(ws, [layer], srid, max(1, width - math.ceil(2 * border)), None, 0.0)
    context.log(f"One pixel is {frame.size:.6g} units of EPSG:{srid}")
    dest = _folder(ws) / f"{file_stem(layer.name)}.svg"
    size = (frame.width + 2 * border, frame.height + 2 * border)
    bad = 0
    with dest.open("w", encoding="utf-8") as file:
        file.write(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]:g}"'
            f' height="{size[1]:g}" viewBox="{-border:g} {-border:g} {size[0]:g}'
            f' {size[1]:g}">\n<g fill="{usual["fill"]}" stroke="{usual["line"]}"'
            f' stroke-width="{line_width:g}" stroke-linejoin="round"'
            ' stroke-linecap="round" fill-rule="evenodd">\n'
        )
        for rows in stream(context, layer, srid):
            texts = _texts(t, values, [fid for fid, _ in rows])
            for fid, shape in rows:
                colour, title = texts[fid]
                own = None
                if colour and colour.strip():
                    try:
                        own = _colour("", colour)
                    except ToolError:
                        bad += 1
                file.write(_drawn(frame, shape, own, title, point_size))
        file.write("</g>\n</svg>\n")
    t.warn(bad, f'in "{colour_field}" are not colours')
    return File(dest, dest.name)


def _drawn(
    frame: _Frame, shape: bytes, own: str | None, title: str | None, radius: float
) -> str:
    """Return a feature for SVG."""
    areas, lines, dots = [], [], []
    for kind, paths in read_parts(shape):
        for path in paths:
            pixels = frame.pixels(path).round(2) + 0.0
            if kind == "point":
                dots.append(pixels[0])
                continue
            text = "L".join(f"{x:.10g} {y:.10g}" for x, y in pixels.tolist())
            if kind == "polygon":
                areas.append(f"M{text}Z")
            else:
                lines.append(f"M{text}")
    inner = f"<title>{_xml(title)}</title>" if title else ""
    filled = f' fill="{own}"' if own else ""
    if areas:
        inner += f'<path{filled} d="{"".join(areas)}"/>'
    if lines:
        stroke = f' stroke="{own}"' if own else ""
        inner += f'<path fill="none"{stroke} d="{"".join(lines)}"/>'
    for x, y in dots:
        inner += f'<circle{filled} cx="{x:.10g}" cy="{y:.10g}" r="{radius:g}"/>'
    return f"<g>{inner}</g>\n"


# --- pictures

_COLOURS = (
    *("#1f78b4", "#e31a1c", "#33a02c", "#ff7f00", "#6a3d9a", "#b15928"),
    *("#a6cee3", "#fb9a99", "#b2df8a", "#fdbf6f"),
)
_TIFF, _PNG = "GeoTIFF", "PNG with world file (zip)"
_MOST_PIXELS = 20_000_000
_FRACTION = 8
"""Bits after the point in the coordinates that OpenCV draws."""


@tools.tool(
    "map_to_image",
    "Map to image",
    inputs=[LAYERS],
    outputs=[RESULT],
    params=[
        Param(
            "width",
            "integer",
            1600,
            minimum=10,
            maximum=10_000,
            help="Of the picture, in pixels; it can have 20 million of them altogether",
        ),
        Param(
            "extent",
            "extent",
            None,
            help="West, south, east and north in EPSG:3857, the system of the map; the"
            " extent of the layers if empty",
        ),
        Param("crs", "crs", WEB_SRID, help="Coordinate system of the picture"),
        Param(
            "colours",
            "text",
            "",
            help="One for each layer, separated by commas, such as #ff8800, green;"
            " chosen automatically if empty",
        ),
        Param(
            "opacity",
            "number",
            40,
            minimum=0,
            maximum=100,
            help="Percent, of the areas of polygons; their borders are always full",
        ),
        Param(
            "line_width",
            "integer",
            2,
            minimum=1,
            maximum=100,
            help="Of lines and borders, in pixels",
        ),
        Param(
            "point_size",
            "number",
            5,
            minimum=0.5,
            maximum=100,
            help="Radius of points, in pixels",
        ),
        Param(
            "background",
            "text",
            "white",
            help="A colour, or none for a transparent picture",
        ),
        Param(
            "format",
            "choice",
            _TIFF,
            choices=(_TIFF, _PNG),
            help="Both have a position on the map. PNG can also be used in documents",
        ),
    ],
)
def map_to_image(
    context: RunContext,
    layers: Sequence[Vector],
    width: int,
    extent: tuple[float, ...] | None,
    crs: int | str,
    colours: str,
    opacity: float,
    line_width: int,
    point_size: float,
    background: str,
    format: str,
) -> File:
    """Draw layers as a picture that other programs show at the right place.

    The first layer is at the bottom, and every layer has one colour. The style that you
    chose in the map, labels and the background map are not drawn: this tool runs on the
    server, which only knows the data.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    chosen = [read_colour(c) for c in colours.split(",") if c.strip()]
    if chosen and len(chosen) != len(layers):
        raise ToolError(
            f"colours: there are {len(chosen)} colours for {len(layers)} layers"
        )
    chosen = chosen or [
        read_colour(_COLOURS[i % len(_COLOURS)]) for i in range(len(layers))
    ]
    clear = background.strip().lower() in ("", "none")
    ground = (0, 0, 0, 0) if clear else read_colour(background)
    frame = _frame(ws, layers, srid, width, extent, 0.03)
    if frame.width * frame.height > _MOST_PIXELS:
        raise ToolError(
            f"The picture would have {frame.width} x {frame.height} pixels; choose a"
            " smaller width"
        )
    # The colours are multiplied by the opacity while drawing.
    image = np.empty((frame.height, frame.width, 4), "float32")
    image[:] = np.array([v / 255 for v in ground], "float32")
    for place, (layer, colour) in enumerate(zip(layers, chosen, strict=True)):
        areas = np.zeros(image.shape[:2], "uint8")
        lines = np.zeros(image.shape[:2], "uint8")
        for shape in _visible(
            context, ws, layer, frame, max(line_width, point_size) + 2
        ):
            _paint(frame, shape, areas, lines, line_width, point_size)
        for mask, share in ((areas, opacity / 100), (lines, 1.0)):
            cover = mask.astype("float32")[..., None] * (share / 255)
            full = np.array([*(v / 255 for v in colour[:3]), 1], "float32")
            image *= 1 - cover
            image += cover * full
        context.progress(0.9 * (place + 1) / len(layers))
    solid = np.maximum(image[..., 3:], 1e-6)
    image[..., :3] = np.where(image[..., 3:] > 0, image[..., :3] / solid, 0)
    cells = np.moveaxis((image * 255).round().clip(0, 255).astype("uint8"), -1, 0)
    stem = file_stem(layers[0].name if len(layers) == 1 else "map")
    transform = Affine(frame.size, 0, frame.west, 0, -frame.size, frame.north)
    system = read_crs(srid)
    if format == _PNG:
        good, data = cv2.imencode(
            ".png", np.moveaxis(cells[[2, 1, 0, 3] if clear else [2, 1, 0]], 0, -1)
        )
        if not good:
            raise ToolError("The picture could not be written")
        x, y = frame.west + frame.size / 2, frame.north - frame.size / 2
        numbers = (frame.size, 0.0, 0.0, -frame.size, x, y)
        dest = _folder(ws) / f"{stem}.zip"
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{stem}.png", data.tobytes())
            archive.writestr(f"{stem}.pgw", "".join(f"{v!r}\n" for v in numbers))
            archive.writestr(f"{stem}.prj", _prj(system))
        return File(dest, dest.name)
    dest = _folder(ws) / f"{stem}.tif"
    options = {"photometric": "RGB", "compress": "deflate", "tiled": True}
    if clear:
        options["alpha"] = "NON-PREMULTIPLIED"
    bands = 4 if clear else 3
    with rasterio.open(
        dest,
        "w",
        driver="GTiff",
        width=frame.width,
        height=frame.height,
        count=bands,
        dtype="uint8",
        crs=system,
        transform=transform,
        **options,
    ) as file:
        file.write(cells[:bands])
    return File(dest, dest.name)


def _visible(
    context: RunContext, ws: Workspace, layer: Vector, frame: _Frame, margin: float
) -> Iterator[bytes]:
    """Yield the geometries in the picture, without what is far outside."""
    room = margin * frame.size
    west, south, east, north = frame.box
    sides = (west - room, south - room, east + room, north + room)
    box = sql.SQL("ST_MakeEnvelope({}, {})").format(
        sql.SQL(", ").join(number(v) for v in sides), sql.Literal(frame.srid)
    )
    shape = transformed(sql.SQL("t.geom"), layer.srid, frame.srid)
    last = -(2**63)
    while True:
        context.check_cancelled()
        with ws.connection() as conn:
            rows = conn.execute(
                sql.SQL(
                    "SELECT s.fid, ST_AsEWKB(CASE WHEN s.g @ {box} THEN s.g"
                    " ELSE ST_ClipByBox2D(s.g, {box}) END, 'NDR') FROM"
                    " (SELECT t.fid, {shape} AS g FROM {rows} AS t WHERE t.fid > {last}"
                    " AND NOT ST_IsEmpty(t.geom) ORDER BY t.fid LIMIT 2000) AS s"
                    " ORDER BY s.fid"
                ).format(
                    box=box,
                    shape=shape,
                    rows=ws.relation(layer),
                    last=sql.Literal(last),
                )
            ).fetchall()
        if not rows:
            return
        last = rows[-1][0]
        yield from (bytes(shape) for _, shape in rows if shape is not None)


def _paint(
    frame: _Frame,
    shape: bytes,
    areas: np.ndarray,
    lines: np.ndarray,
    line_width: int,
    radius: float,
) -> None:
    """Draw a feature on the masks for areas and for lines."""
    scale = 1 << _FRACTION
    for kind, paths in read_parts(shape):
        # The middle of the first pixel is 0 for OpenCV.
        points = [
            ((frame.pixels(path) - 0.5) * scale).round().astype("int32")
            for path in paths
        ]
        if kind == "point":
            x, y = points[0][0].tolist()
            cv2.circle(
                *(lines, (x, y), round(radius * scale), 255, -1, cv2.LINE_AA, _FRACTION)
            )
            continue
        if kind == "polygon":
            cv2.fillPoly(areas, points, 255, cv2.LINE_AA, _FRACTION)
        cv2.polylines(
            *(lines, points, kind == "polygon", 255, line_width, cv2.LINE_AA, _FRACTION)
        )
