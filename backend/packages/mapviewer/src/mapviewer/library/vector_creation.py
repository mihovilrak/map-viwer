"""Vector creation and sampling: layers from tables, coordinates and text.

Grids are in ``vector_grids`` and sample points in ``vector_sampling``.
"""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._shapes import (
    POINTS,
    RESULT,
    check_type,
    is_geographic,
    is_metric,
    metric_of,
    moved_point,
    number,
    numeric_field,
    srid_of,
    transformed,
)
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port, tools

ROWS = Port("rows", "table", help="Table to read")
CRS = Param(
    "crs",
    "crs",
    4326,
    help="Coordinate system of the coordinates; EPSG:4326 is longitude and latitude",
)
X_FIELD = Param("x_field", "field", help="Field of the table: easting or longitude")
Y_FIELD = Param("y_field", "field", help="Field of the table: northing or latitude")


def _check_degrees(
    ws: Workspace,
    srid: int,
    rows: Table,
    pairs: list[tuple[sql.Composable, sql.Composable]],
) -> None:
    """Stop if coordinates can not be degrees, but the system needs them."""
    if not is_geographic(ws, srid):
        return
    wrong = sql.SQL(" OR ").join(
        sql.SQL("abs({}) > 360 OR abs({}) > 90").format(x, y) for x, y in pairs
    )
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {} AS r WHERE {}").format(
                ws.relation(rows), wrong
            ),
            {},
        ).fetchone()
    if row and row[0]:
        raise ToolError(
            f"{row[0]} rows have coordinates that are not degrees; choose the"
            " coordinate system of the table, or check that X and Y are not swapped"
        )


def _from_rows(
    context: RunContext,
    rows: Table,
    shape: sql.Composable,
    *,
    srid: int,
    name: str,
    reason: str,
) -> Vector:
    """Store one feature for each row, with its fields; ``r`` is the row."""
    ws = Workspace.of(context)
    attributes, _ = ws.attributes(rows, "r")
    result = ws.create_vector(
        sql.SQL("SELECT r.fid, {} AS geom {} FROM {} AS r").format(
            shape, attributes, ws.relation(rows)
        ),
        srid=srid,
        name=f"{rows.name} {name}".strip(),
    )
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT (SELECT count(*) FROM {} AS r) - (SELECT count(*) FROM {} AS s)"
            ).format(ws.relation(rows), ws.relation(result))
        ).fetchone()
    if row and row[0]:
        context.log(f"{row[0]} rows were left out: {reason}", "warning")
    return result


def _point(x: sql.Composable, y: sql.Composable, srid: int) -> sql.Composed:
    return sql.SQL("ST_SetSRID(ST_MakePoint({}, {}), {})").format(
        x, y, sql.Literal(srid)
    )


@tools.tool(
    "points_from_table",
    "Points from table",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        X_FIELD,
        Y_FIELD,
        CRS,
        Param("z_field", "field", None, help="Field of the table with the height"),
    ],
)
def points_from_table(
    context: RunContext,
    rows: Table,
    x_field: str,
    y_field: str,
    crs: int | str,
    z_field: str | None,
) -> Vector:
    """Create a point for each row, from two columns with coordinates.

    Rows without numbers in these columns are left out; the log has their number. A
    decimal comma is understood, but not a separator for thousands. If a height is
    missing, it is 0.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    x = numeric_field(ws, rows, "r", x_field)
    y = numeric_field(ws, rows, "r", y_field)
    _check_degrees(ws, srid, rows, [(x, y)])
    shape: sql.Composable = _point(x, y, srid)
    if z_field is not None:
        shape = sql.SQL("ST_Force3DZ({}, coalesce({}, 0))").format(
            shape, numeric_field(ws, rows, "r", z_field)
        )
    return _from_rows(
        context,
        rows,
        shape,
        srid=srid,
        name="points",
        reason="a coordinate is missing or not a number",
    )


@tools.tool(
    "lines_from_start_and_end_columns",
    "Lines from start and end columns",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("start_x_field", "field", help="Easting or longitude of the start"),
        Param("start_y_field", "field", help="Northing or latitude of the start"),
        Param("end_x_field", "field", help="Easting or longitude of the end"),
        Param("end_y_field", "field", help="Northing or latitude of the end"),
        CRS,
    ],
)
def lines_from_start_and_end_columns(
    context: RunContext,
    rows: Table,
    start_x_field: str,
    start_y_field: str,
    end_x_field: str,
    end_y_field: str,
    crs: int | str,
) -> Vector:
    """Create a straight line for each row, from four columns with coordinates.

    Rows without numbers in these columns are left out; the log has their number.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    x1, y1, x2, y2 = (
        numeric_field(ws, rows, "r", field)
        for field in (start_x_field, start_y_field, end_x_field, end_y_field)
    )
    _check_degrees(ws, srid, rows, [(x1, y1), (x2, y2)])
    return _from_rows(
        context,
        rows,
        # unlike ST_MakeLine() alone, this is empty if one of the points is
        sql.SQL(
            "CASE WHEN {x1} + {y1} + {x2} + {y2} IS NOT NULL"
            " THEN ST_MakeLine({start}, {end}) END"
        ).format(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            start=_point(x1, y1, srid),
            end=_point(x2, y2, srid),
        ),
        srid=srid,
        name="lines",
        reason="a coordinate is missing or not a number",
    )


def _text_field(ws: Workspace, rows: Table, field: str) -> sql.Composed:
    ws.column(rows, field)
    return sql.SQL("btrim({}::text)").format(identifier("r", field))


@tools.tool(
    "geometry_from_wkt_column",
    "Geometry from WKT column",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "wkt_field",
            "field",
            help="Field of the table with text such as POINT(15.98 45.81)",
        ),
        CRS,
    ],
)
def geometry_from_wkt_column(
    context: RunContext, rows: Table, wkt_field: str, crs: int | str
) -> Vector:
    """Create a feature for each row, from geometry written as text (WKT).

    Text that starts with ``SRID=...;`` is moved from that coordinate system to the
    chosen one. Rows whose text is not a geometry are left out. If the text starts like
    a geometry but has an error in it, the tool stops.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    text = _text_field(ws, rows, wkt_field)
    return _from_rows(
        context,
        rows,
        sql.SQL(
            "(SELECT CASE WHEN ST_SRID(g.geom) = 0 THEN ST_SetSRID(g.geom, {srid})"
            " ELSE ST_Transform(g.geom, {srid}) END FROM (SELECT ST_GeomFromEWKT("
            "CASE WHEN {text} ~* '^(SRID=[0-9]+;)?[[:space:]]*(MULTI)?"
            "(POINT|LINESTRING|POLYGON|GEOMETRYCOLLECTION)' THEN {text} END) AS geom)"
            " AS g)"
        ).format(srid=sql.Literal(srid), text=text),
        srid=srid,
        name="features",
        reason="the text is not a geometry",
    )


@tools.tool(
    "geometry_from_wkb_column",
    "Geometry from WKB column",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "wkb_field",
            "field",
            help="Field of the table with binary geometry or its hexadecimal text",
        ),
        CRS,
    ],
)
def geometry_from_wkb_column(
    context: RunContext, rows: Table, wkb_field: str, crs: int | str
) -> Vector:
    """Create a feature for each row, from binary geometry (WKB or EWKB).

    Geometries that contain their own coordinate system are moved to the chosen one.
    Rows whose text is not hexadecimal are left out. If the bytes are not a geometry,
    the tool stops.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    text = _text_field(ws, rows, wkb_field)
    return _from_rows(
        context,
        rows,
        sql.SQL(
            "(SELECT CASE WHEN ST_SRID(g.geom) = 0 THEN ST_SetSRID(g.geom, {srid})"
            " ELSE ST_Transform(g.geom, {srid}) END FROM (SELECT ST_GeomFromEWKB("
            r"CASE WHEN {text} ~* '^(\\x|0x)?([0-9a-f][0-9a-f])+$'"
            r" THEN decode(regexp_replace({text}, '^(\\x|0x)', ''), 'hex') END)"
            " AS geom) AS g)"
        ).format(srid=sql.Literal(srid), text=text),
        srid=srid,
        name="features",
        reason="there is no binary geometry",
    )


@tools.tool(
    "geometry_from_geojson_column",
    "Geometry from GeoJSON column",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "geojson_field",
            "field",
            help="Field of the table with GeoJSON geometries, not whole features",
        )
    ],
)
def geometry_from_geojson_column(
    context: RunContext, rows: Table, geojson_field: str
) -> Vector:
    """Create a feature for each row, from GeoJSON geometry.

    GeoJSON is always in longitude and latitude, so the result is in EPSG:4326. Rows
    whose text is not in curly brackets are left out. If it is, but is not a valid
    geometry, the tool stops.
    """
    ws = Workspace.of(context)
    return _from_rows(
        context,
        rows,
        sql.SQL(
            "ST_Transform(ST_GeomFromGeoJSON("
            "CASE WHEN left({text}, 1) = '{{' THEN {text} END), 4326)"
        ).format(text=_text_field(ws, rows, geojson_field)),
        srid=4326,
        name="features",
        reason="the text is not GeoJSON",
    )


@tools.tool(
    "geometry_from_geohash",
    "Geometry from geohash",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("geohash_field", "field", help="Field of the table with geohash codes")
    ],
)
def geometry_from_geohash(
    context: RunContext, rows: Table, geohash_field: str
) -> Vector:
    """Create the cell that each geohash code stands for, as a polygon.

    The result is in EPSG:4326. Rows without a valid code are left out.
    """
    ws = Workspace.of(context)
    return _from_rows(
        context,
        rows,
        sql.SQL(
            "ST_SetSRID(ST_GeomFromGeoHash("
            "CASE WHEN {text} ~* '^[0-9b-hjkmnp-z]{{1,20}}$' THEN lower({text}) END),"
            " 4326)"
        ).format(text=_text_field(ws, rows, geohash_field)),
        srid=4326,
        name="cells",
        reason="there is no valid geohash",
    )


@tools.tool(
    "point_from_coordinates",
    "Point from coordinates",
    outputs=[RESULT],
    params=[
        Param("x", "number", help="Easting or longitude"),
        Param("y", "number", help="Northing or latitude"),
        CRS,
        Param("name", "text", "", help="Written to the field name"),
    ],
)
def point_from_coordinates(
    context: RunContext, x: float, y: float, crs: int | str, name: str
) -> Vector:
    """Create a layer with one point."""
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    if is_geographic(ws, srid) and (abs(x) > 360 or abs(y) > 90):
        raise ToolError(
            "These coordinates are not degrees; choose their coordinate system, or"
            " check that X and Y are not swapped"
        )
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom, %(name)s::text AS name").format(
            _point(number(x), number(y), srid)
        ),
        {"name": name},
        srid=srid,
        name=name or "Point",
        context=context,
    )


@tools.tool(
    "polygon_from_extent",
    "Polygon from extent",
    outputs=[RESULT],
    params=[
        Param(
            "extent",
            "extent",
            help="West, south, east and north in EPSG:3857, the system of the map",
        ),
        Param("crs", "crs", 4326, help="Coordinate system of the result"),
    ],
)
def polygon_from_extent(
    context: RunContext, extent: tuple[float, float, float, float], crs: int | str
) -> Vector:
    """Create a layer with one rectangle.

    It is a rectangle on the map; in other coordinate systems its sides can be at an
    angle.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    west, south, east, north = extent
    if west == east or south == north:
        raise ToolError("The extent has no area")
    box = sql.SQL("ST_MakeEnvelope({}, {}, {}, {}, {})").format(
        *(number(v) for v in extent), sql.Literal(WEB_SRID)
    )
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom").format(transformed(box, WEB_SRID, srid)),
        srid=srid,
        name="Extent",
        context=context,
    )


BEARING_FIELD = Param(
    "bearing_field", "field", help="Field of the table: degrees clockwise from north"
)
DISTANCE_FIELD = Param("distance_field", "field", help="Field of the table: metres")


@tools.tool(
    "bearing_and_distance_to_line",
    "Bearing and distance to line",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[X_FIELD, Y_FIELD, BEARING_FIELD, DISTANCE_FIELD, CRS],
)
def bearing_and_distance_to_line(
    context: RunContext,
    rows: Table,
    x_field: str,
    y_field: str,
    bearing_field: str,
    distance_field: str,
    crs: int | str,
) -> Vector:
    """Create a line for each row, from a start point, a bearing and a distance.

    North is grid north if the coordinate system is in metres, and true north
    otherwise. Rows without all four numbers are left out; the log has their number.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    x, y, bearing, distance = (
        numeric_field(ws, rows, "r", field)
        for field in (x_field, y_field, bearing_field, distance_field)
    )
    _check_degrees(ws, srid, rows, [(x, y)])
    start = _point(x, y, srid)
    return _from_rows(
        context,
        rows,
        sql.SQL(
            "CASE WHEN {x} + {y} + {b} + {d} IS NOT NULL"
            " THEN ST_MakeLine({start}, {end}) END"
        ).format(
            x=x,
            y=y,
            b=bearing,
            d=distance,
            start=start,
            end=moved_point(is_metric(ws, srid), srid, start, distance, bearing),
        ),
        srid=srid,
        name="lines",
        reason="a value is missing or not a number",
    )


@tools.tool(
    "traverse_from_bearings",
    "Traverse from bearings",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        BEARING_FIELD,
        DISTANCE_FIELD,
        Param("x", "number", help="Easting of the first point"),
        Param("y", "number", help="Northing of the first point"),
        Param("crs", "crs", help="Coordinate system of the result, in metres"),
        Param(
            "order_field",
            "field",
            None,
            help="Field of the table; empty: order of the rows",
        ),
    ],
)
def traverse_from_bearings(
    context: RunContext,
    rows: Table,
    bearing_field: str,
    distance_field: str,
    x: float,
    y: float,
    crs: int | str,
    order_field: str | None,
) -> Vector:
    """Create the line of a survey in which each leg starts where the last one ended.

    Bearings are measured from grid north. The fields are ``legs``, ``length`` and
    ``closing_error``, the distance from the last point back to the first one, all in
    metres. For a survey that should return to its start, this is its error.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    if not is_metric(ws, srid):
        raise ToolError("Choose a coordinate system in metres")
    bearing = numeric_field(ws, rows, "r", bearing_field)
    distance = numeric_field(ws, rows, "r", distance_field)
    order: sql.Composable = sql.SQL("r.fid")
    if order_field is not None:
        ws.column(rows, order_field)
        order = sql.SQL("{}, r.fid").format(identifier("r", order_field))
    legs = sql.SQL(
        "SELECT row_number() OVER (ORDER BY {order}) AS n, {bearing} AS bearing,"
        " {distance} AS distance FROM {rows} AS r"
    ).format(order=order, bearing=bearing, distance=distance, rows=ws.relation(rows))
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT count(*), count(*) - count(l.bearing + l.distance)"
                " FROM ({}) AS l"
            ).format(legs),
            {},
        ).fetchone()
    if not row or not row[0]:
        raise ToolError("The table has no rows")
    if row[1]:
        raise ToolError(f"{row[1]} rows have no bearing or no distance")
    return ws.create_vector(
        sql.SQL(
            "WITH legs AS ({legs}), stops AS ("
            "SELECT 0::bigint AS n, 0::double precision AS east,"
            " 0::double precision AS north,"
            " 0::double precision AS distance UNION ALL SELECT l.n,"
            " sum(l.distance * sin(radians(l.bearing))) OVER (ORDER BY l.n),"
            " sum(l.distance * cos(radians(l.bearing))) OVER (ORDER BY l.n),"
            " l.distance FROM legs AS l)"
            " SELECT ST_MakeLine({point} ORDER BY s.n) AS geom,"
            " (count(*) - 1)::integer AS legs, sum(s.distance) AS length,"
            " (SELECT sqrt(z.east * z.east + z.north * z.north) FROM stops AS z"
            " ORDER BY z.n DESC LIMIT 1) AS closing_error FROM stops AS s"
        ).format(
            legs=legs,
            point=_point(
                sql.SQL("{} + s.east").format(number(x)),
                sql.SQL("{} + s.north").format(number(y)),
                srid,
            ),
        ),
        srid=srid,
        name=f"{rows.name} traverse".strip(),
        context=context,
    )


_UNIT_SHAPES: dict[str, LiteralString] = {
    "rectangle": "ST_MakeEnvelope(-0.5, -0.5, 0.5, 0.5)",
    "oval": "ST_Buffer(ST_MakePoint(0, 0), 0.5, 16)",
    "diamond": "ST_GeomFromText('POLYGON((0 -0.5, 0.5 0, 0 0.5, -0.5 0, 0 -0.5))')",
}


@tools.tool(
    "rectangles_ovals_and_diamonds",
    "Rectangles, ovals and diamonds",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        Param(
            "shape",
            "choice",
            "rectangle",
            choices=("rectangle", "oval", "diamond"),
            help="Shape to draw around each feature",
        ),
        Param("width", "number", 100.0, minimum=0, help="Metres"),
        Param("height", "number", 50.0, minimum=0, help="Metres"),
        Param("rotation", "number", 0.0, help="Degrees, clockwise"),
        Param("width_field", "field", None, help="Field used instead of the width"),
        Param("height_field", "field", None, help="Field used instead of the height"),
        Param(
            "rotation_field", "field", None, help="Field used instead of the rotation"
        ),
    ],
)
def rectangles_ovals_and_diamonds(
    context: RunContext,
    layer: Vector,
    shape: str,
    width: float,
    height: float,
    rotation: float,
    width_field: str | None,
    height_field: str | None,
    rotation_field: str | None,
) -> Vector:
    """Draw a shape around each point, of a fixed size or with sizes from fields.

    The fields belong to the point layer. Features with several points get one shape for
    each. Points whose width or height is missing, zero or less are left out.
    """
    check_type(layer, "point")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)

    def size(value: float, field: str | None) -> sql.Composable:
        if field is None:
            return number(value)
        return numeric_field(ws, layer, "a", field)

    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {shape} AS geom {attributes} FROM {layer} AS a"
            " CROSS JOIN LATERAL ST_Dump({geom}) AS d"
            " CROSS JOIN LATERAL (SELECT {width} AS width, {height} AS height,"
            " {rotation} AS rotation) AS s"
            " WHERE ST_GeometryType(d.geom) = 'ST_Point'"
            " AND s.width > 0 AND s.height > 0 ORDER BY a.fid, d.path"
        ).format(
            shape=transformed(
                sql.SQL(
                    "ST_SetSRID(ST_Translate(ST_Rotate(ST_Scale({}, s.width, s.height),"
                    " -radians(s.rotation)), ST_X(d.geom), ST_Y(d.geom)), {})"
                ).format(sql.SQL(_UNIT_SHAPES[shape]), sql.Literal(metric)),
                metric,
                layer.srid,
            ),
            attributes=attributes,
            layer=ws.relation(layer),
            geom=transformed(sql.Identifier("a", "geom"), layer.srid, metric),
            width=size(width, width_field),
            height=size(height, height_field),
            rotation=size(rotation, rotation_field),
        ),
        srid=layer.srid,
        name=f"{layer.name} {shape}s",
        context=context,
    )
