"""Vector geometry: measurements written to new fields.

The geometries stay as they are. If a layer has a field with the same name already,
the new one gets a number: ``area_2``.
"""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import (
    LAYER,
    LINES,
    POLYGONS,
    RESULT,
    check_type,
    is_metric,
    measure,
    srid_of,
    total,
    transformed,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools


@tools.tool(
    "add_geometry_attributes",
    "Add geometry attributes",
    inputs=[LAYER],
    outputs=[RESULT],
)
def add_geometry_attributes(context: RunContext, layer: Vector) -> Vector:
    """Write simple measurements to fields.

    Polygons get ``area`` (square metres) and ``perimeter`` (metres), lines ``length``
    (metres), points ``x`` and ``y`` in the coordinate system of the layer. Layers with
    mixed types get all of them.

    Areas and lengths are measured on the plane of a coordinate system in metres. Use
    "Ellipsoidal area" and "Ellipsoidal length" for large features.
    """
    fields: dict[str, LiteralString] = {}
    kind = layer.geom_type.upper()
    mixed = not any(name in kind for name in ("POLYGON", "LINESTRING", "POINT"))
    if mixed or "POLYGON" in kind:
        fields["area"] = "CASE WHEN ST_Dimension({g}) = 2 THEN ST_Area({g}) END"
        fields["perimeter"] = (
            "CASE WHEN ST_Dimension({g}) = 2 THEN ST_Perimeter({g}) END"
        )
    if mixed or "LINESTRING" in kind:
        fields["length"] = "CASE WHEN ST_Dimension({g}) = 1 THEN ST_Length({g}) END"
    if mixed or "POINT" in kind:
        fields["x"] = (
            "CASE WHEN ST_Dimension({g}) = 0 THEN ST_X(ST_Centroid(a.geom)) END"
        )
        fields["y"] = (
            "CASE WHEN ST_Dimension({g}) = 0 THEN ST_Y(ST_Centroid(a.geom)) END"
        )
    return measure(
        context, layer, "with measurements", fields, metric=mixed or "POINT" not in kind
    )


@tools.tool(
    "add_x_and_y_fields",
    "Add X and Y fields",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "crs",
            "crs",
            4326,
            help="Coordinate system of the values; EPSG:4326 is longitude and latitude",
        )
    ],
)
def add_x_and_y_fields(context: RunContext, layer: Vector, crs: int | str) -> Vector:
    """Write the coordinates of each feature to the fields ``x`` and ``y``.

    In degrees, ``x`` is the longitude and ``y`` the latitude. For lines, polygons and
    points with several parts the centre is used.
    """
    srid = srid_of(Workspace.of(context), crs)
    return measure(
        context,
        layer,
        "with coordinates",
        {"x": "ST_X({centre})", "y": "ST_Y({centre})"},
        centre=transformed(sql.SQL("ST_Centroid(a.geom)"), layer.srid, srid),
    )


@tools.tool("ellipsoidal_area", "Ellipsoidal area", inputs=[POLYGONS], outputs=[RESULT])
def ellipsoidal_area(context: RunContext, layer: Vector) -> Vector:
    """Write the true area on the Earth to the field ``ellipsoidal_area``.

    The unit is square metres. The size of the layer and its coordinate system do not
    matter; the ellipsoid is WGS 84.
    """
    return measure(
        context,
        layer,
        "with area",
        {"ellipsoidal_area": "ST_Area({globe}::geography)"},
        kinds=["polygon"],
        globe=transformed(sql.Identifier("a", "geom"), layer.srid, 4326),
    )


@tools.tool(
    "ellipsoidal_length",
    "Ellipsoidal length",
    inputs=[LAYER],
    outputs=[RESULT],
)
def ellipsoidal_length(context: RunContext, layer: Vector) -> Vector:
    """Write the true length on the Earth to the field ``ellipsoidal_length``.

    The unit is metres, and the ellipsoid is WGS 84. For polygons it is the length of
    the outline, with all holes.
    """
    check_type(layer, "line", "polygon")
    return measure(
        context,
        layer,
        "with length",
        {
            "ellipsoidal_length": "ST_Length({globe}::geography)"
            " + ST_Perimeter({globe}::geography)"
        },
        globe=transformed(sql.Identifier("a", "geom"), layer.srid, 4326),
    )


def _check_heights(context: RunContext, layer: Vector) -> None:
    check_type(layer, "line")
    ws = Workspace.of(context)
    if not total(ws, layer, layer.srid, "ST_HasZ({g})::integer"):
        raise ToolError('The lines have no heights; use "Drape on raster" first')


@tools.tool("3d_length", "3D length", inputs=[LINES], outputs=[RESULT])
def length_3d(context: RunContext, layer: Vector) -> Vector:
    """Write the length including height differences to the field ``length_3d``.

    The unit is metres, so the heights have to be in metres.
    """
    _check_heights(context, layer)
    return measure(
        context,
        layer,
        "with 3D length",
        {"length_3d": "ST_3DLength({g})"},
        metric=True,
    )


@tools.tool("compactness", "Compactness", inputs=[POLYGONS], outputs=[RESULT])
def compactness(context: RunContext, layer: Vector) -> Vector:
    """Write how compact polygons are to the field ``compactness``.

    This is the Polsby-Popper score, 4 * pi * area / perimeter²: 1 for a circle, 0.785
    for a square, near 0 for long or ragged shapes.
    """
    return measure(
        context,
        layer,
        "with compactness",
        {
            "compactness": "4 * pi() * ST_Area({g})"
            " / nullif(ST_Perimeter({g}) * ST_Perimeter({g}), 0)"
        },
        kinds=["polygon"],
        metric=True,
    )


@tools.tool("roundness", "Roundness", inputs=[POLYGONS], outputs=[RESULT])
def roundness(context: RunContext, layer: Vector) -> Vector:
    """Write how similar polygons are to a circle to the field ``roundness``.

    This is the area divided by that of the smallest circle around the polygon: 1 for a
    circle, 0.637 for a square.
    """
    return measure(
        context,
        layer,
        "with roundness",
        {"roundness": "ST_Area({g}) / nullif(pi() * c.radius * c.radius, 0)"},
        kinds=["polygon"],
        metric=True,
        joins="CROSS JOIN LATERAL ST_MinimumBoundingRadius({g}) AS c",
    )


_BOX_SIDES: LiteralString = """
CROSS JOIN LATERAL (SELECT ST_OrientedEnvelope({g}) AS geom) AS e
CROSS JOIN LATERAL (
  SELECT CASE WHEN ST_Dimension(e.geom) = 2 THEN ST_ExteriorRing(e.geom)
    WHEN ST_Dimension(e.geom) = 1 THEN e.geom END AS ring
) AS r
CROSS JOIN LATERAL (
  SELECT ST_PointN(r.ring, 1) AS a, ST_PointN(r.ring, 2) AS b,
    ST_PointN(r.ring, 3) AS c
) AS p
CROSS JOIN LATERAL (
  SELECT ST_Distance(p.a, p.b) AS first,
    coalesce(ST_Distance(p.b, p.c), 0) AS second
) AS s
"""
"""The two sides of the smallest rectangle around a feature."""


@tools.tool("elongation", "Elongation", inputs=[POLYGONS], outputs=[RESULT])
def elongation(context: RunContext, layer: Vector) -> Vector:
    """Write how long polygons are compared to their width to ``elongation``.

    This is the ratio of the sides of the smallest rectangle around the polygon: 1 for
    a square, 5 for a shape that is five times as long as wide.
    """
    return measure(
        context,
        layer,
        "with elongation",
        {
            "elongation": "greatest(s.first, s.second)"
            " / nullif(least(s.first, s.second), 0)"
        },
        kinds=["polygon"],
        metric=True,
        joins=_BOX_SIDES,
    )


@tools.tool("main_orientation", "Main orientation", inputs=[LAYER], outputs=[RESULT])
def main_orientation(context: RunContext, layer: Vector) -> Vector:
    """Write the direction of the longest axis to the field ``orientation``.

    It is measured in degrees clockwise from grid north, from 0 to 180: 0 is north to
    south, 90 is east to west. The axis is the long side of the smallest rectangle
    around the feature. For squares and circles the value means nothing.
    """
    check_type(layer, "line", "polygon")
    return measure(
        context,
        layer,
        "with orientation",
        {"orientation": "CASE WHEN o.angle >= 180 THEN o.angle - 180 ELSE o.angle END"},
        metric=True,
        joins=_BOX_SIDES
        + """
        CROSS JOIN LATERAL (
          SELECT degrees(CASE WHEN s.first >= s.second THEN ST_Azimuth(p.a, p.b)
            ELSE ST_Azimuth(p.b, p.c) END) AS angle
        ) AS o
        """,
    )


_ENDS: LiteralString = """
CROSS JOIN LATERAL (
  SELECT ST_StartPoint(ST_GeometryN({g}, 1)) AS first,
    ST_EndPoint(ST_GeometryN({g}, ST_NumGeometries({g}))) AS last
) AS e
"""


@tools.tool("line_azimuth", "Line azimuth", inputs=[LINES], outputs=[RESULT])
def line_azimuth(context: RunContext, layer: Vector) -> Vector:
    """Write the bearing from the start to the end of each line to ``azimuth``.

    It is measured in degrees clockwise from north, from 0 to 360. North is grid north
    if the layer's coordinate system is in metres, and true north otherwise. Closed
    lines get no value. Lines with several parts are measured from the start of the
    first to the end of the last part.
    """
    expression: LiteralString = "degrees(ST_Azimuth(e.first, e.last))"
    if not is_metric(Workspace.of(context), layer.srid):
        expression = (
            "degrees(ST_Azimuth(ST_Transform(e.first, 4326)::geography,"
            " ST_Transform(e.last, 4326)::geography))"
        )
    return measure(
        context,
        layer,
        "with azimuth",
        {"azimuth": expression},
        kinds=["line"],
        joins=_ENDS,
    )


@tools.tool("line_sinuosity", "Line sinuosity", inputs=[LINES], outputs=[RESULT])
def line_sinuosity(context: RunContext, layer: Vector) -> Vector:
    """Write how winding lines are to the field ``sinuosity``.

    This is the length divided by the straight distance between start and end: 1 for a
    straight line. Closed lines and lines with several parts get no value.
    """
    return measure(
        context,
        layer,
        "with sinuosity",
        {
            "sinuosity": "CASE WHEN ST_NumGeometries({g}) = 1"
            " THEN ST_Length({g}) / nullif(ST_Distance(e.first, e.last), 0) END"
        },
        kinds=["line"],
        metric=True,
        joins=_ENDS,
    )


@tools.tool("vertex_count", "Vertex count", inputs=[LAYER], outputs=[RESULT])
def vertex_count(context: RunContext, layer: Vector) -> Vector:
    """Write the number of vertices to the field ``vertices``.

    The first vertex of a polygon ring is also its last one, and is counted twice.
    """
    return measure(context, layer, "with vertex count", {"vertices": "ST_NPoints({g})"})


@tools.tool("climb_along_line", "Climb along line", inputs=[LINES], outputs=[RESULT])
def climb_along_line(context: RunContext, layer: Vector) -> Vector:
    """Write the total ascent and descent of 3D lines to fields.

    ``ascent`` and ``descent`` are both positive, in the unit of the heights. Every
    small rise counts, so noisy heights give values that are too large.
    """
    _check_heights(context, layer)
    return measure(
        context,
        layer,
        "with climb",
        {"ascent": "h.up", "descent": "h.down"},
        joins="""
        CROSS JOIN LATERAL (
          SELECT sum(greatest(v.step, 0)) AS up, sum(greatest(-v.step, 0)) AS down
          FROM (
            SELECT ST_Z(q.geom)
              - lag(ST_Z(q.geom)) OVER (PARTITION BY d.path ORDER BY q.path) AS step
            FROM ST_Dump({g}) AS d CROSS JOIN LATERAL ST_DumpPoints(d.geom) AS q
          ) AS v
        ) AS h
        """,
    )


@tools.tool(
    "feature_extent_fields",
    "Feature extent fields",
    inputs=[LAYER],
    outputs=[RESULT],
)
def feature_extent_fields(context: RunContext, layer: Vector) -> Vector:
    """Write the bounding box of each feature to fields.

    ``x_minimum``, ``y_minimum``, ``x_maximum`` and ``y_maximum`` are in the coordinate
    system of the layer.
    """
    return measure(
        context,
        layer,
        "with extent",
        {
            "x_minimum": "ST_XMin({g})",
            "y_minimum": "ST_YMin({g})",
            "x_maximum": "ST_XMax({g})",
            "y_maximum": "ST_YMax({g})",
        },
    )


@tools.tool(
    "geohash_field",
    "Geohash field",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "length",
            "integer",
            8,
            minimum=1,
            maximum=12,
            help="Characters: 5 is a cell of about 5 km, 8 of about 30 m",
        )
    ],
)
def geohash_field(context: RunContext, layer: Vector, length: int) -> Vector:
    """Write the geohash code of each feature to the field ``geohash``.

    Places that start with the same characters lie in the same cell. For lines and
    polygons the centre is used.
    """
    return measure(
        context,
        layer,
        "with geohash",
        {"geohash": "ST_GeoHash({centre}, {length})"},
        centre=transformed(sql.SQL("ST_Centroid(a.geom)"), layer.srid, 4326),
        length=length,
    )


@tools.tool(
    "wkt_field",
    "WKT field",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("decimals", "integer", 6, minimum=0, maximum=15, help="Of coordinates")
    ],
)
def wkt_field(context: RunContext, layer: Vector, decimals: int) -> Vector:
    """Write each geometry as text to the field ``wkt``.

    The coordinates are those of the layer. Most GIS programs and databases read this
    format.
    """
    return measure(
        context,
        layer,
        "with WKT",
        {"wkt": "ST_AsText({g}, {decimals})"},
        decimals=decimals,
    )
