"""Vector geometry: parts, holes, slopes, angles and other details of shapes.

The simpler measurements are in ``vector_measures``.
"""

from __future__ import annotations

from typing import LiteralString

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import (
    LAYER,
    LINES,
    PART,
    POLYGONS,
    RESULT,
    check_type,
    explode,
    measure,
    metric_of,
)
from mapviewer.library.vector_dimensions import require_values
from mapviewer.tools import Param, Port, tools


def _need_heights(context: RunContext, layer: Vector) -> None:
    try:
        require_values(context, layer, "Z")
    except ToolError as exc:
        raise ToolError(f'{exc}; use "Drape on raster" first') from None


@tools.tool("part_count", "Part count", inputs=[LAYER], outputs=[RESULT])
def part_count(context: RunContext, layer: Vector) -> Vector:
    """Write the number of parts of each feature to the field ``parts``.

    An island country has one part for each island. Empty parts are not counted.
    """
    return measure(
        context,
        layer,
        "with part count",
        {"parts": "c.parts"},
        joins="CROSS JOIN LATERAL (SELECT count(*)::integer AS parts"
        " FROM ST_Dump({g}) AS d WHERE NOT ST_IsEmpty(d.geom)) AS c",
    )


@tools.tool("hole_count", "Hole count", inputs=[POLYGONS], outputs=[RESULT])
def hole_count(context: RunContext, layer: Vector) -> Vector:
    """Write the number of holes of each polygon to the field ``holes``.

    The holes of all parts of a feature are counted together. "Extract holes" shows
    where they are.
    """
    return measure(
        context,
        layer,
        "with hole count",
        {"holes": "c.holes"},
        kinds=["polygon"],
        joins="CROSS JOIN LATERAL"
        " (SELECT coalesce(sum(ST_NumInteriorRings(d.geom)), 0)::integer AS holes"
        " FROM ST_Dump({g}) AS d WHERE ST_GeometryType(d.geom) = 'ST_Polygon') AS c",
    )


@tools.tool("minimum_clearance", "Minimum clearance", inputs=[LAYER], outputs=[RESULT])
def minimum_clearance(context: RunContext, layer: Vector) -> Vector:
    """Write how robust each shape is to the field ``clearance``, in metres.

    This is the shortest distance that a vertex could move until the shape is no longer
    valid, for example the width of the narrowest neck of a polygon. If it is close to
    the precision of the coordinates, rounding or reprojecting the layer can break the
    feature. Single points have no value.
    """
    return measure(
        context,
        layer,
        "with clearance",
        {"clearance": "nullif(ST_MinimumClearance({g}), 'Infinity')"},
        metric=True,
    )


@tools.tool("3d_perimeter", "3D perimeter", inputs=[POLYGONS], outputs=[RESULT])
def perimeter_3d(context: RunContext, layer: Vector) -> Vector:
    """Write the perimeter including height differences to the field ``perimeter_3d``.

    The outlines of holes count too. The unit is metres, so the heights have to be in
    metres.
    """
    check_type(layer, "polygon")
    _need_heights(context, layer)
    return measure(
        context,
        layer,
        "with 3D perimeter",
        {"perimeter_3d": "ST_3DPerimeter({g})"},
        metric=True,
    )


@tools.tool(
    "3d_slope_of_lines",
    "3D slope of lines",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param(
            "unit",
            "choice",
            "percent",
            choices=("percent", "degrees"),
            help="100 percent and 45 degrees are the same slope",
        )
    ],
)
def slope_of_lines(context: RunContext, layer: Vector, unit: str) -> Vector:
    """Write the slope from the start to the end of each line to the field ``slope``.

    It is positive if the line rises. The height difference is divided by the straight
    horizontal distance, so the shape between both ends does not matter; "Explode
    lines" first gives the slope of every segment. Lines with several parts are measured
    from the start of the first to the end of the last part. Lines that end above their
    start, such as closed ones, have no slope. Heights have to be in metres.
    """
    check_type(layer, "line")
    _need_heights(context, layer)
    slope: LiteralString = "100 * s.rise / s.run"
    if unit == "degrees":
        slope = "degrees(atan(s.rise / s.run))"
    return measure(
        context,
        layer,
        "with slope",
        {"slope": slope},
        metric=True,
        joins="""
        CROSS JOIN LATERAL (
          SELECT ST_StartPoint((array_agg(d.geom ORDER BY d.path))[1]) AS first,
            ST_EndPoint((array_agg(d.geom ORDER BY d.path DESC))[1]) AS last
          FROM ST_Dump({g}) AS d
          WHERE ST_GeometryType(d.geom) = 'ST_LineString' AND NOT ST_IsEmpty(d.geom)
        ) AS e
        CROSS JOIN LATERAL (
          SELECT ST_Z(e.last) - ST_Z(e.first) AS rise,
            CASE WHEN ST_Distance(e.first, e.last) > 0.000001
              THEN ST_Distance(e.first, e.last) END AS run
        ) AS s
        """,
    )


@tools.tool(
    "angle_at_vertices",
    "Angle at vertices",
    inputs=[Port("layer", "vector", help="Line or polygon layer")],
    outputs=[RESULT],
)
def angle_at_vertices(context: RunContext, layer: Vector) -> Vector:
    """Create a point at every corner, with its angle in the field ``angle``.

    For polygons this is the angle inside of the polygon, from 0 to 360 degrees: 90 at
    the corners of a rectangle, more than 180 where the outline bends inwards. For lines
    it is the angle between both segments, from 0 to 180: 180 is straight on, and 0 a
    turn back. The ends of open lines have no angle and are left out.

    The fields ``part``, ``ring`` (polygons only, the outer ring is 1) and ``vertex``
    have the position, counted from 1.
    """
    check_type(layer, "line", "polygon")
    # A polygon is on the left of a ring that is counter-clockwise and an outer one,
    # or clockwise and a hole. Repeated vertices have no direction, so
    # the ones before and after a corner are the next different ones.
    return explode(
        context,
        layer,
        "angles",
        "v.geom",
        joins="""
        CROSS JOIN LATERAL (
          SELECT r.path[1] + 1 AS ring, ST_ExteriorRing(r.geom) AS line,
            ST_IsPolygonCCW(r.geom) = (r.path[1] = 0) AS inside_left
          FROM ST_DumpRings(
            CASE WHEN ST_GeometryType({p}) = 'ST_Polygon' THEN {p} END) AS r
          UNION ALL
          SELECT NULL, {p}, NULL WHERE ST_GeometryType({p}) = 'ST_LineString'
        ) AS r
        CROSS JOIN LATERAL (
          SELECT q.geom, q.number, q.angle FROM (
            SELECT w.geom, w.number, CASE
              WHEN r.ring IS NULL THEN least(w.turn, 360 - w.turn)
              WHEN r.inside_left OR w.turn = 0 THEN w.turn
              ELSE 360 - w.turn END AS angle
            FROM (
              SELECT u.geom, u.number, u.after - u.before
                - 360 * floor((u.after - u.before) / 360) AS turn
              FROM (
                SELECT t.geom, t.number,
                  degrees(ST_Azimuth(t.geom, coalesce(
                    lag(t.geom) OVER (ORDER BY t.number),
                    CASE WHEN ST_IsClosed(r.line)
                      THEN last_value(t.geom) OVER () END))) AS before,
                  degrees(ST_Azimuth(t.geom, coalesce(
                    lead(t.geom) OVER (ORDER BY t.number),
                    CASE WHEN ST_IsClosed(r.line)
                      THEN first_value(t.geom) OVER () END))) AS after
                FROM (
                  SELECT o.geom, o.path[1] AS number,
                    lag(o.geom) OVER (ORDER BY o.path) AS previous,
                    max(o.path[1]) FILTER (WHERE NOT (o.geom = ST_StartPoint(r.line)))
                      OVER () AS last
                  FROM ST_DumpPoints(r.line) AS o
                ) AS t
                WHERE (t.previous IS NULL OR NOT (t.previous = t.geom))
                  AND (t.number <= t.last OR NOT ST_IsClosed(r.line))
              ) AS u
            ) AS w
          ) AS q WHERE q.angle IS NOT NULL
        ) AS v
        """,
        fields={
            "part": PART,
            "ring": "r.ring",
            "vertex": "v.number",
            "angle": "v.angle",
        },
        order="r.ring, v.number",
        metric=metric_of(context, layer),
    )
