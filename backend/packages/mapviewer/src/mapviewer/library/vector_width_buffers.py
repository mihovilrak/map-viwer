"""Vector geometry: buffers of lines whose width changes along the line."""

from __future__ import annotations

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import LINES, RESULT, check_type, number, reshape
from mapviewer.library.vector_dimensions import require_values
from mapviewer.library.vector_geometry import SEGMENTS
from mapviewer.tools import Param, Port, tools


def _wide(
    context: RunContext,
    layer: Vector,
    width: sql.Composable,
    segments: int,
) -> Vector:
    """Create the area that a disc covers which changes its size along a line.

    Between two vertices this is the convex hull of the discs around them.

    Args:
        context: Context of the run.
        layer: Lines.
        width: The width at the vertex ``v``; ``v.along`` is its distance from the
            start of the line, and ``v.length`` the length of the line.
        segments: Corners of a quarter circle.
    """
    return reshape(
        context,
        layer,
        "buffer",
        "s.geom",
        kinds=["line"],
        metric=True,
        joins="""
        CROSS JOIN LATERAL (
          SELECT ST_UnaryUnion(ST_Collect(h.geom)) AS geom FROM (
            SELECT ST_CollectionExtract(ST_ConvexHull(ST_Collect(
              c.disc, lead(c.disc) OVER (PARTITION BY c.path ORDER BY c.number))), 3)
              AS geom
            FROM (
              SELECT w.path, w.number, CASE WHEN w.width > 0
                THEN ST_Buffer(w.geom, w.width / 2, {segments}) ELSE w.geom END AS disc
              FROM (
                SELECT v.path, v.number, ST_Force2D(v.geom) AS geom,
                  {width} AS width
                FROM (
                  SELECT u.path, u.number, u.geom,
                    sum(u.step) OVER (PARTITION BY u.path ORDER BY u.number) AS along,
                    sum(u.step) OVER (PARTITION BY u.path) AS length
                  FROM (
                    SELECT d.path, p.path[1] AS number, p.geom,
                      coalesce(ST_Distance(p.geom, lag(p.geom)
                        OVER (PARTITION BY d.path ORDER BY p.path)), 0) AS step
                    FROM ST_Dump({g}) AS d CROSS JOIN LATERAL ST_DumpPoints(d.geom) AS p
                    WHERE ST_GeometryType(d.geom) = 'ST_LineString'
                  ) AS u
                ) AS v
              ) AS w
            ) AS c
          ) AS h
        ) AS s
        """,
        width=width,
        segments=segments,
    )


@tools.tool(
    "tapered_buffer",
    "Tapered buffer",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param(
            "start_width",
            "number",
            0.0,
            minimum=0,
            help="Metres from side to side at the start of the line",
        ),
        Param(
            "end_width",
            "number",
            10.0,
            minimum=0,
            help="Metres from side to side at the end of the line",
        ),
        SEGMENTS,
    ],
)
def tapered_buffer(
    context: RunContext,
    layer: Vector,
    start_width: float,
    end_width: float,
    segments: int,
) -> Vector:
    """Create the area around lines that gets wider or narrower along them.

    The width changes evenly with the distance from the start, for example to draw a
    river that grows downstream. The ends are round. Each part of a line with several
    parts goes from the start width to the end width.
    """
    check_type(layer, "line")
    if start_width == 0 and end_width == 0:
        raise ToolError("Enter a width for the start or the end")
    return _wide(
        context,
        layer,
        sql.SQL("{first} + ({last} - {first}) * v.along / nullif(v.length, 0)").format(
            first=number(start_width), last=number(end_width)
        ),
        segments,
    )


@tools.tool(
    "variable_width_buffer_by_m",
    "Variable width buffer by M",
    inputs=[Port("layer", "vector", help="Line layer with measures (M values)")],
    outputs=[RESULT],
    params=[
        Param(
            "factor",
            "number",
            1.0,
            minimum=0.000001,
            maximum=1_000_000,
            help="Measures are multiplied by it to get metres",
        ),
        SEGMENTS,
    ],
)
def variable_width_buffer_by_m(
    context: RunContext, layer: Vector, factor: float, segments: int
) -> Vector:
    """Create the area around lines whose width follows the measures of the vertices.

    The measure of a vertex is the width there in metres, from side to side; between
    two vertices the width changes evenly. Where the measure is zero or less, the area
    narrows to a point, and lines without any width are left out. "Add measures" and
    "Set M from raster" write measures.
    """
    check_type(layer, "line")
    require_values(context, layer, "M")
    width = sql.SQL("ST_M(v.geom) * {}").format(number(factor))
    return _wide(context, layer, width, segments)
