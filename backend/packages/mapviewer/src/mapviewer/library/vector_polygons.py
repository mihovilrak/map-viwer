"""Vector geometry: merge, cut and build polygons, and tessellations."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import (
    GROUP,
    LAYER,
    LINES,
    PART,
    POINTS,
    POLYGONS,
    RESULT,
    aggregate,
    check_type,
    explode,
    in_system,
    metric_of,
    number,
    reshape,
    reshape_parts,
    total,
    transformed,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


@tools.tool(
    "dissolve",
    "Dissolve",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "field",
            "field",
            None,
            help="Field of the layer: features with the same value are merged. Empty:"
            " all are merged",
        ),
        Param(
            "separate_parts",
            "boolean",
            False,
            help="Make a feature of each part that does not touch the others",
        ),
    ],
)
def dissolve(
    context: RunContext, layer: Vector, field: str | None, separate_parts: bool
) -> Vector:
    """Merge features and remove the borders between them.

    Only the chosen field is kept. The field ``count`` has the number of features that
    were merged. Features without a value form a group of their own.
    """
    return aggregate(
        context,
        layer,
        "dissolved",
        "ST_Union({g})",
        field=field,
        single=separate_parts,
    )


@tools.tool(
    "fast_dissolve_of_touching_parts",
    "Fast dissolve of touching parts",
    inputs=[LAYER],
    outputs=[RESULT],
)
def fast_dissolve_of_touching_parts(context: RunContext, layer: Vector) -> Vector:
    """Merge parts of a feature that touch or overlap.

    Every feature is treated by itself; use "Dissolve" to merge features.
    """
    return reshape(context, layer, "dissolved", "ST_UnaryUnion({g})")


@tools.tool("lines_to_polygons", "Lines to polygons", inputs=[LINES], outputs=[RESULT])
def lines_to_polygons(context: RunContext, layer: Vector) -> Vector:
    """Turn each line into a polygon; open lines are closed with a straight segment.

    If a line has several parts, those inside of another part become holes. If a line
    crosses itself, all areas that it encloses are filled. Lines without an area are
    left out. Use "Polygonize" if several lines together form the outline.
    """
    check_type(layer, "line")
    return reshape(
        context,
        layer,
        "polygons",
        "ST_BuildArea(ST_UnaryUnion(s.geom))",
        joins="CROSS JOIN LATERAL (SELECT ST_Collect(CASE"
        " WHEN ST_IsClosed(d.geom) THEN d.geom"
        " ELSE ST_AddPoint(d.geom, ST_StartPoint(d.geom)) END ORDER BY d.path) AS geom"
        " FROM ST_Dump({g}) AS d WHERE ST_GeometryType(d.geom) = 'ST_LineString')"
        " AS s",
    )


@tools.tool(
    "polygonize",
    "Polygonize",
    inputs=[LINES],
    outputs=[RESULT],
)
def polygonize(context: RunContext, layer: Vector) -> Vector:
    """Build a polygon for every area that is enclosed by lines.

    Lines are split where they cross; loose ends are ignored. The polygons have no
    fields. Areas inside of others become polygons of their own; use "Build areas" to
    get holes.
    """
    check_type(layer, "line")
    ws = Workspace.of(context)
    return ws.create_vector(
        sql.SQL(
            "SELECT d.geom FROM (SELECT ST_Polygonize(n.geom) AS geom FROM ("
            "SELECT ST_UnaryUnion(ST_CollectionExtract(ST_Collect(a.geom), 2)) AS geom"
            " FROM {} AS a) AS n) AS s CROSS JOIN LATERAL ST_Dump(s.geom) AS d"
        ).format(ws.relation(layer)),
        srid=layer.srid,
        name=f"{layer.name} polygons",
        context=context,
    )


@tools.tool(
    "build_areas",
    "Build areas",
    inputs=[LINES],
    outputs=[RESULT],
    params=[GROUP],
)
def build_areas(context: RunContext, layer: Vector, field: str | None) -> Vector:
    """Build polygons with holes from lines that together form their outlines.

    An area inside of another one becomes a hole, one inside of a hole is filled
    again, and so on. Lines are split where they cross; loose ends are ignored.
    """
    check_type(layer, "line")
    return aggregate(
        context,
        layer,
        "areas",
        "ST_BuildArea(ST_UnaryUnion(ST_CollectionExtract(ST_Collect({g}), 2)))",
        field=field,
        single=True,
    )


@tools.tool(
    "polygons_to_lines", "Polygons to lines", inputs=[POLYGONS], outputs=[RESULT]
)
def polygons_to_lines(context: RunContext, layer: Vector) -> Vector:
    """Turn the outlines of polygons into lines, with all holes.

    A border between two polygons appears twice, once for each of them.
    """
    return reshape(context, layer, "outlines", "ST_Boundary({g})", kinds=["polygon"])


@tools.tool(
    "fill_holes",
    "Fill holes",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "maximum_area",
            "number",
            None,
            minimum=0,
            help="Square metres; larger holes stay. Empty: all holes are filled",
        )
    ],
)
def fill_holes(
    context: RunContext, layer: Vector, maximum_area: float | None
) -> Vector:
    """Remove the holes of polygons.

    Other features that lie in a hole are not changed, so polygons can overlap then.
    """
    if maximum_area is None:
        kept: sql.Composable = sql.SQL("")
    else:
        kept = sql.SQL(
            ", ARRAY(SELECT ST_ExteriorRing(r.geom) FROM ST_DumpRings(d.geom) AS r"
            " WHERE r.path[1] > 0 AND ST_Area({}) > {} ORDER BY r.path)"
        ).format(
            transformed(
                sql.Identifier("r", "geom"), layer.srid, metric_of(context, layer)
            ),
            number(maximum_area),
        )
    return reshape_parts(
        context,
        layer,
        "filled",
        "polygon",
        "ST_MakePolygon(ST_ExteriorRing({p}){kept})",
        merge=True,
        kept=kept,
    )


@tools.tool("extract_holes", "Extract holes", inputs=[POLYGONS], outputs=[RESULT])
def extract_holes(context: RunContext, layer: Vector) -> Vector:
    """Create a polygon for each hole, with the attributes of its feature.

    The fields ``part`` and ``hole`` have its position, counted from 1.
    """
    return explode(
        context,
        layer,
        "holes",
        "r.geom",
        kind="polygon",
        joins="CROSS JOIN LATERAL ST_DumpRings("
        "CASE WHEN ST_GeometryType({p}) = 'ST_Polygon' THEN {p} END) AS r",
        where="r.path[1] > 0",
        fields={"part": PART, "hole": "r.path[1]"},
        order="r.path",
    )


@tools.tool(
    "keep_n_biggest_parts",
    "Keep N biggest parts",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[Param("parts", "integer", 1, minimum=1, help="Number of parts to keep")],
)
def keep_n_biggest_parts(context: RunContext, layer: Vector, parts: int) -> Vector:
    """Keep only the parts with the largest area of each feature."""
    metric = metric_of(context, layer)
    return reshape(
        context,
        layer,
        "biggest parts",
        "s.geom",
        kinds=["polygon"],
        joins="CROSS JOIN LATERAL (SELECT ST_Collect(q.geom) AS geom FROM"
        " (SELECT d.geom FROM ST_Dump({g}) AS d"
        " WHERE ST_GeometryType(d.geom) = 'ST_Polygon'"
        " ORDER BY ST_Area({part}) DESC, d.path LIMIT {parts}) AS q) AS s",
        part=transformed(sql.Identifier("d", "geom"), layer.srid, metric),
        parts=parts,
    )


@tools.tool(
    "subdivide",
    "Subdivide",
    inputs=[Port("layer", "vector", help="Line or polygon layer")],
    outputs=[RESULT],
    params=[
        Param(
            "vertices",
            "integer",
            256,
            minimum=5,
            maximum=100_000,
            help="Most vertices that a piece may have",
        )
    ],
)
def subdivide(context: RunContext, layer: Vector, vertices: int) -> Vector:
    """Cut features with many vertices into smaller pieces.

    Analyses of large, detailed polygons run much faster afterwards. The cuts are
    straight, along the axes. "Dissolve" puts the pieces together again.
    """
    check_type(layer, "line", "polygon")
    return explode(
        context,
        layer,
        "pieces",
        "s.geom",
        joins="CROSS JOIN LATERAL ST_Subdivide({p}, {vertices}) AS s(geom)",
        vertices=vertices,
    )


@tools.tool(
    "eliminate_small_polygons",
    "Eliminate small polygons",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "area",
            "number",
            minimum=0,
            help="Square metres; smaller polygons are merged into a neighbour",
        ),
        Param(
            "neighbour",
            "choice",
            "longest shared border",
            choices=("longest shared border", "largest area", "smallest area"),
            help="Which neighbour a small polygon is merged into",
        ),
    ],
)
def eliminate_small_polygons(
    context: RunContext, layer: Vector, area: float, neighbour: str
) -> Vector:
    """Merge slivers and other small polygons into a neighbour.

    The neighbour keeps its attributes. It has to share a border that is longer than a
    point. Small polygons that only touch other small ones are merged in further
    rounds; those without any large neighbour stay as they are.
    """
    check_type(layer, "polygon")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    order: LiteralString = "s.border DESC"
    if neighbour == "largest area":
        order = "ST_Area(b.geom) DESC"
    elif neighbour == "smallest area":
        order = "ST_Area(b.geom)"
    current = in_system(ws, layer, metric)
    before = left = total(ws, current, metric, "1")
    for _ in range(100):
        context.check_cancelled()
        attributes, _names = ws.attributes(current, "b")
        merged = ws.create_vector(
            sql.SQL(
                "WITH pairs AS ("
                "SELECT DISTINCT ON (a.fid) a.fid AS small, b.fid AS large, a.geom"
                " FROM {layer} AS a JOIN {layer} AS b ON ST_Intersects(a.geom, b.geom)"
                " CROSS JOIN LATERAL (SELECT ST_Length("
                "ST_Intersection(ST_Boundary(a.geom), b.geom)) AS border) AS s"
                " WHERE ST_Area(a.geom) < {area} AND ST_Area(b.geom) >= {area}"
                " AND s.border > 0 ORDER BY a.fid, {order}, b.fid),"
                " slivers AS (SELECT p.large, ST_Collect(p.geom) AS geom"
                " FROM pairs AS p GROUP BY p.large)"
                " SELECT b.fid, CASE WHEN s.geom IS NULL THEN b.geom ELSE"
                " ST_UnaryUnion(ST_Collect(b.geom, s.geom)) END AS geom {attributes}"
                " FROM {layer} AS b LEFT JOIN slivers AS s ON s.large = b.fid"
                " WHERE NOT EXISTS (SELECT 1 FROM pairs AS p WHERE p.small = b.fid)"
            ).format(
                layer=ws.relation(current),
                area=number(area),
                order=sql.SQL(order),
                attributes=attributes,
            ),
            srid=metric,
            name=layer.name,
        )
        now = total(ws, merged, metric, "1")
        current = merged
        if now == left:
            break
        left = now
    small = total(ws, current, metric, "(ST_Area({g}) < {area})::integer", area=area)
    context.log(f"{before - left:.0f} polygons were merged into a neighbour")
    if small:
        context.log(f"{small:.0f} small polygons have no large neighbour", "warning")
    return reshape(
        context,
        in_system(ws, current, layer.srid),
        "without small polygons",
        "{g}",
    )


@tools.tool(
    "force_counter_clockwise_outer_rings",
    "Force counter-clockwise outer rings",
    inputs=[POLYGONS],
    outputs=[RESULT],
)
def force_counter_clockwise_outer_rings(context: RunContext, layer: Vector) -> Vector:
    """Turn outer rings counter-clockwise and holes clockwise.

    GeoJSON asks for this direction. The shape stays the same.
    """
    return reshape(
        context, layer, "oriented", "ST_ForcePolygonCCW({g})", kinds=["polygon"]
    )


@tools.tool(
    "force_clockwise_outer_rings",
    "Force clockwise outer rings",
    inputs=[POLYGONS],
    outputs=[RESULT],
)
def force_clockwise_outer_rings(context: RunContext, layer: Vector) -> Vector:
    """Turn outer rings clockwise and holes counter-clockwise.

    Shapefiles use this direction. The shape stays the same.
    """
    return reshape(
        context, layer, "oriented", "ST_ForcePolygonCW({g})", kinds=["polygon"]
    )


# --- tessellation

MARGIN = Param(
    "margin",
    "number",
    10.0,
    minimum=1,
    maximum=1000,
    help="Percent of the size of the layer that is added around the points",
)
_BOX: LiteralString = (
    "(SELECT ST_Expand(ST_SetSRID(e.box::geometry, {srid}),"
    " greatest(ST_XMax(e.box) - ST_XMin(e.box), ST_YMax(e.box) - ST_YMin(e.box))"
    " * {margin} / 100) FROM"
    " (SELECT ST_Extent(p.geom) AS box FROM {points} AS p) AS e)"
)


def _sites(context: RunContext, layer: Vector) -> Vector:
    """Store each point of a layer by itself, in metres, with its attributes."""
    check_type(layer, "point")
    metric = metric_of(context, layer)
    ws = Workspace.of(context)
    attributes, _ = ws.attributes(layer, "a")
    sites = ws.create_vector(
        sql.SQL(
            "SELECT a.fid, ST_Force2D(d.geom) AS geom {} FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump({}) AS d"
            " WHERE ST_GeometryType(d.geom) = 'ST_Point' ORDER BY a.fid, d.path"
        ).format(
            attributes,
            ws.relation(layer),
            transformed(sql.Identifier("a", "geom"), layer.srid, metric),
        ),
        srid=metric,
        name=layer.name,
    )
    if total(ws, sites, metric, "1") < 2:
        raise ToolError("At least two points are needed")
    return sites


@tools.tool(
    "voronoi_polygons",
    "Voronoi polygons",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[MARGIN],
)
def voronoi_polygons(context: RunContext, layer: Vector, margin: float) -> Vector:
    """Create for each point the area that is closer to it than to any other.

    The polygons have the attributes of the points. If several points lie on the same
    place, only the first one gets a polygon.
    """
    ws = Workspace.of(context)
    sites = _sites(context, layer)
    attributes, _ = ws.attributes(sites, "p")
    box = sql.SQL(_BOX).format(
        srid=sql.Literal(sites.srid), margin=number(margin), points=ws.relation(sites)
    )
    return ws.create_vector(
        sql.SQL(
            "WITH box AS MATERIALIZED (SELECT {box} AS geom),"
            " cells AS (SELECT d.path, d.geom FROM (SELECT ST_VoronoiPolygons("
            "ST_CollectionExtract(ST_Collect(p.geom), 1), 0.0,"
            " (SELECT geom FROM box)) AS geom FROM {points} AS p) AS v"
            " CROSS JOIN LATERAL ST_Dump(v.geom) AS d)"
            " SELECT DISTINCT ON (c.path) p.fid, {cell} AS geom {attributes}"
            " FROM cells AS c CROSS JOIN box AS b"
            " JOIN {points} AS p ON ST_Intersects(c.geom, p.geom)"
            " ORDER BY c.path, p.fid"
        ).format(
            box=box,
            points=ws.relation(sites),
            cell=transformed(
                sql.SQL("ST_Intersection(c.geom, b.geom)"), sites.srid, layer.srid
            ),
            attributes=attributes,
        ),
        srid=layer.srid,
        name=f"{layer.name} Voronoi",
        context=context,
    )


@tools.tool(
    "voronoi_lines",
    "Voronoi lines",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[MARGIN],
)
def voronoi_lines(context: RunContext, layer: Vector, margin: float) -> Vector:
    """Create the lines that are equally far from their two nearest points.

    These are the borders between Voronoi polygons, without the outer frame.
    """
    ws = Workspace.of(context)
    sites = _sites(context, layer)
    box = sql.SQL(_BOX).format(
        srid=sql.Literal(sites.srid), margin=number(margin), points=ws.relation(sites)
    )
    return ws.create_vector(
        sql.SQL(
            "WITH box AS MATERIALIZED (SELECT {box} AS geom)"
            " SELECT {line} AS geom FROM (SELECT ST_VoronoiLines("
            "ST_CollectionExtract(ST_Collect(p.geom), 1), 0.0,"
            " (SELECT geom FROM box)) AS geom FROM {points} AS p) AS v"
            " CROSS JOIN box AS b CROSS JOIN LATERAL"
            " ST_Dump(ST_CollectionExtract(ST_Intersection(v.geom, b.geom), 2)) AS d"
        ).format(
            box=box,
            points=ws.relation(sites),
            line=transformed(sql.Identifier("d", "geom"), sites.srid, layer.srid),
        ),
        srid=layer.srid,
        name=f"{layer.name} Voronoi lines",
        context=context,
    )


@tools.tool(
    "delaunay_triangulation",
    "Delaunay triangulation",
    inputs=[POINTS],
    outputs=[RESULT],
)
def delaunay_triangulation(context: RunContext, layer: Vector) -> Vector:
    """Connect points to triangles that are as regular as possible.

    No point lies inside the circle around a triangle. At least three points are
    needed that are not on one line. The triangles have no fields.
    """
    check_type(layer, "point")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    return ws.create_vector(
        sql.SQL(
            "SELECT {} AS geom FROM (SELECT ST_DelaunayTriangles("
            "ST_CollectionExtract(ST_Collect({}), 1)) AS geom FROM {} AS a) AS s"
            " CROSS JOIN LATERAL ST_Dump(s.geom) AS d"
        ).format(
            transformed(sql.Identifier("d", "geom"), metric, layer.srid),
            transformed(sql.Identifier("a", "geom"), layer.srid, metric),
            ws.relation(layer),
        ),
        srid=layer.srid,
        name=f"{layer.name} triangles",
        context=context,
    )


@tools.tool(
    "triangulate_polygons",
    "Triangulate polygons",
    inputs=[POLYGONS],
    outputs=[RESULT],
)
def triangulate_polygons(context: RunContext, layer: Vector) -> Vector:
    """Fill polygons with triangles that use only their own vertices.

    Holes stay free. The triangles have the attributes of their polygon; the fields
    ``part`` and ``triangle`` have the position, counted from 1.
    """
    return explode(
        context,
        layer,
        "triangles",
        "t.geom",
        kind="polygon",
        joins="CROSS JOIN LATERAL ST_Dump(ST_TriangulatePolygon("
        "CASE WHEN ST_GeometryType({p}) = 'ST_Polygon' THEN {p} END)) AS t",
        fields={"part": PART, "triangle": "t.path[1]"},
        order="t.path",
    )
