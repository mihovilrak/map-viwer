"""Vector geometry: shapes made from the features of one layer."""

from __future__ import annotations

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

LAYER = Port("layer", "vector", help="Layer to process")
RESULT = Port("result", "vector")


@tools.tool(
    "buffer",
    "Buffer",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param("distance", "number", help="Metres; negative values shrink polygons"),
        Param("segments", "integer", 8, minimum=1, maximum=100, help="Per quarter"),
        Param("cap", "choice", "round", choices=("round", "flat", "square")),
        Param("join", "choice", "round", choices=("round", "mitre", "bevel")),
        Param("dissolve", "boolean", False, help="Merge all buffers into one"),
    ],
)
def buffer(
    context: RunContext,
    layer: Vector,
    distance: float,
    segments: int,
    cap: str,
    join: str,
    dissolve: bool,
) -> Vector:
    """Create the area within a distance of each feature.

    Distances are true metres: layers in degrees or Web Mercator are measured in
    the UTM zone in their middle.
    """
    ws = Workspace.of(context)
    metric = ws.metric_srid(layer)
    context.log(f"Measuring in EPSG:{metric}")
    shape = sql.SQL("ST_Buffer(ST_Transform(a.geom, {}), {}, {})").format(
        sql.Literal(metric),
        sql.Literal(distance),
        sql.Literal(f"quad_segs={segments} endcap={cap} join={join}"),
    )
    back = sql.SQL("ST_Transform({}, {})")
    srid = sql.Literal(layer.srid)
    if dissolve:
        query = sql.SQL("SELECT {} AS geom FROM {} AS a").format(
            back.format(sql.SQL("ST_Union({})").format(shape), srid),
            ws.relation(layer),
        )
    else:
        attributes, _ = ws.attributes(layer, "a")
        query = sql.SQL("SELECT a.fid, {} AS geom {} FROM {} AS a").format(
            back.format(shape, srid), attributes, ws.relation(layer)
        )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} buffer", context=context
    )


@tools.tool("centroids", "Centroids", inputs=[LAYER], outputs=[RESULT])
def centroids(context: RunContext, layer: Vector) -> Vector:
    """Create the geometric centre of each feature.

    The centre of a curved or hollow shape can lie outside of it; use "Point on
    surface" if it has to be inside.
    """
    ws = Workspace.of(context)
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL("SELECT a.fid, ST_Centroid(a.geom) AS geom {} FROM {} AS a").format(
            attributes, ws.relation(layer)
        ),
        srid=layer.srid,
        name=f"{layer.name} centroids",
        context=context,
    )
