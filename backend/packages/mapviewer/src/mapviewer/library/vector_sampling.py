"""Vector creation and sampling: random and regular sample points."""

from __future__ import annotations

import random

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import (
    LINES,
    POLYGONS,
    RESULT,
    added_fields,
    check_amount,
    check_type,
    explode,
    metric_of,
    number,
    numeric_field,
    total,
    transformed,
)
from mapviewer.library.vector_grids import (
    AREA,
    CRS,
    EXTENT,
    TOUCHING,
    Extent,
    area_of,
    lattice,
    result_name,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

SEED = Param(
    "seed",
    "integer",
    None,
    minimum=1,
    maximum=1_000_000_000,
    help="Any number; the same one gives the same points again",
)
COUNT = Param(
    "count", "integer", 100, minimum=1, maximum=1_000_000, help="Number of points"
)


@tools.tool(
    "regular_points",
    "Regular points",
    inputs=[AREA],
    outputs=[RESULT],
    params=[
        Param("spacing", "number", minimum=0.001, help="Metres between the points"),
        Param(
            "inset",
            "number",
            0.0,
            minimum=0,
            help="Metres from the edge of the area to the first points",
        ),
        EXTENT,
        CRS,
        TOUCHING,
    ],
)
def regular_points(
    context: RunContext,
    layer: Vector | None,
    spacing: float,
    inset: float,
    extent: Extent | None,
    crs: int | str | None,
    only_at_features: bool,
) -> Vector:
    """Create points at a fixed spacing over a layer or an extent.

    They start in the south-west corner. The fields ``column`` and ``row`` are counted
    from 1.
    """
    area = area_of(context, layer, extent, crs)
    start = (area.west + inset, area.south + inset)
    return lattice(
        context, layer, area, start, (spacing, spacing), inset, only_at_features
    )


@tools.tool(
    "regular_points_in_polygons",
    "Regular points in polygons",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param("spacing", "number", minimum=0.001, help="Metres between the points")
    ],
)
def regular_points_in_polygons(
    context: RunContext, layer: Vector, spacing: float
) -> Vector:
    """Create points at a fixed spacing inside of polygons, with their attributes.

    The coordinates are multiples of the spacing in a system in metres, so the points of
    neighbouring polygons form one grid. Points on the border are left out.
    """
    check_type(layer, "polygon")
    metric = metric_of(context, layer)
    boxes = total(
        Workspace.of(context),
        layer,
        metric,
        "((ST_XMax({g}) - ST_XMin({g})) / {spacing} + 1)"
        " * ((ST_YMax({g}) - ST_YMin({g})) / {spacing} + 1)",
        spacing=spacing,
    )
    check_amount(boxes, "points")
    return explode(
        context,
        layer,
        "points",
        "s.geom",
        kind="polygon",
        joins="CROSS JOIN LATERAL generate_series("
        "ceil(ST_XMin({p}) / {spacing})::bigint,"
        " floor(ST_XMax({p}) / {spacing})::bigint) AS x(n)"
        " CROSS JOIN LATERAL generate_series("
        "ceil(ST_YMin({p}) / {spacing})::bigint,"
        " floor(ST_YMax({p}) / {spacing})::bigint) AS y(n)"
        " CROSS JOIN LATERAL (SELECT ST_SetSRID(ST_MakePoint("
        "x.n * {spacing}, y.n * {spacing}), {srid}) AS geom) AS s",
        where="ST_Contains({p}, s.geom)",
        order="y.n, x.n",
        metric=metric,
        spacing=spacing,
        srid=metric,
    )


def generated_points(
    area: sql.Composable, count: sql.Composable, seed: int | None, row: sql.Composable
) -> sql.Composable:
    """Return the call that makes random points in a polygon.

    Args:
        area: The polygon.
        count: Number of points.
        seed: Start of the random numbers, if they have to be repeatable.
        row: Number that differs between polygons, so that equal shapes do not get
            the same points.
    """
    if seed is None:
        return sql.SQL("ST_GeneratePoints({}, {})").format(area, count)
    return sql.SQL(
        "ST_GeneratePoints({}, {}, mod({} + {}, 2147483646)::integer + 1)"
    ).format(area, count, sql.SQL("{}::bigint").format(sql.Literal(seed)), row)


def _points_in_polygons(
    context: RunContext, layer: Vector, count: sql.Composable, seed: int | None
) -> Vector:
    """Create random points in each polygon; ``a`` is the layer."""
    check_type(layer, "polygon")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    check_amount(
        total(ws, layer, metric, "greatest({count}, 0)", count=count), "points"
    )
    attributes, _ = ws.attributes(layer, "a")
    shape = sql.SQL("ST_CollectionExtract({}, 3)").format(
        transformed(sql.Identifier("a", "geom"), layer.srid, metric)
    )
    number_ = sql.SQL("s.count")
    return ws.create_vector(
        sql.SQL(
            "SELECT {} AS geom {} FROM {} AS a"
            " CROSS JOIN LATERAL (SELECT greatest({}, 0)::integer AS count) AS s"
            " CROSS JOIN LATERAL ST_Dump(CASE WHEN s.count > 0 THEN {} END) AS p"
            " ORDER BY a.fid, p.path"
        ).format(
            transformed(sql.Identifier("p", "geom"), metric, layer.srid),
            attributes,
            ws.relation(layer),
            count,
            generated_points(shape, number_, seed, sql.SQL("a.fid")),
        ),
        srid=layer.srid,
        name=f"{layer.name} random points",
        context=context,
    )


@tools.tool(
    "random_points_in_polygons",
    "Random points in polygons",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "count",
            "number",
            10.0,
            minimum=0,
            help="Number of points, for each polygon or each square kilometre",
        ),
        Param(
            "per",
            "choice",
            "polygon",
            choices=("polygon", "square kilometre"),
            help="What the number of points is for",
        ),
        Param(
            "count_field",
            "field",
            None,
            help="Field of the layer that is used instead of the count",
        ),
        SEED,
    ],
)
def random_points_in_polygons(
    context: RunContext,
    layer: Vector,
    count: float,
    per: str,
    count_field: str | None,
    seed: int | None,
) -> Vector:
    """Create random points inside of each polygon, with its attributes.

    Numbers are rounded to whole points. Polygons with the number 0, or without a value
    in the count field, get none.
    """
    ws = Workspace.of(context)
    amount: sql.Composable = number(count)
    if count_field is not None:
        amount = numeric_field(ws, layer, "a", count_field)
    if per == "square kilometre":
        amount = sql.SQL("{} * ST_Area({}) / 1000000").format(
            amount,
            transformed(sql.Identifier("a", "geom"), layer.srid, ws.metric_srid(layer)),
        )
    return _points_in_polygons(
        context, layer, sql.SQL("round({})").format(amount), seed
    )


@tools.tool(
    "dot_density",
    "Dot density",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "amount_field",
            "field",
            help="Field of the layer with an amount, such as inhabitants",
        ),
        Param(
            "amount_per_dot",
            "number",
            100.0,
            minimum=0.000001,
            help="One dot stands for this amount",
        ),
        SEED,
    ],
)
def dot_density(
    context: RunContext,
    layer: Vector,
    amount_field: str,
    amount_per_dot: float,
    seed: int | None,
) -> Vector:
    """Show amounts stored in polygons as randomly placed dots.

    Use amounts such as inhabitants, not rates such as inhabitants per square
    kilometre. A dot does not show where something is, only how much there is in its
    polygon. Amounts are rounded to whole dots.
    """
    amount = numeric_field(Workspace.of(context), layer, "a", amount_field)
    return _points_in_polygons(
        context,
        layer,
        sql.SQL("round({} / {})").format(amount, number(amount_per_dot)),
        seed,
    )


@tools.tool(
    "random_points_in_extent",
    "Random points in extent",
    inputs=[AREA],
    outputs=[RESULT],
    params=[COUNT, EXTENT, CRS, SEED],
)
def random_points_in_extent(
    context: RunContext,
    layer: Vector | None,
    count: int,
    extent: Extent | None,
    crs: int | str | None,
    seed: int | None,
) -> Vector:
    """Create random points in the rectangle around a layer, or in an extent."""
    area = area_of(context, layer, extent, crs)
    if area.west == area.east or area.south == area.north:
        raise ToolError("The area has no width or height")
    return Workspace.of(context).create_vector(
        sql.SQL("SELECT {} AS geom FROM ST_Dump({}) AS p ORDER BY p.path").format(
            transformed(sql.Identifier("p", "geom"), area.metric, area.srid),
            generated_points(area.box, sql.Literal(count), seed, sql.Literal(0)),
        ),
        srid=area.srid,
        name=result_name(layer, "random points"),
    )


@tools.tool(
    "random_points_along_lines",
    "Random points along lines",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        Param(
            "count",
            "integer",
            10,
            minimum=1,
            maximum=1_000_000,
            help="Number of points on each line",
        ),
        SEED,
    ],
)
def random_points_along_lines(
    context: RunContext, layer: Vector, count: int, seed: int | None
) -> Vector:
    """Create random points on each line, with its attributes.

    Every place on a line is equally likely. Lines with several parts get this number of
    points in total. The field ``distance`` has the distance from the start in metres,
    measured part after part.
    """
    check_type(layer, "line")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    check_amount(total(ws, layer, metric, "1") * count, "points")
    if seed is None:
        seed = random.randrange(1, 2**31)  # noqa: S311
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT {point} AS geom {attributes} {fields} FROM {layer} AS a"
            " CROSS JOIN LATERAL (SELECT nullif(ST_Length({geom}), 0) AS length) AS l"
            " CROSS JOIN LATERAL (SELECT i.n, l.length"
            # 52 bits of the hash are an evenly spread fraction
            " * ('x' || left(md5(concat_ws(':', {seed}, a.fid, i.n)), 13))"
            "::bit(52)::bigint / 4503599627370496 AS distance"
            " FROM generate_series(1, {count}) AS i(n)) AS s"
            " CROSS JOIN LATERAL (SELECT q.geom, q.length, q.total - q.length AS start"
            " FROM (SELECT d.geom, ST_Length(d.geom) AS length,"
            " sum(ST_Length(d.geom)) OVER (ORDER BY d.path) AS total"
            " FROM ST_Dump({geom}) AS d"
            " WHERE ST_GeometryType(d.geom) = 'ST_LineString') AS q"
            " WHERE q.length > 0 AND s.distance <= q.total"
            " ORDER BY q.total LIMIT 1) AS p ORDER BY a.fid, s.n"
        ).format(
            point=transformed(
                sql.SQL(
                    "ST_LineInterpolatePoint(p.geom,"
                    " greatest(0, least(1, (s.distance - p.start) / p.length)))"
                ),
                metric,
                layer.srid,
            ),
            attributes=attributes,
            fields=added_fields(names, {"distance": "s.distance"}, {}),
            layer=ws.relation(layer),
            geom=transformed(sql.Identifier("a", "geom"), layer.srid, metric),
            seed=sql.Literal(seed),
            count=sql.Literal(count),
        ),
        srid=layer.srid,
        name=f"{layer.name} random points",
        context=context,
    )
