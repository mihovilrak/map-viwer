"""Vector sampling: designs for field work, by class, with spacing and on transects."""

from __future__ import annotations

import math
from typing import Any, LiteralString

import numpy as np
from psycopg import sql
from scipy.stats import qmc

from mapviewer.context import RunContext
from mapviewer.data import Vector, unique_name
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._relations import POLYGONS as ONLY_POLYGONS
from mapviewer.library._relations import aligned, comparable, fetch, random_seed
from mapviewer.library._shapes import (
    POLYGONS,
    RESULT,
    added_fields,
    check_amount,
    metric_of,
    number,
    transformed,
)
from mapviewer.library._vertices import read_parts, stream
from mapviewer.library.vector_centerlines import inside
from mapviewer.library.vector_sampling import COUNT, SEED, generated_points
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools


def _areas(context: RunContext, layer: Vector) -> tuple[Workspace, Vector, int]:
    """Return valid polygons to put points in, and the system to measure them in."""
    ws = Workspace.of(context)
    source = aligned(ws, context, layer, layer.srid, valid=True, only=ONLY_POLYGONS)
    return ws, source, metric_of(context, source)


def _points(
    context: RunContext,
    layer: Vector,
    srid: int,
    rows: dict[str, tuple[LiteralString, list[Any]]],
    fields: dict[str, LiteralString],
    name: str,
) -> Vector:
    """Create points with the attributes of the polygons that they lie in.

    Args:
        context: Context of the run.
        layer: The polygons.
        srid: Coordinate system of the places.
        rows: Lists with their type: ``id`` of the polygon, ``x``, ``y`` and others.
        fields: Templates of new fields; ``s`` has the lists.
        name: Put after the name of the layer.
    """
    ws = Workspace.of(context)
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT {} AS geom {} {} FROM unnest({}) WITH ORDINALITY AS s({}, n)"
            " JOIN {} AS a ON a.fid = s.id ORDER BY s.n"
        ).format(
            transformed(
                sql.SQL("ST_SetSRID(ST_MakePoint(s.x, s.y), {})").format(
                    sql.Literal(srid)
                ),
                srid,
                layer.srid,
            ),
            attributes,
            added_fields(names, fields, {}),
            sql.SQL(", ").join(
                sql.SQL("{}::{}").format(sql.Placeholder(key), sql.SQL(type_))
                for key, (type_, _) in rows.items()
            ),
            sql.SQL(", ").join(map(sql.Identifier, rows)),
            ws.relation(layer),
        ),
        {key: values for key, (_, values) in rows.items()},
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


# --- by class


def shares(sizes: list[float], total: int, least: int) -> list[int]:
    """Divide a number of points by size, so that the sum is exact.

    What is left after rounding down goes to the largest remainders.

    Args:
        sizes: Sizes of the classes.
        total: Number of points.
        least: Points that every class gets in any case.
    """
    free = max(0, total - least * len(sizes))
    whole = sum(sizes)
    exact = [free * size / whole for size in sizes]
    result = [math.floor(value) for value in exact]
    order = sorted(range(len(sizes)), key=lambda i: (result[i] - exact[i], i))
    for i in order[: free - sum(result)]:
        result[i] += 1
    return [least + count for count in result]


@tools.tool(
    "stratified_random_points",
    "Stratified random points",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param("class_field", "field", help="Field of the polygons with the class"),
        COUNT,
        Param(
            "divide",
            "choice",
            "by area",
            choices=("by area", "equally"),
            help="How the points are divided among the classes",
        ),
        Param(
            "minimum",
            "integer",
            0,
            minimum=0,
            maximum=1_000_000,
            help="Points that every class gets at least, however small it is",
        ),
        SEED,
    ],
)
def stratified_random_points(
    context: RunContext,
    layer: Vector,
    class_field: str,
    count: int,
    divide: str,
    minimum: int,
    seed: int | None,
) -> Vector:
    """Create random points in every class of polygons, such as every land use.

    This is the usual way to choose places for checking a map or for field work: small
    classes are not missed, as they can be with points that are spread over everything.
    All polygons of a class are treated as one area, so places that several of them
    cover do not get more points.

    The points have the field with the class and ``number``, counted from 1 in each
    class. Polygons without a class are a class of their own. The number of points is
    the total, unless the minimum needs more.
    """
    ws, source, metric = _areas(context, layer)
    value = comparable(ws.column(layer, class_field), identifier("a", class_field))
    merged = ws.create_vector(
        sql.SQL(
            "SELECT min(a.fid) AS first, ST_Union({}) AS geom FROM {} AS a"
            " GROUP BY {} ORDER BY 1"
        ).format(
            transformed(sql.Identifier("a", "geom"), layer.srid, metric),
            ws.relation(source),
            value,
        ),
        srid=metric,
    )
    found = fetch(
        ws,
        sql.SQL("SELECT m.fid, ST_Area(m.geom) FROM {} AS m ORDER BY m.fid").format(
            ws.relation(merged)
        ),
    )
    sizes = [size if divide == "by area" else 1.0 for _, size in found]
    counts = shares(sizes, count, minimum) if found else []
    check_amount(sum(counts), "points")
    if sum(counts) > count:
        context.log(f"The minimum for each class needs {sum(counts)} points", "warning")
    seed = random_seed(context, seed)
    return ws.create_vector(
        sql.SQL(
            "SELECT {point} AS geom, {name} AS {field}, p.path[1] AS {number}"
            " FROM {merged} AS m"
            " JOIN unnest(%(ids)s::bigint[], %(counts)s::integer[]) AS c(id, count)"
            " ON c.id = m.fid AND c.count > 0 JOIN {layer} AS a ON a.fid = m.first"
            " CROSS JOIN LATERAL ST_Dump({points}) AS p ORDER BY m.fid, p.path"
        ).format(
            point=transformed(sql.Identifier("p", "geom"), metric, layer.srid),
            name=identifier("a", class_field),
            field=identifier(class_field),
            number=identifier(unique_name("number", {"fid", "geom", class_field})),
            merged=ws.relation(merged),
            layer=ws.relation(layer),
            points=generated_points(
                sql.SQL("m.geom"), sql.SQL("c.count"), max(1, seed), sql.SQL("m.fid")
            ),
        ),
        {"ids": [fid for fid, _ in found], "counts": counts},
        srid=layer.srid,
        name=f"{layer.name} sample",
        context=context,
    )


# --- with spacing

_TRIES = 30
"""Places that are tried for each square with the spacing as its side."""


def with_spacing(places: np.ndarray, spacing: float, most: int | None) -> list[int]:
    """Return numbers of places that are not closer to each other than a spacing.

    The places are looked at in their order; one is taken if no other one that was taken
    before is too close.

    Args:
        places: Coordinates.
        spacing: Smallest distance.
        most: Stop after this number.
    """
    # At most one place fits into a cell whose diagonal is the spacing.
    cells = np.floor(places / (spacing / math.sqrt(2))).astype(np.int64).tolist()
    around = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) < 4]
    taken: dict[tuple[int, int], tuple[float, float]] = {}
    result: list[int] = []
    limit = spacing * spacing
    for number_, ((x, y), (column, row)) in enumerate(
        zip(places.tolist(), cells, strict=True)
    ):
        if (column, row) in taken:
            continue
        for i, j in around:
            other = taken.get((column + i, row + j))
            if other is not None and (other[0] - x) ** 2 + (other[1] - y) ** 2 < limit:
                break
        else:
            taken[column, row] = (x, y)
            result.append(number_)
            if len(result) == most:
                break
    return result


@tools.tool(
    "random_points_with_minimum_spacing",
    "Random points with minimum spacing",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "spacing",
            "number",
            minimum=0.001,
            help="Metres; no two points are closer to each other",
        ),
        Param(
            "count",
            "integer",
            None,
            minimum=1,
            maximum=1_000_000,
            help="Most points in total. Empty: as many as there is room for",
        ),
        SEED,
    ],
)
def random_points_with_minimum_spacing(
    context: RunContext,
    layer: Vector,
    spacing: float,
    count: int | None,
    seed: int | None,
) -> Vector:
    """Create random points in polygons that keep a distance from each other.

    The points are spread more evenly than with "Random points in polygons", but still
    without a pattern. The distance is also kept between points of different polygons.
    The points have the attributes of their polygon.

    Without a number, nearly all of the area gets points: about 0.7 for each square with
    the spacing as its side.
    """
    ws, source, metric = _areas(context, layer)
    seed = random_seed(context, seed)
    shape = sql.SQL("ST_CollectionExtract({}, 3)").format(
        transformed(sql.Identifier("a", "geom"), layer.srid, metric)
    )
    tries = sql.SQL("ceil(ST_Area({}) / ({} ^ 2) * {} + 10)").format(
        shape, number(spacing), sql.Literal(_TRIES)
    )
    [(amount,)] = fetch(
        ws,
        sql.SQL("SELECT coalesce(sum({}), 0)::float8 FROM {} AS a").format(
            tries, ws.relation(source)
        ),
    )
    if amount > 5_000_000:
        raise ToolError(
            f"The spacing is too small for this area; it has room for about"
            f" {amount / _TRIES * 0.7:,.0f} points"
        )
    rows = fetch(
        ws,
        sql.SQL(
            "SELECT a.fid, ST_X(p.geom), ST_Y(p.geom) FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump({}) AS p ORDER BY a.fid, p.path"
        ).format(
            ws.relation(source),
            generated_points(
                shape,
                sql.SQL("{}::integer").format(tries),
                max(1, seed),
                sql.SQL("a.fid"),
            ),
        ),
    )
    context.progress(0.4)
    places = np.array(rows, dtype=float).reshape(-1, 3)
    order = np.random.default_rng(seed).permutation(len(places))
    chosen = np.sort(order[with_spacing(places[order, 1:], spacing, count)])
    if count is not None and len(chosen) < count:
        context.log(f"There is only room for {len(chosen)} points", "warning")
    ids = [rows[i][0] for i in chosen.tolist()]
    return _points(
        context,
        layer,
        metric,
        {
            "id": ("bigint[]", ids),
            "x": ("double precision[]", places[chosen, 1].tolist()),
            "y": ("double precision[]", places[chosen, 2].tolist()),
        },
        {},
        "spaced points",
    )


# --- evenly spread

_MOST_DRAWS = 2**21


def sobol_places(rings: list[np.ndarray], count: int, seed: int) -> np.ndarray:
    """Return places in a polygon from a scrambled Sobol sequence.

    Args:
        rings: Closed rings of all parts of the polygon.
        count: Number of places.
        seed: Start of the random numbers.
    """
    corners = np.concatenate(rings)
    low, size = corners.min(axis=0), np.ptp(corners, axis=0)
    engine = qmc.Sobol(2, rng=np.random.default_rng(seed))
    found: list[np.ndarray] = []
    missing, drawn, power = count, 0, max(4, math.ceil(math.log2(count + 1)))
    while missing > 0 and drawn < _MOST_DRAWS:
        # The sequence is only even in blocks whose size is a power of two.
        block = engine.random(2**power) if not drawn else engine.random(drawn)
        drawn += len(block)
        places = low + block * size
        places = places[inside(places, rings)][:missing]
        found.append(places)
        missing -= len(places)
    return np.concatenate(found)


@tools.tool(
    "sobol_points",
    "Sobol points",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "count",
            "integer",
            64,
            minimum=1,
            maximum=100_000,
            help="Number of points in each polygon",
        ),
        SEED,
    ],
)
def sobol_points(
    context: RunContext, layer: Vector, count: int, seed: int | None
) -> Vector:
    """Create points in each polygon that are spread evenly, but not on a grid.

    Means and areas that are estimated from such points are usually more exact than with
    random ones, because there are no clusters and gaps. This is a Sobol sequence with a
    random start.

    The points have the attributes of their polygon. The field ``number`` has their
    order, counted from 1: the first ones are spread evenly by themselves, so a sample
    can be stopped early, or made longer later with the same seed.
    """
    ws, source, metric = _areas(context, layer)
    seed = random_seed(context, seed)
    [(polygons,)] = fetch(
        ws, sql.SQL("SELECT count(*) FROM {} AS a").format(ws.relation(source))
    )
    check_amount(polygons * float(count), "points")
    ids: list[int] = []
    numbers: list[int] = []
    places: list[np.ndarray] = [np.empty((0, 2))]
    few = 0
    for rows in stream(context, source, metric, share=0.8):
        for fid, shape in rows:
            context.check_cancelled()
            rings = [
                ring[:, :2]
                for kind, paths in read_parts(shape)
                if kind == "polygon"
                for ring in paths
            ]
            corner = rings[0][0]
            found = sobol_places([ring - corner for ring in rings], count, seed + fid)
            few += len(found) < count
            ids += [fid] * len(found)
            numbers += range(1, len(found) + 1)
            places.append(found + corner)
    if few:
        context.log(f"{few} polygons are too thin to get all their points", "warning")
    whole = np.concatenate(places)
    return _points(
        context,
        layer,
        metric,
        {
            "id": ("bigint[]", ids),
            "x": ("double precision[]", whole[:, 0].tolist()),
            "y": ("double precision[]", whole[:, 1].tolist()),
            "number": ("integer[]", numbers),
        },
        {"number": "s.number"},
        "Sobol points",
    )


# --- on transects


@tools.tool(
    "transect_sampling_points",
    "Transect sampling points",
    inputs=[POLYGONS],
    outputs=[RESULT],
    params=[
        Param(
            "transects",
            "integer",
            5,
            minimum=1,
            maximum=100_000,
            help="Number of lines in each polygon",
        ),
        Param("length", "number", 100.0, minimum=0.001, help="Of a line, in metres"),
        Param(
            "spacing",
            "number",
            10.0,
            minimum=0.001,
            help="Metres between the points on a line",
        ),
        Param(
            "bearing",
            "number",
            None,
            minimum=0,
            maximum=360,
            help="Direction of all lines, in degrees clockwise from grid north. Empty:"
            " every line has a random one",
        ),
        SEED,
    ],
)
def transect_sampling_points(
    context: RunContext,
    layer: Vector,
    transects: int,
    length: float,
    spacing: float,
    bearing: float | None,
    seed: int | None,
) -> Vector:
    """Create points along lines (transects) that are placed at random in polygons.

    In the field, walking along a few lines is quicker than going to places that are
    spread everywhere. The middle of each line is a random place in the polygon. Points
    that would be outside of the polygon are left out.

    The points have the attributes of their polygon. The field ``transect`` has the
    number of the line, ``distance`` the metres from its start and ``bearing`` its
    direction.
    """
    if spacing > length:
        raise ToolError("The spacing must not be greater than the length")
    ws, source, metric = _areas(context, layer)
    seed = random_seed(context, seed)
    [(polygons,)] = fetch(
        ws, sql.SQL("SELECT count(*) FROM {} AS a").format(ws.relation(source))
    )
    steps = math.floor(length / spacing + 1e-9)
    check_amount(float(polygons) * transects * (steps + 1), "points")
    shape = sql.SQL("ST_CollectionExtract({}, 3)").format(
        transformed(sql.Identifier("a", "geom"), layer.srid, metric)
    )
    rows = fetch(
        ws,
        sql.SQL(
            "SELECT a.fid, p.path[1], ST_X(p.geom), ST_Y(p.geom) FROM {} AS a"
            " CROSS JOIN LATERAL ST_Dump({}) AS p ORDER BY a.fid, p.path"
        ).format(
            ws.relation(source),
            generated_points(
                shape, sql.Literal(transects), max(1, seed), sql.SQL("a.fid")
            ),
        ),
    )
    turns = np.random.default_rng(seed).uniform(0, 360, len(rows))
    if bearing is not None:
        turns[:] = bearing
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT {point} AS geom {attributes} {fields} FROM"
            " unnest(%(id)s::bigint[], %(number)s::integer[], %(x)s::float8[],"
            " %(y)s::float8[], %(turn)s::float8[]) AS s(id, number, x, y, turn)"
            " JOIN {layer} AS a ON a.fid = s.id JOIN {source} AS v ON v.fid = s.id"
            " CROSS JOIN LATERAL (SELECT {shape} AS geom OFFSET 0) AS o"
            " CROSS JOIN LATERAL (SELECT i.n * {spacing} AS along,"
            " ST_SetSRID(ST_MakePoint("
            "s.x + (i.n * {spacing} - {length} / 2) * sin(radians(s.turn)),"
            " s.y + (i.n * {spacing} - {length} / 2) * cos(radians(s.turn))), {metric})"
            " AS geom FROM generate_series(0, {steps}) AS i(n)) AS p"
            " WHERE ST_Intersects(o.geom, p.geom) ORDER BY s.id, s.number, p.along"
        ).format(
            point=transformed(sql.Identifier("p", "geom"), metric, layer.srid),
            attributes=attributes,
            fields=added_fields(
                names,
                {
                    "transect": "s.number",
                    "distance": "p.along",
                    "bearing": "s.turn",
                },
                {},
            ),
            layer=ws.relation(layer),
            source=ws.relation(source),
            shape=sql.SQL("ST_CollectionExtract({}, 3)").format(
                transformed(sql.Identifier("v", "geom"), layer.srid, metric)
            ),
            spacing=number(spacing),
            length=number(length),
            steps=sql.Literal(steps),
            metric=sql.Literal(metric),
        ),
        {
            "id": [row[0] for row in rows],
            "number": [row[1] for row in rows],
            "x": [row[2] for row in rows],
            "y": [row[3] for row in rows],
            "turn": turns.tolist(),
        },
        srid=layer.srid,
        name=f"{layer.name} transect points",
        context=context,
    )
