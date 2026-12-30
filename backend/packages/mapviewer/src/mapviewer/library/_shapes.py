"""What the modules for vector tools have in common: building their queries.

The text of a query is always written in the module; values, names and the parts
that depend on the layer are filled in for ``{...}``. In these templates

* ``{g}`` is the geometry of a feature (``a`` is the alias of the layer),
* ``{p}`` is one part of it, a point, line or polygon that is not a multi type,

both in the coordinate system the tool works in.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Literal, LiteralString

from psycopg import sql
from pyproj import CRS
from pyproj.exceptions import CRSError

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.postgis import WEB_SRID, Workspace, unique_name
from mapviewer.tools import Param, Port

LAYER = Port("layer", "vector", help="Layer to process")
POINTS = Port("layer", "vector", help="Point layer")
LINES = Port("layer", "vector", help="Line layer")
POLYGONS = Port("layer", "vector", help="Polygon layer")
RESULT = Port("result", "vector")
GROUP = Param(
    "field",
    "field",
    None,
    help="Field of the layer: one result for each of its values. Empty: one for all",
)

MAX_FEATURES = 1_000_000
"""Most features that a tool makes out of nothing, such as cells or points."""

PART: LiteralString = "coalesce(d.path[1], 1)"
"""Number of the part, for ``fields`` of :func:`explode`."""

STATIONS: LiteralString = """
CROSS JOIN LATERAL (SELECT nullif(ST_Length({p}), 0) AS length) AS l
CROSS JOIN LATERAL (
  SELECT least({offset} + i.n * {spacing}, l.length) AS distance
  FROM generate_series(
    0, floor((l.length - {offset}) / {spacing} + 1e-9)::integer
  ) AS i(n)
  UNION ALL
  SELECT l.length WHERE {end} AND (l.length < {offset} OR l.length - {offset}
    - floor((l.length - {offset}) / {spacing} + 1e-9) * {spacing} > 0.001)
) AS s
"""
"""Positions along a line: ``s.distance`` of ``l.length``."""

Kind = Literal["point", "line", "polygon"]
Value = sql.Composable | float | bool

_SINGLE: dict[Kind, LiteralString] = {
    "point": "ST_Point",
    "line": "ST_LineString",
    "polygon": "ST_Polygon",
}
_NUMBER_OF: dict[Kind, int] = {"point": 1, "line": 2, "polygon": 3}
_ARTICLE: dict[Kind, str] = {
    "point": "a point",
    "line": "a line",
    "polygon": "a polygon",
}


# --- parts of queries


def number(value: float) -> sql.Composed:
    """Return a number for a query; never an integer, so divisions are exact."""
    return sql.SQL("({}::double precision)").format(sql.Literal(float(value)))


def _filled(template: LiteralString, values: Mapping[str, Value]) -> sql.Composed:
    parts: dict[str, sql.Composable] = {}
    for key, value in values.items():
        if isinstance(value, sql.Composable):
            parts[key] = value
        elif isinstance(value, float):
            parts[key] = number(value)
        else:
            parts[key] = sql.Literal(value)
    return sql.SQL(template).format(**parts)


def transformed(geometry: sql.Composable, source: int, target: int) -> sql.Composable:
    """Move a geometry to another system; unchanged if it is the same one.

    Leaving out the needless ``ST_Transform`` lets indexes be used.
    """
    if source == target:
        return geometry
    return sql.SQL("ST_Transform({}, {})").format(geometry, sql.Literal(target))


def added_fields(
    taken: Sequence[str],
    fields: Mapping[str, LiteralString],
    values: Mapping[str, Value],
) -> sql.Composed:
    """Return new columns for a ``SELECT`` list, each after a comma.

    A number is added to the name of a new column if there is such a field.
    """
    used = {"fid", "geom", *taken}
    parts = []
    for wanted, template in fields.items():
        name = unique_name(wanted, used)
        used.add(name)
        parts.append(
            sql.SQL(", {} AS {}").format(_filled(template, values), identifier(name))
        )
    return sql.Composed(parts)


def moved_point(
    planar: bool,
    srid: int,
    point: sql.Composable,
    distance: sql.Composable,
    bearing: sql.Composable,
) -> sql.Composable:
    """Return a point at a distance and bearing from another one.

    Args:
        planar: Calculate in the plane of the coordinate system, which has to be
            in metres, with its grid north. Otherwise on the ellipsoid, with true
            north.
        srid: Coordinate system of the point and the result.
        point: The point to start from.
        distance: Metres.
        bearing: Degrees clockwise from north.
    """
    if planar:
        return sql.SQL(
            "ST_Translate({p}, {d} * sin(radians({b})), {d} * cos(radians({b})))"
        ).format(p=point, d=distance, b=bearing)
    return transformed(
        sql.SQL("ST_Project({}::geography, {}, radians({}))::geometry").format(
            transformed(point, srid, 4326), distance, bearing
        ),
        4326,
        srid,
    )


def direction_at(
    line: sql.Composable, distance: sql.Composable, length: sql.Composable
) -> sql.Composable:
    """Return the direction of a line at a place, in radians clockwise from north.

    It is measured over 2 cm, so at a vertex it lies between both directions.

    Args:
        line: The line, in metres.
        distance: The place, from the start of the line.
        length: Length of the line; not zero.
    """
    return sql.SQL(
        "ST_Azimuth(ST_LineInterpolatePoint({line},"
        " greatest(0, ({at} - least(0.01, {length} / 1000)) / {length})),"
        " ST_LineInterpolatePoint({line},"
        " least(1, ({at} + least(0.01, {length} / 1000)) / {length})))"
    ).format(line=line, at=distance, length=length)


def numeric_field(
    ws: Workspace, data: Table, alias: LiteralString, field: str
) -> sql.Composed:
    """Return the number in a field; ``NULL`` if there is none.

    Text is read as a number if it is one, also with a decimal comma.

    Raises:
        ToolError: If the field can not hold numbers.
    """
    column = ws.column(data, field)
    name = identifier(alias, field)
    if column.is_number:
        return sql.SQL(
            "(CASE WHEN {0}::double precision > '-Infinity'"
            " AND {0}::double precision < 'Infinity'"
            " THEN {0}::double precision END)"
        ).format(name)
    if column.is_text:
        return sql.SQL(
            r"(CASE WHEN {0} ~ '^\s*[-+]?([0-9]+([.,][0-9]*)?|[.,][0-9]+)"
            r"([eE][-+]?[0-9]+)?\s*$'"
            " THEN replace({0}, ',', '.')::double precision END)"
        ).format(name)
    raise ToolError(f'The field "{field}" does not hold numbers')


# --- checks


def check_type(layer: Vector, *kinds: Kind) -> None:
    """Stop if a layer can not have features of these kinds.

    Raises:
        ToolError: If its type is another one.
    """
    found = layer.geom_type.upper()
    if "GEOMETRY" in found or any(kind.upper() in found for kind in kinds):
        return
    wanted = " or ".join(_ARTICLE[kind] for kind in kinds)
    raise ToolError(f"{layer.name or 'The input'} is not {wanted} layer")


def check_amount(amount: float, what: str) -> None:
    """Stop before too many features are made.

    Raises:
        ToolError: If there would be more than :data:`MAX_FEATURES`.
    """
    if amount > MAX_FEATURES:
        raise ToolError(
            f"This would make about {amount:,.0f} {what}; at most"
            f" {MAX_FEATURES:,} are possible"
        )


def total(
    ws: Workspace, layer: Vector, srid: int, expression: LiteralString, **values: Value
) -> float:
    """Return the sum of an expression over all features; ``{g}`` is in ``srid``."""
    query = sql.SQL("SELECT coalesce(sum({}), 0)::double precision FROM {} AS a")
    g = transformed(sql.Identifier("a", "geom"), layer.srid, srid)
    with ws.connection() as conn:
        row = conn.execute(
            query.format(_filled(expression, {"g": g, **values}), ws.relation(layer)),
            {},
        ).fetchone()
    return float(row[0]) if row else 0.0


# --- coordinate systems


def srid_of(ws: Workspace, crs: int | str) -> int:
    """Return the number of a coordinate system the user chose.

    Raises:
        ToolError: If the database does not have it.
    """
    text = str(crs).strip()
    if found := re.fullmatch(r"(?:EPSG:)?(\d{1,6})", text, re.IGNORECASE):
        code: int | None = int(found[1])
    else:
        try:
            code = CRS.from_user_input(text).to_epsg(min_confidence=100)
        except CRSError:
            code = None
    if code is None or not _definition(ws, code):
        raise ToolError("The coordinate system is not known; use an EPSG code")
    return code


def _definition(ws: Workspace, srid: int) -> str:
    with ws.connection() as conn:
        row = conn.execute(
            "SELECT proj4text FROM spatial_ref_sys WHERE srid = %s", (srid,)
        ).fetchone()
    return (row[0] or "") if row else ""


def is_metric(ws: Workspace, srid: int) -> bool:
    """Whether a coordinate system can be measured in, in metres."""
    text = _definition(ws, srid)
    return srid != WEB_SRID and "+units=m" in text and "+proj=merc" not in text


def is_geographic(ws: Workspace, srid: int) -> bool:
    """Whether the coordinates are degrees."""
    return "+proj=longlat" in _definition(ws, srid)


def metric_of(context: RunContext, layer: Vector) -> int:
    """Return the system to measure a layer in, and write it to the log."""
    metric = Workspace.of(context).metric_srid(layer)
    if metric != layer.srid:
        context.log(f"Measuring in EPSG:{metric}")
    return metric


def in_system(ws: Workspace, layer: Vector, srid: int) -> Vector:
    """Return a layer in another system: itself, or a temporary, indexed copy."""
    if layer.srid == srid:
        return layer
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL("SELECT a.fid, {} AS geom {} FROM {} AS a").format(
            transformed(sql.Identifier("a", "geom"), layer.srid, srid),
            attributes,
            ws.relation(layer),
        ),
        srid=srid,
        name=layer.name,
    )


# --- kinds of tools


def reshape(
    context: RunContext,
    layer: Vector,
    name: str,
    shape: LiteralString,
    *,
    kinds: Sequence[Kind] = (),
    metric: bool = False,
    joins: LiteralString = "",
    fields: Mapping[str, LiteralString] | None = None,
    **values: Value,
) -> Vector:
    """Replace the geometry of each feature; id and attributes stay.

    Args:
        context: Context of the run.
        layer: Layer to read.
        name: Put after the layer's name.
        shape: Template of the new geometry.
        kinds: Kinds of layers that the tool accepts; all if empty.
        metric: Calculate in metres.
        joins: Template of what follows the layer in ``FROM``.
        fields: Templates of new fields, by name.
        values: Values for the templates.
    """
    if kinds:
        check_type(layer, *kinds)
    ws = Workspace.of(context)
    work = metric_of(context, layer) if metric else layer.srid
    g = transformed(sql.Identifier("a", "geom"), layer.srid, work)
    filled: dict[str, Value] = {"g": g, **values}
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL("SELECT a.fid, {} AS geom {} {} FROM {} AS a {}").format(
            transformed(_filled(shape, filled), work, layer.srid),
            attributes,
            added_fields(names, fields or {}, filled),
            ws.relation(layer),
            _filled(joins, filled),
        ),
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


def reshape_parts(
    context: RunContext,
    layer: Vector,
    name: str,
    kind: Kind,
    shape: LiteralString,
    *,
    result: Kind | None = None,
    metric: bool = False,
    merge: bool = False,
    **values: Value,
) -> Vector:
    """Replace each part of a feature, and put the parts together again.

    Args:
        context: Context of the run.
        layer: Layer to read.
        name: Put after the layer's name.
        kind: Kind of the parts; others are left out.
        shape: Template of the new part.
        result: Kind of the result, if it is another one.
        metric: Calculate in metres.
        merge: Dissolve parts that overlap.
        values: Values for the template.
    """
    collected: LiteralString = "ST_Collect({shape} ORDER BY d.path)"
    if merge:
        collected = "ST_UnaryUnion(ST_Collect({shape} ORDER BY d.path))"
    check_type(layer, kind)
    ws = Workspace.of(context)
    work = metric_of(context, layer) if metric else layer.srid
    attributes, _ = ws.attributes(layer, "a")
    part = _filled(shape, {"p": sql.Identifier("d", "geom"), **values})
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {back} AS geom {attributes} FROM {layer} AS a"
            " CROSS JOIN LATERAL (SELECT ST_CollectionExtract({shape}, {number})"
            " AS geom FROM ST_Dump({g}) AS d"
            " WHERE ST_GeometryType(d.geom) = {single}"
            " AND NOT ST_IsEmpty(d.geom)) AS s"
        ).format(
            back=transformed(sql.Identifier("s", "geom"), work, layer.srid),
            attributes=attributes,
            layer=ws.relation(layer),
            shape=sql.SQL(collected).format(shape=part),
            number=sql.Literal(_NUMBER_OF[result or kind]),
            g=transformed(sql.Identifier("a", "geom"), layer.srid, work),
            single=sql.Literal(_SINGLE[kind]),
        ),
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


def explode(
    context: RunContext,
    layer: Vector,
    name: str,
    shape: LiteralString,
    *,
    kind: Kind | None = None,
    fields: Mapping[str, LiteralString] | None = None,
    joins: LiteralString = "",
    where: LiteralString = "true",
    order: LiteralString = "1",
    metric: int | None = None,
    **values: Value,
) -> Vector:
    """Make features from every part of a feature; attributes are copied.

    Ids are kept if there is only one result for each feature.

    Args:
        context: Context of the run.
        layer: Layer to read.
        name: Put after the layer's name.
        shape: Template of the geometry.
        kind: Kind of the parts; others are left out. All if ``None``.
        fields: Templates of new fields, by name.
        joins: Template of what follows the parts in ``FROM``.
        where: Template of a condition.
        order: Template of the order of the results of a part.
        metric: System to calculate in, from :func:`metric_of`.
        values: Values for the templates.
    """
    if kind is not None:
        check_type(layer, kind)
    ws = Workspace.of(context)
    work = metric or layer.srid
    filled: dict[str, Value] = {"p": sql.Identifier("d", "geom"), **values}
    attributes, names = ws.attributes(layer, "a")
    only = (
        sql.SQL("ST_GeometryType(d.geom) = {}").format(sql.Literal(_SINGLE[kind]))
        if kind is not None
        else sql.SQL("true")
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, {shape} AS geom {attributes} {fields} FROM {layer} AS a"
            " CROSS JOIN LATERAL ST_Dump({g}) AS d {joins}"
            " WHERE NOT ST_IsEmpty(d.geom) AND {only} AND {where}"
            " ORDER BY a.fid, d.path, {order}"
        ).format(
            shape=transformed(_filled(shape, filled), work, layer.srid),
            attributes=attributes,
            fields=added_fields(names, fields or {}, filled),
            layer=ws.relation(layer),
            g=transformed(sql.Identifier("a", "geom"), layer.srid, work),
            joins=_filled(joins, filled),
            only=only,
            where=_filled(where, filled),
            order=_filled(order, filled),
        ),
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


def aggregate(
    context: RunContext,
    layer: Vector,
    name: str,
    shape: LiteralString,
    *,
    field: str | None = None,
    single: bool = False,
    metric: bool = False,
    **values: Value,
) -> Vector:
    """Make one feature of the whole layer, or one for each value of a field.

    The result has that field, and ``count``, the number of features used.

    Args:
        context: Context of the run.
        layer: Layer to read.
        name: Put after the layer's name.
        shape: Template of the geometry, with an aggregate function.
        field: Field to group by.
        single: Make a feature of each part of the result.
        metric: Calculate in metres.
        values: Values for the template.
    """
    ws = Workspace.of(context)
    work = metric_of(context, layer) if metric else layer.srid
    g = transformed(sql.Identifier("a", "geom"), layer.srid, work)
    key: sql.Composable = sql.SQL("")
    group: sql.Composable = sql.SQL("")
    names: list[str] = []
    if field is not None:
        ws.column(layer, field)
        names.append(field)
        key = sql.SQL(", {} AS {}").format(identifier("a", field), identifier(field))
        group = sql.SQL("GROUP BY {0} ORDER BY {0}").format(identifier("a", field))
    count = unique_name("count", {"fid", "geom", *names})
    names.append(count)
    query = sql.SQL(
        "SELECT {} AS geom {}, count(*)::integer AS {} FROM {} AS a {}"
    ).format(
        transformed(_filled(shape, {"g": g, **values}), work, layer.srid),
        key,
        identifier(count),
        ws.relation(layer),
        group,
    )
    if single:
        query = sql.SQL(
            "SELECT d.geom {} FROM ({}) AS s CROSS JOIN LATERAL ST_Dump(s.geom) AS d"
        ).format(
            sql.Composed(
                [sql.SQL(", {}").format(identifier("s", name_)) for name_ in names]
            ),
            query,
        )
    return ws.create_vector(
        query, srid=layer.srid, name=f"{layer.name} {name}", context=context
    )


def measure(
    context: RunContext,
    layer: Vector,
    name: str,
    fields: Mapping[str, LiteralString],
    *,
    kinds: Sequence[Kind] = (),
    metric: bool = False,
    joins: LiteralString = "",
    **values: Value,
) -> Vector:
    """Add fields to a layer; geometries stay as they are.

    The arguments are those of :func:`reshape`.
    """
    if kinds:
        check_type(layer, *kinds)
    ws = Workspace.of(context)
    work = metric_of(context, layer) if metric else layer.srid
    g = transformed(sql.Identifier("a", "geom"), layer.srid, work)
    filled: dict[str, Value] = {"g": g, **values}
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL("SELECT a.fid, a.geom {} {} FROM {} AS a {}").format(
            attributes,
            added_fields(names, fields, filled),
            ws.relation(layer),
            _filled(joins, filled),
        ),
        srid=layer.srid,
        name=f"{layer.name} {name}",
        context=context,
    )


def number_list(name: str, text: str) -> list[float]:
    """Read numbers separated by commas or semicolons.

    Raises:
        ToolError: If something else is among them.
    """
    try:
        values = [float(v) for v in re.split(r"[;,\s]+", text.strip()) if v]
    except ValueError:
        values = []
    if not values or not all(abs(v) < 1e15 for v in values):
        raise ToolError(f"{name}: expected numbers separated by commas")
    return values
