"""Shared by the tools that compare features of one or two vector layers.

In all queries ``a`` is the first layer and ``o`` the other one.
"""

from __future__ import annotations

import csv
import dataclasses
import secrets
from collections.abc import Mapping, Sequence
from typing import Any, LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.postgis import GEOMETRY, ID, WEB_SRID, Column, Workspace, unique_name
from mapviewer.tools import Param, Port

RESULT = Port("result", "vector")
FIELDS_HELP = "Field names, separated by commas"
WGS84 = 4326

POINTS, LINES, POLYGONS = 0, 1, 2
_DIMENSIONS = {"point": POINTS, "linestring": LINES, "polygon": POLYGONS}
_PLURALS = ("points", "lines", "polygons")

RELATIONS: dict[str, LiteralString] = {
    "intersects": "ST_Intersects({a}, {o})",
    "contains": "ST_Contains({a}, {o})",
    "within": "ST_Within({a}, {o})",
    "touches": "ST_Touches({a}, {o})",
    "crosses": "ST_Crosses({a}, {o})",
    "overlaps": "ST_Overlaps({a}, {o})",
    "equals": "ST_Equals({a}, {o})",
}
"""Condition for a feature ``a`` of the first layer and ``o`` of the other."""

RELATION_HELP = (
    "What a feature of the first layer has to do with one of the other: it"
    " contains it, lies within it, and so on"
)


def relation_param(*extra: str) -> Param:
    """Return the setting for the spatial relation."""
    return Param(
        "relation",
        "choice",
        "intersects",
        choices=(*RELATIONS, *extra),
        help=RELATION_HELP,
    )


# --- settings and names


def field_names(text: str) -> list[str]:
    """Split field names separated by commas; names with a comma can be quoted."""
    try:
        rows = list(csv.reader(text.splitlines(), skipinitialspace=True, strict=True))
    except csv.Error:
        raise ToolError(f"The list of fields cannot be read: {text}") from None
    names = [name.strip() for row in rows for name in row]
    return list(dict.fromkeys(name for name in names if name))


def number_column(ws: Workspace, data: Vector, name: str) -> Column:
    """Return a column that holds numbers, or raise."""
    column = ws.column(data, name)
    if not column.is_number:
        raise ToolError(f'"{name}" does not hold numbers')
    return column


def new_names(wanted: Sequence[str], taken: Sequence[str]) -> list[str]:
    """Return names for added columns that are not used yet."""
    used = {ID, GEOMETRY, *taken}
    names = []
    for name in wanted:
        names.append(unique_name(name, used))
        used.add(names[-1])
    return names


def new_columns(
    values: Mapping[str, sql.Composable], taken: Sequence[str]
) -> sql.Composable:
    """Return ``, value AS name`` for added columns, for a ``SELECT`` list."""
    names = new_names(list(values), taken)
    return sql.Composed(
        [
            sql.SQL(", {} AS {}").format(value, identifier(name))
            for value, name in zip(values.values(), names, strict=True)
        ]
    )


def comparable(column: Column, value: sql.Composable) -> sql.Composable:
    """Return a value that can be sorted and grouped (JSON cannot)."""
    if column.kind == "other":
        return sql.SQL("({})::text").format(value)
    return value


def random_seed(context: RunContext, seed: int | None) -> int:
    """Return the seed, or make one and write it to the log."""
    if seed is None:
        seed = secrets.randbelow(1_000_000)
        context.log(f"Seed: {seed}. Use it to get the same result again.")
    return seed


def fetch(
    ws: Workspace, query: sql.Composable, params: Mapping[str, Any] | None = None
) -> list[tuple[Any, ...]]:
    """Run a query and return its rows."""
    with ws.connection() as conn:
        return conn.execute(query, params or {}).fetchall()


def count(ws: Workspace, data: Vector) -> int:
    """Return the number of features, or of selected features."""
    query = sql.SQL("SELECT count(*) FROM {} AS a").format(ws.relation(data))
    return fetch(ws, query)[0][0]


def label(data: Vector, default: str) -> str:
    """Return the name of a layer for a message."""
    return data.name or default


# --- layers


def dimension(data: Vector) -> int | None:
    """Return 0 for points, 1 for lines, 2 for polygons, ``None`` if mixed."""
    name = data.geom_type.lower().removeprefix("multi").rstrip("zm")
    return _DIMENSIONS.get(name)


def require(data: Vector, *dimensions: int, what: str) -> None:
    """Raise if a layer has another type of geometry; mixed layers pass."""
    found = dimension(data)
    if found is not None and found not in dimensions:
        wanted = " or ".join(_PLURALS[d] for d in dimensions)
        raise ToolError(f"{label(data, what)}: expected {wanted}")


def _broken(shape: sql.Composable) -> sql.Composable:
    """Condition for geometries that make other operations fail."""
    return sql.SQL(
        "(NOT ST_IsValid({g}) OR left(GeometryType({g}), 18) = 'GEOMETRYCOLLECTION')"
    ).format(g=shape)


def aligned(
    ws: Workspace,
    context: RunContext,
    data: Vector,
    srid: int,
    *,
    valid: bool = False,
    only: int | None = None,
    what: str = "layer",
) -> Vector:
    """Return a layer in a coordinate system, ready to be joined.

    The layer itself is returned if nothing has to change. Otherwise it is
    copied to a temporary table, which gets an index, so that joins stay fast.
    Ids and attributes are the same in the copy.

    Args:
        ws: Workspace of the run.
        context: Gets a message if geometries are repaired or left out.
        data: The layer.
        srid: Coordinate system that is needed.
        valid: Repair invalid geometries, and reduce collections to their parts
            of the highest dimension.
        only: Use only features of this dimension.
        what: Name for messages, if the layer has none.
    """
    name = label(data, what)
    where = sql.SQL("true")
    changed = data.srid != srid
    if only is not None:
        require(data, only, what=what)
        if dimension(data) is None:
            where = sql.SQL("ST_Dimension(o.geom) = {}").format(sql.Literal(only))
            others = fetch(
                ws,
                sql.SQL(
                    "SELECT count(*) FROM {} AS o WHERE ST_Dimension(o.geom) <> {}"
                ).format(ws.relation(data), sql.Literal(only)),
            )[0][0]
            if others:
                changed = True
                context.log(
                    f"{name}: {others} features that are not"
                    f" {_PLURALS[only]} are not used",
                    "warning",
                )
    if valid:
        broken = fetch(
            ws,
            sql.SQL("SELECT count(*) FROM {} AS o WHERE {}").format(
                ws.relation(data), _broken(sql.SQL("o.geom"))
            ),
        )[0][0]
        if broken:
            changed = True
            context.log(
                f"{name}: {broken} invalid geometries were repaired for this",
                "warning",
            )
    if not changed:
        return data
    shape: sql.Composable = sql.SQL("o.geom")
    if data.srid != srid:
        shape = sql.SQL("ST_Transform(o.geom, {})").format(sql.Literal(srid))
    fixed: sql.Composable = sql.SQL("g.geom")
    if valid:
        fixed = sql.SQL(
            "CASE WHEN {} THEN ST_CollectionExtract(ST_MakeValid(g.geom),"
            " ST_Dimension(g.geom) + 1) ELSE g.geom END"
        ).format(_broken(fixed))
    attributes, _ = ws.attributes(data, "o")
    return ws.create_vector(
        sql.SQL(
            "SELECT o.fid, {} AS geom {} FROM {} AS o"
            " CROSS JOIN LATERAL (SELECT {} AS geom OFFSET 0) AS g WHERE {}"
        ).format(fixed, attributes, ws.relation(data), shape, where),
        srid=srid,
        name=data.name,
        context=context,
    )


def usable(
    ws: Workspace, context: RunContext, layer: Vector, *, only: int | None = None
) -> tuple[sql.Composable, sql.Composable]:
    """Read a layer whose own geometries go to the result unchanged.

    Returns:
        The table for ``FROM``, with the alias ``a``, and the geometry to
        calculate with. That one is valid, and NULL if there is none.
    """
    checked = aligned(ws, context, layer, layer.srid, valid=True, only=only)
    if checked is layer:
        return sql.SQL("{} AS a").format(ws.relation(layer)), sql.SQL("a.geom")
    return (
        sql.SQL("{} AS a LEFT JOIN {} AS v ON v.fid = a.fid").format(
            ws.relation(layer), ws.relation(checked)
        ),
        sql.SQL("v.geom"),
    )


def pair_attributes(
    ws: Workspace, layer: Vector, other: Vector
) -> tuple[sql.Composable, list[str]]:
    """Return the attributes of both layers, as ``a`` and ``o``."""
    first, names = ws.attributes(layer, "a")
    second, more = ws.attributes(other, "o", taken=names)
    return sql.Composed([first, second]), names + more


def chosen_attributes(
    ws: Workspace,
    data: Vector,
    alias: LiteralString,
    text: str,
    taken: Sequence[str],
    prefix: str = "",
) -> tuple[sql.Composable, list[str]]:
    """Return the attributes that the user listed, or all if none are."""
    wanted = field_names(text)
    for name in wanted:
        ws.column(data, name)
    exclude = [c.name for c in ws.columns(data) if wanted and c.name not in wanted]
    return ws.attributes(data, alias, exclude=exclude, prefix=prefix, taken=taken)


# --- measuring

_SIDE_BY_SIDE = 20
"""Metres up to which distances on the globe are measured in a plane."""


@dataclasses.dataclass(slots=True, frozen=True)
class Space:
    """How distances from the features of a layer are measured, in true metres.

    A layer that is projected in metres is measured in its own system. Degrees,
    Web Mercator and other units are measured on the ellipsoid, with PostGIS's
    type ``geography``.

    Attributes:
        layer_srid: Coordinate system of the first layer.
        plane: Whether the layer's own system is used.
        degrees: Whether the layer is stored in degrees.
    """

    layer_srid: int
    plane: bool
    degrees: bool

    @classmethod
    def of(cls, ws: Workspace, srid: int) -> Space:
        """Find out how to measure layers of a coordinate system."""
        row = fetch(
            ws,
            sql.SQL("SELECT proj4text FROM spatial_ref_sys WHERE srid = {}").format(
                sql.Literal(srid)
            ),
        )
        text = (row[0][0] or "") if row else ""
        plane = "+units=m" in text and "+proj=merc" not in text and srid != WEB_SRID
        return cls(srid, plane, "+proj=longlat" in text)

    @property
    def srid(self) -> int:
        """Coordinate system that the other layer must have."""
        return self.layer_srid if self.plane else WGS84

    def near(
        self,
        ws: Workspace,
        context: RunContext,
        other: Vector,
        *,
        only: int | None = None,
        what: str = "layer",
    ) -> Vector:
        """Prepare the other layer for fast distance queries."""
        data = aligned(ws, context, other, self.srid, only=only, what=what)
        if not self.plane:
            if data is other:
                data = ws.create_vector(
                    sql.SQL("SELECT * FROM {} AS o").format(ws.relation(other)),
                    srid=other.srid,
                    name=other.name,
                )
            with ws.connection() as conn:
                conn.execute(
                    sql.SQL("CREATE INDEX ON {} USING gist ((geom::geography))").format(
                        ws.relation(data)
                    )
                )
        return data

    def shape(self, geometry: sql.Composable) -> sql.Composable:
        """Return a geometry of the first layer in the form to measure with."""
        if self.plane:
            return geometry
        if self.layer_srid == WGS84:
            return sql.SQL("({})::geography").format(geometry)
        return sql.SQL("ST_Transform({}, 4326)::geography").format(geometry)

    def other(self, geometry: sql.Composable) -> sql.Composable:
        """Return a geometry of a layer from :meth:`near`; uses its index."""
        return geometry if self.plane else sql.SQL("({}::geography)").format(geometry)

    def area(self, geometry: sql.Composable) -> sql.Composable:
        """Return the area in square metres; geometry of the first layer."""
        return sql.SQL("ST_Area({})").format(self.shape(geometry))

    def length(self, geometry: sql.Composable) -> sql.Composable:
        """Return the length of lines in metres; geometry of the first layer."""
        return sql.SQL("ST_Length({})").format(self.shape(geometry))

    def perimeter(self, geometry: sql.Composable) -> sql.Composable:
        """Return the perimeter in metres; geometry of the first layer."""
        return sql.SQL("ST_Perimeter({})").format(self.shape(geometry))

    def distance(
        self, geometry: sql.Composable, other: sql.Composable
    ) -> sql.Composable:
        """Return the distance in metres between a pair of features.

        On the globe, PostGIS says 0 for borders that run side by side about a metre
        apart. So short distances are measured in a plane, whose scale is off by 0.04 %
        at most.

        Args:
            geometry: Geometry of the first layer.
            other: Geometry of a layer from :meth:`near`.
        """
        shape, near = self.shape(geometry), self.other(other)
        exact = sql.SQL("ST_Distance({}, {})").format(near, shape)
        if self.plane:
            return exact
        return sql.SQL(
            "(CASE WHEN ST_DWithin({near}, {shape}, {short}) THEN ST_Distance("
            "ST_Transform({g}, {best}), ST_Transform({o}, {best})) ELSE {exact} END)"
        ).format(
            near=near,
            shape=shape,
            short=sql.Literal(_SIDE_BY_SIDE),
            g=geometry,
            o=other,
            best=sql.SQL("_ST_BestSRID({}, {})").format(shape, near),
            exact=exact,
        )

    def within(
        self, geometry: sql.Composable, other: sql.Composable, distance: float
    ) -> sql.Composable:
        """Return the condition that a pair is at most some metres apart."""
        near = sql.SQL("ST_DWithin({}, {}, {})").format(
            self.other(other), self.shape(geometry), sql.Literal(distance)
        )
        if self.plane or distance >= _SIDE_BY_SIDE:
            return near
        return sql.SQL("({} AND {} <= {})").format(
            near, self.distance(geometry, other), sql.Literal(distance)
        )

    def pair(
        self,
        function: LiteralString,
        geometry: sql.Composable,
        other: sql.Composable,
    ) -> sql.Composable:
        """Apply a function such as ``ST_ShortestLine`` to a pair of features.

        If the layer is not measured in its own system, the pair is projected
        to the best plane for it. ``_ST_BestSRID`` is what PostGIS uses for its
        own functions on ``geography``.

        Args:
            function: Function of two geometries that returns a geometry.
            geometry: Geometry of the first layer.
            other: Geometry of a layer from :meth:`near`.

        Returns:
            The result, in the system of the first layer.
        """
        if self.plane:
            return sql.SQL(function + "({}, {})").format(geometry, other)
        return sql.SQL(
            "ST_Transform(" + function + "(ST_Transform({g}, {best}),"
            " ST_Transform({o}, {best})), {srid})"
        ).format(
            g=geometry,
            o=other,
            best=sql.SQL("_ST_BestSRID({}, {})").format(
                self.shape(geometry), self.other(other)
            ),
            srid=sql.Literal(self.layer_srid),
        )

    def back(self, geometry: sql.Composable) -> sql.Composable:
        """Return a geometry of a layer from :meth:`near` in the first system."""
        if self.srid == self.layer_srid:
            return geometry
        return sql.SQL("ST_Transform({}, {})").format(
            geometry, sql.Literal(self.layer_srid)
        )

    def nearest(
        self,
        ws: Workspace,
        near: Vector,
        geometry: sql.Composable,
        *,
        neighbours: int = 1,
        maximum: float | None = None,
        exclude: sql.Composable | None = None,
    ) -> sql.Composable:
        """Return a subquery with the nearest features, for ``LATERAL``.

        The index gives the candidates in order of distance. In degrees the
        nearest one could be wrong, so for such layers the index is on
        ``geography``; its order is that on a sphere, up to 0.5 % off. That is
        why a few more candidates are ranked again by their exact distance.

        Args:
            ws: Workspace of the run.
            near: Layer from :meth:`near`.
            geometry: Geometry of the first layer.
            neighbours: How many features.
            maximum: Largest distance in metres.
            exclude: Condition for features ``o`` to skip.

        Returns:
            Query with all columns of ``near``, ``_near_distance`` in metres and
            ``_near_rank``, starting at 1.
        """
        shape = self.shape(geometry)
        other = self.other(sql.SQL("o.geom"))
        limit = sql.SQL("")
        if maximum is not None:
            limit = sql.SQL("AND c._near_distance <= {}").format(sql.Literal(maximum))
        return sql.SQL(
            "(SELECT c.*, row_number() OVER (ORDER BY c._near_distance, c.fid)"
            " AS _near_rank"
            " FROM (SELECT o.*, {distance} AS _near_distance"
            " FROM {near} AS o WHERE {keep}"
            " ORDER BY {other} <-> {shape} LIMIT {candidates}) AS c"
            " WHERE c._near_distance IS NOT NULL {limit}"
            " ORDER BY c._near_distance, c.fid LIMIT {neighbours})"
        ).format(
            other=other,
            shape=shape,
            distance=self.distance(geometry, sql.SQL("o.geom")),
            near=ws.relation(near),
            keep=sql.SQL("NOT ({})").format(exclude) if exclude else sql.SQL("true"),
            candidates=sql.Literal(neighbours + 10),
            limit=limit,
            neighbours=sql.Literal(neighbours),
        )


def itself(layer: Vector, other: Vector) -> sql.Composable | None:
    """Return a condition to skip a feature itself, if both layers are the same."""
    return sql.SQL("o.fid = a.fid") if layer.table == other.table else None


def extent_polygon(
    ws: Workspace, layer: Vector, extent: Sequence[float]
) -> sql.Composable:
    """Return a rectangle on the map as a polygon in the system of a layer.

    The rectangle is limited to the area of the layer, because coordinates far
    away from it may not exist in the layer's system. Its sides get points in
    between, because they are curves there.

    Raises:
        ToolError: If there are no features in the rectangle.
    """
    row = fetch(
        ws,
        sql.SQL(
            "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM"
            " (SELECT ST_Extent(ST_Transform(a.geom, 3857)) AS e FROM {} AS a) AS s"
        ).format(ws.relation(layer)),
    )[0]
    if row[0] is None:
        raise ToolError(f"{label(layer, 'The input')} has no features")
    margin = max(row[2] - row[0], row[3] - row[1]) / 100 + 1
    left, bottom = max(extent[0], row[0] - margin), max(extent[1], row[1] - margin)
    right, top = min(extent[2], row[2] + margin), min(extent[3], row[3] + margin)
    if left >= right or bottom >= top:
        raise ToolError("There are no features in the rectangle")
    box = sql.SQL("ST_MakeEnvelope({}, {}, {}, {}, 3857)").format(
        *(sql.Literal(float(v)) for v in (left, bottom, right, top))
    )
    if layer.srid == WEB_SRID:
        return box
    return sql.SQL("ST_Transform(ST_Segmentize({}, {}), {})").format(
        box,
        sql.Literal(max(right - left, top - bottom) / 100),
        sql.Literal(layer.srid),
    )


# --- columns of several layers


def common_type(types: Sequence[str]) -> str:
    """Return the column type that holds the values of all these types."""
    if len(set(types)) == 1:
        return types[0]
    columns = [Column("", t) for t in types]
    base = {t.split("(")[0] for t in types}
    if all(c.is_number for c in columns):
        if base <= {"smallint", "integer", "bigint"}:
            return "bigint"
        if base & {"real", "double precision"}:
            return "double precision"
        return "numeric"
    if base <= {"date", "timestamp without time zone"}:
        return "timestamp without time zone"
    return "text"


def type_sql(name: str) -> sql.SQL:
    """Return a type name that was read from the database as SQL."""
    return sql.SQL(name.replace("%", "%%"))  # type: ignore[arg-type]


def merged_types(ws: Workspace, layers: Sequence[Vector]) -> dict[str, str]:
    """Return the fields of several layers together, with a type for all values."""
    types: dict[str, list[str]] = {}
    for layer in layers:
        for column in ws.columns(layer):
            types.setdefault(column.name, []).append(column.type)
    return {name: common_type(found) for name, found in types.items()}


def values_as(
    ws: Workspace, data: Vector, alias: LiteralString, types: Mapping[str, str]
) -> dict[str, sql.Composable]:
    """Return the values for a set of fields; NULL for those the layer lacks."""
    own = {c.name for c in ws.columns(data)}
    return {
        name: sql.SQL("({})::{}").format(
            identifier(alias, name) if name in own else sql.SQL("NULL"),
            type_sql(type_),
        )
        for name, type_ in types.items()
    }
