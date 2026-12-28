"""Geometry editing: read, save and offset features of vector layers.

Map tiles are clipped and simplified, so the editor reads the stored
geometries from here. Every feature comes with a hash of its geometry; a save
sends the hash back, and a feature that somebody else changed in the meantime
is reported instead of overwritten.

The client works in EPSG:3857, the coordinate system of the map; geometries are
transformed when they are read and when they are saved.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Literal, LiteralString

from mapviewer.postgis import WEB_SRID, create_web_index, web_geometry
from psycopg import Connection, sql
from psycopg import errors as pg_errors
from psycopg_pool import ConnectionPool

from app.db.database import LayerRepository
from app.db.models import BBox, LayerMetadata
from app.services.expressions import identifier
from app.services.ingest_vector import (
    GEOMETRY_TYPES,
    SCHEMA,
    drop_table,
    table_extent,
    table_name_for,
)
from app.services.layer_tables import (
    GEOMETRY_FIELD,
    AttributeTableError,
    ConflictError,
    FieldType,
    LayerDataNotFoundError,
    add_column,
    bump_version,
    change,
    check_name,
    check_value,
    errors,
    message,
    read_fields,
)

logger = logging.getLogger(__name__)

MAX_VERTICES = 200_000
"""Vertices in one answer; more would make the browser unusable."""

CREATED_SOURCE = "Created in Map Viewer"
"""``source`` of layers that do not come from a file."""

NewLayerType = Literal["Point", "LineString", "Polygon"]
"""Geometry types offered for new layers; stored as multi-geometries."""

JoinStyle = Literal["round", "mitre", "bevel"]
"""Corner styles of an offset."""

Geometry = Mapping[str, Any]
"""A GeoJSON geometry with EPSG:3857 coordinates."""

_SINGLE = ("POINT", "LINESTRING", "POLYGON")
_EDITABLE = (*_SINGLE, *(f"MULTI{name}" for name in _SINGLE))
_HASH: LiteralString = "md5(ST_AsEWKB(geom))"
_MAX_NAMED = 10


class FeatureError(AttributeTableError):
    """Some features cannot be saved.

    Attributes:
        ids: The features: ids of stored ones, negative ids of new ones.
    """

    def __init__(self, text: str, ids: Sequence[int]) -> None:
        """Create the error with a message for the user."""
        super().__init__(text)
        self.ids = list(ids)


class FeaturesChangedError(FeatureError, ConflictError):
    """Features were changed or deleted since they were loaded."""


class InvalidGeometryError(FeatureError):
    """Geometries are not valid, for example a polygon that crosses itself."""


@dataclasses.dataclass(slots=True, frozen=True)
class StoredFeature:
    """A feature as the database has it.

    Attributes:
        fid: Feature id.
        geometry: GeoJSON geometry, as text.
        hash: Hash of the stored geometry.
    """

    fid: int
    geometry: str
    hash: str


@dataclasses.dataclass(slots=True, frozen=True)
class NewFeature:
    """A feature to add.

    Attributes:
        id: Negative id the client uses until the feature is saved.
        geometry: GeoJSON geometry.
        values: Attribute values as text, by field name.
        copy_from: Existing feature to copy the other attributes from.
    """

    id: int
    geometry: Geometry
    values: Mapping[str, str | None]
    copy_from: int | None = None


@dataclasses.dataclass(slots=True, frozen=True)
class SavedFeature:
    """A feature that was written.

    Attributes:
        id: Id in the request: negative for new features.
        fid: Feature id in the table.
        hash: Hash of the stored geometry.
    """

    id: int
    fid: int
    hash: str


@dataclasses.dataclass(slots=True, frozen=True)
class _Column:
    """Type of the geometry column."""

    type: str
    has_z: bool
    srid: int

    @property
    def is_multi(self) -> bool:
        # Ingestion promotes everything to multi, also in mixed columns.
        return self.type not in _SINGLE

    def accepts(self, geometry_type: str) -> bool:
        """Whether a geometry fits, apart from being single or multi."""
        if self.type == "GEOMETRY":
            return True
        return geometry_type.removeprefix("MULTI") == self.type.removeprefix("MULTI")


def _column(conn: Connection, table: str) -> _Column:
    """Read the geometry column, or raise if GeoJSON cannot represent it."""
    row = conn.execute(
        "SELECT type, coord_dimension, srid FROM geometry_columns"
        " WHERE f_table_schema = %s AND f_table_name = %s"
        " AND f_geometry_column = %s",
        (SCHEMA, table, GEOMETRY_FIELD),
    ).fetchone()
    if row is None:
        raise LayerDataNotFoundError("Layer data not found")
    type_, dimension = str(row[0]).upper(), int(row[1])
    if dimension > 3 or type_.endswith("M"):
        raise AttributeTableError("Geometries of layers with M values cannot be edited")
    if type_ != "GEOMETRY" and type_ not in _EDITABLE:
        name = GEOMETRY_TYPES.get(type_, type_)
        raise AttributeTableError(f"Geometries of type {name} cannot be edited")
    return _Column(type_, dimension == 3, int(row[2]))


def query_features(
    pool: ConnectionPool,
    table: str,
    *,
    limit: int,
    bbox: BBox | None = None,
    fids: Sequence[int] = (),
) -> list[StoredFeature] | None:
    """Read full geometries, by extent or by id.

    Features without a geometry are left out, and so are the ones GeoJSON
    cannot represent (curves, collections).

    Args:
        pool: Database connection pool.
        table: Table name of the layer.
        limit: Maximum number of features.
        bbox: Extent in EPSG:3857.
        fids: Feature ids, used without ``bbox``.

    Returns:
        The features ordered by id, or ``None`` if there are more than
        ``limit``, or their geometries are too large.
    """
    with errors(), pool.connection() as conn:
        column = _column(conn, table)
        where: sql.Composable
        params: dict[str, Any]
        if bbox is None:
            where, params = sql.SQL("fid = ANY(%(fids)s)"), {"fids": list(fids)}
        else:
            where = sql.SQL(
                "{} && ST_MakeEnvelope(%(x0)s, %(y0)s, %(x1)s, %(y1)s, 3857)"
            ).format(web_geometry(column.srid))
            params = dict(zip(("x0", "y0", "x1", "y1"), bbox, strict=True))
        sizes = conn.execute(
            sql.SQL(
                "SELECT fid, ST_NPoints(geom) FROM {} WHERE {}"
                " AND GeometryType(geom) = ANY(%(types)s) LIMIT %(limit)s"
            ).format(identifier(SCHEMA, table), where),
            {**params, "types": list(_EDITABLE), "limit": limit + 1},
        ).fetchall()
        if len(sizes) > limit or sum(size for _, size in sizes) > MAX_VERTICES:
            return None
        rows = conn.execute(
            sql.SQL(
                "SELECT fid, ST_AsGeoJSON(ST_Transform(geom, 3857), 15, 0), {} FROM {}"
                " WHERE fid = ANY(%s) ORDER BY fid"
            ).format(sql.SQL(_HASH), identifier(SCHEMA, table)),
            ([fid for fid, _ in sizes],),
        ).fetchall()
    return [StoredFeature(*row) for row in rows]


def _name_features(ids: Sequence[int]) -> str:
    """Name features in a message: ``feature 3`` or ``features 3, 7``."""
    new = sum(1 for i in ids if i < 0)
    old = [str(i) for i in ids if i >= 0]
    names = ", ".join(old[:_MAX_NAMED]) + (", ..." if len(old) > _MAX_NAMED else "")
    parts = []
    if old:
        parts.append(f"feature{'s' if len(old) > 1 else ''} {names}")
    if new:
        parts.append(f"{new} new feature{'s' if new > 1 else ''}")
    return " and ".join(parts)


def _prepare(
    conn: Connection,
    column: _Column,
    geometries: Mapping[int, Geometry],
    *,
    allow_invalid: bool,
) -> dict[int, str]:
    """Check geometries and convert them to what the column stores.

    Returns:
        EWKB in hexadecimal, by id.
    """
    if not geometries:
        return {}
    force = sql.SQL("ST_Force3DZ" if column.has_z else "ST_Force2D")
    multi = sql.SQL("ST_Multi" if column.is_multi else "")
    try:
        rows = conn.execute(
            sql.SQL(
                """
                SELECT id, GeometryType(g), ST_IsEmpty(g), ST_IsValid(g),
                       CASE WHEN ST_IsValid(g) THEN '' ELSE ST_IsValidReason(g) END,
                       encode(ST_AsEWKB(g), 'hex')
                FROM (
                    SELECT id, {}({}(ST_Transform(
                        ST_SetSRID(ST_GeomFromGeoJSON(j), %s), %s))) AS g
                    FROM unnest(%s::bigint[], %s::text[]) AS i(id, j)
                    OFFSET 0
                ) AS s
                """
            ).format(multi, force),
            (
                WEB_SRID,
                column.srid,
                list(geometries),
                [json.dumps(g) for g in geometries.values()],
            ),
        ).fetchall()
    except pg_errors.InternalError_ as exc:
        raise AttributeTableError(message(exc)) from None
    wrong = [id_ for id_, type_, *_ in rows if not column.accepts(type_)]
    if wrong:
        raise FeatureError(
            f"The layer only holds {GEOMETRY_TYPES[column.type]} geometries", wrong
        )
    empty = [id_ for id_, _, is_empty, *_ in rows if is_empty]
    if empty:
        raise FeatureError(
            f"The geometry is empty: {_name_features(empty)}",
            empty,
        )
    invalid = {id_: reason for id_, _, _, valid, reason, _ in rows if not valid}
    if invalid and not allow_invalid:
        ids = list(invalid)
        raise InvalidGeometryError(
            f"Invalid geometry in {_name_features(ids)}: {invalid[ids[0]]}", ids
        )
    return {row[0]: row[5] for row in rows}


def _missing(
    conn: Connection, table: str, hashes: Mapping[int, str], *, overwrite: bool
) -> set[int]:
    """Lock features and check that they are as the client loaded them.

    Returns:
        Features that no longer exist; empty unless ``overwrite`` is set.
    """
    if not hashes:
        return set()
    current = dict(
        conn.execute(
            sql.SQL("SELECT fid, {} FROM {} WHERE fid = ANY(%s) FOR UPDATE").format(
                sql.SQL(_HASH), identifier(SCHEMA, table)
            ),
            (list(hashes),),
        ).fetchall()
    )
    changed = [fid for fid, hash_ in hashes.items() if current.get(fid) != hash_]
    if changed and not overwrite:
        raise FeaturesChangedError(
            f"Changed or deleted by someone else: {_name_features(changed)}", changed
        )
    return hashes.keys() - current.keys()


def _insert(
    conn: Connection,
    table: str,
    feature: NewFeature,
    geometry: str,
    fields: Sequence[str],
    *,
    overwrite: bool,
) -> SavedFeature:
    """Add one feature; its values are already checked."""
    target = identifier(SCHEMA, table)
    values = feature.values
    returning = sql.SQL(" RETURNING fid, ") + sql.SQL(_HASH)
    if feature.copy_from is not None:
        names = [identifier(f) for f in fields]
        row = conn.execute(
            sql.SQL("INSERT INTO {} ({}) SELECT {} FROM {} WHERE fid = %s").format(
                target,
                sql.SQL(", ").join([sql.Identifier(GEOMETRY_FIELD), *names]),
                sql.SQL(", ").join([sql.SQL("%s::geometry"), *names]),
                target,
            )
            + returning,
            (geometry, feature.copy_from),
        ).fetchone()
        if row is not None:
            if values:
                conn.execute(
                    sql.SQL("UPDATE {} SET {} WHERE fid = %s").format(
                        target,
                        sql.SQL(", ").join(
                            sql.SQL("{} = %s").format(identifier(name))
                            for name in values
                        ),
                    ),
                    (*values.values(), row[0]),
                )
            return SavedFeature(feature.id, *row)
        if not overwrite:
            raise FeaturesChangedError(
                f"Deleted by someone else: {_name_features([feature.copy_from])}",
                [feature.copy_from],
            )
    row = conn.execute(
        sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            target,
            sql.SQL(", ").join(
                [sql.Identifier(GEOMETRY_FIELD), *(identifier(n) for n in values)]
            ),
            sql.SQL(", ").join(
                [sql.SQL("%s::geometry"), *(sql.SQL("%s") for _ in values)]
            ),
        )
        + returning,
        (geometry, *values.values()),
    ).fetchone()
    if row is None:  # pragma: no cover - an INSERT ... VALUES always returns
        raise AttributeTableError("The feature was not saved")
    return SavedFeature(feature.id, *row)


def save_features(
    pool: ConnectionPool,
    layer_id: str,
    table: str,
    *,
    added: Sequence[NewFeature] = (),
    updated: Mapping[int, tuple[Geometry, str]] | None = None,
    deleted: Mapping[int, str] | None = None,
    overwrite: bool = False,
    allow_invalid: bool = False,
) -> tuple[int, BBox | None, list[SavedFeature]]:
    """Write an edit session in one transaction: all of it, or nothing.

    Args:
        pool: Database connection pool.
        layer_id: Id of the layer.
        table: Table name of the layer.
        added: New features.
        updated: New geometry and loaded hash of changed features, by id.
        deleted: Loaded hash of the features to delete, by id.
        overwrite: Save over changes that others made in the meantime.
            Features they deleted are created again, without attributes.
        allow_invalid: Accept geometries that are not valid.

    Returns:
        The new data version and extent of the layer, and the features added
        or updated.

    Raises:
        FeaturesChangedError: If features changed since they were loaded.
        InvalidGeometryError: If geometries are not valid.
        AttributeTableError: If the change is not possible.
    """
    updated, deleted = updated or {}, deleted or {}
    with change(pool) as conn:
        version = bump_version(conn, layer_id)
        column = _column(conn, table)
        kinds = {f.name: f.kind for f in read_fields(conn, table)}
        checked = [
            dataclasses.replace(
                feature,
                values={
                    name: check_value(name, kinds.get(name), value)
                    for name, value in feature.values.items()
                },
            )
            for feature in added
        ]
        geometries = _prepare(
            conn,
            column,
            {f.id: f.geometry for f in added}
            | {fid: geometry for fid, (geometry, _) in updated.items()},
            allow_invalid=allow_invalid,
        )
        hashes = {fid: hash_ for fid, (_, hash_) in updated.items()} | dict(deleted)
        missing = _missing(conn, table, hashes, overwrite=overwrite)

        # Added first: split parts copy attributes of a feature that this same
        # save may delete.
        saved = [
            _insert(conn, table, f, geometries[f.id], list(kinds), overwrite=overwrite)
            for f in checked
        ]
        target = identifier(SCHEMA, table)
        for statement, fids in (
            (
                "UPDATE {} AS t SET geom = v.g::geometry"
                " FROM unnest(%s::bigint[], %s::text[]) AS v(id, g)"
                " WHERE t.fid = v.id RETURNING t.fid, md5(ST_AsEWKB(t.geom))",
                updated.keys() - missing,
            ),
            (
                "INSERT INTO {} (fid, geom) SELECT id, g::geometry"
                " FROM unnest(%s::bigint[], %s::text[]) AS v(id, g)"
                " RETURNING fid, md5(ST_AsEWKB(geom))",
                updated.keys() & missing,
            ),
        ):
            if fids:
                rows = conn.execute(
                    sql.SQL(statement).format(target),
                    (list(fids), [geometries[fid] for fid in fids]),
                ).fetchall()
                saved += [SavedFeature(fid, fid, hash_) for fid, hash_ in rows]
        if deleted:
            conn.execute(
                sql.SQL("DELETE FROM {} WHERE fid = ANY(%s)").format(target),
                (list(deleted),),
            )
        bbox = table_extent(conn, table)
        conn.execute(
            "UPDATE layers SET bbox_minx = %s, bbox_miny = %s,"
            " bbox_maxx = %s, bbox_maxy = %s"
            " WHERE id = %s",
            (*(bbox or (None,) * 4), layer_id),
        )
    logger.info(
        "Saved edits of layer %s: %d added, %d updated, %d deleted",
        layer_id,
        len(added),
        len(updated),
        len(deleted),
    )
    return version, bbox, saved


def create_layer(
    pool: ConnectionPool,
    repo: LayerRepository,
    *,
    name: str,
    geometry_type: NewLayerType,
    fields: Sequence[tuple[str, FieldType]] = (),
    srid: int = WEB_SRID,
) -> LayerMetadata:
    """Create a vector layer without features.

    Args:
        pool: Database connection pool.
        repo: Repository the layer is added to.
        name: Display name.
        geometry_type: Geometry type; stored as the matching multi type.
        fields: Names and types of the attribute fields.
        srid: Coordinate system the geometries are stored in.

    Returns:
        The new layer. It has no extent until features are saved.

    Raises:
        AttributeTableError: If a field name cannot be used, or the coordinate
            system is not known.
    """
    layer_id = uuid.uuid4().hex
    table = table_name_for(layer_id)
    layer = LayerMetadata(
        id=layer_id,
        name=name,
        source=CREATED_SOURCE,
        provider="postgis",
        table_name=table,
        geom_type=f"Multi{geometry_type}",
        srid=srid,
    )
    target = identifier(SCHEMA, table)
    with change(pool) as conn:
        known = conn.execute(
            "SELECT 1 FROM spatial_ref_sys WHERE srid = %s", (srid,)
        ).fetchone()
        if known is None:
            raise AttributeTableError(f"Unknown coordinate system EPSG:{srid}")
        conn.execute(
            sql.SQL(
                "CREATE TABLE {} (fid serial PRIMARY KEY, geom geometry({}, {}))"
            ).format(target, sql.SQL(f"Multi{geometry_type}"), sql.Literal(srid))
        )
        conn.execute(sql.SQL("CREATE INDEX ON {} USING gist (geom)").format(target))
        create_web_index(conn, SCHEMA, table, srid)
        for field, type_ in fields:
            check_name(field, read_fields(conn, table))
            add_column(conn, table, field, type_)
    try:
        repo.add(layer)
    except Exception:
        drop_table(pool, table)
        raise
    logger.info("Created layer %s", layer_id)
    return layer


def offset(
    pool: ConnectionPool, geometry: Geometry, distance: float, join: JoinStyle
) -> dict[str, Any]:
    """Offset lines to one side, or grow and shrink polygons.

    Args:
        pool: Database connection pool.
        geometry: GeoJSON line or polygon.
        distance: Distance in EPSG:3857 units. Lines move to the left when it
            is positive; polygons grow.
        join: How corners are drawn.

    Returns:
        The new GeoJSON geometry.

    Raises:
        AttributeTableError: If nothing is left, or the geometry is a point.
    """
    kind = str(geometry["type"]).removeprefix("Multi")
    if kind == "Point":
        raise AttributeTableError("Points cannot be offset")
    function = sql.SQL("ST_OffsetCurve" if kind == "LineString" else "ST_Buffer")
    with errors(), pool.connection() as conn:
        try:
            row = conn.execute(
                sql.SQL(
                    "SELECT ST_IsEmpty(g), ST_AsGeoJSON(g, 15, 0)::json FROM (SELECT"
                    " {}(ST_SetSRID(ST_GeomFromGeoJSON(%s), %s),"
                    " %s::float8, %s::text) AS g) AS s"
                ).format(function),
                (json.dumps(geometry), WEB_SRID, distance, f"quad_segs=8 join={join}"),
            ).fetchone()
        except pg_errors.InternalError_ as exc:
            raise AttributeTableError(message(exc)) from None
    if row is None or row[0] is not False:
        raise AttributeTableError("Nothing is left at this distance")
    return row[1]
