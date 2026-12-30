"""Vector extraction: new layers from parts of layers, and layers combined."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _relations as r
from mapviewer.library import selection as s
from mapviewer.postgis import Workspace, web_geometry
from mapviewer.tools import Param, Port, tools

MAX_LAYERS = 200
"""Most layers that a tool creates in one run."""

LAYER = Port("layer", "vector", help="Layer to take features from")
_WHOLE = ("smallint", "integer", "bigint")


def _extract(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    where: sql.Composable,
    params: Mapping[str, Any] | None = None,
    *,
    name: str = "",
) -> Vector:
    """Copy the rows ``t`` for which a condition is true, with their ids."""
    attributes, _ = ws.attributes(layer, "t")
    result = ws.create_vector(
        sql.SQL("SELECT t.fid, t.geom {} FROM {} AS t WHERE {}").format(
            attributes, ws.relation(layer), where
        ),
        params,
        srid=layer.srid,
        name=name or f"{layer.name} extract",
        context=context,
    )
    context.log(f"{r.count(ws, result)} features")
    return result


# --- extract features


@tools.tool(
    "extract_by_attribute",
    "Extract by attribute",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=s.ATTRIBUTE,
)
def extract_by_attribute(
    context: RunContext,
    layer: Vector,
    field: str,
    operator: str,
    value: str,
    match_case: bool,
) -> Vector:
    """Create a layer from the features with a certain value in a field.

    Features without a value are only found with "is empty". For several
    conditions at once, use "Extract by expression".
    """
    ws = Workspace.of(context)
    found = s.attribute_condition(ws, layer, field, operator, value, match_case)
    return _extract(ws, context, layer, found.sql, found.params)


@tools.tool(
    "extract_by_expression",
    "Extract by expression",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[s.EXPRESSION],
)
def extract_by_expression(
    context: RunContext, layer: Vector, expression: str
) -> Vector:
    """Create a layer from the features for which an expression is true.

    The language is that of the attribute table: field names in double quotes,
    text in single quotes, AND, OR, NOT, LIKE, IN, and functions. $area and
    $length are in metres, $id is the feature id.
    """
    ws = Workspace.of(context)
    found = ws.condition(layer, expression)
    return _extract(ws, context, layer, found.sql, found.params)


@tools.tool(
    "extract_by_location",
    "Extract by location",
    inputs=[LAYER, s.OTHER],
    outputs=[r.RESULT],
    params=[r.relation_param("disjoint")],
)
def extract_by_location(
    context: RunContext, layer: Vector, other: Vector, relation: str
) -> Vector:
    """Create a layer from features by how they lie to those of another layer.

    A feature is copied if it has the relation with at least one feature of the
    other layer; "disjoint" copies those that touch none of them. The features
    are not cut; use "Clip" for that.
    """
    ws = Workspace.of(context)
    ids = s.related_ids(ws, context, layer, other, relation)
    return _extract(ws, context, layer, s.among(ids))


@tools.tool(
    "extract_within_distance",
    "Extract within distance",
    inputs=[LAYER, s.OTHER],
    outputs=[r.RESULT],
    params=[s.DISTANCE],
)
def extract_within_distance(
    context: RunContext, layer: Vector, other: Vector, distance: float
) -> Vector:
    """Create a layer from the features that are near those of another layer.

    The distance counts between the closest points of both features.
    """
    ws = Workspace.of(context)
    ids = s.nearby_ids(ws, context, layer, other, distance)
    return _extract(ws, context, layer, s.among(ids))


@tools.tool(
    "extract_by_extent",
    "Extract by extent",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[
        Param("extent", "extent", help="Rectangle on the map (EPSG:3857)"),
        Param(
            "completely_inside",
            "boolean",
            False,
            help="Leave out features that are only partly in the rectangle",
        ),
    ],
)
def extract_by_extent(
    context: RunContext,
    layer: Vector,
    extent: tuple[float, float, float, float],
    completely_inside: bool,
) -> Vector:
    """Create a layer from the features in a rectangle on the map.

    The features are not cut at the rectangle; use "Clip by extent" for that.
    """
    ws = Workspace.of(context)
    box = sql.SQL("ST_MakeEnvelope({}, {}, {}, {}, 3857)").format(
        *map(sql.Literal, extent)
    )
    where = sql.SQL(
        "ST_CoveredBy({}, {})" if completely_inside else "ST_Intersects({}, {})"
    ).format(web_geometry(layer.srid), box)
    return _extract(ws, context, layer, where)


@tools.tool(
    "extract_selected_features",
    "Extract selected features",
    inputs=[Port("layer", "vector", help="Layer with selected features")],
    outputs=[r.RESULT],
)
def extract_selected_features(context: RunContext, layer: Vector) -> Vector:
    """Create a layer from the selected features."""
    if not layer.fids:
        raise ToolError("Select features first")
    ws = Workspace.of(context)
    return _extract(ws, context, layer, sql.SQL("true"), name=f"{layer.name} selection")


@tools.tool(
    "extract_by_geometry_type",
    "Extract by geometry type",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[
        Param(
            "geometry_type",
            "choice",
            choices=("points", "lines", "polygons"),
            help="Kind of features to extract",
        )
    ],
)
def extract_by_geometry_type(
    context: RunContext, layer: Vector, geometry_type: str
) -> Vector:
    """Create a layer from only the points, lines or polygons of a mixed layer.

    From geometry collections, the parts of that type are taken.
    """
    ws = Workspace.of(context)
    attributes, _ = ws.attributes(layer, "a")
    kind = ("points", "lines", "polygons").index(geometry_type) + 1
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, g.geom {} FROM {} AS a CROSS JOIN LATERAL"
            " (SELECT ST_CollectionExtract(a.geom, {}) AS geom OFFSET 0) AS g"
            " WHERE NOT ST_IsEmpty(g.geom)"
        ).format(attributes, ws.relation(layer), sql.Literal(kind)),
        srid=layer.srid,
        name=f"{layer.name} {geometry_type}",
        context=context,
    )


@tools.tool(
    "random_extract",
    "Random extract",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[*s.SAMPLE, s.SEED],
)
def random_extract(
    context: RunContext, layer: Vector, method: str, amount: float, seed: int | None
) -> Vector:
    """Create a layer from a random number or share of the features.

    The log has the seed; use it again to get the same result.
    """
    ws = Workspace.of(context)
    ids = s.random_ids(ws, context, layer, method, amount, seed)
    return _extract(ws, context, layer, s.among(ids), name=f"{layer.name} sample")


@tools.tool(
    "random_extract_within_groups",
    "Random extract within groups",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[
        Param("group_field", "field", help="One sample for each value"),
        *s.SAMPLE,
        s.SEED,
    ],
)
def random_extract_within_groups(
    context: RunContext,
    layer: Vector,
    group_field: str,
    method: str,
    amount: float,
    seed: int | None,
) -> Vector:
    """Create a layer from a random number or share of each group.

    Groups with fewer features are copied completely. Percentages are rounded
    for each group, so small groups can end up without a feature.
    """
    ws = Workspace.of(context)
    ids = s.random_ids(ws, context, layer, method, amount, seed, group_field)
    return _extract(ws, context, layer, s.among(ids), name=f"{layer.name} sample")


def _sort_order(ws: Workspace, layer: Vector, field: str, down: bool) -> sql.Composable:
    """Return ``ORDER BY`` terms; empty values last, equal ones by id."""
    direction = sql.SQL("DESC" if down else "ASC")
    value = r.comparable(ws.column(layer, field), identifier("t", field))
    return sql.SQL("{} {} NULLS LAST, t.fid").format(value, direction)


@tools.tool(
    "extract_first_or_last_per_group",
    "Extract first or last per group",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[
        Param("group_field", "field", help="One feature for each value"),
        Param("order_field", "field", None, help="Sort by it; by the id if empty"),
        Param(
            "keep",
            "choice",
            "first",
            choices=("first", "last"),
            help="Which feature of each group to keep",
        ),
    ],
)
def extract_first_or_last_per_group(
    context: RunContext,
    layer: Vector,
    group_field: str,
    order_field: str | None,
    keep: str,
) -> Vector:
    """Create a layer with one feature per group: the lowest or highest one.

    Features without a value in the order field are only used if the group has
    no other. With equal values the lower id is used.
    """
    ws = Workspace.of(context)
    group = r.comparable(ws.column(layer, group_field), identifier("t", group_field))
    last = keep == "last"
    ids = sql.SQL(
        "SELECT DISTINCT ON ({group}) t.fid FROM {layer} AS t ORDER BY {group}, {order}"
    ).format(
        group=group,
        layer=ws.relation(layer),
        order=_sort_order(ws, layer, order_field, last)
        if order_field
        else sql.SQL("t.fid DESC" if last else "t.fid"),
    )
    return _extract(ws, context, layer, s.among(ids), name=f"{layer.name} {keep}")


@tools.tool(
    "split_layer_by_field",
    "Split layer by field",
    inputs=[LAYER],
    outputs=[Port("result", "vector", many=True)],
    params=[Param("field", "field", help="One layer for each of its values")],
)
def split_layer_by_field(
    context: RunContext, layer: Vector, field: str
) -> list[Vector]:
    """Create one layer for each value of a field.

    Features without a value get a layer of their own. At most 200 layers are
    possible.
    """
    ws = Workspace.of(context)
    ws.column(layer, field)
    value = sql.SQL("{}::text").format(identifier("t", field))
    rows = r.fetch(
        ws,
        sql.SQL("SELECT DISTINCT {} FROM {} AS t ORDER BY 1 LIMIT {}").format(
            value, ws.relation(layer), sql.Literal(MAX_LAYERS + 1)
        ),
    )
    if len(rows) > MAX_LAYERS:
        raise ToolError(
            f'"{field}" has more than {MAX_LAYERS} different values; that would be'
            " too many layers"
        )
    results = []
    for i, (found,) in enumerate(rows, 1):
        title = "without value" if found is None else found.strip() or "blank"
        results.append(
            _extract(
                ws,
                context,
                layer,
                sql.SQL("{} IS NOT DISTINCT FROM %(value)s::text").format(value),
                {"value": found},
                name=f"{layer.name} {title}",
            )
        )
        context.progress(i / len(rows))
    return results


@tools.tool(
    "delete_selected_features",
    "Delete selected features",
    inputs=[Port("layer", "vector", help="Layer with selected features")],
    outputs=[r.RESULT],
)
def delete_selected_features(context: RunContext, layer: Vector) -> Vector:
    """Remove the selected features from the layer. This cannot be undone."""
    if not layer.fids:
        raise ToolError("Select features first")
    ws = Workspace.of(context)
    whole, others = s.inverted(layer)
    result = _extract(ws, context, whole, others, name=layer.name)
    context.log(f"{r.count(ws, layer)} features removed")
    return result


@tools.tool(
    "truncate_layer",
    "Truncate layer",
    inputs=[Port("layer", "vector", help="Layer to empty")],
    outputs=[r.RESULT],
)
def truncate_layer(context: RunContext, layer: Vector) -> Vector:
    """Remove all features from a layer and keep its fields.

    This cannot be undone.
    """
    ws = Workspace.of(context)
    return _extract(ws, context, layer, sql.SQL("false"), name=layer.name)


# --- combine and compare


def _same_type(layers: Sequence[Vector]) -> None:
    """Raise if layers have different types of geometry."""
    kinds = {r.dimension(layer) for layer in layers} - {None}
    if len(kinds) > 1:
        raise ToolError(
            "The layers have different types of geometry; choose only points,"
            " only lines or only polygons"
        )


def _placed(data: Vector, alias: str, srid: int) -> sql.Composable:
    """Return the geometry in another coordinate system."""
    shape = sql.Identifier(alias, "geom")
    if data.srid == srid:
        return shape
    return sql.SQL("ST_Transform({}, {})").format(shape, sql.Literal(srid))


@tools.tool(
    "merge_vector_layers",
    "Merge vector layers",
    inputs=[Port("layers", "vector", many=True, help="Layers of the same type")],
    outputs=[r.RESULT],
    params=[
        Param(
            "add_source",
            "boolean",
            True,
            help='Add a field "layer" with the name of the original layer',
        )
    ],
)
def merge_vector_layers(
    context: RunContext, layers: list[Vector], add_source: bool
) -> Vector:
    """Put the features of several layers of the same type into one layer.

    Fields with the same name are combined; if their types differ, they become a
    type that holds all values. The result has the coordinate system of the
    first layer. Features are copied as they are: use "Dissolve" to merge
    shapes.
    """
    ws = Workspace.of(context)
    _same_type(layers)
    srid = layers[0].srid
    types = r.merged_types(ws, layers)
    names = r.new_names(["layer"], list(types)) if add_source else []
    params: dict[str, Any] = {}
    parts: list[sql.Composable] = []
    for i, layer in enumerate(layers):
        source: sql.Composable = sql.SQL("")
        if names:
            params[f"source{i}"] = r.label(layer, f"layer {i + 1}")
            source = sql.SQL(", {}::text AS {}").format(
                sql.Placeholder(f"source{i}"), identifier(names[0])
            )
        parts.append(
            sql.SQL("SELECT {} AS geom {} {} FROM {} AS a").format(
                _placed(layer, "a", srid),
                r.new_columns(r.values_as(ws, layer, "a", types), []),
                source,
                ws.relation(layer),
            )
        )
    result = ws.create_vector(
        sql.SQL(" UNION ALL ").join(parts),
        params,
        srid=srid,
        name=f"{layers[0].name} merged",
        context=context,
    )
    context.log(f"{r.count(ws, result)} features from {len(layers)} layers")
    return result


@tools.tool(
    "append_to_layer",
    "Append to layer",
    inputs=[
        Port("layer", "vector", help="Layer that gets the features"),
        Port("features", "vector", help="Features to add"),
    ],
    outputs=[r.RESULT],
)
def append_to_layer(context: RunContext, layer: Vector, features: Vector) -> Vector:
    """Add the features of another layer to a layer.

    The layer keeps its fields: values are taken from fields with the same name
    and converted to their type, and other fields are not added. The tool stops
    if a value cannot be converted.
    """
    ws = Workspace.of(context)
    _same_type([layer, features])
    types = {c.name: c.type for c in ws.columns(layer)}
    added = {c.name: c for c in ws.columns(features)}
    if unknown := added.keys() - types.keys():
        context.log(
            f"Fields that the layer does not have: {', '.join(sorted(unknown))}",
            "warning",
        )
    for name, type_ in types.items():
        column = added.get(name)
        if type_ in _WHOLE and column and column.type not in _WHOLE:
            context.log(f'Values of "{name}" are converted to whole numbers', "warning")
    result = ws.create_vector(
        sql.SQL(
            "SELECT a.fid::bigint AS fid, a.geom {} FROM {} AS a UNION ALL"
            " SELECT (SELECT coalesce(max(m.fid), 0) FROM {} AS m)"
            " + row_number() OVER (ORDER BY o.fid), {} {} FROM {} AS o"
        ).format(
            r.new_columns(r.values_as(ws, layer, "a", types), []),
            ws.relation(layer),
            ws.relation(layer),
            _placed(features, "o", layer.srid),
            r.new_columns(r.values_as(ws, features, "o", types), []),
            ws.relation(features),
        ),
        srid=layer.srid,
        name=layer.name,
        context=context,
    )
    context.log(f"{r.count(ws, features)} features added")
    return result


def _check_keys(ws: Workspace, data: Vector, field: str, what: str) -> None:
    """Raise if a key field has empty or repeated values."""
    ws.column(data, field)
    empty, repeated = r.fetch(
        ws,
        sql.SQL(
            "SELECT count(*) - count({k}), count({k}) - count(DISTINCT {k}::text)"
            " FROM {t} AS t"
        ).format(k=identifier("t", field), t=ws.relation(data)),
    )[0]
    if empty or repeated:
        problem = "empty values" if empty else "values that occur more than once"
        raise ToolError(f'"{field}" in {r.label(data, what)} has {problem}')


def _keys_match(
    ws: Workspace, layer: Vector, other: Vector, field: str, key: str
) -> sql.Composable:
    """Return the condition that two features have the same key."""
    first, second = ws.column(layer, field), ws.column(other, key)
    cast = sql.SQL("::numeric" if first.is_number and second.is_number else "::text")
    return sql.SQL("{}{c} = {}{c}").format(
        identifier("a", field), identifier("o", key), c=cast
    )


def _moved(layer: Vector, other: Vector) -> sql.Composable:
    """Return the condition that features ``a`` and ``o`` differ in shape.

    The order of the vertices does not matter. Coordinates that were converted
    from another system are never exactly equal, so these layers are compared
    on the map with a tolerance of a millimetre.
    """
    if layer.srid == other.srid:
        same = sql.SQL("ST_Equals(ST_MakeValid(a.geom), ST_MakeValid(o.geom))")
    else:
        same = sql.SQL(
            "ST_HausdorffDistance(ST_Transform(a.geom, 3857),"
            " ST_Transform(o.geom, 3857), 0.25) < 0.001"
        )
    return sql.SQL(
        "(CASE WHEN a.geom IS NULL OR o.geom IS NULL"
        " THEN (a.geom IS NULL) <> (o.geom IS NULL) ELSE NOT {} END)"
    ).format(same)


@tools.tool(
    "detect_changes",
    "Detect changes",
    inputs=[
        Port("layer", "vector", help="Old version"),
        Port("revised", "vector", help="New version"),
    ],
    outputs=[r.RESULT],
    params=[
        Param("key_field", "field", help="Field that identifies a feature in both"),
        Param(
            "compare_shapes",
            "boolean",
            True,
            help="Also report features whose geometry has changed",
        ),
    ],
)
def detect_changes(
    context: RunContext,
    layer: Vector,
    revised: Vector,
    key_field: str,
    compare_shapes: bool,
) -> Vector:
    """Find the features that were added, removed or modified.

    The field "change" says which, and "changed_fields" lists the fields with
    another value, and "geometry" for another shape. Modified features have
    their new values. Fields that only one of the layers has are not compared.
    The key must be filled and unique in both layers.
    """
    ws = Workspace.of(context)
    _check_keys(ws, layer, key_field, "layer")
    _check_keys(ws, revised, key_field, "revised")
    types = r.merged_types(ws, [layer, revised])
    old = r.values_as(ws, layer, "a", types)
    new = r.values_as(ws, revised, "o", types)
    shared = {c.name for c in ws.columns(layer)} & {c.name for c in ws.columns(revised)}
    params: dict[str, Any] = {}
    tests: list[sql.Composable] = []
    for i, name in enumerate(n for n in types if n in shared and n != key_field):
        params[f"name{i}"] = name
        cast = sql.SQL("::text" if types[name].startswith("json") else "")
        tests.append(
            sql.SQL("CASE WHEN {}{c} IS DISTINCT FROM {}{c} THEN {}::text END").format(
                old[name], new[name], sql.Placeholder(f"name{i}"), c=cast
            )
        )
    if compare_shapes:
        tests.append(
            sql.SQL("CASE WHEN {} THEN 'geometry' END").format(_moved(layer, revised))
        )
    values = {
        name: sql.SQL("CASE WHEN o.fid IS NULL THEN {} ELSE {} END").format(
            old[name], new[name]
        )
        for name in types
    }
    added = r.new_columns(
        {"change": sql.SQL("s.change"), "changed_fields": sql.SQL("s.fields")},
        list(types),
    )
    result = ws.create_vector(
        sql.SQL(
            "SELECT coalesce({new_geom}, a.geom) AS geom {values} {added}"
            " FROM {old} AS a FULL JOIN {new} AS o ON {keys}"
            " CROSS JOIN LATERAL (SELECT CASE WHEN a.fid IS NOT NULL"
            " AND o.fid IS NOT NULL THEN nullif(concat_ws(', ', {tests}), '') END"
            " AS fields OFFSET 0) AS f"
            " CROSS JOIN LATERAL (SELECT f.fields, CASE WHEN a.fid IS NULL"
            " THEN 'added' WHEN o.fid IS NULL THEN 'removed'"
            " WHEN f.fields IS NOT NULL THEN 'modified' END AS change) AS s"
            " WHERE s.change IS NOT NULL"
        ).format(
            new_geom=_placed(revised, "o", layer.srid),
            values=r.new_columns(values, []),
            added=added,
            old=ws.relation(layer),
            new=ws.relation(revised),
            keys=_keys_match(ws, layer, revised, key_field, key_field),
            tests=sql.SQL(", ").join(tests or [sql.SQL("NULL::text")]),
        ),
        params,
        srid=layer.srid,
        name=f"{layer.name} changes",
        context=context,
    )
    context.log(f"{r.count(ws, result)} changes")
    return result


@tools.tool(
    "update_features_from_layer",
    "Update features from layer",
    inputs=[
        Port("layer", "vector", help="Layer to update"),
        Port("updates", "vector", help="Features with new values"),
    ],
    outputs=[r.RESULT],
    params=[
        Param("layer_key", "field", help="Field of the layer that identifies a row"),
        Param("updates_key", "field", help="Field of the updates with the same ids"),
        Param(
            "update_shapes",
            "boolean",
            True,
            help="Also replace the geometry of the features",
        ),
    ],
)
def update_features_from_layer(
    context: RunContext,
    layer: Vector,
    updates: Vector,
    layer_key: str,
    updates_key: str,
    update_shapes: bool,
) -> Vector:
    """Replace the values of features that have the same key in another layer.

    Fields with the same name are replaced, also by empty values. Other fields,
    and features without a match, stay as they are. No features are added; use
    "Append to layer" for that.
    """
    ws = Workspace.of(context)
    ws.column(layer, layer_key)
    _check_keys(ws, updates, updates_key, "updates")
    if update_shapes:
        _same_type([layer, updates])
    own = ws.columns(layer)
    given = {c.name for c in ws.columns(updates)}
    types = {c.name: c.type for c in own if c.name in given and c.name != layer_key}
    new = r.values_as(ws, updates, "o", types)
    values = {
        c.name: sql.SQL("CASE WHEN o.fid IS NULL THEN {} ELSE {} END").format(
            identifier("a", c.name), new[c.name]
        )
        if c.name in new
        else identifier("a", c.name)
        for c in own
    }
    shape: sql.Composable = sql.SQL("a.geom")
    if update_shapes:
        shape = sql.SQL("coalesce({}, a.geom)").format(
            _placed(updates, "o", layer.srid)
        )
    source = sql.SQL("FROM {} AS a {} JOIN {} AS o ON {}")
    keys = _keys_match(ws, layer, updates, layer_key, updates_key)
    first, second = ws.relation(layer), ws.relation(updates)
    matched = r.fetch(
        ws,
        sql.SQL("SELECT count(*) {}").format(
            source.format(first, sql.SQL(""), second, keys)
        ),
    )[0][0]
    context.log(f"{matched} features have a match")
    return ws.create_vector(
        sql.SQL("SELECT a.fid, {} AS geom {} {}").format(
            shape,
            r.new_columns(values, []),
            source.format(first, sql.SQL("LEFT"), second, keys),
        ),
        srid=layer.srid,
        name=layer.name,
        context=context,
    )


@tools.tool(
    "sort_features",
    "Sort features",
    inputs=[LAYER],
    outputs=[r.RESULT],
    params=[
        Param("field", "field", help="Field to sort by"),
        Param("descending", "boolean", False, help="Start with the highest value"),
    ],
)
def sort_features(
    context: RunContext, layer: Vector, field: str, descending: bool
) -> Vector:
    """Store features in the order of a field, with new ids from 1.

    Features without a value come last.
    """
    ws = Workspace.of(context)
    attributes, _ = ws.attributes(layer, "t")
    return ws.create_vector(
        sql.SQL(
            "SELECT row_number() OVER (ORDER BY {order}) AS fid, t.geom {attributes}"
            " FROM {layer} AS t ORDER BY {order}"
        ).format(
            order=_sort_order(ws, layer, field, descending),
            attributes=attributes,
            layer=ws.relation(layer),
        ),
        srid=layer.srid,
        name=f"{layer.name} sorted",
        context=context,
    )
