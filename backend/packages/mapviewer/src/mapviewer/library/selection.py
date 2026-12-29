"""Vector selection: find features and select them on the map."""

from __future__ import annotations

import dataclasses
import datetime
import decimal
from collections.abc import Mapping
from typing import Any, LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Selection, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import Compiled, identifier
from mapviewer.library import _relations as r
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

LAYER = Port("layer", "vector", help="Layer to search")
OTHER = Port("other", "vector", help="Features to compare with")
SELECTED = Port("result", "selection")

_COMPARISONS: dict[str, LiteralString] = {
    "equals": "{} = {}",
    "is not": "{} <> {}",
    "is greater than": "{} > {}",
    "is at least": "{} >= {}",
    "is less than": "{} < {}",
    "is at most": "{} <= {}",
}
_TEXT_TESTS: dict[str, LiteralString] = {
    "contains": "strpos({0}, {1}) > 0",
    "starts with": "starts_with({0}, {1})",
    "ends with": "right({0}, length({1})) = {1}",
}
_EMPTY = ("is empty", "is not empty")

ATTRIBUTE = [
    Param("field", "field", help="Field to compare"),
    Param(
        "operator",
        "choice",
        "equals",
        choices=(*_COMPARISONS, *_TEXT_TESTS, *_EMPTY),
        help="How the value of the field is compared",
    ),
    Param(
        "value",
        "text",
        "",
        help="Value to compare with; dates as 2026-12-31. Not used for empty fields",
    ),
    Param(
        "match_case",
        "boolean",
        True,
        help="Whether capital and small letters are different, for text",
    ),
]
EXPRESSION = Param(
    "expression",
    "expression",
    help='Condition that is true or false, such as "population" > 1000 AND $area > 5',
)
DISTANCE = Param("distance", "number", minimum=0, help="Metres")
SAMPLE = [
    Param(
        "method",
        "choice",
        "number",
        choices=("number", "percent"),
        help="Whether the amount is a number of features or a percentage",
    ),
    Param("amount", "number", 10, minimum=0, help="How many features, or percent"),
]
SEED = Param(
    "seed",
    "integer",
    None,
    help="Any number; the same number gives the same result. Random if empty",
)


# --- conditions, also used to extract features


def attribute_condition(
    ws: Workspace,
    layer: Vector,
    field: str,
    operator: str,
    value: str,
    match_case: bool,
) -> Compiled:
    """Return the condition for a field of the layer with the alias ``t``.

    Raises:
        ToolError: If the value does not fit the field.
    """
    column = ws.column(layer, field)
    name = identifier("t", field)
    if operator in _EMPTY:
        empty = sql.SQL("{} IS NULL").format(name)
        if column.is_text:
            empty = sql.SQL("{n} IS NULL OR {n} = ''").format(n=name)
        found = sql.SQL("({})" if operator == "is empty" else "NOT ({})").format(empty)
        return Compiled(found, "boolean", {})
    if column.is_text or operator in _TEXT_TESTS:
        text: sql.Composable = sql.SQL("{}::text").format(name)
        typed: sql.Composable = sql.SQL("%(value)s::text")
        if not match_case:
            text = sql.SQL("lower({})").format(text)
            typed = sql.SQL("lower({})").format(typed)
        test = _TEXT_TESTS.get(operator) or _COMPARISONS[operator]
        return Compiled(sql.SQL(test).format(text, typed), "boolean", {"value": value})
    compared, cast = _read_value(field, column.kind, value)
    return Compiled(
        sql.SQL(_COMPARISONS[operator]).format(
            sql.SQL("{}" + cast).format(name), sql.SQL("%(value)s" + cast)
        ),
        "boolean",
        {"value": compared},
    )


def _read_value(field: str, kind: str, value: str) -> tuple[Any, LiteralString]:
    """Read a value typed by the user, and return the cast for comparing it."""
    text = value.strip()
    try:
        if kind == "number":
            number = decimal.Decimal(text)
            if not number.is_finite():
                raise ValueError
            return number, "::numeric"
        if kind == "date":
            return datetime.date.fromisoformat(text), "::date"
        if kind == "datetime":
            return datetime.datetime.fromisoformat(text), "::timestamp"
        if kind == "boolean":
            return {"true": True, "false": False}[text.lower()], "::boolean"
    except (ValueError, KeyError, decimal.InvalidOperation):
        wanted = {
            "number": "a number",
            "boolean": "true or false",
            "date": "a date such as 2026-12-31",
        }.get(kind, "a date and time such as 2026-12-31 14:30")
        raise ToolError(f'value: "{field}" needs {wanted}') from None
    raise ToolError(f'"{field}" cannot be compared; use an expression')


def related_ids(
    ws: Workspace, context: RunContext, layer: Vector, other: Vector, relation: str
) -> sql.Composable:
    """Return a query for the ids of features with a spatial relation.

    A feature is not compared with itself if both layers are the same.
    """
    exclude = r.itself(layer, other)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True)
    other = r.aligned(ws, context, other, layer.srid, valid=True, what="other")
    disjoint = relation == "disjoint"
    test = r.RELATIONS["intersects" if disjoint else relation]
    return sql.SQL(
        "SELECT a.fid FROM {} AS a WHERE NOT ST_IsEmpty(a.geom) AND {}"
        " (SELECT 1 FROM {} AS o WHERE {} AND {})"
    ).format(
        ws.relation(layer),
        sql.SQL("NOT EXISTS" if disjoint else "EXISTS"),
        ws.relation(other),
        sql.SQL(test).format(a=sql.SQL("a.geom"), o=sql.SQL("o.geom")),
        sql.SQL("NOT ({})").format(exclude) if exclude else sql.SQL("true"),
    )


def nearby_ids(
    ws: Workspace, context: RunContext, layer: Vector, other: Vector, distance: float
) -> sql.Composable:
    """Return a query for the ids of features within a distance of others."""
    exclude = r.itself(layer, other)
    space = r.Space.of(ws, layer.srid)
    near = space.near(ws, context, other, what="other")
    return sql.SQL(
        "SELECT a.fid FROM {} AS a WHERE EXISTS"
        " (SELECT 1 FROM {} AS o WHERE ST_DWithin({}, {}, {}) AND {})"
    ).format(
        ws.relation(layer),
        ws.relation(near),
        space.other(sql.SQL("o.geom")),
        space.shape(sql.SQL("a.geom")),
        sql.Literal(distance),
        sql.SQL("NOT ({})").format(exclude) if exclude else sql.SQL("true"),
    )


def random_ids(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    method: str,
    amount: float,
    seed: int | None,
    group_field: str | None = None,
) -> sql.Composable:
    """Return a query for the ids of a random sample, overall or per group.

    The order comes from a hash of the id and the seed, so it can be repeated.
    """
    if method == "percent" and amount > 100:
        raise ToolError("amount: must be at most 100 percent")
    group: sql.Composable = sql.SQL("true")
    if group_field:
        column = ws.column(layer, group_field)
        group = r.comparable(column, identifier("t", group_field))
    limit = sql.SQL("{}" if method == "number" else "round(s.n * {} / 100.0)").format(
        sql.Literal(amount)
    )
    return sql.SQL(
        "SELECT s.fid FROM (SELECT t.fid, count(*) OVER (PARTITION BY {group}) AS n,"
        " row_number() OVER (PARTITION BY {group}"
        " ORDER BY hashint8extended(t.fid::bigint, {seed}::bigint), t.fid) AS i"
        " FROM {layer} AS t) AS s WHERE s.i <= {limit}"
    ).format(
        group=group,
        seed=sql.Literal(r.random_seed(context, seed)),
        layer=ws.relation(layer),
        limit=limit,
    )


def _select(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    where: sql.Composable,
    params: Mapping[str, Any] | None = None,
) -> Selection:
    """Select the rows ``t`` for which a condition is true."""
    rows = r.fetch(
        ws,
        sql.SQL("SELECT t.fid FROM {} AS t WHERE {} ORDER BY t.fid").format(
            ws.relation(layer), where
        ),
        params,
    )
    context.log(f"{len(rows)} of {r.count(ws, layer)} features selected")
    return Selection(layer.layer_id, [row[0] for row in rows])


def among(ids: sql.Composable) -> sql.Composable:
    """Return the condition that a row ``t`` is in the result of a query."""
    return sql.SQL("t.fid IN ({})").format(ids)


# --- tools


@tools.tool(
    "select_by_attribute",
    "Select by attribute",
    inputs=[LAYER],
    outputs=[SELECTED],
    params=ATTRIBUTE,
)
def select_by_attribute(
    context: RunContext,
    layer: Vector,
    field: str,
    operator: str,
    value: str,
    match_case: bool,
) -> Selection:
    """Select features by the value of one field.

    Features without a value are only found with "is empty". For several
    conditions at once, use "Select by expression".
    """
    ws = Workspace.of(context)
    found = attribute_condition(ws, layer, field, operator, value, match_case)
    return _select(ws, context, layer, found.sql, found.params)


@tools.tool(
    "select_by_expression",
    "Select by expression",
    inputs=[LAYER],
    outputs=[SELECTED],
    params=[EXPRESSION],
)
def select_by_expression(
    context: RunContext, layer: Vector, expression: str
) -> Selection:
    """Select features for which an expression is true.

    The language is that of the attribute table: field names in double quotes,
    text in single quotes, AND, OR, NOT, LIKE, IN, and functions. $area and
    $length are in metres, $id is the feature id.
    """
    ws = Workspace.of(context)
    found = ws.condition(layer, expression)
    return _select(ws, context, layer, found.sql, found.params)


@tools.tool(
    "select_by_location",
    "Select by location",
    inputs=[LAYER, OTHER],
    outputs=[SELECTED],
    params=[r.relation_param("disjoint")],
)
def select_by_location(
    context: RunContext, layer: Vector, other: Vector, relation: str
) -> Selection:
    """Select features by how they lie to the features of another layer.

    A feature is selected if it has the relation with at least one feature of
    the other layer. "Disjoint" selects those that touch none of them. Polygons
    that share a border also intersect.
    """
    ws = Workspace.of(context)
    ids = related_ids(ws, context, layer, other, relation)
    return _select(ws, context, layer, among(ids))


@tools.tool(
    "select_within_distance",
    "Select within distance",
    inputs=[LAYER, OTHER],
    outputs=[SELECTED],
    params=[DISTANCE],
)
def select_within_distance(
    context: RunContext, layer: Vector, other: Vector, distance: float
) -> Selection:
    """Select features that are near the features of another layer.

    The distance counts between the closest points of both features. If both
    layers are the same, a feature is compared with all others.
    """
    ws = Workspace.of(context)
    ids = nearby_ids(ws, context, layer, other, distance)
    return _select(ws, context, layer, among(ids))


@tools.tool(
    "select_duplicates",
    "Select duplicates",
    inputs=[LAYER],
    outputs=[SELECTED],
    params=[
        Param("fields", "text", help=f"{r.FIELDS_HELP}, that have to be equal"),
        Param(
            "select",
            "choice",
            "repetitions",
            choices=("repetitions", "all copies"),
            help="Repetitions leave out the feature with the lowest id",
        ),
    ],
)
def select_duplicates(
    context: RunContext, layer: Vector, fields: str, select: str
) -> Selection:
    """Select features whose values in some fields occur more than once.

    Empty values count as equal. Geometries are not compared; use "Check
    duplicate geometries" for that.
    """
    ws = Workspace.of(context)
    names = r.field_names(fields)
    if not names:
        raise ToolError("fields: enter at least one field")
    ids = sql.SQL(
        "SELECT s.fid FROM (SELECT t.fid, row_number() OVER (w ORDER BY t.fid) AS i,"
        " count(*) OVER w AS n FROM {} AS t WINDOW w AS (PARTITION BY {})) AS s"
        " WHERE {}"
    ).format(
        ws.relation(layer),
        sql.SQL(", ").join(
            r.comparable(ws.column(layer, name), identifier("t", name))
            for name in names
        ),
        sql.SQL("s.i > 1" if select == "repetitions" else "s.n > 1"),
    )
    return _select(ws, context, layer, among(ids))


@tools.tool(
    "select_by_random_sample",
    "Select by random sample",
    inputs=[LAYER],
    outputs=[SELECTED],
    params=[*SAMPLE, SEED],
)
def select_by_random_sample(
    context: RunContext, layer: Vector, method: str, amount: float, seed: int | None
) -> Selection:
    """Select a random number or share of the features.

    The log has the seed; use it again to get the same selection.
    """
    ws = Workspace.of(context)
    ids = random_ids(ws, context, layer, method, amount, seed)
    return _select(ws, context, layer, among(ids))


@tools.tool(
    "random_selection_within_groups",
    "Random selection within groups",
    inputs=[LAYER],
    outputs=[SELECTED],
    params=[
        Param("group_field", "field", help="One sample for each value"),
        *SAMPLE,
        SEED,
    ],
)
def random_selection_within_groups(
    context: RunContext,
    layer: Vector,
    group_field: str,
    method: str,
    amount: float,
    seed: int | None,
) -> Selection:
    """Select a random number or share of the features in each group.

    Groups with fewer features are selected completely. Percentages are rounded
    for each group, so small groups can end up without a feature.
    """
    ws = Workspace.of(context)
    ids = random_ids(ws, context, layer, method, amount, seed, group_field)
    return _select(ws, context, layer, among(ids))


@tools.tool(
    "select_minimum_or_maximum",
    "Select minimum or maximum",
    inputs=[LAYER],
    outputs=[SELECTED],
    params=[
        Param("field", "field", help="Field to compare"),
        Param(
            "value",
            "choice",
            "maximum",
            choices=("minimum", "maximum"),
            help="Which end of the values to select",
        ),
        Param("group_field", "field", None, help="Search within each of its values"),
    ],
)
def select_minimum_or_maximum(
    context: RunContext, layer: Vector, field: str, value: str, group_field: str | None
) -> Selection:
    """Select the features with the lowest or highest value.

    If several features share that value, all of them are selected.
    """
    ws = Workspace.of(context)
    compared = r.comparable(ws.column(layer, field), identifier("t", field))
    group: sql.Composable = sql.SQL("true")
    if group_field:
        column = ws.column(layer, group_field)
        group = r.comparable(column, identifier("t", group_field))
    ids = sql.SQL(
        "SELECT s.fid FROM (SELECT t.fid, rank() OVER (PARTITION BY {} ORDER BY {} {})"
        " AS i FROM {} AS t WHERE {} IS NOT NULL) AS s WHERE s.i = 1"
    ).format(
        group,
        compared,
        sql.SQL("ASC" if value == "minimum" else "DESC"),
        ws.relation(layer),
        compared,
    )
    return _select(ws, context, layer, among(ids))


def inverted(layer: Vector) -> tuple[Vector, sql.Composable]:
    """Return the whole layer, and the condition for features not selected."""
    whole = dataclasses.replace(layer, fids=None)
    if layer.fids is None:
        return whole, sql.SQL("true")
    return whole, sql.SQL("t.fid <> ALL ({}::bigint[])").format(
        sql.Literal(list(layer.fids))
    )


@tools.tool(
    "invert_selection",
    "Invert selection",
    inputs=[Port("layer", "vector", help="Layer with selected features")],
    outputs=[SELECTED],
)
def invert_selection(context: RunContext, layer: Vector) -> Selection:
    """Select all features that are not selected now.

    If nothing is selected, the whole layer is.
    """
    ws = Workspace.of(context)
    whole, others = inverted(layer)
    return _select(ws, context, whole, others)
