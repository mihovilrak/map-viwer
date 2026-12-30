"""Vector proximity: farthest distances, how different shapes are, and relations."""

from __future__ import annotations

from typing import LiteralString

from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _relations as r
from mapviewer.library._shapes import number
from mapviewer.library.proximity import (
    LAYER,
    MAX_PAIRS,
    NEAR,
    TABLE,
    nearest_pairs,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

OTHER = Port("other", "vector", help="Layer to compare with; can be the same layer")
FEATURE = Param(
    "feature",
    "choice",
    "farthest",
    choices=("farthest", "nearest"),
    help="Which feature of the other layer: the farthest one of all, or the nearest"
    " one, measured to its farthest place",
)
_MOST_PLACES = 5000
"""Most places of one feature that are compared with those of another."""


def _check_pairs(ws: Workspace, layer: Vector, other: Vector) -> None:
    pairs = r.count(ws, layer) * r.count(ws, other)
    if pairs > MAX_PAIRS:
        raise ToolError(
            f"That would be {pairs:,} pairs, more than {MAX_PAIRS:,}; select fewer"
            " features"
        )


# --- farthest places


def _farthest(
    context: RunContext, layer: Vector, near: Vector, feature: str
) -> tuple[Workspace, Vector, sql.Composable, sql.Composable]:
    """Pair each feature ``a`` with one feature ``o`` and their longest line ``f``.

    Returns:
        The workspace, the other layer, the length of the line in metres, and the
        ``FROM`` clause; features without a match are kept in it.
    """
    line: sql.Composable
    if feature == "nearest":
        ws, space, near, source = nearest_pairs(context, layer, near, keep=True)
        line = space.pair("ST_LongestLine", sql.SQL("a.geom"), sql.SQL("o.geom"))
        found = sql.SQL(
            "{} LEFT JOIN LATERAL (SELECT {} AS line OFFSET 0) AS f ON true"
        ).format(source, line)
        return ws, near, space.length(sql.SQL("f.line")), found
    ws = Workspace.of(context)
    _check_pairs(ws, layer, near)
    space = r.Space.of(ws, layer.srid)
    itself = "n.fid = a.fid" if layer.table == near.table else "false"
    near = space.near(ws, context, near, what="near")
    line = space.pair("ST_LongestLine", sql.SQL("a.geom"), sql.SQL("n.geom"))
    found = sql.SQL(
        "FROM {} AS a LEFT JOIN LATERAL (SELECT m.fid, m.line FROM"
        " (SELECT n.fid, {} AS line FROM {} AS n WHERE NOT ({}) AND"
        " NOT ST_IsEmpty(n.geom) OFFSET 0) AS m WHERE NOT ST_IsEmpty(m.line)"
        " ORDER BY {} DESC, m.fid LIMIT 1) AS f ON true LEFT JOIN {} AS o"
        " ON o.fid = f.fid"
    ).format(
        ws.relation(layer),
        line,
        ws.relation(near),
        sql.SQL(itself),
        space.length(sql.SQL("m.line")),
        ws.relation(near),
    )
    return ws, near, space.length(sql.SQL("f.line")), found


@tools.tool(
    "maximum_distance",
    "Maximum distance",
    inputs=[LAYER, NEAR],
    outputs=[r.RESULT],
    params=[FEATURE],
)
def maximum_distance(
    context: RunContext, layer: Vector, near: Vector, feature: str
) -> Vector:
    """Add the distance to the farthest place of a feature of another layer.

    New fields: ``maximum_distance`` in metres, from the place of the feature to the
    place of the other one that are farthest from each other, and ``other_id``, the id
    of the other feature. With the nearest feature, this tells how far one has to go at
    most, for example to any place in the nearest park.

    At most 2 million pairs can be compared.
    """
    ws, _, length, source = _farthest(context, layer, near, feature)
    attributes, names = ws.attributes(layer, "a")
    added = r.new_columns(
        {"maximum_distance": length, "other_id": sql.SQL("o.fid")}, names
    )
    return ws.create_vector(
        sql.SQL("SELECT a.fid, a.geom {} {} {}").format(attributes, added, source),
        srid=layer.srid,
        name=f"{layer.name} farthest",
        context=context,
    )


@tools.tool(
    "longest_lines_between_features",
    "Longest lines between features",
    inputs=[LAYER, NEAR],
    outputs=[r.RESULT],
    params=[FEATURE],
)
def longest_lines_between_features(
    context: RunContext, layer: Vector, near: Vector, feature: str
) -> Vector:
    """Draw the longest line from each feature to one of another layer.

    The line connects the two places that are farthest from each other. It has the
    attributes and ids of both features and its length in metres. At most 2 million
    pairs can be compared.
    """
    ws, near, length, source = _farthest(context, layer, near, feature)
    attributes, names = r.pair_attributes(ws, layer, near)
    added = r.new_columns(
        {
            "feature_id": sql.SQL("a.fid"),
            "other_id": sql.SQL("o.fid"),
            "distance": length,
        },
        names,
    )
    return ws.create_vector(
        sql.SQL("SELECT f.line AS geom {} {} {} WHERE {} > 0").format(
            attributes, added, source, length
        ),
        srid=layer.srid,
        name=f"{layer.name} longest lines",
        context=context,
    )


# --- how different two shapes are

SPACING = Param(
    "spacing",
    "number",
    None,
    minimum=0.000001,
    help="Metres between the places along the lines that are compared; smaller values"
    " are more exact. Empty: ten places on each segment",
)
LAYER_KEY = Param(
    "layer_key",
    "field",
    None,
    help="Field of the layer that tells which features belong together. Empty: each one"
    " is compared with the nearest of the other layer",
)
OTHER_KEY = Param("other_key", "field", None, help="The same field of the other layer")


def _differences(
    context: RunContext,
    layer: Vector,
    other: Vector,
    layer_key: str | None,
    other_key: str | None,
    spacing: float | None,
    distance: LiteralString,
    name: str,
) -> Table:
    """List pairs of features with a distance between their shapes.

    Args:
        context: Context of the run.
        layer: First layer.
        other: Second layer.
        layer_key: Field that says which features belong together.
        other_key: The same of the other layer.
        spacing: Metres between the places.
        distance: Template with the shapes ``{a}`` and ``{o}``.
        name: Name of the field with the distance.
    """
    if (layer_key is None) != (other_key is None):
        raise ToolError("Choose the field of both layers, or of none")
    if layer_key is not None and other_key is not None:
        ws = Workspace.of(context)
        ws.column(layer, layer_key)
        ws.column(other, other_key)
        space = r.Space.of(ws, layer.srid)
        near = space.near(ws, context, other, what="other")
        source: sql.Composable = sql.SQL(
            "FROM {} AS a JOIN {} AS o ON {}::text = {}::text"
        ).format(
            ws.relation(layer),
            ws.relation(near),
            identifier("a", layer_key),
            identifier("o", other_key),
        )
    else:
        ws, space, _, source = nearest_pairs(context, layer, other)
    shapes = [sql.SQL("a.geom"), sql.SQL("o.geom")]
    if not space.plane:
        best = sql.SQL("_ST_BestSRID({}, {})").format(
            space.shape(shapes[0]), space.other(shapes[1])
        )
        shapes = [sql.SQL("ST_Transform({}, {})").format(g, best) for g in shapes]
    places = sql.SQL("ST_NPoints({g}) * 10")
    if spacing is not None:
        places = sql.SQL(
            "ST_NPoints({g}) + (ST_Length({g}) + ST_Perimeter({g})) / {spacing}"
        )
    values = {"spacing": number(spacing or 0)}
    counts = [places.format(g=sql.SQL(g), **values) for g in ("s.a", "s.o")]
    pairs = sql.SQL(
        "SELECT a.fid AS id, o.fid AS other, g.* {} CROSS JOIN LATERAL"
        " (SELECT ST_Force2D({}) AS a, ST_Force2D({}) AS o OFFSET 0) AS g"
        " WHERE NOT ST_IsEmpty(g.a) AND NOT ST_IsEmpty(g.o)"
    ).format(source, *shapes)
    [(most,)] = r.fetch(
        ws,
        sql.SQL("SELECT coalesce(max(greatest({}, {})), 0) FROM ({}) AS s").format(
            *counts, pairs
        ),
    )
    if most > _MOST_PLACES:
        raise ToolError(
            f"A feature would have {most:,.0f} places to compare, more than"
            f" {_MOST_PLACES:,}; choose a larger spacing or simplify the features"
        )
    dense: LiteralString = "{g}" if spacing is None else "ST_Segmentize({g}, {spacing})"
    return ws.create_table(
        sql.SQL(
            "SELECT s.id AS feature_id, s.other AS other_id, {} AS {}"
            " FROM ({}) AS s ORDER BY 1, 2"
        ).format(
            sql.SQL(distance).format(
                a=sql.SQL(dense).format(g=sql.SQL("s.a"), **values),
                o=sql.SQL(dense).format(g=sql.SQL("s.o"), **values),
                share=sql.SQL("0.1" if spacing is None else "1"),
            ),
            sql.Identifier(name),
            pairs,
        ),
        name=f"{layer.name} {name.replace('_', ' ')}",
    )


@tools.tool(
    "hausdorff_distance",
    "Hausdorff distance",
    inputs=[LAYER, OTHER],
    outputs=[TABLE],
    params=[LAYER_KEY, OTHER_KEY, SPACING],
)
def hausdorff_distance(
    context: RunContext,
    layer: Vector,
    other: Vector,
    layer_key: str | None,
    other_key: str | None,
    spacing: float | None,
) -> Table:
    """List how different the shapes of two features are, such as two versions of one.

    The Hausdorff distance is the farthest that any place of one shape is away from the
    other shape, in metres; 0 means that they are the same. For polygons, the outlines
    are compared.

    The table has the ids of both features in ``feature_id`` and ``other_id``. Features
    are paired by a field that both layers have, or with the nearest one. "Fréchet
    distance" also looks at the order of the places along lines.
    """
    return _differences(
        context,
        layer,
        other,
        layer_key,
        other_key,
        spacing,
        "ST_HausdorffDistance({a}, {o}, {share})",
        "hausdorff_distance",
    )


@tools.tool(
    "frechet_distance",
    "Fréchet distance",
    inputs=[
        Port("layer", "vector", help="Line layer"),
        Port("other", "vector", help="Line layer; can be the same layer"),
    ],
    outputs=[TABLE],
    params=[
        LAYER_KEY,
        OTHER_KEY,
        SPACING,
        Param(
            "any_direction",
            "boolean",
            True,
            help="Also compare with the reversed line, and use the smaller distance",
        ),
    ],
)
def frechet_distance(
    context: RunContext,
    layer: Vector,
    other: Vector,
    layer_key: str | None,
    other_key: str | None,
    spacing: float | None,
    any_direction: bool,
) -> Table:
    """List how different two lines are, looking at the way along them.

    Think of a person on one line and a dog on the other, both walking from start to
    end without going back: the Fréchet distance is the length of the shortest leash
    that is enough, in metres. It suits tracks and routes better than the "Hausdorff
    distance", which can be small for lines that go to and fro differently.

    The table has the ids of both features in ``feature_id`` and ``other_id``. Features
    are paired by a field that both layers have, or with the nearest one.
    """
    r.require(layer, r.LINES, what="layer")
    r.require(other, r.LINES, what="other")
    distance: LiteralString = "ST_FrechetDistance({a}, {o}, {share})"
    if any_direction:
        distance = (
            "least(ST_FrechetDistance({a}, {o}, {share}),"
            " ST_FrechetDistance({a}, ST_Reverse({o}), {share}))"
        )
    return _differences(
        context,
        layer,
        other,
        layer_key,
        other_key,
        spacing,
        distance,
        "frechet_distance",
    )


# --- relations


@tools.tool(
    "spatial_relation_matrix",
    "Spatial relation matrix",
    inputs=[LAYER, OTHER],
    outputs=[TABLE],
    params=[
        Param(
            "all_pairs",
            "boolean",
            False,
            help="Also list pairs that have no place in common",
        )
    ],
)
def spatial_relation_matrix(
    context: RunContext, layer: Vector, other: Vector, all_pairs: bool
) -> Table:
    """List how each feature lies to those of another layer.

    The table has the ids of both features, the ``relation`` in words, and ``matrix``,
    the DE-9IM code. Its nine characters are the dimensions of what the inside, the
    border and the outside of the first feature have in common with the inside, border
    and outside of the other: 0 is a point, 1 a line, 2 an area and F nothing.

    If both inputs are the same layer, each pair is listed in both directions. At most
    2 million pairs can be listed.
    """
    ws = Workspace.of(context)
    itself = r.itself(layer, other)
    layer = r.aligned(ws, context, layer, layer.srid, valid=True)
    other = r.aligned(ws, context, other, layer.srid, valid=True, what="other")
    joined = sql.SQL("ST_Intersects(a.geom, o.geom)")
    if all_pairs:
        _check_pairs(ws, layer, other)
        joined = sql.SQL("NOT ST_IsEmpty(a.geom) AND NOT ST_IsEmpty(o.geom)")
    return ws.create_table(
        sql.SQL(
            "SELECT m.id AS feature_id, m.other AS other_id, CASE"
            " WHEN ST_RelateMatch(m.code, 'FF*FF****') THEN 'separate'"
            " WHEN ST_RelateMatch(m.code, 'T*F**FFF*') THEN 'equal'"
            " WHEN ST_RelateMatch(m.code, 'T*****FF*') THEN 'contains'"
            " WHEN ST_RelateMatch(m.code, 'T*F**F***') THEN 'within'"
            " WHEN left(m.code, 1) = 'F' THEN 'touches'"
            " WHEN m.one = m.two AND left(m.code, 1) = m.one::text THEN 'overlaps'"
            " ELSE 'crosses' END AS relation, m.code AS matrix FROM"
            " (SELECT a.fid AS id, o.fid AS other, ST_Relate(a.geom, o.geom) AS code,"
            " ST_Dimension(a.geom) AS one, ST_Dimension(o.geom) AS two"
            " FROM {} AS a JOIN {} AS o ON {} AND NOT ({}) OFFSET 0) AS m ORDER BY 1, 2"
        ).format(
            ws.relation(layer),
            ws.relation(other),
            joined,
            itself or sql.SQL("false"),
        ),
        name=f"{layer.name} relations",
    )
