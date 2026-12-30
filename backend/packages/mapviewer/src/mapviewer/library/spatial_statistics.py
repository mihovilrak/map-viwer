"""Spatial statistics: centres, the spacing of features, and related fields."""

from __future__ import annotations

import itertools
import math
from typing import Any, LiteralString

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Report, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _neighbours as nb
from mapviewer.library import _relations as r
from mapviewer.library._fields import ROWS, TABLE, Rows
from mapviewer.library._raster import store_table
from mapviewer.library._shapes import (
    LAYER,
    RESULT,
    metric_of,
    numeric_field,
    transformed,
)
from mapviewer.library.table_statistics import t_probability
from mapviewer.postgis import Workspace, unique_name
from mapviewer.tools import Param, Port, tools

# --- distribution

_PLANE: tuple[LiteralString, ...] = ("ST_X(s.p)", "ST_Y(s.p)", "0")
_GLOBE: tuple[LiteralString, ...] = (
    "cos(radians(ST_Y(s.p))) * cos(radians(ST_X(s.p)))",
    "cos(radians(ST_Y(s.p))) * sin(radians(ST_X(s.p)))",
    "sin(radians(ST_Y(s.p)))",
)
"""Coordinates that are averaged; those on the globe are directions in space."""

_PLANE_CENTRE: LiteralString = "ST_MakePoint(g.x / g.w, g.y / g.w)"
# Places all around the globe can cancel each other out; there is no centre then.
_GLOBE_CENTRE: LiteralString = (
    "CASE WHEN sqrt(g.x * g.x + g.y * g.y + g.z * g.z) > 1e-9 * g.w"
    " THEN ST_MakePoint(degrees(atan2(g.y, g.x)),"
    " degrees(atan2(g.z, sqrt(g.x * g.x + g.y * g.y)))) END"
)


@tools.tool(
    "mean_centre",
    "Mean centre",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        Param(
            "weight_field",
            "field",
            None,
            help="Field with numbers, such as a population; features with a higher"
            " one pull the centre towards them. All count the same if empty",
        ),
        Param(
            "group_field",
            "field",
            None,
            help="One centre for each value of this field; one for all if empty",
        ),
    ],
)
def mean_centre(
    context: RunContext,
    layer: Vector,
    weight_field: str | None,
    group_field: str | None,
) -> Vector:
    """Find the average location of all features, or of each group of features.

    Lines, polygons and features with several points count as one place, their centre
    (centroid). Large features do not count more than small ones; use a field with
    the area or length as weight for that.

    The points have the value of the group and ``count``, the number of features
    used, and with a weight also ``total_weight``. Features without a geometry or a
    weight are left out, and groups whose weights add up to 0 get no point. Weights
    below 0 are not possible.

    If the coordinate system is not in metres, the average is calculated on the
    globe, so the layer can have any size.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, layer.srid)
    weight: sql.Composable = sql.SQL("1::double precision")
    if weight_field is not None:
        weight = numeric_field(ws, layer, "a", weight_field)
    key: sql.Composable = sql.SQL("NULL::integer")
    if group_field is not None:
        key = r.comparable(ws.column(layer, group_field), identifier("a", group_field))
    source = sql.SQL(
        "(SELECT {} AS k, {} AS w, {} AS p FROM {} AS a WHERE NOT ST_IsEmpty(a.geom))"
    ).format(
        key,
        weight,
        transformed(sql.SQL("ST_Centroid(a.geom)"), layer.srid, space.srid),
        ws.relation(layer),
    )
    [(used, lowest, highest)] = r.fetch(
        ws,
        sql.SQL("SELECT count(s.w), min(s.w), max(s.w) FROM {} AS s").format(source),
    )
    if not used:
        raise ToolError(
            f"{r.label(layer, 'The input')} has no features"
            + (f' with a number in "{weight_field}"' if weight_field else "")
        )
    if lowest < 0:
        raise ToolError(f'"{weight_field}" has values below 0')
    if highest == 0:
        raise ToolError(f'All values of "{weight_field}" are 0')
    if left := r.count(ws, layer) - used:
        context.log(
            f"{left} features without a geometry or a weight are left out", "warning"
        )
    names = [] if group_field is None else [group_field]
    count, total = r.new_names(["count", "total_weight"], names)
    columns: list[sql.Composable] = [
        sql.SQL(", g.k AS {}").format(identifier(name)) for name in names
    ]
    columns.append(sql.SQL(", g.n AS {}").format(identifier(count)))
    if weight_field is not None:
        columns.append(sql.SQL(", g.w AS {}").format(identifier(total)))
    x, y, z = _PLANE if space.plane else _GLOBE
    centre = sql.SQL("ST_SetSRID({}, {})").format(
        sql.SQL(_PLANE_CENTRE if space.plane else _GLOBE_CENTRE),
        sql.Literal(space.srid),
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT {centre} AS geom {columns} FROM (SELECT s.k, sum(s.w) AS w,"
            " count(*)::integer AS n, sum(s.w * {x}) AS x, sum(s.w * {y}) AS y,"
            " sum(s.w * {z}) AS z FROM {source} AS s WHERE s.w IS NOT NULL"
            " GROUP BY s.k HAVING sum(s.w) > 0) AS g ORDER BY g.k"
        ).format(
            centre=transformed(centre, space.srid, layer.srid),
            columns=sql.Composed(columns),
            x=sql.SQL(x),
            y=sql.SQL(y),
            z=sql.SQL(z),
            source=source,
        ),
        srid=layer.srid,
        name=f"{layer.name} mean centre",
        context=context,
    )


# --- pattern

EXTENT, HULL = "extent", "convex hull"


def clark_evans(
    distances: nb.Numbers, area: float
) -> tuple[float, float, float, float]:
    """Compare the distances to the nearest feature with a random pattern.

    Args:
        distances: Distance from each feature to the nearest other one.
        area: Size of the study area.

    Returns:
        The observed and the expected average, their ratio, and the z-score.
    """
    n = len(distances)
    observed = float(distances.mean())
    expected = 0.5 * math.sqrt(area / n)
    # About 0.26136 / sqrt(n * density).
    error = math.sqrt((4 - math.pi) / (4 * math.pi) * area) / n
    return observed, expected, observed / expected, (observed - expected) / error


@tools.tool(
    "nearest_neighbour_analysis",
    "Nearest neighbour analysis",
    inputs=[LAYER],
    outputs=[Port("result", "report")],
    params=[
        Param(
            "study_area",
            "choice",
            EXTENT,
            choices=(EXTENT, HULL),
            help="Area in which the features could be: the rectangle around them,"
            " upright in the layer's coordinate system, or the smallest shape without"
            " dents around them",
        ),
        Param(
            "area",
            "number",
            None,
            minimum=0.000001,
            help="Size of the study area in square metres, if it is known; used"
            " instead of the rectangle or shape",
        ),
    ],
)
def nearest_neighbour_analysis(
    context: RunContext, layer: Vector, study_area: str, area: float | None
) -> Report:
    """Test whether features are clustered, spread evenly or placed at random.

    The average distance to the nearest other feature is compared with the distance
    expected for as many random points in the study area. Their ratio, the index of
    Clark and Evans, is below 1 for clusters, 1 for a random pattern, and up to 2.15
    for an even one.

    - The result depends on the study area. The same points look clustered in a large
      area and spread out in a small one, so give the size of the area if you know it,
      and only compare layers with the same one.
    - The p-value is the probability of an index at least this far from 1, up or down,
      in a random pattern. It is an approximation for about 30 features or more.
    - Nothing is corrected for features at the edge, whose nearest neighbour may be
      outside the area. This makes patterns look a little more even than they are.
    - Lines and polygons are measured from their centre (centroid).
    """
    ws = Workspace.of(context)
    copy = nb.places(ws, layer, metric_of(context, layer), sql.SQL("1"), centres=True)
    count = r.count(ws, copy)
    if left := r.count(ws, layer) - count:
        context.log(f"{left} features without a geometry are left out", "warning")
    if count < 3:
        raise ToolError("At least three features with a geometry are needed")
    # The rectangle is upright in the layer's own system, as on the map; its sides
    # are curves in the other one.
    corners = transformed(sql.SQL("a.geom"), copy.srid, layer.srid)
    [(rectangle, hull)] = r.fetch(
        ws,
        sql.SQL(
            "SELECT CASE WHEN ST_Area(s.box) > 0 THEN ST_Area({}) ELSE 0 END,"
            " ST_Area(ST_ConvexHull(s.geom)) FROM (SELECT"
            " ST_SetSRID(ST_Extent({})::geometry, {}) AS box, ST_Collect(a.geom)"
            " AS geom FROM {} AS a) AS s"
        ).format(
            transformed(
                sql.SQL("ST_Segmentize(s.box, ST_Perimeter(s.box) / 400)"),
                layer.srid,
                copy.srid,
            ),
            corners,
            sql.Literal(layer.srid),
            ws.relation(copy),
        ),
    )
    size = area or (hull if study_area == HULL else rectangle)
    if not size:
        raise ToolError(
            "The features are on one line or at one place, which has no area; give"
            " the size of the study area"
        )
    if size < hull * 0.999:
        context.log(
            f"The features cover {hull:,.0f} m², more than the study area", "warning"
        )
    distances = nb.nearest_distances(context, copy, count)
    observed, expected, index, z = clark_evans(distances, size)
    p = float(nb.two_sided(np.array([z]))[0])
    pattern = "Not significantly different from random"
    if p < 0.05:
        pattern = "Clustered" if z < 0 else "Spread evenly"
    values: dict[str, Any] = {
        "Pattern (5% level)": pattern,
        "Clark-Evans index": index,
        "Average distance to the nearest feature (m)": observed,
        "Expected distance (m)": expected,
        "Z": z,
        "P-value": p,
        "Study area": "given" if area else study_area,
        "Size of the study area (m²)": size,
        "Features used": count,
        "Features at the same place as another": int((distances == 0).sum()),
    }
    return Report(values=values)


# --- relations between fields

PAIRS, MATRIX = "pairs", "matrix"
PEARSON, SPEARMAN = "Pearson", "Spearman"
MAX_FIELDS = 50


def _correlation(t: Rows, x: str, y: str, method: str) -> tuple[float | None, int]:
    """Return the correlation of two fields and the number of rows with both."""
    source = sql.SQL(
        "SELECT s.x, s.y FROM (SELECT {} AS x, {} AS y FROM {} AS t) AS s"
        " WHERE s.x IS NOT NULL AND s.y IS NOT NULL"
    ).format(t.double(x), t.double(y), t.source)
    if method == SPEARMAN:
        # Equal values share the average of their ranks.
        source = sql.SQL(
            "SELECT rank() OVER (ORDER BY v.x)"
            " + (count(*) OVER (PARTITION BY v.x) - 1) / 2.0::double precision AS x,"
            " rank() OVER (ORDER BY v.y)"
            " + (count(*) OVER (PARTITION BY v.y) - 1) / 2.0::double precision AS y"
            " FROM ({}) AS v"
        ).format(source)
    # Rounding can give fields with equal values a spread above 0.
    [(value, differ, count)] = t.query(
        sql.SQL(
            "SELECT corr(p.x, p.y), min(p.x) < max(p.x) AND min(p.y) < max(p.y),"
            " count(*) FROM ({}) AS p"
        ).format(source)
    )
    if value is None or not differ or count < 3:
        return None, count
    return max(-1.0, min(1.0, value)), count


def _probability(value: float | None, count: int) -> float | None:
    if value is None:
        return None
    if abs(value) == 1:
        return 0.0
    return t_probability(
        value * math.sqrt((count - 2) / (1 - value * value)), count - 2
    )


@tools.tool(
    "correlation_matrix",
    "Correlation matrix",
    inputs=[ROWS],
    outputs=[TABLE],
    params=[
        Param(
            "fields",
            "text",
            "",
            help="Names of number fields, separated by commas; all if empty",
        ),
        Param(
            "method",
            "choice",
            PEARSON,
            choices=(PEARSON, SPEARMAN),
            help="Pearson looks for straight lines; Spearman uses ranks, so it finds"
            " any relation that only rises or falls, and outliers matter less",
        ),
        Param(
            "layout",
            "choice",
            PAIRS,
            choices=(PAIRS, MATRIX),
            help="A row for each pair of fields, or a row and a column for each field",
        ),
    ],
)
def correlation_matrix(
    context: RunContext, rows: Table, fields: str, method: str, layout: str
) -> Table:
    """Calculate how closely fields are related, for each pair of number fields.

    A correlation of 1 means that both rise together, -1 that one falls as the other
    rises, and 0 that there is no such relation. It does not show a cause.

    For each pair, the rows in which both fields have a value are used, so the number
    of rows can differ. The layout "pairs" has it in ``count``, together with
    ``p_value``: the probability of a correlation at least this strong if there is no
    relation, for independent rows. Features close together often are not independent.
    The layout "matrix" only has the correlations.

    A correlation is empty if fewer than three rows have both values, or if all values
    of a field are the same. At most 50 fields can be compared.
    """
    t = Rows(context, rows)
    names = t.fields(fields, kinds=["number"])
    if len(names) < 2:
        raise ToolError("At least two fields with numbers are needed")
    if len(names) > MAX_FIELDS:
        raise ToolError(f"At most {MAX_FIELDS} fields can be compared; choose some")
    combine = (
        itertools.combinations_with_replacement
        if layout == MATRIX
        else itertools.combinations
    )
    pairs = list(combine(names, 2))
    found: dict[tuple[str, str], tuple[float | None, int]] = {}
    for number, (x, y) in enumerate(pairs):
        context.progress(number / len(pairs))
        found[x, y] = found[y, x] = _correlation(t, x, y, method)
    title = f"{rows.name} correlations"
    if layout == MATRIX:
        first = unique_name("field", set(names))
        return store_table(
            t.ws,
            [(first, "text"), *((name, "double precision") for name in names)],
            [(x, *(found[x, y][0] for y in names)) for x in names],
            name=title,
        )
    return store_table(
        t.ws,
        [
            ("field_1", "text"),
            ("field_2", "text"),
            ("correlation", "double precision"),
            ("count", "bigint"),
            ("p_value", "double precision"),
        ],
        [(x, y, *found[x, y], _probability(*found[x, y])) for x, y in pairs],
        name=title,
    )
