"""Neighbours of features, shared by the tools for spatial autocorrelation.

Features without a value or a geometry take no part. The others get numbers from
0, in the order of their ids, so that values and sums are plain arrays. The
neighbours come from the spatial index, block by block, and are kept as a list of
pairs; there is never a matrix of all features by all features.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, LiteralString

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library._raster import stage
from mapviewer.library._shapes import numeric_field, transformed
from mapviewer.postgis import Workspace
from mapviewer.tools import Param

MAX_PAIRS = 5_000_000
"""Most pairs of neighbours, because all are kept in memory."""

MIN_FEATURES = 4
"""Fewest features with a value for which the variances exist."""

_BLOCK = 2_000

NEAREST, WITHIN, TOUCHING, BORDER = (
    "nearest",
    "within distance",
    "touching",
    "shared border",
)

FIELD = Param("field", "field", help="Field with the numbers to analyse")
NEIGHBOUR_PARAMS = (
    Param(
        "neighbourhood",
        "choice",
        NEAREST,
        choices=(NEAREST, WITHIN, TOUCHING, BORDER),
        help="Which features are neighbours: a number of nearest ones, all within a"
        " distance, polygons that touch, or polygons with a common border and not"
        " only a corner",
    ),
    Param(
        "neighbours",
        "integer",
        8,
        minimum=1,
        maximum=1000,
        help='How many for each feature, for "nearest"',
    ),
    Param(
        "distance",
        "number",
        None,
        minimum=0,
        help='Metres between the centres of features, for "within distance"',
    ),
)

Numbers = np.ndarray[Any, np.dtype[np.float64]]
Indexes = np.ndarray[Any, np.dtype[np.int64]]


@dataclasses.dataclass(slots=True, frozen=True)
class Neighbours:
    """The features that take part, their values and who is next to whom.

    Attributes:
        ids: Ids of the features, by number.
        values: Value of each feature.
        first: Number of a feature, for each pair.
        second: Number of its neighbour. A pair is only listed the other way
            round if that is true as well: the nearest feature of B can be A
            while that of A is C.
        counts: How many neighbours each feature has.
    """

    ids: list[int]
    values: Numbers
    first: Indexes
    second: Indexes
    counts: Numbers

    def sums(self, values: Numbers) -> Numbers:
        """Return the sum of the values of the neighbours of each feature."""
        return np.bincount(
            self.first, weights=values[self.second], minlength=len(self.ids)
        )

    def means(self, values: Numbers) -> Numbers:
        """Return the average of the neighbours; NaN if there are none."""
        with np.errstate(invalid="ignore"):
            return self.sums(values) / self.counts

    def scores(self) -> Numbers:
        """Return the values as distance to the average, in standard deviations."""
        away = self.values - self.values.mean()
        # Before squaring, so that very large or small values cause no overflow.
        away /= np.abs(away).max()
        away -= away.mean()
        return away / math.sqrt((away**2).mean())


def places(
    ws: Workspace, layer: Vector, srid: int, value: sql.Composable, *, centres: bool
) -> Vector:
    """Copy the features that have a value and a geometry, numbered from 1.

    Args:
        ws: Workspace of the run.
        layer: The layer; ``t`` is its alias.
        srid: Coordinate system of the copy.
        value: The value of a feature.
        centres: Use the centre of features instead of their shape.

    Returns:
        A layer with the number as ``fid``, ``source``, the id in the layer, and
        ``value``.
    """
    shape = transformed(sql.SQL("t.geom"), layer.srid, srid)
    if centres:
        shape = sql.SQL("ST_Centroid({})").format(shape)
    copy = ws.create_vector(
        sql.SQL(
            "SELECT row_number() OVER (ORDER BY s.source) AS fid, s.* FROM"
            " (SELECT t.fid AS source, {} AS value, {} AS geom FROM {} AS t"
            " WHERE NOT ST_IsEmpty(t.geom)) AS s"
            " WHERE s.value IS NOT NULL AND s.geom IS NOT NULL"
        ).format(value, shape, ws.relation(layer)),
        srid=srid,
        name=layer.name,
    )
    analyse(ws, copy)
    return copy


def analyse(ws: Workspace, layer: Vector) -> None:
    """Tell the query planner how large a new table is."""
    with ws.connection() as conn:
        conn.execute(sql.SQL("ANALYZE {}").format(ws.relation(layer)))


def blocks(context: RunContext, count: int, start: float, end: float) -> Iterator[int]:
    """Report progress and return the first number of each block of features."""
    for low in range(0, count, _BLOCK):
        context.progress(start + (end - start) * low / count)
        yield low


def block(low: int) -> sql.Composable:
    """Return the condition for the features ``a`` of a block."""
    return sql.SQL("a.fid > {} AND a.fid <= {}").format(
        sql.Literal(low), sql.Literal(low + _BLOCK)
    )


def find(
    context: RunContext,
    layer: Vector,
    field: str,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
) -> Neighbours:
    """Read the values of a field and find the neighbours of each feature.

    The arguments are the settings in :data:`NEIGHBOUR_PARAMS`.

    Raises:
        ToolError: If there are too few features or too many pairs, all values
            are the same, or the neighbours could never make a difference.
    """
    ws = Workspace.of(context)
    return find_by(
        context,
        layer,
        lambda source: numeric_field(ws, source, "t", field),
        neighbourhood,
        neighbours,
        distance,
        varied=field,
    )


def find_by(
    context: RunContext,
    layer: Vector,
    value_of: Callable[[Vector], sql.Composable],
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
    *,
    varied: str | None = None,
    everyone: bool = False,
) -> Neighbours:
    """Find the neighbours of each feature that has some number.

    Args:
        context: Context of the run.
        layer: The layer.
        value_of: Returns the number in SQL; gets the layer, whose alias is ``t``.
        neighbourhood: The settings in :data:`NEIGHBOUR_PARAMS`.
        neighbours: As above.
        distance: As above.
        varied: Name of a field whose values must not all be the same.
        everyone: Whether all features may be neighbours of all others.

    Raises:
        ToolError: As :func:`find`.
    """
    if neighbourhood == WITHIN and distance is None:
        raise ToolError('distance: a value is needed for "within distance"')
    ws = Workspace.of(context)
    source = layer
    polygons = neighbourhood in (TOUCHING, BORDER)
    if polygons:
        source = r.aligned(ws, context, layer, layer.srid, valid=True, only=r.POLYGONS)
    value = value_of(source)
    copy = places(ws, source, layer.srid, value, centres=not polygons)
    rows = r.fetch(
        ws,
        sql.SQL("SELECT a.source, a.value FROM {} AS a ORDER BY a.fid").format(
            ws.relation(copy)
        ),
    )
    left = r.count(ws, layer) - len(rows)
    if left:
        context.log(
            f"{left} features take no part: they have no value or no suitable geometry",
            "warning",
        )
    if len(rows) < MIN_FEATURES:
        raise ToolError(
            f"At least {MIN_FEATURES} features with a value and a geometry are needed"
        )
    values = np.array([row[1] for row in rows], float)
    if varied is not None and values.min() == values.max():
        raise ToolError(f'All values of "{varied}" are the same')
    pairs = _pairs(context, ws, copy, len(rows), neighbourhood, neighbours, distance)
    counts = np.bincount(pairs[:, 0], minlength=len(rows)).astype(float)
    _check(context, counts, everyone)
    return Neighbours(
        [row[0] for row in rows], values, pairs[:, 0], pairs[:, 1], counts
    )


def _pairs(
    context: RunContext,
    ws: Workspace,
    copy: Vector,
    count: int,
    neighbourhood: str,
    neighbours: int,
    distance: float | None,
) -> Indexes:
    """Return the numbers of both features of each pair, sorted by the first."""
    condition: sql.Composable = sql.SQL("ST_Intersects(a.geom, o.geom)")
    if neighbourhood == BORDER:
        condition = sql.SQL(
            "ST_Intersects(a.geom, o.geom)"
            " AND ST_Dimension(ST_Intersection(a.geom, o.geom)) > 0"
        )
    near = copy
    if neighbourhood in (NEAREST, WITHIN):
        space = r.Space.of(ws, copy.srid)
        near = space.near(ws, context, copy)
        if near is not copy:
            analyse(ws, near)
        condition = space.within(sql.SQL("a.geom"), sql.SQL("o.geom"), distance or 0)
    joined = sql.SQL("{} AS o ON o.fid <> a.fid AND {}").format(
        ws.relation(near), condition
    )
    if neighbourhood == NEAREST:
        neighbours = min(neighbours, count - 1)
        if count * neighbours > MAX_PAIRS:
            raise ToolError(_too_many("choose fewer neighbours"))
        joined = sql.SQL("LATERAL {} AS o ON true").format(
            space.nearest(
                ws,
                near,
                sql.SQL("a.geom"),
                neighbours=neighbours,
                exclude=sql.SQL("o.fid = a.fid"),
            )
        )
    found = [np.empty((0, 2), np.int64)]
    total = 0
    for low in blocks(context, count, 0.1, 0.8):
        rows = r.fetch(
            ws,
            sql.SQL(
                "SELECT a.fid - 1, o.fid - 1 FROM {} AS a JOIN {} WHERE {} LIMIT {}"
            ).format(
                ws.relation(copy),
                joined,
                block(low),
                sql.Literal(MAX_PAIRS - total + 1),
            ),
        )
        total += len(rows)
        if total > MAX_PAIRS:
            raise ToolError(_too_many("choose a shorter distance"))
        if rows:
            found.append(np.array(rows, np.int64))
    pairs = np.concatenate(found)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def nearest_distances(context: RunContext, copy: Vector, count: int) -> Numbers:
    """Return the distance in metres from each feature to the nearest other one.

    Args:
        context: Context of the run.
        copy: Layer from :func:`places`, in a system in metres.
        count: Number of its features.
    """
    if count > MAX_PAIRS:
        raise ToolError(f"At most {MAX_PAIRS:,} features are possible")
    ws = Workspace.of(context)
    nearest = r.Space.of(ws, copy.srid).nearest(
        ws, copy, sql.SQL("a.geom"), exclude=sql.SQL("o.fid = a.fid")
    )
    found: list[float] = []
    for low in blocks(context, count, 0.1, 1):
        rows = r.fetch(
            ws,
            sql.SQL(
                "SELECT o._near_distance FROM {} AS a JOIN LATERAL {} AS o ON true"
                " WHERE {}"
            ).format(ws.relation(copy), nearest, block(low)),
        )
        found.extend(row[0] for row in rows)
    return np.array(found, float)


def _too_many(advice: str) -> str:
    return (
        f"There would be more than {MAX_PAIRS:,} pairs of neighbours; {advice} or"
        " select fewer features"
    )


def _check(context: RunContext, counts: Numbers, everyone: bool) -> None:
    """Describe the neighbours in the log, and stop if they are of no use."""
    alone = int((counts == 0).sum())
    if alone == len(counts):
        raise ToolError(
            "No feature has neighbours; choose a longer distance or another"
            " neighbourhood"
        )
    if counts.min() == len(counts) - 1 and not everyone:
        raise ToolError(
            "Every feature is a neighbour of all others, so there is nothing to"
            " compare; choose fewer neighbours or a shorter distance"
        )
    context.log(
        f"{len(counts):,} features with {counts.mean():.1f} neighbours on average,"
        f" from {counts.min():.0f} to {counts.max():.0f}"
    )
    if alone:
        context.log(f"{alone} features have no neighbours", "warning")


# --- probabilities


def two_sided(z: Numbers) -> Numbers:
    """Return the probability of a value at least as far from 0, up or down.

    For the standard normal distribution. NaN stays NaN.
    """
    return np.array([math.erfc(abs(v) / math.sqrt(2)) for v in z.tolist()], float)


def corrected(p: Numbers) -> Numbers:
    """Correct probabilities for testing many features at once.

    This is the method of Benjamini and Hochberg (1995). If features are called
    significant when the result is at most 0.05, about 5 % of those are expected to
    be false. NaN stays NaN and does not count as a test.
    """
    result = np.full(len(p), np.nan)
    tested = np.flatnonzero(~np.isnan(p))
    order = tested[np.argsort(p[tested], kind="stable")]
    raised = p[order] * len(order) / np.arange(1, len(order) + 1)
    result[order] = np.minimum.accumulate(raised[::-1])[::-1]
    return result


# --- results


def add_fields(
    context: RunContext,
    layer: Vector,
    neighbours: Neighbours,
    fields: Mapping[str, tuple[LiteralString, Sequence[Any] | Numbers]],
    name: str,
) -> Table:
    """Copy a layer with new fields; features that took no part get empty ones.

    Args:
        context: Context of the run.
        layer: The layer.
        neighbours: The features that took part.
        fields: PostgreSQL type and values of each new field; NaN is stored as
            an empty value.
        name: Put after the layer's name.
    """
    ws = Workspace.of(context)
    context.progress(0.9)
    columns = [
        [None if v is None or v != v else v for v in np.asarray(values).tolist()]
        for _, values in fields.values()
    ]
    table, _ = stage(
        ws,
        ["bigint", *(kind for kind, _ in fields.values())],
        zip(neighbours.ids, *columns, strict=True),
    )
    attributes, names = ws.attributes(layer, "a")
    added = r.new_columns(
        {
            field: sql.SQL("s.{}").format(sql.Identifier(f"c{number}"))
            for number, field in enumerate(fields, 1)
        },
        names,
    )
    return ws.create_like(
        layer,
        sql.SQL(
            "SELECT a.fid, a.geom {} {} FROM {} AS a LEFT JOIN {} AS s ON s.c0 = a.fid"
        ).format(attributes, added, ws.relation(layer), table),
        name=f"{layer.name} {name}",
        context=context,
    )
