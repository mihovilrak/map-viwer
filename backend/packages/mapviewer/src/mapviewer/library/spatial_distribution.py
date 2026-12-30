"""Spatial statistics: centres, spread and directions of features."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pyproj
from psycopg import sql
from rasterio.crs import CRS

from mapviewer.context import RunContext
from mapviewer.data import Report, ReportChart, ReportTable, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library import _solids as solids
from mapviewer.library._raster import Field, move_points, stage, store_shapes
from mapviewer.library._shapes import (
    LAYER,
    LINES,
    RESULT,
    check_type,
    metric_of,
    numeric_field,
    transformed,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

Numbers = np.ndarray[Any, np.dtype[np.float64]]

WEIGHT = Param(
    "weight_field",
    "field",
    None,
    help="Field with numbers, such as a population; features with a higher one count"
    " more. All count the same if empty",
)
GROUP = Param(
    "group_field",
    "field",
    None,
    help="One result for each value of this field; one for all if empty",
)
SIZE = Param(
    "size",
    "number",
    1,
    minimum=0.01,
    maximum=100,
    help="Size of the shape, in standard distances or deviations",
)
_CORNERS = 128


# --- reading


@dataclasses.dataclass(slots=True, frozen=True)
class Group:
    """Features that belong together.

    Attributes:
        key: Number of the group, from 0.
        fids: Ids of the features.
        xy: Their centres in metres.
        weights: Their weights, not below 0 and not all 0.
    """

    key: int
    fids: Numbers
    xy: Numbers
    weights: Numbers


@dataclasses.dataclass(slots=True, frozen=True)
class Groups:
    """Groups of features, and how to write one result for each.

    Attributes:
        context: Context of the run.
        layer: The layer.
        metric: Coordinate system of the centres.
        field: Field with the groups, if there is one.
        table: The value of each group, for a ``FROM`` clause.
        parts: The groups, in the order of their values.
    """

    context: RunContext
    layer: Vector
    metric: int
    field: str | None
    table: sql.Composable
    parts: list[Group]

    def store(
        self, fields: Sequence[Field], rows: Sequence[tuple[Any, ...]], name: str
    ) -> Vector:
        """Store a geometry, the key of the group and the fields of each result.

        The result has the value of the group first.
        """
        ws = Workspace.of(self.context)
        kinds: list[Field] = [("key", "integer")]
        kinds += [(f"v{number}", kind) for number, (_, kind) in enumerate(fields)]
        shapes = store_shapes(
            ws, self.context, CRS.from_epsg(self.metric), kinds, rows, name="shapes"
        )
        taken = [] if self.field is None else [self.field]
        columns: list[sql.Composable] = [
            sql.SQL(", k.value AS {}").format(r.identifier(field)) for field in taken
        ]
        columns.append(
            r.new_columns(
                {
                    field: sql.SQL("s.{}").format(sql.Identifier(f"v{number}"))
                    for number, (field, _) in enumerate(fields)
                },
                taken,
            )
        )
        return ws.create_vector(
            sql.SQL(
                "SELECT {} AS geom {} FROM {} AS s JOIN {} AS k ON k.key = s.key"
                " ORDER BY s.fid"
            ).format(
                transformed(sql.SQL("s.geom"), self.metric, self.layer.srid),
                sql.Composed(columns),
                ws.relation(shapes),
                self.table,
            ),
            srid=self.layer.srid,
            name=f"{r.label(self.layer, 'Layer')} {name}",
            context=self.context,
        )


def read_groups(
    context: RunContext,
    layer: Vector,
    weight_field: str | None,
    group_field: str | None,
) -> Groups:
    """Read the centres of features, by group.

    Raises:
        ToolError: If there are none, or a weight is below 0.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    weight: sql.Composable = sql.SQL("1::double precision")
    if weight_field is not None:
        weight = numeric_field(ws, layer, "t", weight_field)
    key: sql.Composable = sql.SQL("NULL::integer")
    order: sql.Composable = key
    if group_field is not None:
        key = r.identifier("t", group_field)
        order = r.comparable(ws.column(layer, group_field), key)
    source = sql.Identifier(ws.schema, ws.new_table())
    with ws.connection() as conn:
        conn.execute(
            sql.SQL(
                "CREATE TABLE {} AS SELECT s.fid, s.w, ST_X(s.p) AS x, ST_Y(s.p) AS y,"
                " s.value, (dense_rank() OVER (ORDER BY s.sorted) - 1)::integer AS key"
                " FROM (SELECT t.fid, {} AS w, {} AS p, {} AS value, {} AS sorted"
                " FROM {} AS t WHERE NOT ST_IsEmpty(t.geom)) AS s"
                " WHERE s.w IS NOT NULL AND s.p IS NOT NULL"
            ).format(
                source,
                weight,
                sql.SQL("ST_Centroid({})").format(
                    transformed(sql.SQL("t.geom"), layer.srid, metric)
                ),
                key,
                order,
                ws.relation(layer),
            ),
            {},
        )
        rows = conn.execute(
            sql.SQL(
                "SELECT s.key, s.fid, s.x, s.y, s.w FROM {} AS s ORDER BY 1, 2"
            ).format(source)
        ).fetchall()
    if not rows:
        raise ToolError(
            f"{r.label(layer, 'The input')} has no features"
            + (f' with a number in "{weight_field}"' if weight_field else "")
        )
    if left := r.count(ws, layer) - len(rows):
        context.log(
            f"{left} features without a geometry or a weight are left out", "warning"
        )
    data = np.array(rows, float)
    if data[:, 4].min() < 0:
        raise ToolError(f'"{weight_field}" has values below 0')
    parts = []
    for part in np.split(data, np.flatnonzero(np.diff(data[:, 0])) + 1):
        if part[:, 4].any():
            # Without overflow, however large the weights are.
            weights = part[:, 4] / part[:, 4].max()
            parts.append(
                Group(int(part[0, 0]), part[:, 1].astype(int), part[:, 2:4], weights)
            )
    if not parts:
        raise ToolError(f'All values of "{weight_field}" are 0')
    if left := int(data[-1, 0]) + 1 - len(parts):
        context.log(f"{left} groups without any weight are left out", "warning")
    table = sql.SQL("(SELECT DISTINCT ON (s.key) s.key, s.value FROM {} AS s)").format(
        source
    )
    return Groups(context, layer, metric, group_field, table, parts)


def true_bearings(srid: int, places: Numbers, angles: Numbers) -> Numbers:
    """Return the true bearings of directions on the map, in degrees from 0 to 360.

    Args:
        srid: Coordinate system in metres.
        places: x and y of the places; north differs across a map.
        angles: Radians clockwise from the upper side of the map.
    """
    here, there = CRS.from_epsg(srid), CRS.from_epsg(4326)
    ends = places + 100 * np.column_stack([np.sin(angles), np.cos(angles)])
    lon, lat = move_points(here, there, places[:, 0], places[:, 1])
    lon2, lat2 = move_points(here, there, ends[:, 0], ends[:, 1])
    bearings, _, _ = pyproj.Geod(ellps="WGS84").inv(lon, lat, lon2, lat2)
    return np.asarray(bearings, float) % 360


def bearing_at(srid: int, x: float, y: float, angle: float) -> float:
    """Return one of the :func:`true_bearings`."""
    return float(true_bearings(srid, np.array([[x, y]]), np.array([angle]))[0])


# --- centres


def geometric_median(xy: Numbers, weights: Numbers) -> Numbers:
    """Return the place with the least total distance to all points.

    Weiszfeld's method with the step of Vardi and Zhang (2000), which also gets away
    from a point that it hits.
    """
    scale = float(np.abs(xy - xy.mean(axis=0)).max()) or 1.0
    middle = xy.mean(axis=0)
    moved = (xy - middle) / scale
    at = weights @ moved / weights.sum()
    for _step in range(10_000):
        away = np.linalg.norm(moved - at, axis=1)
        here = away < 1e-12
        pull = np.where(here, 0, weights / np.where(here, 1, away))
        if not pull.any():
            break
        target = pull @ moved / pull.sum()
        if here.any():
            force = float(np.linalg.norm(pull @ (moved - at)))
            own = float(weights[here].sum())
            if force <= own:
                break
            target = at + (1 - own / force) * (target - at)
        done = float(np.linalg.norm(target - at)) < 1e-12
        at = target
        if done:
            break
    # The least total distance can be at a point, to which the steps get very slow.
    near = moved[int(np.linalg.norm(moved - at, axis=1).argmin())]
    if _total(moved, weights, near) <= _total(moved, weights, at) * (1 + 1e-12):
        at = near
    return at * scale + middle


def _total(xy: Numbers, weights: Numbers, at: Numbers) -> float:
    return float(weights @ np.linalg.norm(xy - at, axis=1))


@tools.tool(
    "median_centre",
    "Median centre",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[WEIGHT, GROUP],
)
def median_centre(
    context: RunContext,
    layer: Vector,
    weight_field: str | None,
    group_field: str | None,
) -> Vector:
    """Find the place from which the total distance to all features is the shortest.

    Unlike the mean centre, it hardly moves if a few features are very far away, just as
    the median of numbers. A warehouse there would have the shortest way to all
    customers, as the crow flies.

    The points have the value of the group, ``count`` and ``mean_distance``, the mean
    distance to the features in metres (weighted, if there is a weight). Lines and
    polygons are measured from their centre (centroid). Features without a geometry or a
    weight are left out. Weights below 0 are not possible. If the features are on one
    line, several places can be as good; one of them is used.
    """
    groups = read_groups(context, layer, weight_field, group_field)
    rows = []
    for number, group in enumerate(groups.parts):
        context.progress(0.2 + 0.7 * number / len(groups.parts))
        x, y = geometric_median(group.xy, group.weights).tolist()
        mean = _total(group.xy, group.weights, np.array([x, y])) / group.weights.sum()
        rows.append(((x, y), group.key, len(group.fids), float(mean)))
    return groups.store(
        [("count", "integer"), ("mean_distance", "double precision")],
        rows,
        "median centre",
    )


_MOST_CENTRAL = 30_000


@tools.tool(
    "central_feature",
    "Central feature",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[WEIGHT, GROUP],
)
def central_feature(
    context: RunContext,
    layer: Vector,
    weight_field: str | None,
    group_field: str | None,
) -> Vector:
    """Find the feature with the shortest total distance to all others.

    For example, the school that all pupils could reach most easily. The result has this
    feature with its shape and all fields, and ``mean_distance``, its mean distance to
    the others in metres (weighted, if there is a weight).

    Distances are straight lines between the centres (centroids). If several features
    are as good, the one with the lowest id is used. At most 30,000 features in a group.
    """
    groups = read_groups(context, layer, weight_field, group_field)
    rows = []
    for number, group in enumerate(groups.parts):
        size = len(group.fids)
        if size > _MOST_CENTRAL:
            raise ToolError(
                f"{size:,} features are too many; at most {_MOST_CENTRAL:,} are"
                " possible in a group"
            )
        totals = np.empty(size)
        for first in range(0, size, 1000):
            context.progress(0.2 + 0.7 * (number + first / size) / len(groups.parts))
            part = group.xy[first : first + 1000]
            away = np.linalg.norm(part[:, None] - group.xy[None], axis=2)
            totals[first : first + 1000] = away @ group.weights
        best = int(np.flatnonzero(totals <= totals.min() * (1 + 1e-12))[0])
        others = float(group.weights.sum() - group.weights[best])
        mean = float(totals[best]) / others if others > 0 else 0.0
        rows.append((int(group.fids[best]), mean))
    ws = Workspace.of(context)
    table, _ = stage(ws, ["integer", "double precision"], rows)
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, a.geom {} {} FROM {} AS a JOIN {} AS s ON s.c0 = a.fid"
        ).format(
            attributes,
            r.new_columns({"mean_distance": sql.SQL("s.c1")}, names),
            ws.relation(layer),
            table,
        ),
        srid=layer.srid,
        name=f"{r.label(layer, 'Layer')} central feature",
        context=context,
    )


# --- spread


def _oval(
    x: float, y: float, long: float, short: float, angle: float
) -> dict[str, Any]:
    """Return an ellipse with 128 corners; the angle is clockwise from the top."""
    turn = np.arange(_CORNERS) / _CORNERS * math.tau
    along, across = long * np.cos(turn), short * np.sin(turn)
    xs = x + along * math.sin(angle) + across * math.cos(angle)
    ys = y + along * math.cos(angle) - across * math.sin(angle)
    ring = np.column_stack([xs, ys]).tolist()
    return {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}


def _spread(group: Group) -> tuple[Numbers, Numbers]:
    """Return the mean centre, and the variances and covariance around it."""
    share = group.weights / group.weights.sum()
    origin = group.xy[0]
    centre = share @ (group.xy - origin) + origin
    moved = group.xy - centre
    return centre, (moved * share[:, None]).T @ moved


def _too_few(context: RunContext, count: int, what: str) -> None:
    if count:
        context.log(f"{count} groups were left out: {what}", "warning")


@tools.tool(
    "standard_distance",
    "Standard distance",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[SIZE, WEIGHT, GROUP],
)
def standard_distance(
    context: RunContext,
    layer: Vector,
    size: float,
    weight_field: str | None,
    group_field: str | None,
) -> Vector:
    """Draw a circle that shows how far features are spread around their mean centre.

    Its radius is the standard distance: the root of the mean squared distance to the
    centre, just as the standard deviation of numbers. If features are scattered evenly
    around the centre (normal distribution), about 63% are in a circle of size 1, and
    98% in one of size 2.

    The circles have the value of the group, ``count``, and the standard distance in
    metres in ``standard_distance``, whatever the size is. Lines and polygons are
    measured from their centre (centroid). Groups whose features are all at one place
    are left out.
    """
    groups = read_groups(context, layer, weight_field, group_field)
    rows = []
    for group in groups.parts:
        centre, spread = _spread(group)
        distance = math.sqrt(float(np.trace(spread)))
        if distance > 1e-6:
            x, y = centre.tolist()
            radius = size * distance
            rows.append(
                (_oval(x, y, radius, radius, 0), group.key, len(group.fids), distance)
            )
    if not rows:
        raise ToolError("All features are at one place, so there is no spread")
    _too_few(context, len(groups.parts) - len(rows), "all is at one place")
    return groups.store(
        [("count", "integer"), ("standard_distance", "double precision")],
        rows,
        "standard distance",
    )


@tools.tool(
    "standard_deviational_ellipse",
    "Standard deviational ellipse",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[SIZE, WEIGHT, GROUP],
)
def standard_deviational_ellipse(
    context: RunContext,
    layer: Vector,
    size: float,
    weight_field: str | None,
    group_field: str | None,
) -> Vector:
    """Draw an ellipse that shows spread and direction of features.

    The long axis lies in the direction in which the features are spread most, and half
    of it is their standard deviation there; the short axis is at a right angle. If
    features are scattered evenly (normal distribution), about 39% are in an ellipse of
    size 1, 86% in one of size 2 and 99% in one of size 3. Some other programs draw it
    1.41 times larger.

    New fields: the value of the group, ``count``, ``long_deviation`` and
    ``short_deviation`` in metres, whatever the size is, and ``bearing``, the direction
    of the long axis from 0 to 180 degrees clockwise from true north. Lines and polygons
    are measured from their centre (centroid). At least three features that are not on
    one line are needed.
    """
    groups = read_groups(context, layer, weight_field, group_field)
    rows = []
    for group in groups.parts:
        centre, spread = _spread(group)
        values, vectors = np.linalg.eigh(spread)
        short, long = np.sqrt(np.maximum(values, 0)).tolist()
        if short <= 1e-6 * max(long, 1):
            continue
        x, y = centre.tolist()
        angle = math.atan2(float(vectors[0, 1]), float(vectors[1, 1]))
        rows.append(
            (
                _oval(x, y, size * long, size * short, angle),
                group.key,
                len(group.fids),
                long,
                short,
                bearing_at(groups.metric, x, y, angle) % 180,
            )
        )
    if not rows:
        raise ToolError(
            "At least three features are needed that are not all on one line"
        )
    _too_few(context, len(groups.parts) - len(rows), "they are at one place or line")
    return groups.store(
        [
            ("count", "integer"),
            ("long_deviation", "double precision"),
            ("short_deviation", "double precision"),
            ("bearing", "double precision"),
        ],
        rows,
        "ellipse",
    )


# --- directions

LINE, SEGMENTS = "whole lines", "each segment"
ORIENTATION = Param(
    "both_ways",
    "boolean",
    False,
    help="Ignore where lines begin: a road to the north and one to the south have the"
    " same direction",
)


def _directions(
    context: RunContext, layer: Vector, metric: int, *, segments: bool
) -> Iterator[tuple[int, Numbers, Numbers]]:
    """Return id, middle, and way from start to end of lines or their segments."""
    check_type(layer, "line")
    bodies = solids.read_bodies(Workspace.of(context), layer, metric)
    for body in solids.counted(context, layer, bodies, 0.6):
        for path in body.lines:
            line = path[:, :2]
            ends = line if segments else line[[0, -1]]
            ways = np.diff(ends, axis=0)
            used = np.linalg.norm(ways, axis=1) > 0
            if used.any():
                middles = (ends[1:] + ends[:-1])[used] / 2
                yield body.fid, middles, ways[used]


@tools.tool(
    "linear_directional_mean",
    "Linear directional mean",
    inputs=[LINES],
    outputs=[RESULT],
    params=[
        ORIENTATION,
        Param(
            "weight_by_length",
            "boolean",
            False,
            help="Let long lines count more than short ones",
        ),
        GROUP,
    ],
)
def linear_directional_mean(
    context: RunContext,
    layer: Vector,
    both_ways: bool,
    weight_by_length: bool,
    group_field: str | None,
) -> Vector:
    """Find the average direction of lines, such as paths of animals or storms.

    Only the start and the end of a line count, not its bends. The result is a line in
    this direction with the mean length, in the middle of all lines, and has these
    fields:

    - the value of the group, and ``count``
    - ``bearing``: from 0 to 360 degrees clockwise from true north, or to 180 if it does
      not matter where lines begin
    - ``mean_length``: from start to end, in metres
    - ``circular_variance``: 0 if all lines go the same way, 1 if they cancel each other
      out. Close to 1, the direction means nothing

    Lines that end where they begin have no direction and are left out.
    """
    groups = read_groups(context, layer, None, group_field)
    key = {int(fid): group.key for group in groups.parts for fid in group.fids.tolist()}
    found: dict[int, list[tuple[Numbers, Numbers]]] = {}
    for fid, middles, ways in _directions(
        context, layer, groups.metric, segments=False
    ):
        found.setdefault(key[fid], []).append((middles[0], ways[0]))
    rows = []
    for number, parts in sorted(found.items()):
        middles, ways = (np.array(v) for v in zip(*parts, strict=True))
        lengths = np.linalg.norm(ways, axis=1)
        x, y = middles.mean(axis=0).tolist()
        angles = np.arctan2(ways[:, 0], ways[:, 1])
        weights = lengths if weight_by_length else np.ones(len(lengths))
        fold = 2 if both_ways else 1
        east = float(weights @ np.sin(fold * angles)) / float(weights.sum())
        north = float(weights @ np.cos(fold * angles)) / float(weights.sum())
        strength = math.hypot(east, north)
        if strength < 1e-9:
            context.log("The directions of a group cancel each other out", "warning")
            continue
        angle = math.atan2(east, north) / fold
        length = float(lengths.mean())
        half = np.array([math.sin(angle), math.cos(angle)]) * length / 2
        shape = {
            "type": "LineString",
            "coordinates": [
                [x - half[0], y - half[1]],
                [x + half[0], y + half[1]],
            ],
        }
        rows.append(
            (
                shape,
                number,
                len(lengths),
                bearing_at(groups.metric, x, y, angle) % (360 / fold),
                length,
                max(0.0, 1 - strength),
            )
        )
    if not rows:
        raise ToolError("There is no average direction of the lines")
    return groups.store(
        [
            ("count", "integer"),
            ("bearing", "double precision"),
            ("mean_length", "double precision"),
            ("circular_variance", "double precision"),
        ],
        rows,
        "mean direction",
    )


@tools.tool(
    "directional_histogram",
    "Directional histogram",
    inputs=[LINES],
    outputs=[Port("result", "report")],
    params=[
        Param(
            "classes",
            "integer",
            16,
            minimum=2,
            maximum=360,
            help="Number of directions; with 16 there is one every 22.5 degrees",
        ),
        ORIENTATION,
        Param(
            "directions_of",
            "choice",
            SEGMENTS,
            choices=(SEGMENTS, LINE),
            help="Each straight part of a line, or only from its start to its end",
        ),
        Param(
            "count_by",
            "choice",
            "length",
            choices=("length", "number"),
            help="Add up lengths in metres, or count",
        ),
    ],
)
def directional_histogram(
    context: RunContext,
    layer: Vector,
    classes: int,
    both_ways: bool,
    directions_of: str,
    count_by: str,
) -> Report:
    """Show how often lines go in each direction, as a table and a chart.

    For example, to see whether streets follow a grid, or faults one direction. The
    classes are centred on their direction: with 16 of them, the first goes from 11.25
    degrees west of true north to 11.25 degrees east. If it does not matter where lines
    begin, the classes go from 0 to 180 degrees only.

    The most common direction is that of the largest class.
    """
    metric = metric_of(context, layer)
    span = 180.0 if both_ways else 360.0
    totals = np.zeros(classes)
    parts = list(
        _directions(context, layer, metric, segments=directions_of == SEGMENTS)
    )
    if not parts:
        raise ToolError("There are no lines with a direction")
    middles = np.concatenate([part[1] for part in parts])
    ways = np.concatenate([part[2] for part in parts])
    angles = np.arctan2(ways[:, 0], ways[:, 1])
    bearing = true_bearings(metric, middles, angles) % span
    length = np.linalg.norm(ways, axis=1)
    width = span / classes
    # The bearing of a line exactly between two classes has rounding errors.
    place = np.floor(np.round(bearing / width + 0.5, 6)).astype(int) % classes
    amount = length if count_by == "length" else np.ones(len(length))
    np.add.at(totals, place, amount)
    middle = [number * width for number in range(classes)]
    best = int(totals.argmax())
    what = "Length (m)" if count_by == "length" else "Number"
    whole = float(totals.sum())
    return Report(
        {
            "Lines or segments": len(length),
            "Total length (m)": float(length.sum()),
            "Most common direction (degrees)": middle[best],
            "Share of the most common direction (%)": 100 * float(totals[best]) / whole,
        },
        [
            ReportTable(
                "Directions",
                ["Direction (degrees)", what, "Percent"],
                [
                    [m, float(v), 100 * float(v) / whole]
                    for m, v in zip(middle, totals, strict=True)
                ],
            )
        ],
        [
            ReportChart(
                "Directions",
                "bar",
                [f"{m:g}°" for m in middle],
                {what: totals.tolist()},
            )
        ],
    )
