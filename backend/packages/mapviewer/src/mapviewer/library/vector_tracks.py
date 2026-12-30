"""Vector geometry: tracks of moving objects.

A track is a line with the time as measure (M value), in seconds, as "Build tracks from
points" makes them. Between two vertices, the object moves evenly.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Iterator, Sequence
from typing import LiteralString

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._relations import Space, fetch
from mapviewer.library._shapes import (
    PART,
    POINTS,
    RESULT,
    added_fields,
    check_type,
    explode,
    metric_of,
    transformed,
)
from mapviewer.library._vertices import read_parts, stream
from mapviewer.library.geometry_checks import PROBLEMS, store_problems
from mapviewer.library.vector_dimensions import require_values
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

TRACKS = Port("layer", "vector", help="Tracks: lines with the time as M value")
OTHER = Port(
    "other",
    "vector",
    optional=True,
    help="Tracks to compare with. Empty: those of the layer are compared with each"
    " other",
)
TIME = Param("time_field", "field", help="Field of the points with date and time")
OBJECT = Param(
    "object_field",
    "field",
    None,
    help="Field of the points that names the object; empty if there is only one",
)
MAX_PAIRS = 500_000
"""Most pairs of tracks that are compared."""

_MOMENT: LiteralString = (
    "CASE WHEN {m} BETWEEN -62135596800 AND 253402300799"
    " THEN to_timestamp({m}) AT TIME ZONE 'UTC' END"
)
"""A time of a track as date and time; empty if the measures are something else."""


def _epoch(ws: Workspace, layer: Vector, field: str) -> sql.Composable:
    """Return the time in a field of the layer ``a`` in seconds since 1970."""
    if ws.column(layer, field).kind not in ("date", "datetime"):
        raise ToolError(f'The field "{field}" does not hold dates')
    return sql.SQL("extract(epoch FROM {})::double precision").format(
        identifier("a", field)
    )


@tools.tool(
    "check_trajectories",
    "Check trajectories",
    inputs=[TRACKS],
    outputs=[PROBLEMS],
)
def check_trajectories(context: RunContext, layer: Vector) -> Vector:
    """Find the places where the time of a track goes backwards or stands still.

    The time has to grow from one vertex to the next, because an object cannot be at two
    places at once. The result has a point for each vertex whose time is not later than
    that of the vertex before. ``part`` and ``vertex`` have its position, counted from
    1, and ``seconds`` the time since the vertex before.
    """
    check_type(layer, "line")
    require_values(context, layer, "M")
    ws = Workspace.of(context)
    return store_problems(
        ws,
        context,
        sql.SQL(
            "SELECT s.fid AS feature_id, CASE WHEN s.seconds < 0"
            " THEN 'Time goes backwards' ELSE 'Time stands still' END AS problem,"
            " s.part, s.vertex, s.seconds, s.geom FROM ("
            "SELECT a.fid, d.part, p.path[1] AS vertex, p.geom, ST_M(p.geom)"
            " - lag(ST_M(p.geom)) OVER (PARTITION BY a.fid, d.part ORDER BY p.path)"
            " AS seconds FROM {} AS a CROSS JOIN LATERAL"
            " (SELECT coalesce(q.path[1], 1) AS part, q.geom FROM ST_Dump(a.geom) AS q"
            " WHERE ST_GeometryType(q.geom) = 'ST_LineString') AS d"
            " CROSS JOIN LATERAL ST_DumpPoints(d.geom) AS p) AS s"
            " WHERE s.seconds <= 0 ORDER BY s.fid, s.part, s.vertex"
        ).format(ws.relation(layer)),
        layer.srid,
        f"{layer.name} wrong times",
    )


# --- two tracks


@dataclasses.dataclass(slots=True, frozen=True)
class Meeting:
    """When two objects were close to each other.

    Attributes:
        start: First moment.
        end: Last moment.
        time: Moment when they were closest.
        distance: Metres between them at that moment.
        x: Of the place halfway between them at that moment.
        y: Of the same place.
    """

    start: float
    end: float
    time: float
    distance: float
    x: float
    y: float


def meetings(one: np.ndarray, other: np.ndarray, distance: float) -> list[Meeting]:
    """Return when two tracks were within a distance of each other.

    Args:
        one: Rows with x, y and time; the time grows.
        other: The other track.
        distance: Metres; infinite to get the whole time that both have in common.
    """
    first, last = max(one[0, 2], other[0, 2]), min(one[-1, 2], other[-1, 2])
    if first > last:
        return []
    times = np.unique(np.concatenate([one[:, 2], other[:, 2], [first, last]]))
    times = times[(times >= first) & (times <= last)]
    places = [
        np.stack([np.interp(times, t[:, 2], t[:, i]) for i in (0, 1)], axis=1)
        for t in (one, other)
    ]
    middle, away = (places[0] + places[1]) / 2, places[1] - places[0]
    if len(times) == 1:
        times, middle, away = (np.repeat(v, 2, axis=0) for v in (times, middle, away))
    # Between two times the difference changes evenly, so the square of the distance is
    # a parabola: a s² + 2 b s + c, with s from 0 to 1.
    start, step = away[:-1], away[1:] - away[:-1]
    a, b = (step * step).sum(axis=1), (start * step).sum(axis=1)
    c = (start * start).sum(axis=1)
    moving = a > 0
    lowest = np.clip(np.divide(-b, a, out=np.zeros_like(a), where=moving), 0, 1)
    least = np.hypot(*(start + step * lowest[:, None]).T)
    low, high = np.zeros_like(a), np.ones_like(a)
    if distance < 1e100:  # else everything is near
        root = np.sqrt(np.maximum(b * b - a * (c - distance**2), 0))
        low = np.where(moving, np.divide(-b - root, a, out=low.copy(), where=moving), 0)
        high = np.where(
            moving, np.divide(-b + root, a, out=high.copy(), where=moving), 1
        )
        low, high = np.clip(low, 0, 1), np.clip(high, 0, 1)
    found: list[Meeting] = []
    spans = np.diff(times)
    for i in np.flatnonzero(least <= distance * (1 + 1e-12)):
        begin, end = times[i] + spans[i] * low[i], times[i] + spans[i] * high[i]
        place = middle[i] + (middle[i + 1] - middle[i]) * lowest[i]
        now = Meeting(
            *map(float, (begin, end, times[i] + spans[i] * lowest[i], least[i], *place))
        )
        if found and low[i] <= 1e-9 and found[-1].end >= times[i] - 1e-9 * spans[i]:
            best = min(found[-1], now, key=lambda m: m.distance)
            now = dataclasses.replace(best, start=found[-1].start, end=now.end)
            found.pop()
        found.append(now)
    return found


def _read_tracks(
    context: RunContext, layer: Vector, srid: int
) -> list[tuple[int, np.ndarray]]:
    """Return the id and the vertices (x, y and time) of every part of the tracks."""
    result = []
    wrong = 0
    for rows in stream(context, layer, srid, share=0.2):
        for fid, shape in rows:
            for kind, paths in read_parts(shape):
                if kind != "line":
                    continue
                track = paths[0][:, [0, 1, -1]]
                wrong += bool((np.diff(track[:, 2]) <= 0).any())
                result.append((fid, track))
    if wrong:
        raise ToolError(
            f"The time does not always grow in {wrong} tracks; find the places with"
            ' "Check trajectories"'
        )
    return result


def _pairs(
    context: RunContext, layer: Vector, other: Vector | None, srid: int
) -> Iterator[tuple[tuple[int, int], np.ndarray, np.ndarray]]:
    """Yield the ids and tracks of all pairs that were on the way at the same time."""
    ones = _read_tracks(context, layer, srid)
    others = ones if other is None else _read_tracks(context, other, srid)
    if len(ones) * len(others) / (2 if other is None else 1) > MAX_PAIRS:
        raise ToolError(
            f"There are {len(ones):,} and {len(others):,} tracks; at most"
            f" {MAX_PAIRS:,} pairs can be compared"
        )
    starts = np.array([track[0, 2] for _, track in others])
    ends = np.array([track[-1, 2] for _, track in others])
    for i, (fid, track) in enumerate(ones):
        context.progress(0.2 + 0.7 * i / len(ones))
        for j in np.flatnonzero((starts <= track[-1, 2]) & (ends >= track[0, 2])):
            number_, against = others[j]
            if other is not None or number_ > fid:
                yield (fid, number_), track, against


def _compared(
    context: RunContext,
    layer: Vector,
    other: Vector | None,
    distance: float,
    *,
    only_closest: bool,
    least_seconds: float = 0,
) -> Vector:
    """Create a point for the times when two tracks were close to each other."""
    for tracks in (layer, other):
        if tracks is not None:
            check_type(tracks, "line")
            require_values(context, tracks, "M")
    if other is not None and (other.table, other.fids) == (layer.table, layer.fids):
        other = None
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    rows: list[tuple[int, int, Meeting]] = []
    pairs = _pairs(context, layer, other, metric)
    for ids, group in itertools.groupby(
        sorted(
            (
                (ids, meeting)
                for ids, one, against in pairs
                for meeting in meetings(one, against, distance)
            ),
            key=lambda row: (row[0], row[1].start),
        ),
        key=lambda row: row[0],
    ):
        found = [m for _, m in group if m.end - m.start >= least_seconds]
        if only_closest and found:
            found = [min(found, key=lambda m: (m.distance, m.time))]
        rows += [(*ids, meeting) for meeting in found]
    fields: dict[LiteralString, Sequence[float]] = {
        "id": [row[0] for row in rows],
        "other": [row[1] for row in rows],
        **{
            name: [getattr(row[2], name) for row in rows]
            for name in ("start", "end", "time", "distance", "x", "y")
        },
    }
    moment = sql.SQL(_MOMENT)
    times: dict[LiteralString, LiteralString] = {"time": "s.time"}
    if not only_closest:
        times = {"start_time": "s.start", "end_time": "s.end", "closest_time": "s.time"}
    columns: list[sql.Composable] = [
        sql.SQL("{} AS {}").format(
            moment.format(m=sql.SQL(value)), sql.Identifier(name)
        )
        for name, value in times.items()
    ]
    columns += [
        sql.SQL("s.time AS measure")
        if only_closest
        else sql.SQL('s."end" - s.start AS seconds')
    ]
    context.log(f"{len(rows)} results")
    return ws.create_vector(
        sql.SQL(
            "SELECT s.id::integer AS track_id, s.other::integer AS other_id, {columns},"
            " s.distance, {place} AS geom FROM unnest({lists}) WITH ORDINALITY"
            ' AS s(id, other, start, "end", time, distance, x, y, n) ORDER BY s.n'
        ).format(
            columns=sql.SQL(", ").join(columns),
            place=transformed(
                sql.SQL("ST_SetSRID(ST_MakePoint(s.x, s.y), {})").format(
                    sql.Literal(metric)
                ),
                metric,
                layer.srid,
            ),
            lists=sql.SQL(", ").join(
                sql.SQL("{}::double precision[]").format(sql.Placeholder(name))
                for name in fields
            ),
        ),
        dict(fields),
        srid=layer.srid,
        name=f"{layer.name} {'closest approach' if only_closest else 'encounters'}",
        context=context,
    )


@tools.tool(
    "closest_point_of_approach",
    "Closest point of approach",
    inputs=[TRACKS, OTHER],
    outputs=[RESULT],
    params=[
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=0,
            help="Metres; pairs that never came this close are left out. All if empty",
        )
    ],
)
def closest_point_of_approach(
    context: RunContext,
    layer: Vector,
    other: Vector | None,
    maximum_distance: float | None,
) -> Vector:
    """Find where and when two moving objects came closest to each other.

    Every pair of tracks that were on the way at the same time gets a point halfway
    between both objects at the moment when they were closest. That is something else
    than where their lines are closest, where they may have been at other times.

    The fields ``track_id`` and ``other_id`` have the ids of the tracks, ``time`` the
    moment, ``measure`` the same as M value, and ``distance`` the metres between them.
    """
    limit = np.inf if maximum_distance is None else maximum_distance
    return _compared(context, layer, other, limit, only_closest=True)


@tools.tool(
    "tracks_within_distance",
    "Tracks within distance",
    inputs=[TRACKS, OTHER],
    outputs=[RESULT],
    params=[
        Param("distance", "number", 100.0, minimum=0, help="Metres"),
        Param(
            "minimum_time",
            "number",
            0.0,
            minimum=0,
            help="Seconds; shorter encounters are left out",
        ),
    ],
)
def tracks_within_distance(
    context: RunContext,
    layer: Vector,
    other: Vector | None,
    distance: float,
    minimum_time: float,
) -> Vector:
    """Find when two moving objects were within a distance of each other.

    Each encounter gets a point halfway between both objects at the moment when they
    were closest. If two objects meet several times, there are several points.

    The fields ``track_id`` and ``other_id`` have the ids of the tracks, ``start_time``
    and ``end_time`` the time during which they were near each other, ``seconds`` how
    long that was, ``closest_time`` the moment when they were closest, and ``distance``
    the metres between them then.
    """
    return _compared(
        context,
        layer,
        other,
        distance,
        only_closest=False,
        least_seconds=minimum_time,
    )


# --- single positions

_SPEEDS: dict[str, float] = {
    "km/h": 3.6,
    "m/s": 1.0,
    "mph": 3600 / 1609.344,
    "knots": 3600 / 1852,
}


def _fixes(
    ws: Workspace, layer: Vector, time_field: str, object_field: str | None
) -> sql.Composable:
    """Return a query for positions: ``fid``, ``key``, ``t`` in seconds and ``geom``."""
    check_type(layer, "point")
    key: sql.Composable = sql.SQL("NULL::text")
    if object_field is not None:
        ws.column(layer, object_field)
        key = sql.SQL("{}::text").format(identifier("a", object_field))
    return sql.SQL(
        "SELECT q.* FROM (SELECT a.fid, {} AS key, {} AS t,"
        " ST_GeometryN(ST_CollectionExtract(a.geom, 1), 1) AS geom FROM {} AS a) AS q"
        " WHERE q.t > '-Infinity' AND q.t < 'Infinity' AND NOT ST_IsEmpty(q.geom)"
    ).format(key, _epoch(ws, layer, time_field), ws.relation(layer))


@tools.tool(
    "track_speed_and_heading",
    "Track speed and heading",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        TIME,
        OBJECT,
        Param("unit", "choice", "km/h", choices=tuple(_SPEEDS), help="Of the speed"),
    ],
)
def track_speed_and_heading(
    context: RunContext,
    layer: Vector,
    time_field: str,
    object_field: str | None,
    unit: str,
) -> Vector:
    """Write how fast and in which direction an object moved to each of its positions.

    New fields: ``seconds`` and ``distance`` (metres) since the position before,
    ``speed``, and ``heading`` in degrees clockwise from north. North is grid north if
    the layer's coordinate system is in metres, and true north otherwise.

    The first position of an object has no values, and neither have points without a
    time. The speed is empty if two positions have the same time, and the heading if the
    object did not move.
    """
    ws = Workspace.of(context)
    space = Space.of(ws, layer.srid)
    here, before = (space.shape(sql.SQL(g)) for g in ("s.geom", "s.previous"))
    attributes, names = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "WITH fixes AS MATERIALIZED ({fixes}), steps AS (SELECT f.fid, f.geom,"
            " lag(f.geom) OVER w AS previous, f.t - lag(f.t) OVER w AS seconds"
            " FROM fixes AS f WINDOW w AS (PARTITION BY f.key ORDER BY f.t, f.fid))"
            " SELECT a.fid, a.geom {attributes} {fields} FROM {layer} AS a"
            " LEFT JOIN steps AS s ON s.fid = a.fid CROSS JOIN LATERAL"
            " (SELECT ST_Distance({before}, {here}) AS distance OFFSET 0) AS d"
        ).format(
            fixes=_fixes(ws, layer, time_field, object_field),
            attributes=attributes,
            fields=added_fields(
                names,
                {
                    "seconds": "s.seconds",
                    "distance": "d.distance",
                    "speed": "{factor} * d.distance / nullif(s.seconds, 0)",
                    "heading": "CASE WHEN d.distance > 0"
                    " THEN degrees(ST_Azimuth({before}, {here})) END",
                },
                {"factor": _SPEEDS[unit], "before": before, "here": here},
            ),
            layer=ws.relation(layer),
            before=before,
            here=here,
        ),
        srid=layer.srid,
        name=f"{layer.name} with speed",
        context=context,
    )


def find_stops(
    t: np.ndarray, x: np.ndarray, y: np.ndarray, distance: float, seconds: float
) -> list[tuple[int, int]]:
    """Return the first and last position of each stay of an object.

    A stay begins at the first position from which on all are within the distance of it
    for long enough, and ends before the first one that is farther away.

    Args:
        t: Times in seconds, in order.
        x: Coordinates in metres.
        y: Coordinates in metres.
        distance: Metres.
        seconds: Shortest stay.
    """
    stops = []
    i = 0
    while i < len(t):
        end = i + 1
        size = 16
        # Look at more and more positions at once until one is too far away.
        while end < len(t):
            far = np.hypot(x[end : end + size] - x[i], y[end : end + size] - y[i])
            away = np.flatnonzero(far > distance)
            if len(away):
                end += int(away[0])
                break
            end += len(far)
            size *= 2
        if end - i > 1 and t[end - 1] - t[i] >= seconds:
            stops.append((i, end - 1))
            i = end
        else:
            i += 1
    return stops


@tools.tool(
    "detect_stops",
    "Detect stops",
    inputs=[POINTS],
    outputs=[RESULT],
    params=[
        TIME,
        OBJECT,
        Param(
            "distance",
            "number",
            50.0,
            minimum=0,
            help="Metres; an object stays as long as it is this close to the first"
            " position of the stop. Not less than the error of the positions",
        ),
        Param(
            "minimum_time", "number", 5.0, minimum=0, help="Shortest stop, in minutes"
        ),
    ],
)
def detect_stops(
    context: RunContext,
    layer: Vector,
    time_field: str,
    object_field: str | None,
    distance: float,
    minimum_time: float,
) -> Vector:
    """Find the places where a moving object stayed for some time.

    The result has a point for each stop, at the mean of its positions. New fields:
    ``start_time``, ``end_time``, ``minutes`` and ``points``, the number of positions.
    One position alone is never a stop, also if the next one was much later.
    """
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    fixes = sql.SQL(
        "SELECT f.fid, dense_rank() OVER (ORDER BY f.key) AS object, f.t,"
        " row_number() OVER (ORDER BY f.key, f.t, f.fid) AS n, {} AS geom"
        " FROM ({}) AS f"
    ).format(
        transformed(sql.Identifier("f", "geom"), layer.srid, metric),
        _fixes(ws, layer, time_field, object_field),
    )
    rows = fetch(
        ws,
        sql.SQL(
            "SELECT p.object, p.t, ST_X(p.geom), ST_Y(p.geom) FROM ({}) AS p"
            " ORDER BY p.n"
        ).format(fixes),
    )
    table = np.array(rows, dtype=float).reshape(-1, 4)
    first: list[int] = []
    last: list[int] = []
    borders = np.flatnonzero(np.diff(table[:, 0])) + 1
    starts = [0, *borders.tolist()]
    for start, part in zip(starts, np.split(table, borders), strict=True):
        context.progress(0.8 * start / max(len(table), 1))
        for one, other in find_stops(*part[:, 1:].T, distance, minimum_time * 60):
            first.append(start + one + 1)
            last.append(start + other + 1)
    names = [] if object_field is None else [object_field]
    key: sql.Composable = sql.SQL("")
    if object_field is not None:
        key = sql.SQL(", {} AS {}").format(
            identifier("a", object_field), identifier(object_field)
        )
    context.log(f"{len(first)} stops")
    return ws.create_vector(
        sql.SQL(
            "SELECT {place} AS geom {key} {fields} FROM (SELECT s.first,"
            " (array_agg(p.fid ORDER BY p.n))[1] AS fid, avg(ST_X(p.geom)) AS x,"
            " avg(ST_Y(p.geom)) AS y, min({time}) AS start, max({time}) AS last,"
            " max(p.t) - min(p.t) AS seconds, count(*)::integer AS points"
            " FROM ({fixes}) AS p"
            " JOIN unnest(%(first)s::bigint[], %(last)s::bigint[]) AS s(first, last)"
            " ON p.n BETWEEN s.first AND s.last JOIN {layer} AS a ON a.fid = p.fid"
            " GROUP BY s.first) AS q JOIN {layer} AS a ON a.fid = q.fid"
            " ORDER BY q.first"
        ).format(
            place=transformed(
                sql.SQL("ST_SetSRID(ST_MakePoint(q.x, q.y), {})").format(
                    sql.Literal(metric)
                ),
                metric,
                layer.srid,
            ),
            key=key,
            fields=added_fields(
                names,
                {
                    "start_time": "q.start",
                    "end_time": "q.last",
                    "minutes": "q.seconds / 60",
                    "points": "q.points",
                },
                {},
            ),
            time=identifier("a", time_field),
            fixes=fixes,
            layer=ws.relation(layer),
        ),
        {"first": first, "last": last},
        srid=layer.srid,
        name=f"{layer.name} stops",
        context=context,
    )


@tools.tool(
    "split_tracks_at_gaps",
    "Split tracks at gaps",
    inputs=[TRACKS],
    outputs=[RESULT],
    params=[
        Param(
            "maximum_time",
            "number",
            None,
            minimum=0,
            help="Seconds between two vertices; a new track starts after a longer gap",
        ),
        Param(
            "maximum_distance",
            "number",
            None,
            minimum=0,
            help="Metres between two vertices; a new track starts after a longer gap",
        ),
    ],
)
def split_tracks_at_gaps(
    context: RunContext,
    layer: Vector,
    maximum_time: float | None,
    maximum_distance: float | None,
) -> Vector:
    """Cut tracks where there is no position for a long time or distance.

    The stretch across the gap is removed. The fields ``part`` and ``piece`` have the
    position, counted from 1; ``start_time`` and ``end_time`` belong to the piece.
    Single positions between two gaps are left out, because they are not a line.
    """
    check_type(layer, "line")
    require_values(context, layer, "M")
    if maximum_time is None and maximum_distance is None:
        raise ToolError("Enter the longest time or distance between two positions")
    metric = metric_of(context, layer)
    return explode(
        context,
        layer,
        "pieces",
        "s.geom",
        kind="line",
        joins="CROSS JOIN LATERAL (SELECT g.geom, g.first, g.last,"
        " row_number() OVER (ORDER BY g.first_vertex)::integer AS piece FROM ("
        "SELECT ST_MakeLine(w.geom ORDER BY w.vertex) AS geom,"
        " min(ST_M(w.geom)) AS first, max(ST_M(w.geom)) AS last,"
        " min(w.vertex) AS first_vertex FROM (SELECT v.geom, v.vertex,"
        " count(*) FILTER (WHERE v.gap) OVER (ORDER BY v.vertex) AS number FROM ("
        "SELECT q.geom, q.path[1] AS vertex,"
        " ST_M(q.geom) - lag(ST_M(q.geom)) OVER (ORDER BY q.path) > {time}"
        " OR ST_Distance(q.geom, lag(q.geom) OVER (ORDER BY q.path)) > {distance}"
        " AS gap FROM ST_DumpPoints(CASE WHEN ST_GeometryType({p}) = 'ST_LineString'"
        " THEN {p} END) AS q) AS v) AS w"
        " GROUP BY w.number HAVING count(*) > 1) AS g) AS s",
        fields={
            "part": PART,
            "piece": "s.piece",
            "start_time": _MOMENT.replace("{m}", "s.first"),
            "end_time": _MOMENT.replace("{m}", "s.last"),
        },
        order="s.piece",
        metric=metric,
        time=np.inf if maximum_time is None else maximum_time,
        distance=np.inf if maximum_distance is None else maximum_distance,
    )
