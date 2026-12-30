"""Integration: overlays, joins and measures compared with plain Python geometry."""

from __future__ import annotations

import collections
import itertools
import math
import random
import statistics
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Point = tuple[float, float]
Ring = list[Point]


# --- geometry in Python


def inside(point: Point, ring: Ring) -> bool:
    """Whether a point is in a polygon, by counting borders to its right."""
    x, y = point
    result = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1], strict=True):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            result = not result
    return result


def area(ring: Ring) -> float:
    pairs = zip(ring, ring[1:] + ring[:1], strict=True)
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in pairs)) / 2


def cut(ring: Ring, by: Ring) -> Ring:
    """Return the part of a polygon in a convex one that runs counter-clockwise."""
    for (x1, y1), (x2, y2) in zip(by, by[1:] + by[:1], strict=True):

        def side(p: Point, a: Point = (x1, y1), b: Point = (x2, y2)) -> float:
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        result = []
        for one, two in zip(ring, ring[1:] + ring[:1], strict=True):
            s, t = side(one), side(two)
            if s >= 0:
                result.append(one)
            if (s >= 0) != (t >= 0):
                share = s / (s - t)
                result.append(
                    (
                        one[0] + share * (two[0] - one[0]),
                        one[1] + share * (two[1] - one[1]),
                    )
                )
        ring = result
        if not ring:
            return []
    return ring


def wkt(ring: Ring) -> str:
    return f"POLYGON(({', '.join(f'{x!r} {y!r}' for x, y in [*ring, ring[0]])}))"


def shapes(count: int, seed: int, size: float = 45) -> list[Ring]:
    """Return convex polygons with three to six corners in a square of 100 m."""
    rng = random.Random(seed)  # noqa: S311
    result = []
    for _ in range(count):
        x, y, radius = rng.uniform(10, 90), rng.uniform(10, 90), rng.uniform(15, size)
        turns = sorted(rng.uniform(0, math.tau) for _ in range(rng.randint(3, 6)))
        result.append(
            [(x + radius * math.cos(a), y + radius * math.sin(a)) for a in turns]
        )
    return result


SPOTS = [
    (x + 0.123, y + 0.321)
    for x, y in itertools.product(range(-30, 131, 7), range(-30, 131, 7))
]
"""Places that are on no border."""


def found_at(
    ws: Workspace, layer: Vector, columns: Sequence[str]
) -> list[list[tuple[Any, ...]]]:
    """Return the values of the features at each of the places, sorted."""
    query = sql.SQL(
        "SELECT p.n, {} FROM (VALUES {}) AS p(n, x, y) JOIN {} AS t"
        " ON ST_Contains(t.geom, ST_SetSRID(ST_MakePoint(p.x, p.y), {}))"
    ).format(
        sql.SQL(", ").join(sql.Identifier("t", name) for name in columns),
        sql.SQL(", ").join(
            sql.SQL("({}, {}::float8, {}::float8)").format(*map(sql.Literal, (n, x, y)))
            for n, (x, y) in enumerate(SPOTS)
        ),
        ws.relation(layer),
        sql.Literal(layer.srid),
    )
    with ws.connection() as conn:
        rows = conn.execute(query).fetchall()
    result: list[list[tuple[Any, ...]]] = [[] for _ in SPOTS]
    for number, *values in rows:
        result[number].append(tuple(values))
    return [_sorted(values) for values in result]


def _sorted(values: Iterable[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return sorted(values, key=lambda row: [v or "" for v in row])


def names_at(point: Point, rings: list[Ring]) -> list[str]:
    return [f"f{i}" for i, ring in enumerate(rings, 1) if inside(point, ring)]


# --- overlays


def _union(a: list[str], b: list[str]) -> list[tuple[str | None, str | None]]:
    if a and b:
        return list(itertools.product(a, b))
    return [(name, None) for name in a] + [(None, name) for name in b]


OVERLAYS: dict[str, Any] = {
    "union": _union,
    "intersection": lambda a, b: itertools.product(a, b),
    "identity": lambda a, b: _union(a, b) if a else [],
    "symmetrical_difference": lambda a, b: [] if a and b else _union(a, b),
}


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("tool", list(OVERLAYS))
def test_overlays_at_many_places(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    seed: int,
) -> None:
    """Which pairs of features are at a place, also where a layer overlaps itself."""
    one, other = shapes(5, seed), shapes(4, seed + 100)
    result = tools[tool](
        make_vector(*map(wkt, one)), make_vector(*map(wkt, other)), context=context
    )
    found = found_at(workspace, result, ["name", "name_2"])
    for place, values in zip(SPOTS, found, strict=True):
        expected = OVERLAYS[tool](names_at(place, one), names_at(place, other))
        assert values == _sorted(expected), place


@pytest.mark.parametrize("seed", range(4))
def test_cutting_tools_at_many_places(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, seed: int
) -> None:
    rings = [shapes(5, seed), shapes(3, seed + 100), shapes(3, seed + 200)]
    a, b, c = (make_vector(*map(wkt, part)) for part in rings)
    results = {
        "clip": tools.clip(a, b, context=context),
        "difference": tools.difference(a, b, context=context),
        "multiple_difference": tools.multiple_difference([a, b, c], context=context),
        "update": tools.update(a, b, context=context),
        "self_union": tools.self_union(a, context=context),
        "highest": tools.flatten_overlaps_by_priority(
            a, priority_field="value", context=context
        ),
        "lowest": tools.flatten_overlaps_by_priority(
            a, priority_field="value", wins="lowest", context=context
        ),
        "first": tools.delete_overlaps(a, context=context),
    }
    found = {name: found_at(workspace, v, ["name"]) for name, v in results.items()}
    for number, place in enumerate(SPOTS):
        one, two, three = (names_at(place, part) for part in rings)
        expected = {
            "clip": one if two else [],
            "difference": [] if two else one,
            "multiple_difference": [] if two or three else one,
            "update": two or one,
            "self_union": one,
            "highest": one[-1:],
            "lowest": one[:1],
            "first": one[:1],
        }
        for name, values in expected.items():
            assert found[name][number] == [(v,) for v in values], (name, place)


@pytest.mark.parametrize("seed", range(3))
def test_three_layers(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, seed: int
) -> None:
    rings = [shapes(3, seed), shapes(3, seed + 100), shapes(3, seed + 200)]
    layers = [make_vector(*map(wkt, part)) for part in rings]
    columns = ["name", "name_2", "name_3"]
    shared = tools.multiple_intersection(layers, context=context)
    every = tools.multiple_union(layers, context=context)
    in_all = found_at(workspace, shared, columns)
    in_some = found_at(workspace, every, columns)
    for number, place in enumerate(SPOTS):
        parts = [names_at(place, part) for part in rings]
        assert in_all[number] == _sorted(itertools.product(*parts))
        expected = itertools.product(*(part or [None] for part in parts))
        assert in_some[number] == (_sorted(expected) if any(parts) else [])


def blocks(size: float = 25) -> list[Ring]:
    """Return 16 squares side by side."""
    return [
        [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]
        for y, x in itertools.product([i * size for i in range(4)], repeat=2)
    ]


@pytest.mark.parametrize("seed", range(3))
def test_shared_areas(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, seed: int
) -> None:
    zones, classes = shapes(4, seed), blocks()
    a, b = make_vector(*map(wkt, zones)), make_vector(*map(wkt, classes))
    shared = {
        (i, j): area(cut(zone, block))
        for i, zone in enumerate(zones, 1)
        for j, block in enumerate(classes, 1)
        if area(cut(zone, block)) > 1e-9
    }
    table = tools.tabulate_intersection(a, b, context=context)
    columns = [c.name for c in workspace.columns(table)]
    rows = read_rows(workspace, table, ", ".join(f'"{c}"' for c in columns))
    found = {tuple(row[:2]): row[2:] for row in rows}
    assert found.keys() == shared.keys()
    for key, (size, percent, *_) in found.items():
        assert size == pytest.approx(shared[key], rel=1e-6)
        share = 100 * shared[key] / area(zones[key[0] - 1])
        assert percent == pytest.approx(share, rel=1e-6)

    names = tools.tabulate_intersection(
        a, b, zone_field="name", class_field="name", context=context
    )
    texts = [c.name for c in workspace.columns(names)][:2]
    rows = read_rows(workspace, names, ", ".join(f'"{c}"' for c in texts))
    assert set(rows) == {(f"f{i}", f"f{j}") for i, j in shared}

    analysis = tools.overlap_analysis(a, [b], context=context)
    added = [c.name for c in workspace.columns(analysis)][2:]
    rows = read_rows(workspace, analysis, ", ".join(f'"{c}"' for c in added))
    for number, (covered, percent) in enumerate(rows, 1):
        total = sum(v for (i, _), v in shared.items() if i == number)
        assert covered == pytest.approx(total, rel=1e-6)
        assert percent == pytest.approx(100 * total / area(zones[number - 1]), rel=1e-6)

    # The blocks do not overlap; the zones do, and are then counted once.
    sums = tools.sum_areas_in_polygons(a, b, context=context)
    column = [c.name for c in workspace.columns(sums)][2]
    for number, total in read_rows(workspace, sums, f'fid, "{column}"'):
        wanted = sum(v for (i, _), v in shared.items() if i == number)
        assert total == pytest.approx(wanted, rel=1e-6)

    # Each block has its number as value, spread evenly over 625 square metres.
    guess = tools.areal_interpolation(a, b, source_fields="value", context=context)
    [column] = [c.name for c in workspace.columns(guess)][2:]
    for number, value in read_rows(workspace, guess, f'fid, "{column}"'):
        wanted = sum(j * v / 625 for (i, j), v in shared.items() if i == number)
        assert value == pytest.approx(wanted, rel=1e-6)

    largest = tools.join_by_largest_overlap(a, b, prefix="x_", context=context)
    for number, name in read_rows(workspace, largest, "fid, x_name"):
        sizes = {j: v for (i, j), v in shared.items() if i == number}
        assert name == f"f{max(sizes, key=lambda j: sizes[j])}"


def test_corners_and_borders_of_neighbours(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(*map(wkt, blocks()))
    for corners, most in ((True, 8), (False, 4)):
        table = tools.polygon_neighbours(layer, corners=corners, context=context)
        first = workspace.columns(table)[0].name
        counts: dict[int, int] = {}
        for (key,) in read_rows(workspace, table, f'"{first}"'):
            counts[key] = counts.get(key, 0) + 1
        # The corner, a side, and the middle of four by four squares.
        assert counts[1] == (3 if corners else 2)
        assert counts[2] == (5 if corners else 3)
        assert counts[6] == most


# --- distances and joins of points


def places(count: int, seed: int) -> list[Point]:
    rng = random.Random(seed)  # noqa: S311
    return [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(count)]


def points(make_vector: MakeVector, spots: list[Point]) -> Vector:
    return make_vector(*(f"POINT({x!r} {y!r})" for x, y in spots))


def test_all_distances(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    here, there = places(12, 1), places(30, 2)
    one, other = points(make_vector, here), points(make_vector, there)
    pairs = {
        (i, j): math.dist(p, q)
        for i, p in enumerate(here, 1)
        for j, q in enumerate(there, 1)
    }

    def found(table: Any) -> dict[tuple[int, int], float]:
        columns = "feature_id, near_id, distance"
        return {(i, j): d for i, j, d in read_rows(workspace, table, columns)}

    def close(wanted: dict[tuple[int, int], float]) -> Any:
        return {key: pytest.approx(d, abs=1e-6) for key, d in wanted.items()}

    table = tools.distance_matrix(one, other, context=context)
    assert found(table) == close(pairs)
    table = tools.near_table(one, other, distance=20, context=context)
    assert found(table) == close({k: d for k, d in pairs.items() if d <= 20})
    for count, limit in ((3, None), (4, 15)):
        table = tools.k_nearest_neighbours(
            one, other, neighbours=count, maximum_distance=limit, context=context
        )
        wanted: dict[tuple[int, int], float] = {}
        for i in range(1, 13):
            mine = {k: d for k, d in pairs.items() if k[0] == i and d <= (limit or 999)}
            wanted |= {k: mine[k] for k in sorted(mine, key=lambda k: mine[k])[:count]}
        assert found(table) == close(wanted)
    nearest = {
        i: min((d, j) for (k, j), d in pairs.items() if k == i) for i in range(1, 13)
    }
    result = tools.bearing_to_nearest_feature(one, other, context=context)
    [column] = [c.name for c in workspace.columns(result) if "bearing" in c.name]
    for fid, bearing in read_rows(workspace, result, f'fid, "{column}"'):
        (x, y), (x2, y2) = here[fid - 1], there[nearest[fid][1] - 1]
        wanted_bearing = math.degrees(math.atan2(x2 - x, y2 - y)) % 360
        # From true north, which is grid north at this place.
        assert bearing == pytest.approx(wanted_bearing, abs=1e-3)
    result = tools.join_by_nearest(one, other, prefix="x_", context=context)
    assert read_rows(workspace, result, "fid, x_name") == [
        (i, f"f{j}") for i, (_, j) in nearest.items()
    ]


def test_points_and_lines_in_polygons(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    zones, spots = shapes(5, 7), places(60, 3)
    layer, inside_ = make_vector(*map(wkt, zones)), points(make_vector, spots)
    members = [
        [i for i, spot in enumerate(spots, 1) if inside(spot, zone)] for zone in zones
    ]
    result = tools.count_points_in_polygons(layer, inside_, context=context)
    added = [c.name for c in workspace.columns(result)][2:]
    rows = read_rows(workspace, result, f'"{added[0]}"')
    assert rows == [(len(m),) for m in members]
    result = tools.count_points_in_polygons(
        layer, inside_, weight_field="value", context=context
    )
    added = [c.name for c in workspace.columns(result)][2:]
    rows = read_rows(workspace, result, f'"{added[-1]}"')
    assert [float(v or 0) for (v,) in rows] == [sum(m) for m in members]
    result = tools.collect_values_in_polygons(
        layer, inside_, value_field="name", separator="|", context=context
    )
    added = [c.name for c in workspace.columns(result)][2:]
    for (text,), member in zip(
        read_rows(workspace, result, f'"{added[-1]}"'), members, strict=True
    ):
        found = text.split("|") if text else []
        assert sorted(found) == sorted(f"f{i}" for i in member)
    result = tools.join_by_location_summary(
        layer, inside_, join_fields="value", statistics="sum, mean", context=context
    )
    added = [c.name for c in workspace.columns(result)][2:]
    [total] = [name for name in added if "sum" in name]
    [mean] = [name for name in added if "mean" in name]
    for (a, b), member in zip(
        read_rows(workspace, result, f'"{total}", "{mean}"'), members, strict=True
    ):
        assert float(a or 0) == sum(member)
        assert b == (pytest.approx(statistics.fmean(member)) if member else None)

    lines = [(places(2, 50 + i)[0], places(2, 50 + i)[1]) for i in range(6)]
    drawn = make_vector(
        *(f"LINESTRING({p[0]!r} {p[1]!r}, {q[0]!r} {q[1]!r})" for p, q in lines)
    )
    result = tools.sum_line_lengths_in_polygons(layer, drawn, context=context)
    added = [c.name for c in workspace.columns(result)][2:]
    [column] = [name for name in added if "length" in name]
    steps = 4000
    for (length,), zone in zip(
        read_rows(workspace, result, f'"{column}"'), zones, strict=True
    ):
        wanted = 0.0
        for p, q in lines:
            on = sum(
                inside(
                    (
                        p[0] + (q[0] - p[0]) * (k + 0.5) / steps,
                        p[1] + (q[1] - p[1]) * (k + 0.5) / steps,
                    ),
                    zone,
                )
                for k in range(steps)
            )
            wanted += math.dist(p, q) * on / steps
        assert (length or 0) == pytest.approx(wanted, abs=0.3)


RELATED = {
    # Whether a feature of the layer has the relation to the square from 0 to 10.
    "intersects": ["over", "in", "same", "corner", "line"],
    "contains": ["around", "same"],
    "within": ["in", "same"],
    "touches": ["corner"],
    "crosses": ["line"],
    "overlaps": ["over"],
    "equals": ["same"],
    "disjoint": ["far"],
}
RELATED["intersects"].append("around")


@pytest.mark.parametrize("relation", list(RELATED))
def test_all_relations(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, relation: str
) -> None:
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]

    def moved(x: float, y: float, size: float) -> str:
        return wkt([(x + a / 10 * size, y + b / 10 * size) for a, b in square])

    drawn = {
        "over": moved(5, 5, 10),
        "in": moved(2, 2, 5),
        "around": moved(-5, -5, 30),
        "same": moved(0, 0, 10),
        "corner": moved(10, 10, 5),
        "line": "LINESTRING(-5 5, 15 5)",
        "far": moved(50, 50, 5),
    }
    names = list(drawn)
    layer, other = make_vector(*drawn.values()), make_vector(wkt(square))
    wanted = sorted(names.index(name) + 1 for name in RELATED[relation])
    found = tools.select_by_location(layer, other, relation=relation, context=context)
    assert sorted(found.fids) == wanted
    result = tools.extract_by_location(layer, other, relation=relation, context=context)
    assert [r[0] for r in read_rows(workspace, result, "fid")] == wanted
    if relation != "disjoint":
        result = tools.join_by_location(
            layer, other, relation=relation, keep_unmatched=False, context=context
        )
        assert [r[0] for r in read_rows(workspace, result, "fid")] == wanted


OPERATORS = {
    "equals": lambda v, w: v == w,
    "is not": lambda v, w: v != w,
    "is greater than": lambda v, w: v > w,
    "is at least": lambda v, w: v >= w,
    "is less than": lambda v, w: v < w,
    "is at most": lambda v, w: v <= w,
}


def test_all_operators(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(*(f"POINT({i} 0)" for i in range(12)))
    for operator, function in OPERATORS.items():
        wanted = [i for i in range(1, 13) if function(i, 9)]
        options: dict[str, Any] = {"operator": operator, "context": context}
        # As numbers: 10 is more than 9, though its text comes first.
        result = tools.extract_by_attribute(layer, field="value", value="9", **options)
        assert [r[0] for r in read_rows(workspace, result, "fid")] == wanted
        found = tools.select_by_attribute(layer, field="value", value="9", **options)
        assert sorted(found.fids) == wanted
    texts = {
        "contains": ("1", [1, 10, 11, 12]),
        "starts with": ("F1", [1, 10, 11, 12]),
        "ends with": ("1", [1, 11]),
        "is empty": ("", []),
        "is not empty": ("", list(range(1, 13))),
    }
    for operator, (value, wanted) in texts.items():
        for tool in (tools.extract_by_attribute, tools.select_by_attribute):
            result = tool(
                layer,
                field="name",
                operator=operator,
                value=value,
                match_case=False,
                context=context,
            )
            rows = read_rows(workspace, result, "fid") if tool.id[0] == "e" else None
            fids = [r[0] for r in rows] if rows is not None else sorted(result.fids)
            assert fids == wanted, operator


# --- shapes


def ends(ws: Workspace, layer: Vector) -> list[tuple[float, ...]]:
    return read_rows(
        ws,
        layer,
        "ST_X(ST_StartPoint(ST_GeometryN(geom, 1))),"
        " ST_Y(ST_StartPoint(ST_GeometryN(geom, 1))),"
        " ST_X(ST_EndPoint(ST_GeometryN(geom, 1))),"
        " ST_Y(ST_EndPoint(ST_GeometryN(geom, 1)))",
    )


def test_transects_and_parallel_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    line = make_vector("LINESTRING(0 0, 100 0)")
    options: dict[str, Any] = {"spacing": 60, "length": 20, "context": context}
    result = tools.transects(line, side="left", **options)
    assert ends(workspace, result) == approx([(0, 20, 0, 0), (60, 20, 60, 0)])
    # Turned by 30 degrees from the direction of the line, 90 is across.
    [first, _] = ends(workspace, tools.transects(line, angle=30, **options))
    across = math.degrees(math.atan2(first[3] - first[1], first[2] - first[0]))
    assert abs(across) % 180 == pytest.approx(30)
    assert math.dist(first[:2], first[2:]) == pytest.approx(2 * 20)

    result = tools.array_of_offset_lines(
        line, count=2, spacing=5, side="left", context=context
    )
    assert read_rows(workspace, result, 'ST_YMin(geom), ST_YMax(geom), "offset"') == (
        approx([(5, 5, 5), (10, 10, 10)])
    )


def test_corners_of_buffers_and_offsets(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Around the outer side of a right angle, 10 m away."""
    bend = make_vector("LINESTRING(0 0, 100 0, 100 100)")
    round_, mitre, bevel = 100 * math.pi / 4, 100, 50
    # The inner side overlaps itself in a square.
    straight = 2 * 100 * 20 - 100
    for join, corner in (("round", round_), ("mitre", mitre), ("bevel", bevel)):
        for cap, end in (("flat", 0), ("square", 200), ("round", 100 * math.pi / 2)):
            result = tools.buffer(
                bend, distance=10, join=join, cap=cap, segments=60, context=context
            )
            [(size,)] = read_rows(workspace, result, "ST_Area(geom)")
            wanted = straight + corner + 2 * end
            assert size == pytest.approx(wanted, rel=2e-4), (join, cap)
        result = tools.single_sided_buffer(
            bend, distance=10, side="right", join=join, segments=60, context=context
        )
        [(size,)] = read_rows(workspace, result, "ST_Area(geom)")
        assert size == pytest.approx(2000 + corner, rel=2e-4), join
        result = tools.offset_lines(
            bend, distance=10, side="right", join=join, context=context
        )
        [(length,)] = read_rows(workspace, result, "ST_Length(geom)")
        wanted = {"round": 5 * math.pi, "mitre": 20, "bevel": 10 * math.sqrt(2)}[join]
        assert length == pytest.approx(200 + wanted, rel=2e-3), join


@pytest.mark.parametrize(
    ("tool", "settings"),
    [
        ("multi_ring_buffer", {"distances": "10"}),
        ("variable_buffer_by_field", {"distance_field": "value", "factor": 10}),
        ("minimum_enclosing_circle", {}),
        ("maximum_inscribed_circle", {}),
        ("largest_empty_circle", {}),
    ],
)
def test_segments_of_a_quarter_circle(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
) -> None:
    source = ["POINT(0 0)"]
    if "circle" in tool:
        source = [wkt([(0, 0), (20, 0), (20, 20), (0, 20)])]
    if tool == "largest_empty_circle":
        source = ["POINT(0 0)", "POINT(20 0)", "POINT(20 20)", "POINT(0 20)"]
    layer = make_vector(*source)
    for segments in (2, 9):
        result = tools[tool](layer, segments=segments, context=context, **settings)
        [(count,)] = read_rows(workspace, result, "ST_NPoints(geom)")
        assert count == 4 * segments + 1


def test_details_of_shapes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    square = make_vector(wkt([(0, 0), (8, 0), (8, 8), (0, 8)]))
    # Each corner is cut at a quarter of the sides.
    result = tools.smooth_chaikin(square, iterations=1, context=context)
    [(size,)] = read_rows(workspace, result, "ST_Area(geom)")
    assert size == pytest.approx(64 - 4 * 2)
    result = tools.smooth_chaikin(
        square, iterations=1, keep_first_vertex=True, context=context
    )
    assert read_rows(workspace, result, "ST_Area(geom)") == approx([(64 - 3 * 2,)])

    tiny = make_vector(wkt([(0, 0), (1, 0), (1, 1), (0, 1)]), wkt(shapes(1, 1)[0]))
    for keep, count in ((True, 2), (False, 1)):
        result = tools.fast_simplify(
            tiny, tolerance=10, keep_small=keep, context=context
        )
        assert len(read_rows(workspace, result, "fid")) == count

    layer = make_vector("POINT(1.23456 -9.87654)")
    for decimals, text in ((2, "(1.23 -9.88)"), (0, "(1 -10)")):
        result = tools.wkt_field(layer, decimals=decimals, context=context)
        name = [c.name for c in workspace.columns(result)][-1]
        [(found,)] = read_rows(workspace, result, f'"{name}"')
        assert text in found

    result = tools.array_of_translated_features(
        layer, copies=2, east=10, original=False, context=context
    )
    assert read_rows(workspace, result, "round(ST_XMin(geom)::numeric, 2)::float8") == [
        (11.23,),
        (21.23,),
    ]


def test_hull_with_holes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    ring = [
        (50 + r * math.cos(k * math.tau / 40), 50 + r * math.sin(k * math.tau / 40))
        for r in (40, 45, 50)
        for k in range(40)
    ]
    layer = points(make_vector, ring)
    text = f"MULTIPOINT({', '.join(f'({x!r} {y!r})' for x, y in ring)})"
    for tool, source in (
        (tools.concave_hull_of_layer, layer),
        (tools.concave_hull, make_vector(text)),
    ):
        for holes, count in ((True, 1), (False, 0)):
            result = tool(source, convexity=0.1, holes=holes, context=context)
            rows = read_rows(
                workspace, result, "ST_NumInteriorRings(ST_GeometryN(geom, 1))"
            )
            assert rows == [(count,)]


def test_dangling_ends_within_a_tolerance(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(0 0, 10 0)", "LINESTRING(10.5 0, 20 0)")
    for tolerance, count in ((0.1, 4), (1, 2)):
        result = tools.check_dangling_line_ends(
            layer, tolerance=tolerance, context=context
        )
        assert len(read_rows(workspace, result, "fid")) == count
    for tolerance, count in ((0.1, 2), (1, 0)):
        result = tools.check_undershoots(
            layer, distance=2, tolerance=tolerance, context=context
        )
        assert len(read_rows(workspace, result, "fid")) == count


def test_thin_polygons(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Compactness is 4 pi times the area, divided by the square of the perimeter."""
    layer = make_vector(
        *(wkt([(0, 0), (length, 0), (length, 1), (0, 1)]) for length in (1, 5, 50))
    )
    values = [4 * math.pi * n / (2 * n + 2) ** 2 for n in (1, 5, 50)]
    assert values == sorted(values, reverse=True)
    for limit in (0.01, 0.1, 0.5, 0.9):
        result = tools.check_sliver_polygons(layer, compactness=limit, context=context)
        wanted = [(i,) for i, v in enumerate(values, 1) if v < limit]
        assert read_rows(workspace, result, "feature_id") == wanted


# --- grids of an extent

WORLD = 20_037_508.342789244


def test_grids_in_an_extent(workspace: Workspace, context: RunContext) -> None:
    """The extent is on the map, the cells are in true metres in the chosen system."""
    north = math.degrees(2 * math.atan(math.exp(5_621_521 / 6_378_137)) - math.pi / 2)
    extent = (1_669_792.0, 5_621_521.0, 1_699_792.0, 5_651_521.0)
    true = 30_000 * math.cos(math.radians(north))  # about 21.2 km
    options: dict[str, Any] = {"extent": extent, "crs": 32633, "context": context}
    size = "ST_XMax(geom) - ST_XMin(geom), ST_YMax(geom) - ST_YMin(geom)"
    result = tools.rectangular_grid(width=5000, height=4000, **options)
    assert result.srid == 32633
    rows = read_rows(workspace, result, size)
    assert {(round(a, 6), round(b, 6)) for a, b in rows} == {(5000, 4000)}
    assert len(rows) == math.ceil(true / 5000) * math.ceil(true / 4000)
    result = tools.regular_points(spacing=5000, **options)
    assert len(read_rows(workspace, result, "fid")) == (int(true / 5000) + 1) ** 2
    result = tools.point_grid(width=5000, height=7000, **options)
    assert len(read_rows(workspace, result, "fid")) == 4 * 3  # centres of cells
    result = tools.line_grid(width=5000, height=7000, **options)
    rows = read_rows(workspace, result, "ST_Length(geom)")
    assert len(rows) in (9, 10, 11)
    result = tools.hexagon_grid(side=2000, **options)
    areas = {round(r[0]) for r in read_rows(workspace, result, "ST_Area(geom)")}
    assert areas == {round(1.5 * math.sqrt(3) * 2000**2)}
    result = tools.random_points_in_extent(count=50, seed=1, **options)
    [(inside_,)] = {
        (r[0],)
        for r in read_rows(
            workspace,
            result,
            "ST_Intersects(geom, ST_Transform(ST_MakeEnvelope(1669782, 5621511,"
            " 1699802, 5651531, 3857), 32633))",
        )
    }
    assert inside_


def test_tiles_and_graticule(workspace: Workspace, context: RunContext) -> None:
    """Zoom 12 at 16 E, 45 N, by the formula of the OpenStreetMap wiki."""
    lon, lat = 16.0, 45.0
    x = lon / 180 * WORLD
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) / math.pi * WORLD
    column = int((lon + 180) / 360 * 2**12)
    row = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2**12)
    result = tools.map_tile_grid(zoom=12, extent=(x, y, x + 1, y + 1), context=context)
    rows = read_rows(workspace, result, "z, x, y, tile, ST_XMax(geom) - ST_XMin(geom)")
    assert rows == approx([(12, column, row, f"12/{column}/{row}", 2 * WORLD / 2**12)])
    result = tools.map_tile_grid(
        zoom=12, extent=(x, y, x + 1, y + 1), crs=4326, context=context
    )
    [(width,)] = read_rows(workspace, result, "ST_XMax(geom) - ST_XMin(geom)")
    assert width == pytest.approx(360 / 2**12)

    y2 = math.log(math.tan(math.pi / 4 + math.radians(47) / 2)) / math.pi * WORLD
    result = tools.graticule(
        interval=1, extent=(x + 1, y + 1, 18 / 180 * WORLD - 1, y2 - 1), context=context
    )
    rows = read_rows(workspace, result, "direction, degrees")
    assert sorted(rows) == [
        *(("meridian", 16), ("meridian", 17), ("meridian", 18)),
        *(("parallel", 45), ("parallel", 46), ("parallel", 47)),
    ]


def test_wrong_overlays(make_vector: MakeVector, context: RunContext) -> None:
    square, line = make_vector(wkt(blocks()[0])), make_vector("LINESTRING(0 0, 9 9)")
    for tool in ("union", "symmetrical_difference", "tabulate_intersection"):
        with pytest.raises(ToolError, match="expected polygons"):
            tools[tool](square, line, context=context)


# --- sizes, places and groups


def test_shapes_with_sizes_from_fields(
    workspace: Workspace, context: RunContext
) -> None:
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT i AS fid, ST_SetSRID(ST_MakePoint(100 * i, 0), 3765) AS geom,"
            " w, h, turn FROM (VALUES (1, 10, 4, 0), (2, 10, 4, 90), (3, 6, 8, 45),"
            " (4, 10, 0, 0), (5, 10, NULL, 0)) AS s(i, w, h, turn)"
        ),
        srid=3765,
    )
    result = tools.rectangles_ovals_and_diamonds(
        layer,
        width_field="w",
        height_field="h",
        rotation_field="turn",
        context=context,
    )
    size = "ST_XMax(geom) - ST_XMin(geom), ST_YMax(geom) - ST_YMin(geom)"
    both = (6 + 8) * math.sqrt(0.5)
    assert read_rows(workspace, result, f"fid, ST_Area(geom), {size}") == approx(
        [(1, 40, 10, 4), (2, 40, 4, 10), (3, 48, both, both)]
    )


def test_rotation_is_clockwise(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.rectangles_ovals_and_diamonds(
        make_vector("POINT(0 0)"), width=100, height=2, rotation=30, context=context
    )
    x, y = 49 * math.cos(math.radians(30)), 49 * math.sin(math.radians(30))
    here = "ST_Covers(geom, ST_SetSRID(ST_MakePoint({}, {}), 3765))"
    columns = f"{here.format(x, -y)}, {here.format(x, y)}"
    assert read_rows(workspace, result, columns) == [(True, False)]


def test_points_with_bearings_from_a_field(
    workspace: Workspace, context: RunContext
) -> None:
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT i AS fid, ST_SetSRID(ST_MakePoint(0, 0), 3765) AS geom, turn"
            " FROM (VALUES (1, 30), (2, 270), (3, NULL)) AS s(i, turn)"
        ),
        srid=3765,
    )
    result = tools.project_points(
        layer, distance=10, bearing=45, bearing_field="turn", context=context
    )
    place = "fid, ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
    assert read_rows(workspace, result, place) == approx(
        [(1, 5, 10 * math.cos(math.radians(30))), (2, -10, 0)]
    )


@pytest.mark.parametrize(
    ("join", "corner"), [("mitre", 4), ("bevel", math.sqrt(8)), ("round", math.pi)]
)
def test_corners_of_parallel_lines(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    join: str,
    corner: float,
) -> None:
    """Outside of a right angle, a line at 2 m has a corner; inside it is shorter."""
    layer = make_vector("LINESTRING(0 0, 10 0, 10 10)")
    result = tools.array_of_offset_lines(
        layer, count=1, spacing=2, join=join, context=context
    )
    found = dict(read_rows(workspace, result, '"offset", ST_Length(geom)'))
    assert found == {
        2: pytest.approx(16),
        -2: pytest.approx(20 + corner, abs=0.01),
    }


def test_groups_and_tolerances(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    # "name" is f1, f2 and so on, and "value" the number.
    cross = make_vector("LINESTRING(0 0, 10 0)", "LINESTRING(5 -5, 5 5)")
    for field, count in ((None, 4), ("name", 2)):
        result = tools.node_lines(cross, field=field, context=context)
        assert len(read_rows(workspace, result, "fid")) == count

    near = make_vector("POINT(4 2)", "POINT(8 0.5)")
    line = make_vector("LINESTRING(0 0, 10 0)")
    for tolerance, lengths in ((0.4, [10]), (1, [8, 2]), (3, [4, 4, 2])):
        result = tools.split_lines_at_points(
            line, near, tolerance=tolerance, context=context
        )
        assert read_rows(workspace, result, "ST_Length(geom)") == approx(
            [(length,) for length in lengths]
        )

    # The middle of four corners is where their diagonals cross.
    corners = [(0, 0), (10, 0), (12, 14), (0, 10)]
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT ST_SetSRID(ST_MakePoint(x + dx, y), 3765) AS geom, dx::text AS g"
            " FROM (VALUES (0, 0), (10, 0), (12, 14), (0, 10)) AS s(x, y),"
            " (VALUES (0), (100)) AS t(dx)"
        ),
        srid=3765,
    )
    result = tools.geometric_median(layer, field="g", context=context)
    # y = 14/12 x and x + y = 10.
    x = 10 / (1 + 14 / 12)
    assert corners[2][1] / corners[2][0] * x == pytest.approx(10 - x)
    place = "g, ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
    assert sorted(read_rows(workspace, result, place)) == [
        ("0", pytest.approx(x, abs=0.01), pytest.approx(10 - x, abs=0.01)),
        ("100", pytest.approx(100 + x, abs=0.01), pytest.approx(10 - x, abs=0.01)),
    ]


@pytest.mark.parametrize("margin", [10, 50, 1000])
def test_frame_around_voronoi_polygons(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, margin: float
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(10 0)")
    more = 10 * margin / 100
    result = tools.voronoi_polygons(layer, margin=margin, context=context)
    half = (10 + 2 * more) * 2 * more / 2
    assert read_rows(workspace, result, "name, ST_Area(geom)") == [
        ("f1", pytest.approx(half)),
        ("f2", pytest.approx(half)),
    ]
    result = tools.voronoi_lines(layer, margin=margin, context=context)
    assert read_rows(workspace, result, "ST_Length(geom), ST_XMin(geom)") == approx(
        [(2 * more, 5)]
    )


def test_places_closest_to_each_point(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    sites = places(25, 7)
    result = tools.voronoi_polygons(points(make_vector, sites), context=context)
    found = found_at(workspace, result, ["fid"])
    for spot, rows in zip(SPOTS, found, strict=True):
        if rows:
            distances = [math.dist(spot, site) for site in sites]
            assert rows == [(distances.index(min(distances)) + 1,)]
    assert sum(map(bool, found)) > 200


def test_layers_without_their_names(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layers = [make_vector("POINT(0 0)", name="a"), make_vector("POINT(1 0)", name="b")]
    for add, fields in ((True, ["name", "value", "layer"]), (False, ["name", "value"])):
        result = tools.merge_vector_layers(layers, add_source=add, context=context)
        assert [c.name for c in workspace.columns(result)] == fields


def test_heights_for_missing_values(workspace: Workspace, context: RunContext) -> None:
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT ST_GeomFromText('LINESTRING Z (0 0 7, 1 1 8)', 3765) AS geom, z"
            " FROM (VALUES (5.5), (NULL)) AS s(z)"
        ),
        srid=3765,
    )
    for missing in (0, -9.5):
        result = tools.set_z_from_field(
            layer, z_field="z", missing=missing, context=context
        )
        heights = read_rows(workspace, result, "ST_ZMin(geom), ST_ZMax(geom)")
        assert heights == [(5.5, 5.5), (missing, missing)]


def test_kind_of_geometry(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "GEOMETRYCOLLECTION(POINT(0 0), LINESTRING(0 0, 3 4), LINESTRING(9 9, 9 8),"
        " POLYGON((0 0, 4 0, 4 4, 0 0)))",
        "LINESTRING(0 0, 1 0)",
        "POINT(5 5)",
    )
    measures = "name, ST_NumGeometries(geom), ST_Length(geom), ST_Area(geom)"
    for keep, expected in (
        ("points", [("f1", 1, 0, 0), ("f3", 1, 0, 0)]),
        ("lines", [("f1", 2, 6, 0), ("f2", 1, 1, 0)]),
        ("polygons", [("f1", 1, 0, 8)]),
    ):
        result = tools.extract_geometry_type(layer, keep=keep, context=context)
        assert read_rows(workspace, result, measures) == approx(expected)


def test_text_in_a_chosen_system(workspace: Workspace, context: RunContext) -> None:
    table = workspace.create_table(
        sql.SQL(
            "SELECT * FROM (VALUES ('POINT(500000 5000000)'),"
            " ('SRID=4326;POINT(15 0)'), ('x')) AS s(w)"
        )
    )
    result = tools.geometry_from_wkt_column(
        table, wkt_field="w", crs=32633, context=context
    )
    assert result.srid == 32633
    # The middle of the zone is at 15 degrees east, and the equator at 0.
    place = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
    assert read_rows(workspace, result, place) == approx(
        [(500000, 5000000), (500000, 0)]
    )


def test_curves_go_through_the_old_vertices(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    corners = [(0, 0), (10, 5), (20, -5), (30, 0), (45, 20)]
    layer = make_vector(f"LINESTRING({', '.join(f'{x} {y}' for x, y in corners)})")
    for segments in (2, 7):
        result = tools.smooth_catmull_rom(layer, segments=segments, context=context)
        vertices = (
            "(SELECT array_agg(ARRAY[ST_X(p.geom), ST_Y(p.geom)] ORDER BY p.path)"
        )
        [(found,)] = read_rows(
            workspace, result, f"{vertices} FROM ST_DumpPoints(t.geom) AS p)"
        )
        assert len(found) == segments * 4 + 1
        assert found[::segments] == [pytest.approx(corner) for corner in corners]


# --- random choices


@pytest.mark.parametrize(
    ("method", "amount", "all_", "groups"),
    [
        ("number", 4, 4, [4, 3, 4]),
        ("percent", 50, 15, [10, 2, 4]),
        ("percent", 100, 31, [20, 3, 8]),
        ("number", 500, 31, [20, 3, 8]),
    ],
)
def test_random_choices(
    workspace: Workspace,
    context: RunContext,
    method: str,
    amount: float,
    all_: int,
    groups: list[int],
) -> None:
    """Groups of 20, 3 and 8 points; a half of three is rounded."""
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT row_number() OVER ()::int AS fid, g,"
            " ST_SetSRID(ST_MakePoint(g, i), 3765) AS geom FROM (VALUES (1, 20),"
            " (2, 3), (3, 8)) AS s(g, n), generate_series(1, n) AS i"
        ),
        srid=3765,
    )
    options: dict[str, Any] = {"method": method, "amount": amount, "context": context}
    fields = dict(read_rows(workspace, layer, "fid, g"))

    def chosen(tool: str, seed: int, **more: Any) -> list[int]:
        result = tools[tool](layer, seed=seed, **options, **more)
        if "extract" in tool:
            return [row[0] for row in read_rows(workspace, result, "fid")]
        return sorted(result.fids)

    for tool, grouped in (
        ("select_by_random_sample", "random_selection_within_groups"),
        ("random_extract", "random_extract_within_groups"),
    ):
        fids = chosen(tool, 1)
        assert len(fids) == len(set(fids))
        assert abs(len(fids) - all_) <= 1
        assert fids == chosen(tool, 1)
        within = chosen(grouped, 1, group_field="g")
        counts = [sum(fields[f] == g for f in within) for g in (1, 2, 3)]
        assert all(abs(a - b) <= (b == 2) for a, b in zip(counts, groups, strict=True))
    if len(fids) < 31:
        # Each point has the same chance.
        often = collections.Counter(
            f for seed in range(60) for f in chosen("select_by_random_sample", seed)
        )
        share = len(fids) / 31
        spread = math.sqrt(60 * share * (1 - share))
        assert all(abs(often[f] - 60 * share) < 4.5 * spread for f in fields)
