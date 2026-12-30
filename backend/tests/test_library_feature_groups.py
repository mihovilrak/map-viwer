"""Integration: groups of features and links, checked with slow versions."""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from image_files import log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.expressions import identifier
from mapviewer.library import feature_groups as fg
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import DBSCAN
from test_library_spatial_autocorrelation import cell

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def points(places: Any) -> list[str]:
    return [f"POINT({x!r} {y!r})" for x, y in np.asarray(places, float).tolist()]


def with_values(
    ws: Workspace, layer: Vector, kind: str, values: list[Any], name: str = "t"
) -> Vector:
    """Add a field to a test layer."""
    table = sql.Identifier(ws.schema, layer.table)
    with ws.connection() as conn:
        conn.execute(
            sql.SQL("ALTER TABLE {} ADD COLUMN {} {}").format(
                table,
                sql.Identifier(name),
                sql.SQL(kind),  # ty: ignore[invalid-argument-type]
            )
        )
        for fid, value in enumerate(values, 1):
            conn.execute(
                sql.SQL("UPDATE {} SET {} = %s WHERE fid = %s").format(
                    table, identifier(name)
                ),
                (value, fid),
            )
    return layer


def partition(labels: Any) -> set[tuple[int, ...]]:
    """Return which rows are together, whatever the numbers are."""
    found: dict[Any, list[int]] = {}
    for place, label in enumerate(labels):
        found.setdefault(label, []).append(place)
    return {tuple(group) for group in found.values()}


def test_numbers_by_size() -> None:
    number, size = fg._numbered(np.array([7, 3, 3, -1, 5, 5, 3, 0, -1, -1, -1]))
    assert number.tolist() == [3, 1, 1, 0, 2, 2, 1, 4, 0, 0, 0]
    assert size.tolist() == [1, 3, 3, 0, 2, 2, 3, 1, 0, 0, 0]


# --- relations


class TestRelation:
    @pytest.fixture
    def squares(self, make_vector: MakeVector) -> Vector:
        """Three in a row, one at a corner, two that overlap, one alone."""
        return make_vector(
            *(cell(0, 0), cell(1, 0), cell(2, 0), cell(3, 1)),
            *(cell(8, 8), "POLYGON((85 80,95 80,95 90,85 90,85 80))", cell(20, 20)),
        )

    @pytest.mark.parametrize(
        ("settings", "expected"),
        [
            ({}, [1, 1, 1, 3, 2, 2, 4]),
            ({"relation": "borders touch only"}, [1, 1, 1, 1, 2, 3, 4]),
            ({"relation": "overlap"}, [2, 3, 4, 5, 1, 1, 6]),
            (
                {"relation": "own pattern", "pattern": "ff*f0****"},
                [2, 3, 1, 1, 4, 5, 6],
            ),
        ],
    )
    def test_groups(
        self,
        squares: Vector,
        context: RunContext,
        workspace: Workspace,
        settings: dict[str, Any],
        expected: list[int],
    ) -> None:
        result = tools.cluster_by_relation(squares, context=context, **settings)
        rows = read_rows(workspace, result, "cluster, cluster_size")
        assert [row[0] for row in rows] == expected
        assert [row[1] for row in rows] == [expected.count(n) for n in expected]

    @pytest.mark.parametrize(
        "pattern", ["", "T*", "T*******X", "TTTTTTTTTT", "٣********"]
    )
    def test_wrong_patterns(
        self, squares: Vector, context: RunContext, pattern: str
    ) -> None:
        with pytest.raises(ToolError, match="nine characters"):
            tools.cluster_by_relation(
                squares, relation="own pattern", pattern=pattern, context=context
            )

    @pytest.mark.parametrize("pattern", ["*********", "F********", "**T**T***"])
    def test_patterns_of_features_that_are_apart(
        self, squares: Vector, context: RunContext, pattern: str
    ) -> None:
        with pytest.raises(ToolError, match="features that are apart"):
            tools.cluster_by_relation(
                squares, relation="own pattern", pattern=pattern, context=context
            )

    def test_wide_layers(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        """Nothing is measured, so countries of a whole continent are possible."""
        boxes = [
            f"POLYGON(({x} 40,{x + 20} 40,{x + 20} 50,{x} 50,{x} 40))"
            for x in (-40, -20, 0, 60)
        ]
        layer = make_vector(*boxes, "POLYGON EMPTY", srid=4326)
        result = tools.cluster_by_relation(layer, context=context)
        assert read_rows(workspace, result, "cluster") == [(1,), (1,), (1,), (2,)]


# --- links


def shortest_tree(places: np.ndarray) -> float:
    """Return the length of the shortest tree, growing it from the first place."""
    away = np.linalg.norm(places[:, None] - places[None], axis=2)
    inside, total = {0}, 0.0
    while len(inside) < len(places):
        length, new = min(
            (away[a, b], b)
            for a in inside
            for b in range(len(places))
            if b not in inside
        )
        inside.add(new)
        total += length
    return total


class TestTree:
    @pytest.mark.parametrize(
        "places",
        [
            np.random.default_rng(1).uniform(0, 1000, (40, 2)),
            np.array(list(itertools.product(range(5), range(4)))) * 7.0,
            np.array([(i * i, 3 * i * i) for i in range(6)]),
            [(0, 0), (5, 1)],
            [(0, 0), (5, 0), (0, 1)],
        ],
        ids=["random", "grid", "one line", "two", "three"],
    )
    def test_like_a_slow_version(
        self,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
        places: Any,
    ) -> None:
        places = np.round(np.asarray(places, float), 3)
        result = tools.minimum_spanning_tree(
            make_vector(*points(places)), context=context
        )
        rows = read_rows(workspace, result, "from_id, to_id, distance, ST_Length(geom)")
        assert len(rows) == len(places) - 1
        assert sum(row[2] for row in rows) == pytest.approx(shortest_tree(places))
        reached = {1}
        for _ in rows:
            reached |= {b for a, b, *_ in rows if a in reached}
            reached |= {a for a, b, *_ in rows if b in reached}
        assert reached == set(range(1, len(places) + 1))
        for one, two, length, drawn in rows:
            assert one < two
            assert length == pytest.approx(math.dist(places[one - 1], places[two - 1]))
            assert drawn == pytest.approx(length)

    def test_same_places_and_longest_link(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(*points([(0, 0), (0, 0), (3, 4), (100, 0), (3, 4)]))
        result = tools.minimum_spanning_tree(layer, context=context)
        columns = "from_id, to_id, distance"
        assert read_rows(workspace, result, columns) == approx(
            [(1, 3, 5), (3, 4, math.hypot(97, 4))]
        )
        assert "2 features are at the same place" in log(context)
        result = tools.minimum_spanning_tree(layer, maximum_distance=5, context=context)
        assert read_rows(workspace, result, columns) == [(1, 3, 5)]
        with pytest.raises(ToolError, match="longer than the maximum"):
            tools.minimum_spanning_tree(layer, maximum_distance=4, context=context)
        same = dataclasses.replace(layer, fids=(1, 2))
        with pytest.raises(ToolError, match="at different places"):
            tools.minimum_spanning_tree(same, context=context)

    def test_in_degrees(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        """A step to the east is half as long as one to the north there."""
        layer = make_vector(
            "POINT(15 60)", "POINT(15.01 60)", "POINT(15 60.007)", srid=4326
        )
        result = tools.minimum_spanning_tree(layer, context=context)
        assert result.srid == 4326
        rows = read_rows(workspace, result, "from_id, to_id, distance")
        assert [row[:2] for row in rows] == [(1, 2), (1, 3)]
        assert rows[0][2] == pytest.approx(558, rel=2e-3)


# --- hierarchy


def merge_slowly(places: np.ndarray, method: str, clusters: int) -> set[Any]:
    """Join the two closest groups again and again, all distances anew each time."""
    groups = [[i] for i in range(len(places))]

    def apart(a: list[int], b: list[int]) -> float:
        one, two = places[a], places[b]
        if method == "ward":
            size = 2 * len(a) * len(b) / (len(a) + len(b))
            return math.sqrt(size) * float(np.linalg.norm(one.mean(0) - two.mean(0)))
        away = np.linalg.norm(one[:, None] - two[None], axis=2)
        return float(
            {"average": away.mean(), "complete": away.max()}.get(method, away.min())
        )

    while len(groups) > clusters:
        a, b = min(
            itertools.combinations(range(len(groups)), 2),
            key=lambda pair: apart(groups[pair[0]], groups[pair[1]]),
        )
        groups[a] += groups.pop(b)
    return {tuple(sorted(group)) for group in groups}


@pytest.mark.parametrize("method", ["ward", "average", "complete", "single"])
def test_hierarchy_like_a_slow_version(
    make_vector: MakeVector, context: RunContext, workspace: Workspace, method: str
) -> None:
    places = np.random.default_rng(9).uniform(0, 100, (25, 2)).round(2)
    layer = make_vector(*points(places))
    for clusters in (1, 4, 25):
        result = tools.hierarchical_clustering(
            layer, method=method, clusters=clusters, context=context
        )
        labels = [row[0] for row in read_rows(workspace, result, "cluster")]
        assert partition(labels) == merge_slowly(places, method, clusters)
    result = tools.hierarchical_clustering(
        layer, method=method, distance=30, context=context
    )
    labels = np.array([row[0] for row in read_rows(workspace, result, "cluster")])
    heights = squareform(cophenet(linkage(places, method)))
    assert ((labels[:, None] == labels[None]) == (heights <= 30)).all()


def test_hierarchy_of_values(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    """Values from 1 to 6, with a gap after the third."""
    layer = make_vector(*points([(0, 0), (900, 0), (3, 0), (5, 0), (901, 3), (7, 7)]))
    layer = with_values(
        workspace, layer, "double precision", [1, 1.1, 1.2, 9, 9.1, None], 'a "b", %s'
    )
    result = tools.hierarchical_clustering(
        layer,
        compare_by="fields",
        fields='"a ""b"", %s"',
        clusters=2,
        context=context,
    )
    assert read_rows(workspace, result, "cluster, cluster_size") == [
        *[(1, 3)] * 3,
        *[(2, 2)] * 2,
        (None, None),
    ]
    by_place = tools.hierarchical_clustering(layer, clusters=2, context=context)
    assert [r[0] for r in read_rows(workspace, by_place, "cluster")] == [
        1,
        2,
        1,
        1,
        2,
        1,
    ]
    with pytest.raises(ToolError, match="does not hold numbers"):
        tools.hierarchical_clustering(
            layer, compare_by="fields", fields="name", context=context
        )
    with pytest.raises(ToolError, match="too few for 7 clusters"):
        tools.hierarchical_clustering(layer, clusters=7, context=context)
    with pytest.raises(ToolError, match="At least two"):
        tools.hierarchical_clustering(
            dataclasses.replace(layer, fids=(1,)), context=context
        )


# --- values


def test_k_means_on_values(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    """Three groups by value; the field with large numbers does not decide alone."""
    small = [0, 0.1, 0.2, 5, 5.1, 5.2, 5.3, 0, 0.1, None]
    large = [1e6, 1.1e6, 1e6, 1e6, 1.1e6, 1e6, 1.2e6, 9e6, 9.1e6, 1e6]
    layer = make_vector(*points([(i, 0) for i in range(10)]))
    layer = with_values(workspace, layer, "double precision", small, "small")
    layer = with_values(workspace, layer, "double precision", large, "large")
    settings: dict[str, Any] = {"fields": "small, large", "context": context}
    result = tools.k_means_on_attributes(layer, clusters=3, seed=1, **settings)
    rows = read_rows(workspace, result, "cluster, cluster_size, distance_to_centre")
    assert [row[:2] for row in rows] == [
        *[(2, 3)] * 3,
        *[(1, 4)] * 4,
        *[(3, 2)] * 2,
        (None, None),
    ]
    # The distance is in standard deviations of the rows that are used.
    x = np.array([small[:9], large[:9]], float).T
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    centre = x[7:9].mean(axis=0)
    assert rows[7][2] == pytest.approx(np.linalg.norm(x[7] - centre))
    filled = tools.k_means_on_attributes(
        layer, clusters=3, seed=1, missing="fill in", **settings
    )
    assert read_rows(workspace, filled, "cluster")[9][0] is not None
    table = tools.k_means_on_attributes(layer, clusters=1, **settings)
    assert {row[0] for row in read_rows(workspace, table, "cluster")} == {1, None}
    with pytest.raises(ToolError, match="too few for 11 clusters"):
        tools.k_means_on_attributes(layer, clusters=11, **settings)


def test_k_means_with_equal_rows(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(*points([(i, 0) for i in range(6)]))
    layer = with_values(workspace, layer, "text", list("aabbab"), "kind")
    result = tools.k_means_on_attributes(
        layer, clusters=4, fields="kind", context=context
    )
    rows = read_rows(workspace, result, "cluster, distance_to_centre")
    assert [row[0] for row in rows] == [1, 1, 2, 2, 1, 2]
    assert all(row[1] == pytest.approx(0, abs=1e-9) for row in rows)
    assert "only 2 different rows" in log(context)


# --- space and time


@pytest.mark.parametrize("least", [1, 3, 5])
def test_space_and_time_like_another_library(least: int) -> None:
    rng = np.random.default_rng(least)
    xy = rng.uniform(0, 100, (150, 2))
    when = rng.uniform(0, 50, 150)
    away = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    apart = np.where(np.abs(when[:, None] - when[None]) <= 6, away, 1e9)
    found = DBSCAN(eps=12, min_samples=least, metric="precomputed").fit(apart)
    labels = fg.space_time_groups(xy, when, 12, 6, least, 10**6)
    core = np.zeros(150, bool)
    core[found.core_sample_indices_] = True
    assert partition(labels[core]) == partition(found.labels_[core])
    np.testing.assert_array_equal(labels < 0, found.labels_ < 0)
    # Events at the edge are with their nearest dense one.
    for event in np.flatnonzero((labels >= 0) & ~core):
        near = np.where(core, apart[event], np.inf)
        assert labels[event] == labels[near.argmin()]


def test_space_time_clusters(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(
        *points([(0, 0), (5, 0), (0, 5), (1, 1), (2, 2), (900, 0), (0, 0)])
    )
    days = ["2026-01-01", "2026-01-02", "2026-01-02", "2026-03-05", "2026-03-05"]
    layer = with_values(workspace, layer, "date", [*days, "2026-01-01", None], "day")
    settings: dict[str, Any] = {
        "distance": 6,
        "minimum_features": 3,
        "context": context,
    }
    result = tools.space_time_dbscan(layer, time_field="day", **settings)
    columns = "cluster, cluster_size"
    assert read_rows(workspace, result, columns) == [(1, 3)] * 3 + [(None, None)] * 4
    assert "1 features have no time" in log(context)
    settings["minimum_features"] = 2
    result = tools.space_time_dbscan(layer, time_field="day", **settings)
    rows = read_rows(workspace, result, "cluster")
    assert [row[0] for row in rows] == [1, 1, 1, 2, 2, None, None]
    result = tools.space_time_dbscan(
        layer, time_field="day", time_distance=100, **settings
    )
    assert [r[0] for r in read_rows(workspace, result, "cluster")][:5] == [1] * 5
    # Two days apart by date, but one hour by time.
    times = ["2026-01-01 23:30", "2026-01-02 00:30", *["2027-01-01"] * 5]
    layer = with_values(workspace, layer, "timestamp", times, "moment")
    result = tools.space_time_dbscan(
        layer, time_field="moment", time_distance=1 / 24, **settings
    )
    rows = read_rows(workspace, result, "cluster")
    assert rows[0] == rows[1] != rows[2]
    result = tools.space_time_dbscan(layer, time_field="value", **settings)
    # The numbers of the features are the time. 2 and 3 are too far apart.
    rows = read_rows(workspace, result, "cluster")
    assert [row[0] for row in rows][:5] == [2, 2, 1, 1, 1]
    with pytest.raises(ToolError, match="does not hold dates"):
        tools.space_time_dbscan(layer, time_field="name", **settings)


def test_too_many_pairs() -> None:
    with pytest.raises(ToolError, match="too many features within"):
        fg.space_time_groups(np.zeros((50, 2)), np.zeros(50), 1, 1, 2, 1000)


# --- events


class TestEvents:
    @pytest.fixture
    def layer(self, make_vector: MakeVector, workspace: Workspace) -> Vector:
        places = points([(0, 0), (8, 0), (0, 0), (0, 0), (15, 0), (500, 0)])
        layer = make_vector(*places, "MULTIPOINT((500 0),(8 0))", "POINT EMPTY")
        return with_values(workspace, layer, "text", [*"abaaaab", None], "g")

    def test_same_place(
        self, layer: Vector, context: RunContext, workspace: Workspace
    ) -> None:
        result = tools.collect_events(layer, context=context)
        columns = "count, ST_X(ST_GeometryN(geom, 1))"
        assert read_rows(workspace, result, columns) == [
            (3, 0),
            (2, 8),
            (1, 15),
            (2, 500),
        ]
        assert "4 places" in log(context)
        result = tools.collect_events(layer, group_field="g", context=context)
        # Values by feature: a b a a a a b; the last one has two points.
        assert sorted(read_rows(workspace, result, f"g, {columns}")) == [
            *[("a", 1, 15), ("a", 1, 500), ("a", 3, 0)],
            *[("b", 1, 500), ("b", 2, 8)],
        ]

    def test_near_places(
        self, layer: Vector, context: RunContext, workspace: Workspace
    ) -> None:
        columns = "count, ST_X(ST_GeometryN(geom, 1))"
        result = tools.collect_events(layer, distance=7.5, context=context)
        # 8 and 15 are together, with 8 twice.
        assert read_rows(workspace, result, columns) == approx(
            [(3, 0), (3, 31 / 3), (2, 500)]
        )
        result = tools.collect_events(layer, distance=8, context=context)
        assert read_rows(workspace, result, columns) == approx([(6, 31 / 6), (2, 500)])

    def test_wrong_layers(self, make_vector: MakeVector, context: RunContext) -> None:
        with pytest.raises(ToolError, match="not a point layer"):
            tools.collect_events(make_vector(cell(0, 0)), context=context)
        with pytest.raises(ToolError, match="has no features"):
            tools.collect_events(make_vector("POINT EMPTY"), context=context)
