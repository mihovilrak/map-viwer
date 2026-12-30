"""Integration: groups, unusual rows and fewer dimensions."""

from __future__ import annotations

import collections
import dataclasses
import itertools
from typing import Any

import numpy as np
import pytest
from learning_data import column_types, messages, read, table_of
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library import _samples as s
from mapviewer.library import data_clusters as d
from mapviewer.postgis import Workspace
from psycopg import sql
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

pytestmark = pytest.mark.integration
library.load()


def same_groups(one: Any, other: Any) -> bool:
    """Whether two lists divide the rows in the same way, whatever the numbers are."""
    pairs = set(zip(one, other, strict=True))
    return len(pairs) == len(set(one)) == len(set(other))


def clouds(*sizes: int, spread: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Groups of points on a circle with a radius of 10, and their numbers."""
    random = np.random.default_rng(7)
    truth = np.repeat(np.arange(len(sizes)), sizes)
    angle = truth * 2 * np.pi / len(sizes)
    centres = 10 * np.column_stack([np.cos(angle), np.sin(angle)])
    return centres + random.normal(0, spread, (len(truth), 2)), truth


def layer_of(ws: Workspace, places: np.ndarray, **more: Any) -> Vector:
    """A point layer; the places are metres from a corner."""
    table = table_of(ws, px=places[:, 0] + 500_000, py=places[:, 1] + 5_000_000, **more)
    return ws.create_vector(
        sql.SQL(
            "SELECT t.*, ST_SetSRID(ST_MakePoint(px, py), 3765) AS geom FROM {} AS t"
        ).format(ws.relation(table)),
        srid=3765,
        name="places",
        keep_empty=True,
    )


def test_numbers_by_size() -> None:
    assert s.by_size(np.array([5, 5, 2, -1, 2, 7, 2])).tolist() == [2, 2, 1, 0, 1, 3, 1]
    assert s.by_size(np.array([3, 1])).tolist() == [1, 2]
    assert s.by_size(np.array([-1])).tolist() == [0]


# --- Gaussian mixture


@pytest.mark.parametrize(
    "shape", ["any", "the same for all", "along the fields", "round"]
)
def test_mixture(shape: str, workspace: Workspace, context: RunContext) -> None:
    x, truth = clouds(12, 30, 20)
    table = table_of(workspace, a=x[:, 0], b=x[:, 1] * 1000, cluster=["old"] * 62)
    result = tools.gaussian_mixture_clusters(
        table,
        fields="a, b",
        shape=shape,
        all_probabilities=True,
        seed=1,
        context=context,
    )
    names = ["cluster_2", "cluster_probability", *(f"p_cluster_{i}" for i in (1, 2, 3))]
    rows = read(workspace, result, *names)
    number = [row[0] for row in rows]
    assert same_groups(number, truth)
    # The largest group is number 1.
    assert collections.Counter(number) == {1: 30, 2: 20, 3: 12}
    for own, best, *shares in rows:
        assert sum(shares) == pytest.approx(1)
        assert shares[own - 1] == best == max(shares) > 0.99
    assert "Rows in each group: 30, 20, 12" in messages(context)


def test_shapes_of_clouds(workspace: Workspace, context: RunContext) -> None:
    """Two long clouds side by side can only be told apart if clouds can be long."""
    random = np.random.default_rng(2)
    long = random.uniform(-10, 10, 120)
    side = np.repeat([0, 1], 60)
    table = table_of(workspace, a=long, b=side * 1.0 + random.normal(0, 0.05, 120))
    found = {}
    for shape in ("any", "round"):
        result = tools.gaussian_mixture_clusters(
            table, clusters=2, shape=shape, seed=1, context=context
        )
        found[shape] = same_groups(read(workspace, result, "cluster"), side)
    assert found == {"any": True, "round": False}


def test_mixture_with_gaps_and_few_rows(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, a=[0.0, 0.1, 9, 9.1, None], b=[1.0, 1, 1, 1, 1])
    for missing, last in (("leave out", None), ("fill in", True)):
        result = tools.gaussian_mixture_clusters(
            table, clusters=2, missing=missing, seed=1, context=context
        )
        found = read(workspace, result, "cluster")
        assert same_groups(found[:4], [0, 0, 1, 1])
        assert (found[4] is not None) == (last is True)
    with pytest.raises(ToolError, match="4 rows are too few for 5"):
        tools.gaussian_mixture_clusters(table, clusters=5, context=context)
    empty = dataclasses.replace(table, fids=())
    with pytest.raises(ToolError, match="has no rows"):
        tools.gaussian_mixture_clusters(empty, fields="a", context=context)
    hollow = dataclasses.replace(table, fids=(5,))
    with pytest.raises(ToolError, match="No row has values"):
        tools.gaussian_mixture_clusters(hollow, fields="a", context=context)


# --- places


def village() -> tuple[np.ndarray, np.ndarray]:
    """A dense town, a loose village and three lonely houses."""
    random = np.random.default_rng(3)
    town = random.normal(0, 10, (60, 2))
    loose = random.normal(0, 100, (25, 2)) + np.array([3000, 0])
    alone = np.array([[1200, 3000], [-4000, 100], [9000, 9000]])
    truth = np.repeat([1, 2, 0], [60, 25, 3])
    return np.concatenate([town, loose, alone]), truth


def test_hdbscan(workspace: Workspace, context: RunContext) -> None:
    places, truth = village()
    layer = layer_of(workspace, places, cluster=[7] * len(truth))
    result = tools.hdbscan_clustering(layer, smallest_cluster=12, context=context)
    assert isinstance(result, Vector)
    rows = read(workspace, result, "cluster_2", "cluster_size", "cluster_strength")
    found = np.array([row[0] or 0 for row in rows])
    assert (found[truth == 0] == 0).all()
    # A few houses at the edge can be left out, but none is in the wrong group.
    for number in (1, 2):
        members = found[truth == number]
        assert set(members) <= {0, number}
        assert np.mean(members == number) > 0.75
        assert {row[1] for row in rows if row[0] == number} == {(found == number).sum()}
    for number, _, strength in rows:
        assert (strength is None) == (number is None)
        assert strength is None or 0 <= strength <= 1
    assert "2 clusters" in messages(context)
    assert read(workspace, result, "cluster") == [7] * len(truth)


def test_settings_of_hdbscan(workspace: Workspace, context: RunContext) -> None:
    """Four groups in two pairs: the pairs, or each group for itself."""
    random = np.random.default_rng(3)
    centres = np.array([[0, 0], [22, 0], [2000, 0], [2022, 0]])
    truth = np.repeat(np.arange(4), 20)
    layer = layer_of(workspace, centres[truth] + random.normal(0, 4, (80, 2)))

    def found(**settings: Any) -> list[int]:
        result = tools.hdbscan_clustering(
            layer, smallest_cluster=10, context=context, **settings
        )
        return [v or 0 for v in read(workspace, result, "cluster")]

    # Without the choice, the two pairs hold together over the widest range.
    assert same_groups(found(caution=10), truth // 2)
    small = found(caution=3, prefer="small clusters")
    assert len(set(small) - {0}) >= 4
    for number in set(small) - {0}:
        assert len({t for t, v in zip(truth, small, strict=True) if v == number}) == 1
    assert found(caution=60).count(0) >= found(caution=3).count(0)
    with pytest.raises(ToolError, match="only 80 features"):
        found(caution=81)
    with pytest.raises(ToolError, match="fewer than the smallest cluster"):
        tools.hdbscan_clustering(layer, smallest_cluster=81, context=context)


def test_optics(workspace: Workspace, context: RunContext) -> None:
    """Two streets of houses 10 m apart, far from each other, and one house alone."""
    places = np.array(
        [(10.0 * i, 0) for i in range(8)]
        + [(5000 + 10.0 * i, 0) for i in range(6)]
        + [(0, 9000.0)]
    )
    truth = [1] * 8 + [2] * 6 + [None]
    layer = layer_of(workspace, places)
    settings = {"minimum_features": 3, "method": "distance", "distance": 25}
    result = tools.optics_clustering(layer, context=context, **settings)
    names = ["cluster", "cluster_size", "cluster_order", "reachability"]
    rows = read(workspace, result, *names)
    assert [row[0] for row in rows] == truth
    assert [row[1] for row in rows] == [8] * 8 + [6] * 6 + [None]
    assert sorted(row[2] for row in rows) == list(range(1, 16))
    first = min(rows, key=lambda row: row[2])
    assert first[3] is None
    # Three houses within 10 m, except at the ends, where it is 20 m.
    known = [row[3] for row in rows if row[3] is not None]
    assert set(np.round(known, 6)) <= {10, 20}
    assert rows[-1][3] is None
    steep = tools.optics_clustering(layer, minimum_features=3, context=context)
    found = read(workspace, steep, "cluster", "reachability")
    assert found[-1][1] > 4000
    assert len({v for v, _ in found[:8]}) <= 3
    assert {v for v, _ in found[:8]}.isdisjoint({v for v, _ in found[8:14]} - {None})
    with pytest.raises(ToolError, match="Enter a distance"):
        tools.optics_clustering(layer, method="distance", context=context)
    with pytest.raises(ToolError, match="too few"):
        tools.optics_clustering(layer, minimum_features=16, context=context)


def test_steepness(workspace: Workspace, context: RunContext) -> None:
    places, _ = village()
    layer = layer_of(workspace, places)
    counts = []
    for steepness in (0.01, 0.9):
        result = tools.optics_clustering(layer, steepness=steepness, context=context)
        counts.append(len(set(read(workspace, result, "cluster")) - {None}))
    assert counts[0] > counts[1]


@pytest.mark.parametrize("tool", ["hdbscan_clustering", "optics_clustering"])
def test_layers_without_places(
    tool: str, workspace: Workspace, context: RunContext
) -> None:
    layer = layer_of(workspace, np.array([[1.0, 1]] * 7))
    with workspace.connection() as conn:
        conn.execute(
            sql.SQL("UPDATE {} SET geom = NULL WHERE fid = 7").format(
                workspace.relation(layer)
            )
        )
    # All at the same place: a result, whatever it is, without an error.
    result = tools[tool](layer, context=context)
    assert len(read(workspace, result, "cluster")) == 7
    assert read(workspace, result, "cluster")[-1] is None
    none = dataclasses.replace(layer, fids=(7,))
    with pytest.raises(ToolError, match="no features with a geometry"):
        tools[tool](none, context=context)


# --- regions


def squares(ws: Workspace, values: list[list[Any]], **more: Any) -> Vector:
    """A layer of squares of 10 m that touch each other."""
    items = [
        (sql.Literal(10 * x), sql.Literal(-10 * y), sql.Literal(v))
        for y, row in enumerate(values)
        for x, v in enumerate(row)
    ]
    return ws.create_vector(
        sql.SQL(
            "SELECT v::float8 AS v, ST_MakeEnvelope(x, y, x + 10, y + 10, 3765) AS geom"
            " FROM (VALUES {}) AS s(x, y, v)"
        ).format(sql.SQL(", ").join(sql.SQL("({}, {}, {})").format(*i) for i in items)),
        srid=3765,
        name="squares",
    )


def test_regions(workspace: Workspace, context: RunContext) -> None:
    """The 1 on the right has the value of the left, but no connection to it."""
    layer = squares(workspace, [[1, 1, 9, 1], [1, 1, 9, 9], [1, None, 9, 9]])
    result = tools.regions_of_similar_neighbours(layer, regions=3, context=context)
    found = read(workspace, result, "region", "region_size")
    a, b, c, none = (1, 5), (2, 5), (3, 1), (None, None)
    assert found == [a, a, b, c, a, a, b, b, a, none, b, b]
    assert "features in each: 5, 5, 1" in messages(context)


def test_islands_stay_apart(workspace: Workspace, context: RunContext) -> None:
    layer = layer_of(workspace, np.array([[0.0, 0], [1, 0], [100, 0]]), v=[1, 1, 1])
    result = tools.regions_of_similar_neighbours(
        layer, regions=1, fields="v", context=context
    )
    assert read(workspace, result, "region") == [1, 2, 3]
    assert "3 groups of features without a connection" in messages(context)
    result = tools.regions_of_similar_neighbours(
        layer, regions=1, fields="v", neighbours="nearest", context=context
    )
    assert read(workspace, result, "region") == [1, 1, 1]
    with pytest.raises(ToolError, match="too few for that many regions"):
        tools.regions_of_similar_neighbours(
            layer, regions=4, fields="v", context=context
        )


def test_nearest_neighbours_of_regions(
    workspace: Workspace, context: RunContext
) -> None:
    """On a line of points, each is connected to the next ones only."""
    places = np.array([[10.0 * i, 0] for i in range(8)])
    layer = layer_of(workspace, places, v=[0, 0, 0, 5, 5, 0, 0, 0])
    for nearest, regions in ((1, 3), (7, 2)):
        result = tools.regions_of_similar_neighbours(
            layer,
            regions=regions,
            fields="v",
            neighbours="nearest",
            nearest=nearest,
            context=context,
        )
        found = read(workspace, result, "region")
        if nearest == 7:
            assert same_groups(found, [0, 0, 0, 5, 5, 0, 0, 0])
        else:
            assert len(set(found)) >= 3
            assert found[0] != found[-1]


@pytest.mark.parametrize("count", [1, 2, 5, 11, 40])
def test_joining_is_the_same_as_in_scikit_learn(count: int) -> None:
    random = np.random.default_rng(count)
    values = random.normal(size=(40, 3))
    side = np.arange(40).reshape(5, 8)
    pairs = np.concatenate(
        [
            np.column_stack([side[:, :-1].ravel(), side[:, 1:].ravel()]),
            np.column_stack([side[:-1].ravel(), side[1:].ravel()]),
        ]
    )
    graph = np.zeros((40, 40))
    graph[pairs[:, 0], pairs[:, 1]] = graph[pairs[:, 1], pairs[:, 0]] = 1
    wanted = AgglomerativeClustering(count, connectivity=graph).fit(values).labels_
    assert same_groups(d.join_regions(values, pairs, count), wanted)


# --- number of clusters


def test_number_of_clusters(workspace: Workspace, context: RunContext) -> None:
    x, _ = clouds(15, 15, 15, 15)
    table = table_of(workspace, a=x[:, 0], b=x[:, 1])
    report = tools.find_number_of_clusters(table, most=7, seed=1, context=context)
    assert report.values["Suggested number"] == 4
    assert report.values["Silhouette"] > 0.9
    lines = report.tables[0].rows
    assert [line[0] for line in lines] == list(range(2, 8))
    assert min(lines, key=lambda line: line[2])[0] == 4
    spread = [line[3] for line in lines]
    assert all(a > b for a, b in itertools.pairwise(spread))
    few = table_of(workspace, a=[1.0, 1, 2, 3, 3])
    report = tools.find_number_of_clusters(few, context=context)
    assert [line[0] for line in report.tables[0].rows] == [2]
    with pytest.raises(ToolError, match="three different rows"):
        tools.find_number_of_clusters(
            table_of(workspace, a=[1.0, 2, 2, 1]), context=context
        )


def test_scores_from_some_rows(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = np.array([0] * 98 + [1] * 2)
    chosen = d._of_each(labels, 10, 1)
    assert len(chosen) in (10, 11, 12)
    assert (labels[chosen] == 1).sum() == 2


# --- unusual rows


@pytest.fixture
def odd_rows(workspace: Workspace) -> Table:
    """Height and weight belong together; two rows are wrong and one is not complete."""
    random = np.random.default_rng(1)
    height = random.normal(170, 10, 97)
    weight = height - 100 + random.normal(0, 2, 97)
    return table_of(
        workspace,
        height=[*height, 250.0, 150.0, None],
        weight=[*weight, 70.0, 140.0, 80.0],
        anomaly=["x"] * 100,
    )


def test_anomalies(odd_rows: Table, workspace: Workspace, context: RunContext) -> None:
    result = tools.detect_anomalies(
        odd_rows, fields="height, weight", share=0.02, seed=1, context=context
    )
    rows = read(workspace, result, "anomaly_score", "anomaly_2")
    scores = [row[0] for row in rows[:99]]
    assert rows[99] == (None, None)
    assert np.argsort(scores)[-2:].tolist() in ([98, 97], [97, 98])
    assert [i for i, row in enumerate(rows) if row[1]] == [97, 98]
    assert all(0 <= score <= 1 for score in scores)
    assert np.median(scores) < 0.5 < scores[97]
    again = tools.detect_anomalies(
        odd_rows, fields="height, weight", share=0.02, seed=1, context=context
    )
    assert read(workspace, again, "anomaly_score", "anomaly_2") == rows
    more = tools.detect_anomalies(
        odd_rows, fields="height, weight", share=0.2, seed=1, context=context
    )
    assert sum(v is True for v in read(workspace, more, "anomaly_2")) == 20


def test_local_outliers(workspace: Workspace, context: RunContext) -> None:
    """A value between a tight and a wide group is only unusual for the tight one."""
    random = np.random.default_rng(1)
    x = np.concatenate(
        [random.normal(0, 0.1, (40, 2)), random.normal(20, 4, (40, 2)), [[1.5, 1.5]]]
    )
    table = table_of(workspace, a=x[:, 0], b=x[:, 1])
    result = tools.detect_local_outliers(
        table, neighbours=10, share=0.01, context=context
    )
    rows = read(workspace, result, "outlier_score", "outlier")
    direct = LocalOutlierFactor(10).fit(StandardScaler().fit_transform(x))
    np.testing.assert_allclose(
        [row[0] for row in rows], -direct.negative_outlier_factor_
    )
    assert [i for i, row in enumerate(rows) if row[1]] == [80]
    assert rows[80][0] > 5
    few = tools.detect_local_outliers(
        dataclasses.replace(table, fids=(1, 2, 3, 4)), context=context
    )
    assert len(read(workspace, few, "outlier")) == 4
    assert "only 3 other rows" in messages(context)


def test_nothing_unusual(workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, a=[1.0] * 30)
    result = tools.detect_anomalies(table, context=context)
    assert read(workspace, result, "anomaly") == [False] * 30
    result = tools.detect_local_outliers(table, neighbours=5, context=context)
    assert read(workspace, result, "outlier") == [False] * 30
    for tool, count in (("detect_anomalies", 1), ("detect_local_outliers", 2)):
        with pytest.raises(ToolError, match="rows are needed"):
            tools[tool](
                dataclasses.replace(table, fids=tuple(range(1, count + 1))),
                context=context,
            )


def test_unusual_categories(workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, kind=["a", "b"] * 20 + ["c"], code=[1, 2] * 20 + [1])
    result = tools.detect_anomalies(
        table, category_fields="code", share=0.01, seed=1, context=context
    )
    assert read(workspace, result, "anomaly") == [False] * 40 + [True]


# --- fewer dimensions


def test_two_dimensions(workspace: Workspace, context: RunContext) -> None:
    """Groups in five dimensions are still groups in two."""
    random = np.random.default_rng(1)
    truth = np.repeat([0, 1, 2], 15)
    x = random.normal(size=(3, 5))[truth] * 10 + random.normal(0, 0.3, (45, 5))
    table = table_of(workspace, **{f"f{i}": x[:, i] for i in range(5)})
    result = tools.reduce_to_two_dimensions(
        table, neighbours=8, seed=1, context=context
    )
    found = np.array(read(workspace, result, "axis_1", "axis_2"))
    distances = np.linalg.norm(found[:, None] - found[None], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert (truth[distances.argmin(axis=1)] == truth).all()
    again = tools.reduce_to_two_dimensions(table, neighbours=8, seed=1, context=context)
    np.testing.assert_array_equal(read(workspace, again, "axis_1", "axis_2"), found)
    wider = tools.reduce_to_two_dimensions(
        table, neighbours=14, seed=1, context=context
    )
    assert not np.allclose(read(workspace, wider, "axis_1", "axis_2"), found)
    few = dataclasses.replace(table, fids=(1, 2, 20, 21, 40))
    result = tools.reduce_to_two_dimensions(few, seed=1, context=context)
    assert len(read(workspace, result, "axis_1")) == 5
    assert "Only about 1.33 neighbours" in messages(context)
    with pytest.raises(ToolError, match="At least four rows"):
        tools.reduce_to_two_dimensions(
            dataclasses.replace(table, fids=(1, 2, 3)), context=context
        )
    with pytest.raises(ToolError, match="At least two fields"):
        tools.reduce_to_two_dimensions(table, fields="f1", context=context)


def test_parts(workspace: Workspace, context: RunContext) -> None:
    """Rows mixed from 60 % field and 40 % forest, or from pure town."""
    mixture = np.array([[0.6, 0.4, 0], [0, 0, 1]])
    amounts = np.array([[10.0, 0], [20, 0], [0, 5], [10, 5], [0, 0]])
    x = amounts @ mixture
    table = table_of(
        workspace, field=[*x[:, 0], None], forest=[*x[:, 1], 1.0], town=[*x[:, 2], 1.0]
    )
    result = tools.factorize_into_parts(table, parts=2, seed=1, context=context)
    np.testing.assert_allclose(
        np.array(read(workspace, result["parts"], "field", "forest", "town"), float),
        mixture,
        atol=1e-3,
    )
    found = read(workspace, result["result"], "part_1", "part_2")
    np.testing.assert_allclose(np.array(found[:5], float), amounts, atol=0.02)
    assert found[5] == (None, None)
    assert read(workspace, result["parts"], "part") == [1, 2]
    assert "explain 100.0% of the values" in messages(context)

    scaled = tools.factorize_into_parts(
        table, parts=2, same_weight=True, seed=1, context=context
    )
    highest = x.max(axis=0)
    wanted = mixture / highest
    wanted /= wanted.sum(axis=1, keepdims=True)
    shares = np.array(read(workspace, scaled["parts"], "field", "forest", "town"))
    np.testing.assert_allclose(shares, wanted, atol=1e-3)
    assert column_types(workspace, result["result"])["part_1"] == "double precision"


def test_parts_that_are_not_possible(workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, a=[1.0, 2, 3], b=[1.0, -1, 0], zero=[0.0, 0, 0])
    for settings, match in (
        ({"fields": "a, b", "parts": 1}, '"b" has negative'),
        ({"fields": "a, zero", "parts": 3}, "at most 2 parts"),
        ({"fields": "zero", "parts": 1}, "All values are 0"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.factorize_into_parts(table, context=context, **settings)
