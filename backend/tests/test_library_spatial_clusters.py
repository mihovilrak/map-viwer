"""Integration: clusters of features."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Matrix = np.ndarray[Any, Any]
SETTINGS: dict[str, dict[str, Any]] = {
    "dbscan_clustering": {"distance": 3, "minimum_features": 2},
    "k_means_clustering": {"clusters": 2},
    "cluster_within_distance": {"distance": 3},
}


def points(*xy: tuple[float, float]) -> list[str]:
    return [f"POINT({x!r} {y!r})" for x, y in xy]


def run(ws: Workspace, statement: str, layer: Vector) -> None:
    """Change a test layer; ``{}`` is its table."""
    text: Any = statement
    with ws.connection() as conn:
        conn.execute(sql.SQL(text).format(ws.relation(layer)))


def messages(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def random_places() -> tuple[Matrix, Matrix]:
    """Return points in loose groups, and the distances between them."""
    random = np.random.default_rng(11)
    centres = random.uniform(0, 1000, (8, 2))
    xy = np.concatenate(
        [
            centres[random.integers(0, 8, 160)] + random.normal(0, 25, (160, 2)),
            random.uniform(0, 1000, (60, 2)),
        ]
    )
    away = xy[:, None, :] - xy[None, :, :]
    return xy, np.hypot(away[..., 0], away[..., 1])


def connected(linked: Matrix) -> list[int]:
    """Return a label for each node: the lowest node that it is connected to."""
    labels = np.arange(len(linked))
    while True:
        lowest = np.where(linked, labels[None, :], len(linked)).min(axis=1)
        lowest = np.minimum(lowest, labels)
        if (lowest == labels).all():
            return labels.tolist()
        labels = lowest


def groups(labels: list[Any]) -> set[frozenset[int]]:
    """Return the members of each cluster, whatever its number is."""
    return {
        frozenset(i for i, other in enumerate(labels) if other == label)
        for label in labels
        if label is not None
    }


def test_dbscan_against_all_distances(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    xy, distances = random_places()
    result = tools.dbscan_clustering(
        make_vector(*points(*xy.tolist())),
        distance=30,
        minimum_features=6,
        context=context,
    )
    found = [c for (c,) in read_rows(workspace, result, "cluster")]
    near = distances <= 30
    core = near.sum(axis=1) >= 6
    reached = (near & core[None, :]).any(axis=1)
    assert 0 < reached.sum() < len(xy)
    assert [c is not None for c in found] == reached.tolist()
    labels = connected(near & core[None, :] & core[:, None])
    expected = groups([v if c else None for v, c in zip(labels, core, strict=True)])
    assert len(expected) > 2
    assert groups([v if c else None for v, c in zip(found, core, strict=True)]) == (
        expected
    )
    # A point at the edge has the number of one of the dense points near it.
    for i in np.flatnonzero(reached & ~core):
        assert found[i] in {found[j] for j in np.flatnonzero(near[i] & core)}


def test_within_distance_against_all_distances(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    xy, distances = random_places()
    result = tools.cluster_within_distance(
        make_vector(*points(*xy.tolist())), distance=20, context=context
    )
    rows = read_rows(workspace, result, "cluster, cluster_size")
    expected = groups(connected(distances <= 20))
    assert groups([cluster for cluster, _ in rows]) == expected
    sizes = [size for _, size in sorted(set(rows))]
    assert sizes == sorted((len(group) for group in expected), reverse=True)


def test_k_means_gives_every_point_the_closest_centre(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    xy, _ = random_places()
    result = tools.k_means_clustering(
        make_vector(*points(*xy.tolist())), clusters=6, context=context
    )
    found = np.array([c for (c,) in read_rows(workspace, result, "cluster")])
    assert set(found) == {1, 2, 3, 4, 5, 6}
    centres = np.array([xy[found == c].mean(axis=0) for c in range(1, 7)])
    away = xy[:, None, :] - centres[None, :, :]
    apart = np.hypot(away[..., 0], away[..., 1])
    own = apart[np.arange(len(xy)), found - 1]
    assert own == pytest.approx(apart.min(axis=1))


def test_numbers_and_sizes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The largest cluster is number 1, then the one with the lowest id."""
    layer = make_vector(
        *points((50, 0), (0, 0), (52, 0), (100, 0), (102, 0), (104, 0), (900, 900))
    )
    result = tools.cluster_within_distance(layer, distance=3, context=context)
    columns = "name, cluster, cluster_size"
    assert read_rows(workspace, result, columns) == [
        *[("f1", 2, 2), ("f2", 3, 1), ("f3", 2, 2), ("f4", 1, 3)],
        *[("f5", 1, 3), ("f6", 1, 3), ("f7", 4, 1)],
    ]
    result = tools.dbscan_clustering(
        layer, distance=3, minimum_features=2, context=context
    )
    assert read_rows(workspace, result, columns) == [
        *[("f1", 2, 2), ("f2", None, None), ("f3", 2, 2), ("f4", 1, 3)],
        *[("f5", 1, 3), ("f6", 1, 3), ("f7", None, None)],
    ]
    assert "2 features are in no cluster" in messages(context)


@pytest.mark.parametrize("tool", ["dbscan_clustering", "cluster_within_distance"])
def test_shapes_are_measured_at_their_closest_points(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tool: str
) -> None:
    layer = make_vector(
        "POLYGON((0 0, 100 0, 100 100, 0 100, 0 0))",
        "LINESTRING(102 50, 300 50)",
        "MULTIPOINT((900 900), (302 50))",
        "POINT(310 50)",
    )
    result = tools[tool](layer, context=context, **SETTINGS[tool])
    found = [c for (c,) in read_rows(workspace, result, "cluster")]
    assert found[:3] == [1, 1, 1]
    assert found[3] != 1


@pytest.mark.parametrize("tool", list(SETTINGS))
def test_rows_names_and_selection(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tool: str
) -> None:
    layer = make_vector(*points((0, 0), (1, 0), (2, 0), (90, 0), (91, 0), (92, 0)))
    run(workspace, "UPDATE {} SET geom = NULL WHERE fid = 3", layer)
    run(workspace, "ALTER TABLE {} RENAME COLUMN value TO cluster", layer)
    result = tools[tool](layer, context=context, **SETTINGS[tool])
    assert isinstance(result, Vector)
    assert result.geom_type == "MultiPoint"
    columns = "fid, cluster, cluster_2, cluster_size"
    expected = [
        *[(1, 1, 2, 2), (2, 2, 2, 2), (3, 3, None, None)],
        *[(4, 4, 1, 3), (5, 5, 1, 3), (6, 6, 1, 3)],
    ]
    assert read_rows(workspace, result, columns) == expected
    some = Vector(
        layer.table, "layer", fids=(1, 2, 4), srid=3765, geom_type="MultiPoint"
    )
    result = tools[tool](some, context=context, **SETTINGS[tool])
    rows = read_rows(workspace, result, "fid, cluster_2")
    assert rows[:2] == [(1, 1), (2, 1)]
    assert rows[2][0] == 4
    assert rows[2][1] != 1


def test_metres_and_not_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    # 0.001 degrees are 111 m to the north, but only 79 m to the east here.
    layer = make_vector(
        "POINT(16 45)", "POINT(16.001 45)", "POINT(16 45.001)", srid=4326
    )
    result = tools.cluster_within_distance(layer, distance=100, context=context)
    assert read_rows(workspace, result, "cluster") == [(1,), (1,), (2,)]
    assert result.srid == 4326
    wide = make_vector("POINT(0 0)", "POINT(90 0)", srid=4326)
    with pytest.raises(ToolError, match="too wide"):
        tools.cluster_within_distance(wide, distance=100, context=context)


def test_k_means_with_few_places(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(*points((0, 0), (0, 0), (0, 0), (9, 9)))
    with pytest.raises(ToolError, match="only 4 features"):
        tools.k_means_clustering(layer, clusters=5, context=context)
    result = tools.k_means_clustering(layer, clusters=2, context=context)
    assert read_rows(workspace, result, "cluster") == [(1,), (1,), (1,), (2,)]
    result = tools.k_means_clustering(layer, clusters=4, context=context)
    clusters = {c for (c,) in read_rows(workspace, result, "cluster")}
    assert None not in clusters
    if len(clusters) < 4:
        assert "features are at the same place" in messages(context)
    one = tools.k_means_clustering(
        make_vector("POINT(1 1)"), clusters=1, context=context
    )
    assert read_rows(workspace, one, "cluster, cluster_size") == [(1, 1)]


@pytest.mark.parametrize("tool", list(SETTINGS))
def test_no_features(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tool: str
) -> None:
    layer = make_vector("POINT(1 1)")
    run(workspace, "UPDATE {} SET geom = NULL", layer)
    with pytest.raises(ToolError, match="no features"):
        tools[tool](layer, context=context, **SETTINGS[tool])
    run(workspace, "DELETE FROM {}", layer)
    with pytest.raises(ToolError, match="no features"):
        tools[tool](layer, context=context, **SETTINGS[tool])
