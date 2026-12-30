"""Integration: farthest distances, how different shapes are, and relations."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import vector_comparisons
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def line(places: Any) -> str:
    return "LINESTRING(" + ",".join(f"{x!r} {y!r}" for x, y in places) + ")"


# --- farthest places


def test_maximum_distance(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(0 0)", "POLYGON((0 0,10 0,10 10,0 10,0 0))")
    near = make_vector("LINESTRING(3 4,6 8)", "POINT(-30 -40)", "POINT(1 1)")
    result = tools.maximum_distance(layer, near, context=context)
    columns = "name, maximum_distance, other_id, GeometryType(geom), ST_Area(geom)"
    assert read_rows(workspace, result, columns) == approx(
        [
            ("f1", 50, 2, "POINT", 0),
            ("f2", math.hypot(40, 50), 2, "POLYGON", 100),
        ]
    )
    nearest = tools.maximum_distance(layer, near, feature="nearest", context=context)
    assert read_rows(workspace, nearest, "maximum_distance, other_id") == approx(
        # (1, 1) is nearest to the origin; the line and the point touch the square
        [(math.sqrt(2), 3), (10, 1)]
    )


def test_maximum_distance_in_the_same_layer(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(3 4)", "POINT(30 40)")
    result = tools.maximum_distance(layer, layer, context=context)
    assert read_rows(workspace, result, "maximum_distance, other_id") == approx(
        [(50, 3), (45, 3), (50, 1)]
    )
    # A feature that is alone has no other one, but stays.
    alone = make_vector("LINESTRING(0 0,5 5)")
    result = tools.maximum_distance(alone, alone, context=context)
    assert read_rows(workspace, result, "maximum_distance, other_id") == [(None, None)]
    lines = tools.longest_lines_between_features(alone, alone, context=context)
    assert read_rows(workspace, lines, "fid") == []


def test_longest_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POLYGON((0 0,10 0,10 10,0 10,0 0))")
    near = make_vector("LINESTRING(20 5,40 5)", "POINT(20 5)")
    columns = "name, name_2, feature_id, other_id, distance, ST_AsText(geom)"
    for feature, other, x in (("farthest", 1, 40), ("nearest", 1, 40)):
        result = tools.longest_lines_between_features(
            layer, near, feature=feature, context=context
        )
        [row] = read_rows(workspace, result, columns)
        assert row[:5] == approx([("f1", "f1", 1, other, math.hypot(x, 5))])[0]
        assert row[5] in (
            f"MULTILINESTRING((0 0,{x} 5))",
            f"MULTILINESTRING((0 10,{x} 5))",
        )
    # two points at the same place have no line between them
    dots = make_vector("POINT(1 1)", "POINT(1 1)")
    result = tools.longest_lines_between_features(dots, dots, context=context)
    assert read_rows(workspace, result, "fid") == []


def test_farthest_on_the_globe(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """At 60 degrees north, 14 degrees to the east are less than 8 to the south."""
    layer = make_vector("POINT(10 60)", srid=4326)
    near = make_vector("POINT(24 60)", "POINT(10 52)", srid=4326)
    result = tools.maximum_distance(layer, near, context=context)
    [(distance, other)] = read_rows(workspace, result, "maximum_distance, other_id")
    assert other == 2
    assert distance == pytest.approx(890_900, rel=2e-3)
    both = tools.longest_lines_between_features(
        make_vector("POINT(179.9 0)", srid=4326),
        make_vector("POINT(-179.9 0)", srid=4326),
        context=context,
    )
    [(distance,)] = read_rows(workspace, both, "distance")
    assert distance == pytest.approx(math.radians(0.2) * 6378137, rel=1e-6)


def test_too_many_pairs(
    make_vector: MakeVector, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(3 4)", "POINT(30 40)")
    monkeypatch.setattr(vector_comparisons, "MAX_PAIRS", 8)
    for tool, settings in (
        ("maximum_distance", {}),
        ("longest_lines_between_features", {}),
        ("spatial_relation_matrix", {"all_pairs": True}),
    ):
        with pytest.raises(ToolError, match="9 pairs"):
            tools[tool](layer, layer, context=context, **settings)


# --- how different two shapes are


def dense(places: np.ndarray, spacing: float) -> np.ndarray:
    """Return places along a line that are at most a spacing apart."""
    result = [places[:1]]
    for a, b in itertools.pairwise(places):
        count = math.ceil(math.dist(a, b) / spacing)
        result.append(a + (b - a) * np.arange(1, count + 1)[:, None] / count)
    return np.concatenate(result)


def away(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    return np.hypot(*(one[:, None] - other[None]).transpose(2, 0, 1))


def frechet(one: np.ndarray, other: np.ndarray) -> float:
    """Return the discrete Fréchet distance, by the usual table."""
    table = away(one, other)
    for i in range(len(one)):
        for j in range(len(other)):
            before = [
                table[k, m]
                for k, m in ((i - 1, j), (i, j - 1), (i - 1, j - 1))
                if k >= 0 and m >= 0
            ]
            if before:
                table[i, j] = max(table[i, j], min(before))
    return float(table[-1, -1])


@pytest.mark.parametrize("seed", range(4))
def test_differences_of_random_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    one, other = rng.uniform(0, 100, (2, 6, 2))
    first, second = make_vector(line(one.tolist())), make_vector(line(other.tolist()))
    places = dense(one, 0.5), dense(other, 0.5)
    table = tools.hausdorff_distance(first, second, spacing=0.5, context=context)
    distances = away(*places)
    wanted = max(distances.min(axis=0).max(), distances.min(axis=1).max())
    assert read_rows(workspace, table, "feature_id, other_id") == [(1, 1)]
    [(found,)] = read_rows(workspace, table, "hausdorff_distance")
    assert found == pytest.approx(wanted, abs=0.3)

    table = tools.frechet_distance(
        first, second, spacing=0.5, any_direction=False, context=context
    )
    [(found,)] = read_rows(workspace, table, "frechet_distance")
    assert found == pytest.approx(frechet(*places), abs=0.3)
    either = tools.frechet_distance(first, second, spacing=0.5, context=context)
    [(found,)] = read_rows(workspace, either, "frechet_distance")
    wanted = min(frechet(*places), frechet(places[0], places[1][::-1]))
    assert found == pytest.approx(wanted, abs=0.3)


def test_differences_by_hand(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The roof is 40 m above the middle of a straight line of 100 m."""
    flat = make_vector("LINESTRING(0 0,100 0)")
    roof = make_vector("LINESTRING(100 0,50 40,0 0)")
    table = tools.hausdorff_distance(flat, roof, context=context)
    assert read_rows(workspace, table, "hausdorff_distance") == approx([(40,)])
    table = tools.frechet_distance(flat, roof, context=context)
    assert read_rows(workspace, table, "frechet_distance") == approx([(40,)])
    table = tools.frechet_distance(flat, roof, any_direction=False, context=context)
    assert read_rows(workspace, table, "frechet_distance") == approx([(100,)])
    # The middle of the line is 50 m from both ends, but only counts if it is one of
    # the places that are compared.
    ends = make_vector("MULTIPOINT((0 0),(100 0))")
    for spacing, wanted in ((1000, 0), (1, 50), (None, 50), (30, 50)):
        table = tools.hausdorff_distance(flat, ends, spacing=spacing, context=context)
        assert read_rows(workspace, table, "hausdorff_distance") == approx([(wanted,)])


def test_pairs_by_key_or_nearest(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    old = make_vector("POINT(0 0)", "POINT(100 0)", "POINT(200 0)")
    new = make_vector("POINT(100 1)", "POINT(0 2)", "GEOMETRYCOLLECTION EMPTY")
    columns = "feature_id, other_id, hausdorff_distance"
    near = tools.hausdorff_distance(old, new, context=context)
    assert read_rows(workspace, near, columns) == approx(
        [(1, 2, 2), (2, 1, 1), (3, 1, math.hypot(100, 1))]
    )
    named = tools.hausdorff_distance(
        old, new, layer_key="name", other_key="name", context=context
    )
    assert read_rows(workspace, named, columns) == approx(
        [(1, 1, math.hypot(100, 1)), (2, 2, math.hypot(100, 2))]
    )
    same = tools.hausdorff_distance(old, old, context=context)
    assert read_rows(workspace, same, columns) == approx(
        [(1, 2, 100), (2, 1, 100), (3, 2, 100)]
    )


def test_differences_are_metres(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """0.001 degrees of latitude are 111.1 m at 45 degrees."""
    one = make_vector("LINESTRING(16 45,16.01 45)", srid=4326)
    other = make_vector("LINESTRING(16 45.001,16.01 45.001)", srid=4326)
    for tool in ("hausdorff_distance", "frechet_distance"):
        table = tools[tool](one, other, context=context)
        assert read_rows(workspace, table, tool) == [(pytest.approx(111.1, rel=2e-3),)]


# --- relations

SQUARE = "POLYGON((0 0,10 0,10 10,0 10,0 0))"


@pytest.mark.parametrize(
    ("one", "other", "relation", "matrix"),
    [
        (SQUARE, "POLYGON((10 10,10 0,0 0,0 10,10 10))", "equal", "2FFF1FFF2"),
        (SQUARE, "POLYGON((5 5,15 5,15 15,5 15,5 5))", "overlaps", "212101212"),
        (SQUARE, "POLYGON((10 0,20 0,20 10,10 10,10 0))", "touches", "FF2F11212"),
        (SQUARE, "POLYGON((10 10,20 10,20 20,10 20,10 10))", "touches", "FF2F01212"),
        (SQUARE, "POINT(5 5)", "contains", "0F2FF1FF2"),
        ("POINT(5 5)", SQUARE, "within", "0FFFFF212"),
        (SQUARE, "POINT(10 5)", "touches", "FF20F1FF2"),
        (SQUARE, "LINESTRING(5 5,20 5)", "crosses", "1020F1102"),
        ("LINESTRING(0 0,10 10)", "LINESTRING(0 10,10 0)", "crosses", "0F1FF0102"),
        ("LINESTRING(0 0,10 0)", "LINESTRING(5 0,20 0)", "overlaps", "1010F0102"),
        ("LINESTRING(0 0,5 5)", "LINESTRING(5 5,9 0)", "touches", "FF1F00102"),
        ("MULTIPOINT((0 0),(1 1))", "MULTIPOINT((1 1),(2 2))", "overlaps", "0F0FFF0F2"),
    ],
)
def test_spatial_relation_matrix(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    one: str,
    other: str,
    relation: str,
    matrix: str,
) -> None:
    result = tools.spatial_relation_matrix(
        make_vector(one), make_vector(other), context=context
    )
    columns = "feature_id, other_id, relation, matrix"
    assert read_rows(workspace, result, columns) == [(1, 1, relation, matrix)]


def test_relations_of_a_layer_with_itself(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(SQUARE, "POINT(5 5)", "POINT(50 50)")
    columns = "feature_id, other_id, relation"
    result = tools.spatial_relation_matrix(layer, layer, context=context)
    assert read_rows(workspace, result, columns) == [
        (1, 2, "contains"),
        (2, 1, "within"),
    ]
    result = tools.spatial_relation_matrix(
        layer, layer, all_pairs=True, context=context
    )
    rows = read_rows(workspace, result, columns)
    assert len(rows) == 6
    assert rows[1] == (1, 3, "separate")


def test_relations_between_systems(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    degrees = make_vector("POLYGON((16 45,17 45,17 46,16 46,16 45))", srid=4326)
    flat = tools.reproject_vector(
        make_vector("POINT(16.5 45.5)", srid=4326), crs=3765, context=context
    )
    result = tools.spatial_relation_matrix(degrees, flat, context=context)
    assert read_rows(workspace, result, "relation") == [("contains",)]


def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    dots, lines = make_vector("POINT(0 0)"), make_vector("LINESTRING(0 0,900 0)")
    with pytest.raises(ToolError, match="expected lines"):
        tools.frechet_distance(dots, lines, context=context)
    with pytest.raises(ToolError, match="expected lines"):
        tools.frechet_distance(lines, dots, context=context)
    with pytest.raises(ToolError, match="of both layers"):
        tools.hausdorff_distance(dots, dots, layer_key="name", context=context)
    with pytest.raises(ToolError, match=r"more than 5,000; choose a larger"):
        tools.hausdorff_distance(lines, dots, spacing=0.1, context=context)
