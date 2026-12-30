"""Integration: one layer for each cell of a grid, and a spatial order."""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.vector_tiles_and_order import hilbert_numbers
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]


def box(x: float, y: float, width: float, height: float) -> str:
    right, top = x + width, y + height
    return f"POLYGON(({x} {y},{right} {y},{right} {top},{x} {top},{x} {y}))"


def split(
    workspace: Workspace, context: RunContext, layer: Vector, columns: str, **more: Any
) -> dict[str, list[Any]]:
    result = tools.split_layer_by_grid(
        layer, **{"width": 100, "height": 100, **more}, context=context
    )
    return {part.name: read_rows(workspace, part, columns) for part in result}


@pytest.mark.integration
def test_split_and_cut(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        box(0, 0, 250, 50),
        "LINESTRING(50 10,50 180)",
        "MULTIPOINT((10 10),(100 10),(240 190))",
        name="land",
    )
    found = split(
        workspace, context, layer, "fid, name, ST_Area(geom), ST_Length(geom)"
    )
    # Nothing is in the middle of the upper row. The point on a border is only in one.
    assert found == {
        "land 1-1": approx([(1, "f1", 5000, 0), (2, "f2", 0, 90), (3, "f3", 0, 0)]),
        "land 2-1": approx([(1, "f1", 5000, 0)]),
        "land 3-1": approx([(1, "f1", 2500, 0)]),
        "land 1-2": approx([(2, "f2", 0, 80)]),
        "land 3-2": approx([(3, "f3", 0, 0)]),
    }
    dots = split(workspace, context, layer, "ST_NumGeometries(geom), fid")
    assert dots["land 1-1"][2] == (2, 3)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("features", "expected"),
    [
        (
            "in every cell they touch",
            {"land 1-1": ["f1", "f2"], "land 2-1": ["f1", "f2"], "land 3-1": ["f1"]},
        ),
        # The centre of the second one is on a border.
        (
            "in the cell of their centre",
            {"land 1-1": ["f2"], "land 2-1": ["f1"]},
        ),
    ],
)
def test_split_whole_features(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    features: str,
    expected: dict[str, list[str]],
) -> None:
    layer = make_vector(box(0, 0, 250, 50), box(50, 60, 100, 40), name="land")
    found = split(
        workspace, context, layer, "name, ST_IsClosed(geom)", features=features
    )
    assert {k: [name for name, _ in rows] for k, rows in found.items()} == expected


@pytest.mark.integration
def test_cells_have_width_and_height(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(box(0, 0, 90, 40), name="a")
    found = split(workspace, context, layer, "ST_Area(geom)", width=30, height=20)
    assert found == {
        f"a {c}-{r}": approx([(600,)]) for r, c in itertools.product((1, 2), (1, 2, 3))
    }


@pytest.mark.integration
def test_cells_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """0.01 degrees are 788 m to the east at 45 degrees: two cells of 500 m."""
    layer = make_vector("LINESTRING(16 45,16.01 45)", srid=4326)
    found = split(
        workspace, context, layer, "ST_Length(geom::geography)", width=500, height=500
    )
    lengths = [length for rows in found.values() for (length,) in rows]
    assert lengths == [pytest.approx(500, rel=2e-3), pytest.approx(288.5, rel=5e-3)]


@pytest.mark.integration
def test_too_many_cells(make_vector: MakeVector, context: RunContext) -> None:
    layer = make_vector("LINESTRING(0 0,500 0)")
    with pytest.raises(ToolError, match="More than 200 cells have features"):
        tools.split_layer_by_grid(layer, width=2, height=2, context=context)
    square = make_vector("MULTIPOINT((0 0),(500 500))")
    with pytest.raises(ToolError, match="about 250,000 cells"):
        tools.split_layer_by_grid(square, width=1, height=1, context=context)
    with pytest.raises(ToolError, match="at least"):
        tools.split_layer_by_grid(layer, width=0, height=2, context=context)


# --- order


@pytest.mark.parametrize("bits", [1, 2, 3, 5])
def test_hilbert_curve(bits: int) -> None:
    """The curve visits every cell once, and always goes on to a neighbour."""
    size = 2**bits
    y, x = np.mgrid[0:size, 0:size].reshape(2, -1)
    numbers = hilbert_numbers(x, y, bits)
    assert sorted(numbers) == list(range(size * size))
    order = np.argsort(numbers)
    steps = abs(np.diff(x[order])) + abs(np.diff(y[order]))
    assert (steps == 1).all()
    assert (x[order[0]], y[order[0]]) == (0, 0)


@pytest.mark.integration
def test_sort_along_hilbert_curve(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Squares of a grid, in any order, follow each other as neighbours."""
    places = list(itertools.product(range(8), range(8)))
    random.Random(1).shuffle(places)  # noqa: S311
    layer = make_vector(*(box(x * 10, y * 10, 10, 10) for x, y in places))
    result = tools.sort_features_along_hilbert_curve(layer, context=context)
    rows = read_rows(workspace, result, "fid, name, ST_XMin(geom), ST_YMin(geom)")
    assert [row[0] for row in rows] == list(range(1, 65))
    for _, name, x, y in rows:
        assert places[int(name[1:]) - 1] == (x / 10, y / 10)
    steps = [abs(a[2] - b[2]) + abs(a[3] - b[3]) for a, b in itertools.pairwise(rows)]
    assert steps == [10] * 63


@pytest.mark.integration
def test_sort_special_cases(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Features at the same place keep their order; a single line is no problem."""
    same = make_vector(*["POINT(5 5)"] * 4)
    result = tools.sort_features_along_hilbert_curve(same, context=context)
    assert read_rows(workspace, result, "fid, name") == [
        (i, f"f{i}") for i in range(1, 5)
    ]
    column = make_vector("POINT(1 9)", "POINT(1 1)", "POINT(1 5)")
    result = tools.sort_features_along_hilbert_curve(column, context=context)
    assert read_rows(workspace, result, "name") == [("f2",), ("f3",), ("f1",)]
