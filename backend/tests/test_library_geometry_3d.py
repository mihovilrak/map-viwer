"""Integration: distances, turns and heights in space, checked by hand."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import geometry_3d
from mapviewer.library._solids import read_bodies
from mapviewer.postgis import Workspace
from test_library_solids import SHED, WALL, X, Y, polygon, pyramid, ring

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def point(x: float, y: float, z: float | None = None) -> str:
    return f"POINT({X + x} {Y + y})" if z is None else f"POINT Z({X + x} {Y + y} {z})"


def line(*corners: tuple[float, ...]) -> str:
    places = (" ".join(map(repr, (X + c[0], Y + c[1], *c[2:]))) for c in corners)
    kind = " Z" if len(corners[0]) > 2 else ""
    return f"LINESTRING{kind}({','.join(places)})"


def corners_of(ws: Workspace, layer: Vector) -> list[np.ndarray]:
    """Return the corners of each feature, seen from the corner of the area."""
    found = []
    for body in read_bodies(ws, layer, layer.srid):
        rings = [part for face in body.faces for part in face]
        found.append(np.concatenate([*body.points, *body.lines, *rings]) - [X, Y, 0])
    return found


# --- pairs


class TestPairs:
    @pytest.fixture
    def layers(self, make_vector: MakeVector) -> tuple[Vector, Vector]:
        """A bird above a line, a point near its end; and a power line."""
        points = make_vector(point(50, 0, 40), point(103, 0, 14), point(0, 500, 0))
        wire = make_vector(line((0, 0, 10), (100, 0, 10)), point(0, 500, 7))
        return points, wire

    def test_distances(
        self,
        layers: tuple[Vector, Vector],
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        points, wire = layers
        result = tools["3d_distance"](points, wire, context=context)
        columns = "feature_id, near_id, distance, flat_distance"
        rows = read_rows(workspace, result, columns)
        assert rows[0] == (1, 1, 30, 0)
        assert rows[2] == approx([(2, 1, 5, 3)])[0]
        assert rows[5] == (3, 2, 7, 0)
        assert len(rows) == 6
        near = tools["3d_distance"](points, wire, maximum_distance=7, context=context)
        assert [row[:2] for row in read_rows(workspace, near, columns)] == [
            (2, 1),
            (3, 2),
        ]
        same = tools["3d_distance"](points, points, context=context)
        rows = read_rows(workspace, same, columns)
        assert len(rows) == 6
        assert rows[0] == approx([(1, 2, math.hypot(53, 26), 53)])[0]
        with pytest.raises(ToolError, match="no pairs"):
            tools["3d_distance"](points, wire, maximum_distance=1, context=context)

    def test_shortest_lines(
        self,
        layers: tuple[Vector, Vector],
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        points, wire = layers
        result = tools["3d_shortest_line"](points, wire, context=context)
        rows = read_rows(
            workspace, result, "name, near_id, distance, ST_3DLength(geom)"
        )
        assert rows == approx([("f1", 1, 30, 30), ("f2", 1, 5, 5), ("f3", 2, 7, 7)])
        ends = corners_of(workspace, result)[1]
        np.testing.assert_allclose(ends, [(103, 0, 14), (100, 0, 10)])
        # Not the nearest one on the map, but the nearest in space.
        near = tools["3d_shortest_line"](
            points, wire, maximum_distance=6, context=context
        )
        assert read_rows(workspace, near, "name") == [("f2",)]
        with pytest.raises(ToolError, match="No feature has another one"):
            tools["3d_shortest_line"](points, wire, maximum_distance=1, context=context)

    def test_nearest_in_space_is_another_one(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(point(0, 0, 0), point(1, 0, 100), point(20, 0, 0))
        result = tools["3d_shortest_line"](layer, layer, context=context)
        rows = read_rows(workspace, result, "near_id, distance")
        assert rows == approx([(3, 20), (1, math.hypot(1, 100)), (1, 20)])

    def test_within(
        self,
        layers: tuple[Vector, Vector],
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        points, wire = layers
        for distance, names in (
            (4.9, []),
            (5, ["f2"]),
            (7, ["f2", "f3"]),
            (30, ["f1", "f2", "f3"]),
        ):
            result = tools["3d_within_distance"](
                points, wire, distance=distance, context=context
            )
            assert [row[0] for row in read_rows(workspace, result, "name")] == names
        assert "3 of 3 features are kept" in log(context)
        apart = tools["3d_within_distance"](
            points, points, distance=59, context=context
        )
        assert not read_rows(workspace, apart, "name")

    def test_heights_that_are_missing(
        self,
        layers: tuple[Vector, Vector],
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        points, _ = layers
        ground = make_vector(point(50, 0))
        result = tools["3d_distance"](points, ground, context=context)
        assert read_rows(workspace, result, "distance")[0] == (40,)
        assert "has no heights; its features are at 0" in log(context)

    def test_in_degrees(
        self,
        layers: tuple[Vector, Vector],
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        points, wire = layers
        degrees = tools.reproject_vector(points, crs=4326, context=context)
        result = tools["3d_distance"](degrees, wire, context=context)
        rows = read_rows(workspace, result, "distance")
        assert rows[0] == (pytest.approx(30, abs=1e-6),)
        assert rows[2] == (pytest.approx(5, rel=1e-3),)
        lines = tools["3d_shortest_line"](degrees, wire, context=context)
        assert lines.srid == 4326

    def test_too_many_pairs(
        self,
        layers: tuple[Vector, Vector],
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        points, wire = layers
        monkeypatch.setattr(geometry_3d, "_MOST_PAIRS", 5)
        for tool in ("3d_distance", "3d_shortest_line"):
            with pytest.raises(ToolError, match="too many pairs"):
                tools[tool](points, wire, context=context)
        monkeypatch.setattr(geometry_3d, "_MOST_ROWS", 1)
        with pytest.raises(ToolError, match="more than 1 pairs"):
            tools["3d_distance"](points, wire, maximum_distance=99, context=context)


# --- one feature


@pytest.mark.parametrize(
    ("axis", "angle", "expected"),
    [
        # A line of 10 m to the north-east and 4 m up, around its middle.
        ("x (east)", 90, [(0, 6, 1), (6, 2, 9)]),
        ("y (north)", 90, [(1, 0, 8), (5, 8, 2)]),
        ("z (up)", 90, [(7, 1, 3), (-1, 7, 7)]),
        ("z (up)", -90, [(-1, 7, 3), (7, 1, 7)]),
        ("x (east)", 180, [(0, 8, 7), (6, 0, 3)]),
        ("x (east)", 360, [(0, 0, 3), (6, 8, 7)]),
    ],
)
def test_turns(
    make_vector: MakeVector,
    context: RunContext,
    workspace: Workspace,
    axis: str,
    angle: float,
    expected: list[tuple[float, float, float]],
) -> None:
    layer = make_vector(line((0, 0, 3), (6, 8, 7)))
    result = tools.rotate_in_3d(layer, axis=axis, angle=angle, context=context)
    np.testing.assert_allclose(corners_of(workspace, result)[0], expected, atol=1e-6)


def test_turn_around_the_middle_of_the_layer(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(point(0, 0), point(0, 10))
    result = tools.rotate_in_3d(layer, angle=30, around="the layer", context=context)
    up, side = 5 * math.sin(math.pi / 6), 5 * math.cos(math.pi / 6)
    np.testing.assert_allclose(
        np.concatenate(corners_of(workspace, result)),
        [(0, 5 - side, -up), (0, 5 + side, up)],
        atol=1e-6,
    )
    alone = tools.rotate_in_3d(layer, angle=30, context=context)
    np.testing.assert_allclose(
        np.concatenate(corners_of(workspace, alone)), [(0, 0, 0), (0, 10, 0)], atol=1e-6
    )


def test_turning_keeps_sizes(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(pyramid())
    result = tools.rotate_in_3d(layer, axis="y (north)", angle=37, context=context)
    assert read_rows(workspace, tools.volume(result, context=context), "volume") == [
        (pytest.approx(200),)
    ]


def test_centres(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    several = f"MULTIPOINT Z(({X} {Y} 0),({X + 3} {Y} 0),({X + 3} {Y + 6} 9))"
    # 10 m on level ground, then 10 m straight up.
    steep = line((0, 0, 0), (10, 0, 0), (10, 0, 10))
    # The whole surface of a roof of 45 degrees and of level ground.
    bent = (
        f"MULTIPOLYGON Z({SHED.removeprefix('POLYGON')},"
        f"{polygon(ring((0, -10, 0), (10, -10, 0), (10, 0, 0), (0, 0, 0)))[7:]})"
    )
    layer = make_vector(several, steep, pyramid(), pyramid(missing=0), bent)
    result = tools["3d_centroid"](layer, context=context)
    assert read_rows(workspace, result, "value") == [(i,) for i in range(1, 6)]
    centres = np.concatenate(corners_of(workspace, result))
    root = math.sqrt(2)
    expected = [
        (2, 2, 3),
        (7.5, 0, 2.5),
        (5, 5, 1.5),  # a quarter of the height of a pyramid
        (5, 5, 2),  # a third for the triangles without the bottom
        (5, (5 * root - 5) / (root + 1), 5 * root / (root + 1)),
    ]
    np.testing.assert_allclose(centres, expected, atol=1e-6)


def test_places_on_lines(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    """3 m on level ground, then 5 m up a slope of 3 to 4."""
    layer = make_vector(
        line((0, 0, 1), (3, 0, 1), (7, 0, 4)), line((0, 9, 0), (0, 13, 0))
    )

    def places(**settings: Any) -> list[tuple[Any, ...]]:
        result = tools["3d_line_interpolation"](layer, context=context, **settings)
        found = np.concatenate(corners_of(workspace, result)).tolist()
        lengths = read_rows(workspace, result, "distance_3d")
        return [
            (*(round(v, 6) for v in p), pytest.approx(d))
            for p, (d,) in zip(found, lengths, strict=True)
        ]

    assert places() == [(3.8, 0, 1.6, 4), (0, 11, 0, 2)]
    assert places(position=0) == [(0, 0, 1, 0), (0, 9, 0, 0)]
    assert places(position=100) == [(7, 0, 4, 8), (0, 13, 0, 4)]
    assert places(position=5.5, unit="metres") == [(5, 0, 2.5, 5.5)]
    assert "1 lines are shorter" in log(context)
    with pytest.raises(ToolError, match="All lines are shorter"):
        places(position=9, unit="metres")
    with pytest.raises(ToolError, match="at most 100 percent"):
        places(position=101)


# --- draping

ROOF = (
    polygon(ring((0, 0, 0), (10, 0, 0), (10, 10, 10))),
    polygon(ring((0, 0, 0), (10, 10, 10), (0, 10, 10))),
    polygon(ring((0, 10, 10), (10, 10, 10), (10, 20, 0), (0, 20, 0))),
)
"""A roof with its ridge at y = 10."""


class TestDrape:
    def test_lines_bend_at_edges(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(line((5, 2), (5, 18)), line((2, 5), (9, 5)))
        result = tools.drape_on_triangles(layer, make_vector(*ROOF), context=context)
        up, across = corners_of(workspace, result)
        for x, y, z in (*up.tolist(), *across.tolist()):
            assert z == pytest.approx(min(y, 20 - y), abs=1e-6), (x, y)
        assert (5, 10, 10) in [tuple(np.round(p, 6)) for p in up.tolist()]
        assert up[[0, -1]].tolist() == [[5, 2, 2], [5, 18, 2]]
        assert across[[0, -1], 0].tolist() == [2, 9]

    def test_points_and_polygons(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        shape = polygon(
            ring((1, 8), (4, 8), (4, 13), (1, 13)), ring((2, 9), (3, 9), (3, 11))
        )
        layer = make_vector(point(5, 0), point(3, 4, 99), shape)
        result = tools.drape_on_triangles(
            layer, make_vector(*ROOF, WALL), context=context
        )
        first, second, area = corners_of(workspace, result)
        assert first.tolist() == [[5, 0, 0]]
        assert second[0].tolist() == pytest.approx([3, 4, 4])
        heights = np.minimum(area[:, 1], 20 - area[:, 1])
        np.testing.assert_allclose(area[:, 2], heights, atol=1e-6)
        [(size, rings, valid)] = read_rows(
            workspace,
            dataclasses.replace(result, fids=(3,)),
            "ST_Area(geom), ST_NRings(geom), ST_IsValid(geom)",
        )
        assert (size, rings, valid) == (pytest.approx(15 - 1), 2, True)

    def test_beside_the_triangles(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(line((5, 5), (15, 5)), point(50, 50), point(1, 1))
        roof = make_vector(*ROOF)
        result = tools.drape_on_triangles(layer, roof, context=context)
        assert read_rows(workspace, result, "name") == [("f3",)]
        assert "2 features that reach beyond" in log(context)
        result = tools.drape_on_triangles(layer, roof, missing=-1, context=context)
        path, far, _ = corners_of(workspace, result)
        assert far.tolist() == [[50, 50, -1]]
        assert path[0].tolist() == [5, 5, 5]
        assert path[-1].tolist() == [15, 5, -1]
        assert [10, 5, 5] in np.round(path, 6).tolist()
        outside = dataclasses.replace(layer, fids=(2,))
        with pytest.raises(ToolError, match="No feature is on the triangles"):
            tools.drape_on_triangles(outside, roof, context=context)

    def test_the_highest_surface_counts(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        floors = [
            polygon(ring((x, 0, z), (x + 10, 0, z), (x + 10, 10, z), (x, 10, z)))
            for x, z in ((0, 3), (0, 8), (0, 5))
        ]
        layer = make_vector(point(2, 3), line((1, 1), (9, 9)))
        result = tools.drape_on_triangles(layer, make_vector(*floors), context=context)
        heights = np.concatenate(corners_of(workspace, result))[:, 2]
        np.testing.assert_allclose(heights, 8, atol=1e-6)

    def test_like_random_places(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        """Heights along lines over many triangles are those of single points."""
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import Delaunay

        rng = np.random.default_rng(5)
        places = np.concatenate(
            [rng.uniform(0, 100, (60, 2)), [(0, 0), (100, 0), (0, 100), (100, 100)]]
        ).round(3)
        heights = rng.uniform(0, 30, len(places)).round(3)
        mesh = Delaunay(places)
        shapes = [
            polygon(ring(*((*places[i].tolist(), float(heights[i])) for i in corners)))
            for corners in mesh.simplices
        ]
        ends = rng.uniform(5, 95, (8, 2, 2)).round(3)
        layer = make_vector(*[line(*map(tuple, pair)) for pair in ends.tolist()])
        result = tools.drape_on_triangles(layer, make_vector(*shapes), context=context)
        height = LinearNDInterpolator(mesh, heights)
        for path in corners_of(workspace, result):
            np.testing.assert_allclose(path[:, 2], height(path[:, :2]), atol=1e-4)
            middles = (path[1:] + path[:-1]) / 2
            np.testing.assert_allclose(middles[:, 2], height(middles[:, :2]), atol=1e-4)
            assert len(path) > 2

    def test_wrong_triangles(
        self, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(point(1, 1))
        for other in (layer, make_vector(WALL)):
            with pytest.raises(ToolError, match="no polygons to use"):
                tools.drape_on_triangles(layer, other, context=context)


# --- buildings


class TestBuildings:
    COLUMNS = "ground_height, roof_height, building_height"

    @pytest.fixture
    def make(self, tmp_path: Path) -> Maker:
        folder = tmp_path / "sources"
        folder.mkdir()
        return Maker(folder)

    def house(self, x: float, y: float, width: float, height: float) -> str:
        west, north = X + x, Y - y
        east, south = west + width, north - height
        return (
            f"POLYGON(({west} {north},{east} {north},{east} {south},{west} {south},"
            f"{west} {north}))"
        )

    def test_by_hand(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        surface = make([[110, 112, 114, 100], [116, 118, 180, NAN]])
        ground = make([[100, 101], [104, 107]], size=20)
        layer = make_vector(
            self.house(0, 0, 30, 20),
            self.house(30, 10, 10, 10),
            self.house(1, 1, 3, 3),
            srid=32633,
        )
        settings: dict[str, Any] = {"roof_percentile": 100, "context": context}
        result = tools.building_heights_from_rasters(layer, surface, ground, **settings)
        rows = read_rows(workspace, result, f"value, {self.COLUMNS}")
        # The house covers the first cell of the ground, and the middle of the second
        # one is on its edge.
        assert rows[0][0] == 1
        assert rows[0][2] == 180
        assert rows[0][3] == rows[0][2] - rows[0][1]
        assert rows[1][2:] == (None, None)
        assert rows[2] == (3, 100, 110, 10)
        assert "1 buildings have no heights" in log(context)
        # The third highest and the middle of 110, 112, 114, 116, 118, 180.
        for percent, roof in ((80, 118), (50, 115), (0, 110)):
            result = tools.building_heights_from_rasters(
                layer, surface, ground, roof_percentile=percent, context=context
            )
            assert read_rows(workspace, result, "roof_height")[0] == (roof,)

    def test_ground_percentile_and_touched_cells(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        surface, ground = make([[20, 20, 90]]), make([[8, 10, 1]])
        layer = make_vector(self.house(0, 0, 21, 10), srid=32633)

        def heights(**settings: Any) -> tuple[Any, ...]:
            result = tools.building_heights_from_rasters(
                layer, surface, ground, context=context, **settings
            )
            return read_rows(workspace, result, self.COLUMNS)[0]

        assert heights() == (9, 20, 11)
        assert heights(ground_percentile=0) == (8, 20, 12)
        touched = heights(all_touched=True, roof_percentile=100, ground_percentile=0)
        assert touched == (1, 90, 89)
        blocks = tools.extrude(
            tools.building_heights_from_rasters(
                layer, surface, ground, context=context
            ),
            height_field="building_height",
            base_field="ground_height",
            context=context,
        )
        assert read_rows(workspace, blocks, "ST_ZMin(geom), ST_ZMax(geom)") == [(9, 20)]

    def test_wrong_use(
        self, make: Maker, make_vector: MakeVector, context: RunContext
    ) -> None:
        raster = make([[1]])
        with pytest.raises(ToolError, match="not a polygon"):
            tools.building_heights_from_rasters(
                make_vector(point(1, -1), srid=32633), raster, raster, context=context
            )
        house = make_vector(self.house(0, 0, 9, 9), srid=32633)
        for settings in ({"band": 2}, {"ground_band": 2}):
            with pytest.raises(ToolError, match="no band 2"):
                tools.building_heights_from_rasters(
                    house, raster, raster, context=context, **settings
                )
