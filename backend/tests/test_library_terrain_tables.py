"""Integration: peaks, and tables of heights and areas, checked by hand."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, X, Y, log, noise
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
UTM = 32633


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    folder = tmp_path / "sources"
    folder.mkdir()
    return Maker(folder)


def box(west: float, north: float, east: float, south: float) -> str:
    """Return a rectangle, in cells from the upper left corner of the raster."""
    west, east = X + 10 * west, X + 10 * east
    north, south = Y - 10 * north, Y - 10 * south
    return (
        f"POLYGON(({west} {north}, {east} {north}, {east} {south}, {west} {south},"
        f" {west} {north}))"
    )


# --- peaks and pits


class TestPeaks:
    def find(
        self, context: RunContext, workspace: Workspace, raster: Raster, **settings: Any
    ) -> list[tuple[Any, ...]]:
        """Return kind, row, column, height and difference of each point."""
        result = tools.peaks_and_pits(raster, context=context, **settings)
        columns = (
            f"kind, round(({Y} - ST_Y(ST_GeometryN(geom, 1))) / 10 - 0.5)::integer,"
            f" round((ST_X(ST_GeometryN(geom, 1)) - {X}) / 10 - 0.5)::integer,"
            " height, difference"
        )
        return sorted(read_rows(workspace, result, columns))

    def test_like_a_slow_version(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        values = noise(20, 24, high=10_000).astype(float)
        values[8:10, 3:7] = NAN
        expected = []
        for row, column in np.argwhere(~np.isnan(values)).tolist():
            near = [
                values[r, c]
                for r in range(max(0, row - 3), min(20, row + 4))
                for c in range(max(0, column - 3), min(24, column + 4))
                if (r - row) ** 2 + (c - column) ** 2 <= 9
            ]
            low, high, own = np.nanmin(near), np.nanmax(near), values[row, column]
            if own == high:
                expected.append(("peak", row, column, own, own - low))
            if own == low:
                expected.append(("pit", row, column, own, high - own))
        raster = make(values)
        found = self.find(context, workspace, raster, radius=3, at_edge=True)
        assert found == sorted(expected)
        inside = [
            point
            for point in expected
            if 0 < point[1] < 19
            and 0 < point[2] < 23
            and not np.isnan(
                values[point[1] - 1 : point[1] + 2, :][:, point[2] - 1 : point[2] + 2]
            ).any()
        ]
        found = self.find(context, workspace, raster, radius=3)
        assert found == sorted(inside)
        assert 0 < len(inside) < len(expected)

    def test_level_tops_get_one_point(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        values = np.zeros((7, 13))
        values[2:5, 2:5] = 6  # a table mountain, larger than the radius
        values[3, 9] = 4
        values[4, 10] = 4  # touches at a corner
        values[1, 7] = -2
        raster = make(values)
        settings: dict[str, Any] = {"radius": 1}
        found = self.find(context, workspace, raster, **settings)
        assert [point for point in found if point[0] == "peak"] == [
            ("peak", 3, 3, 6, 6),
            ("peak", 3, 9, 4, 4),
        ]
        assert ("pit", 1, 7, -2, 2) in found
        found = self.find(context, workspace, raster, minimum_difference=5, **settings)
        assert found == [("peak", 3, 3, 6, 6)]
        found = self.find(context, workspace, raster, kind="pits", **settings)
        assert {point[0] for point in found} == {"pit"}
        found = self.find(context, workspace, raster, kind="peaks", radius=9)
        assert found == [("peak", 3, 3, 6, 8)]

    @pytest.mark.parametrize(
        "values", [np.full((4, 4), 3.0), [[5.0]], [[1.0, 2.0, 3.0]]]
    )
    def test_nothing_to_find(
        self, make: Maker, context: RunContext, values: Any
    ) -> None:
        with pytest.raises(ToolError, match="No such points"):
            tools.peaks_and_pits(make(values), context=context)

    def test_no_data(self, make: Maker, context: RunContext) -> None:
        with pytest.raises(ToolError, match="no cells with data"):
            tools.peaks_and_pits(make(np.full((3, 3), NAN)), context=context)

    def test_in_degrees(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        values = np.zeros((5, 5))
        values[2, 3] = 1
        raster = make(values, srid=4326, corner=(179.0, 1.0), size=0.5)
        result = tools.peaks_and_pits(raster, kind="peaks", context=context)
        assert result.srid == 4326
        columns = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
        assert read_rows(workspace, result, columns) == [(180.75, -0.25)]


# --- height and area


class TestHypsometricCurve:
    COLUMNS = "height, relative_height, area_above, relative_area"

    def test_whole_raster(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        raster = make([[0, 1, 2, 3], [4, 4, NAN, 0]])
        result = tools.hypsometric_curve(raster, steps=4, context=context)
        assert read_rows(workspace, result, self.COLUMNS) == approx(
            [
                (0, 0, 700, 1),
                (1, 0.25, 500, 5 / 7),
                (2, 0.5, 400, 4 / 7),
                (3, 0.75, 300, 3 / 7),
                (4, 1, 200, 2 / 7),
            ]
        )
        assert "integral 0.500" in log(context)  # mean 2 of 0 to 4

    def test_polygons(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        raster = make([[10, 20, 5, 5], [30, 40, 5, 5]])
        zones = make_vector(
            box(0, 0, 2, 2), box(2, 0, 4, 2), box(1.1, 0.1, 1.3, 0.3), srid=UTM
        )
        result = tools.hypsometric_curve(raster, zones, steps=1, context=context)
        rows = read_rows(workspace, result, "zone, height, area_above, relative_area")
        assert rows == approx([(1, 10, 400, 1), (1, 40, 100, 0.25)])
        text = log(context)
        assert "Polygon 1: hypsometric integral 0.500" in text
        assert "Polygon 2 has less than two different heights" in text
        assert "1 polygons contain no centre" in text
        # With all cells that it touches, the first polygon has a neighbour.
        wide = make_vector(box(0, 0, 2.2, 2), srid=UTM)
        for touched, lowest in ((False, 10), (True, 5)):
            result = tools.hypsometric_curve(
                raster, wide, steps=1, all_touched=touched, context=context
            )
            assert read_rows(workspace, result, "height")[0] == (lowest,)

    def test_area_in_degrees(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        """A cell in the south of the northern hemisphere is larger."""
        raster = make([[1], [2]], srid=4326, corner=(15, 62), size=1)
        result = tools.hypsometric_curve(raster, steps=1, context=context)
        [(whole,), (south,)] = read_rows(workspace, result, "area_above")
        # On a ball, areas go with the difference of the sines.
        sines = [math.sin(math.radians(lat)) for lat in (60, 61, 62)]
        assert south / whole == pytest.approx(
            (sines[1] - sines[0]) / (sines[2] - sines[0]), rel=1e-4
        )

    def test_blocks_and_large_numbers(
        self, make: Maker, context: RunContext, workspace: Workspace
    ) -> None:
        values = np.arange(2100 * 3).reshape(2100, 3) + 4_000_000_000
        result = tools.hypsometric_curve(
            make(values, "uint32"), steps=2, context=context
        )
        assert read_rows(workspace, result, "area_above") == [
            (630_000,),
            (315_000,),
            (100,),
        ]

    def test_wrong_use(
        self, make: Maker, make_vector: MakeVector, context: RunContext
    ) -> None:
        with pytest.raises(ToolError, match="two different heights"):
            tools.hypsometric_curve(make([[3, 3]]), context=context)
        with pytest.raises(ToolError, match="not a polygon"):
            tools.hypsometric_curve(
                make([[3, 4]]),
                make_vector(f"POINT({X} {Y})", srid=UTM),
                context=context,
            )
        far = make_vector(box(100, 0, 110, 9), srid=UTM)
        with pytest.raises(ToolError, match="two different heights"):
            tools.hypsometric_curve(make([[3, 4]]), far, context=context)


class TestElevationZones:
    COLUMNS = "zone, lower, upper, area, percent"

    def test_interval(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        raster = make([[-5, 0, 99.5, 100], [250, NAN, 299, 300]])
        zones = make_vector(box(0, 0, 4, 2), box(2, 0, 4, 1), box(1, 1, 2, 2), srid=UTM)
        result = tools.elevation_zones_per_polygon(zones, raster, context=context)
        assert read_rows(workspace, result, self.COLUMNS) == approx(
            [
                (1, -100, 0, 100, 100 / 7),
                (1, 0, 100, 200, 200 / 7),
                (1, 100, 200, 100, 100 / 7),
                (1, 200, 300, 200, 200 / 7),
                (1, 300, 400, 100, 100 / 7),
                (2, 0, 100, 100, 50),
                (2, 100, 200, 100, 50),
            ]
        )

    def test_own_limits(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        raster = make([[1, 2, 3, 4]])
        zones = make_vector(box(0, 0, 3, 1), srid=UTM)
        settings: dict[str, Any] = {"limits": "3; 2, 3", "context": context}
        result = tools.elevation_zones_per_polygon(zones, raster, **settings)
        rows = read_rows(workspace, result, "lower, upper, area")
        assert rows == [(None, 2, 100), (2, 3, 100), (3, None, 100)]
        touching = make_vector(box(0, 0, 3.1, 1), srid=UTM)
        result = tools.elevation_zones_per_polygon(
            touching, raster, all_touched=True, **settings
        )
        assert read_rows(workspace, result, "area")[-1] == (200,)

    def test_selected_polygons(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        zones = make_vector(box(0, 0, 1, 1), box(1, 0, 2, 1), srid=UTM)
        chosen = dataclasses.replace(zones, fids=(2,))
        result = tools.elevation_zones_per_polygon(
            chosen, make([[1, 200]]), context=context
        )
        assert read_rows(workspace, result, "zone, lower") == [(2, 200)]

    @pytest.mark.parametrize(
        ("settings", "message"),
        [
            ({"interval": 0.001}, "more than 1,000 classes"),
            ({"limits": "low"}, "not a number"),
            ({"limits": " , "}, "at least one limit"),
        ],
    )
    def test_wrong_settings(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        settings: dict[str, Any],
        message: str,
    ) -> None:
        zones = make_vector(box(0, 0, 2, 1), srid=UTM)
        with pytest.raises(ToolError, match=message):
            tools.elevation_zones_per_polygon(
                zones, make([[1, 200]]), context=context, **settings
            )

    def test_without_heights(
        self, make: Maker, make_vector: MakeVector, context: RunContext
    ) -> None:
        zones = make_vector(box(5, 5, 6, 6), srid=UTM)
        with pytest.raises(ToolError, match="no cells with data in the polygons"):
            tools.elevation_zones_per_polygon(zones, make([[1, 2]]), context=context)
        with pytest.raises(ToolError, match="has no cells with data"):
            tools.elevation_zones_per_polygon(zones, make([[NAN]]), context=context)


# --- along lines


class TestCrossSections:
    COLUMNS = "line, number, distance, x, y, height"

    def test_by_hand(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        """Heights rise by 1 for each metre to the east."""
        raster = make([[5 + 10 * column for column in range(6)]] * 3)
        y = Y - 15
        lines = make_vector(
            f"LINESTRING({X + 10} {y}, {X + 30} {y})",
            f"LINESTRING({X + 50} {y}, {X + 70} {y})",  # ends beyond the raster
            srid=UTM,
        )
        result = tools.cross_sections(lines, raster, step=10, context=context)
        rows = read_rows(workspace, result, self.COLUMNS)
        # 10 m on the map are 10.004 m on the ellipsoid in the middle of the zone.
        assert [row[2] for row in rows[:3]] == pytest.approx([0, 10, 20], rel=1e-3)
        assert [(row[0], row[1], row[3] - X, row[4], row[5]) for row in rows] == approx(
            [
                (1, 1, 10, y, 10),
                (1, 2, 20, y, 20),
                (1, 3, 30, y, 30),
                (2, 1, 50, y, 50),
                (2, 2, 60, y, 55),  # the outer half of the last cell is level
                (2, 3, 70, y, None),
            ]
        )

    def test_from_the_middle_and_corners(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        raster = make(np.ones((5, 5)))
        lines = make_vector(
            f"LINESTRING({X + 5} {Y - 5}, {X + 25} {Y - 5}, {X + 25} {Y - 15})",
            srid=UTM,
        )
        result = tools.cross_sections(
            lines, raster, step=1000, distance_from="middle", context=context
        )
        found = [row[0] for row in read_rows(workspace, result, "distance")]
        assert found == pytest.approx([-15, 5, 15], rel=1e-3)
        # The cell size is the usual step.
        result = tools.cross_sections(lines, raster, context=context)
        assert len(read_rows(workspace, result, "fid")) == 4

    def test_other_system(
        self,
        make: Maker,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        """x and y are those of the lines; the raster is in UTM."""
        raster = make(np.full((5, 5), 7))
        [(line,)] = read_rows(
            workspace,
            make_vector(f"POINT({X + 25} {Y - 25})", srid=UTM),
            "ST_AsText(ST_Transform(ST_Expand(geom, 5), 4326), 9)",
        )
        corners = line.removeprefix("POLYGON((").split(",")[:2]
        lines = make_vector(f"LINESTRING({','.join(corners)})", srid=4326)
        rows = read_rows(
            workspace,
            tools.cross_sections(lines, raster, step=100, context=context),
            "distance, x, height",
        )
        assert [row[2] for row in rows] == [7, 7]
        assert rows[1][0] == pytest.approx(10, rel=1e-3)
        assert rows[0][1] == pytest.approx(15, abs=0.01)

    def test_wrong_use(
        self, make: Maker, make_vector: MakeVector, context: RunContext
    ) -> None:
        raster = make(np.ones((3, 3)))
        with pytest.raises(ToolError, match="no lines"):
            tools.cross_sections(
                make_vector(f"POINT({X} {Y})", srid=UTM), raster, context=context
            )
        line = f"LINESTRING({X} {Y}, {X + 3000} {Y})"
        many = make_vector(*[line] * 4, srid=UTM)
        with pytest.raises(ToolError, match="more than 1,000,000 rows"):
            tools.cross_sections(many, raster, step=0.01, context=context)
        far = make_vector(f"LINESTRING({X + 500} {Y}, {X + 510} {Y})", srid=UTM)
        with pytest.raises(ToolError, match="No line has heights"):
            tools.cross_sections(far, raster, context=context)
