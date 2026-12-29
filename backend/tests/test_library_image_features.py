"""Integration: image tools that draw corners, lines, circles and the like."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from image_files import NAN, SIZE, Maker, X, Y, log, noise
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.library import image_features
from mapviewer.postgis import Workspace

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def rows_of(context: RunContext, layer: Vector, columns: str) -> list[tuple[Any, ...]]:
    return read_rows(Workspace.of(context), layer, columns)


def places(context: RunContext, layer: Vector) -> np.ndarray:
    """Return columns and rows of points; 0.5 is the middle of the first cell."""
    rows = rows_of(context, layer, "ST_XMin(geom), ST_YMin(geom)")
    return np.array([((x - X) / SIZE, (Y - y) / SIZE) for x, y in rows])


def boxes(context: RunContext, layer: Vector) -> list[tuple[float, ...]]:
    """Return left, top, right and bottom of shapes, in cells from the corner."""
    rows = rows_of(
        context, layer, "ST_XMin(geom), ST_YMax(geom), ST_XMax(geom), ST_YMin(geom)"
    )
    return [
        tuple(
            round(v, 6)
            for v in ((w - X) / SIZE, (Y - n) / SIZE, (e - X) / SIZE, (Y - s) / SIZE)
        )
        for w, n, e, s in rows
    ]


def disc(
    height: int, width: int, *circles: tuple[float, float, float], low: int = 50
) -> np.ndarray:
    """Draw bright discs: column and row of the centre and radius, in cells."""
    rows, columns = np.mgrid[:height, :width] + 0.5
    image = np.full((height, width), low)
    for x, y, radius in circles:
        image[(columns - x) ** 2 + (rows - y) ** 2 <= radius**2] = 200
    return image


NOTHING = "Nothing was found|No .* (was|were) found"


@pytest.mark.parametrize(
    "tool",
    [
        "corner_detection",
        "keypoints_orb",
        "blob_detection",
        "line_detection",
        "circle_detection",
        "contours_to_polygons",
        "find_text_areas",
    ],
)
class TestAllTools:
    def test_even_images_have_no_features(
        self, make: Maker, context: RunContext, tool: str
    ) -> None:
        for values in (np.zeros((80, 90)), np.zeros((1, 1)), np.zeros((1, 40))):
            with pytest.raises(ToolError, match=NOTHING):
                tools[tool](make(values), context=context)

    def test_images_without_data(
        self, make: Maker, context: RunContext, tool: str
    ) -> None:
        with pytest.raises(ToolError, match="no cells with data"):
            tools[tool](make(np.full((30, 30), NAN)), context=context)

    def test_wrong_band(self, make: Maker, context: RunContext, tool: str) -> None:
        with pytest.raises(ToolError, match="no band 2"):
            tools[tool](make(np.eye(9)), band=2, context=context)

    def test_empty_cells_give_no_features(
        self, make: Maker, context: RunContext, tool: str
    ) -> None:
        """The number that marks empty cells differs strongly from the image."""
        values = np.full((100, 100), 80.0)
        values[30:60, 30:60] = values[70:, :] = -9999
        raster = make(values, nodata=-9999)
        if tool == "contours_to_polygons":
            [(cells,)] = rows_of(context, tools[tool](raster, context=context), "cells")
            assert cells == 100 * 70 - 900
        else:
            with pytest.raises(ToolError, match=NOTHING):
                tools[tool](raster, context=context)


@pytest.mark.parametrize(
    "tool",
    [
        "corner_detection",
        "keypoints_orb",
        "blob_detection",
        "line_detection",
        "circle_detection",
        "contours_to_polygons",
    ],
)
def test_the_chosen_band_is_used(make: Maker, context: RunContext, tool: str) -> None:
    image = disc(90, 130, (40.5, 45.5, 12), (90, 40, 20), low=0)
    image[70:75, 20:110] = 180
    other = np.zeros(image.shape)
    alone = tools[tool](make(image, "uint8"), context=context)
    chosen = tools[tool](make([other, image], "uint8"), band=2, context=context)
    shapes = "ST_AsText(geom)"
    assert rows_of(context, chosen, shapes) == rows_of(context, alone, shapes)
    with pytest.raises(ToolError, match=NOTHING):
        tools[tool](make([other, image], "uint8"), context=context)


@pytest.mark.parametrize(
    "tool", ["corner_detection", "keypoints_orb", "blob_detection", "line_detection"]
)
def test_classes_are_refused(make: Maker, context: RunContext, tool: str) -> None:
    raster = make([[1, 2]], "uint8", colours={1: (0, 0, 0, 255), 2: (9, 9, 9, 255)})
    with pytest.raises(ToolError, match="holds classes"):
        tools[tool](raster, context=context)


class TestCorners:
    @pytest.mark.parametrize("method", ["Shi-Tomasi", "Harris"])
    def test_a_rectangle(self, make: Maker, context: RunContext, method: str) -> None:
        image = np.full((60, 80), 20)
        image[10:41, 15:56] = 220
        layer = tools.corner_detection(
            make(image, "uint8"), method=method, quality=0.3, context=context
        )
        found = places(context, layer)
        assert len(found) == 4
        # The corners of the rectangle are at the borders of cells.
        for corner in ((15, 10), (56, 10), (15, 41), (56, 41)):
            assert np.abs(found - corner).max(axis=1).min() <= 1
        strengths = [r[0] for r in rows_of(context, layer, "strength")]
        assert strengths[0] == 1
        assert strengths == sorted(strengths, reverse=True)
        # Each point is in the middle of a cell.
        np.testing.assert_allclose(found % 1, 0.5)

    @pytest.mark.parametrize("shape", [(4, 5), (60, 80)])
    @pytest.mark.parametrize("distance", [1e9, 1e15, 1e308])
    def test_huge_distance(
        self,
        make: Maker,
        context: RunContext,
        shape: tuple[int, int],
        distance: float,
    ) -> None:
        """This ended the whole server: numbers that are too large crash OpenCV."""
        raster = make(noise(*shape), "uint8")
        layer = tools.corner_detection(raster, distance=distance, context=context)
        assert len(places(context, layer)) == 1

    def test_settings(self, make: Maker, context: RunContext) -> None:
        raster = make(noise(60, 60), "uint8")

        def number(**options: Any) -> int:
            layer = tools.corner_detection(raster, **options, context=context)
            return len(places(context, layer))

        usual = number()
        assert number(count=7) == 7
        assert number(quality=0.6) < usual
        assert number(distance=2) > usual
        assert number(size=12) != usual
        layer = tools.corner_detection(raster, distance=15, context=context)
        found = places(context, layer)
        apart = np.hypot(*(found[:, None] - found[None]).transpose(2, 0, 1))
        assert apart[~np.eye(len(found), dtype=bool)].min() >= 15


class TestKeypoints:
    @pytest.mark.parametrize(
        ("turns", "direction"), [(0, 90), (1, 0), (2, 270), (3, 180)]
    )
    def test_direction_and_place(
        self, make: Maker, context: RunContext, turns: int, direction: int
    ) -> None:
        # A small bright square on a ground that gets brighter to the east.
        image = np.tile(np.linspace(20, 90, 101), (101, 1))
        image[47:54, 47:54] = 250
        layer = tools.keypoints_orb(
            make(np.rot90(image, turns), "uint8"), context=context
        )
        found = places(context, layer)
        assert np.abs(found - 50.5).max() < 8
        rows = rows_of(context, layer, "direction, size, strength")
        sizes = {round(r[1]) for r in rows}
        assert min(sizes) == 310  # 31 cells of 10 metres
        strengths = [r[2] for r in rows]
        assert strengths == sorted(strengths, reverse=True)
        # The points around the square look to its middle and to the bright side.
        angles = np.radians([r[0] for r in rows])
        mean = np.degrees(np.arctan2(np.sin(angles).sum(), np.cos(angles).sum()))
        assert (mean - direction + 180) % 360 - 180 == pytest.approx(0, abs=30)

    def test_count_and_contrast(self, make: Maker, context: RunContext) -> None:
        raster = make(noise(120, 120), "uint8")
        few = tools.keypoints_orb(raster, count=20, context=context)
        assert len(places(context, few)) == 20
        many = len(places(context, tools.keypoints_orb(raster, context=context)))
        strict = tools.keypoints_orb(raster, contrast=70, context=context)
        assert 20 < len(places(context, strict)) < many


class TestBlobs:
    CIRCLES = ((20.5, 30.5, 6), (60, 20, 10), (70.5, 60.5, 3))

    @pytest.mark.parametrize("kind", ["bright", "dark"])
    def test_places_and_diameters(
        self, make: Maker, context: RunContext, kind: str
    ) -> None:
        image = disc(80, 100, *self.CIRCLES)
        raster = make(image if kind == "bright" else 255 - image, "uint8")
        layer = tools.blob_detection(raster, kind=kind, context=context)
        found = places(context, layer)
        diameters = [r[0] for r in rows_of(context, layer, "diameter")]
        assert len(found) == 3
        for x, y, radius in self.CIRCLES:
            nearest = np.hypot(*(found - (x, y)).T).argmin()
            np.testing.assert_allclose(found[nearest], (x, y), atol=0.1)
            assert diameters[nearest] == pytest.approx(2 * radius * SIZE, rel=0.02)
        other = "dark" if kind == "bright" else "bright"
        with pytest.raises(ToolError, match=NOTHING):
            tools.blob_detection(raster, kind=other, context=context)

    def test_sizes_and_roundness(self, make: Maker, context: RunContext) -> None:
        image = disc(80, 100, *self.CIRCLES)
        image[70:74, 10:40] = 200  # a bar
        raster = make(image, "uint8")

        def number(**options: Any) -> int:
            layer = tools.blob_detection(raster, **options, context=context)
            return len(places(context, layer))

        assert number(roundness=0) == 4
        assert number() == 3
        assert number(smallest=9) == 2
        assert number(largest=15) == 2
        with pytest.raises(ToolError, match="above the largest"):
            number(smallest=20, largest=10)

    def test_decimal_numbers_and_empty_centres(
        self, make: Maker, context: RunContext
    ) -> None:
        image = disc(80, 100, *self.CIRCLES) / 1000
        image[18:23, 58:63] = NAN
        layer = tools.blob_detection(make(image), context=context)
        assert len(places(context, layer)) == 2
        assert "are treated as 0 to 255" in log(context)


class TestLines:
    def test_a_drawing(self, make: Maker, context: RunContext) -> None:
        image = np.zeros((60, 80))
        image[20, 5:65] = 1  # from the west to the east
        image[25:56, 40] = 1  # from the north to the south
        layer = tools.line_detection(
            make(image, "uint8"),
            source="cells of a mask",
            shortest=20,
            votes=20,
            context=context,
        )
        rows = rows_of(
            context,
            layer,
            "ST_AsText(ST_Normalize(ST_GeometryN(geom, 1))), length, direction",
        )
        across = f"LINESTRING({X + 55} {Y - 205},{X + 645} {Y - 205})"
        down = f"LINESTRING({X + 405} {Y - 555},{X + 405} {Y - 255})"
        # From cell centre to cell centre: 59 and 30 cells.
        found = {row[0]: row[1:] for row in rows}
        assert set(found) == {across, down}
        assert found[across] == (pytest.approx(590, rel=1e-3), pytest.approx(90))
        assert found[down] == (pytest.approx(300, rel=1e-3), pytest.approx(0))

    @pytest.mark.parametrize(("slope", "direction"), [(1, 135), (-1, 45)])
    def test_slanted_lines(
        self, make: Maker, context: RunContext, slope: int, direction: float
    ) -> None:
        image = np.eye(50) if slope > 0 else np.eye(50)[::-1]
        layer = tools.line_detection(
            make(image), source="cells of a mask", context=context
        )
        rows = rows_of(context, layer, "length, direction")
        assert rows[0][0] == pytest.approx(49 * math.sqrt(2) * SIZE, rel=0.03)
        assert rows[0][1] == pytest.approx(direction, abs=1.5)

    def test_edges_of_an_image(self, make: Maker, context: RunContext) -> None:
        image = np.full((60, 80), 60)
        image[:, 30:] = 180
        layer = tools.line_detection(make(image, "uint8"), context=context)
        [(x, length, turn)] = rows_of(
            context, layer, "ST_X(ST_Centroid(geom)), length, direction"
        )
        # The border is at 30 cells; the line is in the cells beside it.
        assert abs((x - X) / SIZE - 30) <= 0.5
        assert length >= 55 * SIZE
        assert turn == pytest.approx(0, abs=0.1)
        with pytest.raises(ToolError, match="No straight lines"):
            tools.line_detection(make(image, "uint8"), strong=150, context=context)

    def test_settings_for_edges(self, make: Maker, context: RunContext) -> None:
        image = np.full((60, 80), 60.0)
        image[:30, 40:], image[30:, 40:] = 120, 80  # a strong and a weak half
        raster = make(image, "uint8")

        def longest(**options: Any) -> float:
            options = {"smoothing": 0, "shortest": 20, "votes": 15} | options
            layer = tools.line_detection(raster, **options, context=context)
            rows = rows_of(context, layer, "length, direction")
            return max(r[0] for r in rows if r[1] < 5 or r[1] > 175) / SIZE

        assert longest(strong=50, weak=15) > 50
        assert longest(strong=50, weak=30) < 32
        # A blur makes the weak half too weak.
        assert longest(strong=30, weak=18) > 50
        assert longest(strong=30, weak=18, smoothing=1) < 32

    def test_length_gap_and_votes(self, make: Maker, context: RunContext) -> None:
        image = np.zeros((40, 60))
        image[10, 5:25] = image[10, 29:55] = 1
        raster = make(image)

        def lengths(**options: Any) -> list[float]:
            layer = tools.line_detection(
                raster, source="cells of a mask", **options, context=context
            )
            return sorted(round(r[0] / SIZE) for r in rows_of(context, layer, "length"))

        # The gap has 4 cells.
        assert lengths(gap=4, votes=10) == [49]
        assert lengths(gap=3, votes=10, shortest=20) == [19, 25]
        assert lengths(gap=3, votes=10, shortest=21) == [25]
        with pytest.raises(ToolError, match="No straight lines"):
            lengths(votes=60)

    def test_true_metres(self, make: Maker, context: RunContext) -> None:
        image = np.zeros((40, 60))
        image[20, 5:55] = 1
        raster = make(image, srid=4326, corner=(15, 60), size=0.001)
        layer = tools.line_detection(raster, source="cells of a mask", context=context)
        [(length, true)] = rows_of(context, layer, "length, ST_Length(geom::geography)")
        assert length == pytest.approx(true, rel=1e-3)


class TestCircles:
    CIRCLES = ((40.5, 45.5, 12), (90, 40, 20))

    def test_places_and_sizes(self, make: Maker, context: RunContext) -> None:
        layer = tools.circle_detection(
            make(disc(90, 130, *self.CIRCLES), "uint8"), distance=20, context=context
        )
        rows = rows_of(
            context,
            layer,
            "ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom)), radius, ST_Area(geom)",
        )
        assert len(rows) == 2
        for x, y, radius in self.CIRCLES:
            row = min(rows, key=lambda r: abs(r[2] - radius * SIZE))
            assert (row[0] - X) / SIZE == pytest.approx(x, abs=1)
            assert (Y - row[1]) / SIZE == pytest.approx(y, abs=1)
            assert row[2] == pytest.approx(radius * SIZE, abs=1.2 * SIZE)
            assert row[3] == pytest.approx(math.pi * row[2] ** 2, rel=0.01)

    def test_settings(self, make: Maker, context: RunContext) -> None:
        raster = make(disc(90, 130, *self.CIRCLES), "uint8")

        def number(**options: Any) -> int:
            options = {"distance": 20, "context": context} | options
            return len(rows_of(context, tools.circle_detection(raster, **options), "1"))

        assert number(largest=15) == 1
        assert number(smallest=16) == 1
        assert number(distance=100) == 1
        assert number(smoothing=2, largest=15) == 1
        for options in ({"strong": 200}, {"votes": 1000}):
            with pytest.raises(ToolError, match=NOTHING):
                number(**options)
        with pytest.raises(ToolError, match="above the largest"):
            number(smallest=60)

    def test_an_empty_centre(self, make: Maker, context: RunContext) -> None:
        image = disc(90, 130, *self.CIRCLES).astype(float)
        image[41:50, 36:45] = NAN
        layer = tools.circle_detection(make(image), distance=20, context=context)
        [(radius,)] = rows_of(context, layer, "radius")
        assert radius == pytest.approx(200, abs=12)


class TestContours:
    VALUES = (
        (5, 5, 5, 0, 0),
        (5, 0, 7, 0, 3),
        (5, 5, 5, 0, 0),
        (0, 0, 0, 9, 0),
    )

    def test_outlines_follow_the_edges(self, make: Maker, context: RunContext) -> None:
        layer = tools.contours_to_polygons(make(self.VALUES, "uint8"), context=context)
        assert layer.geom_type == "MultiPolygon"
        rows = rows_of(
            context,
            layer,
            "cells, area, ST_Area(geom), ST_NumInteriorRings(ST_GeometryN(geom, 1))",
        )
        assert sorted(rows) == [
            (1, pytest.approx(100), 100, 0),
            (1, pytest.approx(100), 100, 0),
            (8, pytest.approx(800), 800, 1),
        ]
        assert sorted(boxes(context, layer)) == [
            (0, 0, 3, 3),
            (3, 3, 4, 4),
            (4, 1, 5, 2),
        ]

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({"fill_holes": True}, [1, 1, 9]),
            ({"smallest": 2}, [8]),
            ({"minimum": 6}, [1, 1]),
            ({"maximum": 0}, [1, 3, 6]),
            ({"minimum": 3, "maximum": 5}, [1, 7]),
        ],
    )
    def test_settings(
        self,
        make: Maker,
        context: RunContext,
        options: dict[str, Any],
        expected: list[int],
    ) -> None:
        layer = tools.contours_to_polygons(
            make(self.VALUES, "uint8"), **options, context=context
        )
        assert sorted(r[0] for r in rows_of(context, layer, "cells")) == expected
        [(valid,)] = rows_of(context, layer, "bool_and(ST_IsValid(geom)) OVER ()")[:1]
        assert valid

    def test_simplify(self, make: Maker, context: RunContext) -> None:
        triangle = np.tril(np.ones((40, 40)))
        raster = make(triangle, "uint8")
        rough = tools.contours_to_polygons(raster, context=context)
        smooth = tools.contours_to_polygons(raster, simplify=1, context=context)
        corners = "ST_NPoints(geom), ST_Area(geom), area"
        [(many, _, _)] = rows_of(context, rough, corners)
        [(few, area, before)] = rows_of(context, smooth, corners)
        assert many > 70
        assert few <= 7
        assert area == pytest.approx(before, rel=0.06)

    def test_true_area(self, make: Maker, context: RunContext) -> None:
        raster = make(np.ones((20, 30)), srid=3857, corner=(1_700_000, 8_000_000))
        layer = tools.contours_to_polygons(raster, context=context)
        [(area, true)] = rows_of(
            context, layer, "area, ST_Area(ST_Transform(geom, 4326)::geography)"
        )
        assert area == pytest.approx(true, rel=1e-6)

    def test_wrong_range(self, make: Maker, context: RunContext) -> None:
        with pytest.raises(ToolError, match="above the maximum"):
            tools.contours_to_polygons(
                make([[1]]), minimum=2, maximum=1, context=context
            )
        with pytest.raises(ToolError, match=NOTHING):
            tools.contours_to_polygons(make([[1]]), minimum=2, context=context)


def cut(make: Maker, image: np.ndarray, row: int, column: int, size: int = 9) -> Raster:
    """Clip a square from an image, at its place."""
    corner = (X + column * SIZE, Y - row * SIZE)
    return make(image[row : row + size, column : column + size], corner=corner)


class TestTemplates:
    def scene(self) -> np.ndarray:
        """Return noise in which the area at 5, 7 is repeated at 40, 30 and 60, 45."""
        image = noise(60, 90).astype(float)
        piece = image[7:16, 5:14]
        image[30:39, 40:49] = piece * 0.5 + 60  # darker, with less contrast
        image[45:54, 60:69] = piece + noise(9, 9, seed=3, high=30)
        return image

    def test_copies_are_found(self, make: Maker, context: RunContext) -> None:
        image = self.scene()
        layer = tools.template_matching(
            make(image), cut(make, image, 7, 5), context=context
        )
        found = boxes(context, layer)
        assert set(found[:2]) == {(5, 7, 14, 16), (40, 30, 49, 39)}
        assert found[2:] == [(60, 45, 69, 54)]
        scores = [r[0] for r in rows_of(context, layer, "score")]
        assert scores[:2] == pytest.approx([1, 1], abs=1e-4)
        piece, noisy = image[7:16, 5:14].ravel(), image[45:54, 60:69].ravel()
        assert scores[2] == pytest.approx(np.corrcoef(piece, noisy)[0, 1], abs=1e-4)

    def test_settings(self, make: Maker, context: RunContext) -> None:
        image = self.scene()
        pair = (make(image), cut(make, image, 7, 5))
        few = tools.template_matching(*pair, count=1, context=context)
        assert len(boxes(context, few)) == 1
        strict = tools.template_matching(*pair, score=0.9999, context=context)
        assert len(boxes(context, strict)) == 2
        loose = tools.template_matching(*pair, score=0.2, context=context)
        assert len(boxes(context, loose)) > 10

    def test_band(self, make: Maker, context: RunContext) -> None:
        image = self.scene()
        corner = (X + 5 * SIZE, Y - 7 * SIZE)
        piece = make([noise(9, 9), image[7:16, 5:14]], corner=corner)
        layer = tools.template_matching(
            make([noise(60, 90, seed=6), image]),
            piece,
            band=2,
            score=0.999,
            context=context,
        )
        assert len(boxes(context, layer)) == 2
        with pytest.raises(ToolError, match="no band 2"):
            tools.template_matching(make(image), piece, band=2, context=context)

    def test_empty_cells(self, make: Maker, context: RunContext) -> None:
        image = self.scene()
        template = image[7:16, 5:14].copy()
        template[:3, :3] = NAN  # does not count
        changed = image.copy()
        changed[30:33, 40:43] = 0  # so it may differ there
        changed[8, 8] = NAN  # this copy is damaged
        layer = tools.template_matching(
            make(changed), make(template), score=0.999, context=context
        )
        assert boxes(context, layer) == [(40, 30, 49, 39)]

    def test_even_areas_are_no_match(self, make: Maker, context: RunContext) -> None:
        image = np.full((30, 30), 77.0)
        with pytest.raises(ToolError, match=NOTHING):
            tools.template_matching(make(image), make(noise(5, 5)), context=context)

    def test_another_cell_size(self, make: Maker, context: RunContext) -> None:
        image = np.kron(noise(20, 20), np.ones((4, 4)))
        fine = np.kron(image[8:24, 12:28], np.ones((2, 2)))
        template = make(fine, size=SIZE / 2, corner=(X + 120, Y - 80))
        layer = tools.template_matching(
            make(image), template, score=0.99, context=context
        )
        assert boxes(context, layer) == [(12, 8, 28, 24)]
        assert "cell size of the image" in log(context)

    @pytest.mark.parametrize(
        ("template", "message"),
        [
            (np.full((3, 3), 5), "only one value"),
            ([[1, 2]], "only one value"),
            (np.arange(400).reshape(20, 20), "larger than the image"),
        ],
    )
    def test_useless_templates(
        self, make: Maker, context: RunContext, template: Any, message: str
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.template_matching(
                make(noise(10, 10)), make(template), context=context
            )


class TestText:
    @pytest.fixture(params=["dark", "bright"])
    def page(self, request: pytest.FixtureRequest) -> np.ndarray:
        """Return a page with two words and some shapes."""
        image = np.full((140, 300), 240, np.uint8)
        cv2.putText(image, "ZAGREB", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 10, 3)
        cv2.putText(image, "Split", (180, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, 10, 3)
        cv2.circle(image, (250, 30), 9, 10, -1)
        cv2.line(image, (5, 130), (150, 80), 10, 2)
        return image if request.param == "dark" else 255 - image

    def test_words_are_found(
        self, make: Maker, context: RunContext, page: np.ndarray
    ) -> None:
        layer = tools.find_text_areas(make(page, "uint8"), context=context)
        rows = sorted(
            zip(
                boxes(context, layer),
                rows_of(context, layer, "letters, height"),
                strict=True,
            )
        )
        assert len(rows) == 2
        ink = page != page[0, 0]
        for (box, (letters, height)), number, area in zip(
            rows, (6, 5), ((0, 150, 0, 60), (170, 300, 60, 140)), strict=True
        ):
            left, right, top, bottom = area
            down, across = np.nonzero(ink[top:bottom, left:right])
            expected = (left + across.min(), top + down.min())
            expected += (left + across.max() + 1, top + down.max() + 1)
            np.testing.assert_allclose(box, expected, atol=2)
            # Letters that touch count as one, and two parts of an i as two.
            assert abs(letters - number) <= 1
            assert height == pytest.approx((box[3] - box[1]) * SIZE, rel=1e-3)

    def test_settings(self, make: Maker, context: RunContext) -> None:
        image = np.full((80, 260), 240, np.uint8)
        cv2.putText(image, "MAP 12", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 10, 3)
        raster = make(image, "uint8")

        def number(**options: Any) -> int:
            layer = tools.find_text_areas(raster, **options, context=context)
            return len(boxes(context, layer))

        assert number(letters=2, gap=0.2) == 2
        assert number(letters=3, gap=0.2) == 1
        assert number(letters=2, gap=3) == 1
        for options in ({"smallest": 40}, {"largest": 12}, {"letters": 20}):
            with pytest.raises(ToolError, match=NOTHING):
                number(**options)
        with pytest.raises(ToolError, match="above the greatest"):
            number(smallest=70)


def test_errors_of_opencv_are_explained() -> None:
    with (
        pytest.raises(ToolError, match="cannot be processed"),
        image_features.opencv(),
    ):
        cv2.GaussianBlur(np.zeros((3, 3)), (2, 2), 1)


def test_blobs_among_faint_spots(make: Maker, context: RunContext) -> None:
    """Spots at one level only gave outlines, but no points, so the sizes were mixed up."""
    image = disc(60, 90, (30.5, 40.5, 8), low=20)
    image[4:12, 4:12] = image[4:12, 40:48] = 31  # only the level 25 is in between
    result = tools.blob_detection(make(image, "uint8"), context=context)
    [(diameter,)] = rows_of(context, result, "diameter / 10")
    assert diameter == pytest.approx(16, abs=0.6)
    # Noise has many spots at one level.
    tools.blob_detection(make(noise(40, 40), "uint8"), smallest=3, context=context)


def test_limits_beyond_the_type(make: Maker, context: RunContext) -> None:
    raster = make(np.arange(9.0).reshape(3, 3))
    result = tools.contours_to_polygons(raster, maximum=1e300, context=context)
    assert rows_of(context, result, "cells") == [(9,)]
    with pytest.raises(ToolError, match=NOTHING):
        tools.find_text_areas(raster, largest=1e300, context=context)
