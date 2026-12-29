"""Image tools that put images in their place, align and straighten them."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import rasterio
from image_files import (
    NAN,
    SIZE,
    Maker,
    X,
    Y,
    bands,
    cells,
    dtype_of,
    file_context,
    log,
    noise,
    same,
)
from mapviewer import File, Raster, RunContext, ToolError, library, tools
from mapviewer.library import _images, image_registration
from mapviewer.library._raster import open_raster
from scipy import ndimage

from conftest import requires_gdal

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def texture(rows: Any, columns: Any, detail: float = 4, seed: int = 11) -> np.ndarray:
    """Return a smooth random image at any place, also between cells."""
    waves = np.random.default_rng(seed)
    result = np.zeros(np.broadcast(rows, columns).shape)
    for _ in range(60):
        length = detail * waves.uniform(1.5, 12)
        angle, phase = waves.uniform(0, 2 * np.pi, 2)
        across = columns * np.cos(angle) + rows * np.sin(angle)
        result += np.cos(2 * np.pi * across / length + phase)
    return 128 + 5 * result


def picture(height: int, width: int, move: Callable | None = None) -> np.ndarray:
    """Draw the texture, with each cell read from another place."""
    rows, columns = np.mgrid[:height, :width] + 0.5
    if move:
        rows, columns = move(rows, columns)
    return texture(rows, columns)


def image_file(folder: Path, image: np.ndarray, name: str = "scan.png") -> File:
    """Save rows, columns (and red, green, blue) as a picture."""
    data = image[..., ::-1] if image.ndim == 3 else image
    done, content = cv2.imencode(Path(name).suffix, data)
    assert done
    path = folder / name
    path.write_bytes(content.tobytes())
    return File(path, name)


def points(*rows: tuple[float, ...]) -> str:
    return "\n".join(", ".join(repr(float(v)) for v in row) for row in rows)


# --- georeferencing


@requires_gdal
class TestGeoreference:
    # Cells of 5 metres; the corner at 1000, 2000.
    PLAIN = ((0, 0, 1000, 2000), (40, 0, 1200, 2000), (0, 30, 1000, 1850))

    def test_an_exact_position(self, tmp_path: Path, run: RunContext) -> None:
        image = noise(30, 40).astype(np.uint8)
        result = tools.georeference_image(
            image_file(tmp_path, image),
            points=points(*self.PLAIN),
            crs=3765,
            context=run,
        )
        with rasterio.open(result.path) as file:
            assert file.crs.to_epsg() == 3765
            assert tuple(file.bounds) == pytest.approx((1000, 1850, 1200, 2000))
            assert file.shape == (30, 40)
        same(result, image)
        assert result.name == "scan"
        assert "Mean error (root mean square): 0 metres" in re.sub(
            r"[\d.]+e-1\d", "0", log(run)
        )

    def test_a_turned_colour_scan(self, tmp_path: Path, run: RunContext) -> None:
        image = noise(30, 40, 3).astype(np.uint8)
        # Turned by 90 degrees: the columns run to the south.
        text = points((0, 0, 100, 100), (40, 0, 100, 60), (0, 30, 70, 100))
        result = tools.georeference_image(
            image_file(tmp_path, image, "a.tif"),
            points=text,
            crs="EPSG:3765",
            resampling="nearest",
            cell_size=1,
            context=run,
        )
        expected = np.rot90(image.transpose(2, 0, 1), -1, axes=(1, 2))
        np.testing.assert_array_equal(bands(result), expected)

    def test_errors_of_the_points(self, tmp_path: Path, run: RunContext) -> None:
        controls = (*self.PLAIN, (40, 30, 1204, 1853))
        # The least squares solution shares the error of 5 metres equally.
        tools.georeference_image(
            image_file(tmp_path, noise(30, 40)),
            points=points(*controls),
            crs=3765,
            context=run,
        )
        text = log(run)
        for number in (1, 2, 3, 4):
            assert f"Point {number}: 1.25 metres from its place" in text
        assert "Mean error (root mean square): 1.25 metres" in text

    @pytest.mark.parametrize(
        ("kind", "count", "tolerance"),
        [("second order", 9, 1e-6), ("third order", 12, 1e-6), ("flexible", 16, 2)],
    )
    def test_bent_images(
        self, tmp_path: Path, run: RunContext, kind: str, count: int, tolerance: float
    ) -> None:
        def bend(column: float, row: float) -> tuple[float, float]:
            return column + 0.002 * column * row, 100 - row + 0.001 * column**2

        side = math.ceil(math.sqrt(count))
        steps = np.linspace(0, 100, side)
        controls = [(c, r, *bend(c, r)) for r in steps for c in steps]
        # The brightness is the column, so it tells where a cell came from.
        image = np.tile(np.arange(100), (100, 1)) + 0.5
        result = tools.georeference_image(
            image_file(tmp_path, (image * 2).astype(np.uint8)),
            points=points(*controls),
            crs=3765,
            transformation=kind,
            context=run,
        )
        with open_raster(result) as reader:
            for column, row in ((30, 40), (70, 20), (55, 80)):
                x, y = bend(column, row)
                [value] = reader.at(1, np.array([x]), np.array([y]), smooth=True)
                assert value / 2 == pytest.approx(column, abs=1.5)
        shown = re.search(r"Mean error .*: (\S+) metres", log(run))
        assert (shown is None) == (kind == "flexible")
        if shown:
            assert float(shown[1]) < tolerance

    @pytest.mark.filterwarnings("ignore:Dataset has no geotransform")
    @pytest.mark.parametrize(
        ("dtype", "count", "alpha"),
        [
            ("uint8", 4, True),
            ("uint8", 1, False),
            ("int16", 1, False),
            ("uint32", 1, False),
            ("float32", 2, False),
        ],
    )
    def test_cells_around_a_turned_image_are_empty(
        self, tmp_path: Path, run: RunContext, dtype: str, count: int, alpha: bool
    ) -> None:
        path = tmp_path / "scan.tif"
        options = {"photometric": "RGB", "alpha": "YES"} if alpha else {}
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=20,
            height=20,
            count=count,
            dtype=dtype,
            **options,
        ) as file:
            data = np.full((count, 20, 20), 100, dtype)
            if alpha:
                data[3], data[3, 8:12, 8:12] = 255, 0
            file.write(data)
        # Turned by 45 degrees around the corner.
        text = points((0, 0, 0, 0), (20, 0, 20, -20), (0, 20, -20, -20))
        result = bands(
            tools.georeference_image(
                File(path, "scan.tif"),
                points=text,
                crs=3765,
                resampling="nearest",
                context=run,
            )
        )
        assert len(result) == (3 if alpha else count)
        assert np.isnan(result[:, [0, 0, -1, -1], [0, -1, 0, -1]]).all()
        middle = result[:, result.shape[1] // 2, result.shape[2] // 2]
        assert np.isnan(middle).all() if alpha else (middle == 100).all()
        assert set(np.unique(result[~np.isnan(result)])) == {100}

    @pytest.mark.filterwarnings("ignore:Dataset has no geotransform")
    def test_resampling_and_colour_tables(
        self, tmp_path: Path, run: RunContext
    ) -> None:
        path = tmp_path / "map.png"
        with rasterio.open(
            path, "w", driver="PNG", width=4, height=4, count=1, dtype="uint8"
        ) as file:
            file.write(np.array([[0, 1, 0, 1]] * 4, "uint8"), 1)
            file.write_colormap(1, {0: (10, 20, 30, 255), 1: (200, 100, 50, 255)})
        text = points((0, 0, 0, 40), (4, 0, 40, 40), (0, 4, 0, 0))
        result = tools.georeference_image(
            File(path, "map.png"), points=text, crs=3765, context=run
        )
        np.testing.assert_array_equal(
            bands(result)[:, 0], [[10, 200] * 2, [20, 100] * 2, [30, 50] * 2]
        )
        turned = points((0, 0, 0, 40), (4, 0, 28, 12), (0, 4, -28, 12))
        smooth, plain = (
            bands(
                tools.georeference_image(
                    File(path, "map.png"),
                    points=turned,
                    crs=3765,
                    resampling=method,
                    cell_size=4,
                    context=run,
                )
            )[0]
            for method in ("cubic", "nearest")
        )
        assert set(plain[~np.isnan(plain)]) == {10, 200}
        assert len(set(smooth[~np.isnan(smooth)])) > 5
        assert np.isnan(plain[0, 0])

    @pytest.mark.parametrize(
        ("text", "options", "message"),
        [
            ("", {}, "four numbers"),
            ("1 2 3 4 5", {}, "5 numbers were found"),
            ("1, 2, a, 4", {}, '"a" is not a number'),
            ("1, 2, nan, 4", {}, '"nan" is not a number'),
            (points(*PLAIN[:2]), {}, "at least 3 points; there are 2"),
            (points(*PLAIN), {"transformation": "second order"}, "at least 6"),
            (points(*PLAIN), {"transformation": "flexible"}, "at least 4"),
            (points(*PLAIN, PLAIN[0]), {}, "same position in the image"),
            (points(*PLAIN, (9, 9, 1000, 2000)), {}, "same position on the map"),
            (
                points((0, 0, 0, 0), (10, 10, 50, -50), (20, 20, 100, -100)),
                {},
                "one line",
            ),
            (
                points((0, 0, 0, 0), (10, 0, 50, -50), (20, 0, 100, -90)),
                {},
                "one line",
            ),
            (
                points((99, 99, 0, 0), (200, 99, 50, 0), (99, 200, 0, 50)),
                {},
                "outside of the image",
            ),
            (points(*PLAIN), {"cell_size": 0.001}, "larger cell size"),
            (points(*PLAIN), {"cell_size": 1e6}, "smaller than a cell"),
            (points(*PLAIN), {"crs": 123456}, "Unknown coordinate system"),
        ],
    )
    def test_wrong_use(
        self,
        tmp_path: Path,
        run: RunContext,
        text: str,
        options: dict[str, Any],
        message: str,
    ) -> None:
        settings = {"crs": 3765, "points": text} | options
        with pytest.raises(ToolError, match=message):
            tools.georeference_image(
                image_file(tmp_path, noise(30, 40)), **settings, context=run
            )

    def test_files_are_checked(self, tmp_path: Path, run: RunContext) -> None:
        settings = {"crs": 3765, "points": points(*self.PLAIN), "context": run}
        other = tmp_path / "a.vrt"
        other.write_text("<VRTDataset/>")
        with pytest.raises(ToolError, match="cannot read"):
            tools.georeference_image(File(other), **settings)
        disguised = tmp_path / "b.png"
        disguised.write_text("<VRTDataset rasterXSize='1' rasterYSize='1'/>")
        with pytest.raises(ToolError, match=r"b\.png") as caught:
            tools.georeference_image(File(disguised, "b.png"), **settings)
        assert str(tmp_path) not in str(caught.value)


# --- alignment


def moved(right: float, down: float, turn: float = 0, scale: float = 1) -> Callable:
    """Return where the content of a cell comes from, around the middle at 60, 60."""
    angle = math.radians(turn)

    def move(rows: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = (columns - 60) * scale, (rows - 60) * scale
        return (
            60 + down + x * math.sin(angle) + y * math.cos(angle),
            60 + right + x * math.cos(angle) - y * math.sin(angle),
        )

    return move


class TestAlign:
    @pytest.mark.parametrize(
        ("movement", "move"),
        [
            ("shift", moved(3.4, -2.2)),
            ("shift", moved(-11, 7.5)),
            ("shift and turn", moved(2, 1.5, turn=3)),
            ("affine", moved(-2, 1, turn=-2, scale=1.03)),
        ],
    )
    def test_the_image_fits_afterwards(
        self, make: Maker, run: RunContext, movement: str, move: Callable
    ) -> None:
        reference = picture(120, 120)
        image = picture(120, 120, move)
        result = cells(
            tools.align_image_to_reference(
                make(image), make(reference), movement=movement, context=run
            )
        )
        known = ~np.isnan(result)
        assert known.mean() > 0.8
        inner = np.zeros(known.shape, bool)
        inner[15:-15, 15:-15] = True
        assert known[inner].all()
        off = np.abs(result - reference)[inner]
        assert off.max() < 0.1 * np.ptp(reference)
        assert off.mean() < 0.02 * np.ptp(reference)

    def test_the_log_and_empty_cells(self, make: Maker, run: RunContext) -> None:
        # What was at column 60 is now at 57, so it has to move 3 cells to the east.
        image = picture(120, 120, moved(3, 0))
        image[50:60, 20:40] = -9999
        result = cells(
            tools.align_image_to_reference(
                make(image, nodata=-9999),
                make(picture(120, 120)),
                resampling="nearest",
                context=run,
            )
        )
        shown = re.search(r"moves (\S+) m to the east and (\S+) m north", log(run))
        assert shown
        assert float(shown[1]) == pytest.approx(3 * SIZE, abs=0.3)
        assert float(shown[2]) == pytest.approx(0, abs=0.3)
        gap = np.isnan(result)
        assert gap[:, :2].all()
        assert gap[50:60, 23:43].all()
        assert gap[:, 4:].sum() <= 10 * 20 + 40

    def test_reference_with_other_cells_and_type(
        self, make: Maker, run: RunContext
    ) -> None:
        reference = picture(240, 240, lambda r, c: (r / 2, c / 2))
        image = picture(120, 120, moved(2.5, 2.5))
        result = tools.align_image_to_reference(
            make(np.stack([image, 255 - image]), "uint8"),
            make(reference * 50, "int32", size=SIZE / 2),
            context=run,
        )
        assert dtype_of(result) == "uint8"
        found = bands(result)
        expected = picture(120, 120)
        inner = (slice(5, -5), slice(5, -5))
        np.testing.assert_allclose(found[0][inner], expected[inner], atol=12)
        assert np.nanmax(np.abs(found[0] + found[1] - 255)) <= 2

    def test_not_possible(self, make: Maker, run: RunContext) -> None:
        image = make(picture(60, 60))
        far = make(picture(60, 60), corner=(X + 10_000, Y))
        for other, message in (
            (far, "do not overlap"),
            (make(np.ones((60, 60))), "same value everywhere"),
            (make(noise(60, 60)), "do not agree|too different"),
        ):
            with pytest.raises(ToolError, match=message):
                tools.align_image_to_reference(image, other, context=run)
        with pytest.raises(ToolError, match="no band 2"):
            tools.align_image_to_reference(image, image, reference_band=2, context=run)


class TestKeypoints:
    @pytest.fixture
    def reference(self) -> np.ndarray:
        """Return a detailed image."""
        return cv2.GaussianBlur(noise(300, 300).astype(np.float32), (0, 0), 2) * 4 - 380

    @pytest.mark.parametrize(
        ("movement", "matrix"),
        [
            ("shift, turn and scale", [[0.8, -0.6, 150], [0.6, 0.8, -20], [0, 0, 1]]),
            ("affine", [[1.1, 0.1, 20], [-0.2, 0.9, 60], [0, 0, 1]]),
            ("perspective", [[1, 0.1, 20], [0.05, 1, 20], [0.0006, 0.0003, 1]]),
        ],
    )
    def test_the_image_gets_its_place(
        self,
        make: Maker,
        run: RunContext,
        reference: np.ndarray,
        movement: str,
        matrix: list[list[float]],
    ) -> None:
        forward = np.array(matrix)
        # The image shows the places of the reference that the matrix leads to.
        rows, columns = np.mgrid[:200, :200]
        x, y = (
            sum(f * v for f, v in zip(line, (columns, rows, 1), strict=True))
            for line in forward[:2]
        )
        below = forward[2, 0] * columns + forward[2, 1] * rows + 1
        image = ndimage.map_coordinates(reference, [y / below, x / below], order=1)
        result = tools.register_by_keypoints(
            make(image, "uint8", srid=4326, corner=(0, 0), size=0.1),
            make(reference, "uint8"),
            movement=movement,
            context=run,
        )
        with rasterio.open(result.path) as file:
            assert file.crs.to_epsg() == 32633
        # Compare both at the same places on the map.
        with open_raster(result) as reader:
            u, v = np.meshgrid(np.arange(60, 220, 7), np.arange(40, 220, 7))
            xs, ys = X + (u + 0.5) * SIZE, Y - (v + 0.5) * SIZE
            found = reader.at(1, xs.ravel(), ys.ravel(), smooth=True).reshape(u.shape)
        known = ~np.isnan(found)
        assert known.mean() > 0.4
        off = np.abs(found - reference.clip(0, 255)[v, u])[known]
        assert np.median(off) < 6
        assert "pairs of points fit" in log(run)

    def test_cell_size_and_tolerance(
        self, make: Maker, run: RunContext, reference: np.ndarray
    ) -> None:
        # An image with half as many cells to a side.
        small = cv2.resize(reference, (150, 150), interpolation=cv2.INTER_AREA)
        result = tools.register_by_keypoints(
            make(small, "uint8", corner=(0, 0)),
            make(reference, "uint8"),
            tolerance=1,
            resampling="nearest",
            context=run,
        )
        with rasterio.open(result.path) as file:
            assert file.transform.a == pytest.approx(2 * SIZE, rel=0.01)
            assert file.bounds.left == pytest.approx(X, abs=SIZE)
            assert file.bounds.top == pytest.approx(Y, abs=SIZE)
        few = re.search(r"(\d+) pairs", log(run))
        tools.register_by_keypoints(
            make(small, "uint8"), make(reference, "uint8"), tolerance=9, context=run
        )
        many = re.findall(r"(\d+) pairs", log(run))[-1]
        assert few
        assert int(few[1]) <= int(many)

    def test_different_images(
        self, make: Maker, run: RunContext, reference: np.ndarray
    ) -> None:
        for image in (noise(200, 200, seed=8), np.ones((50, 50)), np.eye(3)):
            with pytest.raises(ToolError, match="Not enough points"):
                tools.register_by_keypoints(make(image), make(reference), context=run)


# --- measuring


class TestPhaseCorrelation:
    @pytest.mark.parametrize(("right", "down"), [(5, 3), (-4.5, 2.25), (0, 0)])
    def test_shift(
        self, make: Maker, run: RunContext, right: float, down: float
    ) -> None:
        first = make(picture(100, 120))
        # The content lies further right and down in the second image.
        second = make(picture(100, 120, lambda r, c: (r - down, c - right)))
        values = tools.phase_correlation_shift(first, second, context=run).values
        assert values["Shift to the east (m)"] == pytest.approx(right * SIZE, abs=0.2)
        assert values["Shift to the north (m)"] == pytest.approx(-down * SIZE, abs=0.2)
        assert values["Shift to the right (cells)"] == pytest.approx(right, abs=0.02)
        assert values["Shift down (cells)"] == pytest.approx(down, abs=0.02)
        length = math.hypot(right, down) * SIZE
        assert values["Distance (m)"] == pytest.approx(length, abs=0.3)
        if length:
            direction = math.degrees(math.atan2(right, -down)) % 360
            assert values["Direction (degrees)"] == pytest.approx(direction, abs=0.5)
        assert values["Agreement after the shift (0 to 1)"] > 0.7

    def test_gaps_and_unclear_images(self, make: Maker, run: RunContext) -> None:
        first, second = picture(100, 100), picture(100, 100, lambda r, c: (r, c - 4))
        second[40:50, 40:50] = NAN
        values = tools.phase_correlation_shift(
            make(first), make(second), context=run
        ).values
        assert values["Shift to the right (cells)"] == pytest.approx(4, abs=0.02)
        assert "not clear" not in log(run)
        tools.phase_correlation_shift(
            make(noise(60, 60)), make(noise(60, 60, seed=4)), context=run
        )
        assert "not clear" in log(run)
        with pytest.raises(ToolError, match="too small"):
            tools.phase_correlation_shift(
                make(noise(6, 6)), make(noise(6, 6)), context=run
            )

    def test_bands(self, make: Maker, run: RunContext) -> None:
        image = picture(64, 64)
        both = make([noise(64, 64), image])
        values = tools.phase_correlation_shift(
            make(image), both, second_band=2, context=run
        ).values
        assert values["Agreement after the shift (0 to 1)"] == pytest.approx(
            1, abs=0.05
        )


class TestDisplacement:
    def test_parts_move_differently(self, make: Maker, run: RunContext) -> None:
        first = picture(100, 160)

        def move(rows: np.ndarray, columns: np.ndarray) -> tuple:
            left = columns < 80
            return rows - np.where(left, 2, -1), columns - np.where(left, 3, 0)

        result = tools.displacement_field(
            make(first), make(picture(100, 160, move)), context=run
        )
        east, north, distance = bands(result)
        west_half, east_half = (
            (slice(20, 80), slice(20, 60)),
            (slice(20, 80), slice(100, 140)),
        )
        assert np.median(east[west_half]) == pytest.approx(30, abs=2)
        assert np.median(north[west_half]) == pytest.approx(-20, abs=2)
        assert np.median(east[east_half]) == pytest.approx(0, abs=2)
        assert np.median(north[east_half]) == pytest.approx(10, abs=2)
        np.testing.assert_allclose(distance, np.hypot(east, north), rtol=1e-5)
        with rasterio.open(result.path) as file:
            assert file.descriptions == ("east", "north", "distance")

    def test_window_levels_and_gaps(self, make: Maker, run: RunContext) -> None:
        first, second = picture(200, 200), picture(200, 200, lambda r, c: (r, c - 16))
        second[10:20, 10:20] = NAN
        pair = (make(first), make(second))
        inner = (slice(60, 140), slice(60, 140))
        far = bands(tools.displacement_field(*pair, window=21, context=run))
        assert np.median(far[0][inner]) == pytest.approx(160, abs=2)
        assert np.isnan(far[:, 10:20, 10:20]).all()
        assert np.count_nonzero(np.isnan(far[0])) == 100
        near = bands(tools.displacement_field(*pair, levels=1, window=21, context=run))
        assert abs(np.median(near[0][inner]) - 160) > 20
        small = bands(tools.displacement_field(*pair, window=9, context=run))
        assert small[0][inner].std() > far[0][inner].std()

    def test_nothing_moved(self, make: Maker, run: RunContext) -> None:
        raster = make(picture(50, 50), "uint8")
        np.testing.assert_allclose(
            bands(tools.displacement_field(raster, raster, context=run)), 0, atol=5
        )


def test_bands_of_both_images(make: Maker, run: RunContext) -> None:
    """The first bands are noise; the second ones show the same, moved by 2 cells."""
    other = [noise(120, 120, seed=s) for s in (3, 4)]
    first = make([other[0], picture(120, 120)])
    second = make([other[1], picture(120, 120, lambda r, c: (r, c - 2))])
    options = {"band": 2, "second_band": 2, "context": run}
    values = tools.phase_correlation_shift(first, second, **options).values
    assert values["Shift to the right (cells)"] == pytest.approx(2, abs=0.02)
    east = cells(tools.displacement_field(first, second, **options))
    assert np.median(east) == pytest.approx(20, abs=0.5)
    options = {"band": 2, "reference_band": 2, "context": run}
    aligned = tools.align_image_to_reference(second, first, **options)
    np.testing.assert_allclose(
        cells(aligned, 2)[5:-5, 5:-5], picture(120, 120)[5:-5, 5:-5], atol=1
    )
    for settings in ({"band": 3}, {"reference_band": 3}):
        for tool in (tools.align_image_to_reference, tools.register_by_keypoints):
            with pytest.raises(ToolError, match="no band 3"):
                tool(second, first, **settings, context=run)


# --- one image


class TestLensDistortion:
    OPTIONS = (
        {"k1": -0.2},
        {"k1": 0.1, "k2": 0.05},
        {"k3": 0.4},
        {"p1": 0.02},
        {"p2": -0.03},
    )

    @pytest.mark.parametrize("options", OPTIONS, ids=str)
    def test_same_as_opencv(
        self, make: Maker, run: RunContext, options: dict[str, float]
    ) -> None:
        image = picture(60, 80)
        names = ("k1", "k2", "p1", "p2", "k3")
        camera = np.array([[90, 0, 41.5], [0, 90, 28.5], [0, 0, 1.0]])
        expected = cv2.undistort(
            image, camera, np.array([options.get(n, 0.0) for n in names])
        )
        result = cells(
            tools.correct_lens_distortion(
                make(image, "float64"),
                **options,
                focal_length=90,
                centre_column=42,
                centre_row=29,
                context=run,
            )
        )
        known = ~np.isnan(result)
        inner = known & (expected != 0)
        inner[[0, -1]] = inner[:, [0, -1]] = False
        assert inner.mean() > 0.7
        # OpenCV reads between cells in steps of 1/32.
        off = np.abs(result - expected)[inner]
        assert np.percentile(off, 95) < 1.5

    def test_places_are_computed_by_hand(self, make: Maker, run: RunContext) -> None:
        # The value is the column, so the result says where a cell came from.
        image = np.tile(np.arange(101) + 0.5, (101, 1))
        raster = make(image, "float64")
        result = cells(tools.correct_lens_distortion(raster, k1=-0.2, context=run))
        # 40 cells right of the middle; the focal length is 101 cells.
        r = 40 / 101
        assert result[50, 90] == pytest.approx(50.5 + 40 * (1 - 0.2 * r * r))
        assert result[50, 50] == pytest.approx(50.5)
        stretched = cells(tools.correct_lens_distortion(raster, k1=0.2, context=run))
        assert np.isnan(stretched[0, 0])
        nearest = cells(
            tools.correct_lens_distortion(
                raster, k1=-0.2, resampling="nearest", context=run
            )
        )
        np.testing.assert_array_equal(nearest % 1, 0.5)

    def test_classes_are_not_mixed(self, make: Maker, run: RunContext) -> None:
        colours = {1: (255, 0, 0, 255), 9: (0, 255, 0, 255)}
        image = np.where(noise(30, 30) > 127, 1, 9)
        result = tools.correct_lens_distortion(
            make(image, "uint8", colours=colours), k1=0.3, context=run
        )
        found = cells(result)
        assert set(found[~np.isnan(found)]) == {1, 9}

    def test_without_coefficients(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="at least one coefficient"):
            tools.correct_lens_distortion(make([[1]]), context=run)


class TestPerspective:
    def test_an_oblique_board(self, make: Maker, run: RunContext) -> None:
        """A chess board seen from the side becomes one with equal squares."""
        board = np.kron(np.indices((6, 6)).sum(axis=0) % 2, np.ones((10, 10)))
        seen = np.array([[20, 15], [70, 25], [75, 80], [10, 70]], np.float32)
        flat = np.array([[0, 0], [60, 0], [60, 60], [0, 60]], np.float32)
        matrix = cv2.getPerspectiveTransform(flat, seen)
        # Each cell of the photo gets the colour of the place on the board.
        rows, columns = np.mgrid[:100, :100] + 0.5
        places = cv2.perspectiveTransform(
            np.stack([columns, rows], -1).reshape(1, -1, 2), np.linalg.inv(matrix)
        ).reshape(100, 100, 2)
        inside = ((places >= 0) & (places < 60)).all(axis=-1)
        index = np.where(inside[..., None], places, 0).astype(int)
        photo = np.where(inside, 50 + 150 * board[index[..., 1], index[..., 0]], 0)
        corners = "; ".join(f"{X + x * SIZE}, {Y - y * SIZE}" for x, y in seen)
        result = tools.perspective_correction(
            make(photo),
            corners=corners,
            width=600,
            height=600,
            resampling="nearest",
            context=run,
        )
        found = cells(result)
        assert found.shape == (60, 60)
        assert np.mean(found == 50 + 150 * board) > 0.93
        with rasterio.open(result.path) as file:
            assert file.bounds.left == pytest.approx(X + 100)
            assert file.bounds.top == pytest.approx(Y - 150)

    def test_a_rectangle_is_only_cut_out(self, make: Maker, run: RunContext) -> None:
        image = noise(10, 12)
        corners = (
            f"{X + 20} {Y - 30} {X + 90} {Y - 30} {X + 90} {Y - 80} {X + 20} {Y - 80}"
        )
        result = tools.perspective_correction(
            make(image, "uint8"), corners=corners, context=run
        )
        same(result, image[3:8, 2:9])

    def test_size_and_resampling(self, make: Maker, run: RunContext) -> None:
        image = np.tile([0, 100], (4, 2))
        corners = f"{X},{Y};{X + 40},{Y};{X + 40},{Y - 40};{X},{Y - 40}"
        options = {"corners": corners, "width": 80, "context": run}
        raster = make(image, "uint8")
        smooth = cells(tools.perspective_correction(raster, **options))
        assert smooth.shape == (4, 8)
        assert smooth[0].tolist() == [0, 25, 75, 75, 25, 25, 75, 100]
        plain = tools.perspective_correction(raster, resampling="nearest", **options)
        assert cells(plain)[0].tolist() == [0, 0, 100, 100, 0, 0, 100, 100]
        tall = tools.perspective_correction(raster, height=10, **options)
        assert cells(tall).shape == (1, 8)

    @pytest.mark.parametrize(
        ("corners", "message"),
        [
            ("1 2 3", "8 numbers"),
            ("a b c d e f g h", "not a number"),
            ("0,40; 0,0; 40,0; 40,40", "clockwise"),
            ("0,40; 40,0; 40,40; 0,0", "clockwise"),
            ("0,40; 10,40; 20,40; 30,40", "clockwise"),
            ("0,40; 0,40; 40,0; 0,0", "clockwise"),
            ("900,940; 940,940; 940,900; 900,900", "outside"),
        ],
    )
    def test_wrong_corners(
        self, make: Maker, run: RunContext, corners: str, message: str
    ) -> None:
        raster = make(np.ones((4, 4)), corner=(0, 40))
        with pytest.raises(ToolError, match=message):
            tools.perspective_correction(raster, corners=corners, context=run)


@pytest.mark.parametrize(
    ("tool", "options"),
    [
        ("correct_lens_distortion", {"k1": -0.4, "p1": 0.05}),
        (
            "perspective_correction",
            {
                "corners": f"{X + 20},{Y - 10}; {X + 250},{Y - 60};"
                f" {X + 300},{Y - 280}; {X + 40},{Y - 200}"
            },
        ),
    ],
)
def test_blocks_and_empty_cells(
    make: Maker,
    run: RunContext,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    options: dict[str, Any],
) -> None:
    image = picture(33, 41)
    results = []
    for number in (-9999.0, 1e6):
        image[10:15, 12:20] = number
        if number > 0:
            monkeypatch.setattr(_images, "BLOCK", 9)
        both = np.where(image == number, number, np.stack([image, 200 - image]))
        raster = make(both, nodata=number)
        results.append(bands(tools[tool](raster, **options, context=run)))
    np.testing.assert_allclose(results[0], results[1], rtol=1e-6)
    assert np.isnan(results[0]).any()
    known = results[0][~np.isnan(results[0])]
    assert known.min() > -100
    assert known.max() < 400


# --- photos


class TestStitching:
    @pytest.fixture
    def scene(self) -> np.ndarray:
        """Return a detailed colour image."""
        image = np.stack([noise(300, 520, seed=s) for s in (1, 2, 3)], -1)
        smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2.5) * 5 - 510
        return smooth.clip(0, 255).astype(np.uint8)

    @pytest.mark.parametrize("file_type", ["PNG", "JPEG"])
    def test_two_photos(
        self, tmp_path: Path, run: RunContext, scene: np.ndarray, file_type: str
    ) -> None:
        photos = [
            image_file(tmp_path, scene[:, :320], "a.png"),
            image_file(tmp_path, scene[:, 200:], "b.tif"),
        ]
        result = tools.stitch_photos(photos, file_type=file_type, context=run)
        assert result.path.name == (
            "stitched.png" if file_type == "PNG" else "stitched.jpg"
        )
        content = np.frombuffer(result.path.read_bytes(), np.uint8)
        found = cv2.imdecode(content, cv2.IMREAD_COLOR)
        assert found is not None
        found = found[..., ::-1]
        assert abs(found.shape[0] - 300) <= 6
        assert abs(found.shape[1] - 520) <= 6
        # The picture shows the scene, moved by a few cells at most.
        middle = found[20:-20, 20:-20].astype(np.float32)
        scores = cv2.matchTemplate(
            scene.astype(np.float32), middle[:240, :460], cv2.TM_CCOEFF_NORMED
        )
        assert scores.max() > 0.9

    def test_a_photo_that_does_not_fit(
        self, tmp_path: Path, run: RunContext, scene: np.ndarray
    ) -> None:
        photos = [
            image_file(tmp_path, scene[:, :320], "a.png"),
            image_file(tmp_path, scene[:, 200:], "b.png"),
            image_file(tmp_path, noise(300, 300), "other.png"),
        ]
        tools.stitch_photos(photos, context=run)
        assert "other.png does not fit" in log(run)
        assert "a.png" not in log(run)
        with pytest.raises(ToolError, match="more overlap"):
            tools.stitch_photos(photos[1:], context=run)

    def test_scene_is_passed_on(
        self,
        tmp_path: Path,
        run: RunContext,
        scene: np.ndarray,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        wanted = []
        create: Any = getattr(cv2, "Stitcher_create")  # noqa: B009

        def spy(mode: int) -> Any:
            wanted.append(mode)
            return create(mode)

        monkeypatch.setattr(image_registration.cv2, "Stitcher_create", spy)
        photos = [
            image_file(tmp_path, scene[:, :320], "a.png"),
            image_file(tmp_path, scene[:, 200:], "b.png"),
        ]
        tools.stitch_photos(photos, scene="from one place", context=run)
        assert wanted == [cv2.Stitcher_PANORAMA]

    def test_wrong_files(self, tmp_path: Path, run: RunContext) -> None:
        photo = image_file(tmp_path, noise(20, 20))
        text = tmp_path / "a.txt"
        text.write_text("no photo")
        for photos, message in (
            ([photo], "2 to 50"),
            ([photo] * 51, "2 to 50"),
            ([photo, File(text)], "cannot read a.txt"),
            ([photo, photo], "overlap"),
        ):
            with pytest.raises(ToolError, match=message):
                tools.stitch_photos(photos, context=run)


def test_a_photo_with_16_bits(tmp_path: Path, make: Maker) -> None:
    raster: Raster = make(np.array([[0, 1000], [500, 2000]]), "uint16")
    image = image_registration._photo(
        image_registration.Source(str(raster.path), "a.tif"), 100
    )
    assert image.shape == (2, 2, 3)
    assert image[..., 0].tolist() == [[0, 128], [64, 255]]
    with pytest.raises(ToolError, match="too large"):
        image_registration._photo(
            image_registration.Source(str(raster.path), "a.tif"), 3
        )
