"""Names, colours and transparency of bands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import (
    NAN,
    Maker,
    bands,
    cells,
    dtype_of,
    file_context,
    log,
    noise,
    same,
)
from mapviewer import Raster, RunContext, ToolError, library, tools
from mapviewer.library.raster_bands import median_cut, read_colour, read_colour_table
from rasterio import Affine
from rasterio.enums import ColorInterp

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


# --- transparency


class TestAlpha:
    def test_from_nodata(self, make: Maker, run: RunContext) -> None:
        raster = make([[[0, 0, 7]], [[0, 5, 8]]], "uint8", nodata=0, names=("a", "b"))
        result = tools.add_alpha_band(raster, context=run)
        with rasterio.open(result.path) as file:
            assert file.read().tolist() == [[[0, 0, 7]], [[0, 5, 8]], [[0, 255, 255]]]
            assert file.colorinterp[-1] == ColorInterp.alpha
            assert file.nodata is None
            assert file.descriptions[:2] == ("a", "b")
        # Only one band was empty in the second pixel, so it is black there now.
        np.testing.assert_array_equal(bands(result), [[[NAN, 0, 7]], [[NAN, 5, 8]]])

    def test_transparent_value(self, make: Maker, run: RunContext) -> None:
        raster = make([[[9, 9, 1]], [[9, 1, 9]]], "uint16")
        result = tools.add_alpha_band(raster, transparent_value=9, context=run)
        with rasterio.open(result.path) as file:
            assert file.read(3).tolist() == [[0, 65535, 65535]]
        everything = tools.add_alpha_band(raster, context=run)
        with rasterio.open(everything.path) as file:
            assert file.read(3).tolist() == [[65535] * 3]

    def test_alpha_is_kept(self, make: Maker, run: RunContext) -> None:
        raster = make([[[5, 6]], [[0, 255]]], "uint8", alpha=True)
        result = tools.add_alpha_band(raster, context=run)
        same(result, [[NAN, 6]])
        with rasterio.open(result.path) as file:
            assert file.count == 2

    def test_refused(self, make: Maker, run: RunContext) -> None:
        for raster, message in (
            (make([[1.5]]), "8 or 16 bit"),
            (make([[1]], "uint8", colours={1: (1, 2, 3, 255)}), "Palette to RGB"),
        ):
            with pytest.raises(ToolError, match=message):
                tools.add_alpha_band(raster, context=run)


class TestRemoveNodata:
    def test_numbers_come_back(self, make: Maker, run: RunContext) -> None:
        colours = {3: (1, 2, 3, 255)}
        raster = make([[0, 3, 0]], "uint8", nodata=0, colours=colours)
        result = tools.remove_nodata_value(raster, context=run)
        same(result, [[0, 3, 0]])
        assert "2 values that were empty" in log(run)
        with rasterio.open(result.path) as file:
            assert file.nodata is None
            assert file.colormap(1)[3] == (1, 2, 3, 255)

    def test_decimals_and_alpha(self, make: Maker, run: RunContext) -> None:
        raster = make([[-9999, NAN, 2]], nodata=-9999)
        same(tools.remove_nodata_value(raster, context=run), [[-9999, NAN, 2]])
        image = make([[[5, 6]], [[0, 255]]], "uint8", alpha=True)
        result = tools.remove_nodata_value(image, context=run)
        np.testing.assert_array_equal(bands(result), [[[5, 6]]])
        scaled = make([[100, 200]], "int16", nodata=200, scale=0.01)
        same(tools.remove_nodata_value(scaled, context=run), [[1, 2]])


# --- bands


class TestSplit:
    def test_names_types_and_gaps(self, make: Maker, run: RunContext) -> None:
        raster = make(
            [[[1, 2]], [[3, 9]], [[5, 6]]], "uint8", nodata=9, names=("red", "", "č")
        )
        parts = tools.split_bands(raster, context=run)
        assert [p.name for p in parts] == [
            f"{raster.name} {text}" for text in ("red", "band 2", "č")
        ]
        for part, expected in zip(parts, ([1, 2], [3, NAN], [5, 6]), strict=True):
            np.testing.assert_array_equal(bands(part), [[expected]])
            assert dtype_of(part) == "uint8"
        [last, first] = tools.split_bands(raster, bands="3, 1", context=run)
        same(last, [[5, 6]])
        same(first, [[1, 2]])

    def test_alpha(self, make: Maker, run: RunContext) -> None:
        image = make([[[1, 2]], [[3, 4]], [[0, 255]]], "uint8", alpha=True)
        parts = tools.split_bands(image, context=run)
        assert len(parts) == 2
        same(parts[1], [[NAN, 4]])

    def test_refused(self, make: Maker, run: RunContext) -> None:
        for text, message in (("4", "no band 4"), ("1,1", "only once"), ("x", "x")):
            with pytest.raises(ToolError, match=message):
                tools.split_bands(make([[1]]), bands=text, context=run)
        with pytest.raises(ToolError, match="At most 200"):
            tools.split_bands(make(np.ones((201, 1, 1))), context=run)


class TestNames:
    def test_names(self, make: Maker, run: RunContext) -> None:
        raster = make([[[1]], [[2]], [[9]]], "uint8", nodata=9, names=("a", "b", "c"))
        result = tools.set_band_names(raster, names="red, , č ž", context=run)
        with rasterio.open(result.path) as file:
            assert file.descriptions == ("red", None, "č ž")
            assert file.nodata == 9
        np.testing.assert_array_equal(bands(result), [[[1]], [[2]], [[NAN]]])
        value = tools.raster_calculator(result, formula="red * 10", context=run)
        same(value, [[10]])

    def test_scales_stay(self, make: Maker, run: RunContext) -> None:
        raster = make([[100]], "int16", scale=0.01)
        result = tools.set_band_names(raster, names="heights", context=run)
        same(result, [[1]])
        assert dtype_of(result) == "int16"

    @pytest.mark.parametrize(
        ("names", "message"),
        [
            ("a", "1 were entered for 2"),
            ("a,b,c", "3 were entered for 2"),
            (",", "at least one"),
            ("a,b\x07c", "do not print"),
            ("a," + 201 * "x", "too long"),
        ],
    )
    def test_refused(
        self, make: Maker, run: RunContext, names: str, message: str
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.set_band_names(make([[[1]], [[2]]]), names=names, context=run)


class TestInterpretation:
    def kinds(self, raster: Any) -> list[str]:
        with rasterio.open(raster.path) as file:
            return [kind.name for kind in file.colorinterp]

    def test_a_band_becomes_alpha(self, make: Maker, run: RunContext) -> None:
        raster = make([[[1, 2]], [[3, 4]], [[5, 6]], [[0, 255]]], "uint8", nodata=2)
        result = tools.set_colour_interpretation(
            raster, colours="red, Green, blue, alpha", context=run
        )
        assert self.kinds(result) == ["red", "green", "blue", "alpha"]
        np.testing.assert_array_equal(
            bands(result), [[[NAN, 2]], [[NAN, 4]], [[NAN, 6]]]
        )

    def test_alpha_becomes_a_band(self, make: Maker, run: RunContext) -> None:
        raster = make([[[1, 2]], [[0, 255]]], "uint8", alpha=True)
        result = tools.set_colour_interpretation(
            raster, colours="grey, none", context=run
        )
        assert self.kinds(result) == ["gray", "undefined"]
        np.testing.assert_array_equal(bands(result), [[[1, 2]], [[0, 255]]])

    def test_infrared_first(self, make: Maker, run: RunContext) -> None:
        raster = make(np.ones((3, 1, 1)), nodata=5)
        result = tools.set_colour_interpretation(
            raster, colours="none,blue,red", context=run
        )
        assert self.kinds(result) == ["undefined", "blue", "red"]
        with rasterio.open(result.path) as file:
            assert file.nodata == 5

    @pytest.mark.parametrize(
        ("colours", "message"),
        [
            ("red", "1 were entered for 2"),
            ("red, violet", "violet"),
            ("alpha, alpha", "only one band"),
            ("red, alpha", "whole numbers"),
            ("", "is not one of"),
        ],
    )
    def test_refused(
        self, make: Maker, run: RunContext, colours: str, message: str
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.set_colour_interpretation(
                make([[[1]], [[2]]]), colours=colours, context=run
            )
        with pytest.raises(ToolError, match="another band"):
            tools.set_colour_interpretation(
                make([[1]], "uint8"), colours="alpha", context=run
            )


# --- colour tables


@pytest.mark.parametrize(
    ("text", "colour"),
    [
        ("#ff8000", (255, 128, 0, 255)),
        (" FF8000 ", (255, 128, 0, 255)),
        ("#f80", (255, 136, 0, 255)),
        ("Orange", (255, 165, 0, 255)),
    ],
)
def test_colours(text: str, colour: tuple[int, ...]) -> None:
    assert read_colour(text) == colour


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "at least one colour"),
        ("1", "not an entry"),
        ("1=mauvish", "not a colour"),
        ("1=#12345", "not a colour"),
        ("1=#12345678", "not a colour"),
        ("1=red;1=blue", "listed twice"),
        ("256=red", "from 0 to 255"),
        ("-1=red", "from 0 to 255"),
        ("1.5=red", "whole number"),
        ("x=red", "not a number"),
    ],
)
def test_wrong_colour_tables(text: str, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        read_colour_table(text, 255)


class TestColourTable:
    def table(self, raster: Any) -> dict[int, tuple[int, ...]]:
        with rasterio.open(raster.path) as file:
            assert file.colorinterp[0] == ColorInterp.palette
            return file.colormap(1)

    def test_attach(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2, 9]], "uint8", nodata=9)
        result = tools.attach_colour_table(
            raster, colours="1=red\n2=#00ff00", other_colour="#102030", context=run
        )
        same(result, [[1, 2, NAN]])
        table = self.table(result)
        assert table[1] == (255, 0, 0, 255)
        assert table[2] == (0, 255, 0, 255)
        assert table[3] == table[0] == (16, 32, 48, 255)

    def test_blend(self, make: Maker, run: RunContext) -> None:
        result = tools.attach_colour_table(
            make([[10, 20]], "uint8"),
            colours="20=#64c800, 10=#000000",
            blend=True,
            context=run,
        )
        table = self.table(result)
        assert table[15] == (50, 100, 0, 255)
        assert table[10] == (0, 0, 0, 255)
        assert table[9] == table[21] == (128, 128, 128, 255)

    def test_other_band_and_old_table(self, make: Maker, run: RunContext) -> None:
        two = make([[[1]], [[2]]], "uint16")
        result = tools.attach_colour_table(two, colours="2=blue", band=2, context=run)
        same(result, [[2]])
        assert self.table(result)[2][:3] == (0, 0, 255)
        again = tools.attach_colour_table(result, colours="2=red", context=run)
        assert self.table(again)[2][:3] == (255, 0, 0)

    def test_refused(self, make: Maker, run: RunContext) -> None:
        with pytest.raises(ToolError, match="8 or 16 bit"):
            tools.attach_colour_table(make([[1.5]]), colours="1=red", context=run)
        image = make([[list(range(256))], [[0] + [255] * 255]], "uint8", alpha=True)
        with pytest.raises(ToolError, match="alpha band"):
            tools.attach_colour_table(image, colours="1=red", context=run)


COLOURS = {0: (0, 0, 0, 0), 1: (255, 0, 0, 255), 2: (1, 2, 3, 200)}


class TestPalettes:
    def test_to_rgb(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2, 9]], "uint8", nodata=9, colours=COLOURS)
        result = tools.palette_to_rgb(raster, context=run)
        np.testing.assert_array_equal(
            bands(result), [[[255, 1, NAN]], [[0, 2, NAN]], [[0, 3, NAN]]]
        )
        with rasterio.open(result.path) as file:
            kinds = [kind.name for kind in file.colorinterp]
            assert kinds == ["red", "green", "blue", "alpha"]

    def test_transparent_colours(self, tmp_path: Path, run: RunContext) -> None:
        """A GeoTIFF cannot store them, but a PNG file can."""
        path = tmp_path / "map.png"
        place = Affine(10, 0, 500_000, 0, -10, 5_000_000)
        options: dict[str, Any] = {"crs": "EPSG:32633", "transform": place}
        with rasterio.open(path, "w", "PNG", 3, 1, 1, dtype="uint8", **options) as file:
            file.write_colormap(1, COLOURS)
            file.write(np.array([[[1, 0, 2]]], "uint8"))
        result = tools.palette_to_rgb(Raster(path, "map"), context=run)
        np.testing.assert_array_equal(
            bands(result), [[[255, NAN, 1]], [[0, NAN, 2]], [[0, NAN, 3]]]
        )

    def test_without_gaps(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 2]], "uint8", colours=COLOURS)
        with rasterio.open(tools.palette_to_rgb(raster, context=run).path) as file:
            assert file.count == 3
        with pytest.raises(ToolError, match="no colour table"):
            tools.palette_to_rgb(make([[1]], "uint8"), context=run)

    def test_few_colours_do_not_change(self, make: Maker, run: RunContext) -> None:
        image = noise(3, 9, 11, high=3) * 100
        raster = make(image, "uint8")
        palette = tools.rgb_to_palette(raster, context=run)
        assert dtype_of(palette) == "uint8"
        assert bands(palette).shape[0] == 1
        back = tools.palette_to_rgb(palette, context=run)
        np.testing.assert_array_equal(bands(back), image)
        count = len(np.unique(image.reshape(3, -1), axis=1).T)
        assert f"The image has {count} colours" in log(run)

    def test_many_colours(self, make: Maker, run: RunContext) -> None:
        rows, columns = np.mgrid[:60, :70]
        image = np.stack([rows * 4, columns * 3, (rows + columns)])
        errors = []
        for count in (2, 16, 255):
            palette = tools.rgb_to_palette(
                make(image, "uint8"), colours=count, context=run
            )
            used = np.unique(cells(palette))
            assert len(used) <= count
            assert used.min() >= 1
            back = bands(tools.palette_to_rgb(palette, context=run))
            errors.append(np.sqrt(((back - image) ** 2).mean()))
        assert errors[0] > errors[1] > errors[2]
        assert errors[2] < 6

    def test_each_pixel_gets_the_nearest_colour(
        self, make: Maker, run: RunContext
    ) -> None:
        image = noise(3, 12, 13)
        palette = tools.rgb_to_palette(make(image, "uint8"), colours=9, context=run)
        with rasterio.open(palette.path) as file:
            table = np.array([file.colormap(1)[n][:3] for n in range(1, 10)])
            chosen = table[file.read(1) - 1].transpose(2, 0, 1)
        size = ((table[:, :, None, None] - image) ** 2).sum(axis=1)
        found = ((chosen - image) ** 2).sum(axis=0)
        np.testing.assert_array_equal(found, size.min(axis=0))

    def test_gaps_and_bands(self, make: Maker, run: RunContext) -> None:
        image = make([[[1, 9]], [[2, 2]], [[3, 3]], [[4, 4]]], "uint8", nodata=9)
        result = tools.rgb_to_palette(image, bands="4, 2, 1", context=run)
        same(result, [[1, NAN]])
        with rasterio.open(result.path) as file:
            assert file.colormap(1)[1][:3] == (4, 2, 1)
        for raster, message in (
            (make([[1]], "uint8"), "needs 3 bands"),
            (make(np.ones((3, 1, 1))), "8 bit"),
            (make(np.zeros((3, 1, 1)), "uint8", nodata=0), "no pixels with data"),
        ):
            with pytest.raises(ToolError, match=message):
                tools.rgb_to_palette(raster, context=run)


def test_median_cut_by_hand() -> None:
    colours = np.array([[0, 0, 0], [10, 0, 0], [100, 0, 0], [110, 0, 0.0]])
    counts = np.array([1, 3, 2, 2])
    found = median_cut(colours, counts, 2)
    assert sorted(found[:, 0].tolist()) == [7.5, 105]
    assert len(median_cut(colours, counts, 9)) == 4
    # One very common colour does not stop the others from being divided.
    found = median_cut(colours, np.array([1000, 1, 1, 1]), 2)
    assert sorted(found[:, 0].tolist()) == [0, pytest.approx(220 / 3)]
