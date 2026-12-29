"""Metadata, comparing rasters, text files, world files and cloud optimized files."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from image_files import (
    NAN,
    Maker,
    X,
    Y,
    bands,
    dtype_of,
    file_context,
    log,
    noise,
    same,
)
from mapviewer import File, Raster, Report, RunContext, ToolError, library, tools
from mapviewer.library import _stacks, raster_files
from rasterio.errors import NotGeoreferencedWarning

from conftest import requires_gdal

library.load()


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    return file_context(tmp_path / "run")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def tags(raster: Raster) -> dict[str, str]:
    with rasterio.open(raster.path) as file:
        return {k: v for k, v in file.tags().items() if k != "AREA_OR_POINT"}


# --- metadata


class TestMetadata:
    def test_add_change_and_remove(self, make: Maker, run: RunContext) -> None:
        raster = make([[1, 9]], "uint8", nodata=9, names=("a",))
        first = tools.edit_raster_metadata(
            raster, changes="SOURCE = Šuma = 2024\n\nDATE=2024-05-01", context=run
        )
        assert tags(first) == {"SOURCE": "Šuma = 2024", "DATE": "2024-05-01"}
        same(first, [[1, NAN]])
        assert dtype_of(first) == "uint8"
        second = tools.edit_raster_metadata(
            first, changes="SOURCE=\nDATE=x\nNEW=1\nNONE=", context=run
        )
        assert tags(second) == {"DATE": "x", "NEW": "1"}
        assert 'no entry "NONE"' in log(run)
        third = tools.edit_raster_metadata(
            second, changes="A=1", remove_others=True, context=run
        )
        assert tags(third) == {"A": "1"}
        empty = tools.edit_raster_metadata(
            third, changes="", remove_others=True, context=run
        )
        assert tags(empty) == {}
        # The input was not touched.
        assert tags(raster) == {}

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ("", "at least one entry"),
            ("SOURCE", "not an entry"),
            ("= x", "not an entry"),
            ("A=1\nA=2", "listed twice"),
            ("A=" + 10_000 * "x", "too long"),
        ],
    )
    def test_refused(
        self, make: Maker, run: RunContext, changes: str, message: str
    ) -> None:
        with pytest.raises(ToolError, match=message):
            tools.edit_raster_metadata(make([[1]]), changes=changes, context=run)


# --- compare


class TestCompare:
    def rows(self, report: Report, title: str) -> list[list[Any]]:
        return next((t.rows for t in report.tables if t.title == title), [])

    def test_equal(self, make: Maker, run: RunContext) -> None:
        values = [[1, 2, NAN]]
        report = tools.compare_rasters(make(values), make(values), context=run)
        assert report.values["Same cells and values"] == "yes"
        assert self.rows(report, "Other properties") == []
        assert self.rows(report, "Bands") == [[1, 0, 0, 0, 0, 0, 0]]

    def test_differences_by_hand(
        self, make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first = make([[[1, 2, 3, NAN, NAN]], [[0, 0, 0, 0, 0]]])
        second = make([[[1, 5, -1, 4, NAN]], [[0, 0, 0, 0, 0]]])
        report = tools.compare_rasters(first, second, context=run)
        assert report.values["Same cells and values"] == "no"
        assert report.values["Different values"] == 3
        rows = self.rows(report, "Bands")
        # Steps of 0, 3 and -4: mean -1/3, squares 25/3.
        expected = [1, 2, 0, 1, 4, -1 / 3, (25 / 3) ** 0.5]
        assert rows[0] == pytest.approx(expected)
        assert rows[1] == [2, 0, 0, 0, 0, 0, 0]
        close = tools.compare_rasters(first, second, tolerance=3, context=run)
        assert self.rows(close, "Bands")[0][1] == 1
        monkeypatch.setattr(_stacks, "BLOCK", 2)
        again = tools.compare_rasters(first, second, context=run)
        assert self.rows(again, "Bands")[0] == pytest.approx(expected)

    def test_properties(self, make: Maker, run: RunContext) -> None:
        first = make([[1, 2], [3, 4]], "uint8")
        second = make([[[1]], [[2]]], "int16", nodata=7, size=20, names=("a", "b"))
        report = tools.compare_rasters(first, second, context=run)
        found = {row[0]: row[1:] for row in self.rows(report, "Other properties")}
        assert found == {
            "Columns": [2, 1],
            "Rows": [2, 1],
            "Cell width": [10, 20],
            "Cell height": [10, 20],
            "Bands": [1, 2],
            "Type": ["uint8", "int16"],
            "Nodata value": ["none", "7.0"],
            "Names of the bands": ["none", "a, b"],
        }
        assert report.values["Same cells and values"] == "no"
        # All cells are compared with the one large cell.
        assert self.rows(report, "Bands")[0][1] == 3

    def test_nothing_in_common(self, make: Maker, run: RunContext) -> None:
        report = tools.compare_rasters(
            make([[1]]), make([[1]], corner=(X + 100, Y)), context=run
        )
        assert self.rows(report, "Bands") == [[1, 0, 1, 0, None, None, None]]


# --- text files


class TestToXyz:
    def test_lines(self, make: Maker, run: RunContext) -> None:
        raster = make([[1.5, NAN], [0.1, 300]])
        file = tools.raster_to_xyz(raster, context=run)
        assert file.name == f"{raster.name}.xyz"
        assert file.path.read_text().splitlines() == [
            f"{X + 5} {Y - 5} 1.5",
            f"{X + 5} {Y - 15} 0.1",
            f"{X + 15} {Y - 15} 300",
        ]
        every = tools.raster_to_xyz(raster, skip_empty=False, context=run)
        assert every.path.read_text().splitlines()[1].endswith(" nan")

    @pytest.mark.parametrize(
        ("delimiter", "sign", "suffix"),
        [("comma", ",", ".csv"), ("semicolon", ";", ".csv"), ("tab", "\t", ".xyz")],
    )
    def test_delimiters_header_and_bands(
        self, make: Maker, run: RunContext, delimiter: str, sign: str, suffix: str
    ) -> None:
        raster = make([[[1, 9]], [[2, 3]]], "uint8", nodata=9, names=(f"a{sign}b", ""))
        file = tools.raster_to_xyz(
            raster, delimiter=delimiter, header=True, context=run
        )
        assert file.path.suffix == suffix
        rows = [line.split(sign) for line in file.path.read_text().splitlines()]
        assert rows == [
            ["x", "y", "a_b", "band_2"],
            [str(X + 5), str(Y - 5), "1", "2"],
            [str(X + 15), str(Y - 5), "", "3"],
        ]
        filled = tools.raster_to_xyz(
            raster, delimiter=delimiter, empty_value="-9999", context=run
        )
        assert filled.path.read_text().splitlines()[1].split(sign)[2] == "-9999"

    def test_exact_numbers(
        self, make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        values = np.random.default_rng(1).normal(0, 1e-3, (5, 6))
        monkeypatch.setattr(_stacks, "BLOCK", 3)
        for dtype in ("float32", "float64"):
            raster = make(values, dtype, srid=4326, corner=(15.1, 45.3), size=1e-5)
            file = tools.raster_to_xyz(raster, context=run)
            table = np.loadtxt(file.path)
            np.testing.assert_array_equal(
                table[:, 2].astype(dtype), values.astype(dtype).ravel()
            )
            assert table[0, :2] == pytest.approx([15.100005, 45.299995], abs=1e-12)

    def test_refused(
        self, make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ToolError, match="no cells with data"):
            tools.raster_to_xyz(make([[NAN]]), context=run)
        with pytest.raises(ToolError, match="cannot contain the delimiter"):
            tools.raster_to_xyz(
                make([[1]]), delimiter="comma", empty_value="1,5", context=run
            )
        monkeypatch.setattr(raster_files, "_MOST_ROWS", 3)
        with pytest.raises(ToolError, match="too many"):
            tools.raster_to_xyz(make(np.ones((2, 2))), context=run)


class TestFromXyz:
    def file(self, folder: Path, text: str, name: str = "points.xyz") -> File:
        path = folder / name
        path.write_text(text, encoding="utf-8")
        return File(path, name)

    @pytest.mark.parametrize("dtype", ["float32", "float64", "int16"])
    def test_there_and_back(self, make: Maker, run: RunContext, dtype: str) -> None:
        values = noise(7, 9).astype(float) - 100
        if dtype != "int16":
            values = values / 7
            values[2, 3] = values[:, 8][0] = NAN
        raster = make(values, dtype)
        file = tools.raster_to_xyz(raster, context=run)
        result = tools.xyz_to_raster(file, crs=32633, context=run)
        np.testing.assert_array_equal(
            bands(result).astype(dtype if dtype != "int16" else float), bands(raster)
        )
        with rasterio.open(raster.path) as old, rasterio.open(result.path) as new:
            assert new.transform.almost_equals(old.transform)
            assert new.crs == old.crs

    @pytest.mark.parametrize(
        ("text", "name"),
        [
            ("0 0 1\n1 0 2\n0 1 3\n1 1 4", "a.xyz"),
            ("X,Y,visina\n1,1,4\n0,1,3\n1,0,2\n0,0,1\n", "a.csv"),
            ("# note\n0\t0\t1\t99\n1\t0\t2\t99\n0\t1\t3\t9\n1\t1\t4\t9", "a.txt"),
            ("\ufeffx;y;z\n0,0;0;1,0\n1;0;2\n\n0;1;3\n1;1;4,0\n", "a.csv"),
            ("  0.0   0.0  1e0\n 1 0 2\n 0 1 3\n 1 1 4\n", "A.XYZ"),
        ],
    )
    def test_ways_to_write_a_file(
        self, tmp_path: Path, run: RunContext, text: str, name: str
    ) -> None:
        file = self.file(tmp_path, text, name)
        result = tools.xyz_to_raster(file, crs=32633, context=run)
        same(result, [[3, 4], [1, 2]])
        with rasterio.open(result.path) as raster:
            assert tuple(raster.bounds) == (-0.5, -0.5, 1.5, 1.5)
        assert result.name.lower() == "a"

    @pytest.mark.parametrize(
        ("value", "dtype"),
        [
            ("123.4567", "float32"),
            ("1e-5", "float32"),
            ("123456.789", "float64"),
            ("1e40", "float64"),
            ("0", "float32"),
        ],
    )
    def test_no_digits_are_lost(
        self, tmp_path: Path, run: RunContext, value: str, dtype: str
    ) -> None:
        file = self.file(tmp_path, f"0 0 {value}\n1 0 {value}\n")
        result = tools.xyz_to_raster(file, crs=32633, context=run)
        assert dtype_of(result) == dtype
        same(result, [[float(value)] * 2], rtol=6e-8)

    def test_gaps_repeats_and_empty_values(
        self, tmp_path: Path, run: RunContext
    ) -> None:
        text = "0 0 1\n20 0 -9999\n0 10 3\n10 10 4\n10 10 5\n20 20 nan\n0 20 7\n"
        result = tools.xyz_to_raster(
            self.file(tmp_path, text), crs=32633, empty_value=-9999, context=run
        )
        same(result, [[7, NAN, NAN], [3, 5, NAN], [1, NAN, NAN]])
        assert "1 places are listed more than once" in log(run)
        assert "3 without a line" in log(run)

    def test_coordinates_that_were_rounded(
        self, tmp_path: Path, run: RunContext
    ) -> None:
        step = 1 / 3
        text = "\n".join(
            f"{column * step:.2f} {row * step:.2f} {row * 100 + column}"
            for row in range(30)
            for column in range(40)
        )
        result = tools.xyz_to_raster(self.file(tmp_path, text), crs=32633, context=run)
        rows, columns = np.mgrid[29:-1:-1, :40]
        same(result, rows * 100 + columns)
        with rasterio.open(result.path) as raster:
            assert raster.transform.a == pytest.approx(step, rel=1e-3)

    def test_one_row_and_one_place(self, tmp_path: Path, run: RunContext) -> None:
        row = self.file(tmp_path, "5 7 1\n10 7 2\n20 7 3\n")
        result = tools.xyz_to_raster(row, crs=32633, context=run)
        same(result, [[1, 2, NAN, 3]])
        with rasterio.open(result.path) as raster:
            assert (raster.transform.a, raster.transform.e) == (5, -5)
        one = self.file(tmp_path, "5 7 1\n")
        with pytest.raises(ToolError, match="enter the cell size"):
            tools.xyz_to_raster(one, crs=32633, context=run)
        same(tools.xyz_to_raster(one, crs=32633, cell_size=2, context=run), [[1]])

    @pytest.mark.parametrize(
        ("text", "options", "message"),
        [
            ("", {}, "no lines with numbers"),
            ("a b c\nd e f\n", {}, "no lines with numbers"),
            ("1 2\n3 4\n", {}, "Line 1 has 2 numbers"),
            ("0 0 1\n1 0 x\n", {}, "cannot be read"),
            ("0 0 1\n1 0\n", {}, "cannot be read"),
            ("0 0 1\nnan 0 1\n", {}, "without coordinates"),
            ("0 0 1\n1 0 1\n2.6 0 1\n4 1 1\n", {}, "not regular"),
            ("0 0 1\n10 10 2\n", {"cell_size": 3}, "not regular"),
            ("0 0 1\n10 10 2\n", {"cell_size": 0}, "above 0"),
            ("0 0 1\n10 10 2\n", {"cell_size": 1e-9}, "too far apart"),
            ("0 0 5\n1 0 5\n", {"empty_value": 5}, "no values"),
            ("0 0 1\n1 1 1\n", {"crs": 999999}, "coordinate system"),
        ],
    )
    def test_refused(
        self,
        tmp_path: Path,
        run: RunContext,
        text: str,
        options: dict[str, Any],
        message: str,
    ) -> None:
        settings = {"crs": 32633} | options
        with pytest.raises(ToolError, match=message):
            tools.xyz_to_raster(self.file(tmp_path, text), **settings, context=run)

    def test_other_files(
        self, tmp_path: Path, run: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ToolError, match="cannot read"):
            tools.xyz_to_raster(
                self.file(tmp_path, "1 2 3", "a.tif"), crs=32633, context=run
            )
        monkeypatch.setattr(raster_files, "_MOST_ROWS", 2)
        with pytest.raises(ToolError, match="more than 2 lines"):
            tools.xyz_to_raster(
                self.file(tmp_path, "0 0 1\n1 0 1\n2 0 1\n"), crs=32633, context=run
            )


# --- world file


class TestWorldFile:
    @pytest.mark.parametrize(
        ("kind", "suffix"),
        [
            ("TIFF (.tfw)", ".tfw"),
            ("PNG (.pgw)", ".pgw"),
            ("JPEG (.jgw)", ".jgw"),
            ("other (.wld)", ".wld"),
        ],
    )
    def test_text(self, make: Maker, run: RunContext, kind: str, suffix: str) -> None:
        raster = make([[1, 2]], size=2.5)
        file = tools.world_file(raster, kind=kind, with_system=False, context=run)
        assert file.name == raster.name + suffix
        numbers = [float(line) for line in file.path.read_text().splitlines()]
        assert numbers == [2.5, 0, 0, -2.5, X + 1.25, Y - 1.25]

    def test_a_program_finds_the_position(
        self, make: Maker, run: RunContext, tmp_path: Path
    ) -> None:
        raster = make(noise(4, 5), "uint8")
        file = tools.world_file(raster, kind="PNG (.pgw)", context=run)
        assert file.name == f"{raster.name}.zip"
        folder = tmp_path / "picture"
        folder.mkdir()
        with zipfile.ZipFile(file.path) as archive:
            assert sorted(archive.namelist()) == [
                f"{raster.name}.pgw",
                f"{raster.name}.prj",
            ]
            archive.extractall(folder)
        with rasterio.open(raster.path) as old:
            profile = {"width": 5, "height": 4, "count": 1, "dtype": "uint8"}
            picture = folder / f"{raster.name}.png"
            with (
                pytest.warns(NotGeoreferencedWarning),
                rasterio.open(picture, "w", "PNG", **profile) as new,
            ):
                new.write(old.read())
            with rasterio.open(picture) as new:
                assert new.transform == old.transform
                assert new.crs is None or new.crs.to_epsg() == 32633


# --- cloud optimized


@requires_gdal
class TestValidate:
    def problems(self, report: Report) -> str:
        return " ".join(
            row[1] for t in report.tables if t.title == "Problems" for row in t.rows
        )

    def test_a_good_file(self, make: Maker, run: RunContext) -> None:
        raster = make(noise(1200, 1300), "uint8")
        file = tools.create_cloud_optimized_geotiff(raster, context=run)
        report = tools.validate_cloud_optimized_geotiff(
            Raster(file.path, "cog"), context=run
        )
        assert self.problems(report) == ""
        assert report.values["Cloud optimized"] == "yes"
        [copies] = report.tables
        assert copies.rows[0] == [1, 1300, 1200, "512 x 512"]
        assert copies.rows[1][0] == 2
        assert len(copies.rows) >= 2

    def test_rows_and_no_copies(self, make: Maker, run: RunContext) -> None:
        raster = make(noise(600, 700), "uint8")
        report = tools.validate_cloud_optimized_geotiff(raster, context=run)
        assert report.values["Cloud optimized"] == "no"
        assert "stored in rows, not tiles" in self.problems(report)
        assert "no smaller copies" in self.problems(report)

    def test_copies_at_the_end(self, make: Maker, run: RunContext) -> None:
        """Copies that were added later are not where a program looks for them."""
        raster = tools.build_overviews(make(noise(900, 900), "uint8"), context=run)
        report = tools.validate_cloud_optimized_geotiff(raster, context=run)
        assert report.values["Cloud optimized"] == "no"
        text = self.problems(report)
        assert "The data of the copy 1/2 comes after that of 1/1" in text

    def test_small_and_empty_rasters(self, make: Maker, run: RunContext) -> None:
        small = tools.validate_cloud_optimized_geotiff(
            make([[1]], "uint8"), context=run
        )
        assert small.values["Cloud optimized"] == "yes"

    def test_other_formats_and_files(
        self, make: Maker, run: RunContext, tmp_path: Path
    ) -> None:
        raster = make(noise(600, 600), "uint8")
        copy = tmp_path / "copy.tif"
        shutil.copy(raster.path, copy)
        subprocess.run(["gdaladdo", "-q", "-ro", copy, "2"], check=True)
        assert (tmp_path / "copy.tif.ovr").exists()
        report = tools.validate_cloud_optimized_geotiff(
            Raster(copy, "copy"), context=run
        )
        assert "a file of their own" in self.problems(report)
        png = tmp_path / "a.png"
        with rasterio.open(png, "w", "PNG", 2, 2, 1, dtype="uint8") as file:
            file.write(noise(1, 2, 2).astype("uint8"))
        report = tools.validate_cloud_optimized_geotiff(Raster(png, "a"), context=run)
        assert "The format is PNG" in self.problems(report)
