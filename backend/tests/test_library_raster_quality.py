"""Related bands, accuracy of maps, and random samples."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from image_files import NAN, Maker, X, Y, log, noise
from mapviewer import Report, RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library import _raster, _stacks, raster_quality
from mapviewer.library.raster_quality import compare_classes, share_out
from mapviewer.postgis import Workspace
from sklearn import metrics

from conftest import read_rows

library.load()

MakeVector = Callable[..., Vector]


@pytest.fixture
def make(tmp_path: Any) -> Maker:
    return Maker(tmp_path)


def box(x: float, y: float, width: float, height: float) -> str:
    """Return a rectangle; ``x`` and ``y`` are counted from the corner, south down."""
    west, north = X + x, Y - y
    east, south = west + width, north - height
    return (
        f"POLYGON(({west} {north}, {east} {north}, {east} {south}, {west} {south},"
        f" {west} {north}))"
    )


# --- bands


@pytest.mark.integration
class TestBandCorrelation:
    def read(self, context: RunContext, table: Table, count: int) -> np.ndarray:
        fields = ", ".join(f"band_{n}" for n in range(1, count + 1))
        rows = read_rows(
            Workspace.of(context), table, f"mean, standard_deviation, {fields}"
        )
        return np.array(rows, float)

    @pytest.mark.parametrize("measure", ["correlation", "covariance"])
    def test_like_numpy(
        self,
        make: Maker,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
        measure: str,
    ) -> None:
        values = noise(4, 13, 17).astype(float)
        values[1] = values[0] * -0.5 + values[1] * 0.1
        values[2, 3:6, 2:9] = NAN
        values[0, 0, 0] = NAN
        monkeypatch.setattr(_stacks, "BLOCK", 5)
        table = tools.band_correlation(
            make(values, "float64"), measure=measure, context=context
        )
        used = values[:, ~np.isnan(values).any(axis=0)]
        expected = (
            np.corrcoef(used) if measure == "correlation" else np.cov(used, bias=True)
        )
        found = self.read(context, table, 4)
        np.testing.assert_allclose(found[:, 0], used.mean(axis=1))
        np.testing.assert_allclose(found[:, 1], used.std(axis=1))
        np.testing.assert_allclose(found[:, 2:], expected, atol=1e-12)
        assert f"{used.shape[1]} cells have data in all bands" in log(context)

    def test_a_band_without_change(self, make: Maker, context: RunContext) -> None:
        raster = make(
            [[[1, 2, 3]], [[0.1, 0.1, 0.1]], [[6, 4, 2]]], names=("Rot", "č", "")
        )
        table = tools.band_correlation(raster, context=context)
        rows = read_rows(
            Workspace.of(context), table, "band, name, band_1, band_2, band_3"
        )
        assert rows == [
            (1, "Rot", 1, None, -1),
            (2, "č", None, None, None),
            (3, None, -1, None, 1),
        ] or rows == [
            (1, "Rot", 1, None, -1),
            (2, "č", None, None, None),
            (3, "", -1, None, 1),
        ]
        table = tools.band_correlation(raster, measure="covariance", context=context)
        found = self.read(context, table, 3)[:, 2:]
        expected = [[2 / 3, 0, -4 / 3], [0, 0, 0], [-4 / 3, 0, 8 / 3]]
        np.testing.assert_allclose(found, expected)

    def test_large_numbers(self, make: Maker, context: RunContext) -> None:
        values = np.array([[[1, 2, 3, 4]], [[2, 1, 4, 3]]]) + 1e9
        table = tools.band_correlation(make(values, "float64"), context=context)
        assert self.read(context, table, 2)[0, 3] == pytest.approx(0.6)

    def test_refused(self, make: Maker, context: RunContext) -> None:
        with pytest.raises(ToolError, match="only one band"):
            tools.band_correlation(make([[1]]), context=context)
        with pytest.raises(ToolError, match="no cells with data"):
            tools.band_correlation(make([[[1, NAN]], [[NAN, 1]]]), context=context)
        with pytest.raises(ToolError, match="At most 200"):
            tools.band_correlation(make(np.ones((201, 1, 1))), context=context)


# --- accuracy


def test_kappa_by_hand() -> None:
    # Cohen's example: 20 + 15 of 50 agree, and 25 would by chance.
    found = compare_classes({(1, 1): 20, (1, 0): 5, (0, 1): 10, (0, 0): 15})
    assert found["classes"] == [0, 1]
    assert found["matrix"].tolist() == [[15, 10], [5, 20]]
    assert found["overall"] == 0.7
    assert found["kappa"] == pytest.approx(0.4)
    assert compare_classes({(3, 3): 7})["kappa"] is None
    assert compare_classes({(1, 2): 4})["overall"] == 0


@pytest.mark.integration
class TestAccuracy:
    def table(self, report: Report, title: str) -> list[list[Any]]:
        return next(t.rows for t in report.tables if t.title == title)

    def test_like_sklearn(
        self, make: Maker, context: RunContext, make_vector: MakeVector
    ) -> None:
        mapped = noise(6, 7, high=3) + 1
        # The layer has the numbers 1 to 42 in "value"; as true classes: 1 to 4.
        true = noise(42, seed=7, high=4) + 1
        points = [
            f"POINT({X + 10 * (i % 7) + 3} {Y - 10 * (i // 7) - 8})" for i in range(42)
        ]
        layer = self.with_classes(context, make_vector(*points, srid=32633), true)
        report = tools.accuracy_assessment(
            make(mapped, "uint8"), layer, field="class", context=context
        )
        found = mapped.ravel()
        assert report.values["Cells compared"] == 42
        assert report.values["Overall accuracy (%)"] == pytest.approx(
            100 * metrics.accuracy_score(true, found)
        )
        assert report.values["Kappa"] == pytest.approx(
            metrics.cohen_kappa_score(true, found)
        )
        matrix = np.array(
            [row[1:] for row in self.table(report, "Confusion matrix")], int
        )
        np.testing.assert_array_equal(
            matrix[:-1, :-1].T, metrics.confusion_matrix(true, found)
        )
        assert matrix[-1, -1] == 42
        user, producer, f1, _ = metrics.precision_recall_fscore_support(
            true, found, zero_division=0
        )
        rows = self.table(report, "Accuracy of each class")
        for number, row in enumerate(rows):
            assert row[4] == pytest.approx(100 * producer[number])
            # Class 4 is not on the map, so there is no user's accuracy.
            expected = None if number == 3 else pytest.approx(100 * user[number])
            assert row[5] == expected
            assert row[6] == pytest.approx(100 * f1[number])

    def with_classes(self, context: RunContext, layer: Vector, classes: Any) -> Vector:
        """Copy a layer with another number field, in the order of the features."""
        ws = Workspace.of(context)
        rows = [
            (fid, None if value is None else float(value))
            for fid, value in enumerate(classes, 1)
        ]
        return _raster.add_fields(
            ws, context, layer, [("class", "double precision")], rows, name="true"
        )

    def test_polygons_points_and_gaps(
        self,
        make: Maker,
        context: RunContext,
        make_vector: MakeVector,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        raster = make([[1, 1, 2, 2], [1, 2, 2, 9]], "uint8", nodata=9)
        layer = make_vector(
            box(0, 0, 30, 10),  # class 1: right, right, wrong
            box(20, 0, 20, 20),  # class 2, on top of a cell of the first one
            f"MULTIPOINT({X + 5} {Y - 15}, {X + 15} {Y - 15})",  # class 3
            f"POINT({X + 500} {Y})",  # outside
            f"LINESTRING({X} {Y}, {X + 40} {Y})",
            "POINT EMPTY",
            srid=32633,
        )
        report = tools.accuracy_assessment(
            raster, layer, field="value", context=context
        )
        # Polygons: 1-1, 1-1, 2-2 (three cells); points: 1-3 and 2-3.
        assert report.values["Cells compared"] == 7
        rows = {
            row[0]: row[1:4] for row in self.table(report, "Accuracy of each class")
        }
        assert rows == {"1": [2, 3, 2], "2": [3, 4, 3], "3": [2, 0, 0]}
        text = log(context)
        assert "1 features are no points or polygons" in text
        assert "1 points are outside or on empty cells" in text
        # The same with a block for each cell.
        real = _raster.windows
        monkeypatch.setattr(_raster, "windows", lambda h, w, size=1: real(h, w, 1))
        again = tools.accuracy_assessment(raster, layer, field="value", context=context)
        assert again == report

    def test_missing_classes(
        self, make: Maker, context: RunContext, make_vector: MakeVector
    ) -> None:
        points = make_vector(
            f"POINT({X + 5} {Y - 5})", f"POINT({X + 15} {Y - 5})", srid=32633
        )
        raster = make([[1, 2]])
        some = self.with_classes(context, points, [1, None])
        report = tools.accuracy_assessment(raster, some, field="class", context=context)
        assert report.values["Overall accuracy (%)"] == 100
        assert report.values["Kappa"] is None
        assert "1 features have no value" in log(context)
        none = self.with_classes(context, points, [None, None])
        with pytest.raises(ToolError, match="no points or polygons with a class"):
            tools.accuracy_assessment(raster, none, field="class", context=context)
        with pytest.raises(ToolError, match="does not hold numbers"):
            tools.accuracy_assessment(raster, points, field="name", context=context)
        far = make_vector("POINT(0 0)", srid=32633)
        with pytest.raises(ToolError, match="No reference is on a cell"):
            tools.accuracy_assessment(raster, far, field="value", context=context)

    def test_reference_in_degrees(
        self, make: Maker, context: RunContext, make_vector: MakeVector
    ) -> None:
        raster = make(np.ones((3, 3)), "uint8")
        # The corner of the raster is at 15 degrees east.
        layer = make_vector("POLYGON((14 45, 16 45, 16 46, 14 46, 14 45))", srid=4326)
        report = tools.accuracy_assessment(
            raster, layer, field="value", context=context
        )
        assert report.values["Cells compared"] == 9

    def test_too_many_classes(
        self,
        make: Maker,
        context: RunContext,
        make_vector: MakeVector,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(raster_quality, "_MOST_CLASSES", 3)
        layer = make_vector(box(0, 0, 40, 10), srid=32633)
        with pytest.raises(ToolError, match="more than 3 different values"):
            tools.accuracy_assessment(
                make([[1, 2, 3, 4]]), layer, field="value", context=context
            )


# --- samples


@pytest.mark.parametrize(
    ("count", "sizes", "expected"),
    [
        (10, [50, 30, 20], [5, 3, 2]),
        (3, [1, 1], [2, 1]),
        (1, [1, 98, 1], [0, 1, 0]),
        (100, [100], [100]),
        (4, [5, 5, 5], [2, 1, 1]),
    ],
)
def test_share_out(count: int, sizes: list[int], expected: list[int]) -> None:
    assert share_out(count, sizes) == expected


@pytest.mark.integration
class TestSampling:
    def sample(
        self, context: RunContext, raster: Any, **options: Any
    ) -> list[tuple[float, float, float]]:
        layer = tools.raster_sampling(raster, context=context, **options)
        assert layer.srid == 32633
        return read_rows(
            Workspace.of(context),
            layer,
            f"value, (ST_XMin(geom) - {X}) / 10 - 0.5, ({Y} - ST_YMin(geom)) / 10 - 0.5",
        )

    def test_values_places_and_seed(self, make: Maker, context: RunContext) -> None:
        values = noise(20, 30).astype(float)
        values[5:15, 5:25] = NAN
        raster = make(values)
        rows = self.sample(context, raster, count=60, seed=4)
        assert len(rows) == len(set(rows)) == 60
        for value, column, row in rows:
            assert values[round(row), round(column)] == value
            assert (column, row) == (round(column), round(row))
        assert self.sample(context, raster, count=60, seed=4) == rows
        assert self.sample(context, raster, count=60, seed=5) != rows
        assert "Seed: " in log(context) or self.sample(context, raster, count=1)
        assert "Seed: " in log(context)

    def test_every_cell_has_the_same_chance(
        self, make: Maker, context: RunContext
    ) -> None:
        raster = make(np.arange(25).reshape(5, 5))
        hits: Counter[float] = Counter()
        for seed in range(40):
            hits.update(
                row[0] for row in self.sample(context, raster, count=5, seed=seed)
            )
        # 200 draws from 25 cells: 8 each, with a standard deviation of 2.5.
        assert len(hits) == 25
        assert max(hits.values()) <= 18

    def test_all_cells(self, make: Maker, context: RunContext) -> None:
        raster = make([[1, NAN], [2, 3]])
        rows = self.sample(context, raster, count=100, seed=1)
        assert rows == [(1, 0, 0), (2, 0, 1), (3, 1, 1)]
        assert "only 3 cells" in log(context)

    @pytest.mark.parametrize(
        ("method", "expected"),
        [
            ("same number for each class", {1: 10, 2: 10, 3: 4}),
            ("in proportion to the classes", {1: 7, 2: 3}),
        ],
    )
    def test_classes(
        self,
        make: Maker,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        expected: dict[int, int],
    ) -> None:
        values = np.ones((10, 14))
        values[:, 10:] = 2
        values[0, :4] = 3
        raster = make(values, "uint8")
        whole = self.sample(context, raster, count=10, method=method, seed=3)
        assert Counter(row[0] for row in whole) == expected
        for value, column, row in whole:
            assert values[round(row), round(column)] == value
        monkeypatch.setattr(raster_quality, "BLOCK", 4)
        parts = self.sample(context, raster, count=10, method=method, seed=3)
        assert parts == whole

    def test_refused(
        self, make: Maker, context: RunContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ToolError, match="no cells with data"):
            tools.raster_sampling(make([[NAN]]), context=context)
        with pytest.raises(ToolError, match="count: must be at least 1"):
            tools.raster_sampling(make([[1]]), count=0, context=context)
        monkeypatch.setattr(raster_quality, "_MOST_CLASSES", 3)
        with pytest.raises(ToolError, match="4 different values"):
            tools.raster_sampling(
                make([[1, 2, 3, 4]]),
                method="same number for each class",
                context=context,
            )
