"""Integration: mean centre, nearest neighbours and correlations of fields."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from mapviewer import RunContext, Table, ToolError, Vector, catalogue, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql
from pyproj import Transformer

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
XY = "ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom))"


def points(*xy: tuple[float, float]) -> list[str]:
    return [f"POINT({x!r} {y!r})" for x, y in xy]


def run(ws: Workspace, statement: str, layer: Vector) -> None:
    """Change a test layer; ``{}`` is its table."""
    text: Any = statement
    with ws.connection() as conn:
        conn.execute(sql.SQL(text).format(ws.relation(layer)))


def make_table(ws: Workspace, query: str) -> Table:
    """Create a plain table from a query."""
    return ws.create_table(sql.SQL(cast(Any, query.replace("%", "%%"))), name="table")


def messages(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def test_tools_fit_the_catalogue() -> None:
    entries = [
        entry
        for entry in catalogue()
        if entry.category == "Spatial statistics" and entry.stage == 1
    ]
    assert len(entries) == 9
    for entry in entries:
        tool = tools[entry.id]
        assert tool.name == entry.name
        assert tool.help
        assert tuple(port.type for port in tool.inputs) == entry.inputs
        assert tool.outputs[0].type == entry.output
        assert all(param.help for param in tool.params)


class TestMeanCentre:
    def test_weights(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        """The values are 1, 2 and 3."""
        layer = make_vector(*points((0, 0), (6, 0), (0, 12)))
        result = tools.mean_centre(layer, context=context)
        assert read_rows(workspace, result, f"{XY}, count") == approx([(2, 4, 3)])
        assert result.geom_type == "MultiPoint"
        assert result.srid == 3765
        result = tools.mean_centre(layer, weight_field="value", context=context)
        columns = f"{XY}, count, total_weight"
        assert read_rows(workspace, result, columns) == approx([(2, 6, 3, 6)])

    def test_groups_and_missing_values(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(
            *points((0, 0), (10, 0), (0, 50), (0, 70), (3, 3), (4, 4), (5, 5))
        )
        run(workspace, "ALTER TABLE {} RENAME COLUMN name TO count", layer)
        run(
            workspace,
            "UPDATE {} SET count = CASE WHEN fid <= 2 THEN 'a' WHEN fid <= 4 THEN 'b'"
            " WHEN fid = 7 THEN 'zero' END,"
            " value = CASE fid WHEN 1 THEN 3 WHEN 2 THEN 1 WHEN 6 THEN NULL"
            " WHEN 7 THEN 0 ELSE 1 END",
            layer,
        )
        result = tools.mean_centre(
            layer, weight_field="value", group_field="count", context=context
        )
        columns = f"count, {XY}, count_2, total_weight"
        assert read_rows(workspace, result, columns) == approx(
            [("a", 2.5, 0, 2, 4), ("b", 0, 60, 2, 2), (None, 3, 3, 1, 1)]
        )
        assert "1 features without a geometry or a weight" in messages(context)

    def test_shapes_count_as_one_place(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(
            "POLYGON((0 0, 100 0, 100 100, 0 100, 0 0))",
            "LINESTRING(200 0, 200 10, 200 20)",
            "MULTIPOINT((0 0), (20 0))",
        )
        result = tools.mean_centre(layer, context=context)
        assert read_rows(workspace, result, XY) == approx([(260 / 3, 20)])

    def test_on_the_globe(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        def centre(*xy: tuple[float, float]) -> tuple[float, float]:
            layer = make_vector(*points(*xy), srid=4326)
            [found] = read_rows(
                workspace, tools.mean_centre(layer, context=context), XY
            )
            return found

        assert centre((-10, 0), (10, 0)) == pytest.approx((0, 0), abs=1e-9)
        x, y = centre((170, 10), (-170, 10))
        assert abs(x) == pytest.approx(180)
        # The shortest way between both is a little closer to the pole.
        assert y == pytest.approx(
            math.degrees(
                math.atan(math.tan(math.radians(10)) / math.cos(math.radians(10)))
            )
        )
        # In a small area it is the same place as in a plane.
        xy = [(16.0, 45.0), (16.02, 45.01), (16.05, 45.0), (16.01, 45.04)]
        plane = Transformer.from_crs(4326, 32633, always_xy=True)
        x, y = plane.transform(*centre(*xy))
        expected = np.mean([plane.transform(*p) for p in xy], axis=0)
        assert math.dist((x, y), expected) < 0.1
        layer = make_vector("POINT(0 0)", srid=4326)
        run(workspace, "DELETE FROM {}", layer)
        with pytest.raises(ToolError, match="no features"):
            tools.mean_centre(layer, context=context)

    def test_bad_weights(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(*points((0, 0), (6, 0)))
        with pytest.raises(ToolError, match="with a number"):
            tools.mean_centre(layer, weight_field="name", context=context)
        run(workspace, "UPDATE {} SET value = 0", layer)
        with pytest.raises(ToolError, match="are 0"):
            tools.mean_centre(layer, weight_field="value", context=context)
        run(workspace, "UPDATE {} SET value = -1 WHERE fid = 1", layer)
        with pytest.raises(ToolError, match="below 0"):
            tools.mean_centre(layer, weight_field="value", context=context)

    def test_selection(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(*points((0, 0), (6, 0), (0, 12)))
        some = Vector(layer.table, fids=(1, 2), srid=3765, geom_type="MultiPoint")
        result = tools.mean_centre(some, context=context)
        assert read_rows(workspace, result, XY) == approx([(3, 0)])


class TestNearestNeighbours:
    def test_grid(self, make_vector: MakeVector, context: RunContext) -> None:
        """Worked by hand with the constant of Clark and Evans, 0.26136."""
        layer = make_vector(
            *points(*((x * 10, y * 10) for x in range(5) for y in range(5)))
        )
        report = tools.nearest_neighbour_analysis(layer, area=2500, context=context)
        values = report.values
        assert values["Average distance to the nearest feature (m)"] == (
            pytest.approx(10)
        )
        assert values["Expected distance (m)"] == pytest.approx(5)
        assert values["Clark-Evans index"] == pytest.approx(2)
        assert values["Z"] == pytest.approx(
            5 / (0.26136 / math.sqrt(25 * 25 / 2500)), rel=1e-4
        )
        assert values["Pattern (5% level)"] == "Spread evenly"
        assert values["P-value"] < 1e-10

        # The points themselves cover 40 by 40 m.
        report = tools.nearest_neighbour_analysis(layer, context=context)
        assert report.values["Size of the study area (m²)"] == pytest.approx(1600)
        assert report.values["Clark-Evans index"] == pytest.approx(2.5)
        assert "more than the study area" not in messages(context)
        tools.nearest_neighbour_analysis(layer, area=100, context=context)
        assert "more than the study area" in messages(context)

    def test_random_points(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        xy = np.random.default_rng(5).uniform(0, 1000, (150, 2))
        away = xy[:, None, :] - xy[None, :, :]
        distances = np.hypot(away[..., 0], away[..., 1]) + np.diag([np.inf] * 150)
        layer = make_vector(*points(*xy.tolist()))
        report = tools.nearest_neighbour_analysis(layer, area=1e6, context=context)
        observed = distances.min(axis=1).mean()
        ratio = observed / (0.5 / math.sqrt(150 / 1e6))
        assert report.values["Clark-Evans index"] == pytest.approx(ratio)
        z = (observed - 0.5 / math.sqrt(150 / 1e6)) / (
            0.26136 / math.sqrt(150 * 150 / 1e6)
        )
        assert report.values["Z"] == pytest.approx(z, rel=1e-4)
        assert report.values["Pattern (5% level)"].startswith("Not significantly")

    def test_clusters_and_equal_places(
        self, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(
            *points(*((x, y) for x in (0, 1, 1, 900) for y in (0, 1, 800)))
        )
        report = tools.nearest_neighbour_analysis(layer, context=context)
        assert report.values["Pattern (5% level)"] == "Clustered"
        assert report.values["Features at the same place as another"] == 6

    def test_study_area(self, make_vector: MakeVector, context: RunContext) -> None:
        triangle = make_vector(*points((0, 0), (100, 0), (0, 100), (20, 20)))
        for choice, area in (("extent", 10_000), ("convex hull", 5_000)):
            report = tools.nearest_neighbour_analysis(
                triangle, study_area=choice, context=context
            )
            assert report.values["Study area"] == choice
            assert report.values["Size of the study area (m²)"] == pytest.approx(area)

    def test_degrees(self, make_vector: MakeVector, context: RunContext) -> None:
        """The rectangle is measured upright in degrees, but in square metres."""
        layer = make_vector(
            *points((16, 45), (17, 45), (17, 46), (16, 46), (16.5, 45.5)), srid=4326
        )
        report = tools.nearest_neighbour_analysis(layer, context=context)
        assert report.values["Size of the study area (m²)"] == pytest.approx(
            8.686e9, rel=2e-3
        )
        # From the middle to the corners, about 39.1 or 39.4 km and 55.6 km
        assert report.values[
            "Average distance to the nearest feature (m)"
        ] == pytest.approx(68_200, rel=0.01)

    def test_errors(self, make_vector: MakeVector, context: RunContext) -> None:
        with pytest.raises(ToolError, match="three features"):
            tools.nearest_neighbour_analysis(make_vector("POINT(1 1)"), context=context)
        line = make_vector(*points((0, 0), (5, 0), (9, 0)))
        with pytest.raises(ToolError, match="no area"):
            tools.nearest_neighbour_analysis(line, context=context)
        report = tools.nearest_neighbour_analysis(line, area=100, context=context)
        assert report.values["Average distance to the nearest feature (m)"] == (
            pytest.approx(14 / 3 - 1 / 3)
        )


FIELDS = """
    SELECT i, sin(i * 7) * 10 + i AS a,
        CASE WHEN i % 5 <> 0 THEN round(cos(i * 3)::numeric * 4) END AS b,
        CASE WHEN i % 7 <> 0 THEN (i * i)::text END AS "c, %",
        0.1::double precision AS same, 'x' AS name,
        CASE WHEN i < 3 THEN i END AS few
    FROM generate_series(1, 40) AS s(i)
"""


def ranks(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Average rank of each value, counted one by one."""
    return np.array(
        [(values < v).sum() + ((values == v).sum() + 1) / 2 for v in values]
    )


class TestCorrelations:
    @pytest.mark.parametrize("method", ["Pearson", "Spearman"])
    def test_pairs(
        self, workspace: Workspace, context: RunContext, method: str
    ) -> None:
        table = make_table(workspace, FIELDS)
        result = tools.correlation_matrix(
            table, fields='a, b, "c, %"', method=method, context=context
        )
        rows = read_rows(workspace, result, "field_1, field_2, correlation, count")
        assert [row[:2] for row in rows] == [("a", "b"), ("a", "c, %"), ("b", "c, %")]
        i = np.arange(1, 41)
        data = {
            "a": np.sin(i * 7) * 10 + i,
            "b": np.where(i % 5 != 0, np.round(np.cos(i * 3) * 4), np.nan),
            "c, %": np.where(i % 7 != 0, i * i, np.nan),
        }
        for x, y, value, count in rows:
            both = ~np.isnan(data[x]) & ~np.isnan(data[y])
            first, second = data[x][both], data[y][both]
            if method == "Spearman":
                first, second = ranks(first), ranks(second)
            assert count == both.sum()
            assert value == pytest.approx(np.corrcoef(first, second)[0, 1])
        assert [row[3] for row in rows] == [32, 35, 28]
        # The same p-value as the tool for two fields
        tool = f"{method.lower()}_correlation"
        report = tools[tool](table, x_field="a", y_field="b", context=context)
        [(p, *_), *_] = read_rows(workspace, result, "p_value")
        assert p == pytest.approx(report.values["P-value"])

    def test_matrix(self, workspace: Workspace, context: RunContext) -> None:
        table = make_table(
            workspace,
            "SELECT i AS field, -i AS b, i * i AS c FROM generate_series(1, 5) AS s(i)",
        )
        result = tools.correlation_matrix(table, layout="matrix", context=context)
        square = np.corrcoef(range(1, 6), [1, 4, 9, 16, 25])[0, 1]
        assert read_rows(workspace, result, "field_2, field, b, c") == approx(
            [("field", 1, -1, square), ("b", -1, 1, -square), ("c", square, -square, 1)]
        )

    def test_fields_without_a_result(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        """Text is not used by default; equal values and few rows give nothing."""
        table = make_table(workspace, FIELDS)
        result = tools.correlation_matrix(table, context=context)
        rows = read_rows(workspace, result, "field_1, field_2, correlation, count")
        assert {name for row in rows for name in row[:2]} == {
            *("i", "a", "b", "same", "few")
        }
        empty = [row for row in rows if {"same", "few"} & set(row[:2])]
        assert len(empty) == 7
        assert all(row[2] is None for row in empty)
        assert ("i", "few", None, 2) in empty
        assert all(row[2] is not None for row in rows if row not in empty)

    def test_layers_and_errors(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(*points((0, 0), (6, 0), (0, 12)))
        with pytest.raises(ToolError, match="At least two"):
            tools.correlation_matrix(layer, context=context)
        with pytest.raises(ToolError, match="plain numbers"):
            tools.correlation_matrix(layer, fields="value, name", context=context)
        with pytest.raises(ToolError, match="no field"):
            tools.correlation_matrix(layer, fields="value, other", context=context)
        run(workspace, "ALTER TABLE {} ADD COLUMN twice float", layer)
        run(workspace, "UPDATE {} SET twice = 2 * value", layer)
        result = tools.correlation_matrix(layer, context=context)
        assert not isinstance(result, Vector)
        assert read_rows(workspace, result, "correlation, count, p_value") == approx(
            [(1, 3, 0)]
        )
        many = make_table(
            workspace, "SELECT " + ", ".join(f"{i} AS f{i}" for i in range(51))
        )
        with pytest.raises(ToolError, match="At most 50"):
            tools.correlation_matrix(many, context=context)
