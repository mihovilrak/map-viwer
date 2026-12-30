"""Integration: shares, diversity, flows and scores, checked by hand."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from image_files import log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.spatial_models import parse_weights
from mapviewer.postgis import Workspace
from psycopg import sql
from test_library_feature_groups import points, with_values

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


@pytest.fixture
def make(make_vector: MakeVector, workspace: Workspace) -> Callable[..., Vector]:
    """Create points with fields."""

    def _make(places: Any, **fields: Any) -> Vector:
        layer = make_vector(*points(places))
        for name, values in fields.items():
            with_values(workspace, layer, "double precision", values, name)
        return layer

    return _make


def row_of(count: int) -> list[tuple[int, int]]:
    return [(i, 0) for i in range(count)]


# --- shares


def test_location_quotient(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    layer = make(
        row_of(6), part=[10, 0, 20, None, 5, 0], whole=[100, 50, 50, 9, None, 0]
    )
    result = tools.location_quotient(
        layer, field="part", total_field="whole", context=context
    )
    # 30 of 200 are 15 %.
    assert read_rows(workspace, result, "share, location_quotient") == approx(
        [(10, 10 / 15), (0, 0), (40, 40 / 15), *[(None, None)] * 3]
    )
    assert "Average share: 15%" in log(context)
    tools.location_quotient(layer, field="whole", total_field="part", context=context)
    assert "is not a part of it" in log(context)
    bad = make(row_of(2), part=[0, 0], whole=[5, 5], low=[-1, 2])
    with pytest.raises(ToolError, match="no amounts above 0"):
        tools.location_quotient(bad, field="part", total_field="whole", context=context)
    with pytest.raises(ToolError, match='"low" has values below 0'):
        tools.location_quotient(bad, field="low", total_field="whole", context=context)


def test_diversity(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    layer = make(
        row_of(5), a=[5, 1, 9, 0, 1e-300], b=[5, 2, None, 0, 0], c=[5, 1, 0, None, 0]
    )
    result = tools.diversity_index(layer, fields="a, b, c", context=context)
    quarter = -(0.5 * math.log(0.5) + 0.5 * math.log(0.25))
    rows = read_rows(workspace, result, "shannon, evenness, simpson, categories")
    assert rows == approx(
        [
            (math.log(3), 1, 2 / 3, 3),
            (quarter, quarter / math.log(3), 1 - 0.375, 3),
            (0, None, 0, 1),
            (None, None, None, None),
            (0, None, 0, 1),
        ]
    )
    two = tools.diversity_index(layer, fields="a, b", context=context)
    assert read_rows(workspace, two, "categories")[1] == (2,)
    with pytest.raises(ToolError, match="At least two fields"):
        tools.diversity_index(layer, fields="a", context=context)
    with pytest.raises(ToolError, match="All amounts are 0"):
        tools.diversity_index(
            dataclasses.replace(layer, fids=(4,)), fields="a, b", context=context
        )
    with pytest.raises(ToolError, match="values below 0"):
        tools.diversity_index(
            make(row_of(1), a=[1], b=[-1]), fields="a, b", context=context
        )


# --- flows


@pytest.fixture
def towns(make: Callable[..., Vector]) -> Vector:
    """Three towns, 1 and 3 km from the first one."""
    return make([(0, 0), (1000, 0), (0, 3000)], size=[100, 20, 90], jobs=[10, 40, 0])


class TestGravity:
    COLUMNS = "origin_id, destination_id, distance, flow, percent"

    def test_by_hand(
        self, towns: Vector, context: RunContext, workspace: Workspace
    ) -> None:
        settings: dict[str, Any] = {
            "origin_field": "size",
            "destination_field": "size",
            "context": context,
        }
        result = tools.gravity_model(towns, towns, factor=0.5, **settings)
        rows = read_rows(workspace, result, self.COLUMNS)
        one, two = 100 * 20 / 1 / 2, 100 * 90 / 9 / 2
        three = 20 * 90 / 10 / 2
        assert rows == approx(
            [
                (1, 2, 1000, one, 100 * one / (one + two)),
                (1, 3, 3000, two, 100 * two / (one + two)),
                (2, 1, 1000, one, 100 * one / (one + three)),
                (2, 3, math.hypot(1000, 3000), three, 100 * three / (one + three)),
                (3, 1, 3000, two, 100 * two / (two + three)),
                (3, 2, math.hypot(1000, 3000), three, 100 * three / (two + three)),
            ]
        )
        result = tools.gravity_model(
            towns, towns, decline="exponential", exponent=0.7, **settings
        )
        flow = read_rows(workspace, result, self.COLUMNS)[1][3]
        assert flow == pytest.approx(100 * 90 * math.exp(-0.7 * 3))
        result = tools.gravity_model(towns, towns, exponent=0, **settings)
        assert read_rows(workspace, result, self.COLUMNS)[3][3] == 1800
        plain = tools.gravity_model(towns, towns, exponent=1, context=context)
        assert read_rows(workspace, plain, self.COLUMNS)[1][3] == pytest.approx(1 / 3)

    def test_totals_are_kept(
        self, towns: Vector, context: RunContext, workspace: Workspace
    ) -> None:
        result = tools.gravity_model(
            towns,
            towns,
            origin_field="size",
            destination_field="jobs",
            keep_totals="origins",
            context=context,
        )
        rows = read_rows(workspace, result, self.COLUMNS)
        sums = {i: sum(row[3] for row in rows if row[0] == i) for i in (1, 2, 3)}
        assert sums == {
            1: pytest.approx(100),
            2: pytest.approx(20),
            3: pytest.approx(90),
        }
        # There are no jobs in the third town, and nobody goes to their own town.
        assert [row[3] for row in rows if row[1] == 3] == [0, 0]
        assert rows[0][3:] == (100, 100)

    def test_places_that_are_close(
        self, make: Callable[..., Vector], context: RunContext, workspace: Workspace
    ) -> None:
        origins, stops = make([(0, 0)]), make([(0, 0), (50, 0), (500, 0)])
        result = tools.gravity_model(origins, stops, context=context)
        flows = [row[3] for row in read_rows(workspace, result, self.COLUMNS)]
        assert flows == pytest.approx([100, 100, 4])  # at least 100 m
        result = tools.gravity_model(origins, stops, least_distance=10, context=context)
        flows = [row[3] for row in read_rows(workspace, result, self.COLUMNS)]
        assert flows == pytest.approx([1e4, 400, 4])

    def test_far_places_and_wrong_use(
        self,
        towns: Vector,
        make: Callable[..., Vector],
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        # e^(-20 * 3000) is no number, but the shares are.
        far = make([(3e6, 0), (3.0001e6, 0)])
        result = tools.gravity_model(
            dataclasses.replace(towns, fids=(1,)),
            far,
            decline="exponential",
            exponent=20,
            keep_totals="origins",
            context=context,
        )
        flows = [row[3] for row in read_rows(workspace, result, self.COLUMNS)]
        assert sum(flows) == pytest.approx(1)
        assert flows[1] / flows[0] == pytest.approx(math.exp(-20 * 0.1), rel=1e-3)
        one = dataclasses.replace(towns, fids=(1,))
        with pytest.raises(ToolError, match="no two different places"):
            tools.gravity_model(one, one, context=context)
        with pytest.raises(ToolError, match='"size" are 0'):
            tools.gravity_model(
                make([(0, 0)], size=[0]), far, origin_field="size", context=context
            )
        with pytest.raises(ToolError, match="too large"):
            tools.gravity_model(
                make([(0, 0)], size=[1e140]),
                make([(0, 0)], size=[1e140]),
                origin_field="size",
                destination_field="size",
                exponent=20,
                least_distance=0.01,
                context=context,
            )


class TestHuff:
    @pytest.fixture
    def layers(self, make: Callable[..., Vector]) -> tuple[Vector, Vector]:
        homes = make([(0, 0), (3000, 0), (9, 9)], people=[60, 30, None])
        stores = make([(1000, 0), (2000, 0)], area=[100, 300], best_store=[7, 7])
        return homes, stores

    def test_stores(
        self,
        layers: tuple[Vector, Vector],
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        homes, stores = layers
        settings: dict[str, Any] = {"store_field": "area", "context": context}
        result = tools.huff_model(homes, stores, customers_field="people", **settings)
        # From the first home, 100 / 1 against 300 / 4; from the second 25 against 300.
        first = 60 * 100 / 175 + 30 * 25 / 325
        columns = "name, expected_customers, market_share"
        assert read_rows(workspace, result, columns) == approx(
            [
                ("f1", first, 100 * first / 90),
                ("f2", 90 - first, 100 - 100 * first / 90),
            ]
        )
        assert "1 features without a geometry or an amount" in log(context)
        equal = tools.huff_model(homes, stores, exponent=0, context=context)
        assert read_rows(workspace, equal, "expected_customers") == [(1.5,), (1.5,)]
        fast = tools.huff_model(
            homes, stores, decline="exponential", exponent=1, **settings
        )
        near, far = 100 * math.exp(-1), 300 * math.exp(-2)
        near2, far2 = 300 * math.exp(-1), 100 * math.exp(-2)
        near3, far3 = (
            size * math.exp(-math.hypot(x - 9, 9) / 1000)
            for size, x in ((100, 1000), (300, 2000))
        )
        expected = near / (near + far) + far2 / (near2 + far2) + near3 / (near3 + far3)
        assert (
            read_rows(workspace, fast, "expected_customers")[0]
            == approx([(expected,)])[0]
        )

    def test_customers(
        self,
        layers: tuple[Vector, Vector],
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        homes, stores = layers
        result = tools.huff_model(
            homes,
            stores,
            customers_field="people",
            store_field="area",
            output="customers",
            context=context,
        )
        columns = "people, best_store, probability, store_distance"
        assert read_rows(workspace, result, columns) == approx(
            [
                (60, 1, 100 * 100 / 175, 1000),
                (30, 2, 100 * 300 / 325, 1000),
                (None, None, None, None),
            ]
        )
        near = tools.huff_model(
            homes, stores, least_distance=5000, output="customers", context=context
        )
        assert read_rows(workspace, near, "probability")[0] == (50,)

    def test_in_degrees(
        self,
        layers: tuple[Vector, Vector],
        context: RunContext,
        workspace: Workspace,
    ) -> None:
        homes, stores = layers
        degrees = [tools.reproject_vector(v, crs=4326, context=context) for v in layers]
        one, other = (
            read_rows(
                workspace,
                tools.huff_model(a, b, store_field="area", context=context),
                "expected_customers",
            )
            for a, b in ((homes, stores), degrees)
        )
        np.testing.assert_allclose(one, other, rtol=1e-3)

    def test_too_many_pairs(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        many = workspace.create_vector(
            sql.SQL(
                "SELECT ST_SetSRID(ST_MakePoint(i, 0), 3765) AS geom"
                " FROM generate_series(1, 1001) AS i"
            ),
            srid=3765,
        )
        for tool in ("huff_model", "gravity_model"):
            with pytest.raises(ToolError, match="1,002,001 pairs are too many"):
                tools[tool](many, many, context=context)


# --- scores


def test_weights_are_read() -> None:
    assert parse_weights('area=2; price = -1.5\n "a; ""b""=c"=3; plain; none=0') == [
        ("area", 2),
        ("price", -1.5),
        ('a; "b"=c', 3),
        ("plain", 1),
    ]
    for text in ("", ";", "a=0", "a=x", "=3", "a=inf", "a=1; a=2", "a=1e99"):
        with pytest.raises(ToolError, match=r"weight|listed twice"):
            parse_weights(text)


def test_scores(
    make: Callable[..., Vector], context: RunContext, workspace: Workspace
) -> None:
    layer = make(
        row_of(5),
        area=[10, 20, 30, None, 20],
        price=[5, 1, 9, 3, 1],
        same=[4, 4, 4, 4, 4],
    )
    result = tools.weighted_overlay_of_fields(
        layer, weights="area=3; price=-1", context=context
    )
    columns = "score, score_rank"
    # Area from 10 to 30, price from 9 down to 1.
    assert read_rows(workspace, result, columns) == approx(
        [
            ((3 * 0 + 50) / 4, 4),
            ((3 * 50 + 100) / 4, 2),
            ((3 * 100 + 0) / 4, 1),
            (None, None),
            ((3 * 50 + 100) / 4, 2),
        ]
    )
    assert "1 rows with empty fields" in log(context)
    result = tools.weighted_overlay_of_fields(
        layer, weights="area=3; price=-1", same_range=False, context=context
    )
    rows = read_rows(workspace, result, columns)
    assert [row[0] for row in rows] == [25 / 4, 59 / 4, 81 / 4, None, 59 / 4]
    result = tools.weighted_overlay_of_fields(
        layer, weights="area; same=-1", context=context
    )
    assert [row[0] for row in read_rows(workspace, result, columns)][:3] == [
        50,
        75,
        100,
    ]
    assert 'All values of "same" are the same' in log(context)
    with pytest.raises(ToolError, match="no field"):
        tools.weighted_overlay_of_fields(layer, weights="size=1", context=context)
    with pytest.raises(ToolError, match="No row has a value"):
        tools.weighted_overlay_of_fields(
            dataclasses.replace(layer, fids=(4,)), weights="area", context=context
        )
