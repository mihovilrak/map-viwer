"""Integration: neighbours of features, Moran's I and hot spots."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from mapviewer import CancelledError, RunContext, ToolError, Vector, library, tools
from mapviewer.library import _neighbours as nb
from mapviewer.library import spatial_autocorrelation as sa
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
LOCAL = ("local_morans_i", "hot_spot_analysis_gi_star")
Matrix = np.ndarray[Any, Any]


def make_layer(
    ws: Workspace, rows: Sequence[tuple[str | None, float | None]], srid: int = 3765
) -> Vector:
    """Create a layer from shapes and the values of the field ``v``."""
    values = sql.SQL(", ").join(
        sql.SQL("({}::text, {}::double precision, {})").format(
            sql.Literal(shape), sql.Literal(value), sql.Literal(i)
        )
        for i, (shape, value) in enumerate(rows, 1)
    )
    return ws.create_vector(
        sql.SQL(
            "SELECT i AS fid, ST_GeomFromText(w, {}) AS geom, v"
            " FROM (VALUES {}) AS s(w, v, i)"
        ).format(sql.Literal(srid), values),
        srid=srid,
        name="layer",
        keep_empty=True,
    )


def cell(x: int, y: int) -> str:
    """Square of 10 m."""
    a, b, c, d = 10 * x, 10 * y, 10 * x + 10, 10 * y + 10
    return f"POLYGON(({a} {b}, {c} {b}, {c} {d}, {a} {d}, {a} {b}))"


def messages(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def random_points(count: int = 60) -> tuple[Matrix, Matrix, Matrix]:
    """Return positions, skewed values, and the distances between all points."""
    random = np.random.default_rng(7)
    xy = random.uniform(0, 1000, (count, 2))
    values = random.exponential(5, count) + xy[:, 0] / 200
    away = xy[:, None, :] - xy[None, :, :]
    return xy, values, np.hypot(away[..., 0], away[..., 1])


def expected_neighbours(distances: Matrix, settings: dict[str, Any]) -> Matrix:
    """Return a full matrix with 1 for neighbours, without any index."""
    apart = distances + np.diag(np.full(len(distances), np.inf))
    if "distance" in settings:
        return (apart <= settings["distance"]).astype(float)
    result = np.zeros_like(apart)
    nearest = np.argsort(apart, axis=1)[:, : settings["neighbours"]]
    np.put_along_axis(result, nearest, 1, axis=1)
    return result


@pytest.mark.parametrize(
    "settings",
    [
        {"neighbours": 4},
        {"neighbourhood": "within distance", "distance": 130.0},
    ],
)
def test_all_tools_against_full_matrices(
    workspace: Workspace, context: RunContext, settings: dict[str, Any]
) -> None:
    xy, x, distances = random_points()
    layer = make_layer(
        workspace,
        [(f"POINT({a!r} {b!r})", v) for (a, b), v in zip(xy.tolist(), x, strict=True)],
    )
    near = expected_neighbours(distances, settings)
    counts = near.sum(axis=1)
    some = counts > 0
    n = len(x)
    away = x - x.mean()
    m2, m4 = (away**2).mean(), (away**4).mean()
    weights = np.divide(near, counts[:, None], where=some[:, None], out=near * 0)

    # Cliff and Ord, with a loop for each sum
    s0 = weights.sum()
    s1 = sum(
        (weights[i, j] + weights[j, i]) ** 2 / 2 for i in range(n) for j in range(n)
    )
    s2 = sum((weights[i].sum() + weights[:, i].sum()) ** 2 for i in range(n))
    index = n / s0 * (away @ weights @ away) / (away @ away)
    a = n * ((n**2 - 3 * n + 3) * s1 - n * s2 + 3 * s0**2)
    b = m4 / m2**2 * ((n**2 - n) * s1 - 2 * n * s2 + 6 * s0**2)
    variance = (a - b) / ((n - 1) * (n - 2) * (n - 3) * s0**2) - 1 / (n - 1) ** 2
    z = (index + 1 / (n - 1)) / math.sqrt(variance)
    values = tools.global_morans_i(layer, field="v", context=context, **settings).values
    assert values["Moran's I"] == pytest.approx(index)
    assert values["Expected I"] == pytest.approx(-1 / 59)
    assert values["Variance"] == pytest.approx(variance)
    assert values["Z"] == pytest.approx(z)
    assert values["P-value"] == pytest.approx(math.erfc(abs(z) / math.sqrt(2)))
    assert values["Features without neighbours"] == (~some).sum()

    normal = tools.global_morans_i(
        layer, field="v", assumption="normality", context=context, **settings
    ).values
    variance = (n**2 * s1 - n * s2 + 3 * s0**2) / (s0**2 * (n**2 - 1)) - 1 / (
        n - 1
    ) ** 2
    assert normal["Moran's I"] == values["Moran's I"]
    assert normal["Variance"] == pytest.approx(variance)

    # The same formula as in the literature for the conditional variance
    result = tools.local_morans_i(layer, field="v", context=context, **settings)
    rows = read_rows(workspace, result, "local_i, z_score, p_value, neighbours")
    for i, (local, score, p, count) in enumerate(rows):
        assert count == counts[i]
        if not count:
            assert (local, score, p) == (None, None, None)
            continue
        square = (weights[i] ** 2).sum()
        mean = -(away[i] ** 2) / ((n - 1) * m2)
        spread = (
            (away[i] / m2) ** 2
            * (n / (n - 2))
            * (square - 1 / (n - 1))
            * (m2 - away[i] ** 2 / (n - 1))
        )
        assert local == pytest.approx(away[i] * (weights[i] @ away) / m2)
        assert score == pytest.approx((local - mean) / math.sqrt(spread))
        assert p == pytest.approx(math.erfc(abs(score) / math.sqrt(2)))

    # Getis and Ord (1995), with weights of 1, also for the feature itself
    result = tools.hot_spot_analysis_gi_star(
        layer, field="v", context=context, **settings
    )
    for i, (score,) in enumerate(read_rows(workspace, result, "gi_z_score")):
        if not counts[i]:
            assert score is None
            continue
        w = near[i].copy()
        w[i] = 1
        below = x.std() * math.sqrt((n * (w**2).sum() - w.sum() ** 2) / (n - 1))
        assert score == pytest.approx((w @ x - x.mean() * w.sum()) / below)


def test_significance(workspace: Workspace, context: RunContext) -> None:
    xy, x, _ = random_points()
    layer = make_layer(
        workspace,
        [(f"POINT({a!r} {b!r})", v) for (a, b), v in zip(xy.tolist(), x, strict=True)],
    )
    counts = []
    for limit in (0.001, 0.1, 0.5):
        result = tools.local_morans_i(
            layer, field="v", significance=limit, context=context
        )
        rows = read_rows(workspace, result, "p_value, cluster_type")
        for p, kind in rows:
            assert (kind != "not significant") == (p <= limit)
        counts.append(sum(p <= limit for p, _ in rows))
    assert counts[0] < counts[1] < counts[2] < 60


class TestNeighbours:
    @pytest.mark.parametrize(
        ("neighbourhood", "corner", "side", "middle"),
        [("touching", 3, 5, 8), ("shared border", 2, 3, 4)],
    )
    def test_polygons(
        self,
        workspace: Workspace,
        context: RunContext,
        neighbourhood: str,
        corner: int,
        side: int,
        middle: int,
    ) -> None:
        layer = make_layer(
            workspace, [(cell(x, y), x) for y in range(3) for x in range(3)]
        )
        result = tools.local_morans_i(
            layer, field="v", neighbourhood=neighbourhood, context=context
        )
        found = [n for (n,) in read_rows(workspace, result, "neighbours")]
        counts = [
            *(corner, side, corner),
            *(side, middle, side),
            *(corner, side, corner),
        ]
        assert found == counts
        hot = tools.hot_spot_analysis_gi_star(
            layer, field="v", neighbourhood=neighbourhood, context=context
        )
        assert [n for (n,) in read_rows(workspace, hot, "neighbours")] == counts

    def test_chessboard(self, workspace: Workspace, context: RunContext) -> None:
        """All neighbours are different, so the index is -1."""
        layer = make_layer(
            workspace, [(cell(x, y), (x + y) % 2) for y in range(4) for x in range(4)]
        )
        report = tools.global_morans_i(
            layer, field="v", neighbourhood="shared border", context=context
        )
        assert report.values["Moran's I"] == pytest.approx(-1)
        assert report.values["Pattern (5% level)"] == "Near features are different"

    def test_metres_and_not_degrees(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        # At 60 degrees north, a degree of longitude is only half as long.
        layer = make_layer(
            workspace,
            [
                *[("POINT(10 60)", 1), ("POINT(10 60.7)", 2)],
                *[("POINT(11 60)", 4), ("POINT(30 60)", 7)],
            ],
            srid=4326,
        )

        def count(distance: float) -> list[int]:
            result = tools.local_morans_i(
                layer,
                field="v",
                neighbourhood="within distance",
                distance=distance,
                context=context,
            )
            return [n for (n,) in read_rows(workspace, result, "neighbours")]

        # 55.8 km to the east, 78.0 km to the north
        assert count(56_000) == [1, 0, 1, 0]
        assert count(79_000) == [2, 1, 1, 0]
        found = nb.find(context, layer, "v", "nearest", 1, None)
        assert list(zip(found.first, found.second, strict=True)) == [
            *[(0, 2), (1, 0), (2, 0), (3, 2)]
        ]

    def test_web_mercator(self, workspace: Workspace, context: RunContext) -> None:
        """At 60 degrees north, 100 m look like 200 m."""
        layer = make_layer(
            workspace,
            [(f"POINT({x} 8399738)", v) for v, x in enumerate((0, 190, 400, 900))],
            srid=3857,
        )
        found = nb.find(context, layer, "v", "within distance", 1, 100)
        assert found.counts.tolist() == [1, 1, 0, 0]

    def test_points_at_the_same_place(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        shapes = ["POINT(5 5)"] * 3 + ["POINT(6 5)", "POINT(9 9)"]
        layer = make_layer(workspace, [(s, i) for i, s in enumerate(shapes)])
        found = nb.find(context, layer, "v", "within distance", 1, 0)
        assert found.counts.tolist() == [2, 2, 2, 0, 0]
        found = nb.find(context, layer, "v", "nearest", 2, None)
        assert found.counts.tolist() == [2] * 5
        assert set(found.second[:6].tolist()) == {0, 1, 2}

    def test_lines_are_measured_from_their_centre(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        layer = make_layer(
            workspace,
            [
                *[("LINESTRING(0 0, 100 0)", 1), ("LINESTRING(0 1, 10 1)", 2)],
                *[("POINT(51 0)", 3), ("POINT(6 1)", 5)],
            ],
        )
        found = nb.find(context, layer, "v", "within distance", 1, 2)
        assert found.second.tolist() == [2, 3, 0, 1]

    def test_limit(
        self,
        workspace: Workspace,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        layer = make_layer(workspace, [(f"POINT({i} 0)", i) for i in range(10)])
        monkeypatch.setattr(nb, "MAX_PAIRS", 18)
        monkeypatch.setattr(nb, "_BLOCK", 3)
        found = nb.find(context, layer, "v", "within distance", 1, 1)
        assert len(found.first) == 18
        with pytest.raises(ToolError, match="shorter distance"):
            nb.find(context, layer, "v", "within distance", 1, 2)
        with pytest.raises(ToolError, match="fewer neighbours"):
            nb.find(context, layer, "v", "nearest", 2, None)

    def test_cancel(
        self, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(nb, "_BLOCK", 3)
        layer = make_layer(workspace, [(f"POINT({i} 0)", i) for i in range(10)])
        context = RunContext(
            resources={"workspace": workspace}, on_progress=lambda _: context.cancel()
        )
        with pytest.raises(CancelledError):
            tools.global_morans_i(layer, field="v", context=context)


def test_clusters_and_outliers(workspace: Workspace, context: RunContext) -> None:
    """High values on the left, low ones on the right, and one of each misplaced."""
    values = {
        (x, y): (90 if x < 6 else 10) + (x * 7 + y * 3) % 5
        for x in range(12)
        for y in range(12)
    }
    values[2, 5], values[9, 5] = 10, 90
    places = list(values)
    layer = make_layer(workspace, [(cell(*xy), v) for xy, v in values.items()])
    settings = {"field": "v", "neighbourhood": "touching", "context": context}
    types = dict(
        zip(
            places,
            read_rows(
                workspace, tools.local_morans_i(layer, **settings), "cluster_type"
            ),
            strict=True,
        )
    )
    assert types[2, 5] == ("low-high",)
    assert types[9, 5] == ("high-low",)
    assert types[1, 1] == ("high-high",)
    assert types[10, 10] == ("low-low",)
    assert types[0, 0] == ("not significant",)
    result = tools.hot_spot_analysis_gi_star(layer, **settings)
    spots = dict(zip(places, read_rows(workspace, result, "hot_spot"), strict=True))
    assert spots[1, 1] == ("hot spot 99%",)
    assert spots[10, 10] == ("cold spot 99%",)
    assert spots[5, 7] == ("not significant",)
    report = tools.global_morans_i(layer, **settings)
    assert report.values["Pattern (5% level)"] == "Near features are similar"


def test_correction_changes_the_classes_only(
    workspace: Workspace, context: RunContext
) -> None:
    """Values without any pattern."""
    random = np.random.default_rng(3)
    xy = random.uniform(0, 1000, (400, 2)).tolist()
    values = random.normal(size=400).tolist()
    layer = make_layer(
        workspace,
        [(f"POINT({x!r} {y!r})", v) for (x, y), v in zip(xy, values, strict=True)],
    )
    for tool, column, limit in (
        ("local_morans_i", "cluster_type", 0.05),
        ("hot_spot_analysis_gi_star", "hot_spot", 0.1),
    ):
        plain, strict = (
            read_rows(
                workspace,
                tools[tool](
                    layer, field="v", correct_for_many_tests=correct, context=context
                ),
                f"p_value, {column}",
            )
            for correct in (False, True)
        )
        assert [p for p, _ in plain] == [p for p, _ in strict]
        by_chance = [c for p, c in plain if p <= limit]
        assert len(by_chance) > 400 * limit / 3
        assert "not significant" not in by_chance
        # Nearly all of those were there by chance.
        assert sum(c != "not significant" for _, c in strict) <= 2


def test_rows_that_take_no_part_are_kept(
    workspace: Workspace, context: RunContext
) -> None:
    layer = make_layer(
        workspace,
        [
            *[("POINT(0 0)", 1), ("POINT(1 0)", None), ("POINT(2 0)", 4)],
            *[(None, 5), ("POINT(3 0)", 5), ("POINT EMPTY", 5)],
            *[("POINT(4 0)", math.nan), ("POINT(5 0)", 9), ("POINT(900 0)", 2)],
        ],
    )
    settings = {"neighbourhood": "within distance", "distance": 2.0}
    for tool, column in zip(LOCAL, ("cluster_type", "hot_spot"), strict=True):
        result = tools[tool](layer, field="v", context=context, **settings)
        assert isinstance(result, Vector)
        assert result.geom_type == "MultiPoint"
        rows = read_rows(workspace, result, f"fid, v, neighbours, {column}")
        assert [row[0] for row in rows] == list(range(1, 10))
        assert [row[2] for row in rows] == [1, None, 2, None, 2, None, None, 1, 0]
        assert [row[3] is None for row in rows] == [
            *[False, True, False, True, False, True, True, False, False]
        ]
        assert rows[8][3] == "no neighbours"
    assert "4 features take no part" in messages(context)
    assert "1 features have no neighbours" in messages(context)
    report = tools.global_morans_i(layer, field="v", context=context, **settings)
    assert report.values["Features used"] == 5
    assert report.values["Features without neighbours"] == 1


def test_selected_features_and_names_in_use(
    workspace: Workspace, context: RunContext
) -> None:
    layer = make_layer(workspace, [(f"POINT({i} 0)", i**2) for i in range(9)])
    some = Vector(
        layer.table, "layer", fids=(2, 3, 5, 7, 8), srid=3765, geom_type="MultiPoint"
    )
    first = tools.local_morans_i(some, field="v", neighbours=2, context=context)
    assert len(read_rows(workspace, first, "fid")) == 5
    second = tools.local_morans_i(first, field="v", neighbours=2, context=context)
    columns = "local_i, cluster_type, neighbours"
    again = "local_i_2, cluster_type_2, neighbours_2"
    rows = read_rows(workspace, second, columns)
    assert rows == read_rows(workspace, second, again)
    assert rows == read_rows(workspace, first, columns)


@pytest.mark.parametrize("tool", ["global_morans_i", *LOCAL])
@pytest.mark.parametrize(
    ("rows", "settings", "message"),
    [
        ([(None, 1)], {}, "At least 4"),
        ([("POINT(0 0)", 1)], {}, "At least 4"),
        ([(f"POINT({i} 0)", 0.1) for i in range(9)], {}, "are the same"),
        ([(f"POINT({i} 0)", i) for i in range(5)], {}, "all others"),
        (
            [(f"POINT({i} 0)", i) for i in range(5)],
            {"neighbourhood": "within distance"},
            "a value is needed",
        ),
        (
            [(f"POINT({i} 0)", i) for i in range(5)],
            {"neighbourhood": "within distance", "distance": 0.5},
            "No feature has neighbours",
        ),
        (
            [(f"POINT({i} 0)", i) for i in range(5)],
            {"neighbourhood": "touching"},
            "expected polygons",
        ),
    ],
)
def test_errors(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    rows: list[Any],
    settings: dict[str, Any],
    message: str,
) -> None:
    layer = make_layer(workspace, rows)
    with pytest.raises(ToolError, match=message):
        tools[tool](layer, field="v", context=context, **settings)


def test_fields_without_numbers(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(*(f"POINT({i} 0)" for i in range(20)))
    with pytest.raises(ToolError, match="At least 4"):
        tools.global_morans_i(layer, field="name", context=context)
    with pytest.raises(ToolError, match="no field"):
        tools.global_morans_i(layer, field="missing", context=context)
    report = tools.global_morans_i(
        layer, field="value", assumption=sa.NORMALITY, context=context
    )
    assert report.values["Assumption"] == "normality, two-sided"
    assert report.to_dict()["values"]["Neighbourhood"] == "8 nearest"
