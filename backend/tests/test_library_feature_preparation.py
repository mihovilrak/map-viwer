"""Integration: preparing the fields and bands that models learn from."""

from __future__ import annotations

import dataclasses
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from learning_data import cells, column_types, make_raster, messages, read, table_of
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import feature_preparation as f
from mapviewer.postgis import Workspace
from psycopg import sql
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

pytestmark = pytest.mark.integration
library.load()

NAN = math.nan
ODD = 'A "x", %s {0}'


# --- scaling


@pytest.mark.parametrize(
    ("method", "direct"),
    [
        ("average 0, spread 1", StandardScaler()),
        ("from 0 to 1", MinMaxScaler()),
        ("median 0, middle half 1", RobustScaler()),
    ],
)
def test_scaling_is_the_same_as_in_scikit_learn(
    method: str, direct: Any, workspace: Workspace, context: RunContext
) -> None:
    x = np.random.default_rng(1).normal(size=(9, 2)) * [1000, 0.1] + [5, 0]
    table = table_of(workspace, **{ODD: x[:, 0], "b": x[:, 1], "id": range(9)})
    result = tools.scale_features(table, method=method, context=context)
    np.testing.assert_allclose(
        read(workspace, result, ODD, "b"), direct.fit_transform(x), atol=1e-12
    )
    assert read(workspace, result, "id") == list(range(9))
    # The test data is scaled like the training data.
    test = table_of(workspace, "test", **{ODD: [1.0, 2], "b": [3.0, 4]})
    result = tools.scale_features(
        test, table, fields="b", method=method, suffix="_s", context=context
    )
    wanted = direct.fit(x).transform([[0, 3], [0, 4]])[:, 1]
    np.testing.assert_allclose(read(workspace, result, "b_s"), wanted)
    assert read(workspace, result, "b") == [3, 4]


def test_scaling_odd_values(workspace: Workspace, context: RunContext) -> None:
    table = table_of(
        workspace,
        x=[1.0, 3, None, NAN, math.inf, 1e308],
        same=[0.1] * 6,
        whole=range(6),
    )
    result = tools.scale_features(table, fields="x, same, whole", context=context)
    assert read(workspace, result, "x") == [-1, 1, None, None, None, None]
    assert read(workspace, result, "same") == [0] * 6
    assert column_types(workspace, result)["whole"] == "double precision"
    assert 'All values of "same" are the same' in messages(context)
    assert "x: minus 2, divided by 1" in messages(context)
    texts = table_of(workspace, t=["a"], e=[None], id=[1])
    for fields, match in (
        ("t", "does not hold numbers"),
        ("e", "empty in all rows"),
        ("fid", "no field"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.scale_features(texts, fields=fields, context=context)
    with pytest.raises(ToolError, match="no field with numbers"):
        tools.scale_features(table_of(workspace, t=["a"], id=[1]), context=context)
    with pytest.raises(ToolError, match="already exists"):
        tools.scale_features(
            table_of(workspace, x=[1], x_s=[2]),
            suffix="_s",
            fields="x",
            context=context,
        )
    with pytest.raises(ToolError, match='no field "whole"'):
        tools.scale_features(table, texts, fields="whole", context=context)


# --- codes


def test_codes(workspace: Workspace, context: RunContext) -> None:
    table = table_of(
        workspace,
        soil=["žuta", "crvena", "žuta", None, "", "zelena"],
        level=[10, 9, 9, 2, None, 9],
        yes=[True, False, None, True, True, True],
    )
    result = tools.encode_categories(table, fields="soil, level, yes", context=context)
    assert read(workspace, result, "soil_code") == [3, 1, 3, None, None, 2]
    assert read(workspace, result, "level_code") == [3, 2, 2, 1, None, 2]
    assert read(workspace, result, "yes_code") == [2, 1, None, 2, 2, 2]
    assert "soil: 1 = crvena, 2 = zelena, 3 = žuta" in messages(context)
    result = tools.encode_categories(
        table,
        fields="soil, level",
        order="frequency",
        drop_original=True,
        context=context,
    )
    assert read(workspace, result, "soil_code") == [1, 2, 1, None, None, 3]
    assert read(workspace, result, "level_code") == [3, 1, 1, 2, None, 1]
    assert list(column_types(workspace, result)) == ["yes", "soil_code", "level_code"]


def test_a_field_for_each_category(workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, **{ODD: ["b", "%", None], f"{ODD}_b": [7, 8, 9]})
    result = tools.encode_categories(
        table,
        fields='"A ""x"", %s {0}"',
        method="a field for each category",
        context=context,
    )
    names = [f"{ODD}_%", f"{ODD}_b_2"]
    assert read(workspace, result, *names) == [(0, 1), (1, 0), (0, 0)]
    assert read(workspace, result, f"{ODD}_b") == [7, 8, 9]


def test_categories_that_cannot_be_encoded(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(
        workspace,
        many=[str(i) for i in range(1001)],
        some=[i % 201 for i in range(1001)],
        none=[None] * 1001,
    )
    for settings, match in (
        ({"fields": "many"}, "more than 1,000"),
        ({"fields": "none"}, "empty in all rows"),
        ({"fields": " "}, "at least one field"),
        (
            {"fields": "some", "method": "a field for each category"},
            "more than 200 new fields",
        ),
    ):
        with pytest.raises(ToolError, match=match):
            tools.encode_categories(table, context=context, **settings)
    assert tools.encode_categories(table, fields="some", context=context)


# --- gaps


def test_gaps_from_similar_rows(workspace: Workspace, context: RunContext) -> None:
    """Checked with scikit-learn, on data that is scaled in the same way."""
    random = np.random.default_rng(1)
    x = random.normal(size=(40, 3)) * [1, 100, 0.01] + [0, 7, 0]
    x[random.random(x.shape) < 0.2] = NAN
    table = table_of(workspace, a=x[:, 0], b=x[:, 1], c=x[:, 2])
    result = tools.impute_missing_values(table, neighbours=3, context=context)
    mean, deviation = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    wanted = KNNImputer(n_neighbors=3).fit_transform((x - mean) / deviation)
    np.testing.assert_allclose(
        read(workspace, result, "a", "b", "c"), wanted * deviation + mean
    )


def test_gaps_of_every_kind(workspace: Workspace, context: RunContext) -> None:
    table = table_of(
        workspace,
        near=[1.0, 2, 3, 100, 101, 102, 2, 101, None],
        whole=[1, 2, 4, 50, 51, 53, None, None, None],
        text=["x", "x", "y", "z", "z", "z", None, " ", None],
        yes=[True, True, False, False, False, False, None, None, None],
    )
    fields = {"fields": "whole, text, yes"}
    result = tools.impute_missing_values(
        table, **fields, compare_fields="near", neighbours=3, mark=True, context=context
    )
    found = read(workspace, result, "whole", "text", "yes")[6:]
    # Rounded averages of 1 2 4 and 50 51 53; the last row has nothing to compare.
    assert found == [(2, "x", True), (51, "z", False), (27, "z", False)]
    assert column_types(workspace, result)["whole"] == "bigint"
    assert read(workspace, result, "whole_filled") == [False] * 6 + [True] * 3
    assert read(workspace, result, "near")[-1] is None

    for method, value in (("median", 27), ("average", 27), ("most common", 1)):
        result = tools.impute_missing_values(
            table, **fields, method=method, context=context
        )
        found = read(workspace, result, "whole", "text", "yes")[6:]
        assert found == [(value, "z", False)] * 3
    result = tools.impute_missing_values(
        table, fields="near", method="median", context=context
    )
    assert read(workspace, result, "near")[-1] == 51.5
    result = tools.impute_missing_values(
        table, fields="near", method="average", context=context
    )
    assert read(workspace, result, "near")[-1] == pytest.approx(412 / 8)
    assert "near: 1 gaps filled" in messages(context)


def test_gaps_that_cannot_be_filled(workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, a=[1.0, NAN], none=[None, None], t=["x", None])
    result = tools.impute_missing_values(table, fields="a", context=context)
    assert read(workspace, result, "a") == [1, 1]
    for settings, match in (
        ({"fields": "none"}, "empty in all rows"),
        ({"fields": "t"}, "Choose fields with numbers"),
        ({"fields": "t", "compare_fields": "t"}, "does not hold numbers"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.impute_missing_values(table, context=context, **settings)
    empty = dataclasses.replace(table, fids=())
    result = tools.impute_missing_values(empty, fields="a", context=context)
    assert read(workspace, result, "a") == []
    days = workspace.create_table(sql.SQL("SELECT now()::date AS d, 1 AS a"))
    with pytest.raises(ToolError, match="holds date, which is not filled"):
        tools.impute_missing_values(days, fields="d", context=context)


def test_too_many_rows_to_compare(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f.m, "MAX_ROWS", 3)
    table = table_of(workspace, a=[1.0, 2, 3, None])
    with pytest.raises(ToolError, match="among at most 3"):
        tools.impute_missing_values(table, context=context)
    result = tools.impute_missing_values(table, method="median", context=context)
    assert read(workspace, result, "a")[-1] == 2


# --- choosing


def test_important_fields(workspace: Workspace, context: RunContext) -> None:
    random = np.random.default_rng(1)
    x = random.normal(size=(300, 3))
    kind = random.integers(0, 3, 300)
    table = table_of(
        workspace,
        noise=x[:, 0],
        curve=[None, *x[1:, 1]],
        code=kind,
        text=np.array(["p", "q", "r"])[random.integers(0, 3, 300)],
        y=x[:, 1] ** 2 + 0.01 * x[:, 2],
        c=np.array(["n", "o", "o"])[kind],
        id=range(300),
    )
    result = tools.select_important_features(
        table,
        target_field="y",
        fields="noise, curve, code, text",
        category_fields="code",
        keep=1,
        seed=1,
        context=context,
    )
    assert list(column_types(workspace, result["result"])) == ["curve", "y", "c", "id"]
    scores = result["scores"].tables[0].rows
    assert scores[0][0] == "curve"
    assert scores[0][1] > 1
    assert all(score < 0.15 for _, score, _ in scores[1:])
    assert [row[2] for row in scores] == ["yes", "no", "no", "no"]

    result = tools.select_important_features(
        table, target_field="c", category_fields="code", keep=2, seed=1, context=context
    )
    names, values, _ = zip(*result["scores"].tables[0].rows, strict=True)
    assert names[0] == "code"
    # The code says everything: the score is the entropy of c.
    share = np.mean(kind == 0)
    entropy = -share * math.log(share) - (1 - share) * math.log(1 - share)
    assert values[0] == pytest.approx(entropy, abs=1e-5)


def test_answers_are_classes_or_amounts(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(
        workspace,
        x=[i * 7 % 30 + i for i in range(30)],
        # Both estimates only differ if a class has fewer than four rows.
        few=[0] * 14 + [1, 1] + [2] * 14,
    )
    scores = {}
    for answers in ("automatic", "classes", "amounts"):
        result = tools.select_important_features(
            table, target_field="few", answers=answers, seed=1, context=context
        )
        scores[answers] = result["scores"].tables[0].rows[0][1]
    assert scores["automatic"] == scores["classes"] != scores["amounts"]
    result = tools.select_important_features(
        table, target_field="x", seed=1, context=context
    )
    assert result["scores"].values["Rows"] == 30
    with pytest.raises(ToolError, match="too few to compare"):
        tools.select_important_features(
            dataclasses.replace(table, fids=(1, 15, 21)),
            target_field="few",
            context=context,
        )
    with pytest.raises(ToolError, match="should find out"):
        tools.select_important_features(
            table, target_field="few", fields="few", context=context
        )


def test_categories_that_occur_only_once(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(
        workspace, name=list("abcdefgh"), x=range(8), y=[1.5 * i for i in range(8)]
    )
    result = tools.select_important_features(
        table, target_field="y", answers="amounts", keep=1, seed=1, context=context
    )
    rows = result["scores"].tables[0].rows
    assert (rows[0][0], rows[1][:2]) == ("x", ["name", 0])


# --- products


def test_products_and_powers(workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, a=[2.0, None], b=[3.0, 1.0], c=[5.0, 1.0], id=[1, 1])

    def names(**settings: Any) -> list[str]:
        result = tools.interaction_features(table, context=context, **settings)
        found = column_types(workspace, result)
        return [n for n in found if n not in ("a", "b", "c", "id")]

    assert names() == ["a^2", "a * b", "a * c", "b^2", "b * c", "c^2"]
    assert names(include="products") == ["a * b", "a * c", "b * c"]
    assert names(include="products", degree=3)[-1] == "a * b * c"
    assert names(include="powers", degree=4, fields="a") == ["a^2", "a^3", "a^4"]
    assert "a^2 * b" in names(degree=3)
    result = tools.interaction_features(table, fields="a, b", degree=3, context=context)
    [first, second] = read(
        workspace, result, "a^2", "a * b", "a^2 * b", "a * b^2", "b^3", "b^2"
    )
    assert first == (4, 6, 12, 18, 27, 9)
    assert second == (None, None, None, None, 1, 1)
    with pytest.raises(ToolError, match="at least two fields"):
        names(include="products", fields="a")
    many = table_of(workspace, **{f"f{i}": [1.0] for i in range(20)})
    with pytest.raises(ToolError, match="more than 200"):
        tools.interaction_features(many, context=context)


def test_names_of_products_that_are_taken(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, **{"a": [2.0], "a^2": ["old"]})
    result = tools.interaction_features(table, context=context)
    assert read(workspace, result, "a^2", "a^2_2") == [("old", 4)]


# --- neighbours


def layer_of(
    ws: Workspace,
    places: list[tuple[float, float] | None],
    srid: int = 3765,
    **more: Any,
) -> Vector:
    columns = {
        "px": [p and float(p[0]) for p in places],
        "py": [p and float(p[1]) for p in places],
        **more,
    }
    return ws.create_vector(
        sql.SQL(
            "SELECT t.*, ST_SetSRID(ST_MakePoint(px, py), {}) AS geom FROM {} AS t"
        ).format(sql.Literal(srid), ws.relation(table_of(ws, **columns))),
        srid=srid,
        name="houses",
        keep_empty=True,
    )


def test_neighbours_by_hand(workspace: Workspace, context: RunContext) -> None:
    """Four houses on a street at 0, 10, 30 and 100 m, and one without a place."""
    layer = layer_of(
        workspace,
        [(500_000 + d, 5_000_000) for d in (0, 10, 30, 100)] + [None],
        price=[1.0, 2, 4, None, 5],
    )
    result = tools.neighbourhood_features(
        layer,
        fields="price",
        neighbours=2,
        statistics="average, standard deviation, lowest, highest, difference",
        context=context,
    )
    assert isinstance(result, Vector)
    names = [f"price_near_{n}" for n in ("average", "standard_deviation", "lowest")]
    names += ["price_near_highest", "price_near_difference"]
    root = pytest.approx(math.sqrt(2))
    assert read(workspace, result, "near_count", "near_distance", *names) == [
        (2, 20, 3, root, 2, 4, -2),
        (2, 15, 2.5, pytest.approx(3 / math.sqrt(2)), 1, 4, -0.5),
        (2, 25, 1.5, pytest.approx(1 / math.sqrt(2)), 1, 2, 2.5),
        (2, 80, 3, root, 2, 4, None),
        (None,) * 7,
    ]
    near = tools.neighbourhood_features(
        layer, fields="price", neighbours=3, distance=20, context=context
    )
    assert read(workspace, near, "near_count", "near_distance", names[0], names[1]) == [
        (1, 10, 2, None),
        (2, 15, 2.5, pytest.approx(3 / math.sqrt(2))),
        (1, 20, 2, None),
        (0, None, None, None),
        (None,) * 4,
    ]


def test_neighbours_at_the_same_place(
    workspace: Workspace, context: RunContext
) -> None:
    """The feature itself never counts, however many are at its place."""
    layer = layer_of(workspace, [(1, 1)] * 6, v=[1.0, 2, 4, 8, 16, 32])
    result = tools.neighbourhood_features(
        layer, fields="v", neighbours=5, distance=0, context=context
    )
    found = read(workspace, result, "near_count", "v_near_average")
    assert found == [(5, pytest.approx((63 - v) / 5)) for v in (1, 2, 4, 8, 16, 32)]
    result = tools.neighbourhood_features(
        layer, fields="v", neighbours=1, context=context
    )
    for own, near in read(workspace, result, "v", "v_near_average"):
        assert own != near
    one = tools.neighbourhood_features(
        dataclasses.replace(layer, fids=(1,)), fields="v", context=context
    )
    assert read(workspace, one, "near_count", "v_near_average") == [(0, None)]


def test_neighbours_compared_with_all_distances(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    random = np.random.default_rng(3)
    places = random.uniform(0, 1000, (60, 2))
    value = random.normal(size=60)
    layer = layer_of(workspace, [tuple(p) for p in places.tolist()], v=value)
    settings = {"fields": "v", "neighbours": 4, "distance": 150}
    result = tools.neighbourhood_features(layer, context=context, **settings)
    found = read(workspace, result, "near_count", "v_near_average")
    distances = np.linalg.norm(places[:, None] - places[None], axis=2)
    np.fill_diagonal(distances, np.inf)
    for i, (count, average) in enumerate(found):
        near = np.argsort(distances[i])[:4]
        near = near[distances[i][near] <= 150]
        assert count == len(near)
        assert average == (pytest.approx(value[near].mean()) if count else None)


def test_neighbours_in_degrees(workspace: Workspace, context: RunContext) -> None:
    """0.001 degrees of longitude at 45 degrees north are 78.85 m."""
    layer = layer_of(workspace, [(15, 45), (15.001, 45)], srid=4326, v=[1, 2])
    result = tools.neighbourhood_features(layer, context=context, fields="v")
    # UTM shortens lengths in the middle of the zone by 0.04 %.
    assert (
        read(workspace, result, "near_distance") == [pytest.approx(78.85, rel=1e-3)] * 2
    )


def test_neighbours_wrong_use(workspace: Workspace, context: RunContext) -> None:
    layer = layer_of(workspace, [(1, 1), None], v=[1, 2])
    with pytest.raises(ToolError, match='Unknown statistic "sum"'):
        tools.neighbourhood_features(layer, statistics="sum", context=context)
    with pytest.raises(ToolError, match="no features with a geometry"):
        tools.neighbourhood_features(
            dataclasses.replace(layer, fids=(2,)), context=context
        )
    result = tools.neighbourhood_features(layer, statistics="", context=context)
    assert list(column_types(workspace, result))[-2:] == ["near_count", "near_distance"]


# --- windows


def slow_statistics(values: np.ndarray, radius: int) -> dict[str, np.ndarray]:
    """The same as the tool, cell by cell."""
    height, width = values.shape
    result = {n: np.full(values.shape, NAN) for n in f._WINDOW}
    for i, j in itertools.product(range(height), range(width)):
        if np.isnan(values[i, j]):
            continue
        window = values[
            max(0, i - radius) : i + radius + 1, max(0, j - radius) : j + radius + 1
        ]
        good = window[~np.isnan(window)]
        steps = np.concatenate(
            [np.diff(window, axis=1).ravel(), np.diff(window, axis=0).ravel()]
        )
        steps = steps[~np.isnan(steps)]
        result["average"][i, j] = good.mean()
        result["standard deviation"][i, j] = good.std()
        result["range"][i, j] = np.ptp(good)
        result["lowest"][i, j] = good.min()
        result["highest"][i, j] = good.max()
        if len(steps):
            result["contrast"][i, j] = (steps**2).mean()
    return result


@pytest.mark.parametrize("radius", [1, 3])
@pytest.mark.parametrize("size", [(9, 12), (1, 7), (6, 1), (1, 1)])
def test_window_features(
    radius: int, size: tuple[int, int], tmp_path: Path, context: RunContext
) -> None:
    random = np.random.default_rng(1)
    bands = random.integers(0, 200, (2, *size)).astype(float) + 1000
    bands[0][random.random(size) < 0.15] = NAN
    raster = make_raster(tmp_path, bands, "float64", names=["red"])
    result = tools.raster_window_features(
        raster, radius=radius, statistics=", ".join(f._WINDOW), context=context
    )
    with rasterio.open(result.path) as file:
        names = file.descriptions
    assert names[:4] == ("red", "band_2", "red average", "red standard deviation")
    found = cells(result)
    np.testing.assert_array_equal(found[:2], bands)
    for band, values in enumerate(bands):
        wanted = slow_statistics(values, radius)
        for i, name in enumerate(f._WINDOW):
            np.testing.assert_allclose(
                found[2 + 6 * band + i], wanted[name], atol=1e-6, err_msg=name
            )


def test_window_features_of_blocks(
    tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mapviewer.library import _raster

    raster = make_raster(tmp_path, np.random.default_rng(1).normal(size=(40, 33)))
    whole = cells(tools.raster_window_features(raster, radius=4, context=context))
    original = _raster.write

    def small(*args: Any, **more: Any) -> Any:
        more["size"] = 11
        return original(*args, **more)

    monkeypatch.setattr(f, "write", small)
    parts = cells(tools.raster_window_features(raster, radius=4, context=context))
    np.testing.assert_allclose(parts, whole, atol=1e-5)


def test_windows_of_plain_and_constant_rasters(
    tmp_path: Path, context: RunContext
) -> None:
    raster = make_raster(tmp_path, np.full((5, 5), 0.1))
    found = cells(
        tools.raster_window_features(
            raster,
            statistics="standard deviation; contrast; average",
            keep_original=False,
            context=context,
        )
    )
    np.testing.assert_allclose(found[:2], 0, atol=0)
    np.testing.assert_allclose(found[2], 0.1, rtol=1e-6)
    whole = make_raster(tmp_path, [[0, 255], [255, 0]], "uint8", nodata=0)
    found = cells(
        tools.raster_window_features(
            whole, radius=1, statistics="contrast, lowest", context=context
        )
    )
    # The two cells touch only at a corner, so there is no pair.
    assert np.isnan(found[1]).all()
    np.testing.assert_array_equal(found[2], [[NAN, 255], [255, NAN]])
    for text, match in (("sum", "Unknown statistic"), (" ", "at least one")):
        with pytest.raises(ToolError, match=match):
            tools.raster_window_features(raster, statistics=text, context=context)
    many = make_raster(tmp_path, np.zeros((60, 1, 1)))
    with pytest.raises(ToolError, match="would have 240 bands"):
        tools.raster_window_features(many, context=context)
