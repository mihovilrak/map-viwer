"""Integration: training models on tables, and predicting with them."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from learning_data import column_types, messages, read, table_of, train
from mapviewer import File, RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library import _models as m
from mapviewer.postgis import Workspace
from psycopg import sql
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

pytestmark = pytest.mark.integration
library.load()

CLASSIFIERS = [
    "train_random_forest_classifier",
    "train_gradient_boosting_classifier",
    "train_extra_trees_classifier",
    "train_decision_tree",
    "train_support_vector_classifier",
    "train_nearest_neighbour_classifier",
    "train_logistic_regression",
    "train_naive_bayes_classifier",
    "train_neural_network_classifier",
]
REGRESSIONS = [
    "train_random_forest_regression",
    "train_gradient_boosting_regression",
    "train_ridge_or_lasso_regression",
    "train_support_vector_regression",
    "train_neural_network_regression",
    "train_gaussian_process",
    "train_quantile_regression",
]


def groups(count: int = 20, spread: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Three groups of points that are far from each other."""
    random = np.random.default_rng(4)
    centres = np.array([[0, 0], [5, 0], [0, 5]])
    truth = np.repeat([0, 1, 2], count)
    return centres[truth] + random.normal(0, spread, (3 * count, 2)), truth


NAMES = np.array(["Čista voda", "grad", "šuma 'A'"])


@pytest.fixture
def samples(workspace: Workspace) -> Table:
    x, truth = groups()
    return table_of(workspace, a=x[:, 0], b=x[:, 1], kind=NAMES[truth])


@pytest.fixture
def places(workspace: Workspace) -> Table:
    """New rows, one in the middle of each group."""
    return table_of(workspace, "new", b=[0.1, 0.2, 4.8], a=[4.9, -0.1, 0.2])


def predict(rows: Table, model: File, context: RunContext, **settings: Any) -> Table:
    return tools.predict_to_layer_or_table(rows, model, context=context, **settings)


# --- all kinds


@pytest.mark.parametrize("tool", CLASSIFIERS)
def test_classes_that_are_clear(
    tool: str, samples: Table, places: Table, workspace: Workspace, context: RunContext
) -> None:
    """Every classifier has to find groups that are far apart."""
    model = train(tool, samples, context, class_field="kind")
    assert model.path.suffix == ".mvmodel"
    assert model.name.startswith("samples ")
    result = predict(places, model, context)
    assert read(workspace, result, "prediction") == ["grad", "Čista voda", "šuma 'A'"]
    known = m.read(model)
    assert known.names == ["a", "b"]
    assert known.classes == ("grad", "Čista voda", "šuma 'A'")
    assert known.quality["Accuracy"] == 1
    assert known.quality["Test samples"] == 15
    assert "Accuracy 1" in messages(context)


@pytest.mark.parametrize("tool", REGRESSIONS)
def test_numbers_that_follow_a_rule(
    tool: str, workspace: Workspace, context: RunContext
) -> None:
    """The error is small against the range of the numbers, from 5 to 55."""
    x = np.linspace(0, 10, 101)
    table = table_of(workspace, x=x, y=5 * x + 5)
    model = train(tool, table, context, target_field="y")
    rows = table_of(workspace, "new", x=[2.02, 5.01, 7.93])
    found = np.array(read(workspace, predict(rows, model, context), "prediction"))
    np.testing.assert_allclose(found, [15.1, 30.05, 44.65], atol=2.5)
    assert m.read(model).quality["R squared"] > 0.95


@pytest.mark.parametrize(
    "tool",
    [t for t in (*CLASSIFIERS, *REGRESSIONS) if t != "train_quantile_regression"],
)
def test_the_seed_decides(tool: str, workspace: Workspace, context: RunContext) -> None:
    random = np.random.default_rng(1)
    x, z = random.normal(size=(2, 60))
    y = x + random.normal(size=60)
    target = {"class_field": "c"} if tool in CLASSIFIERS else {"target_field": "y"}
    table = table_of(workspace, x=x, z=z, y=y, c=np.where(y > 0, "a", "b"))
    contents = []
    for seed in (5, 5, 6, 7):
        m._cache.clear()
        model = train(tool, table, context, fields="x, z", **target, seed=seed)
        rows = predict(table, model, context)
        contents.append((m.read(model).quality, read(workspace, rows, "prediction")))
    assert contents[0] == contents[1]
    assert any(other[0] != contents[0][0] for other in contents[2:])


@pytest.mark.parametrize("tool", [*CLASSIFIERS, *REGRESSIONS])
def test_the_share_that_is_kept_back(
    tool: str, samples: Table, context: RunContext
) -> None:
    """The share decides how many samples test the model; it learns from all of them."""
    if tool in CLASSIFIERS:
        chosen = {"class_field": "kind"}
    else:
        chosen = {"target_field": "a", "fields": "b"}
    for share, count in ((0, None), (0.1, 6), (0.5, 30)):
        known = m.read(train(tool, samples, context, test_share=share, **chosen))
        assert known.quality.get("Test samples") == count
        assert len(known.y) == 60


# --- the same as scikit-learn


def _noisy(workspace: Workspace) -> tuple[Table, np.ndarray, np.ndarray]:
    random = np.random.default_rng(2)
    x = random.normal(size=(80, 3)) * [1, 10, 100]
    y = np.digitize(x[:, 0] + x[:, 1] / 10 + random.normal(size=80), [-1, 1])
    return table_of(workspace, a=x[:, 0], b=x[:, 1], c=x[:, 2], y=y), x, y


@pytest.mark.parametrize(
    ("tool", "settings", "direct", "scaled"),
    [
        (
            "train_random_forest_classifier",
            {"trees": 7, "max_depth": 3, "min_leaf": 2, "balanced": True},
            RandomForestClassifier(
                7,
                max_depth=3,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=1,
            ),
            False,
        ),
        (
            "train_nearest_neighbour_classifier",
            {"neighbours": 7, "closer_counts_more": True},
            KNeighborsClassifier(7, weights="distance"),
            True,
        ),
        (
            "train_nearest_neighbour_classifier",
            {"neighbours": 3},
            KNeighborsClassifier(3),
            True,
        ),
        (
            "train_logistic_regression",
            {"strength": 4, "balanced": True},
            LogisticRegression(alpha=4, class_weight="balanced", max_iter=1000),
            True,
        ),
        ("train_naive_bayes_classifier", {}, GaussianNB(), False),
        (
            "train_naive_bayes_classifier",
            {"equal_classes": True},
            GaussianNB(priors=[1 / 3] * 3),
            False,
        ),
    ],
)
def test_the_same_as_scikit_learn(
    tool: str,
    settings: dict[str, Any],
    direct: Any,
    scaled: bool,
    workspace: Workspace,
    context: RunContext,
) -> None:
    table, x, y = _noisy(workspace)
    model = train(tool, table, context, class_field="y", **settings)
    result = tools.predict_class_probabilities(table, model, context=context)
    if scaled:
        x = StandardScaler().fit_transform(x)
    wanted = direct.fit(x, y).predict_proba(x)
    np.testing.assert_allclose(
        read(workspace, result, "p_0", "p_1", "p_2"), wanted, atol=1e-9
    )
    assert column_types(workspace, predict(table, model, context))["prediction"] == (
        "bigint"
    )
    found = read(workspace, predict(table, model, context), "prediction")
    assert found == direct.predict(x).tolist()


@pytest.mark.parametrize("kernel", ["curved", "straight", "polynomial"])
@pytest.mark.parametrize("balanced", [True, False])
def test_support_vectors(
    kernel: str, balanced: bool, workspace: Workspace, context: RunContext
) -> None:
    table, x, y = _noisy(workspace)
    model = train(
        "train_support_vector_classifier",
        table,
        context,
        class_field="y",
        kernel=kernel,
        penalty=3,
        balanced=balanced,
    )
    x = StandardScaler().fit_transform(x)
    names = {"curved": "rbf", "straight": "linear", "polynomial": "poly"}
    direct = SVC(
        kernel=names[kernel], C=3, class_weight="balanced" if balanced else None
    ).fit(x, y)
    found = read(workspace, predict(table, model, context), "prediction")
    assert found == direct.predict(x).tolist()
    with pytest.raises(ToolError, match="no probabilities"):
        tools.predict_class_probabilities(table, model, context=context)


@pytest.mark.parametrize(
    ("method", "direct"), [("ridge", Ridge(5)), ("lasso", Lasso(5))]
)
def test_linear_regressions(
    method: str, direct: Any, workspace: Workspace, context: RunContext
) -> None:
    table, x, _ = _noisy(workspace)
    y = x[:, 0] * 7 - x[:, 1] + 3
    table = table_of(workspace, a=x[:, 0], b=x[:, 1], c=x[:, 2], y=y)
    model = train(
        "train_ridge_or_lasso_regression",
        table,
        context,
        target_field="y",
        method=method,
        strength=5,
    )
    x = StandardScaler().fit_transform(x)
    np.testing.assert_allclose(
        read(workspace, predict(table, model, context), "prediction"),
        direct.fit(x, y).predict(x),
        atol=1e-9,
    )


def test_strength_between_ridge_and_lasso(
    workspace: Workspace, context: RunContext
) -> None:
    """With a strength above the spread, lasso and the mix leave the field out."""
    table = table_of(workspace, x=range(10), y=range(10))
    for method, constant in (("ridge", False), ("lasso", True), ("both", True)):
        model = train(
            "train_ridge_or_lasso_regression",
            table,
            context,
            target_field="y",
            method=method,
            strength=100,
        )
        found = read(workspace, predict(table, model, context), "prediction")
        assert np.mean(found) == pytest.approx(4.5)
        assert (np.ptp(found) < 1e-9) == constant


def test_forests_for_numbers(workspace: Workspace, context: RunContext) -> None:
    table, x, _ = _noisy(workspace)
    y = x[:, 0] * x[:, 1]
    table = table_of(workspace, a=x[:, 0], b=x[:, 1], c=x[:, 2], y=y)
    model = train(
        "train_random_forest_regression",
        table,
        context,
        target_field="y",
        trees=6,
        max_depth=4,
        min_leaf=3,
    )
    direct = RandomForestRegressor(
        6, max_depth=4, min_samples_leaf=3, random_state=1
    ).fit(x, y)
    np.testing.assert_allclose(
        read(workspace, predict(table, model, context), "prediction"),
        direct.predict(x),
    )


# --- settings


def test_depth_and_leaves_of_a_tree(
    samples: Table, workspace: Workspace, context: RunContext
) -> None:
    """The rules in the log separate the groups at half the distance."""
    model = train("train_decision_tree", samples, context, class_field="kind")
    text = messages(context)
    assert "If a <= " in text
    assert "(100% of 20 samples)" in text
    known, estimator = m.load(context, model)
    assert estimator[-1].get_depth() == 2
    flat = train(
        "train_decision_tree", samples, context, class_field="kind", max_depth=1
    )
    assert m.load(context, flat)[1][-1].get_depth() == 1
    wide = train(
        "train_decision_tree", samples, context, class_field="kind", min_leaf=31
    )
    assert m.load(context, wide)[1][-1].get_depth() == 0
    assert known.recipe.settings == {"max_depth": 4, "min_leaf": 1, "balanced": False}


def test_balance_helps_the_rare_class(
    workspace: Workspace, context: RunContext
) -> None:
    """One value, 3 rows of the rare class and 9 of the common one."""
    table = table_of(workspace, x=[1] * 12, kind=["rare"] * 4 + ["common"] * 8)
    for tool in CLASSIFIERS:
        if "balanced" not in {p.name for p in tools[tool].params}:
            continue
        if tool == "train_support_vector_classifier":
            continue  # compared with scikit-learn above
        shares = []
        for balanced in (False, True):
            model = train(
                tool,
                table,
                context,
                class_field="kind",
                balanced=balanced,
                test_share=0,
                **({"trees": 200} if "forest" in tool or "extra" in tool else {}),
            )
            result = tools.predict_class_probabilities(table, model, context=context)
            shares.append(read(workspace, result, "p_rare")[0])
        assert shares == [pytest.approx(1 / 3, abs=0.03), pytest.approx(0.5, abs=0.03)]


def test_rounds_learning_rate_and_leaves(
    workspace: Workspace, context: RunContext
) -> None:
    """Without any correction the average is predicted; many rounds reach the values."""
    table = table_of(workspace, x=range(40), y=[float(i // 10) for i in range(40)])

    def spread(**settings: Any) -> float:
        model = train(
            "train_gradient_boosting_regression",
            table,
            context,
            target_field="y",
            **{"rounds": 1, "learning_rate": 1, "min_leaf": 1, **settings},
        )
        return float(
            np.ptp(read(workspace, predict(table, model, context), "prediction"))
        )

    assert spread() == pytest.approx(3)
    assert spread(learning_rate=0.1) == pytest.approx(0.3)
    assert spread(learning_rate=0.1, rounds=100) == pytest.approx(3, abs=1e-3)
    assert spread(max_leaves=2) == pytest.approx(2)
    assert spread(min_leaf=21) == 0


def test_tolerance_and_network_settings(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, x=range(30), y=[2.0 * i for i in range(30)])
    model = train(
        "train_support_vector_regression",
        table,
        context,
        target_field="y",
        kernel="straight",
        tolerance=10,
    )
    # All values are within the tolerance, so nothing has to be learned.
    assert np.ptp(read(workspace, predict(table, model, context), "prediction")) < 1e-6
    before = len(context.entries)
    train(
        "train_neural_network_regression",
        table,
        context,
        target_field="y",
        layers="3, 2",
        iterations=2,
    )
    assert "before it found a stable result" in "\n".join(
        e.message for e in context.entries[before:]
    )
    with pytest.raises(ToolError, match="layers"):
        train(
            "train_neural_network_regression",
            table,
            context,
            target_field="y",
            layers="many",
        )


def test_range_of_a_quantile_regression(
    workspace: Workspace, context: RunContext
) -> None:
    """The numbers 0 to 100 around a line; the range holds their middle."""
    x = np.tile([0.0, 1.0], 101)
    table = table_of(workspace, x=x, y=np.repeat(np.arange(101), 2) + 1000 * x)
    rows = table_of(workspace, "new", x=[0, 1])
    for share, low, high in ((0.8, 10, 90), (0.5, 25, 75)):
        model = train(
            "train_quantile_regression",
            table,
            context,
            target_field="y",
            share=share,
            test_share=0,
        )
        result = predict(rows, model, context)
        found = read(workspace, result, "low", "prediction", "high")
        np.testing.assert_allclose(
            found, [[low, 50, high], [1000 + low, 1050, 1000 + high]], atol=1.01
        )
    model = train(
        "train_quantile_regression", table, context, target_field="y", strength=1000
    )
    # A strong penalty leaves the field out.
    found = read(workspace, predict(rows, model, context), "prediction")
    assert found[0] == pytest.approx(found[1])


def test_uncertainty_of_a_gaussian_process(
    workspace: Workspace, context: RunContext
) -> None:
    x = np.linspace(0, 6, 25)
    table = table_of(workspace, x=x, y=np.sin(x))
    model = train(
        "train_gaussian_process", table, context, target_field="y", restarts=1
    )
    rows = table_of(workspace, "new", x=[3.1, 60.0], uncertainty=["old", "field"])
    result = predict(rows, model, context)
    near, far = read(workspace, result, "prediction", "uncertainty_2")
    assert near[0] == pytest.approx(np.sin(3.1), abs=0.01)
    assert near[1] < 0.05
    assert far[1] > 0.3
    assert read(workspace, result, "uncertainty") == ["old", "field"]


# --- fields and rows


def test_text_yes_no_and_codes(workspace: Workspace, context: RunContext) -> None:
    """The class follows from one field, whatever kind of field it is."""
    count = 24
    code = [[3, 7, 12][i % 3] for i in range(count)]
    columns: dict[str, dict[str, Any]] = {
        "text": {"field": ["đ", " x ", "'"][0:3]},
        "code": {"field": [3, 7, 12]},
        "float code": {"field": [7.5, 3.0, 12.25]},
    }
    truth = [["one", "two", "one"][i % 3] for i in range(count)]
    for name, item in columns.items():
        values = [item["field"][i % 3] for i in range(count)]
        table = table_of(workspace, v=values, y=truth)
        model = train(
            "train_logistic_regression",
            table,
            context,
            class_field="y",
            category_fields="" if name == "text" else "v",
            strength=0.01,
        )
        known = m.read(model)
        assert known.inputs[0].kind == "category"
        assert len(known.inputs[0].categories) == 3
        assert read(workspace, predict(table, model, context), "prediction") == truth
    table = table_of(workspace, v=code, y=truth)
    model = train(
        "train_logistic_regression", table, context, class_field="y", strength=0.01
    )
    # As an amount, the middle number cannot be told apart by a straight border.
    assert read(workspace, predict(table, model, context), "prediction") != truth

    wet = [i % 2 == 0 for i in range(count)]
    table = table_of(workspace, wet=wet, y=[1.0 if w else 2.5 for w in wet])
    model = train("train_decision_tree", table, context, class_field="y")
    assert m.read(model).inputs[0].kind == "boolean"
    result = predict(table, model, context)
    assert column_types(workspace, result)["prediction"] == "double precision"
    assert read(workspace, result, "prediction")[:2] == [1.0, 2.5]
    model = train("train_decision_tree", table, context, class_field="wet")
    assert read(workspace, predict(table, model, context), "prediction") == wet


def test_dates_only_if_named(workspace: Workspace, context: RunContext) -> None:
    table = workspace.create_table(
        sql.SQL(
            "SELECT '2026-01-01'::date + i AS day, 'infinity'::timestamp AS never,"
            " i AS n, CASE WHEN i < 15 THEN 'early' ELSE 'late' END AS y"
            " FROM generate_series(0, 29) AS s(i)"
        )
    )
    model = train("train_decision_tree", table, context, class_field="y")
    assert m.read(model).names == ["n"]
    model = train("train_decision_tree", table, context, class_field="y", fields="day")
    known = m.read(model)
    assert known.inputs[0].kind == "date"
    # Days since 1970-01-01.
    assert known.x[0, 0] == 20454
    found = read(workspace, predict(table, model, context), "prediction")
    assert found == ["early"] * 15 + ["late"] * 15
    with pytest.raises(ToolError, match="nothing to learn"):
        train("train_decision_tree", table, context, class_field="y", fields="never")


def test_which_fields_are_used(workspace: Workspace, context: RunContext) -> None:
    """Neither ids nor the answer, nor texts that are different in every row."""
    count = 120
    table = table_of(
        workspace,
        **{
            "id": range(count),
            "STATION_ID": range(count),
            "Same": ["x"] * count,
            "note": [f"text {i}" for i in range(count)],
            'odd "%s", {0}': [i % 2 for i in range(count)],
            "answer": [["a", "b"][i % 2] for i in range(count)],
        },
    )
    model = train("train_decision_tree", table, context, class_field="answer")
    assert m.read(model).names == ['odd "%s", {0}']
    assert "not used: id, STATION_ID, Same, note" in messages(context)
    result = predict(table, model, context)
    assert read(workspace, result, "prediction") == read(workspace, table, "answer")
    for fields, match in (
        ("answer", "should find out"),
        ("fid", 'no field "fid"'),
        ("geom", 'no field "geom"'),
        ("nothing", 'no field "nothing"'),
        ("note", "more than 100 different"),
        ("id, STATION_ID", None),
    ):
        if match is None:
            train(
                "train_decision_tree",
                table,
                context,
                class_field="answer",
                fields=fields,
            )
            continue
        with pytest.raises(ToolError, match=match):
            train(
                "train_decision_tree",
                table,
                context,
                class_field="answer",
                fields=fields,
            )
    with pytest.raises(ToolError, match="not one of the fields"):
        train(
            "train_decision_tree",
            table,
            context,
            class_field="answer",
            fields="id",
            category_fields="Same",
        )
    empty = table_of(workspace, answer=["a", "b"], note_id=[1, 2])
    with pytest.raises(ToolError, match="no field to learn from"):
        train("train_decision_tree", empty, context, class_field="answer")


def test_selected_rows_only(workspace: Workspace, context: RunContext) -> None:
    table = table_of(
        workspace, x=list(range(20)), y=["a"] * 5 + ["b"] * 5 + ["wrong"] * 10
    )
    chosen = dataclasses.replace(table, fids=tuple(range(1, 11)))
    model = train("train_decision_tree", chosen, context, class_field="y")
    known = m.read(model)
    assert known.classes == ("a", "b")
    assert known.x[:, 0].tolist() == list(range(10))
    result = predict(dataclasses.replace(table, fids=(1, 10)), model, context)
    assert read(workspace, result, "x", "prediction") == [(0, "a"), (9, "b")]


@pytest.mark.parametrize("missing", ["leave out", "fill in"])
def test_empty_fields(missing: str, workspace: Workspace, context: RunContext) -> None:
    """The median of x is 2, and the most common category k."""
    nan, inf = float("nan"), float("inf")
    table = table_of(
        workspace,
        x=[1.0, 1, 2, 2, 9, 9, None, nan, inf, 5],
        c=["k", "k", "k", "k", "z", "z", "k", "k", None, " "],
        y=["low"] * 4 + ["high"] * 2 + ["low"] * 3 + [None],
    )
    model = train(
        "train_decision_tree", table, context, class_field="y", missing=missing
    )
    known = m.read(model)
    assert known.rows == (6 if missing == "leave out" else 8)
    assert "rows are left out" in messages(context)
    rows = table_of(
        workspace,
        "new",
        x=[1.0, 9, None, 1, None],
        c=["k", "never seen", "k", None, None],
    )
    found = read(workspace, predict(rows, model, context), "prediction")
    if missing == "leave out":
        assert found == ["low", None, None, None, None]
        assert "4 rows have empty fields" in messages(context)
    else:
        assert found == ["low", "high", "low", "low", None]
    assert "not seen in training: never seen" in messages(context)


def test_too_many_samples(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Some are chosen at random, but the rare class stays."""
    monkeypatch.setitem(
        m.KINDS,
        "naive_bayes_classifier",
        dataclasses.replace(m.KINDS["naive_bayes_classifier"], max_rows=100),
    )
    table = table_of(
        workspace, x=range(1000), y=["often"] * 900 + ["some"] * 95 + ["rare"] * 5
    )
    model = train("train_naive_bayes_classifier", table, context, class_field="y")
    known = m.read(model)
    # 70 of 1,000, but at least 10 of each class if there are so many.
    assert dict(zip(known.classes, np.bincount(known.y).tolist(), strict=True)) == {
        "often": 63,
        "some": 10,
        "rare": 5,
    }
    assert known.rows == 1000
    assert "78 of 1,000 samples are used" in messages(context)
    other = train(
        "train_naive_bayes_classifier", table, context, class_field="y", seed=2
    )
    assert m.read(other).x.tolist() != known.x.tolist()


# --- wrong use


@pytest.mark.parametrize("tool", CLASSIFIERS)
def test_one_class(tool: str, workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, x=[1, 2, None], y=["a", "a", "b"], z=["a", "a", None])
    with pytest.raises(ToolError, match='only the class "a"'):
        train(tool, table, context, class_field="z", fields="x")
    with pytest.raises(ToolError, match="Only rows of one class"):
        train(tool, table, context, class_field="y", fields="x")


@pytest.mark.parametrize("tool", [*CLASSIFIERS, *REGRESSIONS])
def test_few_and_constant_samples(
    tool: str, workspace: Workspace, context: RunContext
) -> None:
    """Two rows, or a field that is always the same, give a result or a message."""
    name = "class_field" if tool in CLASSIFIERS else "target_field"
    two = table_of(workspace, x=[1, 2], y=[1, 2])
    more = {"neighbours": 1} if "neighbour_c" in tool else {}
    model = train(tool, two, context, **{name: "y"}, **more)
    assert all(
        v in (1, 2) or 1 <= v <= 2
        for v in read(workspace, predict(two, model, context), "prediction")
    )
    flat = table_of(workspace, x=[3] * 12, y=[1, 2] * 6)
    model = train(tool, flat, context, **{name: "y"}, **more)
    found = read(workspace, predict(flat, model, context), "prediction")
    assert len(set(found)) == 1
    assert 0.9 <= found[0] <= 2.1


def test_wrong_tables(workspace: Workspace, context: RunContext) -> None:
    many = table_of(workspace, x=range(101), y=range(101), t=["a"] * 101)
    with pytest.raises(ToolError, match=r"no classes.*train a regression"):
        train("train_decision_tree", many, context, class_field="y")
    with pytest.raises(ToolError, match="does not hold numbers"):
        train("train_ridge_or_lasso_regression", many, context, target_field="t")
    empty = table_of(workspace, x=[1.0], y=[None])
    with pytest.raises(ToolError, match="is empty in all rows"):
        train("train_decision_tree", empty, context, class_field="y")
    none = dataclasses.replace(many, fids=())
    for tool, name in (
        ("train_decision_tree", "class_field"),
        ("train_ridge_or_lasso_regression", "target_field"),
    ):
        with pytest.raises(ToolError, match=r"nothing to learn|no field"):
            train(tool, none, context, **{name: "x"}, fields="y")
    with pytest.raises(ToolError, match='no field "z"'):
        train("train_decision_tree", many, context, class_field="z")


def test_few_samples_of_a_class_cannot_be_tested(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, x=[1, 2, 3], y=["a", "b", "c"])
    model = train("train_decision_tree", table, context, class_field="y")
    assert m.read(model).quality == {}
    assert "too few samples to test" in messages(context)


def test_other_tables_for_predictions(
    samples: Table, workspace: Workspace, context: RunContext
) -> None:
    model = train("train_decision_tree", samples, context, class_field="kind")
    wrong = table_of(workspace, "other", b=[1], c=[2])
    with pytest.raises(ToolError, match='other does not have the field "a"'):
        predict(wrong, model, context)
    text = table_of(workspace, "other", a=["x"], b=[2.0])
    with pytest.raises(ToolError, match=r'"a" holds text.*trained with numbers'):
        predict(text, model, context)
    for name in ("a", "", "fid"):
        with pytest.raises(ToolError, match=r"exists|empty|reserved"):
            predict(samples, model, context, new_field=name)
    none = predict(dataclasses.replace(samples, fids=()), model, context)
    assert read(workspace, none, "prediction") == []
    with pytest.raises(ToolError, match="not a model file"):
        predict(samples, File(samples_path(workspace), "x.mvmodel"), context)


def samples_path(ws: Workspace) -> Any:
    path = ws.new_file(".mvmodel")
    path.write_bytes(b"\x80\x04K\x01.")
    return path


def test_layers_keep_their_shapes(workspace: Workspace, context: RunContext) -> None:
    """Features without a geometry get a prediction too."""
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT v AS value, 'f' || v AS name, ST_GeomFromText(w, 3765) AS geom"
            " FROM (VALUES (1, 'POINT(1 1)'), (2, NULL),"
            " (3, 'POLYGON((0 0, 1 0, 1 1, 0 0))')) AS s(v, w)"
        ),
        srid=3765,
        keep_empty=True,
    )
    table = table_of(workspace, value=[1, 2, 3, 4], y=[2, 4, 6, 8])
    model = train(
        "train_ridge_or_lasso_regression",
        table,
        context,
        target_field="y",
        strength=1e-6,
        test_share=0,
    )
    result = predict(layer, model, context)
    assert isinstance(result, Vector)
    assert (result.srid, result.geom_type) == (3765, "Geometry")
    found = read(workspace, result, "name", "prediction")
    assert [row[0] for row in found] == ["f1", "f2", "f3"]
    assert [row[1] for row in found] == pytest.approx([2, 4, 6], abs=1e-5)


def test_many_rows_in_portions(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mapviewer.library import _samples

    table = table_of(workspace, x=[i * 7 % 50 for i in range(100)], y=[0.0] * 100)
    double = table_of(workspace, x=[0, 50], y=[0, 100])
    model = train(
        "train_ridge_or_lasso_regression",
        double,
        context,
        target_field="y",
        strength=1e-6,
        test_share=0,
    )
    monkeypatch.setattr(_samples, "BATCH", 7)
    found = read(workspace, predict(table, model, context), "prediction")
    assert found == pytest.approx([2 * (i * 7 % 50) for i in range(100)], abs=1e-4)


def test_probabilities(
    samples: Table, workspace: Workspace, context: RunContext
) -> None:
    model = train(
        "train_random_forest_classifier", samples, context, class_field="kind"
    )
    rows = table_of(workspace, "new", a=[0.1, 2.5, None], b=[0.1, 0.1, 1.0])
    result = tools.predict_class_probabilities(
        rows, model, prefix="šansa ", context=context
    )
    names = [f"šansa {n}" for n in ("grad", "Čista voda", "šuma 'A'")]
    found = read(workspace, result, *names)
    assert found[0][1] > 0.95
    assert sum(found[0]) == pytest.approx(1)
    assert sum(found[1]) == pytest.approx(1)
    assert found[2] == (None, None, None)
    with pytest.raises(ToolError, match="field name"):
        tools.predict_class_probabilities(rows, model, prefix=" ", context=context)
    regression = train(
        "train_ridge_or_lasso_regression", samples, context, target_field="a"
    )
    with pytest.raises(ToolError, match="needs a classifier"):
        tools.predict_class_probabilities(rows, regression, prefix="p", context=context)


# --- texts and votes


@pytest.mark.parametrize("parts", ["words", "letters"])
def test_texts(parts: str, workspace: Workspace, context: RunContext) -> None:
    names = {
        "škola": ["OŠ Lučko", "OŠ Većeslava", "Srednja OŠ Split", "Gradska OŠ Zadar"],
        "crkva": ["Crkva sv. Ane", "Crkva sv. Vida", "Mala crkva", "crkva Gospe"],
    }
    table = table_of(
        workspace,
        name=[n for values in names.values() for n in values],
        kind=[k for k, values in names.items() for _ in values],
    )
    model = train(
        "train_text_classifier",
        table,
        context,
        class_field="kind",
        text_field="name",
        parts=parts,
        strength=0.1,
        balanced=True,
    )
    rows = table_of(
        workspace, "new", name=["OŠ Vrbani", "CRKVA sv. Marka", None, "", "crkvica"]
    )
    found = read(workspace, predict(rows, model, context), "prediction")
    assert found[:4] == ["škola", "crkva", None, None]
    if parts == "letters":
        assert found[4] == "crkva"
    for field, match in (("kind", "different fields"), ("x", "no field")):
        with pytest.raises(ToolError, match=match):
            train(
                "train_text_classifier",
                table,
                context,
                class_field="kind",
                text_field=field,
            )
    signs = table_of(workspace, name=["!!", "??", "..", "--"], kind=["a", "b"] * 2)
    with pytest.raises(ToolError, match="no words to learn from"):
        train(
            "train_text_classifier",
            signs,
            context,
            class_field="kind",
            text_field="name",
        )
    numbers = table_of(workspace, name=[1, 2], kind=["a", "b"])
    with pytest.raises(ToolError, match="does not hold text"):
        train(
            "train_text_classifier",
            numbers,
            context,
            class_field="kind",
            text_field="name",
        )


def test_votes(workspace: Workspace, context: RunContext) -> None:
    table, x, y = _noisy(workspace)
    settings = {"class_field": "y"}
    models = [
        train("train_logistic_regression", table, context, **settings),
        train("train_naive_bayes_classifier", table, context, **settings),
        train("train_nearest_neighbour_classifier", table, context, **settings),
    ]
    scaled = StandardScaler().fit_transform(x)
    singles = [
        LogisticRegression(max_iter=1000).fit(scaled, y).predict_proba(scaled),
        GaussianNB().fit(x, y).predict_proba(x),
        KNeighborsClassifier(5).fit(scaled, y).predict_proba(scaled),
    ]
    combined = tools.combine_classifiers(models, context=context)
    result = tools.predict_class_probabilities(table, combined, context=context)
    np.testing.assert_allclose(
        read(workspace, result, "p_0", "p_1", "p_2"), np.mean(singles, axis=0)
    )
    combined = tools.combine_classifiers(models, vote="classes", context=context)
    votes = np.array([p.argmax(axis=1) for p in singles])
    wanted = [int(np.bincount(v, minlength=3).argmax()) for v in votes.T]
    assert read(workspace, predict(table, combined, context), "prediction") == wanted
    assert m.read(combined).quality["Test samples"] == 20


def test_models_that_cannot_vote_together(
    samples: Table, workspace: Workspace, context: RunContext
) -> None:
    def make(tool: str = "train_decision_tree", **settings: Any) -> File:
        return train(tool, samples, context, **{"class_field": "kind", **settings})

    first = make()
    other = table_of(workspace, a=[1, 2] * 5, b=[1, 2] * 5, kind=["x", "y"] * 5)
    vector = make("train_support_vector_classifier")
    numbers = train(
        "train_ridge_or_lasso_regression", samples, context, target_field="a"
    )
    vote = tools.combine_classifiers([first, make()], context=context)
    for models, match in (
        ([first], "Choose 2 to 10"),
        ([first] * 11, "Choose 2 to 10"),
        ([first, make(fields="a")], "same fields"),
        ([first, make(missing="fill in")], "missing values"),
        (
            [first, train("train_decision_tree", other, context, class_field="kind")],
            "same classes",
        ),
        ([first, vector], "no probabilities"),
        ([first, vote], "cannot be combined"),
        ([first, numbers], "needs a classifier"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.combine_classifiers(models, context=context)
    assert tools.combine_classifiers([first, vector], vote="classes", context=context)
    few = train(
        "train_decision_tree",
        dataclasses.replace(samples, fids=tuple(range(1, 61, 2))),
        context,
        class_field="kind",
    )
    tools.combine_classifiers([first, few], context=context)
    assert "trained on other samples" in messages(context)


def test_votes_with_many_samples(
    samples: Table, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kind of model that can handle the fewest samples decides."""
    first = train("train_decision_tree", samples, context, class_field="kind")
    monkeypatch.setitem(
        m.KINDS,
        "logistic_regression",
        dataclasses.replace(m.KINDS["logistic_regression"], max_rows=30),
    )
    second = train("train_logistic_regression", samples, context, class_field="kind")
    known = m.read(tools.combine_classifiers([first, second], context=context))
    assert 24 <= len(known.y) <= 30
    assert np.bincount(known.y).min() >= 8
    assert "of the samples are used, chosen at random" in messages(context)
