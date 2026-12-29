"""Integration: tools that measure and explain models."""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Any

import numpy as np
import pytest
from learning_data import column_types, messages, read, table_of, train
from mapviewer import File, RunContext, Table, ToolError, Vector, library, tools
from mapviewer.library import _models as m
from mapviewer.library import model_evaluation as e
from mapviewer.library import model_files
from mapviewer.library._raster import store_table
from mapviewer.postgis import Workspace
from psycopg import sql
from sklearn.metrics import roc_auc_score

pytestmark = pytest.mark.integration
library.load()


@pytest.fixture
def steps(workspace: Workspace, context: RunContext) -> File:
    """A tree that says a below 10, b below 20 and c above."""
    table = table_of(workspace, x=range(30), y=["a"] * 10 + ["b"] * 10 + ["c"] * 10)
    return train("train_decision_tree", table, context, class_field="y", test_share=0)


@pytest.fixture
def answers(workspace: Workspace) -> Table:
    """Predicted a a a b b c c c; one row has no x and one no answer."""
    return table_of(
        workspace,
        "answers",
        x=[1.5, 2.5, 3.5, 12.5, 13.5, 22.5, 23.5, 24.5, None, 5.5],
        y=["a", "a", "b", "b", "b", "c", "a", "new", "a", None],
    )


def line(context: RunContext) -> str:
    return messages(context).splitlines()[-1]


def test_evaluate_classifier(steps: File, answers: Table, context: RunContext) -> None:
    """By hand: a 2 of 3, b 2 of 3, c 1 of 1, and a class that the model never saw."""
    report = tools.evaluate_classifier(answers, steps, context=context)
    assert (report.values["Rows"], report.values["Right"]) == (8, 5)
    assert report.values["Accuracy"] == 0.625
    third = pytest.approx(2 / 3, abs=1e-6)
    f1 = pytest.approx(2 * 1 * (2 / 3) / (1 + 2 / 3), abs=1e-6)
    assert report.tables[0].rows == [
        ["a", third, third, third, 3, 3],
        ["b", 1, third, f1, 3, 2],
        ["c", pytest.approx(1 / 3, abs=1e-6), 1, 0.5, 1, 3],
        ["new", None, 0, 0, 1, 0],
    ]
    assert report.values["Balanced accuracy"] == pytest.approx(
        (2 / 3 + 2 / 3 + 1 + 0) / 4, abs=1e-6
    )
    chance = (3 * 3 + 3 * 2 + 1 * 3) / 64
    assert report.values["Kappa"] == pytest.approx(
        (0.625 - chance) / (1 - chance), abs=1e-6
    )
    assert "does not know the classes new" in messages(context)
    assert "1 rows have no answer" in messages(context)


def test_confusion_matrix(steps: File, answers: Table, context: RunContext) -> None:
    def rows(values: str) -> list[list[Any]]:
        report = tools.confusion_matrix(answers, steps, values=values, context=context)
        assert report.values == {"Accuracy": 0.625, "Rows": 8}
        assert report.tables[0].columns == ["true class", "a", "b", "c", "new"]
        assert report.tables[1].rows == [
            ["a", "c", 1],
            ["b", "a", 1],
            ["new", "c", 1],
        ]
        return report.tables[0].rows

    third = pytest.approx(1 / 3, abs=1e-6)
    two = pytest.approx(2 / 3, abs=1e-6)
    assert rows("rows") == [
        ["a", 2, 0, 1, 0],
        ["b", 1, 2, 0, 0],
        ["c", 0, 0, 1, 0],
        ["new", 0, 0, 1, 0],
    ]
    assert rows("share of the true class") == [
        ["a", two, 0, third, 0],
        ["b", third, two, 0, 0],
        ["c", 0, 0, 1, 0],
        ["new", 0, 0, 1, 0],
    ]
    assert rows("share of the prediction") == [
        ["a", two, 0, third, None],
        ["b", third, 1, 0, None],
        ["c", 0, 0, third, None],
        ["new", 0, 0, third, None],
    ]


def test_answers_in_another_field(
    steps: File, workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, x=[1, 12], truth=["a", "a"], y=[None, None])
    report = tools.evaluate_classifier(
        table, steps, answer_field="truth", context=context
    )
    assert report.values["Accuracy"] == 0.5
    for field, match in (
        (None, "No row has a value"),
        ("x", "learns from"),
        ("z", 'the field "z"'),
    ):
        with pytest.raises(ToolError, match=match):
            tools.evaluate_classifier(table, steps, answer_field=field, context=context)
    with pytest.raises(ToolError, match="No row has a value"):
        tools.confusion_matrix(
            dataclasses.replace(table, fids=()),
            steps,
            answer_field="truth",
            context=context,
        )


def test_rows_of_the_training_are_noticed(
    steps: File, workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, x=[5, 5.5, 25], y=["a", "a", "b"])
    tools.evaluate_classifier(table, steps, context=context)
    assert "1 of 3 rows are the same as samples of the training" in messages(context)


@pytest.fixture
def double(workspace: Workspace, context: RunContext) -> File:
    """A model that doubles x."""
    table = table_of(workspace, x=[0, 1, 2, 3], y=[0.0, 2, 4, 6])
    return train(
        "train_ridge_or_lasso_regression",
        table,
        context,
        target_field="y",
        strength=1e-6,
        test_share=0,
    )


def test_evaluate_regression(
    double: File, workspace: Workspace, context: RunContext
) -> None:
    """Predicted 2 4 6; the errors are 1, -1 and 3."""
    table = table_of(workspace, x=[1, 2, 3, None], y=[1.0, 5, 3, 9])
    report = tools.evaluate_regression(table, double, context=context)
    assert report.values["Rows"] == 3
    assert report.values["Root mean square error"] == pytest.approx(
        math.sqrt(11 / 3), abs=1e-4
    )
    assert report.values["Mean absolute error"] == pytest.approx(5 / 3, abs=1e-4)
    assert report.values["Mean error"] == pytest.approx(1, abs=1e-4)
    assert report.values["Largest error"] == pytest.approx(3, abs=1e-4)
    assert report.values["R squared"] == pytest.approx(1 - 11 / 8, abs=1e-4)
    [chart] = report.charts
    assert sorted(chart.x) == [1, 3, 5]
    with pytest.raises(ToolError, match="needs a classifier"):
        tools.evaluate_classifier(table, double, context=context)


def test_wrong_kinds_of_models(
    steps: File, answers: Table, context: RunContext
) -> None:
    with pytest.raises(ToolError, match="needs a regression model"):
        tools.evaluate_regression(answers, steps, context=context)


def test_map_of_errors(
    steps: File, double: File, workspace: Workspace, context: RunContext
) -> None:
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT x, y, n, 'old' AS error, ST_MakePoint(x, 0) AS geom FROM"
            " (VALUES (1.5, 'a', 5.0), (12.5, 'c', 20), (22.5, NULL, NULL),"
            " (NULL, 'a', 1)) AS s(x, y, n)"
        ),
        srid=3765,
        keep_empty=True,
    )
    result = tools.map_of_prediction_errors(layer, steps, context=context)
    assert isinstance(result, Vector)
    assert read(workspace, result, "predicted", "correct") == [
        ("a", True),
        ("b", False),
        ("c", None),
        (None, None),
    ]
    result = tools.map_of_prediction_errors(
        layer, double, answer_field="n", context=context
    )
    found = read(workspace, result, "predicted", "error_2", "error")
    assert found[0] == (pytest.approx(3, abs=1e-4), pytest.approx(-2, abs=1e-4), "old")
    assert found[1][1] == pytest.approx(5, abs=1e-4)
    assert found[2][0] == pytest.approx(45, abs=1e-3)
    assert found[2][1] is None
    assert found[3][:2] == (None, None)


# --- thresholds


def test_curve_by_hand() -> None:
    truth = np.array([True, True, False, True, False])
    scores = np.array([0.9, 0.8, 0.8, 0.4, 0.1])
    false, found, limits = e.curve(truth, scores)
    np.testing.assert_allclose(found, [0, 1 / 3, 2 / 3, 1, 1])
    np.testing.assert_allclose(false, [0, 0, 1 / 2, 1 / 2, 1])
    assert limits.tolist() == [1, 0.9, 0.8, 0.4, 0.1]
    # 6 pairs: 4 right, 1 equal, 1 wrong.
    assert e.area_below(false, found) == pytest.approx(4.5 / 6)


def test_roc_curve(workspace: Workspace, context: RunContext) -> None:
    random = np.random.default_rng(3)
    x = random.normal(size=80)
    truth = (x + random.normal(size=80) > 0).tolist()
    table = table_of(workspace, x=x, y=truth, z=np.digitize(x, [-0.7, 0.7]))
    model = train(
        "train_logistic_regression", table, context, class_field="y", fields="x"
    )
    report = tools.roc_curve(table, model, context=context)
    # The probability grows with x, so x itself gives the same curve.
    area = pytest.approx(roc_auc_score(truth, x), abs=1e-6)
    assert report.values["Area under the curve"] == area
    assert list(report.charts[0].series) == ["true"]
    curve = report.charts[0].series["true"]
    assert (curve[-1], len(curve)) == (1, 51)
    assert np.diff(curve).min() >= 0
    best = report.values["Best threshold"]
    lines = report.tables[1].rows
    assert len(lines) == 50
    gains = [found - false for _, found, false in lines]
    assert 0 < best < 1
    shares = m.probabilities(*m.load(context, model), x[:, None])[:, 1]
    gain = np.mean(shares[truth] >= best - 1e-6) - np.mean(
        shares[~np.array(truth)] >= best - 1e-6
    )
    assert gain >= max(gains) - 1e-9
    other = tools.roc_curve(table, model, positive_class="false", context=context)
    assert other.values["Area under the curve"] == area

    many = train(
        "train_logistic_regression", table, context, class_field="z", fields="x"
    )
    report = tools.roc_curve(table, many, context=context)
    assert list(report.charts[0].series) == ["0", "1", "2"]
    assert "Best threshold" not in report.values
    few = dataclasses.replace(table, fids=tuple(i + 1 for i in range(80) if x[i] < 0.7))
    report = tools.roc_curve(few, many, context=context)
    assert list(report.charts[0].series) == ["0", "1"]
    assert "so it has no curve" in messages(context)
    with pytest.raises(ToolError, match='does not know the class "x"'):
        tools.roc_curve(table, model, positive_class="x", context=context)
    with pytest.raises(ToolError, match="and other rows are needed"):
        tools.roc_curve(few, many, positive_class="2", context=context)
    vectors = train(
        "train_support_vector_classifier", table, context, class_field="y", fields="x"
    )
    with pytest.raises(ToolError, match="no probabilities"):
        tools.roc_curve(table, vectors, context=context)


# --- training more than once


def test_cross_validation(
    steps: File, double: File, workspace: Workspace, context: RunContext
) -> None:
    report = tools.cross_validation(None, steps, parts=5, seed=1, context=context)
    assert "Using the 30 samples in the model" in messages(context)
    values = report.values
    assert (values["Samples"], values["Parts"]) == (30, 5)
    # Only samples next to a limit can be wrong.
    assert values["Accuracy"] >= 0.86
    parts = report.tables[1].rows
    assert [row[1] for row in parts] == [6] * 5
    accuracy = [row[2] for row in parts]
    assert values["Accuracy"] == pytest.approx(np.mean(accuracy), abs=1e-6)
    assert report.tables[0].rows[0][2] == pytest.approx(
        np.std(accuracy, ddof=1), abs=1e-6
    )
    again = tools.cross_validation(None, steps, parts=5, seed=1, context=context)
    assert again == report

    table = table_of(workspace, x=[1, 2, 3, 4, 5, None], y=[3.0, 6, 9, 12, 15, 1])
    report = tools.cross_validation(table, double, parts=5, seed=1, context=context)
    assert report.values["Mean absolute error"] == pytest.approx(0, abs=1e-4)
    assert report.values["R squared"] is None  # a single value has no variation
    assert report.tables[0].rows[-1][3] == pytest.approx(1)
    with pytest.raises(ToolError, match="5 samples are too few for 6"):
        tools.cross_validation(table, double, parts=6, context=context)
    with pytest.raises(ToolError, match='class "a" has only 10 samples'):
        tools.cross_validation(None, steps, parts=11, context=context)


def test_categories_come_from_the_table(
    workspace: Workspace, context: RunContext
) -> None:
    """A model for some categories can be tested with a table that has others."""
    first = table_of(workspace, c=["p", "q"] * 5, y=["1", "2"] * 5)
    model = train("train_decision_tree", first, context, class_field="y")
    other = table_of(workspace, c=["r", "s", "t"] * 6, y=["m", "n", "m"] * 6)
    report = tools.cross_validation(other, model, parts=3, seed=1, context=context)
    assert report.values["Accuracy"] == 1


def layer_of(ws: Workspace, **columns: Any) -> Vector:
    """A point layer from the columns ``px`` and ``py`` and others."""
    table = table_of(ws, **columns)
    return ws.create_vector(
        sql.SQL("SELECT t.*, ST_MakePoint(px, py) AS geom FROM {} AS t").format(
            ws.relation(table)
        ),
        srid=3765,
        name="places",
        keep_empty=True,
    )


def test_spatial_cross_validation(workspace: Workspace, context: RunContext) -> None:
    """In each square everything is the same, and squares have nothing in common."""
    random = np.random.default_rng(2)
    value = random.normal(size=16)
    kind = random.permutation([0, 1] * 8)
    square = np.repeat(np.arange(16), 5)
    layer = layer_of(
        workspace,
        px=500_050.0 + 100 * (square % 4) + np.tile(range(5), 16),
        py=5_000_050.0 + 100 * (square // 4),
        v=value[square],
        kind=kind[square],
    )
    model = train(
        "train_nearest_neighbour_classifier",
        layer,
        context,
        class_field="kind",
        fields="v",
        neighbours=1,
    )
    plain = tools.cross_validation(layer, model, parts=4, seed=1, context=context)
    assert plain.values["Accuracy"] == 1
    report = tools.spatial_cross_validation(
        layer, model, size=100, parts=4, seed=1, context=context
    )
    assert "16 squares with samples" in messages(context)
    assert report.values["Accuracy"] < 0.9
    assert [row[1] for row in report.tables[1].rows] == [20] * 4
    # Tiny squares hold one sample each, so nothing is kept together.
    report = tools.spatial_cross_validation(
        layer, model, size=0.5, parts=4, seed=1, context=context
    )
    assert report.values["Accuracy"] == 1
    with pytest.raises(ToolError, match="only 1 areas"):
        tools.spatial_cross_validation(layer, model, size=1e7, context=context)
    with pytest.raises(ToolError, match="no features with a geometry"):
        tools.spatial_cross_validation(
            layer_of(
                workspace,
                px=[None] * 4,
                py=[1.0] * 4,
                v=[1.0, 2, 3, 4],
                kind=[0, 1, 0, 1],
            ),
            model,
            context=context,
        )
    gaps = layer_of(
        workspace,
        px=[*np.arange(12) * 100.0, None, None],
        py=[1.0] * 14,
        v=[0.0, 1.0] * 7,
        kind=[0, 1] * 7,
    )
    report = tools.spatial_cross_validation(
        gaps, model, size=50, parts=3, seed=1, context=context
    )
    assert report.values["Samples"] == 12
    assert "2 samples without a geometry" in messages(context)


def test_learning_curve(steps: File, workspace: Workspace, context: RunContext) -> None:
    """Nearest neighbour is perfect with samples it has seen, and learns the others."""
    random = np.random.default_rng(2)
    x = random.normal(size=(100, 2))
    table = table_of(workspace, a=x[:, 0], b=x[:, 1], y=(x.sum(axis=1) > 0).tolist())
    model = train(
        "train_nearest_neighbour_classifier",
        table,
        context,
        class_field="y",
        neighbours=1,
    )
    report = tools.learning_curve(
        table, model, steps=4, parts=4, seed=1, context=context
    )
    lines = report.tables[0].rows
    # 25, 50, 75 and 100 % of the 75 samples that are left without a part.
    assert [line[0] for line in lines] == [19, 38, 57, 75]
    assert [line[1] for line in lines] == [1] * 4
    assert lines[-1][2] > 0.85
    assert report.charts[0].series["new samples"] == [line[2] for line in lines]
    report = tools.learning_curve(None, steps, steps=2, parts=2, context=context)
    assert len(report.tables[0].rows) == 2
    numbers = train("train_ridge_or_lasso_regression", table, context, target_field="a")
    report = tools.learning_curve(None, numbers, parts=3, context=context)
    assert report.values["Score"] == "Root mean square error"


def test_learning_curve_with_too_few_samples(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, x=range(12), y=["a", "b"] * 6)
    model = train(
        "train_nearest_neighbour_classifier",
        table,
        context,
        class_field="y",
        neighbours=5,
    )
    report = tools.learning_curve(
        None, model, steps=4, parts=3, seed=1, context=context
    )
    assert [line[0] for line in report.tables[0].rows] == [6, 8]
    assert "samples are too few" in messages(context)


def test_tuning(workspace: Workspace, context: RunContext) -> None:
    """A tree with one question cannot learn an exclusive or, and deeper ones can."""
    random = np.random.default_rng(5)
    x = random.uniform(-1, 1, (120, 2))
    table = table_of(
        workspace, a=x[:, 0], b=x[:, 1], y=(x[:, 0] * x[:, 1] > 0).tolist()
    )
    model = train("train_decision_tree", table, context, class_field="y", max_depth=1)
    result = tools.tune_model_settings(
        table, model, tries=20, parts=4, seed=1, context=context
    )
    better = m.read(result["result"])
    assert better.recipe.settings["max_depth"] > 1
    report = result["trials"]
    scores = [row[0] for row in report.tables[0].rows]
    assert len(scores) == 21
    assert scores == sorted(scores, reverse=True)
    assert better.quality == {
        "F1 score in cross-validation": pytest.approx(scores[0], abs=1e-6)
    }
    old = tools.cross_validation(table, model, parts=4, seed=1, context=context)
    new = tools.cross_validation(
        table, result["result"], parts=4, seed=1, context=context
    )
    assert old.values["F1 score"] in scores
    assert new.values["F1 score"] == scores[0] > old.values["F1 score"]


def test_tuning_tries_each_choice_once() -> None:
    recipe = m.recipe("naive_bayes_classifier", {"equal_classes": False}, 0)
    assert len(e.trials(recipe, 50, 1)) == 2
    recipe = m.recipe("linear_regression", {"method": "ridge", "strength": 3}, 0)
    found = e.trials(recipe, 100, 1)
    assert found[0] == recipe
    assert len(found) == 19
    assert e.trials(recipe, 4, 1) == e.trials(recipe, 4, 1)
    assert len(e.trials(recipe, 4, 1)) == 5


@pytest.mark.parametrize("kind", e.CANDIDATES)
def test_all_candidates_are_allowed(kind: str) -> None:
    space = e.CANDIDATES[kind]
    settings = {p.name: p.default for p in m.KINDS[kind].params}
    assert space.keys() <= settings.keys()
    for name, values in space.items():
        for value in values:
            m.recipe(kind, {**settings, name: value}, 0)


def test_nothing_to_tune(workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, x=range(10), y=range(10), c=["a", "b"] * 5)
    model = train(
        "train_gaussian_process", table, context, target_field="y", fields="x"
    )
    with pytest.raises(ToolError, match="no settings to try for a Gaussian"):
        tools.tune_model_settings(None, model, context=context)
    members = [
        train(tool, table, context, class_field="c")
        for tool in ("train_support_vector_classifier", "train_decision_tree")
    ]
    vote = tools.combine_classifiers(members, vote="classes", context=context)
    with pytest.raises(ToolError, match="only vote with classes"):
        tools.tune_model_settings(None, vote, context=context)


def test_compare_models(workspace: Workspace, context: RunContext) -> None:
    """The model with the right field is best, and only common rows are used."""
    random = np.random.default_rng(1)
    good, bad = random.normal(size=(2, 60))
    table = table_of(
        workspace,
        good=good,
        bad=[None, *bad[1:]],
        y=np.where(good > 0, "yes", "no"),
    )
    models = [
        train("train_logistic_regression", table, context, class_field="y", fields=f)
        for f in ("bad", "good")
    ]
    names = ["with bad", "with good"]
    models = [
        dataclasses.replace(model, name=name)
        for model, name in zip(models, names, strict=True)
    ]
    report = tools.compare_models(table, models, seed=1, context=context)
    assert report.values == {"Best model": "with good", "Samples": 59}
    assert [row[0] for row in report.tables[0].rows] == names[::-1]
    same = dataclasses.replace(table, fids=tuple(range(2, 61)))
    alone = tools.cross_validation(same, models[1], seed=1, context=context)
    assert report.tables[0].rows[0][1] == alone.values["Accuracy"]
    with pytest.raises(ToolError, match="Choose 2 to 20"):
        tools.compare_models(table, models[:1], context=context)
    other = train(
        "train_ridge_or_lasso_regression", table, context, target_field="good"
    )
    with pytest.raises(ToolError, match="does not predict the same field"):
        tools.compare_models(table, [*models, other], context=context)


def test_compare_models_without_common_rows(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(
        workspace,
        a=[*range(6), *[None] * 6],
        b=[*[None] * 6, *range(6)],
        y=["p", "q"] * 6,
    )
    models = [
        train("train_decision_tree", table, context, class_field="y", fields=f)
        for f in ("a", "b")
    ]
    with pytest.raises(ToolError, match="Too few samples have values in the fields of"):
        tools.compare_models(table, models, context=context)


# --- what a model reacts to


def test_feature_importance(workspace: Workspace, context: RunContext) -> None:
    random = np.random.default_rng(1)
    x = random.normal(size=(60, 2))
    table = table_of(
        workspace, noise=x[:, 0], real=x[:, 1], y=(x[:, 1] > 0).tolist(), z=5 * x[:, 1]
    )
    model = train(
        "train_decision_tree",
        table,
        context,
        class_field="y",
        fields="noise, real",
        max_depth=1,
    )
    report = tools.feature_importance(table, model, repeats=20, seed=1, context=context)
    [first, second] = report.tables[0].rows
    assert first[0] == "real"
    # Half of the shuffled values are on the wrong side.
    assert first[1] == pytest.approx(0.5, abs=0.08)
    assert second[:2] == ["noise", 0]
    assert report.values["Accuracy"] == 1
    single = tools.feature_importance(None, model, repeats=1, seed=1, context=context)
    assert single.tables[0].rows[0][2] is None
    assert "samples that the model learned from" in messages(context)
    numbers = train(
        "train_ridge_or_lasso_regression",
        table,
        context,
        target_field="z",
        fields="noise, real",
        strength=1e-6,
    )
    report = tools.feature_importance(
        table, numbers, repeats=20, seed=1, context=context
    )
    [first, second] = report.tables[0].rows
    # Shuffling doubles the variance: sqrt(2) standard deviations of 5 x.
    wanted = math.sqrt(2) * 5 * x[:, 1].std()
    assert first[1] == pytest.approx(wanted, rel=0.1)
    assert second[1] == pytest.approx(0, abs=1e-4)
    other = table_of(workspace, noise=[1.0, 2], real=[1.0, 2], y=["maybe", "true"])
    report = tools.feature_importance(other, model, context=context)
    assert report.values["Rows"] == 1
    assert "classes that the model does not know" in messages(context)


def test_partial_dependence(
    steps: File, double: File, workspace: Workspace, context: RunContext
) -> None:
    report = tools.partial_dependence(None, double, field="x", steps=4, context=context)
    [chart] = report.charts
    assert chart.x == [0, 1, 2, 3]
    assert chart.series["y"] == pytest.approx([0, 2, 4, 6], abs=1e-4)
    table = table_of(workspace, x=[5, 15, 25, None])
    report = tools.partial_dependence(table, steps, field="x", steps=3, context=context)
    assert report.values["Rows"] == 3
    assert report.tables[0].rows == [[5, 1, 0, 0], [15, 0, 1, 0], [25, 0, 0, 1]]

    kinds = table_of(
        workspace, c=["p", "q", "r"] * 6, w=[True, False] * 9, y=["m", "n", "n"] * 6
    )
    for tool in ("train_decision_tree", "train_support_vector_classifier"):
        model = train(tool, kinds, context, class_field="y")
        report = tools.partial_dependence(None, model, field="c", context=context)
        assert report.tables[0].rows == [["p", 1, 0], ["q", 0, 1], ["r", 0, 1]]
        report = tools.partial_dependence(None, model, field="w", context=context)
        assert [row[0] for row in report.tables[0].rows] == ["no", "yes"]
        assert report.tables[0].rows[0][1] == pytest.approx(1 / 3, abs=1e-6)
    with pytest.raises(ToolError, match='does not use the field "z", but x'):
        tools.partial_dependence(None, steps, field="z", context=context)
    empty = dataclasses.replace(table, fids=(4,))
    with pytest.raises(ToolError, match="No row has values"):
        tools.partial_dependence(empty, steps, field="x", context=context)


@pytest.mark.parametrize("tool", ["feature_importance", "partial_dependence"])
def test_texts_have_only_one_field(
    tool: str, workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, t=["one", "two"] * 4, y=["a", "b"] * 4)
    model = train(
        "train_text_classifier", table, context, class_field="y", text_field="t"
    )
    more = {"field": "t"} if tool == "partial_dependence" else {}
    with pytest.raises(ToolError, match="only one field"):
        tools[tool](None, model, context=context, **more)
    # The other tools work with texts too.
    assert (
        tools.evaluate_classifier(table, model, context=context).values["Accuracy"] == 1
    )
    assert "8 of 8 rows are the same" in messages(context)
    report = tools.cross_validation(table, model, parts=2, context=context)
    assert report.values["Accuracy"] == 1


# --- model files


def test_model_information(
    steps: File, workspace: Workspace, context: RunContext
) -> None:
    table = workspace.create_table(
        sql.SQL(
            "SELECT i / 10.0 AS v, '2026-01-01'::date + i AS day, i %% 2 = 0 AS wet,"
            " CASE WHEN i < 6 THEN 'low' ELSE 'high' END AS c, i * 2 AS y"
            " FROM generate_series(0, 9) AS s(i)"
        ),
        name="t",
    )
    model = train(
        "train_ridge_or_lasso_regression",
        table,
        context,
        target_field="y",
        fields="v, day, wet, c",
    )
    report = tools.model_information(model, context=context)
    assert report.values["Kind of model"] == "linear regression"
    assert report.values["Predicts"] == "y"
    assert report.values["Highest known value"] == 18
    assert report.values["Seed"] == 1
    by_title = {t.title: t for t in report.tables}
    assert by_title["Fields"].rows == [
        ["v", "number", 0, 0.9, None],
        ["day", "date", "2026-01-01", "2026-01-10", None],
        ["wet", "boolean", 0, 1, None],
        ["c", "category", None, None, "high, low"],
    ]
    weights = {row[0]: row[1] for row in by_title["Weights"].rows}
    assert list(weights) == ["v", "day", "wet", "c = high", "c = low"]
    assert weights["v"] > 0
    assert weights["c = high"] == pytest.approx(-weights["c = low"], abs=1e-6)

    report = tools.model_information(steps, context=context)
    by_title = {t.title: t for t in report.tables}
    assert by_title["Classes"].rows == [["a", 10], ["b", 10], ["c", 10]]
    assert ["balanced", "no"] in by_title["Settings"].rows
    assert [row[0] for row in by_title["Rules"].rows] == [
        "If x <= 9.5:",
        "    a (100% of 10 samples)",
        "If x > 9.5:",
        "    If x <= 19.5:",
        "        b (100% of 10 samples)",
        "    If x > 19.5:",
        "        c (100% of 10 samples)",
    ]
    vote = tools.combine_classifiers([steps, steps], context=context)
    report = tools.model_information(vote, context=context)
    [table_] = [t for t in report.tables if t.title == "Models that vote"]
    assert (
        table_.rows
        == [["decision tree", "max_depth = 4, min_leaf = 1, balanced = False"]] * 2
    )
    broken = File(workspace.new_file(".mvmodel"), "broken")
    broken.path.write_text("x")
    with pytest.raises(ToolError, match="not a model file"):
        tools.model_information(broken, context=context)


def test_rules_for_categories(workspace: Workspace, context: RunContext) -> None:
    table = table_of(workspace, soil=["clay", "sand"] * 5, y=["wet", "dry"] * 5)
    train("train_decision_tree", table, context, class_field="y")
    text = messages(context)
    assert "If soil is not clay:" in text or "If soil is not sand:" in text


def test_weights_of_two_classes_and_of_a_range(
    workspace: Workspace, context: RunContext
) -> None:
    table = table_of(workspace, x=range(20), y=["a"] * 10 + ["b"] * 10, z=range(20))
    model = train(
        "train_logistic_regression", table, context, class_field="y", fields="x"
    )
    weights = tools.model_information(model, context=context).tables[-1]
    assert (weights.columns, len(weights.rows)) == (["field", "b"], 1)
    assert weights.rows[0][1] > 0
    model = train(
        "train_quantile_regression", table, context, target_field="z", fields="x"
    )
    weights = tools.model_information(model, context=context).tables[-1]
    assert weights.columns == ["field", "low", "z", "high"]
    # One standard deviation of 0 to 19.
    assert weights.rows[0][2] == pytest.approx(math.sqrt((20**2 - 1) / 12), abs=0.01)


def calculated(data: dict[str, Any], row: list[Any]) -> Any:
    """Predict as the text in the exported file says; without this package."""
    prepare, how = data["prepare"], data["calculate"]
    given = dict(zip([i["name"] for i in data["inputs"]], row, strict=True))
    x = []
    numbers = [i["name"] for i in data["inputs"] if i["kind"] != "category"]
    for name, fill, mean, scale in zip(
        numbers, prepare["fill"], prepare["mean"], prepare["scale"], strict=True
    ):
        value = fill if given[name] is None else float(given[name])
        x.append((value - mean) / scale)
    for item in prepare["categories"]:
        value = item["fill"] if given[item["name"]] is None else given[item["name"]]
        x += [float(value == v) for v in item["values"]]
    assert len(x) == len(data["columns"])

    def shares(z: np.ndarray) -> np.ndarray:
        if len(z) == 1:
            second = 1 / (1 + np.exp(-z[0]))
            return np.array([1 - second, second])
        return np.exp(z) / np.exp(z).sum()

    if "trees" in how:
        found = []
        for tree in how["trees"]:
            node = 0
            while (column := tree["column"][node]) != -1:
                left = np.float32(x[column]) <= tree["limit"][node]
                node = tree["left" if left else "right"][node]
            found.append(tree["value"][node])
        return np.mean(found, axis=0)
    if "priors" in how:
        means, variances = np.array(how["means"]), np.array(how["variances"])
        sums = np.log(how["priors"]) + (
            -0.5 * np.log(2 * np.pi * variances) - (x - means) ** 2 / (2 * variances)
        ).sum(axis=1)
        return shares(sums - sums.max())
    if "layers" in how:
        v = np.array(x)
        for i, layer in enumerate(how["layers"]):
            v = v @ np.array(layer["weights"]) + layer["intercepts"]
            if i < len(how["layers"]) - 1:
                v = np.maximum(v, 0)
        if data["classes"]:
            return shares(v)
        return v[0] * how["target_scale"] + how["target_mean"]
    z = np.array(how["weights"]) @ x + how["intercepts"]
    if data["classes"]:
        return shares(z)
    return np.sort(z) if len(z) == 3 else z[0]


@pytest.mark.parametrize(
    ("tool", "classes"),
    [
        (tool, classes)
        for tool in (
            "train_decision_tree",
            "train_random_forest_classifier",
            "train_extra_trees_classifier",
            "train_logistic_regression",
            "train_naive_bayes_classifier",
            "train_neural_network_classifier",
        )
        for classes in (2, 3)
    ]
    + [
        ("train_random_forest_regression", 0),
        ("train_ridge_or_lasso_regression", 0),
        ("train_quantile_regression", 0),
        ("train_neural_network_regression", 0),
    ],
)
def test_exported_models(
    tool: str, classes: int, workspace: Workspace, context: RunContext
) -> None:
    """The file is enough to get the same predictions without this app."""
    target = tools[tool].params[0].name
    random = np.random.default_rng(1)
    a, b = random.normal(size=(2, 60)) * [[10], [1]]
    soil = np.array(["glina", "pijesak", 'm"ulj'])[random.integers(0, 3, 60)]
    y = np.digitize(a + (soil == "glina") * 10, [0] if classes == 2 else [-8, 8])
    number = a * 2 + b
    table = table_of(workspace, a=a, soil=soil, b=b, y=y, n=number)
    model = train(
        tool,
        table,
        context,
        **{target: "y" if target == "class_field" else "n"},
        fields="a, soil, b",
        missing="fill in",
    )
    file = tools.export_model(model, context=context)
    assert file.name.endswith(".json")
    text = file.path.read_text(encoding="utf-8")
    data = json.loads(text)
    rows = [
        [1.0, "glina", 0.5],
        [-20.0, "pijesak", 1.0],
        [None, 'm"ulj', 2.0],
        [3.0, None, None],
    ]
    new = store_table(
        workspace,
        [("a", "double precision"), ("soil", "text"), ("b", "double precision")],
        rows,
        name="new",
    )
    found = np.array([calculated(data, row) for row in rows])
    known, estimator = m.load(context, model)
    x = np.array(
        [
            [
                np.nan if v is None else v
                for v in (
                    row[0],
                    row[1] and known.inputs[1].categories.index(row[1]),
                    row[2],
                )
            ]
            for row in rows
        ],
        float,
    )
    if known.classes:
        wanted = m.probabilities(known, estimator, x)
        result = tools.predict_class_probabilities(new, model, context=context)
        names = [f"p_{c}" for c in known.classes]
        np.testing.assert_allclose(found, read(workspace, result, *names), atol=1e-9)
        np.testing.assert_allclose(found, wanted, atol=1e-9)
    else:
        result = tools.predict_to_layer_or_table(new, model, context=context)
        names = ["low", "prediction", "high"] if found.ndim == 2 else ["prediction"]
        np.testing.assert_allclose(found, read(workspace, result, *names), atol=1e-9)
    # The samples are not in the file.
    if "trees" not in text:
        assert str(float(a[7])) not in text


def test_models_that_cannot_be_exported(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = table_of(workspace, x=range(10), y=["a", "b"] * 5)
    model = train("train_nearest_neighbour_classifier", table, context, class_field="y")
    with pytest.raises(ToolError, match="cannot be written for other programs"):
        tools.export_model(model, context=context)
    model = train("train_random_forest_classifier", table, context, class_field="y")
    monkeypatch.setattr(model_files, "_MAX_EXPORT", 10)
    with pytest.raises(ToolError, match="too large to be written"):
        tools.export_model(model, context=context)


def test_predicted_types(
    steps: File, workspace: Workspace, context: RunContext
) -> None:
    layer = layer_of(workspace, px=[1.0], py=[1.0], x=[3], y=["a"])
    result = tools.map_of_prediction_errors(layer, steps, context=context)
    assert column_types(workspace, result)["predicted"] == "text"
    assert column_types(workspace, result)["correct"] == "boolean"
