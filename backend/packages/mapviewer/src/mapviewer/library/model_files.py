"""Machine learning: what is in a model file, and models for other programs."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import File, Report, ReportTable
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library._fields import REPORT
from mapviewer.library._models import Model, QuantileBand
from mapviewer.library.model_training import feature_names, tree_rules
from mapviewer.postgis import Workspace
from mapviewer.tools import Port, tools

_LINEAR = ("logistic_regression", "linear_regression", "quantile_regression")
_TREES = (
    "decision_tree_classifier",
    "random_forest_classifier",
    "extra_trees_classifier",
    "random_forest_regression",
)
_NETWORKS = ("neural_network_classifier", "neural_network_regression")
_MAX_EXPORT = 5_000_000


@tools.tool(
    "model_information",
    "Model information",
    inputs=[s.MODEL],
    outputs=[REPORT],
)
def model_information(context: RunContext, model: File) -> Report:
    """Show what a model predicts, from which fields, and how it was trained.

    The report lists the settings, the quality that was measured in the training, the
    fields with their smallest and largest value or their categories, and the classes
    with the number of samples. For a decision tree it also has the rules, and for
    linear models the weights: how much the prediction changes if a field grows by one
    standard deviation.

    Only model files of this app can be read.
    """
    known = m.read(model)
    kind = known.kind
    values: dict[str, Any] = {
        "Kind of model": kind.name,
        "Predicts": known.target,
        "Task": kind.task,
        "Samples": len(known.y),
        "Samples before choosing some": known.rows,
        "Missing values": known.missing,
        "Trained": known.created,
        "Version of scikit-learn": known.version,
        "Seed": known.recipe.seed,
    }
    tables = [
        ReportTable(
            "Settings",
            ["setting", "value"],
            [[name, _shown(v)] for name, v in known.recipe.settings.items()],
        ),
        ReportTable(
            "Quality in the training",
            ["score", "value"],
            [[name, round(value, 6)] for name, value in known.quality.items()],
        ),
        ReportTable(
            "Fields",
            ["field", "kind", "lowest", "highest", "categories"],
            [_field_line(known, i) for i in range(len(known.inputs))],
        ),
    ]
    if known.members:
        tables.append(
            ReportTable(
                "Models that vote",
                ["kind of model", "settings"],
                [
                    [
                        m.KINDS[part.kind].name,
                        ", ".join(f"{k} = {v}" for k, v in part.settings.items()),
                    ]
                    for part in known.members
                ],
            )
        )
    if known.classes:
        counts = np.bincount(known.y, minlength=len(known.classes)).tolist()
        tables.append(
            ReportTable(
                "Classes",
                ["class", "samples"],
                [list(line) for line in zip(known.classes, counts, strict=True)],
            )
        )
    elif kind.task == "regression":
        values["Lowest known value"] = float(known.y.min())
        values["Highest known value"] = float(known.y.max())
    if known.recipe.kind == "decision_tree_classifier":
        _, estimator = m.load(context, model)
        rules = tree_rules(known, estimator)
        tables.append(ReportTable("Rules", ["rule"], [[line] for line in rules[:500]]))
    if known.recipe.kind in _LINEAR:
        tables.append(_weights(context, model))
    return Report(values, [table for table in tables if table.rows])


def _shown(value: Any) -> Any:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return "no limit" if value is None else value


def _field_line(model: Model, place: int) -> list[Any]:
    field = model.inputs[place]
    if field.kind in ("category", "text"):
        return [field.name, field.kind, None, None, ", ".join(field.categories) or None]
    values = model.x[:, place][~np.isnan(model.x[:, place])]
    limits: list[Any] = [None, None]
    if len(values):
        limits = [float(values.min()), float(values.max())]
    if field.kind == "date":
        limits = [str(np.datetime64(int(v // 1), "D")) for v in limits if v is not None]
        limits = limits or [None, None]
    return [field.name, field.kind, *limits, None]


def _weights(context: RunContext, file: File) -> ReportTable:
    model, estimator = m.load(context, file)
    names = feature_names(model, estimator)
    last = estimator[-1]
    if isinstance(last, QuantileBand):
        rows = [part.coef_ for part in last.models_]
        columns = ["low", model.target, "high"]
    elif model.classes:
        rows = list(last.coef_)
        columns = list(model.classes)
        if len(rows) == 1:
            columns = columns[1:]
    else:
        rows, columns = [np.ravel(last.coef_)], [model.target]
    data = np.array(rows).T
    return ReportTable(
        "Weights",
        ["field", *columns],
        [
            [name, *(round(float(v), 6) for v in line)]
            for name, line in zip(names, data, strict=True)
        ],
    )


# --- for other programs


@tools.tool(
    "export_model",
    "Export model",
    inputs=[s.MODEL],
    outputs=[Port("result", "file")],
)
def export_model(context: RunContext, model: File) -> File:
    """Write what a model has learned as a JSON file for other programs.

    Unlike a model file, it does not contain the training samples, so it can be shared.
    But for a tree or forest it contains values that come from them, as limits and
    averages. It cannot be read by this app again.

    The file describes the calculation step by step: ``inputs`` in their order;
    ``prepare``, with the value for a gap, the mean and the scale of each number, and a
    column of 0 or 1 for each category; and ``calculate``, with weights, trees or the
    layers of a network. ``how`` explains it in words.

    Possible for decision trees, random forests and extra trees, logistic, linear and
    quantile regression, naive Bayes and neural networks.
    """
    known = m.read(model)
    kind = known.recipe.kind
    if kind not in (*_LINEAR, *_TREES, *_NETWORKS, "naive_bayes_classifier"):
        raise ToolError(
            f"A {known.kind.name} cannot be written for other programs. That works for"
            " decision trees, random forests, extra trees, logistic, linear and"
            " quantile regression, naive Bayes and neural networks"
        )
    known, estimator = m.load(context, model)
    how, calculation = _calculation(known, estimator[-1])
    data = {
        "kind": kind,
        "predicts": known.target,
        "classes": list(known.classes),
        "inputs": [
            {"name": i.name, "kind": i.kind, "categories": list(i.categories)}
            for i in known.inputs
        ],
        "missing": known.missing,
        "columns": feature_names(known, estimator),
        "prepare": _preparation(known, estimator[0]),
        "how": f"{_PREPARE} {how}",
        "calculate": calculation,
        "settings": dict(known.recipe.settings),
        "quality": dict(known.quality),
        "trained": known.created,
        "samples": len(known.y),
    }
    path = Workspace.of(context).new_file(".json")
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    name = model.name.removesuffix(m.SUFFIX) or known.target
    return File(path, f"{name}.json")


_PREPARE = (
    "Take the inputs that are no categories in their order. Dates are days since"
    " 1970-01-01, and yes is 1. If one is missing: there is no prediction if 'missing'"
    " is 'leave out', else take 'fill'. Subtract 'mean' and divide by 'scale'. Then"
    " append, for each category input, a column for each of its 'values': 1 if it is"
    " the value of the input, else 0. That gives x; 'columns' names its columns."
)


def _preparation(model: Model, prepare: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"fill": [], "mean": [], "scale": [], "categories": []}
    if "numbers" in prepare.named_transformers_:
        steps = prepare.named_transformers_["numbers"]
        result["fill"] = steps[0].statistics_.tolist()
        count = len(result["fill"])
        result["mean"], result["scale"] = [0.0] * count, [1.0] * count
        if len(steps) > 1:
            result["mean"] = steps[1].mean_.tolist()
            result["scale"] = steps[1].scale_.tolist()
    if "categories" in prepare.named_transformers_:
        steps = prepare.named_transformers_["categories"]
        fields = [i for i in model.inputs if i.kind == "category"]
        result["categories"] = [
            {
                "name": field.name,
                "fill": field.categories[int(fill)],
                "values": [field.categories[int(c)] for c in used],
            }
            for field, fill, used in zip(
                fields, steps[0].statistics_, steps[1].categories_, strict=True
            )
        ]
    return result


def _calculation(model: Model, last: Any) -> tuple[str, dict[str, Any]]:
    """Return an explanation, and the numbers of a trained estimator."""
    kind = model.recipe.kind
    if isinstance(last, QuantileBand):
        return (
            "low, middle and high are 'intercepts' + 'weights' times x; if they are not"
            " in this order, sort them.",
            {
                "weights": [part.coef_.tolist() for part in last.models_],
                "intercepts": [float(part.intercept_) for part in last.models_],
            },
        )
    if kind in _LINEAR:
        how = "The prediction is 'intercepts' + 'weights' times x."
        if model.classes:
            how = (
                "z is 'intercepts' + 'weights' times x. With two classes, the"
                " probability of the second one is 1 / (1 + exp(-z)); with more, the"
                " probabilities are exp(z) divided by their sum."
            )
        return how, {
            "weights": np.atleast_2d(last.coef_).tolist(),
            "intercepts": np.atleast_1d(last.intercept_).tolist(),
        }
    if kind == "naive_bayes_classifier":
        return (
            "For each class, add log('priors') and, for each column, -0.5 * log(2 * pi"
            " * 'variances') - (x - 'means')^2 / (2 * 'variances'). The class with the"
            " largest sum wins.",
            {
                "priors": last.class_prior_.tolist(),
                "means": last.theta_.tolist(),
                "variances": last.var_.tolist(),
            },
        )
    if kind in _NETWORKS:
        return _network(model, last)
    trees = [last] if kind == "decision_tree_classifier" else last.estimators_
    if sum(t.tree_.node_count for t in trees) * (len(model.classes) + 5) > _MAX_EXPORT:
        raise ToolError(
            "The forest is too large to be written; train it with fewer trees or a"
            " larger smallest leaf"
        )
    how = (
        "In each tree, start at node 0. While 'column' of the node is not -1, go to"
        " node 'left' if x[column] <= 'limit', else to 'right'; x is rounded to a 32"
        " bit number. 'value' of the last node is "
        + ("the probability of each class." if model.classes else "the prediction.")
        + " Take the average of all trees."
    )
    return how, {"trees": [_tree(t.tree_, bool(model.classes)) for t in trees]}


def _tree(tree: Any, classes: bool) -> dict[str, Any]:
    leaf = tree.children_left < 0
    values = tree.value[:, 0, :]
    if classes:
        values = values / values.sum(axis=1, keepdims=True)
    return {
        "column": np.where(leaf, -1, tree.feature).tolist(),
        "limit": np.where(leaf, 0, tree.threshold).tolist(),
        "left": tree.children_left.tolist(),
        "right": tree.children_right.tolist(),
        "value": (values if classes else values[:, 0]).tolist(),
    }


def _network(model: Model, last: Any) -> tuple[str, dict[str, Any]]:
    how = (
        "Start with v = x. For each of the 'layers', v is v times 'weights' plus"
        " 'intercepts', and after all but the last one, negative numbers become 0."
    )
    result: dict[str, Any] = {}
    if model.classes:
        how += (
            " With two classes, the probability of the second one is 1 / (1 + exp(-v));"
            " with more, the probabilities are exp(v) divided by their sum."
        )
    else:
        how += " The prediction is v times 'target_scale' plus 'target_mean'."
        result["target_mean"] = float(last.transformer_.mean_[0])
        result["target_scale"] = float(last.transformer_.scale_[0])
        last = last.regressor_
    result["layers"] = [
        {"weights": weights.tolist(), "intercepts": shift.tolist()}
        for weights, shift in zip(last.coefs_, last.intercepts_, strict=True)
    ]
    return how, result
