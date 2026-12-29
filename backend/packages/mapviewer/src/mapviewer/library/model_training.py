"""Machine learning: training classifiers and regressions on tables."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import File, Table
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library._fields import SEED, Rows, random_seed
from mapviewer.library._models import KINDS, SUFFIX, Input, Model
from mapviewer.library._scores import test_part
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

CLASS_FIELD = Param(
    "class_field", "field", help="Field with the known class of each sample"
)
TARGET_FIELD = Param(
    "target_field", "field", help="Field with the known number of each sample"
)
LEARNING = (s.FIELDS, s.CATEGORY_FIELDS, s.MISSING, s.TEST_SHARE, SEED)


def _classifier(kind: str) -> tuple[Param, ...]:
    return (CLASS_FIELD, s.FIELDS, *KINDS[kind].params, *LEARNING[1:])


def _regression(kind: str) -> tuple[Param, ...]:
    return (TARGET_FIELD, s.FIELDS, *KINDS[kind].params, *LEARNING[1:])


def save(context: RunContext, model: Model, estimator: Any, name: str) -> File:
    """Store a trained model as a file, ready to be used again."""
    ws = Workspace.of(context)
    content = m.to_bytes(model)
    path = ws.new_file(SUFFIX)
    path.write_bytes(content)
    m.remember(content, model, estimator)
    return File(path, f"{name}{SUFFIX}")


def _train(
    context: RunContext,
    samples: Table,
    kind: str,
    settings: dict[str, Any],
    inputs: Sequence[Input] | None = None,
) -> File:
    """Train a model with the settings of a tool, and store it."""
    settings["seed"] = random_seed(context, settings["seed"])
    target = settings.get("class_field") or settings.get("target_field") or ""
    model, estimator = s.train_model(
        context, samples, KINDS[kind], settings, target=target, inputs=inputs
    )
    return save(context, model, estimator, f"{samples.name} {model.kind.name}".strip())


@tools.tool(
    "train_random_forest_classifier",
    "Train random forest classifier",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("random_forest_classifier"),
)
def train_random_forest_classifier(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn to tell classes apart from samples with a known class.

    Many decision trees are grown, each on another random choice of samples and
    fields, and their probabilities are averaged. This is a good first choice for most
    data: the fields can have any scale, and few settings matter.

    The result is a model file for the tools that predict and evaluate. Some of the
    samples are kept back to test the model, and the log shows how well it did; the
    finished model learns from all of them.

    Text fields are used as categories, with at most 100 different values. At most
    50,000 samples are used; if there are more, they are chosen at random, but some of
    each class. The model file contains these samples, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "random_forest_classifier", settings)


@tools.tool(
    "train_gradient_boosting_classifier",
    "Train gradient boosting classifier",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("gradient_boosting_classifier"),
)
def train_gradient_boosting_classifier(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn to tell classes apart with small trees that correct each other.

    Often a little more accurate than a random forest, and fast with many samples. It
    needs more samples, and too many rounds learn accidents by heart. With fewer than
    about 100 samples, lower ``min_leaf``, or the model cannot learn anything.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with samples that were kept back. At most 50,000 samples are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "gradient_boosting_classifier", settings)


@tools.tool(
    "train_extra_trees_classifier",
    "Train extra trees classifier",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("extra_trees_classifier"),
)
def train_extra_trees_classifier(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn to tell classes apart with trees that ask random questions.

    Works like a random forest, but the limits in the questions are random too. That is
    faster, and smoother for noisy data; often about as accurate.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with samples that were kept back. At most 50,000 samples are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "extra_trees_classifier", settings)


@tools.tool(
    "train_decision_tree",
    "Train decision tree",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("decision_tree_classifier"),
)
def train_decision_tree(context: RunContext, samples: Table, **settings: Any) -> File:
    """Learn rules that people can read, such as "slope > 12 and forest = yes".

    The rules are written to the log, and are part of "Model information". One tree is
    less accurate than a random forest, but shows what it does. Keep it small with
    ``max_depth``, or it learns accidents by heart.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with samples that were kept back. At most 50,000 samples are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    file = _train(context, samples, "decision_tree_classifier", settings)
    model, estimator = m.load(context, file)
    for line in tree_rules(model, estimator)[:200]:
        context.log(line)
    return file


@tools.tool(
    "train_support_vector_classifier",
    "Train support vector classifier",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("support_vector_classifier"),
)
def train_support_vector_classifier(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn the borders between classes that keep the largest distance to samples.

    Good with few samples and many fields, such as the bands of an image. All fields
    are brought to the same spread first. The model gives classes, but no
    probabilities.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with samples that were kept back. At most 10,000 samples are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "support_vector_classifier", settings)


@tools.tool(
    "train_nearest_neighbour_classifier",
    "Train nearest neighbour classifier",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("nearest_neighbour_classifier"),
)
def train_nearest_neighbour_classifier(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Give new rows the class that most of the similar samples have.

    All fields are brought to the same spread first, so that each counts the same. This
    is about similar values, not about places that are close to each other. Fields that
    say nothing about the class do harm, so choose the fields with care.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with samples that were kept back. At most 50,000 samples are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "nearest_neighbour_classifier", settings)


@tools.tool(
    "train_logistic_regression",
    "Train logistic regression",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("logistic_regression"),
)
def train_logistic_regression(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn a simple formula for the probability of each class.

    Each field raises or lowers the probability evenly, so the borders between classes
    are straight. A good test whether a more complicated model is worth it, and hard to
    mislead with few samples. All fields are brought to the same spread first.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with samples that were kept back. At most 50,000 samples are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "logistic_regression", settings)


@tools.tool(
    "train_naive_bayes_classifier",
    "Train naive Bayes classifier",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("naive_bayes_classifier"),
)
def train_naive_bayes_classifier(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn the average and spread of each field in each class.

    A row gets the class for which its values are most likely, as if the fields had
    nothing to do with each other. Very fast, and a baseline that other models should
    beat. Its probabilities are often too close to 0 or 1.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with samples that were kept back. At most 50,000 samples are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "naive_bayes_classifier", settings)


@tools.tool(
    "train_neural_network_classifier",
    "Train neural network classifier",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_classifier("neural_network_classifier"),
)
def train_neural_network_classifier(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn classes with a small neural network for tables.

    It can learn borders of any shape, but needs more samples and more patience than a
    random forest. All fields are brought to the same spread first. This is not deep
    learning on images; it sees one row or one cell at a time.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with samples that were kept back. At most 20,000 samples are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "neural_network_classifier", settings)


@tools.tool(
    "train_text_classifier",
    "Train text classifier",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=[
        CLASS_FIELD,
        Param("text_field", "field", help="Field with the texts to learn from"),
        *KINDS["text_classifier"].params,
        s.TEST_SHARE,
        SEED,
    ],
)
def train_text_classifier(
    context: RunContext, samples: Table, text_field: str, **settings: Any
) -> File:
    """Learn categories from names or descriptions, such as "school" from "OŠ Lučko".

    Words or groups of letters that are typical for a class count most; words that are
    everywhere count little. Upper and lower case are the same. A text without any
    known word gets the class that is most common in the samples.

    The result is a model file for the tools that predict and evaluate. The log shows
    how well it did with texts that were kept back. At most 20,000 texts are used,
    chosen at random. The model file contains them, so do not share it if they are
    confidential.
    """
    rows = Rows(context, samples)
    if not rows.column(text_field).is_text:
        raise ToolError(f'"{text_field}" does not hold text')
    if text_field == settings["class_field"]:
        raise ToolError("Choose different fields for the texts and the classes")
    return _train(
        context,
        samples,
        "text_classifier",
        {"missing": "leave out", **settings},
        [Input(text_field, "text")],
    )


@tools.tool(
    "combine_classifiers",
    "Combine classifiers",
    inputs=[
        Port(
            "models",
            "model",
            many=True,
            help="Two to ten classifiers, trained on the same samples",
        )
    ],
    outputs=[s.MODEL_RESULT],
    params=[*KINDS["voting_classifier"].params, s.TEST_SHARE],
)
def combine_classifiers(
    context: RunContext, models: Sequence[File], vote: str, test_share: float
) -> File:
    """Let several classifiers vote, which is often better than each alone.

    The models must have been trained to find the same classes in the same field, from
    the same fields, and treat missing values in the same way. The new model trains all
    of them on the samples of the first model. Text classifiers and models that are a
    vote already cannot take part.

    Adding up probabilities is usually better than counting votes, but all models need
    to have probabilities; support vector classifiers have none.

    The model file contains the samples, so do not share it if they are confidential.
    """
    if not 2 <= len(models) <= m.MAX_MEMBERS:
        raise ToolError(f"Choose 2 to {m.MAX_MEMBERS} models")
    found = [m.read(file) for file in models]
    first = found[0]
    for file, model in zip(models, found, strict=True):
        m.check_task(model, "classification")
        if model.kind.text or model.members:
            raise ToolError(f"{file.name}: a {model.kind.name} cannot be combined")
        if vote == "probabilities" and model.recipe.kind == "support_vector_classifier":
            raise ToolError(
                f"{file.name}: a {model.kind.name} has no probabilities; let the models"
                " vote with classes"
            )
        for name, what in (
            ("target", "the same field to predict"),
            ("classes", "the same classes"),
            ("inputs", "the same fields and categories"),
            ("missing", "the same way to treat missing values"),
        ):
            if getattr(model, name) != getattr(first, name):
                raise ToolError(f"{file.name} and {models[0].name} do not have {what}")
        if not np.array_equal(model.x, first.x, equal_nan=True):
            context.log(
                f"{file.name} was trained on other samples; those of {models[0].name}"
                " are used for all",
                "warning",
            )
    limit = min(KINDS[model.recipe.kind].max_rows for model in found)
    if len(first.y) > limit:
        # Rounding can leave a few samples too many.
        surplus = 1 - (limit - len(first.classes)) / len(first.y)
        left_out = test_part(first, surplus, first.recipe.seed)
        chosen = np.setdiff1d(np.arange(len(first.y)), left_out)
        first = dataclasses.replace(first, x=first.x[chosen], y=first.y[chosen])
        context.log(f"{len(chosen):,} of the samples are used, chosen at random")
    combined = dataclasses.replace(
        first,
        recipe=m.recipe("voting_classifier", {"vote": vote}, first.recipe.seed),
        members=tuple(model.recipe for model in found),
        quality={},
    )
    model, estimator = s.finish(context, combined, test_share)
    return save(context, model, estimator, f"{first.target} {model.kind.name}")


# --- regressions


@tools.tool(
    "train_random_forest_regression",
    "Train random forest regression",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_regression("random_forest_regression"),
)
def train_random_forest_regression(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn to predict a number, such as a price or biomass, with many trees.

    Many decision trees are grown, each on another random choice of samples, and their
    predictions are averaged. The fields can have any scale, and few settings matter.
    Predictions never go beyond the smallest and largest number in the samples.

    The result is a model file for the tools that predict and evaluate. The log shows
    the errors for samples that were kept back. Text fields are used as categories. At
    most 50,000 samples are used, chosen at random. The model file contains them, so do
    not share it if they are confidential.
    """
    return _train(context, samples, "random_forest_regression", settings)


@tools.tool(
    "train_gradient_boosting_regression",
    "Train gradient boosting regression",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_regression("gradient_boosting_regression"),
)
def train_gradient_boosting_regression(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn to predict a number with small trees that correct each other.

    Often more accurate than a random forest, and fast with many samples. With fewer
    than about 100 samples, lower ``min_leaf``, or the model can only predict the
    average. Predictions hardly go beyond the numbers in the samples.

    The result is a model file for the tools that predict and evaluate. The log shows
    the errors for samples that were kept back. At most 50,000 samples are used, chosen
    at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "gradient_boosting_regression", settings)


@tools.tool(
    "train_ridge_or_lasso_regression",
    "Train ridge or lasso regression",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_regression("linear_regression"),
)
def train_ridge_or_lasso_regression(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn a linear formula that stays stable if fields say almost the same.

    Large weights cost something, more with a higher strength. That makes the formula
    less exact for the samples, but better for new rows if there are many or related
    fields. All fields are brought to the same spread first. "Model information" shows
    the weights.

    For lasso, a strength near the spread of the predicted field leaves out all fields,
    and the prediction is the average.

    The result is a model file for the tools that predict and evaluate. The log shows
    the errors for samples that were kept back. At most 50,000 samples are used, chosen
    at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "linear_regression", settings)


@tools.tool(
    "train_support_vector_regression",
    "Train support vector regression",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_regression("support_vector_regression"),
)
def train_support_vector_regression(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn a smooth prediction of a number from few samples.

    Errors that are smaller than the tolerance do not count, so single samples have
    little influence. All fields and the predicted number are brought to the same spread
    first. Far from the samples, a curved prediction goes back to a middle value.

    The result is a model file for the tools that predict and evaluate. The log shows
    the errors for samples that were kept back. At most 10,000 samples are used, chosen
    at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "support_vector_regression", settings)


@tools.tool(
    "train_neural_network_regression",
    "Train neural network regression",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_regression("neural_network_regression"),
)
def train_neural_network_regression(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn to predict a number with a small neural network for tables.

    It can learn relations of any shape, but needs more samples and more patience than
    a random forest. All fields and the predicted number are brought to the same spread
    first.

    The result is a model file for the tools that predict and evaluate. The log shows
    the errors for samples that were kept back. At most 20,000 samples are used, chosen
    at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "neural_network_regression", settings)


@tools.tool(
    "train_gaussian_process",
    "Train Gaussian process",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_regression("gaussian_process"),
)
def train_gaussian_process(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn a smooth prediction of a number that knows how uncertain it is.

    Predictions get a second field, ``uncertainty``: one standard deviation, small near
    the samples and large far from them. It is the same method as kriging, but with any
    fields instead of positions. How smooth the relation is, and how noisy the samples
    are, is found from the samples.

    The result is a model file for the tools that predict and evaluate. The log shows
    the errors for samples that were kept back. At most 1,000 samples are used, chosen
    at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "gaussian_process", settings)


@tools.tool(
    "train_quantile_regression",
    "Train quantile regression",
    inputs=[s.SAMPLES],
    outputs=[s.MODEL_RESULT],
    params=_regression("quantile_regression"),
)
def train_quantile_regression(
    context: RunContext, samples: Table, **settings: Any
) -> File:
    """Learn the range in which most numbers lie, not only the middle.

    Three linear formulas are found: for the median, and for the lower and upper end of
    the range that holds the chosen share of the values. Predictions get the fields
    ``low`` and ``high`` besides the median. Outliers have little influence.

    The result is a model file for the tools that predict and evaluate. The log shows
    the errors for samples that were kept back. At most 3,000 samples are used, chosen
    at random. The model file contains them, so do not share it if they are
    confidential.
    """
    return _train(context, samples, "quantile_regression", settings)


# --- what a model has learned


def feature_names(model: Model, estimator: Any) -> list[str]:
    """Return the names of the columns after categories were split up."""
    names = [i.name for i in model.inputs if i.kind != "category"]
    codes = [i for i in model.inputs if i.kind == "category"]
    if codes:
        prepared = estimator[0].named_transformers_["categories"][-1]
        for field, used in zip(codes, prepared.categories_, strict=True):
            names += [f"{field.name} = {field.categories[int(c)]}" for c in used]
    return names


def tree_rules(model: Model, estimator: Any) -> list[str]:
    """Return the rules of a decision tree, one line for each question or answer."""
    tree = estimator[-1].tree_
    names = feature_names(model, estimator)
    lines: list[str] = []

    def walk(node: int, depth: int) -> None:
        indent = "    " * depth
        if tree.children_left[node] < 0:
            shares = tree.value[node][0]
            best = int(np.argmax(shares))
            share = shares[best] / shares.sum()
            lines.append(
                f"{indent}{model.classes[best]} ({share:.0%} of"
                f" {tree.n_node_samples[node]} samples)"
            )
            return
        name, limit = names[tree.feature[node]], tree.threshold[node]
        if " = " in name and name not in model.names:
            field, _, value = name.partition(" = ")
            asked = (f"{field} is not {value}", f"{field} is {value}")
        else:
            asked = (f"{name} <= {limit:.6g}", f"{name} > {limit:.6g}")
        for text, child in zip(
            asked, (tree.children_left[node], tree.children_right[node]), strict=True
        ):
            lines.append(f"{indent}If {text}:")
            walk(int(child), depth + 1)

    walk(0, 0)
    return lines
