"""Machine learning: how good models are, and what they react to."""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import File, Report, ReportChart, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library import _scores as q
from mapviewer.library._fields import REPORT, SEED, Rows, random_seed
from mapviewer.library._models import Model, Numbers, Recipe
from mapviewer.library._raster import Field, add_fields
from mapviewer.library._shapes import LAYER
from mapviewer.library.model_training import save
from mapviewer.tools import Param, Port, tools

ROWS = Port(
    "rows",
    "table",
    help="Table or layer with the known answers, best with rows that were not used for"
    " training",
)
OWN_SAMPLES = Port(
    "samples",
    "table",
    optional=True,
    help="Table or layer with the known answers; the samples in the model if empty",
)
ANSWER = Param(
    "answer_field",
    "field",
    None,
    help="Field with the known answers; the one that the model predicts if empty",
)
PARTS = Param(
    "parts", "integer", 5, minimum=2, maximum=20, help="In how many parts to split"
)
_COMPARED = 2000
"""Rows for tools that predict all of them many times."""


# --- comparing predictions with answers


@dataclasses.dataclass(slots=True, frozen=True)
class Answers:
    """Rows with a known answer and a prediction.

    Attributes:
        labels: Classes of the model, and after them others that occur in the table.
        truth: Answer of each row: the place of its class, or a number.
        predicted: What the model says, in the same form.
        shares: Probabilities by row and class of the model, if they were asked for.
    """

    labels: tuple[str, ...]
    truth: Numbers
    predicted: Numbers
    shares: Numbers


def _answers(
    context: RunContext,
    data: Table,
    model: Model,
    estimator: Any,
    field: str | None,
    *,
    shares: bool = False,
) -> Answers:
    """Predict the rows of a table that have an answer.

    Raises:
        ToolError: If there are none.
    """
    rows = Rows(context, data)
    field = field or model.target
    s.check_fields(rows, model, [field])
    if field in model.names:
        raise ToolError(f'"{field}" is one of the fields that the model learns from')
    answer = s.text_value(rows, field) if model.classes else s.number_value(rows, field)
    seen = _fingerprints(model.samples, model.y)
    places = {name: i for i, name in enumerate(model.classes)}
    found: list[tuple[Numbers, Numbers, Numbers]] = []
    repeated = without = 0
    for batch in s.read_batches(rows, model, [answer]):
        known = np.array([v is not None for v in batch.extra[0]])
        without += int((~known).sum())
        good = batch.good & known
        given = [v for v, use in zip(batch.extra[0], good, strict=True) if use]
        truth = (
            np.array([places.setdefault(v, len(places)) for v in given], np.int64)
            if model.classes
            else np.array(given, float)
        )
        samples = batch.samples[good]
        repeated += sum(f in seen for f in _prints(samples, truth))
        chance = (
            m.probabilities(model, estimator, samples, context)
            if shares
            else np.empty((len(samples), 0))
        )
        found.append((truth, m.predict(estimator, samples, context), chance))
        context.progress(0.9 * batch.fraction)
    if not sum(len(part[0]) for part in found):
        raise ToolError(
            f'No row has a value in "{field}" and in the fields that the model needs'
        )
    if without:
        context.log(f"{without:,} rows have no answer and are left out", "warning")
    truth, predicted, chances = (
        np.concatenate(parts) for parts in zip(*found, strict=True)
    )
    if repeated:
        context.log(
            f"{repeated:,} of {len(truth):,} rows are the same as samples of the"
            " training, so the model looks better than it is",
            "warning",
        )
    if new := list(places)[len(model.classes) :]:
        context.log(
            f"The model does not know the classes {', '.join(new[:10])}; all their rows"
            " count as wrong",
            "warning",
        )
    return Answers(tuple(places), truth, predicted, chances)


def _prints(samples: Numbers, answers: Numbers) -> Iterator[Any]:
    """Return something to compare for each row and its answer."""
    if samples.dtype == object:
        yield from zip(samples, answers.tolist(), strict=True)
    else:
        for row, answer in zip(samples, answers.tolist(), strict=True):
            # Adding 0 turns -0.0 into 0.0.
            yield (row + 0.0).tobytes(), answer


def _fingerprints(samples: Numbers, answers: Numbers) -> set[Any]:
    return set(_prints(samples, answers))


def _rounded(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else round(value, 6)


def _matrix(answers: Answers) -> Numbers:
    return q.confusion(answers.truth, answers.predicted, len(answers.labels))


@tools.tool(
    "evaluate_classifier",
    "Evaluate classifier",
    inputs=[ROWS, s.MODEL],
    outputs=[REPORT],
    params=[ANSWER],
)
def evaluate_classifier(
    context: RunContext, rows: Table, model: File, answer_field: str | None
) -> Report:
    """Compare what a classifier predicts with classes that are known.

    For each class: *precision* is the share of the rows with this prediction that are
    right, *recall* the share of the rows of this class that were found, and *F1* the
    harmonic mean of both. Precision is also called user's accuracy, and recall
    producer's accuracy.

    For all rows: *accuracy* is the share that is right; *balanced accuracy* and the *F1
    score* are averages over the classes, so that rare classes count as much as common
    ones; *kappa* is 1 for a perfect model and 0 for one that is as good as chance.

    Use rows that were not used for the training. The log warns if the model has seen
    some. Rows without an answer, or without a value that the model needs, are left out.
    """
    known, estimator = m.load_for(context, model, "classification")
    answers = _answers(context, rows, known, estimator, answer_field)
    matrix = _matrix(answers)
    found = q.classification(matrix)
    table = [
        [
            name,
            _rounded(score.precision),
            _rounded(score.recall),
            _rounded(score.f1),
            score.samples,
            score.predicted,
        ]
        for name, score in zip(answers.labels, q.class_scores(matrix), strict=True)
    ]
    return Report(
        {
            **{name: _rounded(value) for name, value in found.items()},
            "Rows": len(answers.truth),
            "Right": int(np.trace(matrix)),
        },
        [
            ReportTable(
                "Classes",
                ["class", "precision", "recall", "F1", "rows", "predicted rows"],
                table,
            )
        ],
    )


@tools.tool(
    "confusion_matrix",
    "Confusion matrix",
    inputs=[ROWS, s.MODEL],
    outputs=[REPORT],
    params=[
        ANSWER,
        Param(
            "values",
            "choice",
            "rows",
            choices=("rows", "share of the true class", "share of the prediction"),
            help="Numbers of rows, or shares: of the rows of each true class, or of the"
            " rows with each prediction",
        ),
    ],
)
def confusion_matrix(
    context: RunContext,
    rows: Table,
    model: File,
    answer_field: str | None,
    values: str,
) -> Report:
    """Show which classes a classifier takes for others.

    There is a line for each true class and a column for each prediction. The numbers on
    the diagonal are right; the others are mistakes. A second table lists the most
    frequent mistakes.

    Use rows that were not used for the training. Rows without an answer, or without a
    value that the model needs, are left out.
    """
    known, estimator = m.load_for(context, model, "classification")
    answers = _answers(context, rows, known, estimator, answer_field)
    matrix = _matrix(answers)
    below = {
        "rows": None,
        "share of the true class": matrix.sum(axis=1, keepdims=True),
        "share of the prediction": matrix.sum(axis=0, keepdims=True),
    }[values]
    if below is None:
        body: list[list[Any]] = matrix.tolist()
    else:
        whole = np.broadcast_to(below, matrix.shape)
        body = [
            [_rounded(q.ratio(int(a), int(b))) for a, b in zip(*line, strict=True)]
            for line in zip(matrix, whole, strict=True)
        ]
    size = len(answers.labels)
    mistakes = sorted(
        (
            (int(matrix[i, j]), answers.labels[i], answers.labels[j])
            for i in range(size)
            for j in range(size)
            if i != j and matrix[i, j]
        ),
        key=lambda item: -item[0],
    )
    return Report(
        {
            "Accuracy": _rounded(q.classification(matrix)["Accuracy"]),
            "Rows": len(answers.truth),
        },
        [
            ReportTable(
                f"True class (lines) and prediction (columns), {values}",
                ["true class", *answers.labels],
                [
                    [name, *line]
                    for name, line in zip(answers.labels, body, strict=True)
                ],
            ),
            ReportTable(
                "Most frequent mistakes",
                ["true class", "prediction", "rows"],
                [[truth, wrong, count] for count, truth, wrong in mistakes[:20]],
            ),
        ],
    )


@tools.tool(
    "evaluate_regression",
    "Evaluate regression",
    inputs=[ROWS, s.MODEL],
    outputs=[REPORT],
    params=[ANSWER],
)
def evaluate_regression(
    context: RunContext, rows: Table, model: File, answer_field: str | None
) -> Report:
    """Compare what a regression model predicts with numbers that are known.

    The *root mean square error* and the *mean absolute error* are in the unit of the
    predicted number; the first one gives large errors more weight. The *mean error* is
    above 0 if the predictions are too high on average. *R squared* is the share of the
    variation that the model explains: 1 is perfect, 0 is as good as always predicting
    the average, and it is negative for a model that is worse than that.

    Use rows that were not used for the training. The log warns if the model has seen
    some. Rows without an answer, or without a value that the model needs, are left out.
    """
    known, estimator = m.load_for(context, model, "regression")
    answers = _answers(context, rows, known, estimator, answer_field)
    found = q.regression(answers.truth, answers.predicted)
    chosen = np.random.default_rng(0).permutation(len(answers.truth))[:1000]
    return Report(
        {
            **{name: _rounded(value) for name, value in found.items()},
            "Rows": len(answers.truth),
        },
        charts=[
            ReportChart(
                "Prediction by true value",
                "scatter",
                answers.truth[chosen].tolist(),
                {"prediction": answers.predicted[chosen].tolist()},
            )
        ],
    )


@tools.tool(
    "roc_curve",
    "ROC curve",
    inputs=[ROWS, s.MODEL],
    outputs=[REPORT],
    params=[
        Param(
            "positive_class",
            "text",
            "",
            help="The class to look for. If empty: the second one of two classes, or"
            " each class against all others",
        ),
        ANSWER,
    ],
)
def roc_curve(
    context: RunContext,
    rows: Table,
    model: File,
    positive_class: str,
    answer_field: str | None,
) -> Report:
    """Show how many rows of a class are found, and at the price of how many errors.

    A row is taken for the class if its probability is above a threshold. Lowering the
    threshold finds more rows of the class, but also more wrong ones. The curve shows
    the share that was found (up) and the share of the other rows that was wrongly
    taken for the class (right) for every threshold.

    The *area under the curve* is the chance that a row of the class has a higher
    probability than another row: 1 is perfect, 0.5 is as good as guessing. For a single
    class, a table lists thresholds; the best one has the largest difference between
    both shares.

    The model needs probabilities, which support vector classifiers do not have. Use
    rows that were not used for the training.
    """
    known, estimator = m.load_for(context, model, "classification")
    wanted = positive_class.strip()
    if wanted and wanted not in known.classes:
        raise ToolError(
            f'The model does not know the class "{wanted}", but'
            f" {', '.join(known.classes)}"
        )
    names = [wanted] if wanted else list(known.classes)
    if not wanted and len(names) == 2:
        names = names[1:]
    answers = _answers(context, rows, known, estimator, answer_field, shares=True)
    series, table, last = {}, [], None
    steps = np.linspace(0, 1, 51)
    for name in names:
        place = known.classes.index(name)
        truth = answers.truth == place
        if truth.all() or not truth.any():
            context.log(
                f"There are only rows of the class {name}, or none, so it has no curve",
                "warning",
            )
            continue
        last = false, found, limits = curve(truth, answers.shares[:, place])
        # Where the curve goes straight up, the upper end counts.
        highest = [float(np.interp(x, false, found)) for x in steps]
        series[name] = highest
        table.append([name, _rounded(area_below(false, found)), int(truth.sum())])
    if last is None:
        raise ToolError("Rows of the class and other rows are needed")
    report = Report(
        {"Rows": len(answers.truth)},
        [ReportTable("Area under the curve", ["class", "area", "rows"], table)],
        [
            ReportChart(
                "Share that was found, by the share of wrong rows",
                "line",
                [round(float(x), 2) for x in steps],
                series,
            )
        ],
    )
    if len(names) == 1:
        false, found, limits = last
        best = int(np.argmax(found - false))
        report.values["Area under the curve"] = table[0][1]
        report.values["Best threshold"] = _rounded(float(limits[best]))
        picked = np.unique(np.linspace(1, len(limits) - 1, 50).round().astype(int))
        report.tables.append(
            ReportTable(
                "Thresholds",
                ["probability at least", "found", "wrongly found"],
                [
                    [_rounded(float(a[i])) for a in (limits, found, false)]
                    for i in picked
                ],
            )
        )
    return report


def curve(truth: Numbers, scores: Numbers) -> tuple[Numbers, Numbers, Numbers]:
    """Return a ROC curve.

    Args:
        truth: Whether each row is of the class.
        scores: How likely the model finds that.

    Returns:
        The share of other rows and of the class that have at least a score, and these
        scores, from the highest to the lowest. The first point has no rows.
    """
    limits, places = np.unique(-scores, return_inverse=True)
    right = np.bincount(places, truth, len(limits)).cumsum()
    wrong = np.bincount(places, ~truth, len(limits)).cumsum()
    return (
        np.concatenate([[0], wrong / wrong[-1]]),
        np.concatenate([[0], right / right[-1]]),
        np.concatenate([[1], -limits]),
    )


def area_below(x: Numbers, y: Numbers) -> float:
    """Return the area under a line through points."""
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())


# --- training more than once


def _samples_for(
    context: RunContext, samples: Table | None, model: File, *tasks: m.Task
) -> tuple[Model, Numbers | None]:
    """Return a model with samples from a table, or its own ones."""
    known = m.read(model)
    m.check_task(known, *(tasks or ("classification", "regression")))
    if samples is None:
        context.log(f"Using the {len(known.y):,} samples in the model")
        return known, None
    return s.again(context, samples, known)


def _validation_report(model: Model, found: q.Validation, parts: str) -> Report:
    names = list(found.total)
    main, _ = q.main_score(model)
    return Report(
        {
            **{name: _rounded(found.mean(name)) for name in names},
            "Samples": len(model.y),
            "Parts": len(found.parts),
        },
        [
            ReportTable(
                "Scores",
                ["score", "average of the parts", "standard deviation", "all together"],
                [
                    [
                        name,
                        _rounded(found.mean(name)),
                        _rounded(found.deviation(name)),
                        _rounded(found.total[name]),
                    ]
                    for name in names
                ],
            ),
            ReportTable(
                parts,
                ["part", "samples", *names],
                [
                    [i, size, *(_rounded(part[name]) for name in names)]
                    for i, (size, part) in enumerate(
                        zip(found.sizes, found.parts, strict=True), 1
                    )
                ],
            ),
        ],
        [
            ReportChart(
                f"{main} of each part",
                "bar",
                [str(i) for i in range(1, len(found.parts) + 1)],
                {main: [_rounded(part[main]) for part in found.parts]},
            )
        ],
    )


@tools.tool(
    "cross_validation",
    "Cross-validation",
    inputs=[OWN_SAMPLES, s.MODEL],
    outputs=[REPORT],
    params=[PARTS, SEED],
)
def cross_validation(
    context: RunContext,
    samples: Table | None,
    model: File,
    parts: int,
    seed: int | None,
) -> Report:
    """Measure how good a kind of model is, with every sample as a test once.

    The samples are split into parts at random. For each part, a new model with the same
    settings and fields is trained on the others and predicts this one. That uses all
    samples and shows how much the quality depends on chance. Filling gaps and scaling
    are learned without the part that is tested.

    See "Evaluate classifier" and "Evaluate regression" for the meaning of the scores.
    Each class needs at least as many samples as there are parts.

    If samples that are near each other are alike, the result is too good; use "Spatial
    cross-validation".
    """
    seed = random_seed(context, seed)
    known, _ = _samples_for(context, samples, model)
    context.progress(0.05)
    folds = q.folds(known, parts, seed)
    found = q.cross_validate(context, known, folds, progress=context.progress)
    return _validation_report(known, found, "Parts")


@tools.tool(
    "spatial_cross_validation",
    "Spatial cross-validation",
    inputs=[
        Port("samples", "vector", help="Layer with the fields and the known answers"),
        s.MODEL,
    ],
    outputs=[REPORT],
    params=[
        Param(
            "size",
            "number",
            1000,
            minimum=0.001,
            help="Metres; width of the squares that stay together. Choose it larger"
            " than the distance over which samples are alike",
        ),
        PARTS,
        SEED,
    ],
)
def spatial_cross_validation(
    context: RunContext,
    samples: Vector,
    model: File,
    size: float,
    parts: int,
    seed: int | None,
) -> Report:
    """Measure how good a kind of model is at places where there are no samples.

    Samples that are close to each other are often alike, so a model that has seen the
    neighbours of a sample finds it easy. Here the layer is covered with squares, and
    all samples in a square, by their centre, are in the same part. For each part, a new
    model with the same settings is trained on the other parts and predicts this one.

    The result is usually worse than that of an ordinary cross-validation, but closer to
    the truth for a map. If both are about the same, places do not matter.
    """
    seed = random_seed(context, seed)
    known, fids = _samples_for(context, samples, model)
    placed, groups = s.areas(context, samples, size)
    place = np.searchsorted(placed, fids).clip(0, len(placed) - 1)
    located = placed[place] == fids
    if not located.all():
        context.log(
            f"{int((~located).sum()):,} samples without a geometry are left out",
            "warning",
        )
        known = s.chosen(known, np.flatnonzero(located))
        if known.classes and len(np.unique(known.y)) < len(known.classes):
            raise ToolError("A class has only samples without a geometry")
    own = groups[place[located]]
    folds = q.folds(known, parts, seed, own)
    context.log(f"{len(np.unique(own)):,} squares with samples")
    found = q.cross_validate(context, known, folds, progress=context.progress)
    return _validation_report(known, found, "Parts, each with whole squares")


@tools.tool(
    "learning_curve",
    "Learning curve",
    inputs=[OWN_SAMPLES, s.MODEL],
    outputs=[REPORT],
    params=[
        Param(
            "steps",
            "integer",
            5,
            minimum=2,
            maximum=20,
            help="How many sizes to try, up to all samples",
        ),
        PARTS,
        SEED,
    ],
)
def learning_curve(
    context: RunContext,
    samples: Table | None,
    model: File,
    steps: int,
    parts: int,
    seed: int | None,
) -> Report:
    """Find out whether more samples would make a model better.

    New models with the same settings are trained on a growing share of the samples,
    chosen at random, and tested as in a cross-validation. If the score for new samples
    is still getting better at the end, collect more. If it is not, and both curves are
    close to each other, other fields or another kind of model may help. A large gap
    between the curves means that the model learns the samples by heart: make it
    simpler, or collect more.

    The score is F1 for classes (higher is better) and the root mean square error for
    numbers (lower is better).
    """
    seed = random_seed(context, seed)
    known, _ = _samples_for(context, samples, model)
    folds = q.folds(known, parts, seed)
    name, _ = q.main_score(known)
    everything = np.arange(len(known.y))
    random = np.random.default_rng(seed % m.SEEDS)
    found: dict[int, list[tuple[float, float]]] = {i: [] for i in range(steps)}
    sizes: dict[int, list[int]] = {i: [] for i in range(steps)}
    for number, test in enumerate(folds):
        learn = random.permutation(np.setdiff1d(everything, test))
        for step in range(steps):
            context.progress((number + step / steps) / len(folds))
            part = learn[: math.ceil(len(learn) * (step + 1) / steps)]
            if known.classes and len(np.unique(known.y[part])) < 2:
                continue
            try:
                estimator = m.train(
                    m.untrained(known), known.samples[part], known.y[part]
                )
            except ToolError as exc:
                if step == steps - 1:
                    raise
                context.log(f"{len(part):,} samples are too few: {exc}", "warning")
                continue
            scores = [
                q.scores(
                    known,
                    known.y[rows],
                    m.predict(estimator, known.samples[rows], context),
                )[name]
                for rows in (part, test)
            ]
            found[step].append((scores[0] or 0.0, scores[1] or 0.0))
            sizes[step].append(len(part))
    lines = [
        [
            round(float(np.mean(sizes[i]))),
            *(_rounded(float(v)) for v in np.mean(found[i], axis=0)),
        ]
        for i in range(steps)
        if found[i]
    ]
    columns = ["samples for training", "seen samples", "new samples"]
    return Report(
        {"Score": name, "Samples": len(known.y)},
        [ReportTable(name, columns, lines)],
        [
            ReportChart(
                f"{name} by the number of samples",
                "line",
                [line[0] for line in lines],
                {
                    label: [line[i] for line in lines]
                    for i, label in enumerate(columns[1:], 1)
                },
            )
        ],
    )


CANDIDATES: dict[str, dict[str, tuple[Any, ...]]] = {
    "random_forest_classifier": {
        "trees": (100, 200),
        "max_depth": (None, 5, 10, 20),
        "min_leaf": (1, 2, 5, 10, 20),
        "balanced": (False, True),
    },
    "gradient_boosting_classifier": {
        "rounds": (50, 100, 200, 400),
        "learning_rate": (0.03, 0.1, 0.3),
        "max_leaves": (7, 15, 31, 63),
        "min_leaf": (2, 5, 10, 20, 50),
        "balanced": (False, True),
    },
    "decision_tree_classifier": {
        "max_depth": (2, 3, 4, 6, 8, 12, 20),
        "min_leaf": (1, 2, 5, 10, 20),
        "balanced": (False, True),
    },
    "support_vector_classifier": {
        "kernel": ("curved", "straight", "polynomial"),
        "penalty": (0.01, 0.1, 1.0, 10.0, 100.0),
        "balanced": (False, True),
    },
    "nearest_neighbour_classifier": {
        "neighbours": (1, 3, 5, 9, 15, 25, 50),
        "closer_counts_more": (False, True),
    },
    "logistic_regression": {
        "strength": (0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
        "balanced": (False, True),
    },
    "naive_bayes_classifier": {"equal_classes": (False, True)},
    "neural_network_classifier": {
        "layers": ("20", "50", "100", "50, 25", "100, 50"),
        "strength": (0.1, 1.0, 10.0, 100.0, 1000.0),
        "iterations": (300, 1000),
    },
    "text_classifier": {
        "parts": ("words", "letters"),
        "strength": (0.01, 0.1, 1.0, 10.0),
        "balanced": (False, True),
    },
    "voting_classifier": {"vote": ("probabilities", "classes")},
    "linear_regression": {
        "method": ("ridge", "lasso", "both"),
        "strength": (0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
    },
    "support_vector_regression": {
        "kernel": ("curved", "straight", "polynomial"),
        "penalty": (0.1, 1.0, 10.0, 100.0),
        "tolerance": (0.01, 0.1, 0.3),
    },
    "quantile_regression": {"strength": (0.0, 0.001, 0.01, 0.1)},
}
"""Settings that are worth a try, by kind of model."""
for _kind, _like, _skip in (
    ("extra_trees_classifier", "random_forest_classifier", ()),
    ("random_forest_regression", "random_forest_classifier", ("balanced",)),
    ("gradient_boosting_regression", "gradient_boosting_classifier", ("balanced",)),
    ("neural_network_regression", "neural_network_classifier", ()),
):
    CANDIDATES[_kind] = {
        name: values for name, values in CANDIDATES[_like].items() if name not in _skip
    }


def trials(recipe: Recipe, count: int, seed: int) -> list[Recipe]:
    """Choose settings to try: those of the model first, then others at random."""
    space = CANDIDATES[recipe.kind]
    size = math.prod(len(values) for values in space.values())
    everything = [dict(recipe.settings)]
    random = np.random.default_rng(seed)
    for place in random.permutation(size):
        if len(everything) > count:
            break
        settings = dict(recipe.settings)
        rest = int(place)
        for name, values in space.items():
            rest, i = divmod(rest, len(values))
            settings[name] = values[i]
        if settings not in everything:
            everything.append(settings)
    return [
        dataclasses.replace(recipe, settings=settings)
        for settings in everything[: count + 1]
    ]


@tools.tool(
    "tune_model_settings",
    "Tune model settings",
    inputs=[OWN_SAMPLES, s.MODEL],
    outputs=[s.MODEL_RESULT, Port("trials", "report")],
    params=[
        Param(
            "tries",
            "integer",
            15,
            minimum=1,
            maximum=100,
            help="How many other settings to try; each means training a model for every"
            " part",
        ),
        PARTS,
        SEED,
    ],
)
def tune_model_settings(
    context: RunContext,
    samples: Table | None,
    model: File,
    tries: int,
    parts: int,
    seed: int | None,
) -> dict[str, Any]:
    """Try other settings for a model, and train it with the best ones.

    The settings are chosen at random from a list of sensible values for this kind of
    model. Each choice is tested with the same cross-validation, by its F1 score for
    classes or its root mean square error for numbers. The settings that the model has
    already are tried too, so that the result is never worse in this test. A report
    lists all choices, the best first.

    The best score is a little too good, because the best of many was chosen by chance
    as well. Test the new model with other samples. A Gaussian process finds its
    settings by itself, so there is nothing to try.
    """
    seed = random_seed(context, seed)
    known, _ = _samples_for(context, samples, model)
    if known.recipe.kind not in CANDIDATES:
        raise ToolError(f"There are no settings to try for a {known.kind.name}")
    if known.recipe.kind == "voting_classifier" and any(
        r.kind == "support_vector_classifier" for r in known.members
    ):
        raise ToolError(
            "The models can only vote with classes, so there is nothing to try"
        )
    folds = q.folds(known, parts, seed)
    name, higher = q.main_score(known)
    recipes = trials(known.recipe, tries, seed % m.SEEDS)
    found: list[tuple[float, float | None, Recipe]] = []
    for number, recipe in enumerate(recipes):
        context.progress(0.9 * number / len(recipes))
        try:
            m.check_effort(dataclasses.replace(known, recipe=recipe))
            result = q.cross_validate(context, known, folds, recipe=recipe)
        except ToolError as exc:
            context.check_cancelled()
            if not number:
                raise
            context.log(f"{_settings_text(recipe)}: {exc}", "warning")
            continue
        score = result.mean(name)
        if score is not None:
            found.append((score, result.deviation(name), recipe))
    # Of equal scores, the first one wins: the settings that the model had.
    found.sort(key=lambda item: -item[0] if higher else item[0])
    score, _, best = found[0]
    context.log(f"Best settings: {_settings_text(best)}; {name} {score:.4g}")
    quality = {f"{name} in cross-validation": score}
    result = dataclasses.replace(known, recipe=best, quality=quality)
    estimator = m.train(m.untrained(result), result.samples, result.y)
    file = save(context, result, estimator, f"{known.target} {known.kind.name} tuned")
    report = Report(
        {name: _rounded(score), "Settings": _settings_text(best)},
        [
            ReportTable(
                "Tried settings, the best first",
                [name, "standard deviation", *CANDIDATES[best.kind]],
                [
                    [
                        _rounded(value),
                        _rounded(spread),
                        *(r.settings[key] for key in CANDIDATES[best.kind]),
                    ]
                    for value, spread, r in found
                ],
            )
        ],
    )
    return {"result": file, "trials": report}


def _settings_text(recipe: Recipe) -> str:
    return ", ".join(f"{key} = {value}" for key, value in recipe.settings.items())


@tools.tool(
    "compare_models",
    "Compare models",
    inputs=[
        Port("samples", "table", help="Table or layer with the known answers"),
        Port("models", "model", many=True, help="Two or more models to compare"),
    ],
    outputs=[REPORT],
    params=[PARTS, SEED],
)
def compare_models(
    context: RunContext,
    samples: Table,
    models: Sequence[File],
    parts: int,
    seed: int | None,
) -> Report:
    """Test several models in the same way, to choose the best one.

    New models with the settings and fields of each are trained and tested with the same
    parts of the samples, as in "Cross-validation". Only samples with values in the
    fields of all models are used, so that the comparison is fair. All models must
    predict the same field, but can learn from other fields.

    A difference that is smaller than the standard deviation between the parts may be
    chance; then take the simpler model.
    """
    if not 2 <= len(models) <= 20:
        raise ToolError("Choose 2 to 20 models")
    seed = random_seed(context, seed)
    found = [_samples_for(context, samples, file) for file in models]
    first = found[0][0]
    for file, (model, _) in zip(models, found, strict=True):
        if (model.target, model.kind.task) != (first.target, first.kind.task):
            raise ToolError(
                f"{file.name} does not predict the same field in the same way as"
                f" {models[0].name}"
            )
    common = set.intersection(*(set(_ids(fids)) for _, fids in found))
    aligned = []
    for model, fids in found:
        places = np.array(
            [i for i, fid in enumerate(_ids(fids)) if fid in common], np.int64
        )
        aligned.append(s.chosen(model, places))
    first = aligned[0]
    if not len(first.y) or (
        first.classes and len(np.unique(first.y)) < len(first.classes)
    ):
        raise ToolError(
            "Too few samples have values in the fields of all models; compare models"
            " with the same fields"
        )
    folds = q.folds(first, parts, seed)
    results = []
    for number, model in enumerate(aligned):
        context.progress(0.05 + 0.95 * number / len(aligned))
        results.append(q.cross_validate(context, model, folds))
    name, higher = q.main_score(first)
    order = sorted(
        range(len(models)),
        key=lambda i: (results[i].mean(name) or 0) * (-1 if higher else 1),
    )
    names = list(results[0].total)
    return Report(
        {"Best model": models[order[0]].name, "Samples": len(first.y)},
        [
            ReportTable(
                f"Average scores, the best {name} first",
                ["model", *names, f"standard deviation of {name}"],
                [
                    [
                        models[i].name,
                        *(_rounded(results[i].mean(n)) for n in names),
                        _rounded(results[i].deviation(name)),
                    ]
                    for i in order
                ],
            )
        ],
        [
            ReportChart(
                name,
                "bar",
                [models[i].name for i in order],
                {name: [_rounded(results[i].mean(name)) for i in order]},
            )
        ],
    )


def _ids(fids: Numbers | None) -> list[int]:
    return [] if fids is None else fids.tolist()


# --- what a model reacts to


@tools.tool(
    "feature_importance",
    "Feature importance",
    inputs=[OWN_SAMPLES, s.MODEL],
    outputs=[REPORT],
    params=[
        Param(
            "repeats",
            "integer",
            5,
            minimum=1,
            maximum=50,
            help="How often to shuffle each field",
        ),
        SEED,
    ],
)
def feature_importance(
    context: RunContext,
    samples: Table | None,
    model: File,
    repeats: int,
    seed: int | None,
) -> Report:
    """Find out which fields a model needs for good predictions.

    The values of one field are shuffled between the rows, so that they mean nothing any
    more. The importance is how much worse the model gets by that: how much the accuracy
    falls for classes, or the root mean square error grows for numbers. About 0 means
    that the model does not need the field.

    If two fields say the same, the model can use the other one, and both look less
    important than they are. Use samples that the model has not seen, or fields that it
    learned by heart look important. At most 10,000 rows are used.
    """
    seed = random_seed(context, seed)
    known, estimator = m.load_for(context, model, "classification", "regression")
    if known.kind.text:
        raise ToolError("A text classifier has only one field")
    x, truth = _known_rows(context, samples, known, 10_000)
    name = "Accuracy" if known.classes else "Root mean square error"
    sign = 1 if known.classes else -1

    def score(values: Numbers) -> float:
        predicted = m.predict(estimator, values, context)
        return q.scores(known, truth, predicted)[name] or 0.0

    base = score(x)
    random = np.random.default_rng(seed % m.SEEDS)
    lines = []
    for column, field in enumerate(known.names):
        context.progress(column / len(known.names))
        losses = []
        for _ in range(repeats):
            changed = x.copy()
            changed[:, column] = random.permutation(changed[:, column])
            losses.append(sign * (base - score(changed)))
        deviation = float(np.std(losses, ddof=1)) if repeats > 1 else None
        lines.append([field, _rounded(float(np.mean(losses))), _rounded(deviation)])
    lines.sort(key=lambda line: -line[1])
    what = "loss of accuracy" if known.classes else "growth of the error"
    return Report(
        {name: _rounded(base), "Rows": len(truth)},
        [ReportTable("Fields", ["field", what, "standard deviation"], lines)],
        [
            ReportChart(
                f"Importance: {what}",
                "bar",
                [line[0] for line in lines],
                {what: [line[1] for line in lines]},
            )
        ],
    )


def _known_rows(
    context: RunContext, samples: Table | None, model: Model, limit: int
) -> tuple[Numbers, Numbers]:
    """Return inputs and answers for a trained model, from a table or its samples."""
    if samples is None:
        context.log(
            "Using the samples that the model learned from; other samples give a more"
            " honest result",
            "warning",
        )
        x, y = model.x, model.y
    else:
        rows = Rows(context, samples)
        s.check_fields(rows, model, [model.target])
        labels = s.Labels(model.classes, model.class_type) if model.classes else None
        read = s.read_training(
            rows,
            model.inputs,
            model.target,
            labels,
            missing=model.missing,
            limit=limit,
            seed=model.recipe.seed,
        )
        good = m.usable(model, read.x)
        x, y = read.x[good], read.y[good]
    if len(y) > limit:
        chosen = np.sort(np.random.default_rng(0).permutation(len(y))[:limit])
        x, y = x[chosen], y[chosen]
    if not len(y):
        raise ToolError("No row can be used: the model knows none of the categories")
    return x, y


@tools.tool(
    "partial_dependence",
    "Partial dependence",
    inputs=[OWN_SAMPLES, s.MODEL],
    outputs=[REPORT],
    params=[
        Param("field", "field", help="One of the fields that the model learned from"),
        Param(
            "steps",
            "integer",
            20,
            minimum=2,
            maximum=100,
            help="How many values of the field to try; categories are all tried",
        ),
    ],
)
def partial_dependence(
    context: RunContext, samples: Table | None, model: File, field: str, steps: int
) -> Report:
    """Show how the prediction changes with one field, if nothing else changes.

    The field gets the same value in all rows, and the predictions are averaged. This is
    repeated for values from the lowest to the highest in the rows. For classes, the
    result is the average probability of each class, or the share of the rows that get
    it, if the model has no probabilities.

    Do not trust the curve if the field is closely related to others: it then includes
    combinations that never occur. At most 2,000 rows are used.
    """
    known, estimator = m.load_for(context, model, "classification", "regression")
    if known.kind.text:
        raise ToolError("A text classifier has only one field")
    if field not in known.names:
        raise ToolError(
            f'The model does not use the field "{field}", but {", ".join(known.names)}'
        )
    if samples is None:
        x = known.x
    else:
        rows = Rows(context, samples)
        x = np.concatenate(
            [b.samples[b.good] for b in s.read_batches(rows, known)]
            or [np.empty((0, len(known.inputs)))]
        )
    if not len(x):
        raise ToolError("No row has values in the fields that the model needs")
    x = x[np.random.default_rng(0).permutation(len(x))[:_COMPARED]]
    column = known.names.index(field)
    about = known.inputs[column]
    own = x[:, column][~np.isnan(x[:, column])]
    if not len(own):
        raise ToolError(f'"{field}" is empty in all rows')
    if about.kind == "category":
        values: Numbers = np.arange(len(about.categories))
        labels: list[Any] = list(about.categories)
    elif about.kind == "boolean":
        values, labels = np.array([0, 1]), ["no", "yes"]
    else:
        values = np.unique(np.linspace(own.min(), own.max(), steps))
        labels = [_rounded(float(v)) for v in values]
    names = list(known.classes) or [known.target]
    result = []
    for number, value in enumerate(values):
        context.progress(number / len(values))
        changed = x.copy()
        changed[:, column] = value
        result.append(_average(known, estimator, changed, context))
    data = np.array(result)
    return Report(
        {"Field": field, "Rows": len(x)},
        [
            ReportTable(
                "Average prediction",
                [field, *names],
                [
                    [label, *(_rounded(float(v)) for v in line)]
                    for label, line in zip(labels, data, strict=True)
                ],
            )
        ],
        [
            ReportChart(
                f"Average prediction by {field}",
                "bar" if about.kind in ("category", "boolean") else "line",
                labels,
                {
                    name: [_rounded(float(v)) for v in data[:, i]]
                    for i, name in enumerate(names)
                },
            )
        ],
    )


def _average(model: Model, estimator: Any, x: Numbers, context: RunContext) -> Numbers:
    if not model.classes:
        return np.array([m.predict(estimator, x, context).mean()])
    if m.has_probabilities(estimator):
        return m.probabilities(model, estimator, x, context).mean(axis=0)
    places = m.predict(estimator, x, context).astype(np.int64)
    return np.bincount(places, minlength=len(model.classes)) / len(x)


@tools.tool(
    "map_of_prediction_errors",
    "Map of prediction errors",
    inputs=[LAYER, s.MODEL],
    outputs=[Port("result", "vector")],
    params=[ANSWER],
)
def map_of_prediction_errors(
    context: RunContext, layer: Vector, model: File, answer_field: str | None
) -> Table:
    """Show on the map where a model is right and where it is wrong.

    Every feature gets the field ``predicted``. For a regression, ``error`` is the
    prediction minus the true value, so it is above 0 where the model is too high. For a
    classifier, ``correct`` says yes or no. Fields stay empty where the answer, or a
    value that the model needs, is missing.

    Errors that form groups mean that the model misses something that depends on the
    place. "Global Moran's I" tests whether the errors are grouped.
    """
    known, estimator = m.load_for(context, model, "classification", "regression")
    t = Rows(context, layer)
    field = answer_field or known.target
    s.check_fields(t, known, [field])
    answer = s.text_value(t, field) if known.classes else s.number_value(t, field)
    classes = s.typed_classes(known)
    fields: list[Field] = (
        [("predicted", s.CLASS_TYPES[known.class_type]), ("correct", "boolean")]
        if classes
        else [("predicted", "double precision"), ("error", "double precision")]
    )

    def compared() -> Iterator[tuple[Any, ...]]:
        for batch in s.read_batches(t, known, [answer]):
            truth = itertools.compress(batch.extra[0], batch.good)
            values = m.predict(estimator, batch.samples[batch.good], context).tolist()
            for fid, value, wanted in zip(
                batch.fids[batch.good].tolist(), values, truth, strict=True
            ):
                if classes:
                    place = int(value)
                    right = known.classes[place] == wanted
                    yield fid, classes[place], None if wanted is None else right
                else:
                    yield fid, value, None if wanted is None else value - wanted
            context.progress(0.9 * batch.fraction)

    return add_fields(
        t.ws, context, layer, fields, compared(), name=f"{layer.name} errors"
    )
