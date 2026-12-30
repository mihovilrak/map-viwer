"""How good predictions are: scores, and splitting samples to measure them."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from mapviewer.context import RunContext
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library._models import Model, Numbers, Recipe


def ratio(above: float, below: float) -> float | None:
    """Divide, or return ``None`` where that has no meaning."""
    return float(above / below) if below else None


def confusion(truth: Numbers, predicted: Numbers, size: int) -> Numbers:
    """Count samples by true class (rows) and predicted class (columns)."""
    places = np.asarray(truth, np.int64) * size + np.asarray(predicted, np.int64)
    return np.bincount(places, minlength=size * size).reshape(size, size)


@dataclasses.dataclass(slots=True, frozen=True)
class ClassScore:
    """Quality for one class; ``None`` if it cannot be calculated.

    Attributes:
        samples: Samples that are of this class.
        predicted: Samples that were given this class.
        precision: Share of those with this prediction that are right.
        recall: Share of this class that was found.
        f1: Harmonic mean of both.
    """

    samples: int
    predicted: int
    precision: float | None
    recall: float | None
    f1: float | None


def class_scores(matrix: Numbers) -> list[ClassScore]:
    """Return the quality of each class from a confusion matrix."""
    result = []
    for i in range(len(matrix)):
        right = int(matrix[i, i])
        samples, predicted = int(matrix[i].sum()), int(matrix[:, i].sum())
        result.append(
            ClassScore(
                samples,
                predicted,
                ratio(right, predicted),
                ratio(right, samples),
                ratio(2 * right, samples + predicted),
            )
        )
    return result


def classification(matrix: Numbers) -> dict[str, float | None]:
    """Return the quality of a whole classification from a confusion matrix.

    Classes without samples do not count in the averages.
    """
    total = int(matrix.sum())
    accuracy = ratio(int(np.trace(matrix)), total)
    found = [s for s in class_scores(matrix) if s.samples]
    chance = float((matrix.sum(axis=0) @ matrix.sum(axis=1)) / max(1, total) ** 2)
    return {
        "Accuracy": accuracy,
        "Balanced accuracy": ratio(sum(s.recall or 0 for s in found), len(found)),
        "F1 score": ratio(sum(s.f1 or 0 for s in found), len(found)),
        "Kappa": None if accuracy is None else ratio(accuracy - chance, 1 - chance),
    }


def regression(truth: Numbers, predicted: Numbers) -> dict[str, float | None]:
    """Return the quality of predicted numbers."""
    error = np.asarray(predicted, float) - truth
    # The mean of equal numbers can differ from them in the last digit.
    around = 0.0 if np.ptp(truth) == 0 else float(((truth - truth.mean()) ** 2).sum())
    return {
        "Root mean square error": math.sqrt(float((error**2).mean())),
        "Mean absolute error": float(np.abs(error).mean()),
        "Mean error": float(error.mean()),
        "Largest error": float(np.abs(error).max()),
        "R squared": 1 - float((error**2).sum()) / around if around else None,
    }


def scores(model: Model, truth: Numbers, predicted: Numbers) -> dict[str, float | None]:
    """Return the quality of predictions of a model."""
    if model.classes:
        return classification(confusion(truth, predicted, len(model.classes)))
    return regression(truth, predicted)


def main_score(model: Model) -> tuple[str, bool]:
    """Return the score to compare models with, and whether higher is better."""
    return ("F1 score", True) if model.classes else ("Root mean square error", False)


# --- splitting samples


def _class_count(model: Model) -> Numbers:
    return np.bincount(model.y, minlength=len(model.classes))


def test_part(model: Model, share: float, seed: int) -> Numbers:
    """Choose samples for a test: from each class its share, but never all."""
    random = np.random.default_rng(seed % m.SEEDS)
    groups = (
        [np.flatnonzero(model.y == i) for i in range(len(model.classes))]
        if model.classes
        else [np.arange(len(model.y))]
    )
    parts = []
    for rows in groups:
        count = min(len(rows) - 1, math.floor(share * len(rows) + 0.5))
        parts.append(random.permutation(rows)[: max(0, count)])
    return np.sort(np.concatenate(parts))


def hold_out(context: RunContext, model: Model, share: float) -> dict[str, float]:
    """Train on a part of the samples and measure the quality with the rest."""
    chosen = test_part(model, share, model.recipe.seed)
    rest = np.setdiff1d(np.arange(len(model.y)), chosen)
    classes = len(np.unique(model.y[chosen]))
    if not len(chosen) or (model.classes and classes < 2):
        context.log(
            "There are too few samples to test the model with a part of them",
            "warning",
        )
        return {}
    try:
        predicted = _predicted(context, model, None, rest, chosen)
    except ToolError as exc:
        context.check_cancelled()
        context.log(f"The model could not be tested: {exc}", "warning")
        return {}
    found = scores(model, model.y[chosen], predicted)
    quality = {name: value for name, value in found.items() if value is not None}
    listed = ", ".join(f"{name} {value:.4g}" for name, value in quality.items())
    context.log(
        f"Test with {len(chosen):,} samples that were not used for learning: {listed}"
    )
    return {**quality, "Test samples": len(chosen)}


def _predicted(
    context: RunContext,
    model: Model,
    recipe: Recipe | None,
    learn: Numbers,
    test: Numbers,
) -> Numbers:
    samples = model.samples
    estimator = m.train(m.untrained(model, recipe), samples[learn], model.y[learn])
    return m.predict(estimator, samples[test], context)


def balanced_groups(groups: Numbers, parts: int, seed: int) -> Numbers:
    """Put whole groups into parts with about the same number of samples.

    Args:
        groups: Group of each sample.
        parts: Number of parts.
        seed: Decides between groups of the same size.

    Returns:
        The part of each sample, from 0.

    Raises:
        ToolError: If there are fewer groups than parts.
    """
    _, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if len(sizes) < parts:
        raise ToolError(
            f"The samples are in only {len(sizes)} areas, which is too few for"
            f" {parts} parts; choose smaller areas or fewer parts"
        )
    chance = np.random.default_rng(seed % m.SEEDS).random(len(sizes))
    filled = np.zeros(parts, np.int64)
    part_of = np.zeros(len(sizes), np.int64)
    # The largest groups first, each to the part that has the fewest samples.
    for group in np.lexsort((chance, -sizes)):
        part = int(filled.argmin())
        part_of[group] = part
        filled[part] += sizes[group]
    return part_of[inverse]


def folds(
    model: Model, count: int, seed: int, groups: Numbers | None = None
) -> list[Numbers]:
    """Split the samples into parts for cross-validation.

    Args:
        model: Has the samples.
        count: Number of parts.
        seed: The same number gives the same parts.
        groups: Keep samples of the same group in the same part.

    Raises:
        ToolError: If there are too few samples.
    """
    if groups is not None:
        part = balanced_groups(groups, count, seed)
        return [np.flatnonzero(part == i) for i in range(count)]
    if len(model.y) < count:
        raise ToolError(
            f"{len(model.y)} samples are too few for {count} parts; choose fewer parts"
        )
    if not model.classes:
        splitter = KFold(count, shuffle=True, random_state=seed % m.SEEDS)
        return [test for _, test in splitter.split(model.y)]
    sizes = _class_count(model)
    if sizes.min() < count:
        rare = int(sizes.argmin())
        raise ToolError(
            f'The class "{model.classes[rare]}" has only {sizes[rare]} samples, which'
            f" is too few for {count} parts; choose fewer parts or leave the class out"
        )
    stratified = StratifiedKFold(count, shuffle=True, random_state=seed % m.SEEDS)
    return [test for _, test in stratified.split(model.y, model.y)]


@dataclasses.dataclass(slots=True, frozen=True)
class Validation:
    """What a cross-validation found.

    Attributes:
        predicted: Prediction for each sample by a model that did not see it.
        parts: Scores of each part.
        sizes: Samples in each part.
        total: Scores of all predictions together.
    """

    predicted: Numbers
    parts: list[dict[str, float | None]]
    sizes: list[int]
    total: dict[str, float | None]

    def mean(self, name: str) -> float | None:
        """Return the average of a score over the parts."""
        values = self.values(name)
        return float(np.mean(values)) if values else None

    def deviation(self, name: str) -> float | None:
        """Return the standard deviation of a score between the parts."""
        values = self.values(name)
        return float(np.std(values, ddof=1)) if len(values) > 1 else None

    def values(self, name: str) -> list[float]:
        """Return a score of each part that has one."""
        return [v for part in self.parts if (v := part[name]) is not None]


def cross_validate(
    context: RunContext,
    model: Model,
    parts: Sequence[Numbers],
    *,
    recipe: Recipe | None = None,
    progress: Callable[[float], None] | None = None,
) -> Validation:
    """Predict each part with a model that was trained on the others.

    Args:
        context: Stops the work if the run is cancelled.
        model: Has the samples, and the recipe if none is given.
        parts: See :func:`folds`.
        recipe: Kind of model and settings to test.
        progress: Called with the share that is done.
    """
    predicted = np.zeros(len(model.y))
    found = []
    everything = np.arange(len(model.y))
    for number, test in enumerate(parts, 1):
        context.check_cancelled()
        learn = np.setdiff1d(everything, test)
        if model.classes and len(np.unique(model.y[learn])) < 2:
            raise ToolError(
                f"Without part {number} there are only samples of one class left;"
                " choose fewer parts or smaller areas"
            )
        predicted[test] = _predicted(context, model, recipe, learn, test)
        found.append(scores(model, model.y[test], predicted[test]))
        if progress is not None:
            progress(number / len(parts))
    return Validation(
        predicted, found, [len(p) for p in parts], scores(model, model.y, predicted)
    )
