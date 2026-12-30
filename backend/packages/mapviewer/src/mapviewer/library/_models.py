"""Trained models: how they are stored, read and used. Needs scikit-learn.

Files of Python objects (pickle, joblib) can run code when they are opened, and users
upload model files. So a model file never holds a trained object. It is a zip archive
with the recipe (kind of model, settings, seed) and the prepared training samples. Using
a model means training it again with these, which gives the same model. The last few
models are kept in memory.

A file is not trusted: its size, names, types, shapes and values are all checked, and
the settings go through the same checks as those that a user types.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import datetime
import hashlib
import io
import json
import math
import threading
import warnings
import zipfile
import zlib
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import sklearn
import threadpoolctl
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LogisticRegression,
    QuantileRegressor,
    Ridge,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

from mapviewer.context import RunContext
from mapviewer.data import File
from mapviewer.errors import ToolError
from mapviewer.files import MODEL_SUFFIX
from mapviewer.postgis import Workspace
from mapviewer.tools import Param

Numbers = np.ndarray[Any, np.dtype[Any]]
Task = Literal["classification", "regression", "forecast"]
Missing = Literal["leave out", "fill in"]

FORMAT = 1
"""Version of the file format."""
SUFFIX = MODEL_SUFFIX

MAX_ROWS = 50_000
"""Most training samples that are used and stored."""
MAX_INPUTS = 200
MAX_CLASSES = 100
MAX_CATEGORIES = 100
"""Most different values of a field with categories."""
MAX_TEXT = 20_000_000
"""Most bytes of all texts of a text classifier."""
MAX_NAME = 200
MAX_MEMBERS = 10
LARGEST = 1e30
"""Numbers further from 0 are taken for missing values."""

JOBS = 2
"""Processors used at the same time, so that a run does not block the server."""
CHUNK = 20_000
"""Rows that are predicted at once."""
SEEDS = 2**32

_MAX_FILE = 100 * 1024**2
_MAX_JSON = 4 * 1024**2
_MAX_CELLS = 5_000_000
_MAX_COLUMNS = 2000
_MAX_SPLIT = 40_000_000
"""Most columns, and numbers, after each category got a column of its own."""
_MAX_MEMORY = 1.5e9
_KEPT = 3
_KEPT_MEMORY = 5e8
_INPUT_KINDS = ("number", "boolean", "date", "category", "text")
_CLASS_TYPES = ("text", "bigint", "double precision", "boolean")


# --- kinds of models


@dataclasses.dataclass(slots=True, frozen=True)
class Kind:
    """A kind of model from the fixed list that files can name.

    Attributes:
        id: Identifier in the file.
        name: Name for the user.
        task: What it predicts.
        params: Its settings; a training tool has the same ones.
        build: Makes the untrained estimator from the settings and the seed.
        scale: Whether the inputs have to have the same spread.
        max_rows: Most samples that it can handle in a reasonable time.
        text: Whether it reads one text field instead of numbers.
    """

    id: str
    name: str
    task: Task
    params: tuple[Param, ...]
    build: Callable[[Mapping[str, Any], int], Any]
    scale: bool = False
    max_rows: int = MAX_ROWS
    text: bool = False

    def check(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        """Return settings in their proper types.

        Raises:
            ToolError: If one is unknown, missing or not allowed.
        """
        names = {p.name for p in self.params}
        if settings.keys() != names:
            wrong = sorted(settings.keys() ^ names)
            raise ToolError(f"unknown or missing settings: {', '.join(wrong)}")
        return {p.name: p.check(settings[p.name]) for p in self.params}


TREES = Param(
    "trees",
    "integer",
    100,
    minimum=1,
    maximum=500,
    help="How many trees to grow; more are slower, and rarely better above 200",
)
DEPTH = Param(
    "max_depth",
    "integer",
    None,
    minimum=1,
    maximum=100,
    help="Most questions from the top of a tree to its end; no limit if empty",
)
LEAF = Param(
    "min_leaf",
    "integer",
    1,
    minimum=1,
    maximum=10_000,
    help="Fewest samples at the end of a branch; more give a simpler model",
)
BALANCED = Param(
    "balanced",
    "boolean",
    False,
    help="Give rare classes the same weight as common ones",
)
STRENGTH = Param(
    "strength",
    "number",
    1,
    minimum=1e-6,
    maximum=1e6,
    help="How simple the model has to stay; more is simpler",
)
ITERATIONS = Param(
    "iterations",
    "integer",
    300,
    minimum=1,
    maximum=2000,
    help="Most times that the network sees all samples",
)
LAYERS = Param(
    "layers",
    "text",
    "50",
    help="Neurons of each hidden layer, separated by commas, such as 50 or 60, 30;"
    " at most 3 layers of 200",
)
_BOOSTING = (
    Param(
        "rounds",
        "integer",
        100,
        minimum=1,
        maximum=1000,
        help="How many small trees to add; each corrects the ones before",
    ),
    Param(
        "learning_rate",
        "number",
        0.1,
        minimum=0.001,
        maximum=1,
        help="Share of each correction; a lower one needs more rounds",
    ),
    Param(
        "max_leaves",
        "integer",
        31,
        minimum=2,
        maximum=255,
        help="Most ends of the branches of each tree",
    ),
    Param(
        "min_leaf",
        "integer",
        20,
        minimum=1,
        maximum=10_000,
        help="Fewest samples at the end of a branch; lower it for small tables",
    ),
)
_MARGIN = (
    Param(
        "kernel",
        "choice",
        "curved",
        choices=("curved", "straight", "polynomial"),
        help="Shape of the borders between classes, or of the prediction",
    ),
    Param(
        "penalty",
        "number",
        1,
        minimum=0.001,
        maximum=1000,
        help="Cost of a wrong sample; more follows the samples more closely",
    ),
)
_KERNELS = {"curved": "rbf", "straight": "linear", "polynomial": "poly"}
_SVM_STEPS = 200_000


def layer_sizes(text: str) -> tuple[int, ...]:
    """Read the sizes of the hidden layers of a neural network."""
    parts = [part.strip() for part in text.split(",")]
    sizes = [int(p) if p.isascii() and p.isdigit() and len(p) < 4 else 0 for p in parts]
    if not 1 <= len(sizes) <= 3 or not all(1 <= size <= 200 for size in sizes):
        raise ToolError(
            "layers: enter one to three whole numbers from 1 to 200, separated by"
            " commas"
        )
    return tuple(sizes)


class QuantileBand(RegressorMixin, BaseEstimator):
    """Three linear models: the median, and the lower and upper end of a range."""

    def __init__(self, share: float = 0.9, strength: float = 0.0) -> None:
        """Set the share of values in the range, and how simple the models stay."""
        self.share = share
        self.strength = strength

    def fit(self, x: Numbers, y: Numbers) -> QuantileBand:
        """Train the three models."""
        rest = (1 - self.share) / 2
        self.models_ = [
            QuantileRegressor(quantile=q, alpha=self.strength).fit(x, y)
            for q in (rest, 0.5, 1 - rest)
        ]
        return self

    def band(self, x: Numbers) -> Numbers:
        """Return the lower end, the median and the upper end, in this order."""
        return np.sort([m.predict(x) for m in self.models_], axis=0)

    def predict(self, x: Numbers) -> Numbers:
        """Return the median."""
        return self.band(x)[1]


def _weight(s: Mapping[str, Any]) -> str | None:
    return "balanced" if s["balanced"] else None


def _forest(cls: Any) -> Callable[[Mapping[str, Any], int], Any]:
    def build(s: Mapping[str, Any], seed: int) -> Any:
        more = {"class_weight": _weight(s)} if "balanced" in s else {}
        return cls(
            n_estimators=s["trees"],
            max_depth=s["max_depth"],
            min_samples_leaf=s["min_leaf"],
            random_state=seed,
            n_jobs=JOBS,
            **more,
        )

    return build


def _boosting(cls: Any) -> Callable[[Mapping[str, Any], int], Any]:
    def build(s: Mapping[str, Any], seed: int) -> Any:
        more = {"class_weight": _weight(s)} if "balanced" in s else {}
        return cls(
            max_iter=s["rounds"],
            learning_rate=s["learning_rate"],
            max_leaf_nodes=s["max_leaves"],
            min_samples_leaf=s["min_leaf"],
            early_stopping=False,
            random_state=seed,
            **more,
        )

    return build


def _network(cls: Any) -> Callable[[Mapping[str, Any], int], Any]:
    def build(s: Mapping[str, Any], seed: int) -> Any:
        return cls(
            hidden_layer_sizes=layer_sizes(s["layers"]),
            max_iter=s["iterations"],
            alpha=s["strength"] * 1e-4,
            random_state=seed,
        )

    return build


def _linear(s: Mapping[str, Any], _seed: int) -> Any:
    match s["method"]:
        case "ridge":
            return Ridge(alpha=s["strength"])
        case "lasso":
            return Lasso(alpha=s["strength"], max_iter=10_000)
        case _:
            return ElasticNet(alpha=s["strength"], max_iter=10_000)


def _gaussian_process(s: Mapping[str, Any], seed: int) -> Any:
    kernel = ConstantKernel(1.0, (1e-3, 1e4)) * RBF(1.0, (1e-2, 1e3))
    return GaussianProcessRegressor(
        kernel + WhiteKernel(0.1, (1e-8, 1e1)),
        normalize_y=True,
        n_restarts_optimizer=s["restarts"],
        random_state=seed,
    )


def _text(s: Mapping[str, Any], _seed: int) -> Any:
    words = s["parts"] == "words"
    return make_pipeline(
        TfidfVectorizer(
            analyzer="word" if words else "char_wb",
            token_pattern=r"(?u)\b\w+\b" if words else None,
            ngram_range=(1, 2) if words else (2, 4),
            max_features=20_000,
            sublinear_tf=True,
        ),
        LogisticRegression(alpha=s["strength"], max_iter=1000, class_weight=_weight(s)),
    )


def _forecast(s: Mapping[str, Any], seed: int) -> Any:
    if s["method"] == "straight":
        return make_pipeline(StandardScaler(), Ridge(alpha=1e-6))
    return HistGradientBoostingRegressor(
        max_iter=100, min_samples_leaf=5, early_stopping=False, random_state=seed
    )


def _voting(s: Mapping[str, Any], _seed: int) -> Any:
    # The members are added by ``untrained``.
    return VotingClassifier(
        [], voting="soft" if s["vote"] == "probabilities" else "hard"
    )


_FOREST = (TREES, DEPTH, LEAF)
_FIELD = Param("time_field", "text", help="Field with the time")
_GROUP = Param("group_field", "text", help="Field that tells series apart")

KINDS: dict[str, Kind] = {
    kind.id: kind
    for kind in (
        Kind(
            "random_forest_classifier",
            "random forest classifier",
            "classification",
            (*_FOREST, BALANCED),
            _forest(RandomForestClassifier),
        ),
        Kind(
            "gradient_boosting_classifier",
            "gradient boosting classifier",
            "classification",
            (*_BOOSTING, BALANCED),
            _boosting(HistGradientBoostingClassifier),
        ),
        Kind(
            "extra_trees_classifier",
            "extra trees classifier",
            "classification",
            (*_FOREST, BALANCED),
            _forest(ExtraTreesClassifier),
        ),
        Kind(
            "decision_tree_classifier",
            "decision tree",
            "classification",
            (
                Param(
                    "max_depth",
                    "integer",
                    4,
                    minimum=1,
                    maximum=30,
                    help="Most questions from the top of the tree to its end",
                ),
                Param(
                    "min_leaf", "integer", 1, minimum=1, maximum=10_000, help=LEAF.help
                ),
                BALANCED,
            ),
            lambda s, seed: DecisionTreeClassifier(
                max_depth=s["max_depth"],
                min_samples_leaf=s["min_leaf"],
                class_weight=_weight(s),
                random_state=seed,
            ),
        ),
        Kind(
            "support_vector_classifier",
            "support vector classifier",
            "classification",
            (*_MARGIN, BALANCED),
            lambda s, seed: SVC(
                kernel=_KERNELS[s["kernel"]],
                C=s["penalty"],
                class_weight=_weight(s),
                max_iter=_SVM_STEPS,
                random_state=seed,
            ),
            scale=True,
            max_rows=10_000,
        ),
        Kind(
            "nearest_neighbour_classifier",
            "nearest neighbour classifier",
            "classification",
            (
                Param(
                    "neighbours",
                    "integer",
                    5,
                    minimum=1,
                    maximum=1000,
                    help="How many of the most similar samples vote",
                ),
                Param(
                    "closer_counts_more",
                    "boolean",
                    False,
                    help="Give the vote of a more similar sample more weight",
                ),
            ),
            lambda s, _seed: KNeighborsClassifier(
                s["neighbours"],
                weights="distance" if s["closer_counts_more"] else "uniform",
            ),
            scale=True,
        ),
        Kind(
            "logistic_regression",
            "logistic regression",
            "classification",
            (STRENGTH, BALANCED),
            lambda s, _seed: LogisticRegression(
                alpha=s["strength"], max_iter=1000, class_weight=_weight(s)
            ),
            scale=True,
        ),
        Kind(
            "naive_bayes_classifier",
            "naive Bayes classifier",
            "classification",
            (
                Param(
                    "equal_classes",
                    "boolean",
                    False,
                    help="Take all classes for equally likely, instead of as likely as"
                    " in the samples",
                ),
            ),
            lambda s, _seed: _NaiveBayes(equal_classes=s["equal_classes"]),
        ),
        Kind(
            "neural_network_classifier",
            "neural network classifier",
            "classification",
            (LAYERS, ITERATIONS, STRENGTH),
            _network(MLPClassifier),
            scale=True,
            max_rows=20_000,
        ),
        Kind(
            "text_classifier",
            "text classifier",
            "classification",
            (
                Param(
                    "parts",
                    "choice",
                    "words",
                    choices=("words", "letters"),
                    help="Compare whole words, or groups of 2 to 4 letters, which"
                    " copes better with endings, typing errors and short names",
                ),
                STRENGTH,
                BALANCED,
            ),
            _text,
            text=True,
            max_rows=20_000,
        ),
        Kind(
            "voting_classifier",
            "vote of several models",
            "classification",
            (
                Param(
                    "vote",
                    "choice",
                    "probabilities",
                    choices=("probabilities", "classes"),
                    help="Add up the probabilities of the models, or give each model"
                    " one vote",
                ),
            ),
            _voting,
        ),
        Kind(
            "random_forest_regression",
            "random forest regression",
            "regression",
            _FOREST,
            _forest(RandomForestRegressor),
        ),
        Kind(
            "gradient_boosting_regression",
            "gradient boosting regression",
            "regression",
            _BOOSTING,
            _boosting(HistGradientBoostingRegressor),
        ),
        Kind(
            "linear_regression",
            "linear regression",
            "regression",
            (
                Param(
                    "method",
                    "choice",
                    "ridge",
                    choices=("ridge", "lasso", "both"),
                    help="Ridge keeps all fields with small weights, lasso leaves"
                    " weak fields out, and both is halfway between them",
                ),
                STRENGTH,
            ),
            _linear,
            scale=True,
        ),
        Kind(
            "support_vector_regression",
            "support vector regression",
            "regression",
            (
                *_MARGIN,
                Param(
                    "tolerance",
                    "number",
                    0.1,
                    minimum=0,
                    maximum=10,
                    help="Errors up to this do not count; in standard deviations of"
                    " the predicted field",
                ),
            ),
            lambda s, _seed: TransformedTargetRegressor(
                SVR(
                    kernel=_KERNELS[s["kernel"]],
                    C=s["penalty"],
                    epsilon=s["tolerance"],
                    max_iter=_SVM_STEPS,
                ),
                transformer=StandardScaler(),
            ),
            scale=True,
            max_rows=10_000,
        ),
        Kind(
            "neural_network_regression",
            "neural network regression",
            "regression",
            (LAYERS, ITERATIONS, STRENGTH),
            lambda s, seed: TransformedTargetRegressor(
                _network(MLPRegressor)(s, seed), transformer=StandardScaler()
            ),
            scale=True,
            max_rows=20_000,
        ),
        Kind(
            "gaussian_process",
            "Gaussian process",
            "regression",
            (
                Param(
                    "restarts",
                    "integer",
                    2,
                    minimum=0,
                    maximum=10,
                    help="How many other starting points to try when fitting the"
                    " smoothness",
                ),
            ),
            _gaussian_process,
            scale=True,
            max_rows=1000,
        ),
        Kind(
            "quantile_regression",
            "quantile regression",
            "regression",
            (
                Param(
                    "share",
                    "number",
                    0.9,
                    minimum=0.01,
                    maximum=0.99,
                    help="Share of the values that lie in the predicted range",
                ),
                Param(
                    "strength",
                    "number",
                    0,
                    minimum=0,
                    maximum=1000,
                    help="How simple the model stays; more leaves weak fields out",
                ),
            ),
            lambda s, _seed: QuantileBand(s["share"], s["strength"]),
            scale=True,
            max_rows=3000,
        ),
        Kind(
            "forecast",
            "forecast model",
            "forecast",
            (
                Param(
                    "steps_back",
                    "integer",
                    12,
                    minimum=1,
                    maximum=MAX_INPUTS,
                    help="How many earlier values the next one depends on; at least one"
                    " whole cycle, such as 12 for monthly values with seasons",
                ),
                Param(
                    "method",
                    "choice",
                    "trees",
                    choices=("trees", "straight"),
                    help="Gradient boosting with trees, or a straight-line formula,"
                    " which needs fewer values",
                ),
                _FIELD,
                _GROUP,
            ),
            _forecast,
        ),
    )
}
"""All kinds of models, by id."""


class _NaiveBayes(GaussianNB):
    """Naive Bayes that can take all classes for equally likely."""

    def __init__(self, equal_classes: bool = False) -> None:
        super().__init__()
        self.equal_classes = equal_classes

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Any:
        count = len(np.unique(y))
        self.priors = np.full(count, 1 / count) if self.equal_classes else None
        return super().fit(x, y, sample_weight)


# --- a model


@dataclasses.dataclass(slots=True, frozen=True)
class Input:
    """A field or band that a model reads.

    Attributes:
        name: Its name.
        kind: ``number``, ``boolean`` (0 or 1), ``date`` (days since 1970),
            ``category`` (place in :attr:`categories`) or ``text``.
        categories: The values that were seen in training.
    """

    name: str
    kind: str = "number"
    categories: tuple[str, ...] = ()


@dataclasses.dataclass(slots=True, frozen=True)
class Recipe:
    """Kind of model, settings and seed: all that is needed besides samples."""

    kind: str
    settings: Mapping[str, Any]
    seed: int = 0


@dataclasses.dataclass(slots=True, frozen=True, eq=False)
class Model:
    """A model as it is stored: a recipe, the samples, and what they mean.

    Attributes:
        recipe: How to train it.
        inputs: The columns of :attr:`x`, in order.
        target: Name of the predicted field.
        x: Inputs by sample and column; NaN if missing. No columns for texts.
        y: Place in :attr:`classes`, or the value for a regression.
        texts: The samples of a text classifier.
        classes: Names of the classes; empty for a regression.
        class_type: PostgreSQL type of the classes.
        missing: ``leave out`` or ``fill in``.
        members: Recipes of the models that vote.
        quality: Figures measured in training.
        rows: Samples there were, before some were chosen.
        created: Date.
        version: Version of scikit-learn.
    """

    recipe: Recipe
    inputs: tuple[Input, ...]
    target: str
    x: Numbers
    y: Numbers
    texts: tuple[str, ...] = ()
    classes: tuple[str, ...] = ()
    class_type: str = "text"
    missing: str = "leave out"
    members: tuple[Recipe, ...] = ()
    quality: Mapping[str, float] = dataclasses.field(default_factory=dict)
    rows: int = 0
    created: str = ""
    version: str = sklearn.__version__

    @property
    def kind(self) -> Kind:
        """The kind of model."""
        return KINDS[self.recipe.kind]

    @property
    def names(self) -> list[str]:
        """Names of the inputs."""
        return [i.name for i in self.inputs]

    @property
    def samples(self) -> Numbers:
        """What the model is trained on: numbers, or texts."""
        if self.kind.text:
            return np.array(self.texts, dtype=object)
        return self.x


def recipe(kind: str, settings: Mapping[str, Any], seed: int) -> Recipe:
    """Make a recipe from the settings of a tool, which can have more settings."""
    names = [p.name for p in KINDS[kind].params]
    return Recipe(
        kind, KINDS[kind].check({n: settings[n] for n in names}), seed % SEEDS
    )


# --- training


def prepare(inputs: Sequence[Input], scale: bool) -> ColumnTransformer:
    """Return the steps before the estimator: fill gaps, scale, split categories."""
    numbers = [i for i, field in enumerate(inputs) if field.kind != "category"]
    codes = [i for i, field in enumerate(inputs) if field.kind == "category"]
    steps: list[Any] = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if scale:
        steps.append(StandardScaler())
    parts: list[Any] = []
    if numbers:
        parts.append(("numbers", make_pipeline(*steps), numbers))
    if codes:
        encode = make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        )
        parts.append(("categories", encode, codes))
    return ColumnTransformer(parts)


def untrained(model: Model, recipe: Recipe | None = None) -> Any:
    """Return the estimator of a model before training.

    Filling gaps, scaling and splitting categories are part of it, so that a test
    on some of the samples learns nothing from the others.

    Args:
        model: Says what the inputs are.
        recipe: Use another kind of model or other settings.
    """
    chosen = recipe or model.recipe
    kind = KINDS[chosen.kind]
    estimator = kind.build(chosen.settings, chosen.seed)
    if kind.text or kind.task == "forecast":
        return estimator
    if chosen.kind == "voting_classifier":
        estimator.estimators = [
            (f"m{i}", untrained(model, member))
            for i, member in enumerate(model.members)
        ]
        return estimator
    return Pipeline(
        [("prepare", prepare(model.inputs, kind.scale)), ("model", estimator)]
    )


def memory(model: Model) -> float:
    """Return the most bytes that the trained trees can take."""
    total = 0.0
    for part in (model.recipe, *model.members):
        if "trees" in part.settings:
            leaves = len(model.y) / part.settings["min_leaf"]
            values = max(1, len(model.classes)) + 8
            total += part.settings["trees"] * leaves * 2 * values * 8
    return total


def check_effort(model: Model) -> None:
    """Raise if training would take too much memory or time."""
    columns = sum(max(1, len(field.categories)) for field in model.inputs)
    if columns > _MAX_COLUMNS or columns * len(model.y) > _MAX_SPLIT:
        raise ToolError(
            "The categories have too many different values for so many samples; choose"
            " fewer fields with categories"
        )
    if memory(model) > _MAX_MEMORY:
        raise ToolError(
            "So many trees for so many samples and classes need too much memory; choose"
            " fewer trees or a larger smallest leaf (min_leaf)"
        )
    for part in (model.recipe, *model.members):
        trees = part.settings.get("rounds", 0) * max(1, len(model.classes))
        if len(model.classes) > 2 and trees > 10_000:
            raise ToolError(
                "So many rounds for so many classes take too long; choose at most"
                f" {10_000 // len(model.classes)} rounds"
            )


class _Quiet:
    """Hides warnings of libraries that are checked in another way, or do not matter.

    Python keeps the filters for all threads together, so overlapping runs must not
    restore the wrong ones.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0
        self._saved: Any = None

    def __enter__(self) -> None:
        with self._lock:
            if not self._count:
                self._saved = warnings.catch_warnings()
                self._saved.__enter__()
                warnings.simplefilter("ignore")
            self._count += 1

    def __exit__(self, *_: object) -> None:
        with self._lock:
            self._count -= 1
            if not self._count:
                self._saved.__exit__(None, None, None)


quiet = _Quiet()
"""Use it as ``with quiet:``."""


@contextlib.contextmanager
def learning(what: str = "The model cannot be trained") -> Generator[None]:
    """Run scikit-learn: few processors, no warnings, and readable errors.

    Args:
        what: Start of the message if it fails.
    """
    try:
        with (
            quiet,
            np.errstate(all="ignore"),
            threadpoolctl.threadpool_limits(JOBS, user_api="openmp"),
        ):
            yield
    except ToolError:
        raise
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ToolError(f"{what}{_reason(str(exc))}") from exc
    except MemoryError as exc:
        raise ToolError(f"{what}: there is not enough memory") from exc


def _reason(text: str) -> str:
    """Return the part of a message of scikit-learn that a user understands."""
    if "empty vocabulary" in text or "no terms remain" in text.lower():
        return ": the texts have no words to learn from"
    if "converge" in text or "positive definite" in text or "ill-" in text:
        return ": the calculation has no stable result; try other settings or fields"
    return " with these samples and settings; try other fields or settings"


def train(estimator: Any, x: Numbers, y: Numbers) -> Any:
    """Train an estimator, and return it.

    Raises:
        ToolError: If the samples or settings do not suit it.
    """
    for part in _parts(estimator):
        if isinstance(part, KNeighborsClassifier) and part.n_neighbors > len(y):
            raise ToolError(
                f"neighbours: {part.n_neighbors} are more than the {len(y)} samples"
                " to learn from"
            )
    with learning():
        estimator.fit(x, y)
    for part in _parts(estimator):
        if hasattr(part, "estimators_") and hasattr(part, "n_jobs"):
            # Threads add up the trees in any order, which changes the last digits.
            part.n_jobs = 1
    return estimator


def _parts(estimator: Any) -> list[Any]:
    """Return the estimators inside a pipeline or a vote, trained if it is."""
    if isinstance(estimator, Pipeline):
        return _parts(estimator.steps[-1][1])
    if isinstance(estimator, VotingClassifier):
        members = getattr(estimator, "estimators_", None)
        members = members or [m for _, m in estimator.estimators]
        return [part for member in members for part in _parts(member)]
    if isinstance(estimator, TransformedTargetRegressor):
        return _parts(getattr(estimator, "regressor_", estimator.regressor))
    return [estimator]


def is_settled(estimator: Any) -> bool:
    """Whether a trained estimator found a stable result in the allowed steps."""
    for part in _parts(estimator):
        if isinstance(part, SVC | SVR):
            if part.fit_status_:
                return False
            continue
        steps, limit = getattr(part, "n_iter_", None), getattr(part, "max_iter", None)
        boosted = isinstance(
            part, HistGradientBoostingClassifier | HistGradientBoostingRegressor
        )
        if steps is None or limit is None or boosted:
            continue
        if np.max(steps) >= limit:
            return False
    return True


def now() -> str:
    """Return the time that is written into a new model."""
    return datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds")


# --- predicting


def _apply(
    function: Callable[[Numbers], Numbers], x: Numbers, context: RunContext | None
) -> Numbers:
    """Call a function for some rows at a time, and join what it returns."""
    parts = []
    with learning("The model cannot predict"):
        for start in range(0, max(1, len(x)), CHUNK):
            if context is not None:
                context.check_cancelled()
            parts.append(np.asarray(function(x[start : start + CHUNK])))
    return np.concatenate(parts)


def predict(estimator: Any, x: Numbers, context: RunContext | None = None) -> Numbers:
    """Return the place of the class of each row, or its value."""
    if not len(x):
        return np.empty(0)
    return _apply(estimator.predict, x, context)


def has_probabilities(estimator: Any) -> bool:
    """Whether a trained model can say how likely each class is."""
    return hasattr(estimator, "predict_proba")


def probabilities(
    model: Model, estimator: Any, x: Numbers, context: RunContext | None = None
) -> Numbers:
    """Return the probability of each class of the model, by row and class.

    Raises:
        ToolError: If this kind of model has none.
    """
    if not has_probabilities(estimator):
        raise ToolError(
            f"A {model.kind.name} gives classes, but no probabilities; train another"
            " kind of model, such as a random forest"
        )
    result = np.zeros((len(x), len(model.classes)))
    if len(x):
        # A model that was trained on some of the samples may not know all classes.
        known = np.asarray(estimator.classes_, np.int64)
        result[:, known] = _apply(estimator.predict_proba, x, context)
    return result


def spread(
    estimator: Any, x: Numbers, context: RunContext | None = None
) -> dict[str, Numbers]:
    """Return what a regression says about its uncertainty, by name of the field."""
    inner = _parts(estimator)[0]
    if isinstance(inner, GaussianProcessRegressor):
        names = ["uncertainty"]

        def function(rows: Numbers) -> Numbers:
            inside = estimator[:-1].transform(rows)
            return inner.predict(inside, return_std=True)[1][:, None]

    elif isinstance(inner, QuantileBand):
        names = ["low", "high"]

        def function(rows: Numbers) -> Numbers:
            return inner.band(estimator[:-1].transform(rows))[[0, 2]].T

    else:
        return {}
    if not len(x):
        return {name: np.empty(0) for name in names}
    values = _apply(function, x, context)
    return {name: values[:, i] for i, name in enumerate(names)}


def usable(model: Model, x: Numbers) -> Numbers:
    """Return which rows can be predicted, given how gaps are treated."""
    gaps = np.isnan(x)
    return ~gaps.all(axis=1) if model.missing == "fill in" else ~gaps.any(axis=1)


# --- files


def write(ws: Workspace, model: Model, name: str) -> File:
    """Store a model in a file.

    Args:
        ws: Where to store it.
        model: The model.
        name: Name for the user, without the extension.
    """
    path = ws.new_file(SUFFIX)
    path.write_bytes(to_bytes(model))
    return File(path, f"{name}{SUFFIX}")


def to_bytes(model: Model) -> bytes:
    """Return the content of the file of a model."""

    def described(part: Recipe) -> dict[str, Any]:
        return {"kind": part.kind, "settings": dict(part.settings), "seed": part.seed}

    data = {
        "format": FORMAT,
        **described(model.recipe),
        "members": [described(m) for m in model.members],
        "task": model.kind.task,
        "inputs": [dataclasses.asdict(i) for i in model.inputs],
        "target": model.target,
        "classes": list(model.classes),
        "class_type": model.class_type,
        "missing": model.missing,
        "quality": dict(model.quality),
        "samples": len(model.y),
        "rows": model.rows or len(model.y),
        "created": model.created or now(),
        "scikit_learn": model.version,
    }
    encoded = [text.encode() for text in model.texts]
    arrays = {"inputs.npy": np.asarray(model.x, "<f8"), "target.npy": model.y}
    arrays["target.npy"] = np.asarray(model.y, "<i4" if model.classes else "<f8")
    if model.kind.text:
        arrays["texts.npy"] = np.frombuffer(b"".join(encoded), np.uint8)
        arrays["ends.npy"] = np.cumsum([len(e) for e in encoded], dtype="<i8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1)
        parts = {"model.json": text.encode()}
        for name, array in arrays.items():
            part = io.BytesIO()
            np.save(part, np.ascontiguousarray(array), allow_pickle=False)
            parts[name] = part.getvalue()
        for name, content in parts.items():
            # Without the time, so that the same model always gives the same file.
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return buffer.getvalue()


def _foreign() -> ToolError:
    return ToolError(
        "This is not a model file. Models are made by the training tools and end in"
        f" {SUFFIX}; files of other programs, such as pickle or joblib files, cannot be"
        " used"
    )


def _broken(what: str) -> ToolError:
    return ToolError(f"The model file is damaged or was changed: {what}")


def read(file: File) -> Model:
    """Read a model file, and check everything in it.

    Raises:
        ToolError: If it is not a proper model file.
    """
    return from_bytes(_content(file))


def _content(file: File) -> bytes:
    if not isinstance(file, File):
        raise ToolError("This is not a model file")
    try:
        if file.path.stat().st_size > _MAX_FILE:
            raise ToolError("The model file is too large")
        return Path(file.path).read_bytes()
    except OSError as exc:
        raise ToolError("The model file cannot be read") from exc


def from_bytes(content: bytes) -> Model:
    """Read the content of a model file; see :func:`read`."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = {info.filename: info for info in archive.infolist()}
            if len(members) != len(archive.infolist()):
                raise _broken("it has two parts with the same name")
            if "model.json" not in members:
                raise _foreign()
            data = _json(_part(archive, members["model.json"], _MAX_JSON))
            model, wanted = _described(data)
            if members.keys() != {"model.json", *wanted}:
                raise _broken("it has other parts than expected")
            arrays = {
                name: _array(_part(archive, members[name], size * 8 + 1024), name, rule)
                for name, (size, *rule) in wanted.items()
            }
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        NotImplementedError,
        EOFError,
    ):
        raise _foreign() from None
    return _filled(model, arrays)


def _part(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    """Unpack one part, but never more than a limit, whatever the archive says."""
    if info.flag_bits & 1:
        raise _broken("it is encrypted")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise _broken("it is packed in an unknown way")
    if info.file_size > limit:
        raise _broken("a part is too large")
    try:
        with archive.open(info) as part:
            content = part.read(limit + 1)
    except (
        OSError,
        RuntimeError,
        ValueError,
        zipfile.BadZipFile,
        zlib.error,
    ) as exc:
        raise _broken("a part cannot be unpacked") from exc
    if len(content) > limit:
        raise _broken("a part is too large")
    return content


def _json(content: bytes) -> dict[str, Any]:
    def refuse(text: str) -> None:
        raise ValueError(text)

    try:
        data = json.loads(content.decode("utf-8"), parse_constant=refuse)
    except (ValueError, RecursionError) as exc:
        raise _broken("its description cannot be read") from exc
    if not isinstance(data, dict):
        raise _broken("its description cannot be read")
    return data


def _get(data: Mapping[str, Any], key: str, type_: type) -> Any:
    value = data.get(key)
    if type(value) is not type_:
        raise _broken(f'"{key}" is missing or has the wrong type')
    return value


def _name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= MAX_NAME:
        raise _broken(f"a {what} has no proper name")
    return value


def _names(data: Mapping[str, Any], key: str, limit: int, what: str) -> tuple[str, ...]:
    values = _get(data, key, list)
    names = tuple(_name(value, what) for value in values)
    if len(names) > limit or len(set(names)) != len(names):
        raise _broken(f'"{key}" has too many or repeated values')
    return names


def _recipe(data: Mapping[str, Any]) -> Recipe:
    kind = KINDS.get(_get(data, "kind", str))
    if kind is None:
        raise _broken("it has an unknown kind of model")
    seed = _get(data, "seed", int)
    if not 0 <= seed < SEEDS:
        raise _broken("the seed is out of range")
    try:
        settings = kind.check(_get(data, "settings", dict))
        if any(isinstance(v, str) and len(v) > MAX_NAME for v in settings.values()):
            raise ToolError("a setting is too long")
        # Finds wrong texts, such as the sizes of layers.
        kind.build(settings, seed)
    except ToolError as exc:
        raise _broken(str(exc)) from None
    return Recipe(kind.id, settings, seed)


def _described(
    data: Mapping[str, Any],
) -> tuple[Model, dict[str, tuple[int, str, tuple[int, ...] | None]]]:
    """Check the description.

    Returns:
        The model without its samples, and for each other part of the file the most
        values, the type and the shape.
    """
    version = _get(data, "format", int)
    if version != FORMAT:
        raise ToolError(
            f"The model file has version {version} of the format, but only version"
            f" {FORMAT} can be read; train the model again"
        )
    recipe = _recipe(data)
    kind = KINDS[recipe.kind]
    if _get(data, "task", str) != kind.task:
        raise _broken("the task does not fit the kind of model")
    members = tuple(
        _recipe(m) if isinstance(m, dict) else _recipe({})
        for m in _get(data, "members", list)[: MAX_MEMBERS + 1]
    )
    voting = kind.id == "voting_classifier"
    if (2 if voting else 0) > len(members) or len(members) > MAX_MEMBERS * voting:
        raise _broken("it has a wrong number of models that vote")
    for member in (KINDS[m.kind] for m in members):
        if member.task != "classification" or member.text or member.id == kind.id:
            raise _broken("a model cannot vote")
    inputs = _inputs(data, kind)
    if kind.task == "forecast" and recipe.settings["steps_back"] != len(inputs):
        raise _broken("the inputs do not fit the steps back")
    classes = _names(data, "classes", MAX_CLASSES, "class")
    if (len(classes) > 1) != (kind.task == "classification") or len(classes) == 1:
        raise _broken("the classes do not fit the kind of model")
    class_type = _get(data, "class_type", str)
    if class_type not in _CLASS_TYPES or not _are(classes, class_type):
        raise _broken("the classes do not fit their type")
    missing = _get(data, "missing", str)
    if missing not in ("leave out", "fill in"):
        raise _broken("it does not say how missing values are treated")
    count = _get(data, "samples", int)
    most = min(KINDS[part.kind].max_rows for part in (recipe, *members))
    if not 1 <= count <= most or count * len(inputs) > _MAX_CELLS:
        raise _broken("it has too many samples, or none")
    quality = _get(data, "quality", dict)
    if len(quality) > 20 or not all(
        len(k) <= MAX_NAME and type(v) in (int, float) and math.isfinite(v)
        for k, v in quality.items()
    ):
        raise _broken("the quality figures cannot be read")
    model = Model(
        recipe,
        inputs,
        _name(data.get("target"), "target"),
        np.empty(0),
        np.empty(0),
        classes=classes,
        class_type=class_type,
        missing=missing,
        members=members,
        quality=quality,
        rows=_get(data, "rows", int),
        created=_name(data.get("created"), "date"),
        version=_name(data.get("scikit_learn"), "version"),
    )
    columns = 0 if kind.text else len(inputs)
    wanted: dict[str, tuple[int, str, tuple[int, ...] | None]] = {
        "inputs.npy": (count * columns, "<f8", (count, columns)),
        "target.npy": (count, "<i4" if classes else "<f8", (count,)),
    }
    if kind.text:
        wanted["texts.npy"] = (MAX_TEXT, "|u1", None)
        wanted["ends.npy"] = (count, "<i8", (count,))
    return model, wanted


def _are(classes: Sequence[str], type_: str) -> bool:
    """Whether classes can be written as values of their type."""
    if type_ == "boolean":
        return set(classes) <= {"true", "false"}
    if type_ == "text":
        return True
    try:
        numbers = [float(c) for c in classes]
    except ValueError:
        return False
    if type_ == "bigint":
        return all(
            c.removeprefix("-").isdecimal() and c.isascii() and abs(int(c)) < 2**63
            for c in classes
        )
    return all(map(math.isfinite, numbers))


def _inputs(data: Mapping[str, Any], kind: Kind) -> tuple[Input, ...]:
    found = []
    for item in _get(data, "inputs", list):
        if not isinstance(item, dict):
            raise _broken("the inputs cannot be read")
        type_ = _get(item, "kind", str)
        categories = _names(item, "categories", MAX_CATEGORIES, "category")
        if (
            type_ not in _INPUT_KINDS
            or (type_ == "text") != kind.text
            or (type_ == "category") != bool(categories)
        ):
            raise _broken("the inputs cannot be read")
        found.append(Input(_name(item.get("name"), "field"), type_, categories))
    if not 1 <= len(found) <= (1 if kind.text else MAX_INPUTS):
        raise _broken("it has too many inputs, or none")
    if len({i.name for i in found}) != len(found):
        raise _broken("two inputs have the same name")
    return tuple(found)


def _array(content: bytes, name: str, rule: Sequence[Any]) -> Numbers:
    """Read an array without NumPy's own reader, which can open pickled objects."""
    dtype, shape = np.dtype(rule[0]), rule[1]
    stream = io.BytesIO(content)
    try:
        version = np.lib.format.read_magic(stream)
        if version != (1, 0):
            raise ValueError
        found, fortran, type_ = np.lib.format.read_array_header_1_0(stream)
    except (ValueError, SyntaxError, TypeError, RecursionError) as exc:
        raise _broken(f"{name} cannot be read") from exc
    size = math.prod(found)
    if type_ != dtype or type_.hasobject or fortran or len(found) != len(shape or (0,)):
        raise _broken(f"{name} has another type than expected")
    if (shape is not None and found != shape) or len(
        content
    ) - stream.tell() != size * dtype.itemsize:
        raise _broken(f"{name} has another size than expected")
    return np.frombuffer(content, dtype, size, stream.tell()).reshape(found)


def _filled(model: Model, arrays: Mapping[str, Numbers]) -> Model:
    """Check the samples, and return the model with them."""
    x, y = arrays["inputs.npy"], arrays["target.npy"]
    if (np.abs(x) > LARGEST).any() or (np.abs(y) > LARGEST).any() or np.isnan(y).any():
        raise _broken("a sample has impossible values")
    for column, field in enumerate(model.inputs if x.shape[1] else ()):
        values = x[:, column][~np.isnan(x[:, column])]
        limit = {"category": len(field.categories), "boolean": 2}.get(field.kind)
        if limit and not np.isin(values, np.arange(limit)).all():
            raise _broken("a sample has an unknown category")
    if model.missing == "leave out" and np.isnan(x).any():
        raise _broken("a sample has missing values")
    if model.classes and not np.array_equal(
        np.unique(y), np.arange(len(model.classes))
    ):
        raise _broken("the samples do not fit the classes")
    texts: tuple[str, ...] = ()
    if model.kind.text:
        content, ends = arrays["texts.npy"].tobytes(), arrays["ends.npy"]
        starts = np.concatenate([[0], ends[:-1]])
        if ends[-1] != len(content) or (ends < starts).any() or (starts < 0).any():
            raise _broken("the texts cannot be read")
        try:
            texts = tuple(
                content[a:b].decode() for a, b in zip(starts, ends, strict=True)
            )
        except UnicodeDecodeError as exc:
            raise _broken("the texts cannot be read") from exc
    return dataclasses.replace(model, x=x, y=y, texts=texts)


# --- using a model


_cache: collections.OrderedDict[str, Any] = collections.OrderedDict()
_cache_lock = threading.Lock()


def remember(content: bytes, model: Model, estimator: Any) -> None:
    """Keep a trained model for the next time its file is used."""
    if memory(model) > _KEPT_MEMORY:
        return
    key = hashlib.sha256(content).hexdigest()
    with _cache_lock:
        _cache[key] = model, estimator
        _cache.move_to_end(key)
        while len(_cache) > _KEPT:
            _cache.popitem(last=False)


def load(context: RunContext, file: File) -> tuple[Model, Any]:
    """Return a model from a file, trained.

    Raises:
        ToolError: If it is not a proper model file.
    """
    content = _content(file)
    with _cache_lock:
        found = _cache.get(hashlib.sha256(content).hexdigest())
    if found is not None:
        return found
    model = from_bytes(content)
    if model.version != sklearn.__version__:
        context.log(
            f"The model was trained with version {model.version} of scikit-learn, and"
            f" this is {sklearn.__version__}; predictions can differ a little",
            "warning",
        )
    check_effort(model)
    context.log(f"Preparing the {model.kind.name} from its {len(model.y):,} samples")
    context.check_cancelled()
    estimator = train(untrained(model), model.samples, model.y)
    remember(content, model, estimator)
    return model, estimator


def load_for(context: RunContext, file: File, *tasks: Task) -> tuple[Model, Any]:
    """Return a trained model of a certain task; see :func:`load`."""
    check_task(read(file), *tasks)
    return load(context, file)


def check_task(model: Model, *tasks: Task) -> None:
    """Raise if a model was made for another task."""
    if model.kind.task in tasks:
        return
    needs = {
        "classification": "a classifier (for classes)",
        "regression": "a regression model (for numbers)",
        "forecast": "a forecast model",
    }
    wanted = " or ".join(needs[task] for task in tasks)
    raise ToolError(f"This tool needs {wanted}, but the model is a {model.kind.name}")
