"""Model files: a round trip, and files that were damaged or made to do harm."""

from __future__ import annotations

import dataclasses
import io
import json
import pickle
import threading
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mapviewer import (
    CatalogueEntry,
    File,
    RunContext,
    ToolError,
    catalogue,
    library,
    tools,
)
from mapviewer.context import CancelledError
from mapviewer.library import _models as m
from mapviewer.library import _scores as scores
from mapviewer.library._models import KINDS, Input, Model, Recipe
from mapviewer.tools import REQUIRED

NAN = np.nan
RANDOM = np.random.default_rng(5)
X = RANDOM.normal(size=(60, 3))
COLOURS = ("blue", "red")

SMALL: dict[str, dict[str, Any]] = {
    "random_forest_classifier": {"trees": 5},
    "extra_trees_classifier": {"trees": 5},
    "gradient_boosting_classifier": {"rounds": 5, "min_leaf": 3},
    "neural_network_classifier": {"iterations": 20, "layers": "5, 3"},
    "random_forest_regression": {"trees": 5},
    "gradient_boosting_regression": {"rounds": 5, "min_leaf": 3},
    "neural_network_regression": {"iterations": 20, "layers": "5"},
    "gaussian_process": {"restarts": 0},
    "forecast": {"steps_back": 3, "time_field": "day", "group_field": ""},
}
"""Settings that keep the tests fast."""


def make_recipe(kind: str, seed: int = 3, **settings: Any) -> Recipe:
    values = {p.name: p.default for p in KINDS[kind].params}
    return m.recipe(kind, {**values, **SMALL.get(kind, {}), **settings}, seed)


def make_model(kind: str = "random_forest_classifier", **changes: Any) -> Model:
    """Return a model of any kind with 60 samples."""
    task = KINDS[kind].task
    y: Any = X[:, 0] * 2 - X[:, 1]
    classes: tuple[str, ...] = ()
    inputs = tuple(Input(name) for name in ("a", "b", 'č "c"'))
    x, texts = X, ()
    if task == "classification":
        classes = ("low", "middle", "ž 'high'")
        y = np.digitize(y, [-1, 1]).astype(np.int32)
    if KINDS[kind].text:
        words = ("rijeka voda", "šuma stablo", "cesta grad")
        texts = tuple(f"{words[i]} {n % 4}" for n, i in enumerate(y))
        x, inputs = np.empty((60, 0)), (Input("name", "text"),)
    members = ()
    if kind == "voting_classifier":
        members = (
            make_recipe("logistic_regression"),
            make_recipe("decision_tree_classifier"),
        )
    values: dict[str, Any] = {
        "texts": texts,
        "classes": classes,
        "members": members,
        "quality": {"Accuracy": 0.5},
        "rows": 70,
        "created": "2026-01-01",
        **changes,
    }
    return Model(make_recipe(kind), inputs, "type", x, y, **values)


def trained(model: Model) -> Any:
    return m.train(m.untrained(model), model.samples, model.y)


@pytest.mark.parametrize("kind", KINDS)
def test_round_trip(kind: str) -> None:
    """The same model comes back, and predicts exactly the same."""
    model = make_model(kind)
    copy = m.from_bytes(m.to_bytes(model))
    for field in dataclasses.fields(Model):
        old, new = getattr(model, field.name), getattr(copy, field.name)
        if isinstance(old, np.ndarray):
            np.testing.assert_array_equal(old, new)
        else:
            assert old == new, field.name
    first, second = trained(model), trained(copy)
    np.testing.assert_array_equal(
        m.predict(first, model.samples), m.predict(second, copy.samples)
    )
    if m.has_probabilities(first):
        one = m.probabilities(model, first, model.samples)
        np.testing.assert_array_equal(one, m.probabilities(copy, second, copy.samples))
        np.testing.assert_allclose(one.sum(axis=1), 1)


def test_categories_booleans_and_gaps_in_a_round_trip() -> None:
    x = np.column_stack(
        [np.arange(12) % 2, np.arange(12) % 2, np.arange(12.0), [NAN, *range(11)]]
    )
    inputs = (
        Input("colour", "category", COLOURS),
        Input("wet", "boolean"),
        Input("day", "date"),
        Input("n"),
    )
    model = dataclasses.replace(
        make_model("logistic_regression"),
        inputs=inputs,
        x=x,
        y=np.arange(12) % 2,
        classes=("1", "2"),
        class_type="bigint",
        missing="fill in",
    )
    copy = m.from_bytes(m.to_bytes(model))
    assert copy.inputs == inputs
    np.testing.assert_array_equal(copy.x, x)
    np.testing.assert_array_equal(m.predict(trained(copy), x), np.arange(12) % 2)


# --- hostile files


def parts_of(model: Model) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(m.to_bytes(model))) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def packed(parts: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def described(change: Callable[[dict[str, Any]], Any], **options: Any) -> bytes:
    """Return a model file with a changed description."""
    parts = parts_of(make_model(**options))
    data = json.loads(parts["model.json"])
    change(data)
    parts["model.json"] = json.dumps(data).encode()
    return packed(parts)


def array(values: Any, *, pickled: bool = False) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=pickled)
    return buffer.getvalue()


class Bomb:
    """Writes a file when it is unpickled."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self) -> Any:
        return Path.touch, (self.path,)


def test_pickles_are_never_opened(tmp_path: Path) -> None:
    trap = tmp_path / "trap"
    bomb = pickle.dumps(Bomb(trap))
    with pytest.raises(ToolError, match=r"not a model file.*pickle"):
        m.from_bytes(bomb)
    good = parts_of(make_model())
    objects = np.empty(60, object)
    objects[:] = [Bomb(trap)] * 60
    for name in ("inputs.npy", "target.npy"):
        for content in (array(objects, pickled=True), bomb):
            with pytest.raises(ToolError, match="damaged or was changed"):
                m.from_bytes(packed({**good, name: content}))
    with pytest.raises(ToolError, match="other parts"):
        m.from_bytes(packed({**good, "model.pkl": bomb}))
    assert not trap.exists()


@pytest.mark.parametrize(
    "content",
    [b"", b"PK\x03\x04", b"\x80\x04N.", b"\x93NUMPY", b"{}", packed({"a.txt": b""})],
)
def test_other_files(content: bytes) -> None:
    with pytest.raises(ToolError, match="not a model file"):
        m.from_bytes(content)


def test_a_cut_file() -> None:
    content = m.to_bytes(make_model())
    with pytest.raises(ToolError):
        m.from_bytes(content[: len(content) // 2])
    # A changed byte in the packed samples is found by the checksum.
    parts = parts_of(make_model())
    stored = packed(parts, zipfile.ZIP_STORED)
    place = stored.index(parts["inputs.npy"]) + 500
    changed = stored[:place] + bytes([stored[place] ^ 1]) + stored[place + 1 :]
    with pytest.raises(ToolError, match="damaged"):
        m.from_bytes(changed)


def test_zip_bombs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = parts_of(make_model())
    for name, size in (("model.json", 5_000_000), ("inputs.npy", 3_000_000)):
        content = packed({**good, name: b" " * size})
        assert len(content) < 50_000
        with pytest.raises(ToolError, match="too large"):
            m.from_bytes(content)
    # An archive that lies about the size of a part.
    content = packed({**good, "inputs.npy": b" " * 3_000_000})
    size = (3_000_000).to_bytes(4, "little")
    assert content.count(size) == 2
    with pytest.raises(ToolError, match="damaged"):
        m.from_bytes(content.replace(size, (900).to_bytes(4, "little")))
    path = tmp_path / "large.mvmodel"
    path.write_bytes(packed(good))
    monkeypatch.setattr(m, "_MAX_FILE", 100)
    with pytest.raises(ToolError, match="too large"):
        m.read(File(path, "large.mvmodel"))
    with pytest.raises(ToolError, match="cannot be read"):
        m.read(File(tmp_path / "gone.mvmodel", "gone"))


def test_repeated_and_encrypted_parts() -> None:
    parts = parts_of(make_model())
    buffer = io.BytesIO(packed(parts))
    with zipfile.ZipFile(buffer, "a") as archive, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        archive.writestr("model.json", b"{}")
    with pytest.raises(ToolError, match="same name"):
        m.from_bytes(buffer.getvalue())
    content = bytearray(packed({"model.json": parts["model.json"]}))
    content[content.index(b"PK\x01\x02") + 8] |= 1
    with pytest.raises(ToolError, match="encrypted"):
        m.from_bytes(bytes(content))
    with pytest.raises(ToolError, match="packed in an unknown way"):
        m.from_bytes(packed(parts, zipfile.ZIP_BZIP2))


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(kind="os.system"),
        lambda d: d.update(kind=["random_forest_classifier"]),
        lambda d: d.update(task="regression"),
        lambda d: d.update(settings={}),
        lambda d: d["settings"].update(trees=10**9),
        lambda d: d["settings"].update(trees="5"),
        lambda d: d["settings"].update(trees=True),
        lambda d: d["settings"].update(n_jobs=64),
        lambda d: d.update(seed=-1),
        lambda d: d.update(seed=2**32),
        lambda d: d.update(seed=1.5),
        lambda d: d.update(inputs=[]),
        lambda d: d.update(inputs=d["inputs"][:1] * 3),
        lambda d: d.update(inputs=[1, 2, 3]),
        lambda d: d["inputs"][0].update(kind="object"),
        lambda d: d["inputs"][0].update(kind="category"),
        lambda d: d["inputs"][0].update(kind="text"),
        lambda d: d["inputs"][0].update(name=""),
        lambda d: d["inputs"][0].update(name="x" * 201),
        lambda d: d["inputs"][0].update(name=None),
        lambda d: d.update(classes=[]),
        lambda d: d.update(classes=["one"]),
        lambda d: d.update(classes=["low", "low", "high"]),
        lambda d: d.update(classes=["low", "high"]),
        lambda d: d.update(classes=[str(i) for i in range(101)]),
        lambda d: d.update(classes=["a", "b", "c", "never seen"]),
        lambda d: d.update(class_type="regclass"),
        lambda d: d.update(class_type="bigint"),
        lambda d: d.update(class_type="double precision"),
        lambda d: d.update(class_type="boolean"),
        lambda d: d.update(missing="?"),
        lambda d: d.update(samples=0),
        lambda d: d.update(samples=59),
        lambda d: d.update(samples=10**12),
        lambda d: d.update(quality={"a": "b"}),
        lambda d: d.update(quality={str(i): 1 for i in range(21)}),
        lambda d: d.update(members=[{"kind": "x"}]),
        lambda d: d.update(target=5),
        lambda d: d.update(created=None),
        lambda d: d.pop("scikit_learn"),
        lambda d: d.pop("format"),
    ],
)
def test_changed_descriptions(change: Callable[[dict[str, Any]], Any]) -> None:
    with pytest.raises(ToolError, match="damaged or was changed"):
        m.from_bytes(described(change))


@pytest.mark.parametrize(
    "kind",
    [
        "gaussian_process",
        "quantile_regression",
        "support_vector_classifier",
        "voting_classifier",
    ],
)
def test_more_samples_than_a_kind_can_handle(kind: str) -> None:
    """Otherwise a file could take all memory of the server."""
    model = make_model(kind)
    if kind == "voting_classifier":
        vector = make_recipe("support_vector_classifier")
        model = dataclasses.replace(model, members=(vector, vector))
    parts = [model.kind, *(KINDS[r.kind] for r in model.members)]
    count = min(part.max_rows for part in parts)
    for size, good in ((count, True), (count + 1, False)):
        x, y = np.resize(X, (size, 3)), np.resize(model.y, size)
        content = m.to_bytes(dataclasses.replace(model, x=x, y=y))
        if good:
            assert len(m.from_bytes(content).y) == count
        else:
            with pytest.raises(ToolError, match="too many samples"):
                m.from_bytes(content)


def test_changed_forecasts() -> None:
    for change in ({"steps_back": 4}, {"time_field": "x" * 201}):
        with pytest.raises(ToolError, match="damaged"):
            m.from_bytes(
                described(lambda d, c=change: d["settings"].update(c), kind="forecast")
            )


def test_changed_votes() -> None:
    member = {"kind": "voting_classifier", "settings": {"vote": "classes"}, "seed": 0}
    text = {
        "kind": "text_classifier",
        "settings": {"parts": "words", "strength": 1, "balanced": False},
        "seed": 0,
    }
    for members in ([], [member] * 2, [text] * 2, ["x", "y"]):
        with pytest.raises(ToolError, match="damaged"):
            m.from_bytes(
                described(
                    lambda d, x=members: d.update(members=x), kind="voting_classifier"
                )
            )
    with pytest.raises(ToolError, match="number of models"):
        m.from_bytes(
            described(
                lambda d: d.update(members=d["members"] * 6), kind="voting_classifier"
            )
        )


@pytest.mark.parametrize(
    "text",
    [b"\xff\xfe", b"[]", b'{"format": NaN}', b"[" * 100_000, b'{"format": Infinity}'],
)
def test_descriptions_that_are_no_descriptions(text: bytes) -> None:
    with pytest.raises(ToolError, match="description cannot be read"):
        m.from_bytes(packed({"model.json": text}))


def test_another_version() -> None:
    with pytest.raises(ToolError, match=r"version 2.*train the model again"):
        m.from_bytes(described(lambda d: d.update(format=2)))


def huge_header() -> bytes:
    """An array that claims to have 10^15 numbers."""
    content = array(np.zeros((60, 3)))
    return content.replace(b"(60, 3), }      ", b"(10**15, 3), }  "[:16])


@pytest.mark.parametrize(
    "content",
    [
        array(np.zeros((60, 2))),
        array(np.zeros((60, 3), np.float32)),
        array(np.zeros((60, 3), ">f8")),
        array(np.asfortranarray(np.zeros((60, 3)))),
        array(np.zeros(180)),
        array(np.full((60, 3), np.inf)),
        array(np.full((60, 3), 1e40)),
        array(np.full((60, 3), NAN)),
        array(np.zeros((60, 3)))[:-8],
        array(np.zeros((60, 3))) + b"12345678",
        array(np.array([("x", 1)] * 60, [("a", "U1"), ("b", "i4")])),
        b"\x93NUMPY\x01\x00\x10\x00__import__('os')",
        b"\x93NUMPY\x02\x00" + array(np.zeros((60, 3)))[8:],
        huge_header(),
        b"",
    ],
)
def test_changed_samples(content: bytes) -> None:
    parts = parts_of(make_model())
    assert m.from_bytes(packed(parts))
    with pytest.raises(ToolError, match="damaged or was changed"):
        m.from_bytes(packed({**parts, "inputs.npy": content}))


@pytest.mark.parametrize("value", [-1, 3, 2**31 - 1])
def test_unknown_classes_in_the_samples(value: int) -> None:
    y = np.array(make_model().y, "<i4")
    y[0] = value
    with pytest.raises(ToolError, match="do not fit the classes"):
        m.from_bytes(packed({**parts_of(make_model()), "target.npy": array(y)}))


def test_unknown_categories_in_the_samples() -> None:
    x = X.copy()
    x[:, 0] = np.arange(60) % 2
    inputs = (Input("a", "category", COLOURS), Input("b"), Input("c"))
    model = dataclasses.replace(make_model(), x=x, inputs=inputs)
    parts = parts_of(model)
    assert m.from_bytes(packed(parts)).inputs == inputs
    for value in (2, -1, 0.5):
        x[3, 0] = value
        with pytest.raises(ToolError, match="unknown category"):
            m.from_bytes(packed({**parts, "inputs.npy": array(x)}))


@pytest.mark.parametrize(
    "ends", [[5] * 60, list(range(60, 0, -1)), [-1] * 60, [10**9] * 60]
)
def test_changed_texts(ends: list[int]) -> None:
    parts = parts_of(make_model("text_classifier"))
    with pytest.raises(ToolError, match="texts cannot be read"):
        m.from_bytes(packed({**parts, "ends.npy": array(np.array(ends, "<i8"))}))


def test_texts_that_are_not_text() -> None:
    parts = parts_of(make_model("text_classifier"))
    content = np.full(len(parts["texts.npy"]) - 128, 0xFF, np.uint8)
    with pytest.raises(ToolError, match="texts cannot be read"):
        m.from_bytes(packed({**parts, "texts.npy": array(content)}))


def test_only_files() -> None:
    with pytest.raises(ToolError, match="not a model file"):
        m.read("/etc/passwd")  # ty: ignore[invalid-argument-type]


# --- training and predicting


@pytest.fixture
def saved(tmp_path: Path) -> Callable[[Model], File]:
    def _save(model: Model) -> File:
        path = tmp_path / "x.mvmodel"
        path.write_bytes(m.to_bytes(model))
        return File(path, path.name)

    return _save


def test_the_same_model_gives_the_same_file() -> None:
    with zipfile.ZipFile(io.BytesIO(m.to_bytes(make_model()))) as archive:
        assert {info.date_time for info in archive.infolist()} == {
            (1980, 1, 1, 0, 0, 0)
        }
    assert m.to_bytes(make_model()) == m.to_bytes(make_model())


def test_models_are_kept(saved: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    m._cache.clear()
    context = RunContext()
    first = m.load(context, saved(make_model()))
    count = len(context.entries)
    assert m.load(context, saved(make_model()))[1] is first[1]
    assert len(context.entries) == count
    for seed in range(5):
        other = dataclasses.replace(
            make_model(), recipe=make_recipe("random_forest_classifier", seed)
        )
        m.load(context, saved(other))
    assert len(m._cache) == 3
    assert m.load(context, saved(make_model()))[1] is not first[1]
    m._cache.clear()
    monkeypatch.setattr(m, "_KEPT_MEMORY", 10)
    m.load(context, saved(make_model()))
    assert not m._cache


def test_messages_when_loading(saved: Any) -> None:
    context = RunContext()
    old = dataclasses.replace(make_model(), version="0.1", rows=61)
    m.load(context, saved(old))
    assert "version 0.1" in "\n".join(e.message for e in context.entries)
    with pytest.raises(
        ToolError, match=r"needs a regression.*random forest classifier"
    ):
        m.load_for(context, saved(old), "regression")
    context.cancel()
    with pytest.raises(CancelledError):
        m.load(context, saved(make_model("naive_bayes_classifier", rows=62)))


@pytest.mark.parametrize("kind", ["logistic_regression", "neural_network_classifier"])
def test_training_that_stops_early(kind: str) -> None:
    model = make_model(kind)
    estimator = trained(model)
    settled = kind == "logistic_regression"
    assert m.is_settled(estimator) == settled


def test_too_much_work() -> None:
    model = dataclasses.replace(
        make_model(),
        recipe=make_recipe("random_forest_classifier", trees=500),
        y=np.zeros(50_000),
    )
    with pytest.raises(ToolError, match="fewer trees"):
        m.check_effort(model)
    small = make_recipe("random_forest_classifier", trees=500, min_leaf=20)
    m.check_effort(dataclasses.replace(model, recipe=small))
    many = dataclasses.replace(
        make_model("gradient_boosting_classifier"),
        recipe=make_recipe("gradient_boosting_classifier", rounds=1000),
        classes=tuple(str(i) for i in range(20)),
    )
    with pytest.raises(ToolError, match="at most 500 rounds"):
        m.check_effort(many)


@pytest.mark.parametrize(("fields", "rows"), [(21, 60), (15, 30_000)])
def test_too_many_categories(fields: int, rows: int) -> None:
    names = tuple(str(i) for i in range(100))
    model = dataclasses.replace(
        make_model(),
        inputs=tuple(Input(str(i), "category", names) for i in range(fields)),
        y=np.zeros(rows),
    )
    with pytest.raises(ToolError, match="fewer fields with categories"):
        m.check_effort(model)
    m.check_effort(dataclasses.replace(model, inputs=model.inputs[:12]))


def test_more_neighbours_than_samples() -> None:
    model = make_model("nearest_neighbour_classifier")
    recipe = make_recipe("nearest_neighbour_classifier", neighbours=61)
    with pytest.raises(ToolError, match="61 are more than the 60 samples"):
        trained(dataclasses.replace(model, recipe=recipe))


@pytest.mark.parametrize("text", ["", "a", "0", "201", "5,5,5,5", "1.5", "-3", "²"])
def test_wrong_layers(text: str) -> None:
    with pytest.raises(ToolError, match="layers"):
        m.layer_sizes(text)


def test_layers() -> None:
    assert m.layer_sizes(" 60, 30 ") == (60, 30)


def test_seeds_of_any_size() -> None:
    assert make_recipe("logistic_regression", -1).seed == 2**32 - 1
    assert make_recipe("logistic_regression", 10**30).seed == 10**30 % 2**32


def test_no_probabilities() -> None:
    model = make_model("support_vector_classifier")
    with pytest.raises(ToolError, match="no probabilities"):
        m.probabilities(model, trained(model), model.x)


def test_predicting_in_portions(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model()
    estimator = trained(model)
    whole = m.predict(estimator, X)
    monkeypatch.setattr(m, "CHUNK", 7)
    np.testing.assert_array_equal(m.predict(estimator, X), whole)
    assert m.predict(estimator, X[:0]).shape == (0,)
    assert m.probabilities(model, estimator, X[:0]).shape == (0, 3)
    context = RunContext()
    context.cancel()
    with pytest.raises(CancelledError):
        m.predict(estimator, X, context)


def test_errors_of_scikit_learn_are_translated() -> None:
    for text, wanted in (
        ("empty vocabulary; perhaps", "no words"),
        ("matrix not positive definite", "stable"),
        ("numpy.float64\nsomething", "other fields"),
    ):
        with pytest.raises(ToolError, match=wanted) as error, m.learning():
            raise ValueError(text)
        assert "\n" not in str(error.value)
        assert "numpy" not in str(error.value)
    with pytest.raises(ToolError, match="memory"), m.learning():
        raise MemoryError


def test_warnings_are_hidden_in_all_threads_and_come_back() -> None:
    before = list(warnings.filters)
    start = threading.Barrier(2)

    def work(rounds: int) -> None:
        start.wait()
        for _ in range(rounds):
            with m.learning():
                warnings.warn("hidden", stacklevel=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inside = list(warnings.filters)
        threads = [threading.Thread(target=work, args=(n,)) for n in (50, 80)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert list(warnings.filters) == inside
    assert list(warnings.filters) == before


# --- scores


def test_scores_of_a_confusion_matrix() -> None:
    """Worked out by hand: 10 samples, 7 right."""
    matrix = scores.confusion(
        np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2]),
        np.array([0, 0, 0, 0, 1, 1, 1, 0, 2, 0]),
        4,
    )
    assert matrix.tolist() == [[4, 1, 0, 0], [1, 2, 0, 0], [1, 0, 1, 0], [0] * 4]
    first, second, third, never = scores.class_scores(matrix)
    assert (first.precision, first.recall) == (4 / 6, 4 / 5)
    assert first.f1 == pytest.approx(2 * (4 / 6) * (4 / 5) / (4 / 6 + 4 / 5))
    assert (second.samples, second.predicted) == (3, 3)
    assert (third.precision, third.recall) == (1, 1 / 2)
    assert (never.precision, never.recall, never.f1) == (None, None, None)
    found = scores.classification(matrix)
    assert found["Accuracy"] == 0.7
    assert found["Balanced accuracy"] == pytest.approx((4 / 5 + 2 / 3 + 1 / 2) / 3)
    chance = (6 * 5 + 3 * 3 + 1 * 2) / 100
    assert found["Kappa"] == pytest.approx((0.7 - chance) / (1 - chance))


def test_kappa_of_one_class_has_no_meaning() -> None:
    assert scores.classification(np.array([[5, 0], [0, 0]]))["Kappa"] is None


def test_scores_of_numbers() -> None:
    found = scores.regression(np.array([1.0, 2, 3, 6]), np.array([2.0, 2, 1, 6]))
    assert found == {
        "Root mean square error": pytest.approx((5 / 4) ** 0.5),
        "Mean absolute error": 0.75,
        "Mean error": -0.25,
        "Largest error": 2,
        "R squared": pytest.approx(1 - 5 / 14),
    }
    assert scores.regression(np.ones(3), np.zeros(3))["R squared"] is None


def test_parts_for_a_test() -> None:
    model = dataclasses.replace(
        make_model(), y=np.array([0] * 8 + [1] * 4 + [2]), x=X[:13]
    )
    part = scores.test_part(model, 0.25, 1)
    assert np.bincount(model.y[part], minlength=3).tolist() == [2, 1, 0]
    assert part.tolist() == scores.test_part(model, 0.25, 1).tolist()
    assert part.tolist() != scores.test_part(model, 0.25, 2).tolist()
    numbers = make_model("random_forest_regression")
    assert len(scores.test_part(numbers, 0.9, 1)) == 54


def test_folds() -> None:
    model = make_model()
    parts = scores.folds(model, 5, 1)
    assert sorted(np.concatenate(parts).tolist()) == list(range(60))
    # Each class is spread evenly.
    counts = np.array([np.bincount(model.y[p], minlength=3) for p in parts])
    assert np.ptp(counts, axis=0).max() <= 1
    few = dataclasses.replace(model, y=np.array([0] * 57 + [1] + [2] * 2, np.int32))
    with pytest.raises(ToolError, match='"middle" has only 1 samples'):
        scores.folds(few, 2, 1)
    numbers = make_model("random_forest_regression")
    assert [len(p) for p in scores.folds(numbers, 7, 1)] == [9, 9, 9, 9, 8, 8, 8]
    with pytest.raises(ToolError, match="too few"):
        scores.folds(dataclasses.replace(numbers, y=numbers.y[:3]), 4, 1)


def test_groups_stay_together() -> None:
    groups = np.array([5] * 6 + [1] * 4 + [2] * 3 + [9] * 2)
    parts = scores.balanced_groups(groups, 2, 0)
    # By hand: 6 to the first, 4 and 3 to the second, 2 to the first.
    assert parts.tolist() == [0] * 6 + [1] * 7 + [0] * 2
    with pytest.raises(ToolError, match="only 4 areas"):
        scores.balanced_groups(groups, 5, 0)


@pytest.mark.parametrize("seed", [-1, 10**30])
def test_any_seed_can_split(seed: int) -> None:
    model = make_model()
    groups = np.arange(60) // 4
    assert len(scores.folds(model, 3, seed)) == 3
    assert len(scores.folds(model, 3, seed, groups)) == 3
    assert len(scores.test_part(model, 0.5, seed)) > 20


def test_cross_validation_does_not_see_the_answers() -> None:
    """Nearest neighbour with copies of each sample is perfect only if it cheats."""
    y = np.random.default_rng(1).integers(0, 2, 60).astype(np.int32)
    model = dataclasses.replace(
        make_model("nearest_neighbour_classifier"),
        recipe=make_recipe("nearest_neighbour_classifier", neighbours=1),
        x=np.repeat(X[:30], 2, axis=0),
        y=np.repeat(y[:30], 2),
        classes=("a", "b"),
    )
    pairs = np.repeat(np.arange(30), 2)
    context = RunContext()
    cheat = scores.cross_validate(context, model, scores.folds(model, 5, 1))
    honest = scores.cross_validate(context, model, scores.folds(model, 5, 1, pairs))
    assert (cheat.total["Accuracy"] or 0) > 0.75
    assert (honest.total["Accuracy"] or 0) < (cheat.total["Accuracy"] or 0)
    assert honest.sizes == [12] * 5
    assert honest.mean("Accuracy") == pytest.approx(honest.total["Accuracy"])


def test_scaling_is_learned_inside_the_folds() -> None:
    """The prediction of a part is that of a pipeline trained without it."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_model("linear_regression")
    parts = scores.folds(model, 3, 1)
    found = scores.cross_validate(RunContext(), model, parts)
    for test in parts:
        rest = np.setdiff1d(np.arange(60), test)
        direct = make_pipeline(StandardScaler(), Ridge(1)).fit(X[rest], model.y[rest])
        np.testing.assert_allclose(found.predicted[test], direct.predict(X[test]))


def test_a_part_with_all_samples_of_a_class() -> None:
    y = np.array([0] * 30 + [1] * 30, np.int32)
    model = dataclasses.replace(make_model(), y=y, classes=("a", "b"))
    with pytest.raises(ToolError, match="only samples of one class"):
        scores.cross_validate(RunContext(), model, scores.folds(model, 2, 1, y))


# --- the list of tools

library.load()
LISTED = [
    entry
    for entry in catalogue()
    if entry.category == "Machine learning" and entry.id in tools
]


@pytest.mark.parametrize("entry", LISTED, ids=lambda entry: entry.id)
def test_tools_fit_the_catalogue(entry: CatalogueEntry) -> None:
    tool = tools[entry.id]
    inputs = tuple(p.type + ("+" if p.many else "") for p in tool.inputs)
    assert (tool.name, inputs) == (entry.name, entry.inputs)
    assert tool.outputs[0].type == entry.output.removesuffix("+")
    several = len([p for p in tool.outputs if p.type == entry.output[:-1]]) > 1
    assert entry.output.endswith("+") == (several or tool.outputs[0].many)
    assert len(tool.help) > 200
    assert all(port.help for port in tool.inputs)
    for param in tool.params:
        assert param.help, param.name
        if param.default is not REQUIRED:
            assert param.check(param.default) == param.default
    if entry.output == "model":
        assert entry.delivery == ("export",)
    if "in_place" in entry.delivery:
        assert len(tool.outputs) == 1
        same = tool.outputs[0].follows == tool.inputs[0].name
        assert same or tool.outputs[0].type == tool.inputs[0].type != "table"


def test_only_tools_for_images_with_networks_are_missing() -> None:
    planned = {e.id for e in catalogue() if e.category == "Machine learning"}
    missing = {e.id for e in catalogue() if e.engine == "onnxruntime"}
    assert planned - {e.id for e in LISTED} == missing & planned
