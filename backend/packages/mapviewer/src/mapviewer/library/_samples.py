"""Rows of tables and cells of rasters as samples for models. See :mod:`_models`."""

from __future__ import annotations

import collections
import dataclasses
import datetime
import itertools
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, LiteralString

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector, unique_name
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _scores
from mapviewer.library._fields import (
    FIELDS_HELP,
    RANDOM,
    Rows,
    as_text,
)
from mapviewer.library._models import Input, Kind, Model, Numbers
from mapviewer.library._raster import Reader
from mapviewer.library._raster_math import Cells, Window, label
from mapviewer.library._shapes import metric_of, transformed
from mapviewer.postgis import Column
from mapviewer.tools import Param, Port

SAMPLES = Port(
    "samples", "table", help="Table or layer with the fields and the known answers"
)
MODEL = Port("model", "model", help="Model file made by one of the training tools")
MODEL_RESULT = Port("result", "model")

FIELDS = Param(
    "fields",
    "text",
    "",
    help=f"What the model learns from. {FIELDS_HELP}; if empty, all fields with"
    " numbers, categories or yes and no, except those that look like an id",
)
CATEGORY_FIELDS = Param(
    "category_fields",
    "text",
    "",
    help=f"Fields with numbers that are codes, not amounts. {FIELDS_HELP}",
)
MISSING = Param(
    "missing",
    "choice",
    "leave out",
    choices=("leave out", "fill in"),
    help="Rows with an empty field: leave them out and predict nothing for them, or"
    " fill in the middle value or the most common category of the samples",
)
TEST_SHARE = Param(
    "test_share",
    "number",
    0.25,
    minimum=0,
    maximum=0.9,
    help="Share of the samples to test the model with; 0 for no test",
)
BATCH = 20_000
"""Rows that are read at once."""
_FEW = 10
"""Samples of a rare class that are kept, if some have to be left out."""


# --- fields


@dataclasses.dataclass(slots=True, frozen=True)
class Labels:
    """The classes in a field.

    Attributes:
        names: The classes in order.
        type: PostgreSQL type of the field for predictions.
    """

    names: tuple[str, ...]
    type: str


def _magnitude(value: sql.Composable) -> sql.Composable:
    """Return a number, or NULL for NaN, infinity and impossible values."""
    return sql.SQL(
        "(CASE WHEN {v} BETWEEN -1e30 AND 1e30 THEN ({v})::double precision END)"
    ).format(v=value)


def text_value(rows: Rows, name: str) -> sql.Composable:
    """Return a field as text for categories; NULL if there is nothing in it."""
    column = rows.column(name)
    value = as_text(column, rows.ref(name))
    if column.is_text:
        return sql.SQL("nullif(btrim({}), '')").format(value)
    if column.is_number and "int" not in column.type:
        return sql.SQL("(CASE WHEN {n} BETWEEN -1e30 AND 1e30 THEN {t} END)").format(
            n=rows.ref(name), t=value
        )
    return value


def number_value(rows: Rows, name: str) -> sql.Composable:
    """Return a field as a number: amounts, 0 and 1, or days since 1970."""
    column, ref = rows.column(name), rows.ref(name)
    if column.is_number:
        return _magnitude(ref)
    if column.kind == "boolean":
        return sql.SQL("({})::integer::double precision").format(ref)
    if column.kind in ("date", "datetime"):
        return sql.SQL(
            "(CASE WHEN isfinite({v}) THEN"
            " (extract(epoch FROM {v}) / 86400)::double precision END)"
        ).format(v=ref)
    raise ToolError(f'"{name}" does not hold numbers, but {column.type}')


def looks_like_id(name: str) -> bool:
    """Whether a field only tells rows apart, going by its name."""
    lower = name.lower()
    return lower in ("id", "fid", "objectid", "gid") or lower.endswith("_id")


def _values(rows: Rows, name: str, limit: int) -> list[str]:
    """Return the different values of a field as text, at most ``limit + 1``."""
    query = sql.SQL(
        "SELECT v FROM (SELECT DISTINCT {} AS v FROM {} AS t) AS s"
        ' WHERE v IS NOT NULL ORDER BY v COLLATE "C" LIMIT {}'
    ).format(text_value(rows, name), rows.source, sql.Literal(limit + 1))
    return [value for (value,) in rows.query(query)]


def _too_long(values: Sequence[str]) -> bool:
    return any(len(value) > m.MAX_NAME for value in values)


def _category(rows: Rows, name: str) -> Input:
    values = _values(rows, name, m.MAX_CATEGORIES)
    if not values:
        raise ToolError(f'"{name}" is empty in all rows')
    if len(values) > m.MAX_CATEGORIES or _too_long(values):
        raise ToolError(
            f'"{name}" has more than {m.MAX_CATEGORIES} different values, or very long'
            " ones, which is too much for a category; leave the field out"
        )
    return Input(name, "category", tuple(values))


def choose_inputs(
    rows: Rows, fields: str, category_fields: str, *, exclude: Sequence[str] = ()
) -> tuple[Input, ...]:
    """Return the fields to learn from.

    Args:
        rows: The table.
        fields: Names typed by the user; empty for all that make sense.
        category_fields: Names of fields that hold codes.
        exclude: The predicted field and others that must not be used.

    Raises:
        ToolError: If a field cannot be used, or there is none.
    """
    names, codes = rows.groups(fields), rows.groups(category_fields)
    for name in [*names, *codes]:
        if name in exclude:
            raise ToolError(
                f'"{name}" is what the model should find out, or a part of it, so it'
                " cannot learn from it"
            )
    if stray := [name for name in codes if names and name not in names]:
        raise ToolError(f'category_fields: "{stray[0]}" is not one of the fields')
    if not names:
        names = _all_fields(rows, codes, exclude)
    found = []
    for name in names:
        kind = rows.column(name).kind
        if name in codes or kind == "text":
            found.append(_category(rows, name))
        elif kind in ("number", "boolean"):
            found.append(Input(name, kind))
        elif kind in ("date", "datetime"):
            found.append(Input(name, "date"))
        else:
            raise ToolError(f'"{name}" holds {rows.column(name).type}, not usable here')
    if not found:
        raise ToolError("There is no field to learn from")
    if len(found) > m.MAX_INPUTS:
        raise ToolError(f"Choose at most {m.MAX_INPUTS} fields")
    if long := [i.name for i in found if len(i.name) > m.MAX_NAME]:
        raise ToolError(f'The name "{long[0]}" is too long')
    return tuple(found)


def _all_fields(rows: Rows, codes: Sequence[str], exclude: Sequence[str]) -> list[str]:
    """Return the fields that make sense without asking, and log which."""
    names, skipped = [], []
    for column in rows.columns:
        name = column.name
        if name in exclude:
            continue
        if name not in codes:
            if looks_like_id(name) or column.kind not in ("number", "text", "boolean"):
                skipped.append(name)
                continue
            if column.is_text:
                values = _values(rows, name, m.MAX_CATEGORIES)
                if not 1 < len(values) <= m.MAX_CATEGORIES or _too_long(values):
                    skipped.append(name)
                    continue
        names.append(name)
    if skipped:
        rows.context.log(
            f"Fields that are not used: {', '.join(skipped)}. Name the fields to use"
            " if that is wrong"
        )
    if names:
        rows.context.log(f"Learning from {', '.join(names)}")
    return names


def input_value(rows: Rows, field: Input) -> sql.Composable:
    """Return the value of an input for a query: text for categories and texts.

    Raises:
        ToolError: If the field holds another kind of data than in training.
    """
    column = rows.column(field.name)
    if field.kind == "text":
        if not column.is_text:
            raise ToolError(f'"{field.name}" does not hold text')
        return text_value(rows, field.name)
    if field.kind == "category":
        return text_value(rows, field.name)
    fits = {
        "number": column.is_number,
        "boolean": column.kind == "boolean",
        "date": column.kind in ("date", "datetime"),
    }
    if not fits[field.kind]:
        what = {"number": "numbers", "boolean": "yes and no", "date": "dates"}
        raise ToolError(
            f'"{field.name}" holds {column.type}, but the model was trained with'
            f" {what[field.kind]} in this field"
        )
    return number_value(rows, field.name)


def labels_of(rows: Rows, name: str) -> Labels:
    """Return the classes in a field.

    Raises:
        ToolError: If there are too many, or only one.
    """
    column = rows.column(name)
    values = _values(rows, name, m.MAX_CLASSES)
    if len(values) > m.MAX_CLASSES or _too_long(values):
        raise ToolError(
            f'"{name}" has more than {m.MAX_CLASSES} different values, or very long'
            " ones, so these are no classes; for amounts, train a regression"
        )
    if not values:
        raise ToolError(f'"{name}" is empty in all rows, so there is nothing to learn')
    if len(values) == 1:
        raise ToolError(
            f'"{name}" has only the class "{values[0]}"; a classifier needs samples of'
            " at least two classes"
        )
    return sorted_labels(column, values)


def sorted_labels(column: Column, values: Sequence[str]) -> Labels:
    """Return classes in the order of their type, and the type to write them in."""
    if column.kind == "boolean":
        return Labels(tuple(sorted(values)), "boolean")
    if not column.is_number:
        return Labels(tuple(values), "text")
    ordered = tuple(sorted(values, key=float))
    whole = all(v.removeprefix("-").isdecimal() for v in values)
    return Labels(ordered, "bigint" if whole else "double precision")


# --- samples


@dataclasses.dataclass(slots=True)
class Samples:
    """Samples in the form that models are trained on.

    Attributes:
        fids: Row ids.
        x: Inputs; see :class:`mapviewer.library._models.Model`.
        y: The answers.
        texts: Texts for a text classifier.
        rows: Rows with an answer, before some were chosen.
    """

    fids: Numbers
    x: Numbers
    y: Numbers
    texts: list[str]
    rows: int


def _codes(values: Sequence[Any], names: Sequence[str]) -> Numbers:
    """Return the place of each value in a list; NaN if it is not there."""
    places = {name: float(i) for i, name in enumerate(names)}
    return np.array([places.get(v, np.nan) for v in values], float)


def matrix(inputs: Sequence[Input], columns: Sequence[Sequence[Any]]) -> Numbers:
    """Return the values of the inputs as numbers, by row and input."""
    parts = [
        _codes(values, field.categories)
        if field.kind == "category"
        else np.array(values, float)
        for field, values in zip(inputs, columns, strict=True)
    ]
    return np.column_stack(parts)


def target_value(rows: Rows, name: str, labels: Labels | None) -> sql.Composable:
    """Return the answers for a query: text for classes, else numbers."""
    return text_value(rows, name) if labels else number_value(rows, name)


def read_training(
    rows: Rows,
    inputs: Sequence[Input],
    target: str,
    labels: Labels | None,
    *,
    missing: str,
    limit: int,
    seed: int,
) -> Samples:
    """Read the rows that have an answer, in the order of their ids.

    If there are more than allowed, some are chosen at random: from each class its
    share, but at least a few of a rare one.

    Raises:
        ToolError: If there are none.
    """
    limit = min(limit, m._MAX_CELLS // len(inputs))
    values = [input_value(rows, field) for field in inputs]
    answer = target_value(rows, target, labels)
    listed = [sql.SQL("{} AS {}").format(answer, sql.Identifier("y"))]
    listed += [
        sql.SQL("{} AS {}").format(value, sql.Identifier(f"x{i}"))
        for i, value in enumerate(values)
    ]
    complete = [sql.SQL("s.{} IS NOT NULL").format(sql.Identifier("y"))]
    filled = [
        sql.SQL("s.{} IS NOT NULL").format(sql.Identifier(f"x{i}"))
        for i in range(len(values))
    ]
    joined = sql.SQL(" OR " if missing == "fill in" else " AND ").join(filled)
    complete.append(sql.SQL("({})").format(joined))
    group = sql.SQL("s.y" if labels else "1")
    key = rows.values(str(seed))
    query = sql.SQL(
        "WITH s AS (SELECT t.fid, {listed}, {random} AS r FROM {source} AS t),"
        " c AS (SELECT s.*, row_number() OVER"
        " (PARTITION BY {group} ORDER BY s.r, s.fid) AS place,"
        " count(*) OVER (PARTITION BY {group}) AS size, count(*) OVER () AS total"
        " FROM s WHERE {complete})"
        " SELECT * FROM c WHERE total <= {limit} OR place <= greatest({few},"
        " floor(size * {left}::double precision / total)) ORDER BY fid"
    ).format(
        listed=sql.SQL(", ").join(listed),
        random=sql.SQL(RANDOM).format(key),
        source=rows.source,
        group=group,
        complete=sql.SQL(" AND ").join(complete),
        limit=sql.Literal(limit),
        few=sql.Literal(_FEW if labels else 0),
        left=sql.Literal(limit - _FEW * (len(labels.names) if labels else 0)),
    )
    found = rows.query(query)
    if not found:
        raise ToolError(
            f'No row has a value in "{target}" and in the other fields, so there is'
            " nothing to learn from"
        )
    total = found[0][-1]
    if total > len(found):
        rows.context.log(
            f"{len(found):,} of {total:,} samples are used, chosen at random",
            "warning",
        )
    (everything,) = rows.query(
        sql.SQL("SELECT count(*) FROM {} AS t").format(rows.source)
    )[0]
    if everything > total:
        rows.context.log(
            f"{everything - total:,} rows are left out: they have no answer or empty"
            " fields",
            "warning",
        )
    columns = list(zip(*found, strict=True))
    y = _codes(columns[1], labels.names) if labels else np.array(columns[1], float)
    if inputs[0].kind == "text":
        texts = list(columns[2])
        x = np.empty((len(found), 0))
    else:
        texts = []
        x = matrix(inputs, columns[2 : 2 + len(inputs)])
    good = ~np.isnan(y)
    if not good.all():
        # Only if the classes are those of a model, and not of this table.
        rows.context.log(
            f"{int((~good).sum()):,} rows have classes that the model does not know,"
            " and are left out",
            "warning",
        )
    return Samples(
        np.array(columns[0], np.int64)[good],
        x[good],
        y[good].astype(np.int32) if labels else y,
        list(itertools.compress(texts, good)),
        total,
    )


def without_empty_classes(samples: Samples, labels: Labels) -> tuple[Samples, Labels]:
    """Leave out classes whose rows were all left out.

    Raises:
        ToolError: If only one class is left.
    """
    used = np.unique(samples.y)
    if len(used) < 2:
        raise ToolError(
            "Only rows of one class have values in all fields; a classifier needs"
            " samples of at least two classes"
        )
    names = tuple(labels.names[i] for i in used)
    samples.y = np.searchsorted(used, samples.y).astype(np.int32)
    return samples, Labels(names, labels.type)


def check_fields(rows: Rows, model: Model, extra: Sequence[str] = ()) -> None:
    """Raise if a table does not have all the fields that a model needs."""
    missing = [n for n in [*model.names, *extra] if n not in rows.names]
    if missing:
        listed = ", ".join(f'"{name}"' for name in missing)
        raise ToolError(
            f"{rows.data.name or 'The input'} does not have the"
            f" field{'s' if len(missing) > 1 else ''} {listed}, which the model needs."
            f" It was trained with {', '.join(model.names)}"
        )


@dataclasses.dataclass(slots=True, frozen=True)
class Batch:
    """Some rows for a model.

    Attributes:
        fids: Row ids.
        samples: Numbers or texts for :func:`mapviewer.library._models.predict`.
        good: Which of them can be predicted.
        extra: Other values that were asked for, by column.
        fraction: How much of the table is done after these rows.
    """

    fids: Numbers
    samples: Numbers
    good: Numbers
    extra: list[tuple[Any, ...]]
    fraction: float


def read_batches(
    rows: Rows, model: Model, extra: Sequence[sql.Composable] = ()
) -> Iterator[Batch]:
    """Read all rows of a table for a model, some at a time, in the order of ids.

    Categories that the model has not seen are missing values; the log tells.

    Args:
        rows: The table.
        model: The model.
        extra: Other values to read, on the alias ``t``.
    """
    check_fields(rows, model)
    values = [input_value(rows, field) for field in model.inputs]
    query = sql.SQL(
        "SELECT t.fid, {} FROM {} AS t WHERE t.fid > {}::bigint ORDER BY t.fid LIMIT {}"
    ).format(
        sql.SQL(", ").join([*values, *extra]),
        rows.source,
        sql.Placeholder("last_fid"),
        sql.Literal(BATCH),
    )
    [(count,)] = rows.query(sql.SQL("SELECT count(*) FROM {} AS t").format(rows.source))
    unseen: dict[str, set[str]] = collections.defaultdict(set)
    last, done, empty = 1 - 2**63, 0, 0
    while done < count:
        rows.context.check_cancelled()
        rows.values.params["last_fid"] = last
        found = rows.query(query)
        if not found:
            break
        columns = list(zip(*found, strict=True))
        inputs = columns[1 : 1 + len(values)]
        for field, given in zip(model.inputs, inputs, strict=True):
            if field.kind == "category":
                unseen[field.name] |= set(given) - {None, *field.categories}
        if model.kind.text:
            samples = np.array([v or "" for v in inputs[0]], dtype=object)
            good = np.array([v is not None for v in inputs[0]])
        else:
            samples = matrix(model.inputs, inputs)
            good = m.usable(model, samples)
        last, done = found[-1][0], done + len(found)
        empty += int((~good).sum())
        yield Batch(
            np.array(columns[0], np.int64),
            samples,
            good,
            columns[1 + len(values) :],
            done / count,
        )
    for name, new in unseen.items():
        if new:
            some = ", ".join(sorted(new)[:5])
            rows.context.log(
                f'"{name}" has values that the model has not seen in training: {some}'
                f"{'...' if len(new) > 5 else ''}. They count as empty",
                "warning",
            )
    if empty:
        rows.context.log(
            f"{empty:,} rows have empty fields, so nothing can be predicted for them",
            "warning",
        )


# --- training


def train_model(
    context: RunContext,
    data: Table,
    kind: Kind,
    settings: Mapping[str, Any],
    *,
    target: str,
    inputs: Sequence[Input] | None = None,
) -> tuple[Model, Any]:
    """Read samples, test a model on some of them, and train it on all.

    Args:
        context: The run.
        data: The table.
        kind: Kind of model.
        settings: Those of the kind, and of the tools: ``fields``,
            ``category_fields``, ``missing``, ``test_share`` and ``seed``.
        target: Field to predict.
        inputs: The fields, if they are chosen already.

    Returns:
        The model and the trained estimator.
    """
    rows = Rows(context, data)
    classify = kind.task == "classification"
    recipe = m.recipe(kind.id, settings, settings["seed"])
    kind.build(recipe.settings, recipe.seed)
    if not classify:
        number_value(rows, target)
    labels = labels_of(rows, target) if classify else None
    if inputs is None:
        inputs = choose_inputs(
            rows, settings["fields"], settings["category_fields"], exclude=[target]
        )
    missing = settings["missing"]
    context.progress(0.05)
    samples = read_training(
        rows,
        inputs,
        target,
        labels,
        missing=missing,
        limit=kind.max_rows,
        seed=recipe.seed,
    )
    if labels:
        samples, labels = without_empty_classes(samples, labels)
    model = Model(
        recipe,
        tuple(inputs),
        target,
        samples.x,
        samples.y,
        texts=tuple(samples.texts),
        classes=labels.names if labels else (),
        class_type=labels.type if labels else "text",
        missing=missing,
        rows=samples.rows,
        created=datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds"),
    )
    if len("".join(samples.texts).encode()) > m.MAX_TEXT:
        raise ToolError("The texts are too long together; use fewer rows")
    return finish(context, model, settings["test_share"])


def finish(context: RunContext, model: Model, test_share: float) -> tuple[Model, Any]:
    """Test a model on some of its samples, and train it on all of them."""
    m.check_effort(model)
    context.log(f"{len(model.y):,} samples")
    context.progress(0.15)
    if test_share > 0:
        quality = _scores.hold_out(context, model, test_share)
        model = dataclasses.replace(model, quality=quality)
    context.progress(0.5)
    estimator = m.train(m.untrained(model), model.samples, model.y)
    if not m.is_settled(estimator):
        context.log(
            "The training stopped before it found a stable result. Allow more steps or"
            " make the model simpler, if there are settings for that",
            "warning",
        )
    context.progress(0.9)
    return model, estimator


# --- rasters


def band_names(readers: Sequence[Reader]) -> list[str]:
    """Return a name for each band of all rasters together.

    It is the description of the band in the file, or its number, counted on from
    one raster to the next. The names fit fields, so that a table of samples and the
    raster it comes from have the same ones.
    """
    names: list[str] = []
    taken = {"fid", "geom"}
    for reader in readers:
        for text in reader.descriptions:
            clean = "".join(c if c.isprintable() else " " for c in text).strip()
            name = unique_name(clean or f"band_{len(names) + 1}", taken)
            taken.add(name)
            names.append(name)
    return names


@dataclasses.dataclass(slots=True, frozen=True)
class Bands:
    """The bands of rasters on one grid, in the order that a model needs."""

    readers: Sequence[Reader]
    inputs: Sequence[Input]
    places: Sequence[tuple[int, int]]
    """Raster and number of the band for each input."""

    def read(self, window: Window) -> Numbers:
        """Return the cells of a window, by cell and input; NaN if missing."""
        parts = []
        for field, (raster, band) in zip(self.inputs, self.places, strict=True):
            values = self.readers[raster].read(band, window).astype(float).ravel()
            values[~(np.abs(values) <= m.LARGEST)] = np.nan
            if field.kind == "category":
                values = _band_codes(values, field.categories)
            elif field.kind == "boolean":
                values[(values != 0) & (values != 1)] = np.nan
            parts.append(values)
        return np.column_stack(parts)


def _band_codes(values: Cells, categories: Sequence[str]) -> Cells:
    found, inverse = np.unique(values, return_inverse=True)
    places = {name: float(i) for i, name in enumerate(categories)}
    codes = [np.nan if np.isnan(v) else places.get(label(v), np.nan) for v in found]
    return np.array(codes, float)[inverse]


MATCH = Param(
    "match_by",
    "choice",
    "name",
    choices=("name", "order"),
    help="Find the band for each field of the model by its name, or take the bands in"
    " the order of the fields, whatever their names are",
)


def match_bands(
    readers: Sequence[Reader], model: Model, match_by: str = "name"
) -> Bands:
    """Find the bands that a model needs.

    Raises:
        ToolError: If some are missing or cannot be used.
    """
    names = band_names(readers)
    places = [(i, band) for i, reader in enumerate(readers) for band in reader.bands]
    for field in model.inputs:
        if field.kind in ("text", "date"):
            raise ToolError(
                f'The model needs {field.kind}s in "{field.name}", which rasters do not'
                " have"
            )
        if field.kind == "category" and not all(map(_is_number, field.categories)):
            raise ToolError(
                f"The model needs the categories {', '.join(field.categories[:5])} in"
                f' "{field.name}", but rasters only have numbers'
            )
    if match_by == "order":
        if len(places) != len(model.inputs):
            raise ToolError(
                f"The model needs {len(model.inputs)} bands, but there are"
                f" {len(places)}: {', '.join(names)}"
            )
        return Bands(readers, model.inputs, places)
    missing = [name for name in model.names if name not in names]
    if missing:
        raise ToolError(
            f"The model needs the bands {', '.join(missing)}, but the rasters have"
            f" {', '.join(names)}. Give all rasters of the training in the same order,"
            " or match the bands by order"
        )
    chosen = [places[names.index(name)] for name in model.names]
    return Bands(readers, model.inputs, chosen)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def typed_classes(model: Model) -> list[Any]:
    """Return the classes as values of the predicted field."""
    match model.class_type:
        case "bigint":
            return [int(c) for c in model.classes]
        case "double precision":
            return [float(c) for c in model.classes]
        case "boolean":
            return [c == "true" for c in model.classes]
        case _:
            return list(model.classes)


CLASS_TYPES: dict[str, LiteralString] = {
    "text": "text",
    "bigint": "bigint",
    "double precision": "double precision",
    "boolean": "boolean",
}
"""Types of predicted classes, as SQL."""


# --- areas


def areas(context: RunContext, layer: Vector, size: float) -> tuple[Numbers, Numbers]:
    """Return the ids of features, and the number of the square that each is in.

    Args:
        context: The run.
        layer: The layer; features without a geometry are left out.
        size: Width of the squares in metres.
    """
    t = Rows(context, layer)
    centre = sql.SQL("ST_Centroid({})").format(
        transformed(sql.SQL("t.geom"), layer.srid, metric_of(context, layer))
    )
    found = t.query(
        sql.SQL(
            "SELECT s.fid, floor(ST_X(p) / {size}), floor(ST_Y(p) / {size}) FROM"
            " (SELECT t.fid, {centre} AS p FROM {source} AS t"
            " WHERE NOT ST_IsEmpty(t.geom)) AS s"
            " WHERE ST_X(p) IS NOT NULL ORDER BY s.fid"
        ).format(
            size=sql.SQL("{}::double precision").format(sql.Literal(size)),
            centre=centre,
            source=t.source,
        )
    )
    if not found:
        raise ToolError(f"{layer.name or 'The layer'} has no features with a geometry")
    data = np.array(found, float)
    _, groups = np.unique(data[:, 1:], axis=0, return_inverse=True)
    return data[:, 0].astype(np.int64), groups.ravel()


# --- samples for a model that exists already


def again(context: RunContext, data: Table, model: Model) -> tuple[Model, Numbers]:
    """Return a model with the rows of a table as its samples, and their ids.

    It has the same recipe, fields and predicted field, but the classes and categories
    are those of the table. For tools that train a model more than once.
    """
    rows = Rows(context, data)
    check_fields(rows, model, [model.target])
    labels = labels_of(rows, model.target) if model.classes else None
    inputs = [
        _category(rows, field.name) if field.kind == "category" else field
        for field in model.inputs
    ]
    kinds = [m.KINDS[r.kind] for r in (model.recipe, *model.members)]
    samples = read_training(
        rows,
        inputs,
        model.target,
        labels,
        missing=model.missing,
        limit=min(kind.max_rows for kind in kinds),
        seed=model.recipe.seed,
    )
    if labels:
        samples, labels = without_empty_classes(samples, labels)
    changed = dataclasses.replace(
        model,
        inputs=tuple(inputs),
        x=samples.x,
        y=samples.y,
        texts=tuple(samples.texts),
        classes=labels.names if labels else (),
        class_type=labels.type if labels else "text",
        rows=samples.rows,
        quality={},
    )
    m.check_effort(changed)
    return changed, samples.fids


def chosen(model: Model, places: Numbers) -> Model:
    """Return a model with only some of its samples."""
    texts = tuple(model.texts[i] for i in places) if model.kind.text else ()
    return dataclasses.replace(model, x=model.x[places], y=model.y[places], texts=texts)


# --- rows without answers


def read_table(
    rows: Rows, inputs: Sequence[Input], *, missing: str, limit: int
) -> tuple[Numbers, Numbers]:
    """Return the ids and inputs of all rows that can be used, by id.

    Raises:
        ToolError: If there are none, or too many.
    """
    values = [input_value(rows, field) for field in inputs]
    found = rows.query(
        sql.SQL("SELECT t.fid, {} FROM {} AS t ORDER BY t.fid LIMIT {}").format(
            sql.SQL(", ").join(values), rows.source, sql.Literal(limit + 1)
        )
    )
    if len(found) > limit:
        raise ToolError(
            f"This tool can use at most {limit:,} rows; take a random sample first"
        )
    if not found:
        raise ToolError(f"{rows.data.name or 'The input'} has no rows")
    columns = list(zip(*found, strict=True))
    fids = np.array(columns[0], np.int64)
    x = matrix(inputs, columns[1:])
    gaps = np.isnan(x)
    good = ~gaps.all(axis=1) if missing == "fill in" else ~gaps.any(axis=1)
    if not good.any():
        raise ToolError("No row has values in the chosen fields")
    if not good.all():
        rows.context.log(
            f"{int((~good).sum()):,} rows have empty fields and are left out",
            "warning",
        )
    return fids[good], x[good]


def scaled(inputs: Sequence[Input], x: Numbers) -> Numbers:
    """Fill gaps, bring fields to the same spread and split categories into 0 and 1."""
    with m.learning("The rows cannot be compared"):
        return np.asarray(m.prepare(inputs, scale=True).fit_transform(x), float)


def by_size(numbers: Numbers) -> Numbers:
    """Number groups anew: 1 for the largest, and 0 for rows without a group.

    Args:
        numbers: Group of each row in any order; negative for none.
    """
    result = np.zeros(len(numbers), np.int64)
    used, first, counts = np.unique(numbers, return_index=True, return_counts=True)
    order = [i for i in np.lexsort((first, -counts)) if used[i] >= 0]
    for new, i in enumerate(order, 1):
        result[numbers == used[i]] = new
    return result


@dataclasses.dataclass(slots=True, frozen=True)
class AreaLabels:
    """The classes of a layer.

    Attributes:
        names: The classes in order.
        of: Class by id of the feature; features without one are left out.
    """

    names: tuple[str, ...]
    of: dict[int, str]


def labels_of_areas(rows: Rows, field: str) -> AreaLabels:
    """Return the class of each feature of a layer.

    Raises:
        ToolError: If there is no class.
    """
    query = sql.SQL("SELECT t.fid, {} FROM {} AS t").format(
        text_value(rows, field), rows.source
    )
    found = {fid: value for fid, value in rows.query(query) if value is not None}
    if not found:
        raise ToolError(f'"{field}" is empty in all rows')
    names = sorted_labels(rows.column(field), sorted(set(found.values()))).names
    return AreaLabels(names, found)
