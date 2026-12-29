"""Machine learning: using trained models on layers, tables and rasters."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library._classes import class_layout, log_classes
from mapviewer.library._fields import RESULT, ROWS, Rows, check_name, new_field
from mapviewer.library._models import Model, Numbers
from mapviewer.library._raster import (
    YES_NO,
    Field,
    Layout,
    add_fields,
    named,
    open_all,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTERS = Port(
    "rasters",
    "raster",
    many=True,
    help="Rasters with the bands that the model was trained with, in the same order;"
    " all are read on the cells of the first",
)
RASTER_RESULT = Port("result", "raster")
BLOCK = 1024
_PAIRS = 2000
"""Samples from which the usual distance between samples is measured."""


@tools.tool(
    "predict_to_layer_or_table",
    "Predict to layer or table",
    inputs=[ROWS, s.MODEL],
    outputs=[RESULT],
    params=[new_field("prediction")],
)
def predict_to_layer_or_table(
    context: RunContext, rows: Table, model: File, new_field: str
) -> Table:
    """Write what a trained model predicts for each row to a new field.

    The table needs the same fields as the samples of the training, with the same names
    and kinds of data. Rows with an empty field stay without a prediction, unless the
    model was trained to fill gaps in; then only rows without any value do. A category
    that did not occur in the training counts as empty, and the log tells.

    Classes are written as they were in the samples: as text, number or yes and no.
    A Gaussian process also gives the field ``uncertainty``, one standard deviation, and
    a quantile regression ``low`` and ``high``, the ends of the usual range.
    """
    t = Rows(context, rows)
    t.new(new_field)
    known, estimator = m.load_for(context, model, "classification", "regression")
    s.check_fields(t, known)
    classes = s.typed_classes(known)
    type_ = s.CLASS_TYPES[known.class_type] if classes else "double precision"
    more = [] if classes else list(m.spread(estimator, known.samples[:1]))
    fields: list[Field] = [
        (new_field, type_),
        *((name, "double precision") for name in more),
    ]

    def predicted() -> Iterator[tuple[Any, ...]]:
        for batch in s.read_batches(t, known):
            chosen = batch.samples[batch.good]
            values = m.predict(estimator, chosen, context)
            fids = batch.fids[batch.good].tolist()
            if classes:
                yield from zip(fids, (classes[int(v)] for v in values), strict=True)
            else:
                extra = m.spread(estimator, chosen, context).values()
                yield from zip(
                    fids, values.tolist(), *(e.tolist() for e in extra), strict=True
                )
            context.progress(0.1 + 0.8 * batch.fraction)

    return add_fields(
        t.ws,
        context,
        rows,
        fields,
        predicted(),
        name=rows.name,
        geometry=isinstance(rows, Vector),
    )


@tools.tool(
    "predict_class_probabilities",
    "Predict class probabilities",
    inputs=[ROWS, s.MODEL],
    outputs=[RESULT],
    params=[Param("prefix", "text", "p_", help="Start of the names of the new fields")],
)
def predict_class_probabilities(
    context: RunContext, rows: Table, model: File, prefix: str
) -> Table:
    """Write how likely each class is for each row, one new field for each class.

    The probabilities of a row are between 0 and 1 and add up to 1. They are what the
    model believes: a random forest is often too careful, and naive Bayes too sure. A
    field is named after its class, with the prefix.

    The table needs the same fields as the samples of the training. Rows with an empty
    field, or a category that did not occur in the training, stay without
    probabilities, unless the model was trained to fill gaps in. Support vector
    classifiers have no probabilities.
    """
    t = Rows(context, rows)
    known, estimator = m.load_for(context, model, "classification")
    s.check_fields(t, known)
    if not m.has_probabilities(estimator):
        m.probabilities(known, estimator, known.samples[:0])
    names = [f"{prefix}{name}"[:60] for name in known.classes]
    for name in names:
        check_name(name)
    fields: list[Field] = [(name, "double precision") for name in names]

    def predicted() -> Iterator[tuple[Any, ...]]:
        for batch in s.read_batches(t, known):
            shares = m.probabilities(
                known, estimator, batch.samples[batch.good], context
            )
            for fid, row in zip(
                batch.fids[batch.good].tolist(), shares.tolist(), strict=True
            ):
                yield fid, *row
            context.progress(0.1 + 0.8 * batch.fraction)

    return add_fields(
        t.ws,
        context,
        rows,
        fields,
        predicted(),
        name=rows.name,
        geometry=isinstance(rows, Vector),
    )


def to_raster(
    context: RunContext,
    rasters: Sequence[Raster],
    model: Model,
    match_by: str,
    layout: Layout,
    function: Callable[[Numbers], Numbers],
    name: str,
) -> Raster:
    """Calculate a raster from the cells that a model can use.

    Args:
        context: The run.
        rasters: The input.
        model: Says which bands are needed.
        match_by: How to find them.
        layout: How the result is stored.
        function: Gets the inputs by cell and field; returns the values by cell, or by
            band and cell.
        name: What the result is, for its name.
    """
    count = len(layout.descriptions)
    empty = 0
    with open_all(rasters, context) as readers:
        bands = s.match_bands(readers, model, match_by)
        grid = readers[0].grid

        def part(window: Window) -> Cells:
            nonlocal empty
            cells = bands.read(window)
            good = m.usable(model, cells)
            result = np.full((count, len(cells)), np.nan)
            if good.any():
                result[:, good] = function(cells[good])
            empty += int((~good).sum())
            top, bottom, left, right = window
            shaped = result.reshape(count, bottom - top, right - left)
            return shaped[0] if count == 1 else shaped

        ws = Workspace.of(context)
        result = write(
            ws,
            context,
            grid,
            layout,
            part,
            name=named(rasters[0], name),
            size=BLOCK if len(model.inputs) <= 40 else BLOCK // 2,
        )
    if empty == grid.cells:
        context.log(
            "No cell has values in all bands, so the result is empty", "warning"
        )
    return result


@tools.tool(
    "predict_to_raster",
    "Predict to raster",
    inputs=[RASTERS, s.MODEL],
    outputs=[RASTER_RESULT],
    params=[s.MATCH],
)
def predict_to_raster(
    context: RunContext, rasters: Sequence[Raster], model: File, match_by: str
) -> Raster:
    """Predict a class or number for each cell from the bands of rasters.

    Train the model on the table that "Extract training pixels" makes from the same
    rasters. The bands are found by their names: the description of the band, or
    ``band_1``, ``band_2`` and so on, counted through all rasters. Their values must
    have the same meaning and scale as in the training.

    Classes that are whole numbers keep them. Others are numbered from 1 in the order
    of their names; the log says which number stands for which class. Each class gets a
    colour. A Gaussian process also gives a band with one standard deviation, and a
    quantile regression bands with the ends of the usual range.

    Cells without data in one of the bands stay empty, unless the model was trained to
    fill gaps in; then only cells without any data do.
    """
    known, estimator = m.load_for(context, model, "classification", "regression")
    if known.classes:
        numbers = s.typed_classes(known) if known.class_type == "bigint" else None
        stored = class_layout(known.classes, numbers, name=known.target)
        result = to_raster(
            context,
            rasters,
            known,
            match_by,
            stored.layout,
            lambda cells: stored.cells(m.predict(estimator, cells, context)),
            known.target,
        )
        log_classes(context, known.classes, stored)
        return result
    more = list(m.spread(estimator, known.samples[:1]))

    def values(cells: Numbers) -> Numbers:
        extra = m.spread(estimator, cells, context).values()
        return np.stack([m.predict(estimator, cells, context), *extra])

    return to_raster(
        context,
        rasters,
        known,
        match_by,
        Layout(descriptions=(known.target, *more)),
        values,
        known.target,
    )


@tools.tool(
    "prediction_uncertainty_raster",
    "Prediction uncertainty raster",
    inputs=[RASTERS, s.MODEL],
    outputs=[RASTER_RESULT],
    params=[
        Param(
            "measure",
            "choice",
            "chance of being wrong",
            choices=("chance of being wrong", "small lead", "entropy"),
            help="For classes: 1 minus the highest probability, 1 minus the lead of the"
            " best class over the second, or how evenly all classes are spread",
        ),
        s.MATCH,
    ],
)
def prediction_uncertainty_raster(
    context: RunContext,
    rasters: Sequence[Raster],
    model: File,
    measure: str,
    match_by: str,
) -> Raster:
    """Show for each cell how unsure a model is, for example to plan more samples.

    For a classifier, all measures are 0 where one class is certain. "Small lead" and
    "entropy" are 1 where the best two, or all, classes are equally likely. Support
    vector classifiers have no probabilities, so they cannot be used.

    For a regression, the result is in the unit of the predicted number: one standard
    deviation for a Gaussian process, the standard deviation between the trees for a
    random forest, and the width of the range for a quantile regression. Other
    regressions do not know how unsure they are.

    This only shows doubt between things that the model knows. For cells that are
    unlike all samples, use "Area where the model applies".
    """
    known, estimator = m.load_for(context, model, "classification", "regression")
    if known.classes:
        m.probabilities(known, estimator, known.samples[:0])

        def values(cells: Numbers) -> Numbers:
            shares = m.probabilities(known, estimator, cells, context)
            return doubt(shares, measure)

    else:
        values = _regression_spread(context, known, estimator)
    return to_raster(
        context,
        rasters,
        known,
        match_by,
        Layout(descriptions=("uncertainty",)),
        values,
        "uncertainty",
    )


def doubt(shares: Numbers, measure: str) -> Numbers:
    """Return the uncertainty of each row of probabilities, from 0 to 1."""
    if measure == "chance of being wrong":
        return 1 - shares.max(axis=1)
    if measure == "small lead":
        best = np.sort(shares, axis=1)
        return 1 - (best[:, -1] - best[:, -2])
    with np.errstate(divide="ignore", invalid="ignore"):
        parts = np.where(shares > 0, -shares * np.log(shares), 0)
    return np.clip(parts.sum(axis=1) / np.log(shares.shape[1]), 0, 1)


def _regression_spread(
    context: RunContext, model: Model, estimator: Any
) -> Callable[[Numbers], Numbers]:
    names = list(m.spread(estimator, model.samples[:1]))
    if names == ["uncertainty"]:
        return lambda x: m.spread(estimator, x, context)["uncertainty"]
    if names:

        def width(x: Numbers) -> Numbers:
            found = m.spread(estimator, x, context)
            return found["high"] - found["low"]

        return width
    if model.recipe.kind != "random_forest_regression":
        raise ToolError(
            f"A {model.kind.name} does not know how unsure it is; use a random forest,"
            " a Gaussian process or a quantile regression"
        )

    def between_trees(x: Numbers) -> Numbers:
        with m.learning("The model cannot predict"):
            inside = np.asarray(estimator[0].transform(x), np.float32)
            total = np.zeros(len(x))
            squares = np.zeros(len(x))
            trees = estimator[-1].estimators_
            for tree in trees:
                context.check_cancelled()
                values = tree.predict(inside)
                total += values
                squares += values**2
        mean = total / len(trees)
        return np.sqrt(np.maximum(0, squares / len(trees) - mean**2))

    return between_trees


@tools.tool(
    "area_where_the_model_applies",
    "Area where the model applies",
    inputs=[RASTERS, s.MODEL],
    outputs=[RASTER_RESULT],
    params=[
        Param(
            "result",
            "choice",
            "yes or no",
            choices=("yes or no", "dissimilarity"),
            help="1 where the model applies and 0 elsewhere, or how unlike the samples"
            " each cell is",
        ),
        s.MATCH,
    ],
)
def area_where_the_model_applies(
    context: RunContext,
    rasters: Sequence[Raster],
    model: File,
    result: str,
    match_by: str,
) -> Raster:
    """Find cells that are like the training samples, so that predictions make sense.

    A model predicts something for any cell, also where conditions are unlike anything
    it has seen. The dissimilarity of a cell is its distance to the most similar sample,
    divided by the usual distance between samples; all bands are brought to the same
    spread first. The model applies where the dissimilarity is not larger than between
    the samples themselves, without their outliers: the third quartile plus 1.5 times
    the distance between the quartiles. The log shows this limit.

    This is the "area of applicability" of Meyer and Pebesma (2021), with the same
    weight for all bands and without parts for cross-validation. Cells without data in
    one of the bands stay empty.
    """
    known = m.read(model)
    m.check_task(known, "classification", "regression")
    if known.kind.text:
        raise ToolError("A text classifier cannot be used with rasters")
    if len(known.y) < 3:
        raise ToolError("The model has too few samples to compare cells with")
    prepare = m.prepare(known.inputs, scale=True)
    with m.learning("The samples cannot be compared"):
        points = np.asarray(prepare.fit_transform(known.x), float)
    tree = cKDTree(points)
    chosen = np.random.default_rng(known.recipe.seed).permutation(len(points))[:_PAIRS]
    usual = mean_distance(points[chosen])
    if not usual > 0:
        raise ToolError("All samples of the model are the same")
    nearest = tree.query(points, k=2)[0][:, 1] / usual
    low, high = np.quantile(nearest, [0.25, 0.75])
    limit = float(nearest[nearest <= high + 1.5 * (high - low)].max())
    context.log(f"The model applies up to a dissimilarity of {limit:.4g}")

    def values(cells: Numbers) -> Numbers:
        context.check_cancelled()
        with m.learning("The cells cannot be compared"):
            places = np.asarray(prepare.transform(cells), float)
        distance = tree.query(places)[0] / usual
        # Rounding must not leave out a cell that is equal to a sample.
        return distance if result == "dissimilarity" else distance <= limit + 1e-9

    layout = (
        Layout(descriptions=("dissimilarity",))
        if result == "dissimilarity"
        else Layout(YES_NO.dtype, YES_NO.nodata, descriptions=("applies",))
    )
    what = "dissimilarity" if result == "dissimilarity" else "where the model applies"
    return to_raster(context, rasters, known, match_by, layout, values, what)


def mean_distance(points: Numbers) -> float:
    """Return the average distance between all pairs of points."""
    total = 0.0
    for start in range(0, len(points), 200):
        block = points[start : start + 200]
        squares = (
            (block**2).sum(axis=1)[:, None]
            + (points**2).sum(axis=1)
            - 2 * block @ points.T
        )
        total += float(np.sqrt(np.maximum(squares, 0)).sum())
    pairs = len(points) * (len(points) - 1)
    return total / pairs if pairs else 0.0
