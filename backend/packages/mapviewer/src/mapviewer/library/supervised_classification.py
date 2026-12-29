"""Remote sensing: classes and numbers for cells or segments, learned from areas."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
from psycopg import sql
from scipy.stats import chi2

from mapviewer.context import RunContext
from mapviewer.data import Raster, Report, ReportTable, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library._classes import class_layout, log_classes
from mapviewer.library._fields import SEED, Rows, random_seed
from mapviewer.library._images import (
    check_amounts,
    chosen_bands,
    names_of,
    read_bands,
    shape_polygons,
    true_areas,
)
from mapviewer.library._models import KINDS, Input, Model, Numbers
from mapviewer.library._raster import (
    Field,
    Layout,
    burn,
    named,
    open_raster,
    read_shapes,
    store_shapes,
    store_table,
)
from mapviewer.library._raster_math import Cells, label_regions
from mapviewer.library.image_classification import (
    AREAS,
    IMAGES,
    MOST,
    RESULT,
    classified,
    known_cells,
    learn_and_classify,
    plain_model,
)
from mapviewer.library.image_segmentation import segments
from mapviewer.library.model_predictions import to_raster
from mapviewer.library.model_samples import training_cells
from mapviewer.library.model_training import save
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

CLASS_FIELD = Param("class_field", "field", help="Field of the areas with the class")
MODEL = Port("model", "model")
_MOST_CELLS = 100_000
"""Cells of each class from which averages and spreads are calculated."""


@dataclasses.dataclass(slots=True, frozen=True)
class Known:
    """Cells whose class is known, with data in all bands.

    Attributes:
        bands: Names of the bands.
        classes: Names of the classes in order.
        numbers: Their numbers, if they are whole numbers.
        cells: The cells of each class, by cell and band.
    """

    bands: list[str]
    classes: list[str]
    numbers: list[int] | None
    cells: list[Numbers]


def _known(
    context: RunContext, images: Sequence[Raster], areas: Vector, field: str
) -> Known:
    t = Rows(context, areas)
    found = training_cells(
        context,
        images,
        t,
        field,
        most_per_class=_MOST_CELLS,
        touching=False,
        seed=0,
    )
    classes, codes, values, type_ = known_cells(context, t, field, found)
    return Known(
        found.names,
        classes,
        [int(c) for c in classes] if type_ == "bigint" else None,
        [values[codes == i] for i in range(len(classes))],
    )


# --- signatures


@tools.tool(
    "training_signatures",
    "Training signatures",
    inputs=[IMAGES, AREAS],
    outputs=[Port("result", "table"), Port("separability", "report")],
    params=[CLASS_FIELD],
)
def training_signatures(
    context: RunContext, images: Sequence[Raster], areas: Vector, class_field: str
) -> dict[str, Any]:
    """Describe the colours of each class, to check training areas before classifying.

    The table has a row for each class and band: the number of cells, their average,
    standard deviation, lowest and highest value. Draw a chart of the averages by band
    to see the spectrum of each class.

    A report says how well each pair of classes can be told apart: the Jeffries-Matusita
    distance is 0 if they look the same and 2 if they never overlap. Below about 1.7
    many cells will be confused; join the classes or draw better areas. It assumes that
    values are spread like a bell, and needs more cells than bands.
    """
    known = _known(context, images, areas, class_field)
    ws = Workspace.of(context)
    lines = [
        (
            name,
            band,
            len(cells),
            float(cells[:, i].mean()),
            float(cells[:, i].std(ddof=1)) if len(cells) > 1 else None,
            float(cells[:, i].min()),
            float(cells[:, i].max()),
        )
        for name, cells in zip(known.classes, known.cells, strict=True)
        for i, band in enumerate(known.bands)
    ]
    table = store_table(
        ws,
        [
            ("class", "text"),
            ("band", "text"),
            ("cells", "bigint"),
            ("average", "double precision"),
            ("standard_deviation", "double precision"),
            ("lowest", "double precision"),
            ("highest", "double precision"),
        ],
        lines,
        name=f"{areas.name} signatures".strip(),
    )
    pairs = []
    for i, first in enumerate(known.classes):
        for j in range(i + 1, len(known.classes)):
            distance = separability(known.cells[i], known.cells[j])
            shown = None if distance is None else round(distance, 4)
            pairs.append([first, known.classes[j], shown])
    if any(pair[2] is None for pair in pairs):
        context.log(
            "Some classes have too few cells, or a band that does not vary, so their"
            " distance is not known",
            "warning",
        )
    pairs.sort(key=lambda pair: (pair[2] is None, pair[2] or 0))
    known_pairs = [pair for pair in pairs if pair[2] is not None]
    report = Report(
        {
            "Classes": len(known.classes),
            **(
                {"Hardest pair": " and ".join(map(str, known_pairs[0][:2]))}
                if known_pairs
                else {}
            ),
        },
        [
            ReportTable(
                "Jeffries-Matusita distance, the hardest pair first",
                ["class", "other class", "distance (0 to 2)"],
                pairs,
            )
        ],
    )
    return {"result": table, "separability": report}


def separability(first: Numbers, second: Numbers) -> float | None:
    """Return the Jeffries-Matusita distance; ``None`` if it is not defined."""
    bands = first.shape[1]
    if min(len(first), len(second)) <= bands:
        return None
    one, other = (np.atleast_2d(np.cov(cells.T)) for cells in (first, second))
    both = (one + other) / 2
    size = np.sqrt(np.diag(both))
    if not (size > 0).all():
        return None
    scale = np.outer(size, size)
    signs, logs = zip(
        *(np.linalg.slogdet(c / scale) for c in (one, other, both)), strict=True
    )
    if min(signs) <= 0 or min(logs) < -30:
        return None
    away = (first.mean(axis=0) - second.mean(axis=0)) / size
    spread = float(away @ np.linalg.solve(both / scale, away)) / 8
    shape = float(logs[2] - (logs[0] + logs[1]) / 2) / 2
    return 2 * (1 - math.exp(-(spread + shape)))


# --- by distance


def _nearest_class(
    context: RunContext,
    images: Sequence[Raster],
    known: Known,
    field: str,
    distance: Callable[[Numbers], Numbers],
    limit: float,
) -> Raster:
    """Give each cell the class with the smallest distance.

    Args:
        context: The run.
        images: The images.
        known: Classes and bands.
        field: Name of the class, for the result.
        distance: Returns the distances by cell and class; NaN if there is none.
        limit: Cells further away than this stay empty.
    """
    stored = class_layout(known.classes, known.numbers, name=field)

    def classify(cells: Numbers) -> Numbers:
        found = distance(cells)
        found = np.where(np.isnan(found), np.inf, found)
        best = found.argmin(axis=1)
        lowest = found[np.arange(len(cells)), best]
        good = np.isfinite(lowest) & (lowest <= limit)
        return stored.cells(np.where(good, best, np.nan))

    model = plain_model(known.bands, field)
    result = classified(context, images, model, stored, classify, field)
    log_classes(context, known.classes, stored)
    return result


@tools.tool(
    "minimum_distance_classification",
    "Minimum distance classification",
    inputs=[IMAGES, AREAS],
    outputs=[RESULT],
    params=[
        CLASS_FIELD,
        Param(
            "same_spread",
            "boolean",
            False,
            help="Bring all bands to the same spread first; needed if they have"
            " different units",
        ),
        Param(
            "most_distance",
            "number",
            None,
            minimum=0,
            help="Leave cells empty that are further from every class, in the unit of"
            " the image, or in standard deviations if the bands get the same spread",
        ),
    ],
)
def minimum_distance_classification(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    same_spread: bool,
    most_distance: float | None,
) -> Raster:
    """Give each cell the class whose average colour is closest.

    From the cells in your areas, only the average of each band is used, so a few cells
    for each class are enough. It is the simplest method, and quick to understand. That
    some classes vary more than others is not considered: use "Maximum likelihood
    classification" for that, if there are enough cells.

    Classes that are whole numbers keep them, others are numbered from 1 in the order of
    their names; the log says which is which. Cells without data in one of the bands
    stay empty.
    """
    known = _known(context, images, areas, class_field)
    scale = np.ones(len(known.bands))
    if same_spread:
        spread = np.concatenate(known.cells).std(axis=0)
        scale = np.where(spread > 0, spread, 1)
    means = np.array([cells.mean(axis=0) for cells in known.cells]) / scale

    def distance(cells: Numbers) -> Numbers:
        return np.stack(
            [np.linalg.norm(cells / scale - mean, axis=1) for mean in means], axis=1
        )

    limit = math.inf if most_distance is None else most_distance
    return _nearest_class(context, images, known, class_field, distance, limit)


@tools.tool(
    "mahalanobis_classification",
    "Mahalanobis classification",
    inputs=[IMAGES, AREAS],
    outputs=[RESULT],
    params=[
        CLASS_FIELD,
        Param(
            "spread",
            "choice",
            "of all classes",
            choices=("of all classes", "of each class"),
            help="Use the average spread for all classes, which needs fewer cells, or"
            " the own spread of each",
        ),
        Param(
            "leave_out",
            "number",
            0,
            minimum=0,
            maximum=0.5,
            help="Leave cells empty that fit their class worse than this share of the"
            " cells of the class normally does, such as 0.01; 0 classifies all cells",
        ),
    ],
)
def mahalanobis_classification(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    spread: str,
    leave_out: float,
) -> Raster:
    """Give each cell the closest class, measured by how much the bands usually vary.

    A difference in a band counts little if the cells of a class differ much there, and
    bands that vary together count only once (Mahalanobis distance). Units of the bands
    do not matter. Unlike maximum likelihood, a class that varies much gets no
    disadvantage, so it can take too many cells if each class has its own spread.

    Classes that are whole numbers keep them, others are numbered from 1 in the order of
    their names; the log says which is which. Cells without data in one of the bands
    stay empty.
    """
    known = _known(context, images, areas, class_field)
    means = [cells.mean(axis=0) for cells in known.cells]
    bands = len(known.bands)
    away = [cells - mean for cells, mean in zip(known.cells, means, strict=True)]
    if spread == "of all classes":
        free = sum(map(len, away)) - len(away)
        shapes = [_whitening(np.concatenate(away), free, "the areas")] * len(away)
    else:
        shapes = [
            _whitening(part, len(part) - 1, f'the areas of "{name}"')
            for name, part in zip(known.classes, away, strict=True)
        ]

    def distance(cells: Numbers) -> Numbers:
        return np.stack(
            [
                (((cells - mean) @ shape.T) ** 2).sum(axis=1)
                for mean, shape in zip(means, shapes, strict=True)
            ],
            axis=1,
        )

    limit = float(chi2.isf(leave_out, bands)) if leave_out else math.inf
    return _nearest_class(context, images, known, class_field, distance, limit)


def _whitening(away: Numbers, free: int, where: str) -> Numbers:
    """Return the matrix that gives differences the same spread in all directions.

    Args:
        away: Differences from the average, by cell and band.
        free: Number of cells minus the averages that were calculated from them.
        where: Which cells these are, for the message.
    """
    if free < away.shape[1]:
        raise ToolError(
            f"There are too few cells in {where} for {away.shape[1]} bands; draw larger"
            " areas or use fewer bands"
        )
    covariance = away.T @ away / free
    size = np.sqrt(np.diag(covariance))
    if (size > 0).all():
        signs = np.linalg.eigvalsh(covariance / np.outer(size, size))
        if signs[0] > 1e-10:
            return np.linalg.inv(np.linalg.cholesky(covariance))
    raise ToolError(
        f"In {where}, a band does not vary, or two bands say exactly the same; draw"
        " larger areas, or leave a band out"
    )


@tools.tool(
    "spectral_angle_mapper",
    "Spectral angle mapper",
    inputs=[IMAGES, AREAS],
    outputs=[RESULT],
    params=[
        CLASS_FIELD,
        Param(
            "most_degrees",
            "number",
            None,
            minimum=0,
            maximum=180,
            help="Leave cells empty whose angle to every class is larger, such as 6",
        ),
    ],
)
def spectral_angle_mapper(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    most_degrees: float | None,
) -> Raster:
    """Give each cell the class with the most similar shape of its spectrum.

    The values of all bands are seen as an arrow, and the class whose average arrow has
    the smallest angle to it wins. The length does not matter, so a slope in the shade
    gets the same class as one in the sun. For the same reason, dark water and dark
    asphalt are easily confused.

    The bands must be reflectance, or at least have no offset, and it works best with
    many bands. Classes that are whole numbers keep them, others are numbered from 1 in
    the order of their names; the log says which is which. Cells without data in one of
    the bands, or with 0 in all of them, stay empty.
    """
    known = _known(context, images, areas, class_field)
    if len(known.bands) < 2:
        raise ToolError("At least two bands are needed to compare the shape of spectra")
    means = np.array([cells.mean(axis=0) for cells in known.cells])
    lengths = np.linalg.norm(means, axis=1)
    if not (lengths > 0).all():
        empty = known.classes[int(lengths.argmin())]
        raise ToolError(f'The cells of "{empty}" are 0 in all bands')
    arrows = means / lengths[:, None]

    def distance(cells: Numbers) -> Numbers:
        size = np.linalg.norm(cells, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            alike = cells / size[:, None]
        # More exact for small angles than the arc cosine.
        near = np.stack([np.linalg.norm(alike - a, axis=1) for a in arrows], axis=1)
        far = np.stack([np.linalg.norm(alike + a, axis=1) for a in arrows], axis=1)
        return np.degrees(2 * np.arctan2(near, far))

    limit = math.inf if most_degrees is None else most_degrees
    return _nearest_class(context, images, known, class_field, distance, limit)


# --- with models


@tools.tool(
    "support_vector_classification",
    "Support vector classification",
    inputs=[IMAGES, AREAS],
    outputs=[RESULT, MODEL],
    params=[CLASS_FIELD, *KINDS["support_vector_classifier"].params, MOST, SEED],
)
def support_vector_classification(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    most_per_class: int,
    seed: int | None,
    **settings: Any,
) -> dict[str, Any]:
    """Classify an image with the borders that keep the largest distance to all samples.

    Good with few cells for each class and many bands. All bands are brought to the same
    spread first. Large images take long, more so with many cells to learn from; at
    most 10,000 cells are possible.

    The model is the second result, to evaluate it or use it for other images. The log
    shows how well it did with a quarter of the cells that were kept back, which is too
    good if the areas are large, because neighbouring cells are alike.

    Classes that are whole numbers keep them, others are numbered from 1 in the order of
    their names; the log says which is which. Cells without data in one of the bands
    stay empty.
    """
    return learn_and_classify(
        context,
        images,
        areas,
        class_field,
        "support_vector_classifier",
        settings,
        most_per_class=most_per_class,
        seed=seed,
    )


@tools.tool(
    "k_nearest_classification",
    "K nearest classification",
    inputs=[IMAGES, AREAS],
    outputs=[RESULT, MODEL],
    params=[CLASS_FIELD, *KINDS["nearest_neighbour_classifier"].params, MOST, SEED],
)
def k_nearest_classification(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    most_per_class: int,
    seed: int | None,
    **settings: Any,
) -> dict[str, Any]:
    """Give each cell the class that most of the cells with similar colours have.

    Each cell is compared with all cells in your areas, and the most similar ones vote.
    Classes can have any shape and consist of several colours, such as fields with
    different crops. All bands are brought to the same spread first.

    The model is the second result, to evaluate it or use it for other images. The log
    shows how well it did with a quarter of the cells that were kept back, which is too
    good if the areas are large, because neighbouring cells are alike.

    Classes that are whole numbers keep them, others are numbered from 1 in the order of
    their names; the log says which is which. Cells without data in one of the bands
    stay empty.
    """
    return learn_and_classify(
        context,
        images,
        areas,
        class_field,
        "nearest_neighbour_classifier",
        settings,
        most_per_class=most_per_class,
        seed=seed,
    )


@tools.tool(
    "neural_network_classification",
    "Neural network classification",
    inputs=[IMAGES, AREAS],
    outputs=[RESULT, MODEL],
    params=[CLASS_FIELD, *KINDS["neural_network_classifier"].params, MOST, SEED],
)
def neural_network_classification(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    most_per_class: int,
    seed: int | None,
    **settings: Any,
) -> dict[str, Any]:
    """Classify an image with a small neural network that learns from areas you know.

    The network sees one cell at a time, not shapes or patterns, so this is not deep
    learning. It can learn borders of any shape, but needs more cells than the other
    methods. All bands are brought to the same spread first. At most 20,000 cells are
    possible.

    The model is the second result, to evaluate it or use it for other images. The log
    shows how well it did with a quarter of the cells that were kept back, which is too
    good if the areas are large, because neighbouring cells are alike.

    Classes that are whole numbers keep them, others are numbered from 1 in the order of
    their names; the log says which is which. Cells without data in one of the bands
    stay empty.
    """
    return learn_and_classify(
        context,
        images,
        areas,
        class_field,
        "neural_network_classifier",
        settings,
        most_per_class=most_per_class,
        seed=seed,
    )


@tools.tool(
    "regression_from_samples",
    "Regression from samples",
    inputs=[
        IMAGES,
        Port("samples", "vector", help="Points or areas where the number was measured"),
    ],
    outputs=[RESULT, MODEL],
    params=[
        Param("value_field", "field", help="Field with the measured number"),
        *KINDS["random_forest_regression"].params,
        SEED,
    ],
)
def regression_from_samples(
    context: RunContext,
    images: Sequence[Raster],
    samples: Vector,
    value_field: str,
    seed: int | None,
    **settings: Any,
) -> dict[str, Any]:
    """Map a number that was measured at some places, such as biomass or salt in soil.

    A random forest learns how the number depends on the bands in the cells of the
    samples, and predicts it for all cells. Heights, slopes and indices are often useful
    as further images. Results never go beyond the lowest and highest measured number.

    An area is used with all its cells, so that a large one counts more; use points for
    single measurements. The model is the second result. The log shows its errors for a
    quarter of the cells that were kept back; for areas this is too good, because their
    cells have the same number and are alike. Cells without data in one of the bands
    stay empty. At most 50,000 cells are used, chosen at random.
    """
    seed = random_seed(context, seed)
    recipe = m.recipe("random_forest_regression", settings, seed)
    t = Rows(context, samples)
    numbers = dict(
        t.query(
            sql.SQL("SELECT t.fid, {} FROM {} AS t").format(
                s.number_value(t, value_field), t.source
            )
        )
    )
    found = training_cells(
        context,
        images,
        t,
        value_field,
        most_per_class=m.MAX_ROWS,
        touching=False,
        seed=seed,
    )
    good = ~np.isnan(found.cells.values).any(axis=1)
    x = found.cells.values[good]
    y = np.array([numbers[fid] for fid in found.fids], float)[good]
    if len(y) < 2:
        raise ToolError("At least two cells with data in all bands are needed")
    total = len(y)
    if total > m.MAX_ROWS:
        chosen = np.random.default_rng(recipe.seed).permutation(total)[: m.MAX_ROWS]
        x, y = x[np.sort(chosen)], y[np.sort(chosen)]
        context.log(f"{m.MAX_ROWS:,} of {total:,} cells are used, chosen at random")
    model = Model(
        recipe,
        tuple(Input(name) for name in found.names),
        value_field,
        x,
        y,
        rows=total,
    )
    model, estimator = s.finish(context, model, 0.25)
    result = to_raster(
        context,
        images,
        model,
        "name",
        Layout(descriptions=(value_field,)),
        lambda cells: m.predict(estimator, cells, context),
        value_field,
    )
    file = save(context, model, estimator, f"{value_field} {model.kind.name}")
    return {"result": result, "model": file}


# --- segments


@tools.tool(
    "object_based_classification",
    "Object-based classification",
    inputs=[
        Port("image", "raster", help="Image with small cells, such as an aerial photo"),
        AREAS,
    ],
    outputs=[Port("result", "vector")],
    params=[
        CLASS_FIELD,
        Param(
            "size",
            "integer",
            20,
            minimum=3,
            maximum=500,
            help="Usual width of a segment in cells; smaller than the objects",
        ),
        Param(
            "smoothness",
            "number",
            10,
            minimum=0.1,
            maximum=200,
            help="Higher values give regular segments, lower ones follow the image more"
            " closely",
        ),
        Param(
            "bands",
            "text",
            "",
            help="Numbers of the bands to use, such as 1, 2, 3; all if empty",
        ),
        Param(
            "join",
            "boolean",
            True,
            help="Join segments of the same class that touch; otherwise each segment"
            " stays, with its probability",
        ),
        SEED,
    ],
)
def object_based_classification(
    context: RunContext,
    image: Raster,
    areas: Vector,
    class_field: str,
    size: int,
    smoothness: float,
    bands: str,
    join: bool,
    seed: int | None,
) -> Vector:
    """Classify whole segments of an image instead of single cells.

    In images with small cells, single cells say little: a roof has bright and dark
    tiles. The image is divided into segments of similar colour first, as in
    "Superpixels", and each is described by the average and the spread of its bands. A
    random forest learns from the segments under your areas and finds the class of all
    others. The result has clean outlines without scattered cells.

    A segment is used for learning if at least half of it lies in areas of one class.
    So draw areas that are larger than the segments, or choose smaller segments.

    Fields: ``class``, ``cells`` and ``area`` in square metres; without joining also
    ``probability``. Cells without data belong to no segment.
    """
    seed = random_seed(context, seed)
    t = Rows(context, areas)
    with open_raster(image) as reader:
        check_amounts(reader)
        chosen = chosen_bands(reader, bands)
        labels, count = segments(context, reader, chosen, size, smoothness)
        if not count:
            raise ToolError(f"{reader.name} has no cells with data")
        grid = reader.grid
        described = np.concatenate(
            [
                np.column_stack(_describe(labels, count, plane))
                for plane in read_bands(reader, chosen, grid.window)
            ],
            axis=1,
        )
        names = [
            f"{name or f'band_{band}'} {what}"
            for band, name in zip(chosen, names_of(reader, chosen), strict=True)
            for what in ("average", "spread")
        ]
        context.progress(0.6)
        of = s.labels_of_areas(t, class_field)
        numbers = {name: i for i, name in enumerate(of.names, 1)}
        truth = burn(
            (
                (shape, numbers[of.of[shape.fid]])
                for shape in read_shapes(t.ws, areas, grid.crs)
                if shape.fid in of.of
            ),
            grid,
            dtype="int32",
        )
        codes = _class_of_segments(labels, count, truth, len(of.names))
        known = codes >= 0
        used = np.unique(codes[known])
        if len(used) < 2:
            raise ToolError(
                "Segments of at least two classes are needed to learn from; draw areas"
                " that cover whole segments, or choose a smaller size"
            )
        if len(used) > m.MAX_CLASSES:
            raise ToolError(f"There are more than {m.MAX_CLASSES} classes")
        classes = [of.names[i] for i in used]
        for i, name in zip(used, classes, strict=True):
            context.log(f"{name}: {int((codes == i).sum()):,} segments to learn from")
        rows = np.flatnonzero(known)[: m.MAX_ROWS]
        model = Model(
            m.recipe(
                "random_forest_classifier",
                {"trees": 200, "max_depth": None, "min_leaf": 1, "balanced": True},
                seed,
            ),
            tuple(Input(name) for name in names),
            class_field,
            described[rows],
            np.searchsorted(used, codes[rows]).astype(np.int32),
            classes=tuple(classes),
        )
        model, estimator = s.finish(context, model, 0.25)
        shares = m.probabilities(model, estimator, described, context)
        best = shares.argmax(axis=1)
        # What is known does not have to be guessed.
        best[rows] = model.y
        if join:
            place = np.zeros(count + 1, np.int64)
            place[1:] = best + 1
            merged = place[labels]
            labels, count = label_regions(merged, merged > 0, diagonal=False)
            first = np.unique(labels.ravel(), return_index=True)
            best = merged.ravel()[first[1][first[0] > 0]] - 1
        areas_ = true_areas(labels, count, grid)
        cells = np.bincount(labels.ravel(), minlength=count + 1)
        return _store_segments(
            context,
            image,
            labels,
            grid,
            [classes[int(i)] for i in best],
            cells,
            areas_,
            None if join else shares[np.arange(count), best],
        )


def _describe(labels: Cells, count: int, plane: Cells) -> tuple[Numbers, Numbers]:
    """Return the average and the spread of a band in each segment."""
    inside = labels > 0
    of, values = labels[inside], plane[inside].astype(np.float64)
    centre = values.mean()
    cells = np.bincount(of, minlength=count + 1)[1:]
    mean = np.bincount(of, values - centre, count + 1)[1:] / cells
    squares = np.bincount(of, (values - centre) ** 2, count + 1)[1:] / cells
    return mean + centre, np.sqrt(np.maximum(squares - mean**2, 0))


def _class_of_segments(
    labels: Cells, count: int, truth: Cells, classes: int
) -> Numbers:
    """Return the class that covers at least half of each segment, or -1."""
    pairs = labels.ravel().astype(np.int64) * (classes + 1) + truth.ravel()
    table = np.bincount(pairs, minlength=(count + 1) * (classes + 1))
    table = table.reshape(count + 1, classes + 1)[1:]
    best = table[:, 1:].argmax(axis=1)
    enough = 2 * table[np.arange(count), best + 1] >= table.sum(axis=1)
    return np.where(enough, best, -1)


def _store_segments(
    context: RunContext,
    image: Raster,
    labels: Cells,
    grid: Any,
    classes: Sequence[str],
    cells: Numbers,
    areas: Numbers,
    certain: Numbers | None,
) -> Vector:
    fields: list[Field] = [
        ("class", "text"),
        ("cells", "bigint"),
        ("area", "double precision"),
    ]
    if certain is not None:
        fields.append(("probability", "double precision"))

    def rows() -> Iterator[tuple[Any, ...]]:
        for geometry, label in shape_polygons(labels, grid):
            line = (
                geometry,
                classes[label - 1],
                int(cells[label]),
                float(areas[label - 1]),
            )
            yield line if certain is None else (*line, float(certain[label - 1]))

    return store_shapes(
        Workspace.of(context),
        context,
        grid.crs,
        fields,
        rows(),
        name=named(image, "classes"),
        shape="ST_MakeValid({})",
    )
