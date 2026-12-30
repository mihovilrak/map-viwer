"""Classes, components and changes from the bands of images."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import rasterio.features
from scipy.spatial import cKDTree
from scipy.stats import chi2
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.covariance import MinCovDet

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library._classes import ClassLayout, class_layout, log_classes
from mapviewer.library._fields import SEED, Rows, random_seed
from mapviewer.library._models import KINDS, Input, Model, Numbers
from mapviewer.library._raster import (
    BAND,
    RESAMPLING,
    YES_NO,
    Field,
    Grid,
    Layout,
    Reader,
    named,
    open_all,
    open_raster,
    read_shapes,
    store_shapes,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library.model_predictions import to_raster
from mapviewer.library.model_samples import training_cells
from mapviewer.library.model_training import save
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

IMAGE = Port("image", "raster", help="Image or other raster; all bands are used")
IMAGES = Port(
    "images",
    "raster",
    many=True,
    help="One or more images; all are read on the cells of the first",
)
AREAS = Port("areas", "vector", help="Areas or points with a known class")
RESULT = Port("result", "raster")
SAME_SPREAD = Param(
    "same_spread",
    "boolean",
    True,
    help="Bring all bands to the same spread first, so that bands with large numbers"
    " do not count more",
)
MOST = Param(
    "most_per_class",
    "integer",
    1000,
    minimum=1,
    maximum=50_000,
    help="Learn from at most this many cells of each class, chosen at random",
)
_SAMPLE = 200_000
"""Cells from which groups of cells are found."""


class Stack:
    """All bands of an image, as cells with a value for each band."""

    def __init__(self, reader: Reader, context: RunContext) -> None:
        """Use an open raster."""
        self.reader = reader
        self.context = context
        self.names = s.band_names([reader])
        self.grid = reader.grid

    @property
    def size(self) -> int:
        """Size of blocks that fit in memory."""
        return 1024 if len(self.names) <= 40 else 512

    def read(self, window: Window) -> tuple[Numbers, Numbers]:
        """Return cells by cell and band, and which of them have data in all bands."""
        self.context.check_cancelled()
        cells = np.stack(
            [
                self.reader.read(band, window).astype(float).ravel()
                for band in self.reader.bands
            ],
            axis=1,
        )
        good = (np.abs(cells) <= m.LARGEST).all(axis=1)
        return cells, good

    def blocks(self) -> Iterator[Numbers]:
        """Return the cells with data, block by block."""
        for window in self.reader.blocks(self.size):
            cells, good = self.read(window)
            if good.any():
                yield cells[good]

    def statistics(self) -> tuple[int, Numbers, Numbers]:
        """Return the number of cells with data, their mean and their covariance.

        Raises:
            ToolError: If there are none.
        """
        count = 0
        total = np.zeros(len(self.names))
        for cells in self.blocks():
            count += len(cells)
            total += cells.sum(axis=0)
        if not count:
            raise ToolError(f"{self.reader.name} has no cells with data in all bands")
        mean = total / count
        products = np.zeros((len(self.names), len(self.names)))
        for cells in self.blocks():
            away = cells - mean
            products += away.T @ away
        return count, mean, products / count

    def sample(self, limit: int, seed: int) -> Numbers:
        """Return cells with data: all of them, or some that are chosen at random."""
        parts: list[Numbers] = []
        chances: list[Numbers] = []
        held = 0
        for number, cells in enumerate(self.blocks()):
            chance = np.random.default_rng([seed, number]).random(len(cells))
            parts.append(cells)
            chances.append(chance)
            held += len(cells)
            if held > 2 * limit:
                parts, chances = _fewest(parts, chances, limit)
                held = limit
        if not parts:
            raise ToolError(f"{self.reader.name} has no cells with data in all bands")
        if held > limit:
            parts, _ = _fewest(parts, chances, limit)
        return np.concatenate(parts)

    def write(
        self,
        layout: Layout,
        function: Callable[[Numbers], Numbers],
        what: str,
        raster: Raster,
        start: float = 0.5,
    ) -> Raster:
        """Calculate a raster from the cells with data in all bands.

        Args:
            layout: How it is stored.
            function: Returns the values by cell, or by band and cell.
            what: What the result is, for its name.
            raster: The input, for the name.
            start: Progress before the first block.
        """
        count = len(layout.descriptions)

        def part(window: Window) -> Cells:
            cells, good = self.read(window)
            result = np.full((count, len(cells)), np.nan)
            if good.any():
                result[:, good] = function(cells[good])
            top, bottom, left, right = window
            shaped = result.reshape(count, bottom - top, right - left)
            return shaped[0] if count == 1 else shaped

        return write(
            Workspace.of(self.context),
            self.context,
            self.grid,
            layout,
            part,
            name=named(raster, what),
            size=self.size,
            start=start,
        )


def _fewest(
    parts: list[Numbers], chances: list[Numbers], limit: int
) -> tuple[list[Numbers], list[Numbers]]:
    """Keep the cells with the lowest random numbers, in their order."""
    chance = np.concatenate(chances)
    kept = np.sort(np.argsort(chance, kind="stable")[:limit])
    return [np.concatenate(parts)[kept]], [chance[kept]]


# --- components


@tools.tool(
    "principal_components",
    "Principal components",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        Param(
            "components",
            "integer",
            3,
            minimum=1,
            maximum=200,
            help="How many components to write; at most as many as there are bands",
        ),
        Param(
            "same_spread",
            "boolean",
            False,
            help="Bring all bands to the same spread first; needed if they have"
            " different units",
        ),
    ],
)
def principal_components(
    context: RunContext, image: Raster, components: int, same_spread: bool
) -> Raster:
    """Put most of the information of many bands into a few new ones.

    Neighbouring bands of an image often show almost the same. The first component is
    the mixture of all bands that differs most between cells; each further one shows
    most of what is left, and has nothing in common with those before it. The last ones
    are often only noise. The first three make a colourful picture.

    The log shows the share of the variation in each component, and the weight of each
    band in it. A component is the sum of the bands, minus their averages, times these
    weights. The band with the largest weight always counts positively.

    Only cells with data in all bands are used; the others are empty in the result.
    """
    with open_raster(image) as reader:
        stack = Stack(reader, context)
        count, mean, covariance = stack.statistics()
        context.progress(0.4)
        if count < 2:
            raise ToolError("At least two cells with data are needed")
        spread = np.sqrt(np.diag(covariance))
        # Rounding can leave a tiny spread between equal numbers.
        flat = spread <= 1e-9 * np.maximum(np.abs(mean), 1e-300)
        if flat.all():
            raise ToolError("All cells are the same, so there are no components")
        covariance[flat] = covariance[:, flat] = 0
        scale = np.where(flat, 1, spread) if same_spread else np.ones(len(mean))
        values, vectors = np.linalg.eigh(covariance / np.outer(scale, scale))
        order = np.argsort(-values, kind="stable")
        values, vectors = np.maximum(values[order], 0), vectors[:, order]
        largest = np.abs(vectors).argmax(axis=0)
        vectors = vectors * np.sign(vectors[largest, np.arange(len(order))])
        wanted = min(components, len(stack.names))
        if wanted < components:
            context.log(f"There are only {wanted} bands, and so many components")
        shares = values / values.sum()
        for i in range(wanted):
            weights = ", ".join(
                f"{v:.4g} x {name}"
                for v, name in zip(vectors[:, i], stack.names, strict=True)
            )
            context.log(
                f"Component {i + 1}: {shares[i]:.2%} of the variation; {weights}"
            )
        weights_ = vectors[:, :wanted] / scale[:, None]
        return stack.write(
            Layout(descriptions=[f"component {i}" for i in range(1, wanted + 1)]),
            lambda cells: ((cells - mean) @ weights_).T,
            "components",
            image,
        )


# --- classes without examples


def _groups(
    context: RunContext, stack: Stack, centres: Numbers, mean: Numbers, scale: Numbers
) -> tuple[ClassLayout, Callable[[Numbers], Numbers]]:
    """Number groups of cells from dark to bright, and return how to find them."""
    centres = centres[np.lexsort(centres.T[::-1])]
    stored = class_layout([str(i) for i in range(1, len(centres) + 1)])
    for number, centre in enumerate(centres * scale + mean, 1):
        listed = ", ".join(
            f"{name} {value:.4g}"
            for name, value in zip(stack.names, centre, strict=True)
        )
        context.log(f"Class {number}: {listed}")
    tree = cKDTree(centres)

    def nearest(cells: Numbers) -> Numbers:
        return stored.cells(tree.query((cells - mean) / scale)[1].astype(float))

    return stored, nearest


def _spread_of(cells: Numbers, same_spread: bool) -> tuple[Numbers, Numbers]:
    if not same_spread:
        return np.zeros(cells.shape[1]), np.ones(cells.shape[1])
    mean, spread = cells.mean(axis=0), cells.std(axis=0)
    flat = spread <= 1e-9 * np.maximum(np.abs(mean), 1e-300)
    return mean, np.where(flat, 1, spread)


def _check_groups(cells: Numbers, classes: int) -> None:
    found = len(np.unique(cells, axis=0))
    if found < classes:
        raise ToolError(
            f"The image has only {found} different cells, which is too few for"
            f" {classes} classes"
        )


@tools.tool(
    "unsupervised_classification",
    "Unsupervised classification",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        Param(
            "classes",
            "integer",
            5,
            minimum=2,
            maximum=255,
            help="How many classes to find; better too many than too few, because"
            " classes can be joined later",
        ),
        SAME_SPREAD,
        SEED,
    ],
)
def unsupervised_classification(
    context: RunContext,
    image: Raster,
    classes: int,
    same_spread: bool,
    seed: int | None,
) -> Raster:
    """Divide the cells of an image into classes of similar colour, without examples.

    K-means looks for the class centres that are closest to all cells, and each cell
    gets the class with the nearest centre. The best of ten starts is taken. What the
    classes mean is up to you: compare them with the image, and join and name them with
    "Reclassify by table".

    Classes are numbered by the average of the first band, from low to high; the log
    shows the average of all bands for each class. The centres are found from 200,000
    cells, chosen at random if there are more. Cells without data in one of the bands
    stay empty.
    """
    seed = random_seed(context, seed) % m.SEEDS
    with open_raster(image) as reader:
        stack = Stack(reader, context)
        cells = stack.sample(_SAMPLE, seed)
        _check_groups(cells, classes)
        mean, scale = _spread_of(cells, same_spread)
        context.progress(0.2)
        with m.learning("The classes cannot be found"):
            found = KMeans(classes, n_init=10, random_state=seed).fit(
                (cells - mean) / scale
            )
        stored, nearest = _groups(context, stack, found.cluster_centers_, mean, scale)
        return stack.write(stored.layout, nearest, "classes", image)


@tools.tool(
    "cluster_large_rasters",
    "Cluster large rasters",
    inputs=[Port("raster", "raster", help="Raster of any size; all bands are used")],
    outputs=[RESULT],
    params=[
        Param(
            "clusters",
            "integer",
            8,
            minimum=2,
            maximum=255,
            help="How many groups to find",
        ),
        SAME_SPREAD,
        Param(
            "passes",
            "integer",
            2,
            minimum=1,
            maximum=20,
            help="How often to go through all cells; more are slower, but better",
        ),
        SEED,
    ],
)
def cluster_large_rasters(
    context: RunContext,
    raster: Raster,
    clusters: int,
    same_spread: bool,
    passes: int,
    seed: int | None,
) -> Raster:
    """Divide the cells of a raster into groups, and learn from every single cell.

    "Unsupervised classification" finds its classes from a random part of the cells, so
    it can miss rare ones. This tool starts in the same way, but then goes through the
    whole raster in small portions, and moves the centres a little with each (mini-batch
    k-means). The groups are a little less exact, but memory does not depend on the size
    of the raster.

    Groups are numbered by the average of the first band, from low to high; the log
    shows the average of all bands. Cells without data in one of the bands stay empty.
    """
    seed = random_seed(context, seed) % m.SEEDS
    random = np.random.default_rng(seed)
    with open_raster(raster) as reader:
        stack = Stack(reader, context)
        cells = stack.sample(20_000, seed)
        _check_groups(cells, clusters)
        mean, scale = _spread_of(cells, same_spread)
        with m.learning("The groups cannot be found"):
            start = KMeans(clusters, n_init=5, random_state=seed).fit(
                (cells - mean) / scale
            )
            model = MiniBatchKMeans(
                clusters,
                init=start.cluster_centers_,
                n_init=1,
                random_state=seed,
                reassignment_ratio=0,
            )
        windows = list(reader.blocks(256))
        for number in range(passes):
            for place, chosen in enumerate(random.permutation(len(windows))):
                context.progress(0.1 + 0.5 * (number + place / len(windows)) / passes)
                values, good = stack.read(windows[chosen])
                if good.any():
                    with m.learning("The groups cannot be found"):
                        model.partial_fit(
                            random.permutation((values[good] - mean) / scale)
                        )
        stored, nearest = _groups(context, stack, model.cluster_centers_, mean, scale)
        return stack.write(stored.layout, nearest, "clusters", raster, 0.6)


# --- classes from examples


@tools.tool(
    "maximum_likelihood_classification",
    "Maximum likelihood classification",
    inputs=[IMAGES, AREAS],
    outputs=[RESULT],
    params=[
        Param("class_field", "field", help="Field of the areas with the class"),
        Param(
            "class_sizes",
            "choice",
            "equal",
            choices=("equal", "as in the areas"),
            help="How likely each class is before looking at a cell: all the same, or"
            " by the number of cells under its areas",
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
def maximum_likelihood_classification(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    class_sizes: str,
    leave_out: float,
) -> Raster:
    """Give each cell the class it most likely belongs to, from areas you know.

    Draw areas for each class first, such as water, forest and town, best several for
    each in different places. From the cells in them, the average of each band and how
    the bands vary together is found for each class. This assumes that the values of a
    class are spread like a bell (normal distribution); draw two classes, such as calm
    and rough water, if they are not.

    Each class needs more cells than there are bands, and some variation in all bands.
    Classes that are whole numbers keep them, others are numbered from 1 in the order of
    their names; the log says which is which. Cells without data in one of the bands
    stay empty.
    """
    t = Rows(context, areas)
    found = training_cells(
        context,
        images,
        t,
        class_field,
        most_per_class=100_000,
        touching=False,
        seed=0,
    )
    classes, codes, values, type_ = known_cells(context, t, class_field, found)
    means, shapes, constants = [], [], []
    bands = values.shape[1]
    for place, name in enumerate(classes):
        cells = values[codes == place]
        if len(cells) <= bands:
            raise ToolError(
                f'The class "{name}" has only {len(cells)} cells, but needs more than'
                f" the {bands} bands; draw larger areas, or use fewer bands"
            )
        mean = cells.mean(axis=0)
        covariance = np.atleast_2d(np.cov(cells.T))
        spread = np.sqrt(np.diag(covariance))
        scale = np.where(spread > 0, spread, 1)
        signs = np.linalg.eigvalsh(covariance / np.outer(scale, scale))
        if (spread <= 1e-9 * np.abs(mean)).any() or signs[0] < 1e-10:
            raise ToolError(
                f'In the areas of "{name}", a band does not vary, or two bands say'
                " exactly the same; draw larger areas, or leave a band out"
            )
        share = len(cells) / len(values) if class_sizes != "equal" else 1.0
        means.append(mean)
        shapes.append(np.linalg.inv(np.linalg.cholesky(covariance)))
        constants.append(
            math.log(share) - 0.5 * float(np.linalg.slogdet(covariance)[1])
        )
    limit = float(chi2.isf(leave_out, bands)) if leave_out else math.inf
    numbers = [int(c) for c in classes] if type_ == "bigint" else None
    stored = class_layout(classes, numbers, name=class_field)

    def classify(cells: Numbers) -> Numbers:
        away = np.stack(
            [
                (((cells - mean) @ shape.T) ** 2).sum(axis=1)
                for mean, shape in zip(means, shapes, strict=True)
            ],
            axis=1,
        )
        best = (np.array(constants) - away / 2).argmax(axis=1)
        distance = away[np.arange(len(cells)), best]
        return stored.cells(np.where(distance <= limit, best, np.nan))

    model = plain_model(found.names, class_field)
    result = classified(context, images, model, stored, classify, class_field)
    log_classes(context, classes, stored)
    return result


def known_cells(
    context: RunContext, t: Rows, field: str, found: Any
) -> tuple[list[str], Numbers, Numbers, str]:
    """Return classes in their proper order, and their cells with data in all bands."""
    good = ~np.isnan(found.cells.values).any(axis=1)
    if not good.all():
        context.log(
            f"{int((~good).sum()):,} cells without data in some bands are left out"
        )
    codes, values = found.cells.codes[good], found.cells.values[good]
    used = [found.classes[i] for i in np.unique(codes)]
    if len(used) < 2:
        raise ToolError(
            "Areas of at least two classes with data in all bands are needed"
            + (f'; there is only "{used[0]}"' if used else "")
        )
    if len(used) > m.MAX_CLASSES:
        raise ToolError(f"There are more than {m.MAX_CLASSES} classes")
    labels = s.sorted_labels(t.column(field), used)
    places = {name: i for i, name in enumerate(labels.names)}
    new = np.array([places.get(name, -1) for name in found.classes])
    return list(labels.names), new[codes], values, labels.type


def plain_model(names: Sequence[str], target: str) -> Model:
    """Describe bands in the way that the tools for models need."""
    return Model(
        m.Recipe("naive_bayes_classifier", {}),
        tuple(Input(name) for name in names),
        target,
        np.empty((0, len(names))),
        np.empty(0),
    )


def classified(
    context: RunContext,
    images: Sequence[Raster],
    model: Model,
    stored: ClassLayout,
    function: Callable[[Numbers], Numbers],
    name: str,
) -> Raster:
    return to_raster(context, images, model, "name", stored.layout, function, name)


@tools.tool(
    "random_forest_classification",
    "Random forest classification",
    inputs=[IMAGES, AREAS],
    outputs=[RESULT, Port("model", "model")],
    params=[
        Param("class_field", "field", help="Field of the areas with the class"),
        *KINDS["random_forest_classifier"].params,
        MOST,
        SEED,
    ],
)
def random_forest_classification(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    most_per_class: int,
    seed: int | None,
    **settings: Any,
) -> dict[str, Any]:
    """Classify an image with many decision trees that learn from areas you know.

    Draw areas for each class first, best several for each in different places. The
    bands can have any unit and any distribution, so heights, slopes or indices can be
    used besides the bands of an image.

    This does the steps "Extract training pixels", "Train random forest classifier" and
    "Predict to raster" at once. The model is the second result, to evaluate it or use
    it for other images. The log shows how well it did with a quarter of the cells that
    were kept back. That is too good if the areas are large, because neighbouring cells
    are alike; use separate areas for an honest test.

    Classes that are whole numbers keep them, others are numbered from 1 in the order of
    their names; the log says which is which. Cells without data in one of the bands
    stay empty.
    """
    return learn_and_classify(
        context,
        images,
        areas,
        class_field,
        "random_forest_classifier",
        settings,
        most_per_class=most_per_class,
        seed=seed,
    )


def learn_and_classify(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    class_field: str,
    kind: str,
    settings: Mapping[str, Any],
    *,
    most_per_class: int,
    seed: int | None,
) -> dict[str, Any]:
    """Train a model with the cells under areas, and classify the images with it.

    Args:
        context: The run.
        images: The images.
        areas: Areas with a class.
        class_field: Field with the class.
        kind: Kind of model.
        settings: Its settings.
        most_per_class: Cells of each class to learn from.
        seed: For the choice of cells and the model.

    Returns:
        ``result``, the raster, and ``model``, the file.
    """
    seed = random_seed(context, seed)
    recipe = m.recipe(kind, settings, seed)
    t = Rows(context, areas)
    found = training_cells(
        context,
        images,
        t,
        class_field,
        most_per_class=most_per_class,
        touching=False,
        seed=seed,
    )
    classes, codes, values, type_ = known_cells(context, t, class_field, found)
    if len(values) > KINDS[kind].max_rows:
        raise ToolError(
            f"{len(values):,} cells are too many to learn from; lower most_per_class so"
            f" that there are at most {KINDS[kind].max_rows:,}"
        )
    model = Model(
        recipe,
        tuple(Input(name) for name in found.names),
        class_field,
        values,
        codes.astype(np.int32),
        classes=tuple(classes),
        class_type=type_,
        rows=found.cells.total,
    )
    model, estimator = s.finish(context, model, 0.25)
    numbers = [int(c) for c in classes] if type_ == "bigint" else None
    stored = class_layout(classes, numbers, name=class_field)
    result = classified(
        context,
        images,
        model,
        stored,
        lambda cells: stored.cells(m.predict(estimator, cells, context)),
        class_field,
    )
    log_classes(context, classes, stored)
    file: File = save(context, model, estimator, f"{class_field} {model.kind.name}")
    return {"result": result, "model": file}


# --- change and anomalies


CHANGES = ("decrease", "no change", "increase")


@tools.tool(
    "change_detection_difference",
    "Change detection (difference)",
    inputs=[
        Port("before", "raster", help="The earlier image"),
        Port(
            "after", "raster", help="The later image, read on the cells of the earlier"
        ),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "limit_by",
            "choice",
            "standard deviations",
            choices=("standard deviations", "amount"),
            help="Compare the difference with the usual differences of the image, or"
            " with an amount in the unit of the image",
        ),
        Param(
            "limit",
            "number",
            2,
            minimum=0,
            help="A change is a difference beyond so many standard deviations from the"
            " average difference, or beyond this amount",
        ),
        Param(
            "result",
            "choice",
            "classes",
            choices=("classes", "difference"),
            help="1 for a decrease, 2 for no change and 3 for an increase, or the"
            " difference itself where there is a change",
        ),
        RESAMPLING,
    ],
)
def change_detection_difference(
    context: RunContext,
    before: Raster,
    after: Raster,
    band: int,
    limit_by: str,
    limit: float,
    result: str,
    resampling: str,
) -> Raster:
    """Find cells whose value changed clearly between two images.

    The earlier value is subtracted from the later one. Small differences come from
    light, haze and small shifts, so only those beyond a limit count. With standard
    deviations, the average difference counts as no change, so a later image that is
    brighter everywhere does no harm; but there will always be some cells beyond the
    limit, even if nothing happened.

    Use an index, such as NDVI, rather than a single band to find a certain kind of
    change. The log shows the limits and the number of changed cells. Cells without data
    in one of the images stay empty.
    """
    with open_all([before, after], context, resampling) as readers:
        for reader in readers:
            reader.check_band(band)
        grid = readers[0].grid

        def difference(window: Window) -> Cells:
            context.check_cancelled()
            first, second = (r.read(band, window).astype(float) for r in readers)
            found = second - first
            found[~(np.abs(found) <= m.LARGEST)] = np.nan
            return found

        low, high = -limit, limit
        if limit_by == "standard deviations":
            low, high = _usual(readers[0], difference, limit)
        context.log(f"No change from {low:.6g} to {high:.6g}")
        counts = np.zeros(3, np.int64)

        def part(window: Window) -> Cells:
            found = difference(window)
            data = ~np.isnan(found)
            place = np.full(found.shape, np.nan)
            place[data] = 1 + (found[data] > high) - (found[data] < low).astype(int)
            counts[:] += np.bincount(place[data].astype(int), minlength=3)
            if result == "classes":
                return place + 1
            found[place == 1] = 0
            return found

        stored = class_layout(CHANGES, name="change")
        layout = (
            stored.layout if result == "classes" else Layout(descriptions=("change",))
        )
        raster = write(
            Workspace.of(context),
            context,
            grid,
            layout,
            part,
            name=named(after, "change"),
            start=0.3,
        )
    if result == "classes":
        log_classes(context, CHANGES, stored)
    context.log(
        ", ".join(
            f"{name}: {n:,} cells" for name, n in zip(CHANGES, counts, strict=True)
        )
    )
    return raster


def _usual(
    reader: Reader, difference: Callable[[Window], Cells], limit: float
) -> tuple[float, float]:
    """Return the average difference, minus and plus some standard deviations."""
    count, total, squares = 0, 0.0, 0.0
    for step in range(2):
        mean = total / count if count else 0.0
        for window in reader.blocks():
            found = difference(window)
            found = found[~np.isnan(found)]
            if step:
                squares += float(((found - mean) ** 2).sum())
            else:
                count += len(found)
                total += float(found.sum())
        if not count:
            raise ToolError("The images have no cells with data in common")
    mean = total / count
    away = limit * math.sqrt(squares / count)
    return mean - away, mean + away


@tools.tool(
    "detect_raster_anomalies",
    "Detect raster anomalies",
    inputs=[Port("raster", "raster", help="Image or other raster; all bands are used")],
    outputs=[RESULT],
    params=[
        Param(
            "result",
            "choice",
            "yes or no",
            choices=("yes or no", "distance"),
            help="1 for unusual cells and 0 for others, or how far each cell is from"
            " the background",
        ),
        Param(
            "chance",
            "number",
            0.001,
            minimum=1e-9,
            maximum=0.5,
            help="Share of ordinary cells that may be marked by mistake",
        ),
        SEED,
    ],
)
def detect_raster_anomalies(
    context: RunContext,
    raster: Raster,
    result: str,
    chance: float,
    seed: int | None,
) -> Raster:
    """Find cells that do not fit the rest of an image, such as a boat on the sea.

    The background is described by the average of the bands and how they vary together,
    without the most unusual cells (minimum covariance determinant). The *distance* of a
    cell from it is measured in standard deviations, whatever the units of the bands are
    (Mahalanobis distance). Cells beyond the distance that an ordinary cell has only
    with the chosen chance are marked.

    The image should have one kind of background, such as water or a field; clip it
    first if it has several. The background is found from 20,000 cells, chosen at random
    if there are more. Cells without data in one of the bands stay empty.
    """
    seed = random_seed(context, seed) % m.SEEDS
    with open_raster(raster) as reader:
        stack = Stack(reader, context)
        cells = stack.sample(20_000, seed)
        bands = cells.shape[1]
        if len(cells) < 2 * bands + 2:
            raise ToolError(
                f"{len(cells)} cells with data are too few to describe a background"
                f" with"
                f" {bands} bands"
            )
        centre = np.median(cells, axis=0)
        spread = cells.std(axis=0)
        if (spread <= 1e-9 * np.maximum(np.abs(centre), 1e-300)).any():
            raise ToolError("A band is the same everywhere; leave it out")
        same = ToolError(
            "The background cannot be described: most cells are the same, or two bands"
            " say exactly the same"
        )
        try:
            with m.learning():
                found = MinCovDet(random_state=seed).fit((cells - centre) / spread)
        except ToolError:
            raise same from None
        signs = np.linalg.eigvalsh(found.covariance_)
        if not signs[0] > 1e-12 * signs[-1]:
            raise same
        shape = np.linalg.inv(np.linalg.cholesky(found.covariance_))
        limit = float(chi2.isf(chance, bands))
        context.log(f"Cells beyond a distance of {math.sqrt(limit):.4g} are unusual")
        marked = 0

        def distances(values: Numbers) -> Numbers:
            nonlocal marked
            scaled = (values - centre) / spread - found.location_
            squares = ((scaled @ shape.T) ** 2).sum(axis=1)
            unusual = squares > limit
            marked += int(unusual.sum())
            return np.sqrt(squares) if result == "distance" else unusual

        layout = (
            Layout(descriptions=("distance",))
            if result == "distance"
            else Layout(YES_NO.dtype, YES_NO.nodata, descriptions=("unusual",))
        )
        made = stack.write(layout, distances, "anomalies", raster)
    context.log(f"{marked:,} cells are unusual")
    return made


# --- places like an example


@tools.tool(
    "find_similar_places",
    "Find similar places",
    inputs=[
        Port("image", "raster", help="Image to search; all bands are used"),
        Port("examples", "vector", help="Areas that show what to look for"),
    ],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "size",
            "integer",
            16,
            minimum=1,
            maximum=1024,
            help="Width of the searched squares in cells; about as large as the"
            " examples",
        ),
        Param(
            "most",
            "integer",
            100,
            minimum=1,
            maximum=100_000,
            help="How many places to return, the most similar first",
        ),
        Param(
            "skip_examples",
            "boolean",
            True,
            help="Leave out squares that touch an example",
        ),
    ],
)
def find_similar_places(
    context: RunContext,
    image: Raster,
    examples: Vector,
    size: int,
    most: int,
    skip_examples: bool,
) -> Vector:
    """Search an image for squares that look like some examples.

    The image is divided into squares, and each is described by the average and the
    spread of every band. The same is done for the cells in each example. The result has
    the squares that are closest to one of them: ``rank`` 1 is the most similar one,
    ``distance`` says how different it is, and ``example`` is the id of the example.
    The distance is 0 if average and spread are the same; it is measured in standard
    deviations between the squares of the image.

    This compares colours and how much they vary, but not shapes or patterns. Squares at
    the edge are smaller, and those with data in less than half of their cells are left
    out.
    """
    ws = Workspace.of(context)
    with open_raster(image) as reader:
        stack = Stack(reader, context)
        grid = reader.grid
        shapes = list(read_shapes(ws, examples, grid.crs))
        if not shapes:
            raise ToolError(f"{examples.name or 'The layer'} has no areas to look for")
        wanted, fids = _described_shapes(context, stack, shapes)
        rows, columns = -(-grid.height // size), -(-grid.width // size)
        if rows * columns > 1_000_000:
            raise ToolError("There are more than 1,000,000 squares; make them larger")
        tiles, places = _described_squares(context, stack, size)
        touched = _touched(grid, shapes, size) if skip_examples else set()
    keep = np.array([tuple(p) not in touched for p in places.tolist()], bool)
    if not keep.any():
        raise ToolError("There is no square with data to compare with the examples")
    scale = tiles.std(axis=0)
    scale = np.where(
        scale > 1e-9 * np.maximum(np.abs(tiles).max(axis=0), 1e-300), scale, 1
    )
    tiles, places = tiles[keep], places[keep]
    distance, nearest = cKDTree(wanted / scale).query(tiles / scale)
    distance /= math.sqrt(tiles.shape[1])
    order = np.argsort(distance, kind="stable")[:most]
    west, _, _, north = grid.bounds
    dx, dy = grid.size

    def squares() -> Iterator[tuple[Any, ...]]:
        for rank, i in enumerate(order.tolist(), 1):
            row, column = places[i].tolist()
            left, top = west + column * size * dx, north - row * size * dy
            right = west + min((column + 1) * size, grid.width) * dx
            bottom = north - min((row + 1) * size, grid.height) * dy
            ring = [(left, top), (left, bottom), (right, bottom), (right, top)]
            yield (
                {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
                rank,
                float(distance[i]),
                fids[int(nearest[i])],
            )

    fields: list[Field] = [
        ("rank", "integer"),
        ("distance", "double precision"),
        ("example", "integer"),
    ]
    return store_shapes(
        ws, context, grid.crs, fields, squares(), name=named(image, "similar places")
    )


def _described(sums: Numbers, squares: Numbers, count: Numbers) -> Numbers:
    """Return averages and standard deviations from sums."""
    mean = sums / count[:, None]
    spread = np.sqrt(np.maximum(squares / count[:, None] - mean**2, 0))
    return np.concatenate([mean, spread], axis=1)


def _described_shapes(
    context: RunContext, stack: Stack, shapes: Sequence[Any]
) -> tuple[Numbers, list[int]]:
    """Describe the cells in each example."""
    found, fids = [], []
    for shape in shapes:
        window = stack.grid.window_of(shape.bounds)
        if window is None:
            continue
        if (window[1] - window[0]) * (window[3] - window[2]) > 50_000_000:
            raise ToolError("An example is too large")
        part = stack.grid.part(window)
        inside = rasterio.features.geometry_mask(
            [shape.geometry],
            (part.height, part.width),
            part.transform,
            invert=True,
            all_touched=False,
        ).ravel()
        if not inside.any():
            # An example that is smaller than a cell: the cells that it touches.
            inside = rasterio.features.geometry_mask(
                [shape.geometry],
                (part.height, part.width),
                part.transform,
                invert=True,
                all_touched=True,
            ).ravel()
        cells, good = stack.read(window)
        cells = cells[inside & good]
        if len(cells):
            found.append(np.concatenate([cells.mean(axis=0), cells.std(axis=0)]))
            fids.append(shape.fid)
    if not found:
        raise ToolError("No example lies on cells with data in all bands")
    if len(found) < len(shapes):
        context.log(
            f"{len(shapes) - len(found)} examples have no cells with data and are left"
            " out",
            "warning",
        )
    return np.array(found), fids


def _described_squares(
    context: RunContext, stack: Stack, size: int
) -> tuple[Numbers, Numbers]:
    """Describe all squares with enough data; also return their row and column."""
    side = max(1, stack.size // size) * size
    found, places = [], []
    windows = list(stack.reader.blocks(side))
    bands = len(stack.names)
    for number, window in enumerate(windows):
        context.progress(0.1 + 0.7 * number / len(windows))
        cells, good = stack.read(window)
        top, bottom, left, right = window
        row, column = np.indices((bottom - top, right - left))
        wide = -(-(right - left) // size)
        tile = (row // size * wide + column // size).ravel()
        count = np.bincount(tile, good)
        total = np.bincount(tile)
        used = np.flatnonzero(count * 2 >= total)
        used = used[count[used] > 0]
        if not len(used):
            continue
        cells = np.where(good[:, None], cells, 0)
        # Differences from an average keep more digits in the squares.
        centre = cells[good].mean(axis=0)
        cells = np.where(good[:, None], cells - centre, 0)
        sums = np.stack([np.bincount(tile, cells[:, b]) for b in range(bands)], axis=1)
        squares = np.stack(
            [np.bincount(tile, cells[:, b] ** 2) for b in range(bands)], axis=1
        )
        described = _described(sums[used], squares[used], count[used])
        described[:, :bands] += centre
        found.append(described)
        places.append(
            np.column_stack([used // wide + top // size, used % wide + left // size])
        )
    if not found:
        raise ToolError("The image has no square with enough data")
    return np.concatenate(found), np.concatenate(places)


def _touched(grid: Grid, shapes: Sequence[Any], size: int) -> set[tuple[int, int]]:
    """Return the row and column of the squares that touch an example."""
    dx, dy = grid.size
    west, _, _, north = grid.bounds
    rows, columns = -(-grid.height // size), -(-grid.width // size)
    coarse = Grid(
        grid.crs,
        rasterio.Affine(dx * size, 0, west, 0, -dy * size, north),
        columns,
        rows,
    )
    found = rasterio.features.geometry_mask(
        [shape.geometry for shape in shapes],
        (rows, columns),
        coarse.transform,
        invert=True,
        all_touched=True,
    )
    return {(int(r), int(c)) for r, c in zip(*np.nonzero(found), strict=True)}
