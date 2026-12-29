"""Remote sensing: new bands from mixtures of others, and changes between two dates."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.decomposition import FastICA

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library._classes import class_layout, log_classes
from mapviewer.library._fields import SEED, Rows, random_seed
from mapviewer.library._images import chosen_bands
from mapviewer.library._models import Numbers
from mapviewer.library._raster import (
    RESAMPLING,
    Layout,
    Reader,
    named,
    open_all,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library.image_classification import (
    CHANGES,
    IMAGE,
    IMAGES,
    RESULT,
    Stack,
    known_cells,
    plain_model,
)
from mapviewer.library.model_predictions import to_raster
from mapviewer.library.model_samples import training_cells
from mapviewer.library.raster_algebra import block_size
from mapviewer.library.spectral_indices import BLUE, GREEN, NIR, RED, SCALE, SWIR
from mapviewer.library.surface_indices import SECOND
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

COMPONENTS = Param(
    "components",
    "integer",
    3,
    minimum=1,
    maximum=200,
    help="How many to write; at most as many as there are bands",
)
BEFORE = Port("before", "raster", help="The earlier image")
AFTER = Port(
    "after",
    "raster",
    help="The later image with the same bands, read on the cells of the earlier one",
)


def _wanted(context: RunContext, components: int, bands: int) -> int:
    if components > bands:
        context.log(f"There are only {bands} bands, and so many components")
    return min(components, bands)


def _upright(vectors: Numbers) -> Numbers:
    """Turn columns so that the largest weight of each is positive."""
    largest = np.abs(vectors).argmax(axis=0)
    signs = np.sign(vectors[largest, np.arange(vectors.shape[1])])
    return vectors * np.where(signs == 0, 1, signs)


# --- components


@tools.tool(
    "minimum_noise_fraction",
    "Minimum noise fraction",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[COMPONENTS],
)
def minimum_noise_fraction(
    context: RunContext, image: Raster, components: int
) -> Raster:
    """Mix the bands of an image so that the clearest pictures come first.

    Principal components are ordered by how much they vary, but noise varies too. Here
    the noise is estimated first, from the differences between neighbouring cells, and
    the components are ordered by how much more they show than noise. The first ones
    are clean pictures and the last ones almost only noise, so use the first ones for a
    classification. Best for images with many bands.

    In every component the noise has a standard deviation of 1. The log shows for each
    how many times its variation is that of the noise; about 1 is only noise. Bands with
    the same values as others, or without any noise, cannot be used. Only cells with
    data in all bands are used; the others are empty in the result.
    """
    with open_raster(image) as reader:
        stack = Stack(reader, context)
        _, mean, covariance = stack.statistics()
        context.progress(0.25)
        noise = _noise(stack)
        size = np.sqrt(np.diag(noise))
        usable = (size > 1e-9 * np.maximum(np.abs(mean), 1e-300)).all()
        scale = np.where(size > 0, size, 1)
        if not usable or np.linalg.eigvalsh(noise / np.outer(scale, scale))[0] < 1e-10:
            raise ToolError(
                "The noise cannot be estimated: a band is the same everywhere, or two"
                " bands say exactly the same. Leave one out"
            )
        # In these units the noise is the same, and independent, in all directions.
        inverse = np.linalg.inv(np.linalg.cholesky(noise))
        ratios, vectors = np.linalg.eigh(inverse @ covariance @ inverse.T)
        order = np.argsort(-ratios, kind="stable")
        weights = _upright(inverse.T @ vectors[:, order])
        wanted = _wanted(context, components, len(mean))
        for i in range(wanted):
            context.log(f"Component {i + 1}: {ratios[order[i]]:.4g} times the noise")
        chosen = weights[:, :wanted]
        return stack.write(
            Layout(descriptions=[f"component {i}" for i in range(1, wanted + 1)]),
            lambda cells: ((cells - mean) @ chosen).T,
            "without noise",
            image,
        )


def _noise(stack: Stack) -> Numbers:
    """Return how the noise of the bands varies together, from neighbouring cells."""
    grid = stack.grid
    bands = len(stack.names)
    total, count = np.zeros((bands, bands)), 0
    for top, bottom, left, right in stack.reader.blocks(stack.size):
        # One cell more, so that no pair is lost between two blocks.
        window = (top, min(bottom + 1, grid.height), left, min(right + 1, grid.width))
        cells, good = stack.read(window)
        shape = (window[1] - window[0], window[3] - window[2])
        cells = np.where(good[:, None], cells, np.nan).reshape(*shape, bands)
        across = cells[: bottom - top, 1:] - cells[: bottom - top, :-1]
        down = cells[1:, : right - left] - cells[:-1, : right - left]
        for pairs in (across.reshape(-1, bands), down.reshape(-1, bands)):
            pairs = pairs[~np.isnan(pairs).any(axis=1)]
            total += pairs.T @ pairs
            count += len(pairs)
    if not count:
        raise ToolError("There are no neighbouring cells with data to compare")
    # The difference of two cells has twice the variance of one.
    return total / count / 2


@tools.tool(
    "independent_components",
    "Independent components",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[COMPONENTS, SEED],
)
def independent_components(
    context: RunContext, image: Raster, components: int, seed: int | None
) -> Raster:
    """Separate signals that are mixed in the bands of an image.

    Principal components have nothing in common on average; these are independent: the
    value of one says nothing at all about another. That can bring out things that are
    small but special, such as a kind of rock or a burnt field, each in a band of its
    own (FastICA).

    The components are ordered by how much their values are concentrated on few cells;
    the first ones show the rarest things. Each has an average of 0 and a standard
    deviation of about 1, and the band with the largest weight counts positively. They
    are found from 100,000 cells, chosen at random if there are more. Signals that vary
    like noise cannot be separated. Cells without data in one of the bands stay empty.
    """
    seed = random_seed(context, seed) % m.SEEDS
    with open_raster(image) as reader:
        stack = Stack(reader, context)
        cells = stack.sample(100_000, seed)
        mean, spread = cells.mean(axis=0), cells.std(axis=0)
        if (spread <= 1e-9 * np.maximum(np.abs(mean), 1e-300)).any():
            raise ToolError("A band is the same everywhere; leave it out")
        scaled = (cells - mean) / spread
        wanted = _wanted(context, components, len(mean))
        if np.linalg.matrix_rank(scaled, tol=1e-6 * math.sqrt(len(cells))) < wanted:
            raise ToolError(
                "The bands do not hold so many different signals; choose fewer"
                " components"
            )
        context.progress(0.2)
        with m.learning("The signals cannot be separated"):
            found = FastICA(
                wanted,
                whiten="unit-variance",
                max_iter=1000,
                tol=1e-5,
                random_state=seed,
            ).fit(scaled)
        if found.n_iter_ >= 1000:
            context.log("The signals could not be separated completely", "warning")
        weights = _upright(found.components_.T / spread[:, None])
        values = (cells - mean) @ weights
        peaks = (values**4).mean(axis=0) / (values**2).mean(axis=0) ** 2
        order = np.argsort(-peaks, kind="stable")
        weights = weights[:, order]
        for i in range(wanted):
            listed = ", ".join(
                f"{v:.4g} x {name}"
                for v, name in zip(weights[:, i], stack.names, strict=True)
            )
            context.log(f"Component {i + 1}: {listed}")
        return stack.write(
            Layout(descriptions=[f"component {i}" for i in range(1, wanted + 1)]),
            lambda part: ((part - mean) @ weights).T,
            "independent components",
            image,
        )


TASSELED_CAP: dict[str, tuple[str, list[list[float]]]] = {
    "Landsat 8 and 9": (
        "Baig and others, 2014",
        [
            [0.3029, 0.2786, 0.4733, 0.5599, 0.5080, 0.1872],
            [-0.2941, -0.2430, -0.5424, 0.7276, 0.0713, -0.1608],
            [0.1511, 0.1973, 0.3283, 0.3407, -0.7117, -0.4559],
        ],
    ),
    "Landsat 7": (
        "Huang and others, 2002",
        [
            [0.3561, 0.3972, 0.3904, 0.6966, 0.2286, 0.1596],
            [-0.3344, -0.3544, -0.4556, 0.6966, -0.0242, -0.2630],
            [0.2626, 0.2141, 0.0926, 0.0656, -0.7629, -0.5388],
        ],
    ),
    "Landsat 4 and 5": (
        "Crist, 1985",
        [
            [0.2043, 0.4158, 0.5524, 0.5741, 0.3124, 0.2303],
            [-0.1603, -0.2819, -0.4934, 0.7940, -0.0002, -0.1446],
            [0.0315, 0.2021, 0.3102, 0.1594, -0.6806, -0.6109],
        ],
    ),
    "Sentinel-2": (
        "Shi and Xu, 2019",
        [
            [0.3510, 0.3813, 0.3437, 0.7196, 0.2396, 0.1949],
            [-0.3599, -0.3533, -0.4734, 0.6633, 0.0087, -0.2856],
            [0.2578, 0.2305, 0.0883, 0.1071, -0.7611, -0.5308],
        ],
    ),
}
"""Source, and the weights of blue, green, red, near infrared and the two shortwave
infrared bands for brightness, greenness and wetness."""


@tools.tool(
    "tasseled_cap",
    "Tasseled cap",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        Param(
            "satellite",
            "choice",
            "Landsat 8 and 9",
            choices=tuple(TASSELED_CAP),
            help="The weights of the bands are different for each satellite",
        ),
        BLUE,
        GREEN,
        RED,
        NIR,
        SWIR,
        SECOND,
        SCALE,
    ],
)
def tasseled_cap(
    context: RunContext,
    image: Raster,
    satellite: str,
    blue: int,
    green: int,
    red: int,
    near_infrared: int,
    shortwave_infrared: int,
    second_shortwave_infrared: int,
    scale: float,
) -> Raster:
    """Turn six bands into brightness, greenness and wetness.

    *Brightness* is high for bare soil and towns, *greenness* for living plants, and
    *wetness* for water, wet soil and forest. The three bands have the same meaning on
    every day, so they are good for following changes and for a classification.

    Each is a sum of the bands with fixed weights, published for reflectance at the top
    of the atmosphere (for Landsat 4 and 5: at the ground). Set the scale, so that the
    bands are reflectance from 0 to 1. The log names the source of the weights.
    """
    numbers = [blue, green, red, near_infrared]
    numbers += [shortwave_infrared, second_shortwave_infrared]
    if len(set(numbers)) < len(numbers):
        raise ToolError("Choose a different band for each colour")
    source, table = TASSELED_CAP[satellite]
    context.log(f"Weights for {satellite}: {source}")
    weights = np.array(table)
    with open_raster(image) as reader:
        for band in numbers:
            reader.check_band(band)

        def part(window: Window) -> Cells:
            cells = np.stack([reader.read(band, window) for band in numbers])
            return np.tensordot(weights, cells.astype(np.float64) / scale, axes=1)

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            Layout(descriptions=("brightness", "greenness", "wetness")),
            part,
            name=named(image, "tasseled cap"),
            size=block_size(20),
        )


# --- mixtures


@tools.tool(
    "spectral_unmixing",
    "Spectral unmixing",
    inputs=[
        IMAGES,
        Port(
            "areas", "vector", help="Areas or points that show one pure material each"
        ),
    ],
    outputs=[RESULT],
    params=[
        Param("material_field", "field", help="Field of the areas with the material"),
        Param(
            "full",
            "boolean",
            True,
            help="The shares of each cell add up to 1. Otherwise they can add up to"
            " less, as in shadows, or to more",
        ),
    ],
)
def spectral_unmixing(
    context: RunContext,
    images: Sequence[Raster],
    areas: Vector,
    material_field: str,
    full: bool,
) -> Raster:
    """Find out which share of each cell is covered by which material.

    A cell of a satellite image often shows several things at once, such as half roof
    and half grass. Its colour is then a mixture of theirs. From areas that show one
    pure material each, their colours are taken, and for each cell the shares are found
    that explain its colour best. No share is below 0.

    The result has a band for each material, and the band ``error``: how much the
    mixture still differs from the cell, as the root of the mean square over the bands,
    in the unit of the image. A high error means that a material is missing.

    There can be 2 to 8 materials, but not more than bands, or one more if the shares
    add up to 1. Their colours have to be clearly different. The bands need the same
    unit. Cells without data in one of the bands stay empty.
    """
    t = Rows(context, areas)
    found = training_cells(
        context,
        images,
        t,
        material_field,
        most_per_class=100_000,
        touching=False,
        seed=0,
    )
    names, codes, values, _ = known_cells(context, t, material_field, found)
    spectra = np.array([values[codes == i].mean(axis=0) for i in range(len(names))])
    bands = spectra.shape[1]
    if len(names) > 8:
        raise ToolError("There can be at most 8 materials")
    if len(names) > bands + full:
        raise ToolError(
            f"{len(names)} materials cannot be told apart with {bands} bands; use fewer"
            " materials or more bands"
        )
    context.log(f"Bands of the result: {', '.join(names)} and the error")
    unmix = unmixer(spectra, full)

    def shares(cells: Numbers) -> Numbers:
        context.check_cancelled()
        return unmix(cells).T

    return to_raster(
        context,
        images,
        plain_model(found.names, material_field),
        "name",
        Layout(descriptions=(*names, "error")),
        shares,
        "materials",
    )


def unmixer(spectra: Numbers, full: bool) -> Callable[[Numbers], Numbers]:
    """Return a function that finds the best shares, none below 0, for many cells.

    The best mixture is a mixture without limits of some of the materials. There are
    few enough to try all choices, which is exact and works for all cells at once.

    Args:
        spectra: Colours by material and band.
        full: The shares add up to 1.

    Returns:
        A function from cells (by cell and band) to shares and error (by cell).
    """
    count = len(spectra)
    size = float(np.abs(spectra).max()) or 1.0
    pure = spectra / size
    solvers = []
    for number in range(1, count + 1):
        for chosen in itertools.combinations(range(count), number):
            used = pure[list(chosen)]
            if full:
                # Differences from one material leave no condition for the sum.
                base, others = used[0], used[1:] - used[0]
            else:
                base, others = np.zeros(pure.shape[1]), used
            strength = np.linalg.svd(others, compute_uv=False)
            if len(others) and strength[-1] < 1e-6 * max(1e-300, strength[0]):
                raise ToolError(
                    "Some materials have almost the same colour, or one is a mixture of"
                    " others; leave one out"
                )
            solvers.append((list(chosen), base, others, np.linalg.pinv(others)))

    def unmix(cells: Numbers) -> Numbers:
        cells = cells / size
        # Nothing at all is possible too, if the shares need not add up to 1.
        lowest = np.full(len(cells), np.inf) if full else (cells**2).sum(axis=1)
        result = np.zeros((len(cells), count + 1))
        for chosen, base, others, inverse in solvers:
            part = (cells - base) @ inverse
            rest = ((cells - base - part @ others) ** 2).sum(axis=1)
            if full:
                part = np.column_stack([1 - part.sum(axis=1), part])
            better = (part >= 0).all(axis=1) & (rest < lowest)
            lowest[better] = rest[better]
            result[better] = 0
            result[np.ix_(better, chosen)] = part[better]
        result[:, -1] = np.sqrt(lowest / cells.shape[1]) * size
        return result

    return unmix


# --- change


def _both(readers: Sequence[Reader], text: str) -> list[int]:
    """Return the bands to compare, which both images need to have."""
    before, after = readers
    chosen = chosen_bands(before, text)
    if not text.strip() and len(after.bands) != len(before.bands):
        raise ToolError(
            f"{after.name} has {len(after.bands)} bands, {before.name} has"
            f" {len(before.bands)}; choose the bands to compare"
        )
    for band in chosen:
        after.check_band(band)
    return chosen


BANDS = Param(
    "bands",
    "text",
    "",
    help="Numbers of the bands to compare, such as 1, 2; all if empty",
)


@tools.tool(
    "change_vector_analysis",
    "Change vector analysis",
    inputs=[BEFORE, AFTER],
    outputs=[RESULT],
    params=[
        BANDS,
        Param(
            "least",
            "number",
            0,
            minimum=0,
            help="Leave the direction empty where the change is smaller than this",
        ),
        RESAMPLING,
    ],
)
def change_vector_analysis(
    context: RunContext,
    before: Raster,
    after: Raster,
    bands: str,
    least: float,
    resampling: str,
) -> Raster:
    """Show how much each cell changed in several bands, and in which direction.

    The band ``magnitude`` is the length of the change: the root of the sum of the
    squared differences of all chosen bands. The band ``direction`` tells what kind of
    change it is, from the first two of them: 0 degrees if only the first band grew, 90
    if only the second one grew, 180 if the first one fell and 270 if the second one
    fell.

    A usual choice are greenness and brightness from "Tasseled cap", in this order:
    direction 90 to 180 is then less green and brighter, such as cleared forest. The
    images must be comparable, so use reflectance. Cells without data in one of the
    bands stay empty.
    """
    with open_all([before, after], context, resampling) as readers:
        chosen = _both(readers, bands)
        if len(chosen) < 2:
            raise ToolError("At least two bands are needed for a direction")

        def part(window: Window) -> Cells:
            first, second = (
                np.stack([r.read(b, window) for b in chosen]).astype(np.float64)
                for r in readers
            )
            change = second - first
            with np.errstate(over="ignore"):
                magnitude = np.sqrt((change**2).sum(axis=0))
            direction = np.degrees(np.arctan2(change[1], change[0])) % 360
            # Rounding can turn a tiny negative angle into a whole circle.
            direction[direction >= 360] = 0
            empty = np.isnan(magnitude) | (magnitude == 0) | (magnitude < least)
            return np.stack([magnitude, np.where(empty, np.nan, direction)])

        return write(
            Workspace.of(context),
            context,
            readers[0].grid,
            Layout(descriptions=("magnitude", "direction")),
            part,
            name=named(after, "change"),
            size=block_size(6 * len(chosen)),
        )


@tools.tool(
    "change_detection_pca",
    "Change detection (PCA)",
    inputs=[BEFORE, AFTER],
    outputs=[RESULT],
    params=[
        BANDS,
        Param(
            "result",
            "choice",
            "amount",
            choices=("amount", "classes"),
            help="How far each cell is from the usual relation between the images, or"
            " 1 for a decrease, 2 for no change and 3 for an increase",
        ),
        Param(
            "limit",
            "number",
            2,
            minimum=0,
            maximum=100,
            help="For classes: a change is further away than so many standard"
            " deviations",
        ),
        RESAMPLING,
    ],
)
def change_detection_pca(
    context: RunContext,
    before: Raster,
    after: Raster,
    bands: str,
    result: str,
    limit: float,
    resampling: str,
) -> Raster:
    """Find changes between two images whose light and colours are not the same.

    For each band, the values of all cells before and after lie along a line, because
    most places did not change. The line is found as the first principal component of
    both images, so another brightness or contrast of the later image does not matter.
    The second component, the distance from the line, shows what really changed.

    The amount is in standard deviations of that distance, above 0 where the later image
    is brighter than expected. The result has a band for each compared band. Only if
    most of the image did not change is the line right; the log shows how closely both
    images are related. Cells without data in one of the images stay empty.
    """
    with open_all([before, after], context, resampling) as readers:
        chosen = _both(readers, bands)
        size = block_size(4 * len(chosen))
        lines = [_relation(context, readers, band, size) for band in chosen]

        def part(window: Window) -> Cells:
            found = []
            for band, (mean, weights) in zip(chosen, lines, strict=True):
                pair = [r.read(band, window).astype(np.float64) for r in readers]
                amount = (pair[0] - mean[0]) * weights[0]
                amount += (pair[1] - mean[1]) * weights[1]
                if result == "classes":
                    data = ~np.isnan(amount)
                    steps = (amount > limit).astype(float) - (amount < -limit)
                    amount = np.where(data, steps + 2, np.nan)
                found.append(amount)
            return np.stack(found)

        names = [
            f"change {readers[0].descriptions[readers[0].bands.index(b)]}".strip()
            for b in chosen
        ]
        layout = Layout(descriptions=names)
        if result == "classes":
            stored = class_layout(CHANGES).layout
            layout = Layout(
                stored.dtype,
                stored.nodata,
                descriptions=names,
                colormap=stored.colormap if len(chosen) == 1 else None,
            )
            log_classes(context, CHANGES, class_layout(CHANGES))
        return write(
            Workspace.of(context),
            context,
            readers[0].grid,
            layout,
            part,
            name=named(after, "change"),
            size=size,
            start=0.4,
        )


def _relation(
    context: RunContext, readers: Sequence[Reader], band: int, size: int
) -> tuple[Numbers, Numbers]:
    """Return the averages of a band in both images, and the weights of the change."""
    count, total, products = 0, np.zeros(2), np.zeros((2, 2))
    for step in range(2):
        for window in readers[0].blocks(size):
            context.check_cancelled()
            pair = np.stack(
                [r.read(band, window).astype(np.float64).ravel() for r in readers]
            )
            pair = pair[:, (np.abs(pair) <= m.LARGEST).all(axis=0)]
            if step:
                away = pair - (total / count)[:, None]
                products += away @ away.T
            else:
                count += pair.shape[1]
                total += pair.sum(axis=1)
        if not count:
            raise ToolError("The images have no cells with data in common")
    mean = total / count
    covariance = products / count
    spread = np.sqrt(np.diag(covariance))
    if (spread <= 1e-9 * np.maximum(np.abs(mean), 1e-300)).any():
        raise ToolError(f"Band {band} is the same everywhere in one of the images")
    related = float(covariance[0, 1] / spread[0] / spread[1])
    context.log(f"Band {band}: the correlation of both images is {related:.4g}")
    if related <= 0:
        context.log(
            f"Band {band} is not alike in both images, so its result means little",
            "warning",
        )
    # With both images in standard deviations, the line is always the diagonal.
    apart = math.sqrt(max(2 * (1 - related), 0.0))
    if apart < 1e-6:
        context.log(f"Band {band} did not change at all")
        return mean, np.zeros(2)
    return mean, np.array([-1, 1]) / spread / apart
