"""Raster analysis: how bands are related, how good a map is, and random samples."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Report, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import SEED
from mapviewer.library._raster import (
    BAND,
    Field,
    Reader,
    Shape,
    burn,
    named,
    open_raster,
    read_shapes,
    store_shapes,
    store_table,
)
from mapviewer.library._raster_math import Cells, Window, label
from mapviewer.library._stacks import (
    BLOCK,
    RASTER,
    block_size,
    random_numbers,
    warn_of_classes,
)
from mapviewer.library.raster_statistics import count_values
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

_MOST_BANDS = 200
_MOST_CLASSES = 200
_MOST_POINTS = 1_000_000


# --- bands


@tools.tool(
    "band_correlation",
    "Band correlation",
    inputs=[RASTER],
    outputs=[Port("result", "table")],
    params=[
        Param(
            "measure",
            "choice",
            "correlation",
            choices=("correlation", "covariance"),
            help="Correlation goes from -1 to 1; covariance depends on the scale of the"
            " bands",
        )
    ],
)
def band_correlation(context: RunContext, raster: Raster, measure: str) -> Table:
    """Show how similar the bands of a raster are.

    There is a row and a field for each band. A correlation of 1 means that a band says
    nothing new, -1 that it is the opposite, and 0 that the two are not related. The
    table also has the mean and the standard deviation of each band.

    Only cells with data in all bands count. The correlation with a band that has the
    same value everywhere is empty.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        warn_of_classes(reader, context)
        bands = reader.bands
        if len(bands) < 2:
            raise ToolError(f"{reader.name} has only one band")
        if len(bands) > _MOST_BANDS:
            raise ToolError(f"At most {_MOST_BANDS} bands are possible")
        count = 0
        base: Cells | None = None
        total = np.zeros(len(bands))
        products = np.zeros((len(bands), len(bands)))
        low, high = np.full(len(bands), np.inf), np.full(len(bands), -np.inf)
        for window in reader.blocks(block_size(3 * len(bands))):
            context.progress(0.9 * window[0] / reader.grid.height)
            cells = np.stack([reader.read(band, window) for band in bands])
            values = cells[:, ~np.isnan(cells).any(axis=0)].astype(np.float64)
            if not values.shape[1]:
                continue
            low = np.minimum(low, values.min(axis=1))
            high = np.maximum(high, values.max(axis=1))
            if base is None:
                # Products of numbers near 0 are more exact.
                base = values.mean(axis=1)
            values -= base[:, None]
            count += values.shape[1]
            total += values.sum(axis=1)
            products += values @ values.T
        names = reader.descriptions
    if base is None:
        raise ToolError(f"{raster.name or 'The raster'} has no cells with data")
    mean = total / count
    covariance = products / count - np.outer(mean, mean)
    deviation = np.sqrt(np.maximum(np.diag(covariance), 0))
    deviation[low == high] = 0
    if measure == "correlation":
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = (covariance / np.outer(deviation, deviation)).clip(-1, 1)
        matrix[:, deviation == 0] = matrix[deviation == 0] = np.nan
        np.fill_diagonal(matrix, np.where(deviation > 0, 1, np.nan))
    else:
        matrix = covariance
        matrix[:, deviation == 0] = matrix[deviation == 0] = 0
    context.log(f"{count:,} cells have data in all bands")
    fields: list[Field] = [
        ("band", "integer"),
        ("name", "text"),
        ("mean", "double precision"),
        ("standard_deviation", "double precision"),
    ]
    fields += [(f"band_{band}", "double precision") for band in bands]
    rows = zip(
        bands,
        names,
        (mean + base).tolist(),
        deviation.tolist(),
        matrix.tolist(),
        strict=True,
    )
    return store_table(
        ws,
        fields,
        (
            (*start, *(None if math.isnan(v) else v for v in values))
            for *start, values in rows
        ),
        name=named(raster, measure),
    )


# --- accuracy


def _references(
    ws: Workspace, context: RunContext, layer: Vector, reader: Reader, field: str
) -> tuple[list[tuple[float, float, float]], list[tuple[Shape, float]]]:
    """Return points with their class, and polygons with theirs."""
    points, polygons = [], []
    without = others = 0
    for shape in read_shapes(ws, layer, reader.grid.crs, field):
        kind = shape.geometry["type"]
        value = shape.value
        if value is None or not math.isfinite(value):
            without += 1
        elif kind == "Point":
            points.append((*shape.geometry["coordinates"][:2], value))
        elif kind == "MultiPoint":
            points += [(*p[:2], value) for p in shape.geometry["coordinates"]]
        elif kind in ("Polygon", "MultiPolygon"):
            polygons.append((shape, value))
        else:
            others += 1
    if without:
        context.log(f'{without} features have no value in "{field}"', "warning")
    if others:
        context.log(f"{others} features are no points or polygons", "warning")
    if not points and not polygons:
        raise ToolError("The reference layer has no points or polygons with a class")
    return points, polygons


def compare_classes(counts: dict[tuple[float, float], int]) -> dict[str, Any]:
    """Return the numbers that say how well two sets of classes agree.

    Args:
        counts: Number of cells for each pair of class on the map and true class.

    Returns:
        ``classes``, ``matrix`` with a row for each class on the map, ``overall`` and
        ``kappa``, which is ``None`` if both have only the same one class.
    """
    classes = sorted({value for pair in counts for value in pair})
    place = {value: index for index, value in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), np.int64)
    for (mapped, true), cells in counts.items():
        matrix[place[mapped], place[true]] += cells
    total = int(matrix.sum())
    agree = int(np.trace(matrix)) / total
    by_chance = float((matrix.sum(axis=0) / total) @ (matrix.sum(axis=1) / total))
    return {
        "classes": classes,
        "matrix": matrix,
        "overall": agree,
        "kappa": (agree - by_chance) / (1 - by_chance)
        if 1 - by_chance > 1e-12
        else None,
    }


@tools.tool(
    "accuracy_assessment",
    "Accuracy assessment",
    inputs=[
        Port("raster", "raster", help="Raster with classes to check"),
        Port("reference", "vector", help="Points or polygons with the true class"),
    ],
    outputs=[Port("result", "report")],
    params=[
        Param(
            "field",
            "field",
            help="Number field of the reference layer with the true class; the numbers"
            " are those of the raster",
        ),
        BAND,
    ],
)
def accuracy_assessment(
    context: RunContext, raster: Raster, reference: Vector, field: str, band: int
) -> Report:
    """Check how well a raster with classes agrees with places whose class is known.

    Points are compared with the cell they are in, polygons with all cells whose centre
    is inside. Where polygons overlap, the one with the highest id counts. Places
    outside of the raster and on empty cells are left out. Do not use the places that
    the classification was made with: the result would be too good.

    - Overall accuracy: share of the cells that are right.
    - Kappa: the same, but 0 is what chance alone would give, and 1 is perfect.
    - Producer's accuracy of a class: how much of what is there was found.
    - User's accuracy of a class: how much of what the map shows is right.
    - F1: a mean of both.
    """
    ws = Workspace.of(context)
    counts: dict[tuple[float, float], int] = {}

    def add(mapped: Cells, true: Cells) -> None:
        used = ~np.isnan(mapped)
        pairs = np.stack([mapped[used], true[used]]) + 0.0
        different, cells = np.unique(pairs, axis=1, return_counts=True)
        for one, other, number in zip(*different.tolist(), cells.tolist(), strict=True):
            counts[one, other] = counts.get((one, other), 0) + number
        if len(counts) > _MOST_CLASSES**2 or any(
            len({pair[side] for pair in counts}) > _MOST_CLASSES for side in (0, 1)
        ):
            raise ToolError(
                f"There are more than {_MOST_CLASSES} different values; classify the"
                " raster first"
            )

    with open_raster(raster) as reader:
        reader.check_band(band)
        points, polygons = _references(ws, context, reference, reader, field)
        if points:
            xs, ys, true = np.array(points, float).T
            mapped = reader.at(band, xs, ys, smooth=False)
            add(mapped, true)
            if missing := int(np.isnan(mapped).sum()):
                context.log(f"{missing} points are outside or on empty cells")
        if polygons:
            true = np.array([value for _, value in polygons])
            marks = [(shape, number) for number, (shape, _) in enumerate(polygons, 1)]
            for window in reader.blocks():
                context.progress(0.9 * window[0] / reader.grid.height)
                drawn = burn(marks, reader.grid.part(window), dtype="int32")
                if drawn.any():
                    values = reader.read(band, window).astype(np.float64)
                    add(values[drawn > 0], true[drawn[drawn > 0] - 1])
    if not counts:
        raise ToolError("No reference is on a cell with data")
    found = compare_classes(counts)
    matrix = found["matrix"]
    names = [label(value) for value in found["classes"]]
    on_map, in_truth = matrix.sum(axis=1).tolist(), matrix.sum(axis=0).tolist()
    right = np.diag(matrix).tolist()

    def percent(part: float, whole: float) -> float | None:
        return 100 * part / whole if whole else None

    rows = [
        [
            name,
            in_truth[i],
            on_map[i],
            right[i],
            percent(right[i], in_truth[i]),
            percent(right[i], on_map[i]),
            percent(2 * right[i], in_truth[i] + on_map[i]),
        ]
        for i, name in enumerate(names)
    ]
    table = [
        [name, *row, sum(row)] for name, row in zip(names, matrix.tolist(), strict=True)
    ]
    table.append(["Total", *in_truth, sum(in_truth)])
    return Report(
        {
            "Raster": raster.name,
            "Reference": reference.name,
            "Cells compared": int(matrix.sum()),
            "Overall accuracy (%)": 100 * found["overall"],
            "Kappa": found["kappa"],
        },
        [
            ReportTable(
                "Accuracy of each class",
                [
                    "Class",
                    "In the reference",
                    "On the map",
                    "Right",
                    "Producer's accuracy (%)",
                    "User's accuracy (%)",
                    "F1 (%)",
                ],
                rows,
            ),
            ReportTable(
                "Confusion matrix",
                ["On the map", *(f"True {name}" for name in names), "Total"],
                table,
            ),
        ],
    )


# --- samples


def share_out(count: int, sizes: Sequence[int]) -> list[int]:
    """Divide a number in proportion to sizes (largest remainder)."""
    total = sum(sizes)
    exact = [count * size / total for size in sizes]
    result = [math.floor(value) for value in exact]
    order = sorted(range(len(sizes)), key=lambda i: (result[i] - exact[i], i))
    for index in order[: count - sum(result)]:
        result[index] += 1
    return result


@tools.tool(
    "raster_sampling",
    "Raster sampling",
    inputs=[RASTER],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param(
            "count",
            "integer",
            100,
            minimum=1,
            maximum=_MOST_POINTS,
            help="Number of points; that for each class if it is the same for all",
        ),
        Param(
            "method",
            "choice",
            "random",
            choices=(
                "random",
                "same number for each class",
                "in proportion to the classes",
            ),
            help="Random points rarely hit small classes",
        ),
        SEED,
    ],
)
def raster_sampling(
    context: RunContext,
    raster: Raster,
    band: int,
    count: int,
    method: str,
    seed: int | None,
) -> Vector:
    """Create points in the middle of random cells, with the value of the cell.

    Every cell with data has the same chance and is taken at most once. If there are
    fewer cells than points, all are taken. For example, take 50 points of each class to
    check them on the ground, and use them in "Accuracy assessment".

    The two methods for classes work with up to 200 classes.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)
        rng = random_numbers(context, seed)
        by_class = method != "random"
        rows_at_once = max(1, BLOCK * BLOCK // reader.grid.width)

        def strips() -> Iterator[Window]:
            # Whole rows, so that the order of the cells is always the same.
            for top in range(0, reader.grid.height, rows_at_once):
                bottom = min(reader.grid.height, top + rows_at_once)
                yield top, bottom, 0, reader.grid.width

        if by_class:
            values, cells, _ = count_values(context, reader, band)
            if len(values) > _MOST_CLASSES:
                raise ToolError(
                    f"The band has {len(values):,} different values; use random points,"
                    " or classify the raster first"
                )
            sizes = cells.tolist()
            wanted = (
                [count] * len(sizes)
                if method == "same number for each class"
                else share_out(min(count, sum(sizes)), sizes)
            )
        else:
            values = np.zeros(1)
            sizes = [0]
            for window in strips():
                context.check_cancelled()
                sizes[0] += int(np.count_nonzero(reader.raw(window, [band])[1]))
            wanted = [count]
        if not sum(sizes):
            raise ToolError("The band has no cells with data")
        if sum(map(min, wanted, sizes)) > _MOST_POINTS:
            raise ToolError(f"At most {_MOST_POINTS:,} points are possible")
        chosen = []
        for value, number, size in zip(values.tolist(), wanted, sizes, strict=True):
            if number > size:
                what = f"Class {value:g} has" if by_class else "There are"
                context.log(f"{what} only {size} cells", "warning")
            picked = rng.choice(size, min(number, size), replace=False, shuffle=False)
            chosen.append(np.sort(picked))
        seen = [0] * len(sizes)

        def rows() -> Iterator[tuple[Any, ...]]:
            for window in strips():
                context.progress(0.9 * window[0] / reader.grid.height)
                data = reader.read(band, window).ravel()
                used = np.flatnonzero(~np.isnan(data))
                group = np.zeros(len(used), np.int64)
                if by_class:
                    group = np.searchsorted(values, data[used])
                found = []
                for number, order in enumerate(chosen):
                    here = used[group == number] if by_class else used
                    first = seen[number]
                    seen[number] += len(here)
                    low, high = np.searchsorted(order, [first, seen[number]])
                    found.append(here[order[low:high] - first])
                places = np.sort(np.concatenate(found))
                row, column = np.divmod(places, reader.grid.width)
                xs, ys = reader.grid.centres(row + window[0], column)
                yield from zip(
                    zip(xs.tolist(), ys.tolist(), strict=True),
                    data[places].tolist(),
                    strict=True,
                )

        return store_shapes(
            ws,
            context,
            reader.grid.crs,
            [("value", "double precision")],
            rows(),
            name=named(raster, "sample"),
        )
