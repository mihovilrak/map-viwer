"""Machine learning: collecting, splitting and balancing training samples."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table, Vector, unique_name
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _samples as s
from mapviewer.library._fields import (
    RANDOM,
    RESULT,
    ROWS,
    SEED,
    Rows,
    new_field,
    random_seed,
)
from mapviewer.library._models import LARGEST
from mapviewer.library._raster import (
    add_fields,
    burn,
    open_all,
    read_shapes,
    stage,
)
from mapviewer.library._scores import balanced_groups
from mapviewer.library._shapes import LAYER
from mapviewer.tools import Param, Port, tools

MAX_CELLS = 1_000_000
"""Most training cells that are written."""
_BLOCK = 1024

CLASS = Param(
    "class_field",
    "field",
    None,
    help="Field with the class; each class is then split in the same way",
)


@tools.tool(
    "split_training_and_test_data",
    "Split training and test data",
    inputs=[ROWS],
    outputs=[
        Port("training", "table", follows="rows"),
        Port("test", "table", follows="rows"),
    ],
    params=[
        Param(
            "test_share",
            "number",
            0.25,
            minimum=0.01,
            maximum=0.99,
            help="Share of the rows for the test",
        ),
        CLASS,
        SEED,
    ],
)
def split_training_and_test_data(
    context: RunContext,
    rows: Table,
    test_share: float,
    class_field: str | None,
    seed: int | None,
) -> dict[str, Table]:
    """Divide rows at random into samples to learn from and samples to test with.

    A model has to be tested with samples that it has not seen. With a class field, the
    share of each class is the same in both parts, but every class keeps at least one
    row for the training; rows without a class form a group of their own.

    Every row is in exactly one of the two results, with its id and all fields. If
    samples lie close together, they are often alike, and a random split makes models
    look too good; use "Split samples by area" then.
    """
    t = Rows(context, rows)
    seed = random_seed(context, seed)
    random = sql.SQL(RANDOM).format(t.values(str(seed)))
    group = t.sortable(class_field) if class_field else sql.SQL("1")
    [(count,)] = t.query(sql.SQL("SELECT count(*) FROM {} AS t").format(t.source))
    if count < 2:
        raise ToolError("At least two rows are needed to split them")
    ranks = sql.SQL(
        " JOIN (SELECT t.fid, row_number() OVER w AS place, count(*) OVER"
        " (PARTITION BY {group}) AS size FROM {source} AS t"
        " WINDOW w AS (PARTITION BY {group} ORDER BY {random}, t.fid)) AS s"
        " ON s.fid = t.fid"
    ).format(group=group, source=t.source, random=random)
    test = sql.SQL(
        "s.place <= least(s.size - 1, floor(s.size * {}::numeric + 0.5))"
    ).format(sql.Literal(test_share))
    training = t.store(joins=ranks, where=sql.SQL("NOT ({})").format(test))
    context.progress(0.5)
    tested = t.store(joins=ranks, where=test)
    [(used,)] = t.query(
        sql.SQL("SELECT count(*) FROM {} AS t").format(t.ws.relation(tested))
    )
    if not used:
        raise ToolError("The share is too small: there would be no row for the test")
    context.log(f"{count - used:,} rows for training, {used:,} for the test")
    return {"training": _named(training, "training"), "test": _named(tested, "test")}


def _named(data: Table, what: str) -> Table:
    return dataclasses.replace(data, name=f"{data.name} {what}".strip())


@tools.tool(
    "split_samples_by_area",
    "Split samples by area",
    inputs=[LAYER],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "size",
            "number",
            1000,
            minimum=0.001,
            help="Metres; width of the squares that stay together. Choose it larger"
            " than the distance over which samples are alike",
        ),
        Param("parts", "integer", 5, minimum=2, maximum=100, help="Number of parts"),
        new_field("part"),
        SEED,
    ],
)
def split_samples_by_area(
    context: RunContext,
    layer: Vector,
    size: float,
    parts: int,
    new_field: str,
    seed: int | None,
) -> Table:
    """Divide samples into parts, and keep those that are near each other together.

    Samples that are close to each other are often alike. If some of them are used for
    learning and others for testing, a model looks better than it is at new places. Here
    the layer is covered with squares, and all samples in a square, by their centre, get
    the same part. The parts have about the same number of samples.

    The number of the part, from 1, goes to a new field. Use one part for the test and
    the others for training. Features without a geometry have no part. "Spatial
    cross-validation" does all of this by itself.
    """
    t = Rows(context, layer)
    t.new(new_field)
    seed = random_seed(context, seed)
    fids, groups = s.areas(context, layer, size)
    part = balanced_groups(groups, parts, seed % 2**32) + 1
    context.log(
        f"{len(np.unique(groups)):,} squares; samples in each part:"
        f" {', '.join(str(n) for n in np.bincount(part)[1:])}"
    )
    return add_fields(
        t.ws,
        context,
        layer,
        [(new_field, "integer")],
        zip(fids.tolist(), part.tolist(), strict=True),
        name=layer.name,
    )


@tools.tool(
    "extract_training_pixels",
    "Extract training pixels",
    inputs=[
        Port(
            "rasters",
            "raster",
            many=True,
            help="Images or other rasters to learn from; all are read on the cells of"
            " the first",
        ),
        Port("features", "vector", help="Areas or points with a known class"),
    ],
    outputs=[Port("result", "table")],
    params=[
        Param(
            "label_field",
            "field",
            help="Field of the features with the class, or with a number to predict",
        ),
        Param(
            "most_per_class",
            "integer",
            5000,
            minimum=1,
            maximum=MAX_CELLS,
            help="Take at most this many cells of each class, chosen at random",
        ),
        Param(
            "touching",
            "boolean",
            False,
            help="Also take cells at the border whose centre is outside of the shape",
        ),
        SEED,
    ],
)
def extract_training_pixels(
    context: RunContext,
    rasters: Sequence[Raster],
    features: Vector,
    label_field: str,
    most_per_class: int,
    touching: bool,
    seed: int | None,
) -> Table:
    """Make a table with the values of all bands in the cells of labelled features.

    There is one row for each cell whose centre is in a polygon, or that has a point or
    line. Train a model on this table, and use it with "Predict to raster". The table
    has the field with the class, ``feature_id``, and a field for each band: the
    description of the band, or ``band_1``, ``band_2`` and so on, counted through all
    rasters.

    Where features overlap, the one with the highest id counts. Features without a class
    and cells without any data are left out. A cell without data in some bands has empty
    fields. At most 1,000,000 cells are written.

    Cells of the same feature are often alike, so a model looks too good if some of them
    are used for learning and others for testing.
    """
    t = Rows(context, features)
    seed = random_seed(context, seed)
    found = training_cells(
        context,
        rasters,
        t,
        label_field,
        most_per_class=most_per_class,
        touching=touching,
        seed=seed,
    )
    kept, names = found.cells, found.names
    fids = found.fids
    table, _ = stage(
        t.ws,
        ["bigint", "integer", *(["double precision"] * len(names))],
        (
            (cell, fid, *(None if v != v else v for v in row))
            for cell, fid, row in zip(
                kept.cells.tolist(), fids, kept.values.tolist(), strict=True
            )
        ),
    )
    taken = {"fid", "geom", *names}
    label = unique_name(label_field, taken)
    feature = unique_name("feature_id", taken | {label})
    columns = [
        sql.SQL(", {} AS {}").format(sql.Identifier("s", f"c{i}"), identifier(name))
        for i, name in enumerate(names, 2)
    ]
    query = sql.SQL(
        "SELECT row_number() OVER (ORDER BY s.c0) AS fid, {} AS {}, s.c1 AS {} {}"
        " FROM {} AS s JOIN {} AS t ON t.fid = s.c1"
    ).format(
        t.ref(label_field),
        identifier(label),
        identifier(feature),
        sql.Composed(columns),
        table,
        t.source,
    )
    return t.table(query, "training pixels")


@dataclasses.dataclass(slots=True, frozen=True)
class TrainingCells:
    """Cells under labelled features.

    Attributes:
        names: Names of the bands.
        classes: The labels as text, sorted.
        cells: The cells; their codes are places in :attr:`classes`.
        fids: Feature of each cell.
    """

    names: list[str]
    classes: list[str]
    cells: Cells
    fids: list[int]


def training_cells(
    context: RunContext,
    rasters: Sequence[Raster],
    t: Rows,
    label_field: str,
    *,
    most_per_class: int,
    touching: bool,
    seed: int,
) -> TrainingCells:
    """Read the cells under features that have a label.

    Raises:
        ToolError: If there are none, or too many.
    """
    layer = t.data
    if not isinstance(layer, Vector):
        raise ToolError("A layer with shapes is needed")
    labels = {
        fid: value
        for fid, value in t.query(
            sql.SQL("SELECT t.fid, {} FROM {} AS t").format(
                s.text_value(t, label_field), t.source
            )
        )
        if value is not None
    }
    with open_all(rasters, context) as readers:
        names = s.band_names(readers)
        grid = readers[0].grid
        shapes = [
            shape for shape in read_shapes(t.ws, layer, grid.crs) if shape.fid in labels
        ]
        if not shapes:
            raise ToolError(f'No feature has a shape and a value in "{label_field}"')
        classes, codes = np.unique(
            [labels[shape.fid] for shape in shapes], return_inverse=True
        )
        kept = Cells(len(names), most_per_class, len(classes))
        blocks = list(readers[0].blocks(_BLOCK))
        for number, window in enumerate(blocks):
            context.progress(0.05 + 0.7 * number / len(blocks))
            part = grid.part(window)
            places = burn(
                ((shape, i) for i, shape in enumerate(shapes, 1)),
                part,
                dtype="int32",
                all_touched=touching,
            )
            chosen = places > 0
            if not chosen.any():
                continue
            values = np.stack(
                [
                    reader.read(band, window)[chosen].astype(float)
                    for reader in readers
                    for band in reader.bands
                ],
                axis=1,
            )
            values[~(np.abs(values) <= LARGEST)] = np.nan
            rows, columns = np.nonzero(chosen)
            cells = (rows + window[0]) * grid.width + columns + window[2]
            chance = np.random.default_rng([seed % 2**32, number]).random(len(cells))
            of = places[chosen] - 1
            kept.add(cells, of, codes[of], chance, values)
    if not kept.total:
        raise ToolError("No cell with data is under the features")
    if kept.count < kept.total:
        context.log(
            f"{kept.count:,} of {kept.total:,} cells are used, chosen at random"
        )
    if kept.count > MAX_CELLS:
        raise ToolError(
            f"{kept.count:,} cells are too many; lower most_per_class so that there"
            f" are at most {MAX_CELLS:,}"
        )
    # A field with measured numbers can have thousands of values.
    for code, name in enumerate(classes[:50]):
        context.log(f"{name}: {int((kept.codes == code).sum()):,} cells")
    return TrainingCells(
        names,
        [str(name) for name in classes],
        kept,
        [shapes[i].fid for i in kept.features],
    )


class Cells:
    """Cells that were chosen so far, at most a number of each class."""

    def __init__(self, bands: int, limit: int, classes: int) -> None:
        self._limit = limit
        self._classes = classes
        self.total = 0
        self.cells = np.empty(0, np.int64)
        self.features = np.empty(0, np.int64)
        self.codes = np.empty(0, np.int64)
        self._chance = np.empty(0)
        self.values = np.empty((0, bands))

    @property
    def count(self) -> int:
        return len(self.cells)

    def add(
        self,
        cells: np.ndarray,
        features: np.ndarray,
        codes: np.ndarray,
        chance: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Add the cells of a block, and drop those that are too many."""
        good = ~np.isnan(values).all(axis=1)
        self.total += int(good.sum())
        self.cells = np.concatenate([self.cells, cells[good]])
        self.features = np.concatenate([self.features, features[good]])
        self.codes = np.concatenate([self.codes, codes[good]])
        self._chance = np.concatenate([self._chance, chance[good]])
        self.values = np.concatenate([self.values, values[good]])
        order = np.lexsort((self._chance, self.codes))
        starts = np.searchsorted(self.codes[order], np.arange(self._classes))
        place = np.arange(len(order)) - starts[self.codes[order]]
        chosen = np.sort(order[place < self._limit])
        for name in ("cells", "features", "codes", "_chance", "values"):
            setattr(self, name, getattr(self, name)[chosen])


@tools.tool(
    "balance_classes",
    "Balance classes",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("class_field", "field", help="Field with the class"),
        Param(
            "method",
            "choice",
            "leave rows out",
            choices=("leave rows out", "repeat rows"),
            help="Reduce all classes to the smallest one, or repeat the rows of rare"
            " classes until they are as many as the largest one",
        ),
        Param(
            "rows_per_class",
            "integer",
            None,
            minimum=1,
            maximum=100_000,
            help="Number of rows of each class. Classes with more lose rows; classes"
            " with fewer get repeated rows, but only if you chose to repeat rows",
        ),
        SEED,
    ],
)
def balance_classes(
    context: RunContext,
    rows: Table,
    class_field: str,
    method: str,
    rows_per_class: int | None,
    seed: int | None,
) -> Table:
    """Get the same number of rows for each class, for models that learn from them.

    A model that sees 990 fields and 10 forests can be right in 99 % of all cases
    without ever finding a forest. Rows are chosen at random. If rows are repeated, each
    row of a class occurs about the same number of times, and all get new ids.

    Rows without a class are left out. Balance only the samples for training, never
    those for the test, and split them before: a repeated row must not be in both.
    Most training tools can give classes the same weight instead, with ``balanced``.
    """
    t = Rows(context, rows)
    seed = random_seed(context, seed)
    key = t.sortable(class_field)
    counts = [
        n
        for (n,) in t.query(
            sql.SQL(
                "SELECT count(*) FROM {} AS t WHERE {} IS NOT NULL GROUP BY {}"
            ).format(t.source, key, key)
        )
    ]
    if len(counts) < 2:
        raise ToolError(f'"{class_field}" needs at least two classes')
    repeat = method == "repeat rows"
    wanted = rows_per_class or (max(counts) if repeat else min(counts))
    if wanted * len(counts) > 5_000_000:
        raise ToolError("That would be too many rows; choose fewer rows per class")
    random = sql.SQL(RANDOM).format(t.values(str(seed)))
    copies = (
        sql.SQL(
            "(s.wanted / s.size + CASE WHEN s.place <= mod(s.wanted, s.size) THEN 1"
            " ELSE 0 END)"
        )
        if repeat
        else sql.SQL("CASE WHEN s.place <= s.wanted THEN 1 ELSE 0 END")
    )
    joins = sql.SQL(
        " JOIN (SELECT t.fid, {wanted}::bigint AS wanted, count(*) OVER"
        " (PARTITION BY {key}) AS size, row_number() OVER (PARTITION BY {key}"
        " ORDER BY {random}, t.fid) AS place FROM {source} AS t"
        " WHERE {key} IS NOT NULL) AS s ON s.fid = t.fid"
        " CROSS JOIN LATERAL generate_series(1, {copies}) AS c"
    ).format(
        wanted=sql.Literal(wanted),
        key=key,
        random=random,
        source=t.source,
        copies=copies,
    )
    context.log(f"{len(counts)} classes with up to {wanted:,} rows each")
    return t.store(joins=joins)
