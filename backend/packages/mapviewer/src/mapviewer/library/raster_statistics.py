"""Raster analysis: statistics of rasters, across rasters and in zones; volumes."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Report, ReportChart, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    NAN,
    RESAMPLING,
    Field,
    Layout,
    Reader,
    Shape,
    add_fields,
    burn,
    cell_areas,
    named,
    open_all,
    open_raster,
    read_shapes,
    store_shapes,
    store_table,
    write,
)
from mapviewer.library._raster_math import (
    CELL_STATISTICS,
    ZONE_STATISTICS,
    Cells,
    Totals,
    Window,
    label,
    merge_counts,
    split_list,
    statistic_of,
    windows,
)
from mapviewer.library.raster_algebra import block_size
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTER = Port("raster", "raster", help="Raster to analyse")
ZONES = Port("zones", "vector", help="Polygons")
REPORT = Port("result", "report")

_DISTINCT = ("median", "majority", "minority", "variety")
_MANY_VALUES = 1_000_000


# --- across rasters


@tools.tool(
    "cell_statistics",
    "Cell statistics",
    inputs=[Port("rasters", "raster", many=True, help="The first one sets the cells")],
    outputs=[Port("result", "raster")],
    params=[
        Param(
            "statistic",
            "choice",
            "mean",
            choices=CELL_STATISTICS,
            help="What to calculate from the values at the same place",
        ),
        BAND,
        Param(
            "skip_empty",
            "boolean",
            True,
            help="Use the rasters that have data at a cell; otherwise the result is"
            " empty as soon as one raster is",
        ),
        RESAMPLING,
    ],
)
def cell_statistics(
    context: RunContext,
    rasters: list[Raster],
    statistic: str,
    band: int,
    skip_empty: bool,
    resampling: str,
) -> Raster:
    """Calculate a statistic for each cell across several rasters.

    The same band of each raster is used. The standard deviation is that of all
    values, not of a sample. The count is the number of rasters with data.
    """
    ws = Workspace.of(context)
    with open_all(rasters, context, resampling) as readers:
        for reader in readers:
            reader.check_band(band)
        dtype = str(np.result_type(*(reader.float_type for reader in readers)))

        def part(window: Window) -> Cells:
            stack = np.stack(
                [reader.read(band, window).astype(dtype) for reader in readers]
            )
            result = statistic_of(stack, statistic)
            if not skip_empty:
                result = np.where(np.isnan(stack).any(axis=0), np.nan, result)
            return result

        layout = Layout("int32", -1) if statistic == "count" else Layout(dtype)
        return write(
            ws,
            context,
            readers[0].grid,
            layout,
            part,
            name=f"{statistic.capitalize()} of rasters",
            size=block_size(2 * len(readers)),
        )


# --- zones


TOUCHED = Param(
    "all_touched",
    "boolean",
    False,
    help="Count all cells that touch a polygon, not only those whose centre is inside",
)


def _zone_parts(
    reader: Reader,
    band: int,
    shape: Shape,
    all_touched: bool,
) -> Iterator[tuple[Window, Cells, Cells]]:
    """Return the cells of a polygon in blocks: window, values and whether inside."""
    around = reader.grid.window_of(shape.bounds, margin=1)
    if around is None:
        return
    top, bottom, left, right = around
    for part in windows(bottom - top, right - left):
        window = top + part[0], top + part[1], left + part[2], left + part[3]
        inside = burn(
            [(shape, 1)], reader.grid.part(window), all_touched=all_touched
        ).astype(bool)
        if inside.any():
            yield window, reader.read(band, window), inside


@dataclasses.dataclass(slots=True)
class _Small:
    """Counts the polygons that no cell centre is in."""

    count: int = 0

    def parts(
        self, reader: Reader, band: int, shape: Shape, all_touched: bool
    ) -> Iterator[tuple[Window, Cells, Cells]]:
        empty = True
        for part in _zone_parts(reader, band, shape, all_touched):
            empty = False
            yield part
        if empty and not all_touched:
            for part in _zone_parts(reader, band, shape, True):
                if empty:
                    self.count += 1
                    empty = False
                yield part

    def report(self, context: RunContext) -> None:
        if self.count:
            context.log(
                f"{self.count} polygons contain no centre of a cell; the cells they"
                " touch were used for them"
            )


def _zone_statistics(
    context: RunContext,
    zones: Vector,
    raster: Raster,
    band: int,
    statistics: str,
    prefix: str,
    all_touched: bool,
    geometry: bool,
) -> Any:
    ws = Workspace.of(context)
    chosen = [name.lower().replace(" ", "_") for name in split_list(statistics)]
    if unknown := [name for name in chosen if name not in ZONE_STATISTICS]:
        raise ToolError(
            f"Unknown statistic {unknown[0]}; choose from {', '.join(ZONE_STATISTICS)}"
        )
    if not chosen:
        raise ToolError("Enter at least one statistic")
    chosen = list(dict.fromkeys(chosen))
    distinct = any(name in _DISTINCT for name in chosen)
    small = _Small()
    with open_raster(raster) as reader:
        reader.check_band(band)
        areas = cell_areas(reader.grid)

        def rows() -> Iterator[Sequence[Any]]:
            shapes = _polygons(ws, zones, reader)
            for shape in _progress(ws, context, zones, shapes):
                totals = Totals(distinct)
                area = 0.0
                for window, values, inside in small.parts(
                    reader, band, shape, all_touched
                ):
                    used = np.where(inside, values, np.nan)
                    totals.add(used)
                    per_row = np.count_nonzero(~np.isnan(used), axis=1)
                    area += float(per_row @ areas[window[0] : window[1]])
                yield shape.fid, *(totals.get(name) for name in chosen), area

        fields: list[Field] = []
        for name in chosen:
            whole = name in ("count", "variety")
            fields.append((prefix + name, "bigint" if whole else "double precision"))
        fields.append((prefix + "area", "double precision"))
        result = add_fields(
            ws,
            context,
            zones,
            fields,
            list(rows()),
            name=f"{zones.name or 'Zones'} statistics",
            geometry=geometry,
        )
    small.report(context)
    return result


def _polygons(ws: Workspace, zones: Vector, reader: Reader) -> Iterator[Shape]:
    for shape in read_shapes(ws, zones, reader.grid.crs, grid=reader.grid):
        if shape.geometry["type"] not in ("Polygon", "MultiPolygon"):
            raise ToolError(f"Feature {shape.fid} is not a polygon")
        yield shape


def _progress(
    ws: Workspace, context: RunContext, layer: Vector, shapes: Iterator[Shape]
) -> Iterator[Shape]:
    """Report the progress while features are processed."""
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {} AS t").format(ws.relation(layer)), {}
        ).fetchone()
    total = max(1, row[0] if row else 1)
    for number, shape in enumerate(shapes):
        context.progress(0.9 * number / total)
        yield shape


STATISTICS = Param(
    "statistics",
    "text",
    "count, mean, minimum, maximum",
    help="Names separated by commas: " + ", ".join(ZONE_STATISTICS),
)
PREFIX = Param("prefix", "text", "", help="Put before the names of the new fields")


@tools.tool(
    "zonal_statistics",
    "Zonal statistics",
    inputs=[ZONES, RASTER],
    outputs=[Port("result", "vector")],
    params=[BAND, STATISTICS, PREFIX, TOUCHED],
)
def zonal_statistics(
    context: RunContext,
    zones: Vector,
    raster: Raster,
    band: int,
    statistics: str,
    prefix: str,
    all_touched: bool,
) -> Vector:
    """Add statistics of the cells in each polygon as new fields.

    Each polygon is measured on its own, so polygons may overlap. Cells without data
    do not count. If no centre of a cell is in a polygon, the cells it touches are
    used, and the log says how often that happened.

    The field "area" is the true area of the cells with data, in square metres. The
    standard deviation and variance are those of all cells, not of a sample. If
    several values are equally common, the lowest is the majority.
    """
    return _zone_statistics(
        context, zones, raster, band, statistics, prefix, all_touched, True
    )


@tools.tool(
    "zonal_statistics_as_table",
    "Zonal statistics as table",
    inputs=[ZONES, RASTER],
    outputs=[Port("result", "table")],
    params=[BAND, STATISTICS, PREFIX, TOUCHED],
)
def zonal_statistics_as_table(
    context: RunContext,
    zones: Vector,
    raster: Raster,
    band: int,
    statistics: str,
    prefix: str,
    all_touched: bool,
) -> Table:
    """List statistics of the cells in each polygon in a table without geometry.

    The table has the fields of the polygons and the statistics. They are explained
    in the help of "Zonal statistics".
    """
    return _zone_statistics(
        context, zones, raster, band, statistics, prefix, all_touched, False
    )


@tools.tool(
    "zonal_majority",
    "Zonal majority",
    inputs=[ZONES, RASTER],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param("field", "text", "majority", help="Name of the new field"),
        TOUCHED,
    ],
)
def zonal_majority(
    context: RunContext,
    zones: Vector,
    raster: Raster,
    band: int,
    field: str,
    all_touched: bool,
) -> Vector:
    """Add the most common value of the cells in each polygon as a new field.

    A second field, ending in "_percent", tells how many of the cells with data have
    this value. If several values are equally common, the lowest is used. If no centre
    of a cell is in a polygon, the cells it touches are used.
    """
    ws = Workspace.of(context)
    small = _Small()
    name = field.strip() or "majority"
    with open_raster(raster) as reader:
        reader.check_band(band)

        def rows() -> Iterator[Sequence[Any]]:
            shapes = _polygons(ws, zones, reader)
            for shape in _progress(ws, context, zones, shapes):
                totals = Totals(distinct=True)
                for _, values, inside in small.parts(reader, band, shape, all_touched):
                    totals.add(values[inside])
                if totals.count:
                    share = float(100 * totals.values()[1].max() / totals.count)
                    yield shape.fid, totals.get("majority"), share

        result = add_fields(
            ws,
            context,
            zones,
            [(name, "double precision"), (f"{name}_percent", "double precision")],
            list(rows()),
            name=f"{zones.name or 'Zones'} majority",
        )
    small.report(context)
    return result


@tools.tool(
    "zonal_histogram",
    "Zonal histogram",
    inputs=[ZONES, RASTER],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param("prefix", "text", "class_", help="Put before the value in field names"),
        Param(
            "unit",
            "choice",
            "cells",
            choices=("cells", "square metres", "percent"),
            help="Percent is the share of the cells with data",
        ),
        TOUCHED,
    ],
)
def zonal_histogram(
    context: RunContext,
    zones: Vector,
    raster: Raster,
    band: int,
    prefix: str,
    unit: str,
    all_touched: bool,
) -> Vector:
    """Add a field for each class of a raster, with how much of it is in each polygon.

    The raster must have at most 200 different values in the polygons; classify others
    first. If no centre of a cell is in a polygon, the cells it touches are used.
    """
    ws = Workspace.of(context)
    small = _Small()
    found: dict[int, dict[float, tuple[int, float]]] = {}
    classes: set[float] = set()
    with open_raster(raster) as reader:
        reader.check_band(band)
        areas = cell_areas(reader.grid)
        shapes = _polygons(ws, zones, reader)
        for shape in _progress(ws, context, zones, shapes):
            counts: dict[float, tuple[int, float]] = {}
            for window, values, inside in small.parts(reader, band, shape, all_touched):
                rows, columns = np.nonzero(inside & ~np.isnan(values))
                cells = values[rows, columns]
                different, index = np.unique(cells, return_inverse=True)
                number = np.bincount(index, minlength=len(different))
                area = np.bincount(
                    index, areas[window[0] + rows], minlength=len(different)
                )
                for value, n, a in zip(
                    different.tolist(), number.tolist(), area.tolist(), strict=True
                ):
                    old = counts.get(value, (0, 0.0))
                    counts[value] = old[0] + n, old[1] + a
                classes |= set(different.tolist())
                if len(classes) > 200:
                    raise ToolError(
                        "The raster has more than 200 different values; classify it"
                        ' first, for example with "Reclassify by table"'
                    )
            found[shape.fid] = counts
    small.report(context)
    if not classes:
        raise ToolError("There are no cells with data in the polygons")
    order = sorted(classes)

    def amounts() -> Iterator[Sequence[Any]]:
        for fid, counts in found.items():
            total = sum(n for n, _ in counts.values())
            row: list[Any] = [fid]
            for value in order:
                n, area = counts.get(value, (0, 0.0))
                if unit == "percent":
                    row.append(100 * n / total if total else None)
                else:
                    row.append(n if unit == "cells" else area)
            yield row

    kind = "bigint" if unit == "cells" else "double precision"
    return add_fields(
        ws,
        context,
        zones,
        [(prefix + label(value), kind) for value in order],
        amounts(),
        name=f"{zones.name or 'Zones'} histogram",
    )


# --- two rasters with classes


@dataclasses.dataclass(slots=True)
class _Pairs:
    """Cells and area of each pair of classes."""

    pairs: list[tuple[float, float]]
    cells: list[int]
    areas: list[float]


def _cross(
    context: RunContext, first: Reader, second: Reader, bands: tuple[int, int]
) -> _Pairs:
    areas = cell_areas(first.grid)
    counts: list[tuple[Cells, Cells]] = []
    sizes: list[tuple[Cells, Cells]] = []
    for window in first.blocks():
        context.progress(0.9 * window[0] / first.grid.height)
        one = first.read(bands[0], window).astype(np.float64)
        two = second.read(bands[1], window).astype(np.float64)
        rows, columns = np.nonzero(~np.isnan(one) & ~np.isnan(two))
        if not rows.size:
            continue
        # Adding 0 turns -0.0 into 0.0; complex numbers sort by both parts.
        pair = (one[rows, columns] + 0.0) + 1j * (two[rows, columns] + 0.0)
        different, index = np.unique(pair, return_inverse=True)
        counts.append((different, np.bincount(index)))
        sizes.append((different, np.bincount(index, areas[window[0] + rows])))
        if len(counts) > 20:
            counts, sizes = [merge_counts(counts)], [merge_counts(sizes)]
        if len(counts[-1][0]) > _MANY_VALUES:
            break
    if not counts:
        raise ToolError("The rasters have no cells in common that both have data")
    different, cells = merge_counts(counts)
    if len(different) > _MANY_VALUES:
        raise ToolError("The rasters have too many different values; classify them")
    return _Pairs(
        list(zip(different.real.tolist(), different.imag.tolist(), strict=True)),
        cells.tolist(),
        merge_counts(sizes)[1].tolist(),
    )


FIRST_BAND = Param("band", "integer", 1, minimum=1, help="Band of the first raster")
SECOND_BAND = Param(
    "second_band", "integer", 1, minimum=1, help="Band of the second raster"
)


@tools.tool(
    "cross_tabulate_rasters",
    "Cross-tabulate rasters",
    inputs=[
        Port("raster", "raster", help="Classes; sets the cells"),
        Port("second", "raster", help="Other classes"),
    ],
    outputs=[Port("result", "table")],
    params=[FIRST_BAND, SECOND_BAND],
)
def cross_tabulate_rasters(
    context: RunContext, raster: Raster, second: Raster, band: int, second_band: int
) -> Table:
    """List each pair of classes of two rasters, with its cells and true area.

    There is a row for each pair that occurs. Areas are in square metres. Cells where
    one of the rasters is empty are left out. If the cells differ, the nearest cell of
    the second raster is used.
    """
    ws = Workspace.of(context)
    with open_all([raster, second], context) as (first, other):
        bands = first.check_band(band), other.check_band(second_band)
        found = _cross(context, first, other, bands)
    total = sum(found.areas)
    return store_table(
        ws,
        [
            ("first", "double precision"),
            ("second", "double precision"),
            ("cells", "bigint"),
            ("area", "double precision"),
            ("percent", "double precision"),
        ],
        (
            (*pair, cells, area, 100 * area / total)
            for pair, cells, area in zip(
                found.pairs, found.cells, found.areas, strict=True
            )
        ),
        name=f"{raster.name or 'Raster'} by {second.name or 'raster'}",
    )


@tools.tool(
    "change_matrix",
    "Change matrix",
    inputs=[
        Port("before", "raster", help="Classes at the earlier date; sets the cells"),
        Port("after", "raster", help="Classes at the later date"),
    ],
    outputs=[Port("result", "table")],
    params=[
        Param("band", "integer", 1, minimum=1, help="Band of the earlier raster"),
        Param("after_band", "integer", 1, minimum=1, help="Band of the later raster"),
        Param(
            "unit",
            "choice",
            "square metres",
            choices=("square metres", "hectares", "cells"),
            help="Unit of the areas in the table",
        ),
    ],
)
def change_matrix(
    context: RunContext,
    before: Raster,
    after: Raster,
    band: int,
    after_band: int,
    unit: str,
) -> Table:
    """Show how much of each class became which other class.

    There is a row for each class of the earlier raster and a field for each class of
    the later one; the diagonal did not change. Areas are true areas. Cells where one
    of the rasters is empty are left out. At most 200 classes are possible.
    """
    ws = Workspace.of(context)
    with open_all([before, after], context) as (first, other):
        bands = first.check_band(band), other.check_band(after_band)
        found = _cross(context, first, other, bands)
    starts = sorted({pair[0] for pair in found.pairs})
    ends = sorted({pair[1] for pair in found.pairs})
    if max(len(starts), len(ends)) > 200:
        raise ToolError("The rasters have more than 200 classes")
    amounts = found.cells if unit == "cells" else found.areas
    factor = 1e-4 if unit == "hectares" else 1
    amount = {
        pair: value * factor for pair, value in zip(found.pairs, amounts, strict=True)
    }
    total = sum(amount.values())
    same = sum(value for pair, value in amount.items() if pair[0] == pair[1])
    context.log(f"{100 * same / total:.2f}% did not change")
    fields: list[Field] = [("from_class", "double precision")]
    fields += [("to_" + label(end), "double precision") for end in ends]
    fields.append(("total", "double precision"))
    rows = []
    for start in starts:
        row = [amount.get((start, end), 0) for end in ends]
        rows.append([start, *row, sum(row)])
    return store_table(
        ws,
        fields,
        rows,
        name=f"{before.name or 'Raster'} to {after.name or 'raster'}",
    )


# --- statistics of one raster


@tools.tool(
    "raster_statistics",
    "Raster statistics",
    inputs=[RASTER],
    outputs=[REPORT],
)
def raster_statistics(context: RunContext, raster: Raster) -> Report:
    """Calculate exact statistics of all bands.

    Cells without data are only counted. The standard deviation is that of all cells,
    not of a sample.
    """
    with open_raster(raster) as reader:
        rows = []
        for number, band in enumerate(reader.bands):
            context.progress(number / len(reader.bands))
            totals = reader.totals(band, context)
            deviation = totals.get("standard_deviation")
            rows.append(
                [
                    band,
                    reader.descriptions[number],
                    _plain(totals.minimum),
                    _plain(totals.maximum),
                    _plain(totals.mean),
                    _plain(deviation),
                    totals.total if totals.count else None,
                    totals.count,
                    reader.grid.cells - totals.count,
                ]
            )
        columns = [
            "Band",
            "Name",
            "Minimum",
            "Maximum",
            "Mean",
            "Standard deviation",
            "Sum",
            "Cells with data",
            "Empty cells",
        ]
        values = {"Raster": raster.name, "Type": reader.dtype}
        if len(rows) == 1:
            pairs = zip(columns[2:], rows[0][2:], strict=True)
            values |= dict(pairs)
        return Report(values, [ReportTable("Bands", columns, rows)])


def _plain(value: float | None) -> float | None:
    """Return a value for JSON, which has no NaN."""
    return None if value is None or math.isnan(value) else float(value)


@tools.tool(
    "raster_histogram",
    "Raster histogram",
    inputs=[RASTER],
    outputs=[REPORT],
    params=[
        Param(
            "band", "integer", None, minimum=1, help="Number of the band; empty for all"
        ),
        Param("classes", "integer", 50, minimum=2, maximum=1000, help="Number of bars"),
        Param(
            "minimum",
            "number",
            None,
            minimum=-1e300,
            maximum=1e300,
            help="Empty for the lowest value",
        ),
        Param(
            "maximum",
            "number",
            None,
            minimum=-1e300,
            maximum=1e300,
            help="Empty for the highest value",
        ),
    ],
)
def raster_histogram(
    context: RunContext,
    raster: Raster,
    band: int | None,
    classes: int,
    minimum: float | None,
    maximum: float | None,
) -> Report:
    """Count how many cells have values in each of a number of equal steps.

    All bands use the same steps. Cells outside of the minimum and maximum are left out;
    the log tells how many. Whole numbers get no more steps than there are values.
    """
    with open_raster(raster) as reader:
        bands = reader.bands if band is None else [reader.check_band(band)]
        low, high = minimum, maximum
        if low is None or high is None:
            found = [reader.totals(number, context) for number in bands]
            found = [totals for totals in found if totals.count]
            if not found:
                raise ToolError("The raster has no cells with data")
            low = min(t.minimum for t in found) if low is None else low
            high = max(t.maximum for t in found) if high is None else high
        if low > high:
            raise ToolError("The minimum is above the maximum")
        whole = np.dtype(reader.dtype).kind != "f" and not reader.scaled
        if whole and high - low < classes:
            edges = np.arange(math.floor(low), math.floor(high) + 2) - 0.5
            labels = [str(int(v)) for v in (edges[:-1] + 0.5).tolist()]
        else:
            if low == high:
                low, high = low - 0.5, high + 0.5
            edges = np.linspace(low, high, classes + 1)
            labels = [f"{v:.6g}" for v in ((edges[:-1] + edges[1:]) / 2).tolist()]
        series: dict[str, list[float | None]] = {}
        outside = 0
        for position, number in enumerate(bands):
            counts = np.zeros(len(edges) - 1, np.int64)
            for window in reader.blocks():
                context.progress(
                    (position + window[0] / reader.grid.height) / len(bands)
                )
                cells = reader.read(number, window)
                cells = cells[~np.isnan(cells)]
                here = np.histogram(cells, edges)[0]
                counts += here
                outside += cells.size - int(here.sum())
            text = reader.descriptions[reader.bands.index(number)]
            name = text if text and text not in series else f"Band {number}"
            series[name] = counts.tolist()
        if outside:
            context.log(f"{outside} cells are outside of the limits")
    bounds = zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True)
    rows = [
        [low_edge, high_edge, *(values[i] for values in series.values())]
        for i, (low_edge, high_edge) in enumerate(bounds)
    ]
    return Report(
        {"Raster": raster.name},
        [ReportTable("Cells per step", ["From", "To", *series], rows)],
        [ReportChart("Histogram", "bar", labels, series)],
    )


@tools.tool(
    "unique_values_report",
    "Unique values report",
    inputs=[RASTER],
    outputs=[Port("result", "table")],
    params=[BAND],
)
def unique_values_report(context: RunContext, raster: Raster, band: int) -> Table:
    """List all values of a raster with their number of cells and true area.

    Areas are in square metres, the percentage is that of the area with data. Made for
    classes: rasters with more than one million different values are refused.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        values, cells, areas = count_values(context, reader, band)
    total = float(areas.sum())
    return store_table(
        ws,
        [
            ("value", "double precision"),
            ("cells", "bigint"),
            ("area", "double precision"),
            ("percent", "double precision"),
        ],
        zip(
            values.tolist(),
            cells.tolist(),
            areas.tolist(),
            (100 * areas / total).tolist(),
            strict=True,
        ),
        name=named(raster, "values"),
    )


def count_values(
    context: RunContext, reader: Reader, band: int
) -> tuple[Cells, Cells, Cells]:
    """Return the different values of a band, their cells and area in square metres."""
    reader.check_band(band)
    size = cell_areas(reader.grid)
    counts: list[tuple[Cells, Cells]] = []
    areas: list[tuple[Cells, Cells]] = []
    for window in reader.blocks():
        context.progress(0.9 * window[0] / reader.grid.height)
        data = reader.read(band, window)
        rows, columns = np.nonzero(~np.isnan(data))
        if not rows.size:
            continue
        different, index = np.unique(data[rows, columns], return_inverse=True)
        counts.append((different, np.bincount(index)))
        areas.append((different, np.bincount(index, size[window[0] + rows])))
        if len(counts) > 20 or len(different) > _MANY_VALUES:
            counts, areas = [merge_counts(counts)], [merge_counts(areas)]
            if len(counts[0][0]) > _MANY_VALUES:
                raise ToolError(
                    f"The band has more than {_MANY_VALUES:,} different values"
                )
    if not counts:
        raise ToolError("The band has no cells with data")
    values, cells = merge_counts(counts)
    if len(values) > _MANY_VALUES:
        raise ToolError(f"The band has more than {_MANY_VALUES:,} different values")
    return values, cells, merge_counts(areas)[1]


# --- volumes


@tools.tool(
    "raster_surface_volume",
    "Raster surface volume",
    inputs=[Port("raster", "raster", help="Heights in metres")],
    outputs=[REPORT],
    params=[
        BAND,
        Param(
            "level",
            "number",
            0,
            minimum=-1e9,
            maximum=1e9,
            help="Height of the level, in metres",
        ),
    ],
)
def raster_surface_volume(
    context: RunContext, raster: Raster, band: int, level: float
) -> Report:
    """Calculate the volume between a surface and a horizontal level.

    Volumes above and below the level are added up separately, in cubic metres: the
    height difference of each cell times its true area. Heights must be in metres.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        above = below = above_area = below_area = level_area = 0.0
        areas = cell_areas(reader.grid)
        for window in reader.blocks():
            context.progress(window[0] / reader.grid.height)
            heights = reader.read(band, window).astype(np.float64) - level
            size = areas[window[0] : window[1]]
            above += float(np.where(heights > 0, heights, 0).sum(axis=1) @ size)
            below -= float(np.where(heights < 0, heights, 0).sum(axis=1) @ size)
            above_area += float(np.count_nonzero(heights > 0, axis=1) @ size)
            below_area += float(np.count_nonzero(heights < 0, axis=1) @ size)
            level_area += float(np.count_nonzero(heights == 0, axis=1) @ size)
    if not above_area + below_area + level_area:
        raise ToolError("The band has no cells with data")
    return Report(
        {
            "Level (m)": level,
            "Volume above the level (m³)": above,
            "Volume below the level (m³)": below,
            "Difference (m³)": above - below,
            "Area above the level (m²)": above_area,
            "Area below the level (m²)": below_area,
            "Area at the level (m²)": level_area,
        }
    )


@tools.tool(
    "cut_and_fill",
    "Cut and fill",
    inputs=[
        Port("before", "raster", help="Heights before, in metres; sets the cells"),
        Port("after", "raster", help="Heights after, in metres"),
    ],
    outputs=[Port("result", "raster")],
    params=[
        Param("band", "integer", 1, minimum=1, help="Band of the heights before"),
        Param("after_band", "integer", 1, minimum=1, help="Band of the heights after"),
    ],
)
def cut_and_fill(
    context: RunContext, before: Raster, after: Raster, band: int, after_band: int
) -> Raster:
    """Compare two surfaces, and calculate how much was removed and added.

    The result is the height after minus the height before: positive where material
    was added (fill), negative where it was removed (cut). The volumes in cubic metres
    are in the log, from the true area of the cells. If the cells differ, the heights
    after are interpolated.
    """
    ws = Workspace.of(context)
    cut = fill = 0.0
    with open_all([before, after], context, "bilinear") as (first, second):
        first.check_band(band)
        second.check_band(after_band)
        areas = cell_areas(first.grid)

        def part(window: Window) -> Cells:
            nonlocal cut, fill
            change = second.read(after_band, window).astype(np.float64)
            change -= first.read(band, window)
            size = areas[window[0] : window[1]]
            cut -= float(np.where(change < 0, change, 0).sum(axis=1) @ size)
            fill += float(np.where(change > 0, change, 0).sum(axis=1) @ size)
            return change

        result = write(
            ws,
            context,
            first.grid,
            Layout("float32", NAN),
            part,
            name=f"{before.name or 'Raster'} cut and fill",
        )
    context.log(f"Cut (removed): {cut:,.1f} m³")
    context.log(f"Fill (added): {fill:,.1f} m³")
    context.log(f"Fill minus cut: {fill - cut:,.1f} m³")
    return result


# --- places of the extremes


@tools.tool(
    "zonal_minimum_and_maximum_points",
    "Zonal minimum and maximum points",
    inputs=[ZONES, RASTER],
    outputs=[Port("result", "vector")],
    params=[
        BAND,
        Param(
            "points",
            "choice",
            "both",
            choices=("both", "minimum", "maximum"),
            help="Which points to create",
        ),
        Param(
            "all_equal",
            "boolean",
            False,
            help="Create a point for every cell with the lowest or highest value;"
            " otherwise only for the first one from the north-west",
        ),
        TOUCHED,
    ],
)
def zonal_minimum_and_maximum_points(
    context: RunContext,
    zones: Vector,
    raster: Raster,
    band: int,
    points: str,
    all_equal: bool,
    all_touched: bool,
) -> Vector:
    """Create points where a raster is lowest and highest in each polygon.

    For example, the summit and the lowest point of each municipality. The points are in
    the middle of the cells. Their fields are the id of the polygon ("zone"), "kind"
    (minimum or maximum) and "value". If no centre of a cell is in a polygon, the cells
    it touches are used. Polygons without data get no points.
    """
    ws = Workspace.of(context)
    small = _Small()
    kinds = ("minimum", "maximum") if points == "both" else (points,)
    with open_raster(raster) as reader:
        reader.check_band(band)

        def rows() -> Iterator[tuple[Any, ...]]:
            created = 0
            shapes = _polygons(ws, zones, reader)
            for shape in _progress(ws, context, zones, shapes):
                best: dict[str, float] = {}
                found: dict[str, list[tuple[int, int]]] = {}
                for window, values, inside in small.parts(
                    reader, band, shape, all_touched
                ):
                    used = np.where(inside, values, np.nan)
                    if np.isnan(used).all():
                        continue
                    for kind in kinds:
                        lowest = kind == "minimum"
                        value = float(np.nanmin(used) if lowest else np.nanmax(used))
                        old = best.get(kind)
                        if old is None or (value < old if lowest else value > old):
                            best[kind], found[kind] = value, []
                        if value == best[kind]:
                            places = np.argwhere(used == value)
                            places = places if all_equal else places[:1]
                            found[kind] += [
                                (window[0] + row, window[2] + column)
                                for row, column in places.tolist()
                            ]
                for kind in kinds:
                    # Blocks do not come row by row.
                    cells = sorted(found.get(kind, []))
                    cells = cells if all_equal else cells[:1]
                    created += len(cells)
                    if created > _MANY_VALUES:
                        raise ToolError(
                            f"There are more than {_MANY_VALUES:,} points; turn off"
                            ' "all_equal"'
                        )
                    for row, column in cells:
                        xs, ys = reader.grid.centres(np.array(row), np.array(column))
                        yield (float(xs), float(ys)), shape.fid, kind, best[kind]

        result = store_shapes(
            ws,
            context,
            reader.grid.crs,
            [("zone", "integer"), ("kind", "text"), ("value", "double precision")],
            rows(),
            name=f"{zones.name or 'Zones'} extremes",
        )
    small.report(context)
    return result
