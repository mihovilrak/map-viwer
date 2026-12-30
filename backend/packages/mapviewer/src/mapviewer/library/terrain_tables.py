"""Terrain: tables of heights along lines, and of areas by height."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import MAX_NEW_ROWS, TABLE
from mapviewer.library._raster import (
    BAND,
    Field,
    Reader,
    Shape,
    cell_areas,
    named,
    open_raster,
    read_tracks,
    store_table,
)
from mapviewer.library._raster_math import Cells, contour_levels, parse_numbers
from mapviewer.library.raster_conversion import cell_metres
from mapviewer.library.raster_statistics import TOUCHED, _polygons, _progress, _Small
from mapviewer.library.terrain import HEIGHTS
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

Parts = Callable[[], Iterator[tuple[Cells, Cells]]]
"""Returns the values of a zone in parts, and the area of each cell."""


def _whole(reader: Reader, context: RunContext, band: int) -> Parts:
    areas = cell_areas(reader.grid)

    def parts() -> Iterator[tuple[Cells, Cells]]:
        for window in reader.blocks():
            context.check_cancelled()
            values = reader.read(band, window)
            rows, columns = np.nonzero(~np.isnan(values))
            yield values[rows, columns], areas[window[0] + rows]

    return parts


def _zone(
    reader: Reader, band: int, shape: Shape, small: _Small, all_touched: bool
) -> Parts:
    areas = cell_areas(reader.grid)
    counter = small

    def parts() -> Iterator[tuple[Cells, Cells]]:
        nonlocal counter
        # A polygon can be read twice, but is counted once.
        this, counter = counter, _Small()
        for window, values, inside in this.parts(reader, band, shape, all_touched):
            rows, columns = np.nonzero(inside & ~np.isnan(values))
            yield values[rows, columns], areas[window[0] + rows]

    return parts


# --- height and area


@tools.tool(
    "hypsometric_curve",
    "Hypsometric curve",
    inputs=[
        HEIGHTS,
        Port(
            "zones",
            "vector",
            optional=True,
            help="Polygons, such as catchments, that get a curve each; the whole"
            " raster if empty",
        ),
    ],
    outputs=[TABLE],
    params=[
        BAND,
        Param(
            "steps",
            "integer",
            20,
            minimum=1,
            maximum=1000,
            help="Number of equal parts between the lowest and the highest point",
        ),
        TOUCHED,
    ],
)
def hypsometric_curve(
    context: RunContext,
    heights: Raster,
    zones: Vector | None,
    band: int,
    steps: int,
    all_touched: bool,
) -> Table:
    """List how much of an area lies above each height.

    The table has a row for each height, from the lowest to the highest point:

    - ``height``, and ``relative_height`` from 0 to 1
    - ``area_above``: true area of the cells at this height or higher, in square metres
    - ``relative_area``: its share of the whole area, from 0 to 1
    - ``zone``: id of the polygon, if there are some

    The log has the hypsometric integral, (mean - lowest) / (highest - lowest): high
    values belong to young landscapes that are cut deeply, low ones to landscapes that
    are worn down. Use a chart of ``relative_height`` by ``relative_area`` to compare
    catchments of different sizes. Areas where all heights are the same are left out.
    """
    ws = Workspace.of(context)
    small = _Small()
    rows: list[tuple[Any, ...]] = []
    with open_raster(heights) as reader:
        reader.check_band(band)

        def add(zone: int | None, parts: Parts) -> None:
            curve = _curve(parts, steps)
            place = "The raster" if zone is None else f"Polygon {zone}"
            if curve is None:
                context.log(f"{place} has less than two different heights", "warning")
                return
            values, integral = curve
            context.log(f"{place}: hypsometric integral {integral:.3f}")
            rows.extend(row if zone is None else (zone, *row) for row in values)
            if len(rows) > MAX_NEW_ROWS:
                raise ToolError("The table would be too long; use fewer steps")

        if zones is None:
            add(None, _whole(reader, context, band))
        else:
            for shape in _progress(ws, context, zones, _polygons(ws, zones, reader)):
                add(shape.fid, _zone(reader, band, shape, small, all_touched))
    small.report(context)
    if not rows:
        raise ToolError("There are no two different heights")
    fields: list[Field] = [
        ("height", "double precision"),
        ("relative_height", "double precision"),
        ("area_above", "double precision"),
        ("relative_area", "double precision"),
    ]
    if zones is not None:
        fields.insert(0, ("zone", "integer"))
    return store_table(ws, fields, rows, name=named(heights, "hypsometric curve"))


def _curve(parts: Parts, steps: int) -> tuple[list[tuple[Any, ...]], float] | None:
    """Return the rows of a curve and its integral; ``None`` if all is level."""
    low, high, total, weighted = math.inf, -math.inf, 0.0, 0.0
    for values, _ in parts():
        if values.size:
            low = min(low, float(values.min()))
            high = max(high, float(values.max()))
    if not low < high:
        return None
    levels = low + (high - low) * np.arange(steps + 1) / steps
    levels[-1] = high
    found = np.zeros(steps + 2)
    for values, areas in parts():
        # Cells at least as high as the first k levels.
        reached = np.searchsorted(levels, values, side="right")
        found += np.bincount(reached, weights=areas, minlength=steps + 2)
        total += float(areas.sum())
        weighted += float((values.astype(np.float64) - low) @ areas)
    above = np.cumsum(found[::-1])[::-1][1:]
    share = np.minimum(above / total, 1)
    rows = list(
        zip(
            levels.tolist(),
            (np.arange(steps + 1) / steps).tolist(),
            above.tolist(),
            share.tolist(),
            strict=True,
        )
    )
    return rows, weighted / total / (high - low)


@tools.tool(
    "elevation_zones_per_polygon",
    "Elevation zones per polygon",
    inputs=[
        Port("zones", "vector", help="Polygons, such as parcels or catchments"),
        HEIGHTS,
    ],
    outputs=[TABLE],
    params=[
        BAND,
        Param(
            "interval",
            "number",
            100,
            minimum=1e-9,
            maximum=1e12,
            help="Height of each class, in the unit of the heights. Classes start at"
            " multiples of it",
        ),
        Param(
            "limits",
            "text",
            "",
            help="Own limits between the classes instead of the interval, such as"
            " 200; 500; 1000. The first class is below the first limit, the last one"
            " above the last",
        ),
        TOUCHED,
    ],
)
def elevation_zones_per_polygon(
    context: RunContext,
    zones: Vector,
    heights: Raster,
    band: int,
    interval: float,
    limits: str,
    all_touched: bool,
) -> Table:
    """List how much of each polygon lies in each class of heights.

    The table has a row for each polygon and class that it has cells in, with the id of
    the polygon in ``zone``, the limits of the class in ``lower`` and ``upper``, the
    true ``area`` in square metres and the ``percent`` of the cells with data. A cell
    that is exactly at a limit belongs to the class above. With own limits, the first
    class has no lower limit and the last no upper one.

    If no centre of a cell is in a polygon, the cells it touches are used. At most
    1,000 classes. Use "Zonal histogram" for a raster that has classes already.
    """
    ws = Workspace.of(context)
    own = sorted(set(parse_numbers(limits, "limit")))
    if limits.strip() and not own:
        raise ToolError("Enter at least one limit, for example 200; 500")
    small = _Small()
    rows: list[tuple[Any, ...]] = []
    with open_raster(heights) as reader:
        reader.check_band(band)
        totals = reader.totals(band, context)
        if not totals.count:
            raise ToolError("The height model has no cells with data")
        if own:
            levels = [-math.inf, *own, math.inf]
        elif (totals.maximum - totals.minimum) / interval > _MOST_CLASSES:
            raise ToolError(
                f"The heights go from {totals.minimum:g} to {totals.maximum:g}: the"
                f" interval would give more than {_MOST_CLASSES:,} classes"
            )
        else:
            levels = contour_levels(totals.minimum, totals.maximum, interval, 0)
        edges = np.array(levels[1:-1])
        for shape in _progress(ws, context, zones, _polygons(ws, zones, reader)):
            areas = np.zeros(len(edges) + 1)
            for values, sizes in _zone(reader, band, shape, small, all_touched)():
                place = np.searchsorted(edges, values, side="right")
                areas += np.bincount(place, weights=sizes, minlength=len(areas))
            whole = areas.sum()
            for place in np.flatnonzero(areas).tolist():
                lower, upper = levels[place], levels[place + 1]
                rows.append(
                    (
                        shape.fid,
                        lower if math.isfinite(lower) else None,
                        upper if math.isfinite(upper) else None,
                        float(areas[place]),
                        float(100 * areas[place] / whole),
                    )
                )
            if len(rows) > MAX_NEW_ROWS:
                raise ToolError("The table would be too long; use a larger interval")
    small.report(context)
    if not rows:
        raise ToolError("There are no cells with data in the polygons")
    return store_table(
        ws,
        [
            ("zone", "integer"),
            ("lower", "double precision"),
            ("upper", "double precision"),
            ("area", "double precision"),
            ("percent", "double precision"),
        ],
        rows,
        name=f"{zones.name or 'Polygons'} elevation zones",
    )


_MOST_CLASSES = 1000


# --- along lines


@tools.tool(
    "cross_sections",
    "Cross sections",
    inputs=[
        Port("lines", "vector", help='Lines, for example the result of "Transects"'),
        HEIGHTS,
    ],
    outputs=[TABLE],
    params=[
        BAND,
        Param(
            "step",
            "number",
            None,
            minimum=0.001,
            maximum=1e9,
            help="Metres between two points; empty for the cell size",
        ),
        Param(
            "distance_from",
            "choice",
            "start",
            choices=("start", "middle"),
            help="Where the distance is 0. From the middle, it is negative towards the"
            " start of the line, which suits sections across a river or road",
        ),
    ],
)
def cross_sections(
    context: RunContext,
    lines: Vector,
    heights: Raster,
    band: int,
    step: float | None,
    distance_from: str,
) -> Table:
    """List the heights along many lines, as rows of a table.

    Every point has a row with the id of its ``line``, its ``number`` from 1, the true
    ``distance`` along the line in metres, its position ``x`` and ``y`` in the
    coordinate system of the lines, and its ``height``. Heights are interpolated
    between cells and empty where the raster has no data. The corners of the lines are
    always included, so points can be closer together than the step.

    "Elevation profile" shows a chart for a few lines instead. At most 1 million rows.
    """
    ws = Workspace.of(context)
    with open_raster(heights) as reader:
        reader.check_band(band)
        tracks = read_tracks(
            ws, context, lines, step or cell_metres(reader), limit=MAX_NEW_ROWS
        )
        if sum(len(track.xs) for track in tracks) > MAX_NEW_ROWS:
            raise ToolError(
                f"The table would have more than {MAX_NEW_ROWS:,} rows; choose a larger"
                " step"
            )
        known = 0

        def rows() -> Iterator[Sequence[Any]]:
            nonlocal known
            for number, track in enumerate(tracks):
                context.progress(0.9 * number / len(tracks))
                found = reader.at(band, *track.in_crs(reader.grid.crs), smooth=True)
                known += int(np.count_nonzero(~np.isnan(found)))
                zero = track.distance[-1] / 2 if distance_from == "middle" else 0.0
                for place, (away, x, y, height) in enumerate(
                    zip(
                        (track.distance - zero).tolist(),
                        track.xs.tolist(),
                        track.ys.tolist(),
                        found.tolist(),
                        strict=True,
                    ),
                    1,
                ):
                    yield track.fid, place, away, x, y, _known(height)

        result = store_table(
            ws,
            [
                ("line", "integer"),
                ("number", "integer"),
                ("distance", "double precision"),
                ("x", "double precision"),
                ("y", "double precision"),
                ("height", "double precision"),
            ],
            rows(),
            name=f"{lines.name or 'Lines'} cross sections",
        )
    if not known:
        raise ToolError("No line has heights")
    return result


def _known(value: float) -> float | None:
    return None if math.isnan(value) else value
