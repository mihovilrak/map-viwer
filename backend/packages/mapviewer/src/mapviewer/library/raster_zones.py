"""Raster analysis: zones that are the classes of another raster."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    RESAMPLING,
    Field,
    Layout,
    Reader,
    cell_areas,
    named,
    open_all,
    store_table,
    write,
)
from mapviewer.library._raster_math import ZONE_STATISTICS, Cells, Window, split_list
from mapviewer.library._stacks import RESULT, block_size, warn_of_classes
from mapviewer.library.raster_statistics import count_values
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

ZONES = Port(
    "zones",
    "raster",
    help="Raster whose classes are the zones; cells of equal value belong together,"
    " also if they do not touch. Sets the cells",
)
ZONE_BAND = Param(
    "zone_band", "integer", 1, minimum=1, help="Band of the raster with the zones"
)
_SORTED = ("median", "majority", "minority", "variety")
_SORTED_CELLS = 25_000_000
"""Most cells for statistics that need all values of a zone at once."""


@dataclasses.dataclass(slots=True)
class ZoneTotals:
    """Statistics of zones whose cells arrive in blocks.

    Attributes:
        zones: The classes, sorted.
        cells: Cells with data in each zone.
        area: Their true area in square metres.
        low: Lowest value of each zone; infinite without data.
        high: Highest value.
    """

    zones: Cells
    cells: Cells
    area: Cells
    low: Cells
    high: Cells
    _mean: Cells
    _squares: Cells

    @classmethod
    def of(cls, zones: Cells) -> ZoneTotals:
        """Start without cells."""
        count = len(zones)
        return cls(
            zones,
            np.zeros(count),
            np.zeros(count),
            np.full(count, np.inf),
            np.full(count, -np.inf),
            np.zeros(count),
            np.zeros(count),
        )

    def add(self, place: Cells, values: Cells, area: Cells) -> None:
        """Add cells.

        Args:
            place: Position of the zone of each cell in :attr:`zones`.
            values: Their values, without NaN.
            area: Their areas.
        """
        count = len(self.zones)
        cells = np.bincount(place, minlength=count)
        used = np.maximum(cells, 1)
        # Differences to the mean so far keep more digits.
        moved = values - self._mean[place]
        change = np.bincount(place, moved, count) / used
        rest = np.bincount(place, (moved - change[place]) ** 2, count)
        total = np.maximum(self.cells + cells, 1)
        self._squares += rest + change**2 * self.cells * cells / total
        self._mean += change * cells / total
        self.cells += cells
        self.area += np.bincount(place, area, count)
        np.minimum.at(self.low, place, values)
        np.maximum.at(self.high, place, values)

    def get(self, statistic: str) -> Cells:
        """Return a statistic of each zone; NaN for zones without data."""
        match statistic:
            case "count":
                return self.cells
            case "sum":
                found = self._mean * self.cells
            case "mean":
                found = self._mean
            case "minimum":
                found = self.low
            case "maximum":
                found = self.high
            case "range":
                with np.errstate(invalid="ignore"):
                    found = self.high - self.low
            case "variance" | "standard_deviation":
                found = self._squares / np.maximum(self.cells, 1)
                found = found if statistic == "variance" else np.sqrt(found)
            case _:
                raise ToolError(f"Unknown statistic {statistic}")
        return np.where(self.cells > 0, found, np.nan)


def sorted_statistics(place: Cells, values: Cells, count: int) -> dict[str, Cells]:
    """Return median, majority, minority and variety of zones.

    Args:
        place: Position of the zone of each cell, from 0.
        values: Values of the cells, without NaN.
        count: Number of zones.
    """
    order = np.lexsort((values, place))
    place, values = place[order], values[order]
    cells = np.bincount(place, minlength=count)
    first = np.cumsum(cells) - cells
    used = cells > 0
    result = {name: np.full(count, np.nan) for name in _SORTED}
    low = values[first[used] + (cells[used] - 1) // 2]
    high = values[first[used] + cells[used] // 2]
    result["median"][used] = low + (high - low) / 2
    # Runs of the same value in the same zone, in ascending order.
    new = np.ones(len(values), bool)
    new[1:] = (values[1:] != values[:-1]) | (place[1:] != place[:-1])
    starts = np.flatnonzero(new)
    length = np.diff(np.append(starts, len(values)))
    zone, value = place[starts], values[starts]
    result["variety"] = np.bincount(zone, minlength=count).astype(np.float64)
    for name, sign in (("majority", -1), ("minority", 1)):
        by_length = np.lexsort((value, sign * length, zone))
        found, at = np.unique(zone[by_length], return_index=True)
        result[name][found] = value[by_length][at]
    return result


def _pairs(
    zones: Reader, zone_band: int, raster: Reader, band: int, known: Cells, size: int
) -> Iterator[tuple[Window, Cells, Cells, Cells, Cells]]:
    """Read cells that have a zone and a value, block by block.

    Yields:
        The window, rows and columns in it, positions of the zones and the values.
    """
    for window in zones.blocks(size):
        zone = zones.read(zone_band, window).astype(np.float64) + 0.0
        values = raster.read(band, window).astype(np.float64)
        rows, columns = np.nonzero(~np.isnan(zone) & ~np.isnan(values))
        place = np.searchsorted(known, zone[rows, columns])
        yield window, rows, columns, place, values[rows, columns]


@tools.tool(
    "zonal_statistics_by_raster_zones",
    "Zonal statistics by raster zones",
    inputs=[ZONES, Port("raster", "raster", help="Raster with the values")],
    outputs=[Port("result", "table")],
    params=[
        Param(
            "statistics",
            "text",
            "count, mean, minimum, maximum",
            help="Names separated by commas: " + ", ".join(ZONE_STATISTICS),
        ),
        ZONE_BAND,
        BAND,
        RESAMPLING,
    ],
)
def zonal_statistics_by_raster_zones(
    context: RunContext,
    zones: Raster,
    raster: Raster,
    statistics: str,
    zone_band: int,
    band: int,
    resampling: str,
) -> Table:
    """List statistics of a raster for each class of another one.

    There is a row for each class, with the class in the field "zone" and the true area
    of the cells with data in square metres. For example, the mean height of each kind
    of land cover. Zones without data have the count 0 and empty fields.

    The standard deviation and variance are those of all cells, not of a sample. If
    several values are equally common, the lowest is the majority or minority. Median,
    majority, minority and variety work with up to 25 million cells.
    """
    ws = Workspace.of(context)
    chosen = [name.lower().replace(" ", "_") for name in split_list(statistics)]
    if unknown := [name for name in chosen if name not in ZONE_STATISTICS]:
        raise ToolError(
            f"Unknown statistic {unknown[0]}; choose from {', '.join(ZONE_STATISTICS)}"
        )
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        raise ToolError("Enter at least one statistic")
    sorting = any(name in _SORTED for name in chosen)
    with open_all([zones, raster], context, resampling) as (first, second):
        first.check_band(zone_band)
        second.check_band(band)
        if sorting:
            first.grid.limit(
                _SORTED_CELLS,
                "Leave out median, majority, minority and variety, or clip the raster",
            )
        known = count_values(context, first, zone_band)[0].astype(np.float64) + 0.0
        totals = ZoneTotals.of(known)
        areas = cell_areas(first.grid)
        kept: list[tuple[Cells, Cells]] = []
        for window, rows, _, place, values in _pairs(
            first, zone_band, second, band, known, block_size(6)
        ):
            context.progress(0.9 * window[0] / first.grid.height)
            totals.add(place, values, areas[window[0] + rows])
            if sorting:
                kept.append((place.astype(np.int32), values))
    if not totals.cells.any():
        raise ToolError("The rasters have no cells in common that both have data")
    found = {name: totals.get(name) for name in chosen if name not in _SORTED}
    if sorting:
        found |= sorted_statistics(
            np.concatenate([place for place, _ in kept]),
            np.concatenate([values for _, values in kept]),
            len(known),
        )
    fields: list[Field] = [("zone", "double precision")]
    columns: list[Sequence[Any]] = [known.tolist()]
    for name in chosen:
        whole = name in ("count", "variety")
        fields.append((name, "bigint" if whole else "double precision"))
        columns.append(
            [
                None if math.isnan(value) else int(value) if whole else value
                for value in found[name].tolist()
            ]
        )
    fields.append(("area", "double precision"))
    columns.append(totals.area.tolist())
    return store_table(
        ws,
        fields,
        zip(*columns, strict=True),
        name=f"{raster.name or 'Raster'} by {zones.name or 'zones'}",
    )


@tools.tool(
    "zonal_fill",
    "Zonal fill",
    inputs=[ZONES, Port("raster", "raster", help="Raster with the values")],
    outputs=[RESULT],
    params=[
        Param(
            "statistic",
            "choice",
            "lowest",
            choices=("lowest", "highest", "mean"),
            help="Which value of the cells on the border is used",
        ),
        ZONE_BAND,
        BAND,
        RESAMPLING,
    ],
)
def zonal_fill(
    context: RunContext,
    zones: Raster,
    raster: Raster,
    statistic: str,
    zone_band: int,
    band: int,
    resampling: str,
) -> Raster:
    """Fill each zone with the lowest value on its border.

    For example, fill the basins of a height raster up to where they would overflow. The
    border of a zone are its cells with a neighbour, also at a corner, that belongs to
    another zone, has no zone or is outside of the raster. Zones without data on their
    border, and cells without a zone, are empty.
    """
    with open_all([zones, raster], context, resampling) as (first, second):
        first.check_band(zone_band)
        second.check_band(band)
        warn_of_classes(second, context)
        known = count_values(context, first, zone_band)[0].astype(np.float64) + 0.0
        totals = ZoneTotals.of(known)
        size = block_size(6)
        for window, rows, columns, place, values in _pairs(
            first, zone_band, second, band, known, size
        ):
            context.progress(0.5 * window[0] / first.grid.height)
            around = first.read(zone_band, window, pad=1)
            inner = around[1:-1, 1:-1]
            border = np.zeros(inner.shape, bool)
            for down in range(3):
                for right in range(3):
                    height, width = inner.shape
                    border |= around[down : down + height, right : right + width] != (
                        inner
                    )
            used = border[rows, columns]
            totals.add(place[used], values[used], np.ones(np.count_nonzero(used)))
        name = {"lowest": "minimum", "highest": "maximum", "mean": "mean"}[statistic]
        levels = totals.get(name)
        if np.isnan(levels).all():
            raise ToolError("The rasters have no cells in common that both have data")

        def part(window: Window) -> Cells:
            zone = first.read(zone_band, window).astype(np.float64)
            place = np.searchsorted(known, zone).clip(0, len(known) - 1)
            return np.where(np.isnan(zone), np.nan, levels[place])

        return write(
            Workspace.of(context),
            context,
            first.grid,
            Layout(str(second.float_type)),
            part,
            name=named(raster, "filled by zone"),
            size=size,
            start=0.5,
        )
