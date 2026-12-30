"""Vector geometry: M values, filters by height or measure, and plain types."""

from __future__ import annotations

from typing import LiteralString

import numpy as np
import rasterio
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library._shapes import LAYER, RESULT, Kind, measure, reshape, total
from mapviewer.library._vertices import (
    Change,
    Paths,
    change_parts,
    read_parts,
    reshape_vertices,
    store_shapes,
    stream,
)
from mapviewer.library.vector_types import transformer_to, values_at
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

WITH_M = Port("layer", "vector", help="Layer with measures (M values)")
WITH_Z = Port("layer", "vector", help="Layer with heights (Z values)")

# ST_Force3DM would remove the heights.
_WITH_MEASURE: LiteralString = (
    "CASE WHEN ST_HasZ({g}) THEN ST_Force4D({g}, 0, {m}) ELSE ST_Force3DM({g}, {m}) END"
)


def require_values(context: RunContext, layer: Vector, which: str) -> None:
    """Stop if a layer has no heights ("Z") or no measures ("M").

    Raises:
        ToolError: If they are missing in all features.
    """
    ws = Workspace.of(context)
    test: LiteralString = "ST_HasZ({g})::integer"
    if which == "M":
        test = "ST_HasM({g})::integer"
    if not total(ws, layer, layer.srid, test):
        raise ToolError(f"The layer has no {which} values")


@tools.tool(
    "homogenize_collections",
    "Homogenize collections",
    inputs=[LAYER],
    outputs=[RESULT],
)
def homogenize_collections(context: RunContext, layer: Vector) -> Vector:
    """Turn collections into the simplest type that can hold their parts.

    A collection of polygons only becomes a polygon with several parts, one with a
    single point becomes a point. Collections with different types stay as they are;
    use "Extract geometry type" for them. If all features have the same type then, the
    result is an ordinary point, line or polygon layer.
    """
    return reshape(context, layer, "homogenized", "ST_CollectionHomogenize({g})")


@tools.tool(
    "normalize_geometries",
    "Normalize geometries",
    inputs=[LAYER],
    outputs=[RESULT],
)
def normalize_geometries(context: RunContext, layer: Vector) -> Vector:
    """Put the vertices, rings and parts of each feature in a standard order.

    Equal shapes are then stored in the same way, so that they can be compared as
    text. The shapes do not change, but lines can get another direction.
    """
    return reshape(context, layer, "normalized", "ST_Normalize({g})")


# --- measures


@tools.tool(
    "add_m_dimension",
    "Add M dimension",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[Param("m", "number", 0.0, help="Measure for vertices that have none")],
)
def add_m_dimension(context: RunContext, layer: Vector, m: float) -> Vector:
    """Give all vertices the same measure. Measures that are there already stay.

    Heights stay too. "Add measures" gives lines a measure that rises along them.
    """
    return reshape(context, layer, "measured", _WITH_MEASURE, m=m)


@tools.tool(
    "set_m_from_raster",
    "Set M from raster",
    inputs=[
        LAYER,
        Port("raster", "raster", help="Raster to read; can be in another system"),
    ],
    outputs=[RESULT],
    params=[
        Param("band", "integer", 1, minimum=1, help="Number of the raster band"),
        Param(
            "missing",
            "number",
            0.0,
            help="Measure for vertices outside the raster or where it has no data",
        ),
        Param(
            "factor",
            "number",
            1.0,
            minimum=-1e6,
            maximum=1e6,
            help="Raster values are multiplied by it",
        ),
    ],
)
def set_m_from_raster(
    context: RunContext,
    layer: Vector,
    raster: Raster,
    band: int,
    missing: float,
    factor: float,
) -> Vector:
    """Store the value of the raster cell under every vertex as its measure.

    This keeps a value such as a temperature or a noise level together with the
    heights, which stay as they are. The raster is only read at the vertices; use
    "Densify by interval" first for lines with long segments. Measures that are there
    already are replaced.
    """
    ws = Workspace.of(context)
    prepared = reshape(context, layer, "measured", _WITH_MEASURE, m=0.0)
    without = 0
    with rasterio.open(raster.path) as dataset:
        if band > dataset.count:
            raise ToolError(f"The raster has only {dataset.count} bands")
        to_raster = transformer_to(dataset, layer.srid)

        def measured():
            nonlocal without
            for rows in stream(context, prepared, layer.srid):
                paths = [p for _, s in rows for _, part in read_parts(s) for p in part]
                xy = np.concatenate([path[:, :2] for path in paths])
                m = values_at(dataset, band, to_raster, xy) * factor
                empty = ~np.isfinite(m)
                without += int(empty.sum())
                m[empty] = missing
                yield _with_measures(rows, m)

        shapes = store_shapes(context, measured())
    if without:
        context.log(f"{without} vertices have no raster value", "warning")
    attributes, _ = ws.attributes(prepared, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, ST_SetSRID(s.shape, {}) AS geom {} FROM {} AS a"
            " JOIN {} AS s ON s.id = a.fid"
        ).format(sql.Literal(layer.srid), attributes, ws.relation(prepared), shapes),
        srid=layer.srid,
        name=prepared.name,
        context=context,
    )


def _with_measures(
    rows: list[tuple[int, bytes]], m: np.ndarray
) -> list[tuple[int, bytes, tuple[float | None, ...]]]:
    """Return geometries with other measures, given in the order of the vertices."""
    used = 0

    def change(_kind: Kind, paths: Paths) -> Paths:
        nonlocal used
        result = []
        for path in paths:
            new = path.copy()
            new[:, -1] = m[used : used + len(path)]
            used += len(path)
            result.append(new)
        return result

    changed = ((fid, change_parts(shape, change)) for fid, shape in rows)
    return [(fid, shape, ()) for fid, shape in changed if shape is not None]


@tools.tool("extract_m_values", "Extract M values", inputs=[WITH_M], outputs=[RESULT])
def extract_m_values(context: RunContext, layer: Vector) -> Vector:
    """Write the measures of each feature to fields.

    New fields: ``m_minimum``, ``m_maximum`` and ``m_mean``, the mean of all vertices.
    """
    require_values(context, layer, "M")
    return measure(
        context,
        layer,
        "measures",
        {"m_minimum": "m.low", "m_maximum": "m.high", "m_mean": "m.mean"},
        joins="CROSS JOIN LATERAL (SELECT min(ST_M(v.geom)) AS low,"
        " max(ST_M(v.geom)) AS high, avg(ST_M(v.geom)) AS mean"
        " FROM ST_DumpPoints({g}) AS v) AS m",
    )


# --- vertices in a range


def _range(what: str) -> list[Param]:
    return [
        Param(
            "lowest",
            "number",
            None,
            help=f"Smallest {what} to keep; no limit if empty",
        ),
        Param(
            "highest",
            "number",
            None,
            help=f"Largest {what} to keep; no limit if empty",
        ),
    ]


def _keep_vertices(column: int, lowest: float | None, highest: float | None) -> Change:
    """Return a change that removes the vertices outside of a range.

    Args:
        column: Place of the value in the rows of a path.
        lowest: Smallest value to keep.
        highest: Largest value to keep.

    Raises:
        ToolError: If no value can be in the range.
    """
    if lowest is None and highest is None:
        raise ToolError("Enter the lowest or the highest value to keep")
    low = -np.inf if lowest is None else lowest
    high = np.inf if highest is None else highest
    if low > high:
        raise ToolError("The highest value must not be less than the lowest")

    def change(kind: Kind, paths: Paths) -> Paths | None:
        kept = []
        for number, path in enumerate(paths):
            inside = (path[:, column] >= low) & (path[:, column] <= high)
            new = path[inside]
            if kind == "polygon":
                new = path[:-1][inside[:-1]]
                if len(new) >= 3:
                    kept.append(np.concatenate([new, new[:1]]))
                elif number == 0:
                    return None
            elif len(new) >= (2 if kind == "line" else 1):
                kept.append(new)
        return kept or None

    return change


@tools.tool(
    "filter_vertices_by_m",
    "Filter vertices by M",
    inputs=[WITH_M],
    outputs=[RESULT],
    params=_range("measure"),
)
def filter_vertices_by_m(
    context: RunContext, layer: Vector, lowest: float | None, highest: float | None
) -> Vector:
    """Remove the vertices whose measure is outside of a range.

    The vertices that are left are connected, so a line does not get a gap: use
    "Segments by measure range" to cut out a part of it. Lines with fewer than two and
    polygons with fewer than three vertices left are removed, and polygons can become
    invalid.
    """
    require_values(context, layer, "M")
    change = _keep_vertices(-1, lowest, highest)
    return reshape_vertices(context, layer, "filtered", change)


@tools.tool(
    "filter_vertices_by_z",
    "Filter vertices by Z",
    inputs=[WITH_Z],
    outputs=[RESULT],
    params=_range("height"),
)
def filter_vertices_by_z(
    context: RunContext, layer: Vector, lowest: float | None, highest: float | None
) -> Vector:
    """Remove the vertices whose height is outside of a range, such as wrong heights.

    The vertices that are left are connected, so a line does not get a gap: use
    "Segments by elevation range" to cut out a part of it. Lines with fewer than two
    and polygons with fewer than three vertices left are removed, and polygons can
    become invalid.
    """
    require_values(context, layer, "Z")
    change = _keep_vertices(2, lowest, highest)
    return reshape_vertices(context, layer, "filtered", change)


_SWAPS: dict[str, LiteralString] = {
    "X and Z": "xz",
    "Y and Z": "yz",
    "X and M": "xm",
    "Y and M": "ym",
    "Z and M": "zm",
}


@tools.tool(
    "swap_ordinates",
    "Swap ordinates",
    inputs=[Port("layer", "vector", help="Layer with heights or measures")],
    outputs=[RESULT],
    params=[
        Param(
            "swap",
            "choice",
            "Z and M",
            choices=tuple(_SWAPS),
            help="The two values of each vertex to exchange",
        )
    ],
)
def swap_ordinates(context: RunContext, layer: Vector, swap: str) -> Vector:
    """Exchange two of the values X, Y, Z and M of every vertex.

    This repairs layers whose columns were read in the wrong order, for example
    measures that were stored as heights. Use "Swap X and Y" for the other two. The
    layer needs both values.
    """
    for which in ("Z", "M"):
        if which in swap:
            require_values(context, layer, which)
    return reshape(
        context,
        layer,
        "swapped",
        "ST_SwapOrdinates({g}, {pair})",
        pair=sql.Literal(_SWAPS[swap]),
    )
