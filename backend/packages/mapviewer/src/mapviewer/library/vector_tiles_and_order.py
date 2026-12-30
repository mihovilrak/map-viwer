"""Vector selection: one layer for each cell of a grid, and a spatial order."""

from __future__ import annotations

from typing import LiteralString

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Vector
from mapviewer.errors import ToolError
from mapviewer.library._relations import fetch
from mapviewer.library._shapes import LAYER, RESULT
from mapviewer.library.extraction import MAX_LAYERS
from mapviewer.library.vector_grids import area_of, rectangular_grid
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

_MOST_CELLS = 50_000
"""Most cells of a grid, with and without features."""

_MEMBERS: dict[str, LiteralString] = {
    "cut at the border": """
        SELECT s.cell, s.id, ST_Collect(s.geom ORDER BY s.path) AS geom FROM (
          SELECT DISTINCT ON (a.fid, d.path) c.fid AS cell, a.fid AS id, d.path, d.geom
          FROM {layer} AS a CROSS JOIN LATERAL ST_Dump(a.geom) AS d
          JOIN {cells} AS c ON ST_Intersects(c.geom, d.geom)
          WHERE ST_Dimension(d.geom) = 0 ORDER BY a.fid, d.path, c.fid
        ) AS s GROUP BY s.cell, s.id
        UNION ALL
        SELECT c.fid, a.fid, g.geom FROM {layer} AS a
        JOIN {cells} AS c ON ST_Intersects(c.geom, a.geom) CROSS JOIN LATERAL (
          SELECT ST_CollectionExtract(ST_Intersection(a.geom, c.geom),
            ST_Dimension(a.geom) + 1) AS geom OFFSET 0) AS g
        WHERE ST_Dimension(a.geom) > 0 AND NOT ST_IsEmpty(g.geom)""",
    "in every cell they touch": """
        SELECT c.fid AS cell, a.fid AS id, a.geom FROM {layer} AS a
        JOIN {cells} AS c ON ST_Intersects(c.geom, a.geom)""",
    "in the cell of their centre": """
        SELECT DISTINCT ON (a.fid) c.fid AS cell, a.fid AS id, a.geom
        FROM {layer} AS a JOIN {cells} AS c
        ON ST_Intersects(c.geom, ST_Centroid(a.geom)) ORDER BY a.fid, c.fid""",
}
"""Which features, or parts of them, belong to which cell."""


@tools.tool(
    "split_layer_by_grid",
    "Split layer by grid",
    inputs=[LAYER],
    outputs=[Port("result", "vector", many=True)],
    params=[
        Param("width", "number", minimum=0.001, help="Of a cell, in metres"),
        Param("height", "number", minimum=0.001, help="Of a cell, in metres"),
        Param(
            "features",
            "choice",
            "cut at the border",
            choices=tuple(_MEMBERS),
            help="What happens to features that lie in several cells",
        ),
    ],
)
def split_layer_by_grid(
    context: RunContext, layer: Vector, width: float, height: float, features: str
) -> list[Vector]:
    """Create one layer for each cell of a grid over the layer.

    The grid starts in the south-west corner of the layer. The names of the layers end
    with the column and row, counted from 1 in that corner. Cells without features get
    no layer. At most 200 layers are possible.
    """
    ws = Workspace.of(context)
    area = area_of(context, layer, None, None)
    amount = ((area.east - area.west) / width) * ((area.north - area.south) / height)
    if amount > _MOST_CELLS:
        raise ToolError(
            f"The grid would have about {amount:,.0f} cells, more than {_MOST_CELLS:,}."
            " Choose larger cells"
        )
    cells = rectangular_grid.function(
        context, layer, width, height, None, None, False, False
    )
    parts = ws.create_vector(
        sql.SQL(_MEMBERS[features]).format(
            layer=ws.relation(layer), cells=ws.relation(cells)
        ),
        srid=layer.srid,
    )
    found = fetch(
        ws,
        sql.SQL(
            'SELECT c.fid, c."column", c."row" FROM {} AS c WHERE c.fid IN'
            " (SELECT p.cell FROM {} AS p) ORDER BY c.fid LIMIT {}"
        ).format(ws.relation(cells), ws.relation(parts), sql.Literal(MAX_LAYERS + 1)),
    )
    if len(found) > MAX_LAYERS:
        raise ToolError(
            f"More than {MAX_LAYERS} cells have features; that would be too many"
            " layers. Choose larger cells"
        )
    attributes, _ = ws.attributes(layer, "a")
    results = []
    for i, (cell, column, row) in enumerate(found, 1):
        results.append(
            ws.create_vector(
                sql.SQL(
                    "SELECT a.fid, p.geom {} FROM {} AS a JOIN {} AS p ON p.id = a.fid"
                    " WHERE p.cell = {} ORDER BY a.fid"
                ).format(
                    attributes,
                    ws.relation(layer),
                    ws.relation(parts),
                    sql.Literal(cell),
                ),
                srid=layer.srid,
                name=f"{layer.name} {column}-{row}",
            )
        )
        context.progress(i / len(found))
    return results


def hilbert_numbers(x: np.ndarray, y: np.ndarray, bits: int = 16) -> np.ndarray:
    """Return the place of cells along a Hilbert curve.

    Args:
        x: Columns from 0, less than two to the power of ``bits``.
        y: Rows from 0.
        bits: Rounds of the curve; every one divides each cell in four.
    """
    x, y = x.astype(np.int64), y.astype(np.int64)
    result = np.zeros(len(x), np.int64)
    side = 1 << (bits - 1)
    while side:
        right, upper = (x & side) > 0, (y & side) > 0
        result += side * side * ((3 * right) ^ upper)
        # Turn the quarter so that the curve goes on where it is left.
        mirrored = right & ~upper
        x, y = (
            np.where(mirrored, side - 1 - (x & (side - 1)), x & (side - 1)),
            np.where(mirrored, side - 1 - (y & (side - 1)), y & (side - 1)),
        )
        x, y = np.where(upper, x, y), np.where(upper, y, x)
        side >>= 1
    return result


@tools.tool(
    "sort_features_along_hilbert_curve",
    "Sort features along Hilbert curve",
    inputs=[LAYER],
    outputs=[RESULT],
)
def sort_features_along_hilbert_curve(context: RunContext, layer: Vector) -> Vector:
    """Store features so that neighbours on the map are also neighbours in the table.

    Large layers are drawn and searched faster, because features that are needed
    together are read together. The order is that of the centres of the bounding boxes
    along a Hilbert curve, a line that visits every place of a square. The features get
    new ids from 1; those without a geometry are left out.
    """
    ws = Workspace.of(context)
    rows = fetch(
        ws,
        sql.SQL(
            "SELECT t.fid, (ST_XMin(t.geom) + ST_XMax(t.geom)) / 2,"
            " (ST_YMin(t.geom) + ST_YMax(t.geom)) / 2 FROM {} AS t"
            " WHERE NOT ST_IsEmpty(t.geom) ORDER BY t.fid"
        ).format(ws.relation(layer)),
    )
    table = np.array(rows, dtype=float).reshape(-1, 3)
    order = np.arange(len(table))
    if len(table):
        places = table[:, 1:]
        size = max(float(np.ptp(places, axis=0).max()), 1e-300)
        cells = np.minimum((places - places.min(axis=0)) / size * 65536, 65535)
        order = np.argsort(hilbert_numbers(*cells.astype(np.int64).T), kind="stable")
    attributes, _ = ws.attributes(layer, "t")
    return ws.create_vector(
        sql.SQL(
            "SELECT s.n AS fid, t.geom {} FROM {} AS t"
            " JOIN unnest(%(ids)s::bigint[]) WITH ORDINALITY AS s(id, n)"
            " ON s.id = t.fid ORDER BY s.n"
        ).format(attributes, ws.relation(layer)),
        {"ids": [rows[i][0] for i in order.tolist()]},
        srid=layer.srid,
        name=f"{layer.name} sorted",
        context=context,
    )
