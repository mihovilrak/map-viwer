"""Networks for the tests, and a slow but simple way to calculate their costs."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

from mapviewer import Vector
from mapviewer.postgis import Workspace
from psycopg import sql

SQUARES = (
    # 0 --1-- 100 --2-- 200, and up from both to y = 100; 5 lies apart.
    "LINESTRING(0 0, 100 0)",
    "LINESTRING(100 0, 200 0)",
    "LINESTRING(200 0, 200 100, 100 100)",
    "LINESTRING(100 0, 100 100)",
    "LINESTRING(1000 0, 1100 0)",
)


def make_lines(
    ws: Workspace, *rows: str | Sequence[Any], srid: int = 3765, name: str = "roads"
) -> Vector:
    """Create a layer from WKT and values: ``make_lines(ws, (wkt, 50, "yes"), ...)``.

    The fields are ``name``, and ``speed`` and ``one way`` with the values.
    """
    table = []
    for i, row in enumerate(rows, 1):
        wkt, *values = (row,) if isinstance(row, str) else row
        speed, way = [*values, None, None][:2]
        table.append(
            sql.SQL("({}, {}, {}::double precision, {}::text)").format(
                sql.Literal(wkt), sql.Literal(f"r{i}"), sql.Literal(speed), way
            )
        )
    return ws.create_vector(
        sql.SQL(
            "SELECT ST_GeomFromText(w, {}) AS geom, n AS name, s AS speed,"
            ' o AS "one way" FROM (VALUES {}) AS v(w, n, s, o)'
        ).format(sql.Literal(srid), sql.SQL(", ").join(table)),
        srid=srid,
        name=name,
        keep_empty=True,
    )


def points(*places: tuple[float, float]) -> list[str]:
    return [f"POINT({x} {y})" for x, y in places]


def all_costs(size: int, arcs: Sequence[tuple[int, int, float]]) -> list[list[float]]:
    """Return the lowest cost between all nodes (Floyd and Warshall)."""
    costs = [[0 if i == j else math.inf for j in range(size)] for i in range(size)]
    for start, end, cost in arcs:
        costs[start][end] = min(costs[start][end], cost)
    for middle, start, end in itertools.product(range(size), repeat=3):
        way = costs[start][middle] + costs[middle][end]
        costs[start][end] = min(costs[start][end], way)
    return costs
