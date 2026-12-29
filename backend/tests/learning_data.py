"""Data for the tests of the machine learning tools."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from mapviewer import File, Raster, RunContext, Table, tools
from mapviewer.library import _raster
from mapviewer.library._raster import store_table
from mapviewer.postgis import Workspace
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS  # ty: ignore[import-not-found]

KIND_OF = {int: "bigint", float: "double precision", str: "text", bool: "boolean"}


def table_of(ws: Workspace, label: str = "samples", /, **columns: Any) -> Table:
    """Store a table; the types follow from the values."""
    fields: Any = []
    lists = []
    for column, values in columns.items():
        plain = [v.item() if isinstance(v, np.generic) else v for v in values]
        kinds = {type(v) for v in plain if v is not None} or {float}
        fields.append((column, KIND_OF[float if len(kinds) > 1 else kinds.pop()]))
        lists.append(plain)
    return store_table(ws, fields, zip(*lists, strict=True), name=label)


def read(ws: Workspace, data: Table, *names: str) -> list[Any]:
    """Return columns ordered by id: values if there is one, else tuples."""
    chosen = sql.SQL(", ").join(sql.Identifier(name) for name in names)
    with ws.connection() as conn:
        rows = conn.execute(
            sql.SQL("SELECT {} FROM {} AS t ORDER BY fid").format(
                chosen, ws.relation(data)
            )
        ).fetchall()
    return [row[0] for row in rows] if len(names) == 1 else rows


def column_types(ws: Workspace, data: Table) -> dict[str, str]:
    return {c.name: c.type for c in ws.columns(data)}


def messages(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def make_raster(
    folder: Path,
    values: Any,
    dtype: str = "float32",
    *,
    nodata: float | None = None,
    names: Sequence[str] = (),
    srid: int = 32633,
    corner: tuple[float, float] = (500_000, 5_000_000),
    size: float = 10,
) -> Raster:
    """Write a raster from one or several bands."""
    data = np.asarray(values, dtype)
    if data.ndim == 2:
        data = data[None]
    path = folder / f"in{len(list(folder.glob('in*.tif')))}.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=data.shape[0],
        height=data.shape[1],
        width=data.shape[2],
        dtype=dtype,
        crs=CRS.from_epsg(srid),
        transform=Affine(size, 0, corner[0], 0, -size, corner[1]),
        nodata=nodata,
    ) as file:
        file.write(data)
        for band, name in enumerate(names, 1):
            file.set_band_description(band, name)
    return Raster(path, path.stem)


def cells(raster: Raster) -> np.ndarray:
    """Return all bands with NaN where there is no data; one band as two dimensions."""
    with _raster.open_raster(raster) as reader:
        found = np.stack([reader.read_all(b) for b in reader.bands]).astype(float)
    return found[0] if len(found) == 1 else found


SMALL: dict[str, dict[str, Any]] = {
    "train_random_forest_classifier": {"trees": 15},
    "train_extra_trees_classifier": {"trees": 15},
    "train_gradient_boosting_classifier": {"rounds": 15, "min_leaf": 2},
    "train_neural_network_classifier": {"layers": "10", "iterations": 400},
    "train_random_forest_regression": {"trees": 15},
    "train_gradient_boosting_regression": {"rounds": 30, "min_leaf": 2},
    "train_neural_network_regression": {"layers": "20", "iterations": 1000},
    "train_gaussian_process": {"restarts": 0},
}
"""Settings that keep the tests fast."""


def train(tool: str, samples: Table, context: RunContext, **settings: Any) -> File:
    """Run a training tool with a fixed seed and settings for a small table."""
    chosen = {**SMALL.get(tool, {}), "seed": 1, **settings}
    return tools[tool](samples, context=context, **chosen)
