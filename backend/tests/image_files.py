"""Helpers for the tests of the image tools: writes and reads small rasters."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import rasterio
from mapviewer import Raster, RunContext
from mapviewer.library import _raster
from mapviewer.postgis import Workspace
from rasterio import Affine
from rasterio.crs import CRS  # ty: ignore[import-not-found]
from rasterio.enums import ColorInterp

NAN = math.nan
UTM = 32633
X, Y = 500_000, 5_000_000
SIZE = 10.0


@dataclasses.dataclass
class Maker:
    """Writes small rasters whose north-west corner is at ``X``, ``Y``."""

    folder: Path
    number: int = 0

    def __call__(
        self,
        values: Any,
        dtype: str = "float32",
        *,
        srid: int = UTM,
        corner: tuple[float, float] = (X, Y),
        size: float = SIZE,
        nodata: float | None = None,
        alpha: bool = False,
        colours: dict[int, Any] | None = None,
        names: tuple[str, ...] = (),
        scale: float | None = None,
    ) -> Raster:
        data = np.asarray(values, dtype)
        if data.ndim == 2:
            data = data[None]
        self.number += 1
        path = self.folder / f"raster{self.number}.tif"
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
            alpha="UNSPECIFIED",
        ) as file:
            if alpha:
                kinds = [ColorInterp.undefined] * data.shape[0]
                kinds[0], kinds[-1] = ColorInterp.gray, ColorInterp.alpha
                file.colorinterp = tuple(kinds)
            if colours:
                file.write_colormap(1, colours)
            for band, name in enumerate(names, 1):
                file.set_band_description(band, name)
            if scale is not None:
                file.scales = (scale,) * data.shape[0]
            file.write(data)
        return Raster(path, f"r{self.number}")


def file_context(folder: Path) -> RunContext:
    """Return a context with a workspace that has files but no database."""
    folder.mkdir()
    return RunContext(resources={"workspace": Workspace(cast(Any, None), folder)})


def bands(raster: Raster) -> np.ndarray:
    """Return all bands as decimal numbers with NaN where there is no data."""
    with _raster.open_raster(raster) as reader:
        return np.stack([reader.read_all(b) for b in reader.bands]).astype(float)


def cells(raster: Raster, band: int = 1) -> np.ndarray:
    """Return one band as decimal numbers with NaN where there is no data."""
    return bands(raster)[band - 1]


def same(raster: Raster, expected: Any, band: int = 1, **options: Any) -> None:
    """Compare the cells of a band."""
    np.testing.assert_allclose(cells(raster, band), expected, **options)


def dtype_of(raster: Raster) -> str:
    """Return the type of the first band."""
    with rasterio.open(raster.path) as file:
        return file.dtypes[0]


def log(run: RunContext) -> str:
    """Return all messages of a run."""
    return "\n".join(entry.message for entry in run.entries)


def noise(*shape: int, seed: int = 1, high: int = 256) -> np.ndarray:
    """Return random whole numbers from 0 up to but not including ``high``."""
    return np.random.default_rng(seed).integers(0, high, shape)


def brute(values: np.ndarray, radius: int, function: Any) -> np.ndarray:
    """Apply a function to the cells with data in each square window.

    Slow and simple, to check the fast tools. The function gets the values, and their
    steps down and right from the centre. Empty cells stay empty.
    """
    result = np.full(values.shape, np.nan)
    height, width = values.shape
    for row, column in np.argwhere(~np.isnan(values)):
        rows = range(max(0, row - radius), min(height, row + radius + 1))
        columns = range(max(0, column - radius), min(width, column + radius + 1))
        near = [
            (values[r, c], r - row, c - column)
            for r in rows
            for c in columns
            if not np.isnan(values[r, c])
        ]
        found, down, right = map(np.array, zip(*near, strict=True))
        result[row, column] = function(found, down, right)
    return result
