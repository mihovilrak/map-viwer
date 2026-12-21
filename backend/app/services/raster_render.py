"""Rendering of COG layers: PNG tiles, legends and pixel values.

Both functions apply the same rules so that a legend always matches the
tiles:

* three or more (non-alpha) bands are drawn as RGB from the first three;
* a single band with a color table is drawn with that palette;
* any other single band is drawn in grayscale or with a named color ramp.
  Non-8-bit data is first stretched between the ``STATISTICS_MINIMUM`` and
  ``STATISTICS_MAXIMUM`` band tags written at ingest.
"""

from __future__ import annotations

import functools
from typing import Literal, cast

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.warp import transform as _transform
from rio_tiler.colormap import cmap as _colormaps
from rio_tiler.errors import TileOutsideBounds
from rio_tiler.io import Reader
from rio_tiler.models import ImageData

from app.schemas import LegendEntry, PixelValue, PixelValues, RasterLegend

TILE_SIZE = 256

#: Colour ramps a single-band raster without a palette can be drawn with.
ColorRamp = Literal[
    "gray",
    "viridis",
    "magma",
    "inferno",
    "plasma",
    "cividis",
    "turbo",
    "terrain",
    "gist_earth",
    "spectral",
    "rdylgn",
    "rdylbu",
    "coolwarm",
    "blues",
    "greens",
    "reds",
    "ylorrd",
]

#: Palette classes listed in a legend at most.
MAX_PALETTE_ENTRIES = 64
#: Longest side, in pixels, of the preview read to find palette values.
_PREVIEW_SIZE = 512
#: Number of colour stops returned for a continuous legend.
_RAMP_STOPS = 5


def _data_bands(dataset: rasterio.DatasetReader) -> list[int]:
    """Return the 1-based indexes of all non-alpha bands."""
    bands = [
        i + 1 for i, ci in enumerate(dataset.colorinterp) if ci != ColorInterp.alpha
    ]
    return bands or [1]


def _stretch_range(dataset: rasterio.DatasetReader, band: int) -> tuple[float, float]:
    """Return the value range mapped to 0-255 for *band*."""
    if dataset.dtypes[band - 1] == "uint8":
        return 0.0, 255.0
    tags = dataset.tags(band)
    lo = float(tags.get("STATISTICS_MINIMUM", 0))
    hi = float(tags.get("STATISTICS_MAXIMUM", 255))
    return lo, (hi if hi > lo else lo + 1)


def _palette(dataset: rasterio.DatasetReader) -> dict[int, tuple[int, ...]] | None:
    try:
        return dict(dataset.colormap(1)) or None
    except ValueError:  # band has no color table
        return None


@functools.cache
def empty_png() -> bytes:
    """Return a fully transparent tile."""
    data = np.ma.MaskedArray(
        np.zeros((1, TILE_SIZE, TILE_SIZE), dtype="uint8"), mask=True
    )
    return ImageData(data).render(img_format="PNG")


def render_tile(
    path: str, z: int, x: int, y: int, ramp: ColorRamp | None = None
) -> bytes:
    """Render one XYZ tile of a COG as PNG.

    Args:
        path: Path to the COG.
        z: Zoom level.
        x: Tile column.
        y: Tile row.
        ramp: Colour ramp for a single band without a palette.

    Returns:
        PNG bytes; a transparent tile outside the raster.
    """
    with Reader(input=path) as src:
        dataset = src.dataset
        bands = _data_bands(dataset)
        indexes = tuple(bands[:3]) if len(bands) >= 3 else (bands[0],)
        try:
            img = src.tile(x, y, z, tilesize=TILE_SIZE, indexes=indexes)
        except TileOutsideBounds:
            return empty_png()

        single_band = len(indexes) == 1
        # rio-tiler reports "no palette" as an empty dict, not None.
        colormap = (src.colormap or None) if single_band else None
        if dataset.dtypes[0] != "uint8" and colormap is None:
            img = img.rescale(in_range=[_stretch_range(dataset, b) for b in indexes])
        if single_band and colormap is None and ramp is not None:
            colormap = _colormaps.get(ramp)
        return img.render(img_format="PNG", colormap=colormap)


def _hex(rgba: tuple[int, ...] | list[int]) -> str:
    r, g, b = (int(c) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _fmt(value: float) -> str:
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.4g}"


def _present_values(dataset: rasterio.DatasetReader) -> list[int]:
    """Return the distinct valid values of band 1, read from a small preview."""
    scale = max(dataset.width, dataset.height) / _PREVIEW_SIZE
    shape = (
        max(1, round(dataset.height / max(scale, 1))),
        max(1, round(dataset.width / max(scale, 1))),
    )
    data = dataset.read(1, out_shape=shape, masked=True)
    return [int(v) for v in np.unique(data.compressed())]


def legend(path: str, ramp: ColorRamp | None = None) -> RasterLegend:
    """Describe how :func:`render_tile` colours a COG.

    Args:
        path: Path to the COG.
        ramp: Colour ramp the tiles are drawn with (single band, no palette).

    Returns:
        An ``rgb`` legend (one entry per band), a ``palette`` legend (one
        entry per class present in the data, labelled by ``class_<value>``
        band tags when available) or a ``continuous`` legend (colour stops
        from minimum to maximum).
    """
    with rasterio.open(path) as dataset:
        bands = _data_bands(dataset)
        if len(bands) >= 3:
            colors = ("#ff0000", "#00ff00", "#0000ff")
            entries = [
                LegendEntry(value=b, color=c, label=f"Band {b}")
                for b, c in zip(bands[:3], colors, strict=True)
            ]
            return RasterLegend(kind="rgb", entries=entries)

        band = bands[0]
        palette = _palette(dataset)
        if palette is not None:
            tags = dataset.tags(band)
            entries = [
                LegendEntry(
                    value=v,
                    color=_hex(palette[v]),
                    label=tags.get(f"class_{v}") or str(v),
                )
                for v in _present_values(dataset)
                if v in palette
            ][:MAX_PALETTE_ENTRIES]
            return RasterLegend(kind="palette", entries=entries)

        lo, hi = _stretch_range(dataset, band)
        # Named ramps are plain value -> RGBA dicts (not interval maps).
        cmap = cast(
            "dict[int, tuple[int, int, int, int]]", _colormaps.get(ramp or "gray")
        )
        entries = []
        for i in range(_RAMP_STOPS):
            t = i / (_RAMP_STOPS - 1)
            value = lo + t * (hi - lo)
            entries.append(
                LegendEntry(
                    value=value, color=_hex(cmap[round(t * 255)]), label=_fmt(value)
                )
            )
        return RasterLegend(kind="continuous", entries=entries, min=lo, max=hi)


def pixel_values(path: str, lon: float, lat: float) -> PixelValues:
    """Return the value of every data band at a WGS84 point.

    Args:
        path: Path of the COG.
        lon: Longitude in degrees.
        lat: Latitude in degrees.

    Returns:
        One entry per non-alpha band, or none when the point lies outside the
        raster. Nodata pixels have ``value=None``. Palette rasters label the
        value with its ``class_<value>`` band tag.
    """
    with rasterio.open(path) as dataset:
        xs, ys = _transform("EPSG:4326", dataset.crs, [lon], [lat])
        row, col = dataset.index(xs[0], ys[0])
        if not (0 <= row < dataset.height and 0 <= col < dataset.width):
            return PixelValues(values=[])
        bands = _data_bands(dataset)
        data = dataset.read(bands, window=((row, row + 1), (col, col + 1)), masked=True)
        has_palette = _palette(dataset) is not None
        values: list[PixelValue] = []
        for band, pixel in zip(bands, data[:, 0, 0], strict=True):
            if np.ma.is_masked(pixel):
                values.append(PixelValue(band=band, value=None))
                continue
            value = float(pixel)
            label = None
            if has_palette and value.is_integer():
                label = dataset.tags(band).get(f"class_{int(value)}")
            values.append(PixelValue(band=band, value=value, label=label))
        return PixelValues(values=values)
