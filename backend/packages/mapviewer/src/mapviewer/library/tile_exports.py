"""Import, export and web: layers and rasters as tiles for web maps.

Tiles have the usual numbers: zoom level, column from the west and row from the north,
in EPSG:3857. The file format MBTiles counts the rows from the south.
"""

from __future__ import annotations

import dataclasses
import gzip
import itertools
import json
import math
import sqlite3
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import cv2
import numpy as np
import rasterio
import rasterio.warp
from psycopg import sql
from rasterio import Affine
from rasterio.enums import ColorInterp, Resampling
from rasterio.errors import RasterioError
from rasterio.vrt import WarpedVRT

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library._exports import file_stem
from mapviewer.library._fields import FIELDS_HELP, TABLE, Rows, named
from mapviewer.library._raster import store_table
from mapviewer.library._shapes import LAYER, in_system
from mapviewer.library.file_exports import RESULT, _folder
from mapviewer.library.file_imports import split_bands
from mapviewer.postgis import WEB_SRID, Workspace
from mapviewer.tools import Param, Port, tools

WORLD = 20037508.342789244
"""Half of the equator in EPSG:3857."""

MOST_TILES = 100_000
_MOST_BYTES = 2 * 1024**3
_HIGHEST = 22
_BATCH = 200
_EXTENT, _BUFFER = 4096, 64
_LIMIT_LATITUDE = 85.0511287798

Tile = tuple[int, int]
"""Column and row."""


# --- which tiles


def _bounds(ws: Workspace, layer: Vector) -> tuple[float, float, float, float]:
    """Return the extent of a layer in EPSG:3857, within the tiles."""
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM"
                " (SELECT ST_Extent(geom) AS e FROM {} AS t) AS s"
            ).format(ws.relation(layer))
        ).fetchone()
    if row is None or row[0] is None:
        raise ToolError(f"{layer.name or 'The layer'} has no features with a geometry")
    return _within(row)


def _within(box: Sequence[float]) -> tuple[float, float, float, float]:
    west, south, east, north = (float(min(max(v, -WORLD), WORLD)) for v in box)
    return west, south, east, north


def _range(
    bounds: Sequence[float], zoom: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the first and last column and row of the tiles that a box touches."""
    count = 1 << zoom
    size = 2 * WORLD / count
    west, south, east, north = bounds

    def limits(low: float, high: float) -> tuple[int, int]:
        first = min(max(math.floor(low / size + 1e-9), 0), count - 1)
        last = min(max(math.ceil(high / size - 1e-9) - 1, first), count - 1)
        return first, last

    return limits(west + WORLD, east + WORLD), limits(WORLD - north, WORLD - south)


def _corner(zoom: int, column: int, row: int) -> tuple[float, float, float]:
    """Return the west and north side of a tile, and its size."""
    size = 2 * WORLD / (1 << zoom)
    return column * size - WORLD, WORLD - row * size, size


def _all_tiles(bounds: Sequence[float], zoom: int) -> int:
    (west, east), (north, south) = _range(bounds, zoom)
    return (east - west + 1) * (south - north + 1)


def _touched(
    context: RunContext, layer: Vector, lowest: int, highest: int
) -> Iterator[tuple[int, list[Tile]]]:
    """Yield the tiles of each zoom level that have a feature.

    Only the four parts of a tile with features can have some too, so empty areas cost
    nothing.

    Args:
        context: The run.
        layer: Layer in EPSG:3857.
        lowest: First zoom level.
        highest: Last zoom level.
    """
    ws = Workspace.of(context)
    bounds = _bounds(ws, layer)
    # Start where the extent has few tiles.
    start = lowest
    while start > 0 and _all_tiles(bounds, start) > 16:
        start -= 1
    (west, east), (north, south) = _range(bounds, start)
    tiles = list(itertools.product(range(west, east + 1), range(north, south + 1)))
    total = 0
    for zoom in range(start, highest + 1):
        if zoom > start:
            tiles = [
                (2 * x + a, 2 * y + b) for x, y in tiles for a in (0, 1) for b in (0, 1)
            ]
        found: list[Tile] = []
        for part in itertools.batched(tiles, 5000, strict=False):
            context.check_cancelled()
            with ws.connection() as conn:
                found += conn.execute(
                    sql.SQL(
                        "SELECT b.x, b.y FROM unnest({}::integer[], {}::integer[])"
                        " AS b(x, y) WHERE EXISTS (SELECT FROM {} AS t WHERE"
                        " ST_Intersects(t.geom, ST_TileEnvelope({}, b.x, b.y)))"
                        " ORDER BY 1, 2"
                    ).format(
                        sql.Literal([x for x, _ in part]),
                        sql.Literal([y for _, y in part]),
                        ws.relation(layer),
                        sql.Literal(zoom),
                    )
                ).fetchall()
        tiles = sorted(found)
        if zoom >= lowest:
            total += len(tiles)
            if total > MOST_TILES:
                raise _too_many(zoom)
            yield zoom, tiles


def _too_many(zoom: int) -> ToolError:
    return ToolError(
        f"There would be more than {MOST_TILES:,} tiles up to zoom level {zoom}; choose"
        " a lower highest zoom level, or a smaller area"
    )


LOWEST = Param(
    "lowest_zoom",
    "integer",
    0,
    minimum=0,
    maximum=_HIGHEST,
    help="0 is the whole world in one tile",
)
HIGHEST = Param(
    "highest_zoom",
    "integer",
    12,
    minimum=0,
    maximum=_HIGHEST,
    help="Each level has up to four times as many tiles as the one before; 12 shows a"
    " town, and 16 its houses",
)


def _check_zooms(lowest: int, highest: int) -> None:
    if lowest > highest:
        raise ToolError("The lowest zoom level is above the highest one")


@tools.tool(
    "tile_coverage",
    "Tile coverage",
    inputs=[LAYER],
    outputs=[TABLE],
    params=[LOWEST, HIGHEST],
)
def tile_coverage(
    context: RunContext, layer: Vector, lowest_zoom: int, highest_zoom: int
) -> Table:
    """Count how many tiles a web map of a layer needs at each zoom level.

    Use it to choose the zoom levels before you make tiles, or to guess the size of a
    download. "tiles" are those with a feature, "tiles_in_extent" all in the rectangle
    around the layer, and "tiles_together" those with a feature up to this level. The
    first and last column (x) and row (y) are those of the rectangle.

    "metres_per_pixel" is for tiles of 256 pixels in the middle of the layer. For the
    outlines of the tiles use "Map tile grid".
    """
    _check_zooms(lowest_zoom, highest_zoom)
    ws = Workspace.of(context)
    layer = in_system(ws, layer, WEB_SRID)
    bounds = _bounds(ws, layer)
    middle = (
        2 * math.atan(math.exp((bounds[1] + bounds[3]) / 2 / 6378137)) - math.pi / 2
    )
    rows: list[list[Any]] = []
    together = 0
    for zoom, tiles in _touched(context, layer, lowest_zoom, highest_zoom):
        together += len(tiles)
        (west, east), (north, south) = _range(bounds, zoom)
        rows.append(
            [
                *(zoom, len(tiles), _all_tiles(bounds, zoom), together),
                *(west, east, north, south),
                2 * WORLD * math.cos(middle) / 256 / (1 << zoom),
            ]
        )
        context.progress((zoom - lowest_zoom + 1) / (highest_zoom - lowest_zoom + 2))
    whole = ("zoom", "tiles", "tiles_in_extent", "tiles_together")
    whole += ("first_x", "last_x", "first_y", "last_y")
    return store_table(
        ws,
        [
            *((name, "bigint") for name in whole),
            ("metres_per_pixel", "double precision"),
        ],
        rows,
        name=f"{layer.name} tiles",
    )


# --- where tiles go


class TileFile:
    """Collects tiles in a zip archive with folders, or in an MBTiles file."""

    def __init__(self, path: Path, ending: str) -> None:
        """Create the file.

        Args:
            path: Where; the suffix decides on the format.
            ending: Ending of the tiles in an archive.
        """
        self.path = path
        self.count = 0
        self._ending = ending
        self._bytes = 0
        self._database: sqlite3.Connection | None = None
        self._archive: zipfile.ZipFile | None = None
        if path.suffix == ".mbtiles":
            self._database = sqlite3.connect(path)
            self._database.executescript(
                "PRAGMA application_id = 0x4d504258; PRAGMA journal_mode = OFF;"
                "CREATE TABLE metadata (name text, value text);"
                "CREATE TABLE tiles (zoom_level integer, tile_column integer,"
                " tile_row integer, tile_data blob);"
            )
        else:
            self._archive = zipfile.ZipFile(path, "w", zipfile.ZIP_STORED)

    def __enter__(self) -> Self:
        """Return the file itself."""
        return self

    def __exit__(self, *_error: object) -> None:
        """Close the file."""
        if self._database is not None:
            self._database.commit()
            self._database.close()
        if self._archive is not None:
            self._archive.close()

    def add(self, zoom: int, column: int, row: int, data: bytes) -> None:
        """Add a tile.

        Raises:
            ToolError: If the file becomes too large.
        """
        self.count += 1
        self._bytes += len(data)
        if self._bytes > _MOST_BYTES:
            raise ToolError(
                "The tiles are larger than 2 GB; choose a lower highest zoom level"
            )
        if self._archive is not None:
            name = f"{zoom}/{column}/{row}{self._ending}"
            self._archive.writestr(name, data)
        elif self._database is not None:
            if self._ending == ".pbf":
                data = gzip.compress(data, mtime=0)
            self._database.execute(
                "INSERT INTO tiles VALUES (?, ?, ?, ?)",
                (zoom, column, (1 << zoom) - 1 - row, data),
            )

    def describe(
        self,
        name: str,
        bounds: Sequence[float],
        zooms: tuple[int, int],
        layers: list[dict[str, Any]] | None = None,
    ) -> None:
        """Store what programs want to know about the tiles.

        Args:
            name: Name of the map.
            bounds: Its extent in EPSG:3857.
            zooms: Lowest and highest zoom level.
            layers: Names and fields of the layers in vector tiles.
        """
        box = [round(v, 7) for v in _degrees(bounds)]
        middle = [round((box[0] + box[2]) / 2, 7), round((box[1] + box[3]) / 2, 7)]
        center = [*middle, zooms[0]]
        if self._archive is not None:
            facts: dict[str, Any] = {
                "tilejson": "3.0.0",
                "name": name,
                "scheme": "xyz",
                "tiles": [f"{{z}}/{{x}}/{{y}}{self._ending}"],
                "minzoom": zooms[0],
                "maxzoom": zooms[1],
                "bounds": box,
                "center": center,
            }
            if layers is not None:
                facts["vector_layers"] = layers
            self._archive.writestr(
                "tiles.json", json.dumps(facts, ensure_ascii=False, indent=2)
            )
        elif self._database is not None:
            values = {
                "name": name,
                "type": "overlay",
                "version": "1",
                "format": self._ending.lstrip("."),
                "minzoom": str(zooms[0]),
                "maxzoom": str(zooms[1]),
                "bounds": ",".join(map(str, box)),
                "center": ",".join(map(str, center)),
            }
            if layers is not None:
                values["json"] = json.dumps(
                    {"vector_layers": layers}, ensure_ascii=False
                )
            self._database.executemany(
                "INSERT INTO metadata VALUES (?, ?)", values.items()
            )
            self._database.execute(
                "CREATE UNIQUE INDEX tile_index ON tiles"
                " (zoom_level, tile_column, tile_row)"
            )


def _degrees(bounds: Sequence[float]) -> list[float]:
    west, south, east, north = bounds

    def latitude(y: float) -> float:
        return math.degrees(2 * math.atan(math.exp(y / 6378137)) - math.pi / 2)

    return [
        west / WORLD * 180,
        latitude(south),
        east / WORLD * 180,
        latitude(north),
    ]


# --- vector tiles

_VECTOR = [
    LOWEST,
    HIGHEST,
    Param("fields", "text", "", help=f"{FIELDS_HELP}; all if empty"),
    Param(
        "layer_name",
        "text",
        "layer",
        help="Name of the layer inside the tiles; styles of web maps use it",
    ),
]


def _vector_tiles(
    context: RunContext,
    layer: Vector,
    lowest: int,
    highest: int,
    fields: str,
    layer_name: str,
    suffix: str,
) -> File:
    _check_zooms(lowest, highest)
    if not layer_name.strip():
        raise ToolError("Enter a name for the layer in the tiles")
    ws = Workspace.of(context)
    name = layer.name or "layer"
    layer = in_system(ws, layer, WEB_SRID)
    t = Rows(context, layer)
    chosen = t.fields(fields)
    bounds = _bounds(ws, layer)
    values = sql.SQL(", ").join(
        [
            sql.SQL("t.fid AS i"),
            *(named(t.ref(n), n) for n in chosen),
        ]
    )
    query = sql.SQL(
        "SELECT b.x, b.y, (SELECT ST_AsMVT(m, {name}, {extent}, 'geom', 'fid') FROM"
        " (SELECT t.fid, ST_AsMVTGeom(ST_Force2D(t.geom), b.env, {extent}, {buffer},"
        " true) AS geom, (SELECT to_jsonb(v) - 'i' FROM (SELECT {values}) AS v)"
        " AS props FROM {rows} AS t WHERE t.geom && ST_Expand(b.env, {margin})"
        " ORDER BY t.fid) AS m WHERE m.geom IS NOT NULL)"
        " FROM (SELECT x, y, ST_TileEnvelope({zoom}, x, y) AS env"
        " FROM unnest({xs}::integer[], {ys}::integer[]) AS u(x, y) OFFSET 0) AS b"
    )
    inner = t.values(layer_name.strip())
    dest = _folder(ws) / f"{file_stem(name)}{suffix}"
    with TileFile(dest, ".pbf") as file:
        for zoom, tiles in _touched(context, layer, lowest, highest):
            context.progress((zoom - lowest) / (highest - lowest + 1))
            size = 2 * WORLD / (1 << zoom)
            for part in itertools.batched(tiles, _BATCH, strict=False):
                context.check_cancelled()
                for x, y, data in t.query(
                    query.format(
                        name=inner,
                        extent=sql.Literal(_EXTENT),
                        buffer=sql.Literal(_BUFFER),
                        margin=sql.Literal(size * _BUFFER / _EXTENT),
                        values=values,
                        rows=t.source,
                        zoom=sql.Literal(zoom),
                        xs=sql.Literal([x for x, _ in part]),
                        ys=sql.Literal([y for _, y in part]),
                    )
                ):
                    if data:
                        file.add(zoom, x, y, bytes(data))
            context.log(f"Zoom level {zoom}: {len(tiles)} tiles")
        kinds = {"number": "Number", "boolean": "Boolean"}
        described = {n: kinds.get(t.column(n).kind, "String") for n in chosen}
        inside = {
            "id": layer_name.strip(),
            "fields": described,
            "minzoom": lowest,
            "maxzoom": highest,
        }
        file.describe(name, bounds, (lowest, highest), [inside])
        if not file.count:
            raise ToolError("There are no tiles with features")
    return File(dest, dest.name)


@tools.tool(
    "vector_to_web_tiles",
    "Vector to web tiles",
    inputs=[LAYER],
    outputs=[RESULT],
    params=_VECTOR,
)
def vector_to_web_tiles(
    context: RunContext,
    layer: Vector,
    lowest_zoom: int,
    highest_zoom: int,
    fields: str,
    layer_name: str,
) -> File:
    """Cut a layer into vector tiles for a web map that runs without this app.

    The zip archive has a folder for each zoom level and column, with files such as
    12/2230/1467.pbf, and tiles.json with the extent and the fields. Unpack it on any
    web server; OpenLayers, MapLibre and Leaflet can show it.

    At low zoom levels shapes are simplified to what can be seen. Tiles without
    features are left out. There can be up to 100,000 tiles; "Tile coverage" tells how
    many there will be.
    """
    return _vector_tiles(
        context, layer, lowest_zoom, highest_zoom, fields, layer_name, ".zip"
    )


@tools.tool(
    "vector_to_mbtiles",
    "Vector to MBTiles",
    inputs=[LAYER],
    outputs=[RESULT],
    params=_VECTOR,
)
def vector_to_mbtiles(
    context: RunContext,
    layer: Vector,
    lowest_zoom: int,
    highest_zoom: int,
    fields: str,
    layer_name: str,
) -> File:
    """Cut a layer into vector tiles in one MBTiles file.

    Tile servers, QGIS and apps for maps without a connection read this format. The
    tiles are the same as those of "Vector to web tiles", and the limits too.
    """
    return _vector_tiles(
        context, layer, lowest_zoom, highest_zoom, fields, layer_name, ".mbtiles"
    )


# --- raster tiles

_AUTOMATIC, _FULL = "automatic", "lowest to highest value"
_PICTURES = {"PNG": ".png", "JPEG": ".jpg", "WebP": ".webp"}
_METHODS = {
    "bilinear": Resampling.bilinear,
    "nearest": Resampling.nearest,
    "cubic": Resampling.cubic,
    "average": Resampling.average,
}
_RASTER = [
    Param(
        "lowest_zoom",
        "integer",
        None,
        minimum=0,
        maximum=_HIGHEST,
        help="If empty, the one at which the raster fits in about one tile",
    ),
    Param(
        "highest_zoom",
        "integer",
        None,
        minimum=0,
        maximum=_HIGHEST,
        help="If empty, the one at which the cells are about as large as the pixels",
    ),
    Param(
        "bands",
        "text",
        "",
        help="One band, or three for red, green and blue, such as 4, 3, 2; if empty the"
        " first three, or the first one",
    ),
    Param(
        "stretch",
        "choice",
        _AUTOMATIC,
        choices=(_AUTOMATIC, _FULL),
        help="How values become colours: automatic leaves values from 0 to 255 as they"
        " are, and otherwise cuts 2% of the cells at both ends",
    ),
    Param(
        "format",
        "choice",
        "PNG",
        choices=tuple(_PICTURES),
        help="JPEG files are small, but white where there is no data; WebP is small and"
        " can be transparent",
    ),
    Param(
        "resampling",
        "choice",
        "bilinear",
        choices=tuple(_METHODS),
        help="How cells are read; use nearest for classes and colour tables",
    ),
]


@dataclasses.dataclass(slots=True, frozen=True)
class _Look:
    """How the cells of a raster become colours.

    Attributes:
        bands: The bands to read.
        palette: Colour of each value, for a raster with a colour table.
        low: Value of each band that becomes black; ``None`` keeps the values.
        high: Value of each band that becomes white.
    """

    bands: tuple[int, ...]
    palette: np.ndarray | None
    low: np.ndarray | None
    high: np.ndarray | None

    def colours(self, cells: np.ndarray) -> np.ndarray:
        """Return red, green and blue by row and column."""
        if self.palette is not None:
            return self.palette[cells[0].astype(int).clip(0, len(self.palette) - 1)]
        values = cells.astype("float64")
        if self.low is not None and self.high is not None:
            size = np.where(self.high > self.low, self.high - self.low, 1.0)
            values = (values - self.low[:, None, None]) / size[:, None, None] * 255
        with np.errstate(invalid="ignore"):
            values = np.nan_to_num(values.round().clip(0, 255))
        image = np.moveaxis(values.astype("uint8"), 0, -1)
        return image if image.shape[-1] == 3 else np.repeat(image[..., :1], 3, axis=-1)


def _look(source: Any, bands: str, stretch: str) -> _Look:
    chosen = split_bands(bands, source.count)
    if not chosen:
        colour = source.count >= 3 and source.colorinterp[2] != ColorInterp.alpha
        chosen = [1, 2, 3] if colour else [1]
    if len(chosen) not in (1, 3):
        raise ToolError("bands: enter one band, or three for red, green and blue")
    kinds = {source.dtypes[b - 1] for b in chosen}
    if any(kind.startswith("complex") for kind in kinds):
        raise ToolError("Rasters with complex numbers have no colours")
    if len(chosen) == 1 and source.colorinterp[chosen[0] - 1] == ColorInterp.palette:
        table = source.colormap(chosen[0])
        palette = np.zeros((max(table) + 1, 3), "uint8")
        for value, colour in table.items():
            palette[value] = colour[:3]
        return _Look(tuple(chosen), palette, None, None)
    if stretch == _AUTOMATIC and kinds == {"uint8"}:
        return _Look(tuple(chosen), None, None, None)
    shape = (min(1000, source.height), min(1000, source.width))
    lows, highs = [], []
    for band in chosen:
        sample = source.read(band, out_shape=shape, masked=True).astype("float64")
        values = np.ma.masked_invalid(sample).compressed()
        if not len(values):
            raise ToolError(f"Band {band} has no data")
        ends = (2, 98) if stretch == _AUTOMATIC else (0, 100)
        low, high = np.percentile(values, ends)
        lows.append(low)
        highs.append(high)
    return _Look(tuple(chosen), None, np.array(lows), np.array(highs))


def _natural_zooms(source: Any, bounds: Sequence[float]) -> tuple[int, int]:
    """Return the zoom levels from one tile to the full size of the cells."""
    transform, _, _ = rasterio.warp.calculate_default_transform(
        source.crs, "EPSG:3857", source.width, source.height, *source.bounds
    )
    pixel = 2 * WORLD / 256
    highest = round(math.log2(pixel / max(transform.a, 1e-3)))
    side = max(bounds[2] - bounds[0], bounds[3] - bounds[1], 1.0)
    lowest = math.floor(math.log2(2 * WORLD / side))
    highest = min(max(highest, 0), _HIGHEST)
    return min(max(lowest, 0), highest), highest


def _raster_tiles(
    context: RunContext,
    raster: Raster,
    lowest: int | None,
    highest: int | None,
    settings: Mapping[str, str],
    suffix: str,
) -> File:
    ws = Workspace.of(context)
    ending = _PICTURES[settings["format"]]
    stem = file_stem(raster.name or "raster")
    dest = _folder(ws) / f"{stem}{suffix}"
    try:
        with rasterio.open(raster.path) as source:
            if source.crs is None:
                raise ToolError("The raster has no coordinate system")
            look = _look(source, settings["bands"], settings["stretch"])
            bounds = _raster_bounds(source)
            low, high = _natural_zooms(source, bounds)
            high = highest if highest is not None else max(high, lowest or 0)
            low = lowest if lowest is not None else min(low, high)
            _check_zooms(low, high)
            if sum(_all_tiles(bounds, z) for z in range(low, high + 1)) > MOST_TILES:
                raise _too_many(high)
            context.log(f"Zoom levels {low} to {high}")
            method = _METHODS[settings["resampling"]]
            if look.palette is not None:
                method = Resampling.nearest
            with TileFile(dest, ending) as file:
                for zoom in range(low, high + 1):
                    context.progress((zoom - low) / (high - low + 1))
                    for column, row, image, mask in _pictures(
                        context, source, look, bounds, zoom, method
                    ):
                        file.add(zoom, column, row, _encoded(image, mask, ending))
                if not file.count:
                    raise ToolError("The raster has no data")
                context.log(f"{file.count} tiles")
                file.describe(raster.name or "raster", bounds, (low, high))
    except RasterioError as exc:
        raise ToolError(f"The raster cannot be read: {exc}") from exc
    return File(dest, dest.name)


def _raster_bounds(source: Any) -> tuple[float, float, float, float]:
    """Return the extent of a raster in EPSG:3857."""
    west, south, east, north = source.bounds
    south, north = min(south, north), max(south, north)
    if source.crs.is_geographic:
        # The poles are infinitely far away on the map.
        south, north = max(south, -_LIMIT_LATITUDE), min(north, _LIMIT_LATITUDE)
    if south >= north:
        raise ToolError("The raster is outside of what web maps show")
    box = rasterio.warp.transform_bounds(
        source.crs, "EPSG:3857", west, south, east, north, densify_pts=21
    )
    if not all(map(math.isfinite, box)):
        raise ToolError("The raster cannot be shown in EPSG:3857")
    west, south, east, north = _within(box)
    if west >= east or south >= north:
        raise ToolError("The raster is outside of what web maps show")
    return west, south, east, north


def _pictures(
    context: RunContext,
    source: Any,
    look: _Look,
    bounds: Sequence[float],
    zoom: int,
    method: Resampling,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield column, row, colours and mask of the tiles of a zoom level with data."""
    (west, east), (north, south) = _range(bounds, zoom)
    x, y, size = _corner(zoom, west, north)
    pixel = size / 256
    with WarpedVRT(
        source,
        crs="EPSG:3857",
        transform=Affine(pixel, 0, x, 0, -pixel, y),
        width=(east - west + 1) * 256,
        height=(south - north + 1) * 256,
        resampling=method,
        **({} if source.nodata is not None else {"add_alpha": not _has_alpha(source)}),
    ) as view:
        for row in range(north, south + 1):
            context.check_cancelled()
            for column in range(west, east + 1):
                top, left = (row - north) * 256, (column - west) * 256
                window = ((top, top + 256), (left, left + 256))
                mask = view.dataset_mask(window=window) > 0
                if not mask.any():
                    continue
                cells = view.read(list(look.bands), window=window)
                mask &= np.isfinite(cells).all(axis=0)
                if mask.any():
                    yield column, row, look.colours(cells), mask


def _has_alpha(source: Any) -> bool:
    return ColorInterp.alpha in source.colorinterp


def _encoded(image: np.ndarray, mask: np.ndarray, ending: str) -> bytes:
    """Return a picture as a file."""
    colours = image[..., ::-1]
    if ending == ".jpg":
        colours = np.where(mask[..., None], colours, 255)
    elif not mask.all():
        colours = np.where(mask[..., None], colours, 0)
        colours = np.dstack([colours, mask.astype("uint8") * 255])
    options = {
        ".jpg": [cv2.IMWRITE_JPEG_QUALITY, 85],
        ".webp": [cv2.IMWRITE_WEBP_QUALITY, 85],
    }
    good, data = cv2.imencode(
        ending, np.ascontiguousarray(colours, "uint8"), options.get(ending, [])
    )
    if not good:
        raise ToolError("A tile could not be written")
    return data.tobytes()


RASTER = Port("raster", "raster", help="Picture, heights or other values")


@tools.tool(
    "raster_to_web_tiles",
    "Raster to web tiles",
    inputs=[RASTER],
    outputs=[RESULT],
    params=_RASTER,
)
def raster_to_web_tiles(
    context: RunContext,
    raster: Raster,
    lowest_zoom: int | None,
    highest_zoom: int | None,
    **settings: str,
) -> File:
    """Cut a raster into small pictures for a web map that runs without this app.

    The zip archive has a folder for each zoom level and column, with pictures of 256 by
    256 pixels such as 12/2230/1467.png, and tiles.json with the extent. Unpack it on
    any web server; OpenLayers, MapLibre and Leaflet can show it.

    One band becomes grey, or gets the colours of its colour table. Cells without data
    are transparent, and tiles without data are left out. There can be up to 100,000
    tiles.
    """
    return _raster_tiles(context, raster, lowest_zoom, highest_zoom, settings, ".zip")


@tools.tool(
    "raster_to_mbtiles",
    "Raster to MBTiles",
    inputs=[RASTER],
    outputs=[RESULT],
    params=_RASTER,
)
def raster_to_mbtiles(
    context: RunContext,
    raster: Raster,
    lowest_zoom: int | None,
    highest_zoom: int | None,
    **settings: str,
) -> File:
    """Cut a raster into small pictures in one MBTiles file.

    Tile servers, QGIS and apps for maps without a connection read this format. The
    tiles are the same as those of "Raster to web tiles", and the limits too.
    """
    return _raster_tiles(
        context, raster, lowest_zoom, highest_zoom, settings, ".mbtiles"
    )
