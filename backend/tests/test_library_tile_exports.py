"""Integration: layers and rasters as tiles for web maps."""

from __future__ import annotations

import dataclasses
import gzip
import io
import json
import math
import sqlite3
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import rasterio
from mapviewer import File, Raster, RunContext, ToolError, library, tools
from mapviewer.library import tile_exports as tiles
from mapviewer.postgis import Workspace
from psycopg import sql
from rasterio import Affine

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

WORLD = 20037508.342789244
VECTOR_TOOLS = ("vector_to_web_tiles", "vector_to_mbtiles")
RASTER_TOOLS = ("raster_to_web_tiles", "raster_to_mbtiles")


def address(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    """Return the tile of a place, with the formula of the OpenStreetMap wiki."""
    n = 2**zoom
    y = math.asinh(math.tan(math.radians(lat)))
    return int((lon + 180) / 360 * n), int((1 - y / math.pi) / 2 * n)


def _key(name: str) -> tuple[int, int, int]:
    zoom, column, row = name.rsplit(".", 1)[0].split("/")
    return int(zoom), int(column), int(row)


def content(file: File) -> dict[tuple[int, int, int], bytes]:
    """Return the tiles by zoom, column and row from the north."""
    if file.path.suffix == ".zip":
        with zipfile.ZipFile(file.path) as archive:
            names = [n for n in archive.namelist() if n != "tiles.json"]
            return {_key(n): archive.read(n) for n in names}
    with sqlite3.connect(file.path) as db:
        rows = db.execute("SELECT * FROM tiles").fetchall()
    db.close()
    return {(z, x, 2**z - 1 - y): data for z, x, y, data in rows}


def facts(file: File) -> dict[str, Any]:
    if file.path.suffix == ".zip":
        with zipfile.ZipFile(file.path) as archive:
            return json.loads(archive.read("tiles.json"))
    with sqlite3.connect(file.path) as db:
        found = dict(db.execute("SELECT * FROM metadata").fetchall())
    db.close()
    return found


def features(data: bytes, tile: tuple[int, int, int], folder: Path) -> dict[str, Any]:
    """Read a vector tile with GDAL, in EPSG:3857."""
    path = folder / "tile.pbf"
    path.write_bytes(data)
    options: list[str] = []
    for key, value in zip("ZXY", tile, strict=True):
        options += ["-oo", f"{key}={value}"]
    out = subprocess.run(
        [
            *("ogr2ogr", "-f", "GeoJSON", "-lco", "RFC7946=NO", *options),
            *("-oo", "CLIP=NO", "/vsistdout/", str(path)),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


# --- which tiles


def test_tile_coverage(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """Two far places: at high levels two tiles, in a rectangle with very many."""
    layer = make_vector("POINT(16 45.8)", "POINT(-74 40.7)", srid=4326)
    result = tools.tile_coverage(layer, lowest_zoom=0, highest_zoom=10, context=context)
    rows = read_rows(
        workspace,
        result,
        "zoom, tiles, tiles_in_extent, tiles_together, first_x, last_x, first_y,"
        " last_y",
    )
    together = 0
    for zoom, (level, count, inside, total, *sides) in enumerate(rows):
        first, last = address(-74, 45.8, zoom), address(16, 40.7, zoom)
        expected = {address(16, 45.8, zoom), address(-74, 40.7, zoom)}
        together += len(expected)
        assert (level, count, total) == (zoom, len(expected), together)
        assert sides == [first[0], last[0], first[1], last[1]]
        assert inside == (last[0] - first[0] + 1) * (last[1] - first[1] + 1)
    assert len(rows) == 11
    [(metres,)] = read_rows(workspace, result, "metres_per_pixel")[:1]
    # 156543 m at the equator, times the cosine of the latitude in the middle.
    assert metres == pytest.approx(156543.034 * math.cos(math.radians(43.31)), rel=1e-3)
    some = tools.tile_coverage(
        dataclasses.replace(layer, fids=(1,)),
        lowest_zoom=9,
        highest_zoom=9,
        context=context,
    )
    assert read_rows(workspace, some, "tiles, first_x") == [(1, address(16, 45, 9)[0])]


def test_coverage_of_shapes(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """A frame needs the tiles on its border only; the whole world needs all."""
    side = WORLD / 4  # an eighth of the world: 8 by 8 tiles at zoom level 6
    points = [(1, 1), (side - 1, 1), (side - 1, side - 1), (1, side - 1), (1, 1)]
    ring = ", ".join(f"{x} {y}" for x, y in points)
    frame = make_vector(f"LINESTRING({ring})", srid=3857)
    settings: dict[str, Any] = {"lowest_zoom": 6, "highest_zoom": 6, "context": context}
    result = tools.tile_coverage(frame, **settings)
    assert read_rows(workspace, result, "tiles, tiles_in_extent") == [(28, 64)]
    area = make_vector(f"POLYGON(({ring}))", srid=3857)
    result = tools.tile_coverage(area, **settings)
    assert read_rows(workspace, result, "tiles, tiles_in_extent") == [(64, 64)]
    w = WORLD
    world = make_vector(
        f"POLYGON((-{w} -{w}, {w} -{w}, {w} {w}, -{w} {w}, -{w} -{w}))", srid=3857
    )
    result = tools.tile_coverage(world, lowest_zoom=0, highest_zoom=4, context=context)
    assert read_rows(workspace, result, "tiles") == [(4**z,) for z in range(5)]


# --- vector tiles


@pytest.mark.parametrize("tool", VECTOR_TOOLS)
def test_vector_tiles(
    tmp_path: Path,
    workspace: Workspace,
    context: RunContext,
    make_vector: Any,
    tool: str,
) -> None:
    """The right tiles, and in them the right features, read by GDAL."""
    layer = make_vector(
        "POINT(16 45.8)", "LINESTRING(15 45, 17 45)", srid=4326, name="Točke"
    )
    layer = tools.copy_field(layer, field="name", to_field="Ime č", context=context)
    file = tools[tool](
        layer,
        **{"lowest_zoom": 3, "highest_zoom": 8, "layer_name": "mjesta"},
        fields='"Ime č", value',
        context=context,
    )
    assert file.name.startswith("Točke.")
    found = content(file)
    for zoom in range(3, 9):
        (x, y), (first, row) = address(16, 45.8, zoom), address(15, 45, zoom)
        last, _ = address(17, 45, zoom)
        expected = {(x, y), *((c, row) for c in range(first, last + 1))}
        assert {(a, b) for z, a, b in found if z == zoom} == expected
    key = (8, *address(16, 45.8, 8))
    data = found[key]
    if tool == "vector_to_mbtiles":
        assert data[:2] == b"\x1f\x8b"
        data = gzip.decompress(data)
    read = features(data, key, tmp_path)
    assert read["name"] == "mjesta"
    [point] = read["features"]
    assert point["properties"] == {"mvt_id": 1, "Ime č": "f1", "value": 1}
    west = 16 / 180 * WORLD
    north = math.asinh(math.tan(math.radians(45.8))) * 6378137
    pixel = 2 * WORLD / 2**8 / 4096
    assert point["geometry"]["coordinates"] == pytest.approx([west, north], abs=pixel)


def test_facts_about_vector_tiles(context: RunContext, make_vector: Any) -> None:
    layer = make_vector("LINESTRING(15 44, 17 46)", srid=4326, name="Ceste")
    settings: dict[str, Any] = {"lowest_zoom": 2, "highest_zoom": 4, "context": context}
    found = facts(tools.vector_to_web_tiles(layer, **settings))
    assert (found["name"], found["minzoom"], found["maxzoom"]) == ("Ceste", 2, 4)
    assert found["bounds"] == pytest.approx([15, 44, 17, 46], abs=1e-6)
    assert found["center"][2] == 2
    inside = {
        **{"id": "layer", "fields": {"name": "String", "value": "Number"}},
        **{"minzoom": 2, "maxzoom": 4},
    }
    assert found["vector_layers"] == [inside]
    other = facts(tools.vector_to_mbtiles(layer, **settings))
    assert (other["format"], other["minzoom"], other["maxzoom"]) == ("pbf", "2", "4")
    assert [float(v) for v in other["bounds"].split(",")] == found["bounds"]
    assert json.loads(other["json"]) == {"vector_layers": [inside]}


def test_mbtiles_is_read_by_gdal(context: RunContext, make_vector: Any) -> None:
    file = tools.vector_to_mbtiles(
        make_vector("POINT(16 45.8)", srid=4326), highest_zoom=3, context=context
    )
    out = subprocess.run(
        ["ogrinfo", "-json", "-so", "-al", str(file.path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    [layer] = json.loads(out)["layers"]
    assert (layer["name"], layer["featureCount"]) == ("layer", 1)


def test_tiles_of_projected_layers_without_shapes(
    tmp_path: Path, workspace: Workspace, context: RunContext
) -> None:
    """Heights are left out, and features without a shape are no problem."""
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT ST_GeomFromText(w, 3765) AS geom, 'a' AS geom_2, i FROM (VALUES"
            " ('POINT Z (500000 5000000 7)', 1), (NULL, 2), ('POINT Z EMPTY', 3))"
            " AS s(w, i)"
        ),
        srid=3765,
        name="a",
        keep_empty=True,
    )
    file = tools.vector_to_web_tiles(
        layer, lowest_zoom=5, highest_zoom=5, context=context
    )
    [(key, data)] = content(file).items()
    assert key == (5, *address(16.5, 45.14, 5))
    [feature] = features(data, key, tmp_path)["features"]
    assert feature["properties"]["geom_2"] == "a"


@pytest.mark.parametrize("tool", ["tile_coverage", *VECTOR_TOOLS])
def test_vector_errors(
    context: RunContext, make_vector: Any, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    layer = make_vector("LINESTRING(0 0, 90 45)", srid=4326)
    with pytest.raises(ToolError, match="lowest zoom level is above"):
        tools[tool](layer, lowest_zoom=5, highest_zoom=4, context=context)
    with pytest.raises(ToolError, match="must be at most 22"):
        tools[tool](layer, highest_zoom=23, context=context)
    empty = tools.extract_by_expression(layer, expression="false", context=context)
    with pytest.raises(ToolError, match="no features with a geometry"):
        tools[tool](empty, context=context)
    monkeypatch.setattr(tiles, "MOST_TILES", 10)
    with pytest.raises(ToolError, match="more than 10 tiles up to zoom level"):
        tools[tool](layer, highest_zoom=9, context=context)
    if tool != "tile_coverage":
        with pytest.raises(ToolError, match="Enter a name"):
            tools[tool](layer, layer_name=" ", context=context)
        with pytest.raises(ToolError, match='no field "x"'):
            tools[tool](layer, fields="x", context=context)
        monkeypatch.setattr(tiles, "_MOST_BYTES", 10)
        with pytest.raises(ToolError, match="larger than 2 GB"):
            tools[tool](layer, highest_zoom=2, context=context)


# --- raster tiles


def raster(
    folder: Path, cells: np.ndarray, transform: Affine, crs: Any = 3857, **options: Any
) -> Raster:
    colours = options.pop("colours", None)
    path = folder / "in.tif"
    cells = cells if cells.ndim == 3 else cells[None]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=len(cells),
        height=cells.shape[1],
        width=cells.shape[2],
        dtype=cells.dtype,
        crs=f"EPSG:{crs}" if crs else None,
        transform=transform,
        **options,
    ) as file:
        file.write(cells)
        if colours:
            file.write_colormap(1, colours)
    return Raster(path, "Slika č")


def picture(data: bytes) -> np.ndarray:
    """Return a tile as red, green, blue, and alpha if it has it."""
    image = cv2.imdecode(np.frombuffer(data, "uint8"), cv2.IMREAD_UNCHANGED)
    assert image is not None
    return image[..., [2, 1, 0, 3][: image.shape[-1]]]


SIZE = 2 * WORLD / 2**10
"""Width of a tile at zoom level 10."""
CORNER = Affine(SIZE / 256, 0, 0, 0, -SIZE / 256, 0)
"""Cells that are the pixels of tile 10/512/512 and those next to it."""


@pytest.mark.parametrize("tool", RASTER_TOOLS)
def test_raster_tiles(tmp_path: Path, context: RunContext, tool: str) -> None:
    """Cells that lie on the pixels come through unchanged."""
    source = np.random.default_rng(1)
    cells = source.integers(0, 256, (3, 256, 512)).astype("uint8")
    file = tools[tool](raster(tmp_path, cells, CORNER), context=context)
    found = content(file)
    assert {k for k in found if k[0] == 10} == {(10, 512, 512), (10, 513, 512)}
    assert min(k[0] for k in found) == 9  # there it fits in one tile
    assert (picture(found[10, 512, 512]) == np.moveaxis(cells[:, :, :256], 0, -1)).all()
    assert (picture(found[10, 513, 512]) == np.moveaxis(cells[:, :, 256:], 0, -1)).all()
    small = picture(found[9, 256, 256])
    assert small.shape == (256, 256, 4)
    assert (small[:127, :, 3] == 255).all()
    assert (small[130:, :, 3] == 0).all()
    # Seen from further away, each pixel is about the mean of its neighbours.
    mean = np.moveaxis(cells, 0, -1).reshape(128, 2, 256, 2, 3).mean(axis=(1, 3))
    assert np.abs(small[4:120, 4:250, :3] - mean[4:120, 4:250]).mean() < 25
    about = facts(file)
    assert about["name"] == "Slika č"
    if tool == "raster_to_mbtiles":
        assert about["format"] == "png"
        west, _, east, north = (float(v) for v in about["bounds"].split(","))
        assert (west, north) == (0, 0)
        assert east == pytest.approx(360 / 1024 * 2)


def test_mbtiles_with_pictures_is_read_by_gdal(
    tmp_path: Path, context: RunContext
) -> None:
    cells = np.zeros((3, 256, 256), "uint8")
    cells[0, 10, 20] = 200
    file = tools.raster_to_mbtiles(raster(tmp_path, cells, CORNER), context=context)
    out = subprocess.run(
        ["gdallocationinfo", "-valonly", "-b", "1", str(file.path), "20", "10"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.strip() == "200"


def test_grey_and_empty_cells(tmp_path: Path, context: RunContext) -> None:
    """Heights from 0 to 100 become grey from black to white."""
    cells = np.tile(np.linspace(0, 100, 256, dtype="float32"), (256, 1))
    cells[:, :10] = -9999
    cells[5, 100] = np.nan
    data = raster(tmp_path, cells, CORNER, nodata=-9999)
    settings: dict[str, Any] = {
        **{"lowest_zoom": 10, "highest_zoom": 10, "resampling": "nearest"},
        "context": context,
    }
    image = picture(
        content(
            tools.raster_to_web_tiles(
                data, stretch="lowest to highest value", **settings
            )
        )[10, 512, 512]
    )
    low = float(cells[0, 10])
    expected = np.round((cells[0, 10:] - low) / (100 - low) * 255)
    assert (image[0, 10:, 0] == expected).all()
    assert (image[..., 0] == image[..., 2]).all()
    assert (image[:, :10, 3] == 0).all()
    assert image[5, 100, 3] == 0
    assert (image[0, 10:, 3] == 255).all()
    # Without 2 % at both ends there are more black and white cells.
    usual = picture(content(tools.raster_to_web_tiles(data, **settings))[10, 512, 512])
    ends = np.nanpercentile(cells[:, 10:], [2, 98])
    values = np.clip((cells[0, 10:] - ends[0]) / (ends[1] - ends[0]) * 255, 0, 255)
    assert np.abs(usual[0, 10:, 0] - values).max() <= 1


def test_colour_table_and_bands(tmp_path: Path, context: RunContext) -> None:
    cells = np.repeat(np.array([[1, 2]], "uint8"), 256, axis=0).repeat(128, axis=1)
    table = {1: (255, 0, 0, 255), 2: (0, 128, 255, 255)}
    file = tools.raster_to_web_tiles(
        raster(tmp_path, cells, CORNER, photometric="palette", colours=table),
        highest_zoom=10,
        context=context,
    )
    image = picture(content(file)[10, 512, 512])
    assert image[7, 0].tolist() == [255, 0, 0]
    assert image[7, 255].tolist() == [0, 128, 255]
    assert set(map(tuple, image.reshape(-1, 3).tolist())) == {
        (255, 0, 0),
        (0, 128, 255),
    }

    four = np.stack([np.full((256, 256), v, "uint8") for v in (10, 20, 30, 40)])
    data = raster(tmp_path, four, CORNER, photometric="minisblack", alpha="no")
    for bands, colour in (
        ("", (10, 20, 30)),
        ("4,3,2", (40, 30, 20)),
        ("4", (40,) * 3),
    ):
        file = tools.raster_to_web_tiles(data, bands=bands, context=context)
        assert tuple(picture(content(file)[10, 512, 512])[0, 0].tolist()) == colour


@pytest.mark.parametrize(
    ("format", "ending", "start"),
    [
        ("PNG", ".png", b"\x89PNG"),
        ("JPEG", ".jpg", b"\xff\xd8"),
        ("WebP", ".webp", b"RIFF"),
    ],
)
def test_formats(
    tmp_path: Path, context: RunContext, format: str, ending: str, start: bytes
) -> None:
    cells = np.full((3, 128, 128), 100, "uint8")
    data = raster(tmp_path, cells, CORNER)
    file = tools.raster_to_web_tiles(
        data, format=format, lowest_zoom=10, highest_zoom=10, context=context
    )
    with zipfile.ZipFile(file.path) as archive:
        assert f"10/512/512{ending}" in archive.namelist()
    [tile] = content(file).values()
    assert tile.startswith(start)
    image = picture(tile)
    assert image[50, 50, :3].tolist() == pytest.approx([100] * 3, abs=2)
    if format == "JPEG":
        assert image[200, 200].tolist() == pytest.approx([255] * 3, abs=2)
    else:
        assert image[200, 200, 3] == 0


def test_other_systems(tmp_path: Path, context: RunContext) -> None:
    """The whole world in degrees, without the poles, and a raster in metres."""
    cells = np.repeat(np.arange(180, dtype="uint8")[:, None], 360, axis=1)
    data = raster(tmp_path, cells, Affine(1, 0, -180, 0, -1, 90), 4326)
    file = tools.raster_to_web_tiles(
        data, highest_zoom=1, resampling="nearest", context=context
    )
    found = content(file)
    assert set(found) == {(0, 0, 0), *((1, x, y) for x in (0, 1) for y in (0, 1))}
    image = picture(found[0, 0, 0])
    # The equator is in the middle, and 60 degrees north 128 - 53.7 pixels from the top.
    assert image[128, 7, 0] == pytest.approx(90, abs=1)
    assert image[round(128 - 53.7), 7, 0] == pytest.approx(30, abs=2)
    local = raster(
        tmp_path,
        np.full((50, 60), 9, "uint8"),
        Affine(10, 0, 500000, 0, -10, 5000000),
        3765,
    )
    found = content(tools.raster_to_web_tiles(local, context=context))
    top = max(z for z, _, _ in found)
    # Cells of 10 m are 14.2 m on the map; pixels have 19.1 m at 13 and 9.6 m at 14.
    assert top == 13
    assert (top, *address(16.503, 45.137, top)) in found


@pytest.mark.parametrize("tool", RASTER_TOOLS)
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"lowest_zoom": 12, "highest_zoom": 11}, "lowest zoom level is above"),
        ({"bands": "1, 2"}, "one band, or three"),
        ({"bands": "9"}, "not a number from 1 to 3"),
        ({"highest_zoom": 22}, "tiles up to zoom level 22"),
    ],
)
def test_raster_settings(
    tmp_path: Path, context: RunContext, tool: str, settings: Any, message: str
) -> None:
    data = raster(tmp_path, np.zeros((3, 256, 256), "uint8"), CORNER)
    with pytest.raises(ToolError, match=message):
        tools[tool](data, **settings, context=context)


def test_rasters_that_cannot_be_used(tmp_path: Path, context: RunContext) -> None:
    empty = np.full((20, 20), 7, "uint8")
    with pytest.raises(ToolError, match="has no data"):
        tools.raster_to_web_tiles(
            raster(tmp_path, empty, CORNER, nodata=7), context=context
        )
    with pytest.raises(ToolError, match="has no coordinate system"):
        tools.raster_to_web_tiles(
            raster(tmp_path, empty, CORNER, None), context=context
        )
    pole = Affine(0.1, 0, 0, 0, -0.1, 90)
    with pytest.raises(ToolError, match="outside of what web maps show"):
        tools.raster_to_web_tiles(raster(tmp_path, empty, pole, 4326), context=context)
    (tmp_path / "x.tif").write_bytes(io.BytesIO(b"no").getvalue())
    with pytest.raises(ToolError, match="cannot be read"):
        tools.raster_to_web_tiles(Raster(tmp_path / "x.tif"), context=context)
