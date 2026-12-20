"""Tests for the XYZ tile endpoints."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from psycopg import errors as pg_errors
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

from app.api import tiles
from app.db.database import InMemoryLayerRepository
from app.db.models import LayerMetadata
from app.services import vector_tiles

HALF = 2_000_000.0  # raster covers +-2000 km around (0, 0)


def _write_raster(
    path: Path,
    data: np.ndarray,
    *,
    nodata: float | None = None,
    stats: tuple[float, float] | None = None,
) -> Path:
    count, height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype=data.dtype,
        crs="EPSG:3857",
        transform=from_bounds(-HALF, -HALF, HALF, HALF, width, height),
        nodata=nodata,
    ) as dst:
        dst.write(data)
        if stats is not None:
            for b in range(1, count + 1):
                dst.update_tags(
                    b, STATISTICS_MINIMUM=stats[0], STATISTICS_MAXIMUM=stats[1]
                )
    return path


@pytest.fixture
def add_raster(
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
) -> Callable[[Path], None]:
    def _add(path: Path) -> None:
        repo.add(
            make_layer(
                id="r",
                provider="cog",
                table_name=None,
                geom_type="raster",
                bbox=(-HALF, -HALF, HALF, HALF),
                local_path=str(path),
            )
        )

    return _add


def _png(resp: Any) -> np.ndarray:
    """Decode a PNG tile response into a ``(bands, rows, cols)`` array."""
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "image/png"
    assert "max-age" in resp.headers["cache-control"]
    with MemoryFile(resp.content) as mem, mem.open() as src:
        assert src.driver == "PNG"
        return src.read()


# --- vector -----------------------------------------------------------------


def test_vector_tile(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple] = []

    def _render(_pool: object, table: str, z: int, x: int, y: int) -> bytes:
        calls.append((table, z, x, y))
        return b"\x1a\x05mvt"

    monkeypatch.setattr(vector_tiles, "render_mvt", _render)
    repo.add(make_layer(id="v", table_name="vec_v"))

    resp = client.get("/tiles/vector/v/3/2/5.pbf")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == tiles.MVT_MEDIA_TYPE
    assert resp.content == b"\x1a\x05mvt"
    assert calls == [("vec_v", 3, 2, 5)]


def test_vector_tile_empty_is_204(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vector_tiles, "render_mvt", lambda *_a: b"")
    repo.add(make_layer(id="v"))
    resp = client.get("/tiles/vector/v/0/0/0.pbf")
    assert resp.status_code == 204
    assert "max-age" in resp.headers["cache-control"]


def test_vector_tile_unknown_or_wrong_provider(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
) -> None:
    repo.add(make_layer(id="r", provider="cog", table_name=None, local_path="/x"))
    assert client.get("/tiles/vector/nope/0/0/0.pbf").status_code == 404
    assert client.get("/tiles/vector/r/0/0/0.pbf").status_code == 404


def test_vector_tile_missing_table_is_404(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _render(*_a: object) -> bytes:
        raise pg_errors.UndefinedTable("relation does not exist")

    monkeypatch.setattr(vector_tiles, "render_mvt", _render)
    repo.add(make_layer(id="v"))
    resp = client.get("/tiles/vector/v/0/0/0.pbf")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Layer data not found"


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/tiles/vector/v/1/2/0.pbf", 400),  # x >= 2^z
        ("/tiles/vector/v/1/0/2.pbf", 400),  # y >= 2^z
        ("/tiles/vector/v/25/0/0.pbf", 422),  # zoom too deep
        ("/tiles/vector/v/-1/0/0.pbf", 422),
        ("/tiles/raster/r/2/4/0.png", 400),
        ("/tiles/raster/r/2/0/-1.png", 422),
    ],
)
def test_tile_index_validation(client: TestClient, path: str, status: int) -> None:
    assert client.get(path).status_code == status


# --- raster -----------------------------------------------------------------


def test_raster_tile_rgb(
    client: TestClient, add_raster: Callable[[Path], None], tmp_path: Path
) -> None:
    data = np.full((3, 64, 64), 200, dtype="uint8")
    add_raster(_write_raster(tmp_path / "rgb.tif", data))
    img = _png(client.get("/tiles/raster/r/0/0/0.png"))
    assert img.shape == (4, tiles.TILE_SIZE, tiles.TILE_SIZE)  # RGB + alpha
    assert tuple(img[:, 128, 128]) == (200, 200, 200, 255)
    assert img[3, 0, 0] == 0  # outside the raster -> transparent


def test_raster_tile_rescales_non_uint8(
    client: TestClient, add_raster: Callable[[Path], None], tmp_path: Path
) -> None:
    data = np.full((1, 64, 64), 1500, dtype="uint16")
    add_raster(_write_raster(tmp_path / "dem.tif", data, nodata=0, stats=(1000, 2000)))
    img = _png(client.get("/tiles/raster/r/0/0/0.png"))
    assert img.shape[0] == 2  # gray + alpha
    assert img[0, 128, 128] == pytest.approx(127, abs=2)
    assert img[1, 128, 128] == 255


def test_raster_tile_outside_bounds_is_transparent(
    client: TestClient, add_raster: Callable[[Path], None], tmp_path: Path
) -> None:
    data = np.full((1, 16, 16), 10, dtype="uint8")
    add_raster(_write_raster(tmp_path / "small.tif", data, nodata=0))
    img = _png(client.get("/tiles/raster/r/10/0/0.png"))
    assert img[-1].max() == 0


def test_raster_tile_unknown_layer(client: TestClient) -> None:
    assert client.get("/tiles/raster/nope/0/0/0.png").status_code == 404
