"""Point cloud files for the tests, written with laspy and not with the tools."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import laspy
import numpy as np
import pyproj
import rasterio
from laspy.header import GpsTimeType, Version
from mapviewer import File, Raster, RunContext
from mapviewer.library import _point_clouds as pc
from mapviewer.postgis import Workspace

Numbers = np.ndarray[Any, np.dtype[Any]]


def save_cloud(
    path: Path,
    xyz: Any,
    *,
    point_format: int = 6,
    crs: Any = 32633,
    keys: bool = False,
    scales: Sequence[float] = (0.01, 0.01, 0.01),
    offsets: Sequence[float] = (0.0, 0.0, 0.0),
    extra: Mapping[str, Any] | None = None,
    version: str | None = None,
    records: Sequence[laspy.VLR] = (),
    **fields: Any,
) -> File:
    """Write a point cloud; the extension of the path says which kind.

    Args:
        path: Where to write it.
        xyz: Coordinates, one row for each point.
        point_format: The point format.
        crs: Anything that pyproj reads; ``None`` for no system.
        keys: Write the system as GeoTIFF keys and not as text.
        scales: Size of a step of the coordinates.
        offsets: Added to the coordinates.
        extra: Extra fields; the type is that of the array.
        version: Version of the LAS format.
        records: More records.
        fields: Values of other fields, for all points or each of them.
    """
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    chosen = None if version is None else Version.from_str(version)
    header = laspy.LasHeader(point_format=point_format, version=chosen)
    header.scales, header.offsets = np.array(scales), np.array(offsets)
    header.global_encoding.gps_time_type = GpsTimeType.STANDARD
    if crs is not None:
        system = pyproj.CRS.from_user_input(crs)
        if keys:
            header.vlrs.extend(
                laspy.vlrs.geotiff.create_geotiff_projection_vlrs(system)
            )
        else:
            text = system.to_wkt("WKT1_GDAL").encode() + b"\0"
            header.vlrs.append(laspy.VLR("LASF_Projection", 2112, "", text))
            header.global_encoding.wkt = True
    header.vlrs.extend(records)
    values = {name: np.asarray(value) for name, value in (extra or {}).items()}
    for name, value in values.items():
        header.add_extra_dim(laspy.ExtraBytesParams(name, value.dtype.str[1:]))
    las = laspy.LasData(header)
    las.points = laspy.ScaleAwarePointRecord.zeros(len(xyz), header=header)
    for name, column in zip("XYZ", (xyz - header.offsets).T, strict=True):
        stored = np.rint(column / header.scales["XYZ".index(name)])
        assert not (np.abs(stored) >= 2**31).any(), "choose other scales or offsets"
        las.points.array[name] = stored
    for name, value in {**fields, **values}.items():
        las[name] = np.broadcast_to(value, len(xyz))
    las.write(str(path), laz_backend=laspy.LazBackend.Lazrs)
    return File(path, path.name)


def read_cloud(file: File) -> laspy.LasData:
    """Read a point cloud with laspy."""
    return laspy.read(file.path, laz_backend=laspy.LazBackend.Lazrs)


def coordinates(file: File) -> Numbers:
    """Return the coordinates in a file."""
    las = read_cloud(file)
    return np.column_stack([las.x, las.y, las.z])


def field(file: File, name: str) -> list[Any]:
    """Return the values of a field in a file."""
    return np.asarray(read_cloud(file)[name]).tolist()


def everything(file: File, context: RunContext | None = None) -> dict[str, Numbers]:
    """Return all usable fields, as the tools see them."""
    cloud = pc.open_cloud(file)
    parts = list(cloud.chunks(context or RunContext()))
    names = [name for name, f in cloud.fields.items() if f.type]
    return {n: np.concatenate([p[n] for p in parts]) for n in names} if parts else {}


def file_context(tmp_path: Path) -> RunContext:
    """Return the context of a run with a folder for files, but without a database."""
    folder = tmp_path / "run"
    folder.mkdir()
    return RunContext(resources={"workspace": Workspace(cast(Any, None), folder)})


def warnings_of(context: RunContext) -> str:
    """Return all warnings of a run."""
    return " ".join(e.message for e in context.entries if e.level == "warning")


def save_raster(
    path: Path, cells: Any, *, crs: Any, west: float, north: float, size: float
) -> Raster:
    """Write a raster; NaN means no data in rasters with decimal numbers."""
    bands = np.asarray(cells)
    bands = bands[None] if bands.ndim == 2 else bands
    kind = bands.dtype.kind
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=bands.shape[1],
        width=bands.shape[2],
        count=len(bands),
        dtype=bands.dtype,
        crs=crs,
        transform=rasterio.Affine(size, 0, west, 0, -size, north),
        nodata=np.nan if kind == "f" else None,
        # Otherwise, the fourth band would be taken as transparency.
        alpha="UNSPECIFIED",
    ) as dataset:
        dataset.write(bands)
    return Raster(path, path.stem)


def read_raster(raster: Raster, band: int = 1) -> tuple[Numbers, tuple[float, ...]]:
    """Return the cells, with NaN for no data, and west, south, east and north."""
    with rasterio.open(raster.path) as dataset:
        cells = dataset.read(band, masked=True).astype(float).filled(np.nan)
        return cells, tuple(dataset.bounds)
