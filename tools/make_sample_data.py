#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "rasterio>=1.4"]
# ///
"""Regenerate the demo datasets in ``backend/sample-data/``.

All data is set in Croatia so the samples overlap on the map. Vector
geometries are hand-traced approximations, the rasters are synthetic: good
enough for a demo, not for navigation.

Writes:

* ``points_wgs84.geojson``: cities (EPSG:4326).
* ``lines_utm33n.geojson``: motorways (EPSG:32633).
* ``polygons_3857.geojson``: national parks (EPSG:3857).
* ``testdata/sample.tif``: Float32 elevation model of the Velebit area in
  HTRS96/TM (EPSG:3765), nodata over the sea.
* ``testdata/sample_cog.tif``: paletted land-cover COG around Zagreb
  (EPSG:32633).
* ``testdata/sample.geojson``, ``testdata/sample.gpkg``,
  ``testdata/sample_shapefile.zip`` (and the unzipped
  ``testdata/sample_shapefile/``): airports (EPSG:4326, layer ``airports``),
  one file per vector input format. GeoPackage and Shapefile are written with
  ``ogr2ogr``, so GDAL's command-line tools must be installed.

Usage::

    uv run tools/make_sample_data.py
"""

from __future__ import annotations

import itertools
import json
import math
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.shutil import copy as rio_copy
from rasterio.transform import from_origin
from rasterio.warp import transform as warp

OUT = Path(__file__).resolve().parent.parent / "backend" / "sample-data"
WGS84 = CRS.from_epsg(4326)

# name, county, population (2021 census), lon, lat
CITIES = [
    ("Zagreb", "City of Zagreb", 767131, 15.9819, 45.8150),
    ("Split", "Split-Dalmatia", 160577, 16.4402, 43.5081),
    ("Rijeka", "Primorje-Gorski Kotar", 107964, 14.4422, 45.3271),
    ("Osijek", "Osijek-Baranja", 96313, 18.6955, 45.5550),
    ("Zadar", "Zadar", 70779, 15.2314, 44.1194),
    ("Pula", "Istria", 52220, 13.8496, 44.8666),
    ("Slavonski Brod", "Brod-Posavina", 49891, 18.0158, 45.1603),
    ("Karlovac", "Karlovac", 49377, 15.5553, 45.4929),
    ("Varaždin", "Varaždin", 43782, 16.3366, 46.3057),
    ("Šibenik", "Šibenik-Knin", 42599, 15.8952, 43.7350),
    ("Sisak", "Sisak-Moslavina", 40185, 16.3783, 45.4872),
    ("Dubrovnik", "Dubrovnik-Neretva", 41562, 18.0944, 42.6507),
    ("Gospić", "Lika-Senj", 11502, 15.3747, 44.5461),
]

# ref, name, vertices (lon, lat)
# fmt: off
MOTORWAYS = [
    (
        "A1",
        "Zagreb - Split - Ploče",
        [
            (15.87, 45.77), (15.55, 45.47), (15.28, 45.41), (15.22, 45.27),
            (15.13, 44.99), (15.38, 44.55), (15.68, 44.30), (15.48, 44.20),
            (15.33, 44.10), (15.62, 44.03), (15.92, 43.75), (16.24, 43.59),
            (16.58, 43.58), (16.93, 43.45), (17.47, 43.07),
        ],
    ),
    (
        "A2",
        "Zagreb - Macelj",
        [(15.94, 45.85), (15.91, 46.02), (15.87, 46.16), (15.78, 46.25)],
    ),
    (
        "A3",
        "Bregana - Zagreb - Lipovac",
        [
            (15.68, 45.84), (15.87, 45.77), (16.10, 45.81), (16.78, 45.47),
            (16.98, 45.34), (17.38, 45.25), (18.01, 45.17), (18.48, 45.15),
            (18.70, 45.08), (19.08, 45.05),
        ],
    ),
    (
        "A4",
        "Zagreb - Goričan",
        [(16.10, 45.81), (16.34, 46.28), (16.68, 46.39)],
    ),
    (
        "A6",
        "Bosiljevo - Rijeka",
        [
            (15.28, 45.41), (15.07, 45.37), (14.80, 45.40), (14.48, 45.36),
            (14.46, 45.34),
        ],
    ),
]

# fmt: on

# name, established, area km², centre lon/lat, aspect (y/x), rotation deg
PARKS = [
    ("Plitvice Lakes", 1949, 296.85, 15.60, 44.88, 1.4, 20),
    ("Paklenica", 1949, 95.0, 15.47, 44.36, 1.3, -30),
    ("Risnjak", 1953, 63.5, 14.62, 45.43, 0.8, 0),
    ("Mljet", 1960, 54.0, 17.52, 42.76, 0.25, 15),
    ("Kornati", 1980, 217.0, 15.31, 43.81, 0.45, -35),
    ("Brijuni", 1983, 33.9, 13.76, 44.92, 1.5, 10),
    ("Krka", 1985, 109.0, 15.97, 43.87, 2.2, -25),
    ("Northern Velebit", 1999, 109.0, 15.00, 44.76, 1.8, -40),
]


def _project(coords: list[tuple[float, float]], epsg: int) -> list[list[float]]:
    xs, ys = warp(WGS84, CRS.from_epsg(epsg), *zip(*coords, strict=True))
    return [[round(x, 2), round(y, 2)] for x, y in zip(xs, ys, strict=True)]


def _collection(features: list[dict], epsg: int | None) -> dict:
    fc: dict = {"type": "FeatureCollection"}
    if epsg is not None:
        fc["crs"] = {
            "type": "name",
            "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"},
        }
    fc["features"] = features
    return fc


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf-8")


def _haversine_km(coords: list[tuple[float, float]]) -> float:
    total = 0.0
    for (lon1, lat1), (lon2, lat2) in itertools.pairwise(coords):
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp, dl = p2 - p1, math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        total += 2 * 6371.0 * math.asin(math.sqrt(a))
    return total


def points() -> None:
    features = [
        {
            "type": "Feature",
            "properties": {
                "name": name,
                "county": county,
                "population": pop,
                "capital": name == "Zagreb",
            },
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
        }
        for name, county, pop, lon, lat in CITIES
    ]
    _write_json(OUT / "points_wgs84.geojson", _collection(features, None))


# (name, IATA, kind, runway length in m, lon, lat); approximate.
AIRPORTS = [
    ("Zagreb Franjo Tuđman", "ZAG", "international", 3252, 16.0688, 45.7429),
    ("Split", "SPU", "international", 2550, 16.2980, 43.5389),
    ("Dubrovnik", "DBV", "international", 3300, 18.2682, 42.5614),
    ("Zadar", "ZAD", "international", 2500, 15.3467, 44.1083),
    ("Pula", "PUY", "international", 2950, 13.9222, 44.8935),
    ("Rijeka", "RJK", "international", 2500, 14.5703, 45.2169),
    ("Osijek", "OSI", "international", 2500, 18.8102, 45.4627),
    ("Brač", "BWK", "regional", 1760, 16.6797, 43.2857),
    ("Mali Lošinj", "LSZ", "regional", 900, 14.3931, 44.5658),
]


def airports() -> None:
    """Airports in every supported vector container (layer ``airports``)."""
    features = [
        {
            "type": "Feature",
            "properties": {
                "name": name,
                "iata": iata,
                "kind": kind,
                "runway_m": runway,
            },
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
        }
        for name, iata, kind, runway, lon, lat in AIRPORTS
    ]
    collection = {"name": "airports", **_collection(features, None)}
    geojson = OUT / "testdata" / "sample.geojson"
    _write_json(geojson, collection)

    gpkg = OUT / "testdata" / "sample.gpkg"
    gpkg.unlink(missing_ok=True)
    ogr = ["ogr2ogr", "-q", "-nln", "airports"]
    subprocess.run([*ogr, "-f", "GPKG", str(gpkg), str(geojson)], check=True)

    shp_dir = OUT / "testdata" / "sample_shapefile"
    shutil.rmtree(shp_dir, ignore_errors=True)
    shp_dir.mkdir()
    subprocess.run(
        [
            *ogr,
            "-f",
            "ESRI Shapefile",
            "-lco",
            "ENCODING=UTF-8",
            str(shp_dir),
            str(geojson),
        ],
        check=True,
    )
    with zipfile.ZipFile(
        OUT / "testdata" / "sample_shapefile.zip", "w", zipfile.ZIP_DEFLATED
    ) as zf:
        for part in sorted(shp_dir.iterdir()):
            zf.write(part, part.name)


def lines() -> None:
    features = [
        {
            "type": "Feature",
            "properties": {
                "ref": ref,
                "name": name,
                "length_km": round(_haversine_km(coords), 1),
            },
            "geometry": {"type": "LineString", "coordinates": _project(coords, 32633)},
        }
        for ref, name, coords in MOTORWAYS
    ]
    _write_json(OUT / "lines_utm33n.geojson", _collection(features, 32633))


def _outline(
    lon: float, lat: float, area_km2: float, aspect: float, rot: float, seed: int
) -> list[tuple[float, float]]:
    """Irregular closed ring of roughly ``area_km2`` around a centre point."""
    rng = np.random.default_rng(seed)
    r = math.sqrt(area_km2 / (math.pi * aspect))  # semi-axis along x, km
    theta = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    wobble = (
        1 + 0.15 * np.sin(3 * theta + rng.uniform(0, 6)) + rng.uniform(-0.06, 0.06, 24)
    )
    x = r * np.cos(theta) * wobble
    y = r * aspect * np.sin(theta) * wobble
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    xr, yr = x * c - y * s, x * s + y * c
    km_per_deg_lon = 111.32 * math.cos(math.radians(lat))
    ring = [
        (lon + dx / km_per_deg_lon, lat + dy / 110.57)
        for dx, dy in zip(xr, yr, strict=True)
    ]
    return [*ring, ring[0]]


def polygons() -> None:
    features = [
        {
            "type": "Feature",
            "properties": {"name": name, "established": year, "area_km2": area},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    _project(_outline(lon, lat, area, aspect, rot, seed), 3857)
                ],
            },
        }
        for seed, (name, year, area, lon, lat, aspect, rot) in enumerate(PARKS)
    ]
    _write_json(OUT / "polygons_3857.geojson", _collection(features, 3857))


def _noise(shape: tuple[int, int], seed: int, power: float) -> np.ndarray:
    """Smooth fractal noise in [0, 1] via a 1/f^power spectrum."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    spectrum = (rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)) / f**power
    spectrum[0, 0] = 0
    field = np.fft.irfft2(spectrum, s=shape)
    return (field - field.min()) / (field.max() - field.min())


def dem() -> None:
    """Synthetic Velebit-style DEM: a ridge parallel to the coast."""
    size, res = 400, 250.0  # 100 km x 100 km
    cx, cy = warp(WGS84, CRS.from_epsg(3765), [15.25], [44.6])
    west, north = cx[0] - size * res / 2, cy[0] + size * res / 2
    rows, cols = np.mgrid[0:size, 0:size].astype("float64") / size
    # Coast runs NW-SE with the sea to the south-west; ``inland`` is the
    # distance from the shore (negative = sea).
    inland = (cols - rows) / math.sqrt(2) + 0.12 + 0.06 * _noise((size, size), 7, 2.2)
    rough = _noise((size, size), 3, 1.6)
    ridge = np.exp(-(((inland - 0.2) / (0.08 + 0.05 * rough)) ** 2))
    elevation = (
        ridge * (700 + 800 * rough)  # the Velebit ridge
        + 650 * (1 - np.exp(-np.clip(inland, 0, None) / 0.08))  # Lika plateau
        + 250 * _noise((size, size), 9, 1.4) * np.clip(inland / 0.05, 0, 1)
    ).astype("float32")
    elevation[inland <= 0] = -9999.0
    profile = {
        "driver": "GTiff",
        "width": size,
        "height": size,
        "count": 1,
        "dtype": "float32",
        "crs": CRS.from_epsg(3765),
        "transform": from_origin(west, north, res, res),
        "nodata": -9999.0,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
    }
    with rasterio.open(OUT / "testdata" / "sample.tif", "w", **profile) as dst:
        dst.write(elevation, 1)
        dst.update_tags(1, units="metres", description="synthetic elevation")


LAND_COVER = {
    1: ("Water", (37, 99, 235, 255)),
    2: ("Forest", (22, 101, 52, 255)),
    3: ("Grassland", (163, 205, 97, 255)),
    4: ("Cropland", (234, 196, 83, 255)),
    5: ("Urban", (220, 38, 38, 255)),
}


def land_cover() -> None:
    """Paletted land-cover COG centred on Zagreb."""
    size, res = 512, 100.0  # 51.2 km
    cx, cy = warp(WGS84, CRS.from_epsg(32633), [15.98], [45.80])
    west, north = cx[0] - size * res / 2, cy[0] + size * res / 2
    rows, cols = np.mgrid[0:size, 0:size].astype("float64") / size
    relief = _noise((size, size), 11, 2.4)
    moisture = _noise((size, size), 5, 2.0)
    classes = np.full((size, size), 4, dtype="uint8")  # cropland
    classes[moisture > 0.62] = 3
    classes[relief > 0.6] = 2
    # The Sava: a meandering river through the middle.
    river_y = 0.55 + 0.04 * np.sin(cols * 14) + 0.02 * np.sin(cols * 37)
    classes[np.abs(rows - river_y) < 0.006] = 1
    # City: a blob north of the river.
    blur = _noise((size, size), 13, 2.0)
    city = np.hypot((cols - 0.5) / 1.6, rows - 0.47) + 0.12 * blur
    classes[(city < 0.17) & (classes != 1)] = 5
    tmp = OUT / "testdata" / "_land_cover.tif"
    profile = {
        "driver": "GTiff",
        "width": size,
        "height": size,
        "count": 1,
        "dtype": "uint8",
        "crs": CRS.from_epsg(32633),
        "transform": from_origin(west, north, res, res),
        "nodata": 0,
    }
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(classes, 1)
        dst.write_colormap(1, {k: rgba for k, (_, rgba) in LAND_COVER.items()})
        names = {f"class_{k}": name for k, (name, _) in LAND_COVER.items()}
        dst.update_tags(1, **names)
    try:
        rio_copy(
            tmp,
            OUT / "testdata" / "sample_cog.tif",
            driver="COG",
            compress="DEFLATE",
            overview_resampling="nearest",
        )
    finally:
        tmp.unlink()


def main() -> None:
    points()
    lines()
    polygons()
    dem()
    land_cover()
    airports()
    for path in sorted(OUT.rglob("*")):
        if path.suffix in {
            ".geojson",
            ".tif",
            ".gpkg",
            ".zip",
        } and path.parent.name in {
            "sample-data",
            "testdata",
        }:
            print(f"{path.relative_to(OUT)}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
