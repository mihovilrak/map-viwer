"""Map viewer backend.

FastAPI service that ingests vector and raster datasets, stores vectors in
PostGIS and rasters as Cloud Optimized GeoTIFFs in their own coordinate system,
and serves them in EPSG:3857 as Mapbox Vector Tiles (``ST_AsMVT``) and PNG
tiles (rio-tiler).
"""

import importlib.metadata

try:
    __version__ = importlib.metadata.version("map-viewer-backend")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"
