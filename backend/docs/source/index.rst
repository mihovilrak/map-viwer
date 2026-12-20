Map Viewer Backend
==================

FastAPI service that ingests vector and raster data, stores vectors in
PostGIS and rasters as Cloud Optimized GeoTIFFs, and serves Mapbox Vector
Tiles (``ST_AsMVT``) and PNG raster tiles (rio-tiler).

The interactive OpenAPI reference is served by the running app at
``/docs`` (Swagger UI) and ``/redoc``.

.. toctree::
   :maxdepth: 2
   :caption: Guide

   README

.. toctree::
   :maxdepth: 2
   :caption: API reference

   modules
