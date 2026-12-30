/**
 * Files that the backend accepts.
 *
 * @module
 */

/** Must match the backend `MAX_UPLOAD_SIZE_BYTES` (default 512 MB). */
export const MAX_FILE_SIZE = 512 * 1024 * 1024;

// Keep in sync with backend app/services/ingestion.py.

/** Vector files. */
export const VECTOR_EXTENSIONS = [
  ".geojson",
  ".json",
  ".gpkg",
  ".fgb",
  ".kml",
  ".kmz",
  ".gml",
  ".gpx",
  ".dxf",
  ".shp",
  ".zip", // e.g. a zipped Shapefile (.shp + .shx + .dbf + .prj)
];

/** Raster files. */
export const RASTER_EXTENSIONS = [".tif", ".tiff", ".geotiff", ".img", ".jp2"];

/** Tables without geometry. */
export const TABLE_EXTENSIONS = [".csv", ".xlsx", ".ods", ".dbf"];

/** Models from the training tools. Keep in sync with mapviewer/files.py. */
export const MODEL_EXTENSIONS = [".mvmodel"];

/** Point clouds. Keep in sync with mapviewer/files.py. */
export const POINT_CLOUD_EXTENSIONS = [".las", ".laz"];
