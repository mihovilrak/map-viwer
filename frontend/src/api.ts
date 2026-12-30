/**
 * Typed client for the map viewer backend.
 *
 * All requests go through this module so the base URL, response types and
 * error formatting live in one place.
 *
 * @module api
 */

import axios, { type AxiosProgressEvent } from "axios";

/** `[minx, miny, maxx, maxy]`. */
export type BBox = [number, number, number, number];

/**
 * Public layer metadata as returned by `GET /api/layers`.
 *
 * @public
 */
export type LayerMetadata = {
  /** Unique identifier (used in tile URLs). */
  id: string;
  /** Human-readable display name. */
  name: string;
  /** Original upload filename. */
  source?: string;
  /**
   * `postgis` = vector tiles (MVT), `cog` = raster tiles (PNG), `table` =
   * rows without geometry, which are not on the map.
   */
  provider: "postgis" | "cog" | "table";
  /** Geometry type of vector layers, e.g. `MultiPolygon`. */
  geom_type?: string | null;
  /** EPSG code the data is stored in; `null` if it has none. */
  srid?: number | null;
  /** Extent in Web Mercator (EPSG:3857). */
  bbox?: BBox | null;
  /** Extent in WGS84 (EPSG:4326) as `[west, south, east, north]`. */
  bbox_lonlat?: BBox | null;
  /** ISO 8601 creation timestamp. */
  created_at?: string;
  /** Goes up whenever the layer's data changes; part of tile URLs. */
  data_version: number;
};

/**
 * Colour ramps the backend can draw a single-band raster with
 * (`?colormap=` on raster tiles and legends).
 */
export const COLOR_RAMPS = [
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
] as const;

/** A named colour ramp, see {@link COLOR_RAMPS}. */
export type ColorRamp = (typeof COLOR_RAMPS)[number];

/** One legend row: a band, palette class or ramp stop and its colour. */
export type LegendEntry = {
  value: number;
  /** CSS colour, `#rrggbb`. */
  color: string;
  label: string;
};

/**
 * How a raster layer's tiles are coloured (`GET /api/layers/{id}/legend`).
 *
 * - `rgb`: one entry per displayed band
 * - `palette`: one entry per class present in the data
 * - `continuous`: colour stops from `min` to `max`
 */
export type RasterLegend = {
  kind: "rgb" | "palette" | "continuous";
  entries: LegendEntry[];
  min?: number | null;
  max?: number | null;
};

/** The value of one raster band at a point. */
export type PixelValue = {
  /** 1-based band index. */
  band: number;
  /** `null` where the pixel is nodata. */
  value: number | null;
  /** Class name from the raster's palette, if any. */
  label: string | null;
};

/** Response of `POST /api/layers/upload` (HTTP 202). */
export type UploadAccepted = {
  job_id: string;
  upload_id: string;
  filename: string;
  status: string;
};

/** Ingestion job state from `GET /api/layers/jobs/{job_id}`. */
export type Job = {
  job_id: string;
  status: "pending" | "processing" | "completed" | "failed";
  filename: string;
  kind: "vector" | "raster" | "table";
  layer_name: string;
  error?: string | null;
  layer?: LayerMetadata | null;
};

/**
 * Backend base URL.
 *
 * `VITE_API_BASE_URL` overrides it; otherwise the app's own origin is used
 * (the Vite dev server and nginx both proxy `/api` and `/tiles`).
 */
export const apiBase: string = (
  (import.meta.env["VITE_API_BASE_URL"] as string | undefined) ||
  window.location.origin
).replace(/\/+$/, "");

/** Name of the single layer inside every vector tile (`source-layer`). */
export const MVT_SOURCE_LAYER = "layer";

/**
 * XYZ template for a vector layer's tiles.
 *
 * Tiles are cached for a day, so the version keeps changed layers fresh.
 *
 * @param version - The layer's `data_version`.
 */
export const vectorTileUrl = (id: string, version: number): string =>
  `${apiBase}/tiles/vector/${encodeURIComponent(id)}/{z}/{x}/{y}.pbf?v=${version}`;

/**
 * XYZ template for a raster layer's tiles.
 *
 * @param colormap - Colour ramp for single-band rasters without a palette.
 * @param version - The layer's `data_version`, if it can have changed. Like
 *   for vector layers, it keeps cached tiles fresh.
 */
export const rasterTileUrl = (
  id: string,
  colormap?: ColorRamp | null,
  version = 1,
): string => {
  const query = [
    colormap && `colormap=${colormap}`,
    version > 1 && `v=${version}`,
  ].filter(Boolean);
  return (
    `${apiBase}/tiles/raster/${encodeURIComponent(id)}/{z}/{x}/{y}.png` +
    (query.length > 0 ? `?${query.join("&")}` : "")
  );
};

/** Fetch all layers, oldest first. */
export async function listLayers(): Promise<LayerMetadata[]> {
  const resp = await axios.get<LayerMetadata[]>(`${apiBase}/api/layers`);
  return resp.data;
}

/**
 * Fetch the legend of a raster layer.
 *
 * @param colormap - The ramp the tiles are drawn with, if any.
 */
export async function getLegend(
  id: string,
  colormap?: ColorRamp | null,
): Promise<RasterLegend> {
  const resp = await axios.get<RasterLegend>(
    `${apiBase}/api/layers/${encodeURIComponent(id)}/legend`,
    colormap ? { params: { colormap } } : undefined,
  );
  return resp.data;
}

/**
 * Fetch a raster layer's band values at a WGS84 point (identify).
 *
 * @returns One entry per band; empty when the point is outside the raster.
 */
export async function getPixelValues(
  id: string,
  lon: number,
  lat: number,
): Promise<PixelValue[]> {
  const resp = await axios.get<{ values: PixelValue[] }>(
    `${apiBase}/api/layers/${encodeURIComponent(id)}/value`,
    { params: { lon, lat } },
  );
  return resp.data.values;
}

/** Delete a layer and its stored data. */
export async function deleteLayer(id: string): Promise<void> {
  await axios.delete(`${apiBase}/api/layers/${encodeURIComponent(id)}`);
}

/**
 * Upload a file and start ingestion.
 *
 * @param file - File to upload.
 * @param layerName - Optional display name (defaults to the filename).
 * @param onProgress - Upload progress callback, 0-100.
 */
export async function uploadLayer(
  file: File,
  layerName?: string,
  onProgress?: (percent: number) => void,
): Promise<UploadAccepted> {
  const form = new FormData();
  form.append("file", file);
  if (layerName) {
    form.append("layer_name", layerName);
  }
  const resp = await axios.post<UploadAccepted>(
    `${apiBase}/api/layers/upload`,
    form,
    {
      onUploadProgress: (e: AxiosProgressEvent) => {
        if (onProgress && e.total) {
          onProgress(Math.round((e.loaded * 100) / e.total));
        }
      },
    },
  );
  return resp.data;
}

/** Fetch the state of an ingestion job. */
export async function getJob(jobId: string): Promise<Job> {
  const resp = await axios.get<Job>(
    `${apiBase}/api/layers/jobs/${encodeURIComponent(jobId)}`,
  );
  return resp.data;
}

/** Column types that can be added to a vector layer. */
export type FieldType =
  "text" | "integer" | "decimal" | "boolean" | "date" | "datetime";

/** One attribute column of a vector layer. */
export type LayerField = {
  name: string;
  /** PostgreSQL type, e.g. `character varying`. */
  type: string;
  /** How the values behave in expressions. */
  kind: "text" | "number" | "date" | "datetime" | "boolean" | "other";
};

/** What to show in the attribute table (`POST /api/layers/{id}/rows`). */
export type RowsQuery = {
  /** Expression that rows must match. */
  filter?: string | null;
  /** Field to sort by; `fid` when empty. */
  sort?: string | null;
  descending?: boolean;
  /** Selected feature ids, needed by the two options below. */
  selected?: number[];
  only_selected?: boolean;
  selected_first?: boolean;
  offset?: number;
  limit?: number;
};

/** One table row; `values` are in the order of {@link RowsPage.fields}. */
export type AttributeRow = { fid: number; values: unknown[] };

/** One page of the attribute table. */
export type RowsPage = {
  /** Features in the layer. */
  total: number;
  /** Rows matching the query. */
  matched: number;
  fields: LayerField[];
  rows: AttributeRow[];
};

/** A field calculator run (`POST /api/layers/{id}/calculate`). */
export type CalculateRequest = {
  field: string;
  expression: string;
  /** Create the field with this type; leave out to update an existing one. */
  new_type?: FieldType | null;
  /** Only change these features; all when left out. */
  fids?: number[] | null;
  /** Only evaluate the first row, write nothing. */
  preview?: boolean;
};

/** Result of {@link calculateField}. */
export type CalculateResult = {
  layer: LayerMetadata;
  /** Number of changed rows. */
  updated: number;
  preview_fid: number | null;
  preview_value: unknown;
};

const postToLayer = async <T>(
  id: string,
  path: string,
  body: object,
): Promise<T> => {
  const resp = await axios.post<T>(
    `${apiBase}/api/layers/${encodeURIComponent(id)}/${path}`,
    body,
  );
  return resp.data;
};

/** Fetch one page of a vector layer's attribute table. */
export const getRows = (id: string, query: RowsQuery): Promise<RowsPage> =>
  postToLayer(id, "rows", query);

/**
 * Find features by expression.
 *
 * @param query - `expression` and `filter` must both match. With `invert`
 * (the current selection), matching features are flipped in it.
 * @returns Feature ids.
 */
export async function selectFeatures(
  id: string,
  query: { expression?: string; filter?: string | null; invert?: number[] },
): Promise<number[]> {
  const data = await postToLayer<{ fids: number[] }>(id, "select", query);
  return data.fids;
}

/** Extent of some features in EPSG:3857, or `null` without geometries. */
export async function getSelectionBBox(
  id: string,
  fids: number[],
): Promise<BBox | null> {
  const data = await postToLayer<{ bbox: BBox | null }>(id, "selection/bbox", {
    fids,
  });
  return data.bbox;
}

/** Add an empty field to a vector layer. */
export const addField = (
  id: string,
  name: string,
  type: FieldType,
): Promise<LayerMetadata> => postToLayer(id, "fields", { name, type });

/** Delete fields and their values from a vector layer. */
export const deleteFields = (
  id: string,
  names: string[],
): Promise<LayerMetadata> => postToLayer(id, "fields/delete", { names });

/** Rename a field of a vector layer. */
export const renameField = (
  id: string,
  name: string,
  newName: string,
): Promise<LayerMetadata> =>
  postToLayer(id, "fields/rename", { name, new_name: newName });

/** Result of {@link setCell}. */
export type CellResult = {
  layer: LayerMetadata;
  /** The value as it was stored. */
  value: unknown;
};

/**
 * Write a single value of a vector layer.
 *
 * @param value - Value as text, converted to the field's type; `null` clears it.
 */
export const setCell = (
  id: string,
  fid: number,
  field: string,
  value: string | null,
): Promise<CellResult> => postToLayer(id, "cell", { fid, field, value });

/**
 * Export rows of the attribute table as CSV.
 *
 * @param query - Filter and order; `offset` and `limit` are ignored.
 */
export async function exportCsv(id: string, query: RowsQuery): Promise<Blob> {
  try {
    const resp = await axios.post<Blob>(
      `${apiBase}/api/layers/${encodeURIComponent(id)}/export`,
      query,
      { responseType: "blob" },
    );
    return resp.data;
  } catch (err: unknown) {
    // Errors arrive as a blob too; unpack them for `errorMessage`.
    if (axios.isAxiosError(err) && err.response?.data instanceof Blob) {
      const text = await err.response.data.text();
      try {
        err.response.data = JSON.parse(text);
      } catch {
        // Not JSON, e.g. an error page of the proxy.
      }
    }
    throw err;
  }
}

/** Run or preview the field calculator. */
export const calculateField = (
  id: string,
  request: CalculateRequest,
): Promise<CalculateResult> => postToLayer(id, "calculate", request);

/** One coordinate pair, or triple on 3D layers, in EPSG:3857. */
export type Position = number[];

/** Geometry types that can be edited, as GeoJSON in EPSG:3857. */
export type EditGeometry =
  | { type: "Point"; coordinates: Position }
  | { type: "MultiPoint" | "LineString"; coordinates: Position[] }
  | { type: "MultiLineString" | "Polygon"; coordinates: Position[][] }
  | { type: "MultiPolygon"; coordinates: Position[][][] };

/** A stored feature. `hash` identifies the geometry that was loaded. */
export type StoredFeature = {
  fid: number;
  hash: string;
  geometry: EditGeometry;
};

/** Features by view or by id. */
export type FeatureQuery = { bbox: BBox } | { fids: number[] };

/** Answer to a feature query. Nothing is returned above the limit. */
export type FeaturePage = { features: StoredFeature[]; truncated: boolean };

/** Load full geometries, unlike the simplified ones in the tiles. */
export const queryFeatures = (
  id: string,
  query: FeatureQuery,
): Promise<FeaturePage> => postToLayer(id, "features/query", query);

/** Changes to store together. New features have negative ids. */
export type SaveRequest = {
  added: {
    id: number;
    geometry: EditGeometry;
    values: Record<string, string | null>;
    copy_from?: number;
  }[];
  updated: { fid: number; geometry: EditGeometry; hash: string }[];
  deleted: { fid: number; hash: string }[];
  /** Replace features that were changed by someone else. */
  overwrite?: boolean;
  /** Store geometries that are not valid, such as crossing rings. */
  allow_invalid?: boolean;
};

/** Stored ids and hashes of the added and updated features. */
export type SaveResult = {
  layer: LayerMetadata;
  saved: { id: number; fid: number; hash: string }[];
};

/** Store a set of geometry changes in one transaction. */
export const saveFeatures = (
  id: string,
  changes: SaveRequest,
): Promise<SaveResult> => postToLayer(id, "features/save", changes);

/** Why a save was refused, and the features that caused it. */
export type SaveProblem = {
  detail: string;
  reason: "changed" | "invalid" | "rejected";
  ids: number[];
};

/** The features named in a failed save, or `null` for other errors. */
export function saveProblem(err: unknown): SaveProblem | null {
  if (!axios.isAxiosError<Partial<SaveProblem>>(err)) return null;
  const data = err.response?.data;
  return data?.reason && data.ids && typeof data.detail === "string"
    ? { detail: data.detail, reason: data.reason, ids: data.ids }
    : null;
}

/** Geometry type of a new layer. */
export type NewGeometryType = "Point" | "LineString" | "Polygon";

/** Create an empty vector layer. */
export async function createLayer(layer: {
  name: string;
  geometry_type: NewGeometryType;
  fields: { name: string; type: FieldType }[];
}): Promise<LayerMetadata> {
  const resp = await axios.post<LayerMetadata>(`${apiBase}/api/layers`, layer);
  return resp.data;
}

/** Fields of a vector layer. */
export async function listFields(id: string): Promise<LayerField[]> {
  const resp = await axios.get<LayerField[]>(
    `${apiBase}/api/layers/${encodeURIComponent(id)}/fields`,
  );
  return resp.data;
}

/** How offset corners are drawn. */
export type OffsetJoin = "round" | "mitre" | "bevel";

/**
 * Offset a line, or grow a polygon.
 *
 * @param distance - EPSG:3857 units. Positive is left of a line and outwards
 * from a polygon.
 */
export async function offsetGeometry(
  geometry: EditGeometry,
  distance: number,
  join: OffsetJoin,
): Promise<EditGeometry> {
  const resp = await axios.post<EditGeometry>(
    `${apiBase}/api/geometry/offset`,
    { geometry, distance, join },
  );
  return resp.data;
}

/**
 * Human-readable message for a failed request.
 *
 * Prefers the backend's `detail` field (FastAPI errors), including the first
 * message of a 422 validation error list.
 */
export function errorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const detail: unknown = err.response?.data?.detail;
    if (typeof detail === "string") {
      return detail;
    }
    if (Array.isArray(detail) && typeof detail[0]?.msg === "string") {
      return detail[0].msg;
    }
  }
  return err instanceof Error ? err.message : String(err);
}
