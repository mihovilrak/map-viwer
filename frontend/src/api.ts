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
  /** `postgis` = vector tiles (MVT), `cog` = raster tiles (PNG). */
  provider: "postgis" | "cog";
  /** Geometry type of vector layers, e.g. `MultiPolygon`. */
  geom_type?: string | null;
  /** Always 3857 after ingestion. */
  srid?: number | null;
  /** Extent in Web Mercator (EPSG:3857). */
  bbox?: BBox | null;
  /** Extent in WGS84 (EPSG:4326) as `[west, south, east, north]`. */
  bbox_lonlat?: BBox | null;
  /** ISO 8601 creation timestamp. */
  created_at?: string;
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
  kind: "vector" | "raster";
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

/** XYZ template for a vector layer's tiles. */
export const vectorTileUrl = (id: string): string =>
  `${apiBase}/tiles/vector/${encodeURIComponent(id)}/{z}/{x}/{y}.pbf`;

/** XYZ template for a raster layer's tiles. */
export const rasterTileUrl = (id: string): string =>
  `${apiBase}/tiles/raster/${encodeURIComponent(id)}/{z}/{x}/{y}.png`;

/** Fetch all layers, oldest first. */
export async function listLayers(): Promise<LayerMetadata[]> {
  const resp = await axios.get<LayerMetadata[]>(`${apiBase}/api/layers`);
  return resp.data;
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
