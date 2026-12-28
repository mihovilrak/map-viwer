/**
 * Typed client for the tools: the catalogue, one tool's description, and
 * runs with their log and results.
 *
 * @module toolsApi
 */

import axios, { type AxiosProgressEvent } from "axios";

import { apiBase, type LayerMetadata } from "./api";

/** One entry of the tool catalogue (`GET /api/tools`). */
export type ToolSummary = {
  id: string;
  name: string;
  category: string;
  group: string;
  description: string;
  /** 1 is what most users need, 3 is for specialists. */
  stage: number;
  /** Whether it can be run; the others are planned. */
  available: boolean;
};

/** Kinds of data that go into tools and come out of them. */
export type ToolDataType =
  | "vector"
  | "raster"
  | "table"
  | "point_cloud"
  | "file"
  | "url"
  | "model"
  | "selection"
  | "report"
  | "any";

/** An input or output of a tool. */
export type ToolPort = {
  name: string;
  type: ToolDataType;
  /** Takes several data sets, in order. */
  many: boolean;
  optional: boolean;
  help: string;
  /** For outputs: the input whose kind of data it has. */
  follows: string;
};

/** Kinds of settings; each has its own control in the dialog. */
export type ToolParamKind =
  | "number"
  | "integer"
  | "text"
  | "boolean"
  | "choice"
  | "field"
  | "expression"
  | "crs"
  | "extent";

/** A setting of a tool. */
export type ToolParam = {
  name: string;
  kind: ToolParamKind;
  /** `null` if there is none, or if the setting can stay empty. */
  default: unknown;
  required: boolean;
  /** Allowed values of a `choice`. */
  choices: string[];
  minimum: number | null;
  maximum: number | null;
  help: string;
};

/** What can be done with the result of a tool. */
export type ToolDelivery =
  "new" | "in_place" | "export" | "report" | "selection";

/** A file format for exports. */
export type ToolFormat = {
  id: string;
  name: string;
  /** Kinds of data it can hold. */
  types: ToolDataType[];
};

/** Everything the dialog of a tool needs (`GET /api/tools/{id}`). */
export type ToolDescription = {
  id: string;
  name: string;
  category: string;
  group: string;
  description: string;
  /** Software that does the work, e.g. `postgis`. */
  engine: string;
  /** Main functions or programs of the engine. */
  functions: string[];
  /** Longer text; paragraphs and `- ` lists. */
  help: string;
  inputs: ToolPort[];
  outputs: ToolPort[];
  params: ToolParam[];
  delivery: ToolDelivery[];
  /** Formats for the first output; empty if it is a file already. */
  formats: ToolFormat[];
};

/** A file sent as input of a tool; deleted after 24 hours. */
export type ToolUpload = {
  upload_id: string;
  filename: string;
  type: "vector" | "raster" | "table" | "file";
};

/** Data for an input: a layer, some of its features, or an uploaded file. */
export type RunSource = { layer: string; fids?: number[] } | { upload: string };

/** Inputs and settings of one run, or of one item of a batch. */
export type RunItem = {
  inputs: Record<string, RunSource | RunSource[]>;
  params: Record<string, unknown>;
};

/** What to do with the result. */
export type RunOutput =
  | { mode: "new"; name?: string }
  | { mode: "in_place" }
  /** Without a format if the result is a file already. */
  | { mode: "export"; format?: string }
  /** Reports and selections. */
  | { mode: "auto" };

/** Body of `POST /api/tools/{id}/run`. */
export type RunRequest = RunItem & { output: RunOutput };

/** Body of `POST /api/tools/{id}/batch`. */
export type BatchRequest = { items: RunItem[]; output: RunOutput };

/** State of a run or of a batch item. */
export type RunStatus =
  "pending" | "processing" | "completed" | "failed" | "cancelled";

/** One line of the log. */
export type RunLogEntry = {
  /** ISO 8601, UTC. */
  time: string;
  level: "info" | "warning" | "error";
  message: string;
  /** Batch item or step that wrote it; empty for a single tool. */
  source: string;
};

/** A small table in a report. */
export type ReportTable = {
  title: string;
  columns: unknown[];
  rows: unknown[][];
};

/** A chart in a report. */
export type ReportChart = {
  title: string;
  kind: "bar" | "line" | "scatter";
  /** Labels; numbers for a scatter chart. */
  x: unknown[];
  /** Values by name, each as long as `x`. */
  series: Record<string, (number | null)[]>;
};

/** A result to read. */
export type ToolReport = {
  name: string;
  values: Record<string, unknown>;
  tables: ReportTable[];
  charts: ReportChart[];
};

/** A run of a tool or a batch (`GET /api/tools/runs/{id}`). */
export type ToolRun = {
  id: string;
  tool: string;
  name: string;
  status: RunStatus;
  /** From 0 to 1. */
  progress: number;
  log: RunLogEntry[];
  error: string | null;
  /** Layers that were created or changed. */
  layers: LayerMetadata[];
  files: { name: string; size: number }[];
  reports: ToolReport[];
  selections: { layer_id: string; fids: number[] }[];
  /** One entry per batch item; empty otherwise. */
  items: { index: number; status: RunStatus; error: string | null }[];
  created_at: string;
  updated_at: string;
};

const toolUrl = (path: string): string => `${apiBase}/api/tools${path}`;

const runUrl = (id: string): string =>
  toolUrl(`/runs/${encodeURIComponent(id)}`);

/** Fetch all tools, in the order of the catalogue. */
export async function listTools(): Promise<ToolSummary[]> {
  const resp = await axios.get<ToolSummary[]>(toolUrl(""));
  return resp.data;
}

/** Fetch the inputs, settings and help of an available tool. */
export async function getTool(id: string): Promise<ToolDescription> {
  const resp = await axios.get<ToolDescription>(
    toolUrl(`/${encodeURIComponent(id)}`),
  );
  return resp.data;
}

/**
 * Send a file to use as input of a tool.
 *
 * @param file - File to send.
 * @param onProgress - Progress callback, 0-100.
 * @param signal - Stops the upload.
 */
export async function uploadToolFile(
  file: File,
  onProgress?: (percent: number) => void,
  signal?: AbortSignal,
): Promise<ToolUpload> {
  const form = new FormData();
  form.append("file", file);
  const resp = await axios.post<ToolUpload>(toolUrl("/uploads"), form, {
    signal,
    onUploadProgress: (e: AxiosProgressEvent) => {
      if (onProgress && e.total) {
        onProgress(Math.round((e.loaded * 100) / e.total));
      }
    },
  });
  return resp.data;
}

/** Start a tool. */
export async function runTool(
  id: string,
  request: RunRequest,
): Promise<ToolRun> {
  const resp = await axios.post<ToolRun>(
    toolUrl(`/${encodeURIComponent(id)}/run`),
    request,
  );
  return resp.data;
}

/** Start a tool for several inputs. */
export async function runToolBatch(
  id: string,
  request: BatchRequest,
): Promise<ToolRun> {
  const resp = await axios.post<ToolRun>(
    toolUrl(`/${encodeURIComponent(id)}/batch`),
    request,
  );
  return resp.data;
}

/** Fetch the state of a run. */
export async function getRun(id: string): Promise<ToolRun> {
  const resp = await axios.get<ToolRun>(runUrl(id));
  return resp.data;
}

/** Ask a run to stop. */
export async function cancelRun(id: string): Promise<ToolRun> {
  const resp = await axios.post<ToolRun>(`${runUrl(id)}/cancel`);
  return resp.data;
}

/** Address of a file that a run made. */
export const runFileUrl = (id: string, name: string): string =>
  `${runUrl(id)}/files/${encodeURIComponent(name)}`;
