/**
 * Shared Vitest mocks for the map controller and axios.
 *
 * Usage (mocks must be registered in each test file):
 *
 * ```ts
 * vi.mock("./map/MapController", async () => (await import("./test/mocks")).mapControllerModule);
 * vi.mock("axios", async () => (await import("./test/mocks")).axiosModule);
 * ```
 */
import { vi } from "vitest";
import type { LayerField, LayerMetadata, RowsPage, RowsQuery } from "../api";
import type { FeatureState } from "../edit/session";
import type { MapCallbacks } from "../map/MapController";
import type {
  ToolDescription,
  ToolParam,
  ToolPort,
  ToolRun,
  ToolSummary,
} from "../toolsApi";

/** Spies shared by every mocked `MapController` instance. */
export const controllerSpies = {
  dispose: vi.fn(),
  setBasemap: vi.fn(),
  setTool: vi.fn(),
  sync: vi.fn(),
  zoomToExtent: vi.fn(),
  zoomToLayer: vi.fn(),
  zoomFull: vi.fn(),
  getExtent: vi.fn(() => [100, 200, 300.123, 400]),
  setScale: vi.fn(),
  getView: vi.fn(() => ({ center: [0, 0] as [number, number], zoom: 5 })),
  back: vi.fn(),
  forward: vi.fn(),
  clearGraphics: vi.fn(),
  clearHighlight: vi.fn(),
  setSelection: vi.fn(),
  zoomToFeatures: vi.fn(),
  startEditing: vi.fn(),
};

/** Spies of the geometry editor, `MapController.editor`. */
export const editorSpies = {
  stop: vi.fn(),
  save: vi.fn(),
  discard: vi.fn(),
  undo: vi.fn(),
  redo: vi.fn(),
  cancel: vi.fn(() => false),
  enter: vi.fn(),
  placeLocked: vi.fn(() => false),
  setSnapping: vi.fn(),
  setLocks: vi.fn(),
  pickDirection: vi.fn(),
  addDrawn: vi.fn(),
  dropDrawn: vi.fn(),
  deleteSelected: vi.fn(),
  mergeSelected: vi.fn(),
  rotateSelected: vi.fn(),
  scaleSelected: vi.fn(),
  previewSimplify: vi.fn(),
  simplifySelected: vi.fn(),
  offsetSelected: vi.fn(),
};

/** The mocked editor; tests set the layer and its features. */
export const editor = {
  ...editorSpies,
  layerId: null as string | null,
  features: new Map<number, FeatureState>(),
};

/** Callbacks passed to the most recent controller, to simulate map events. */
export const lastController: { callbacks: MapCallbacks; count: number } = {
  callbacks: {},
  count: 0,
};

/** Stand-in for `MapController`: records its callbacks, methods are spies. */
export class MockController {
  constructor(_target: HTMLElement, callbacks: MapCallbacks = {}) {
    lastController.callbacks = callbacks;
    lastController.count += 1;
    Object.assign(this, controllerSpies, { editor });
  }
}

/** Stand-in for the `./map/MapController` module. */
export const mapControllerModule = {
  MapController: MockController,
  WORLD_EXTENT: [-1, -1, 1, 1],
  measureText: vi.fn(() => ""),
};

/** axios spies; `isAxiosError` honours the `isAxiosError` flag like the real one. */
export const axiosSpies = {
  get: vi.fn(),
  post: vi.fn(),
  delete: vi.fn(),
  isAxiosError: (e: unknown): boolean =>
    typeof e === "object" &&
    e !== null &&
    (e as { isAxiosError?: boolean }).isAxiosError === true,
};

export const axiosModule = { default: axiosSpies, ...axiosSpies };

/** Build an axios-style error with a FastAPI `detail` payload. */
export function axiosError(detail: unknown, status = 400): Error {
  return Object.assign(new Error(`Request failed with status code ${status}`), {
    isAxiosError: true,
    response: { status, data: { detail } },
  });
}

/** Reset every spy and the saved app state. */
export function resetMocks(): void {
  for (const spy of [
    ...Object.values(controllerSpies),
    ...Object.values(editorSpies),
  ]) {
    spy.mockClear();
  }
  editorSpies.save.mockReset();
  editor.layerId = null;
  editor.features = new Map();
  lastController.callbacks = {};
  lastController.count = 0;
  axiosSpies.get.mockReset();
  axiosSpies.post.mockReset();
  axiosSpies.delete.mockReset();
  localStorage.clear();
}

/**
 * Route `GET` requests: the layer list, legends and pixel values (class
 * "Urban", value 5) for raster layers.
 */
export function serveLayers(layers: LayerMetadata[]): void {
  axiosSpies.get.mockImplementation((url: string) =>
    Promise.resolve({
      data: url.endsWith("/value")
        ? { values: [{ band: 1, value: 5, label: "Urban" }] }
        : url.includes("/legend")
          ? {
              kind: "continuous",
              entries: [
                { value: 0, color: "#000000", label: "0" },
                { value: 1, color: "#ffffff", label: "1" },
              ],
              min: 0,
              max: 100,
            }
          : layers,
    }),
  );
}

export const vectorLayer: LayerMetadata = {
  id: "v1",
  name: "roads",
  source: "roads.gpkg",
  provider: "postgis",
  geom_type: "MULTILINESTRING",
  srid: 3857,
  bbox: [1, 2, 3, 4],
  bbox_lonlat: [15, 45, 16, 46],
  created_at: "2026-01-01T00:00:00Z",
  data_version: 1,
};

export const pointLayer: LayerMetadata = {
  id: "p1",
  name: "cities",
  source: "cities.geojson",
  provider: "postgis",
  geom_type: "POINT",
  srid: 3857,
  bbox: [0, 0, 10, 10],
  bbox_lonlat: [14, 44, 17, 46],
  created_at: "2026-01-01T12:00:00Z",
  data_version: 1,
};

export const rasterLayer: LayerMetadata = {
  id: "r1",
  name: "dem",
  source: "dem.tif",
  provider: "cog",
  geom_type: "raster",
  srid: 3857,
  bbox: [5, 6, 7, 8],
  bbox_lonlat: [13, 42, 19, 46],
  created_at: "2026-01-02T00:00:00Z",
  data_version: 1,
};

/** Fields of {@link pointLayer}. */
export const tableFields: LayerField[] = [
  { name: "name", type: "character varying", kind: "text" },
  { name: "population", type: "integer", kind: "number" },
];

/** Build a page of rows with fids 1 to `matched`. */
export function rowsPage(
  query: RowsQuery = {},
  matched = 3,
  fields = tableFields,
): RowsPage {
  const offset = query.offset ?? 0;
  const length = Math.max(0, Math.min(query.limit ?? 200, matched - offset));
  return {
    total: matched,
    matched,
    fields,
    rows: Array.from({ length }, (_, i) => ({
      fid: offset + i + 1,
      values: [`city ${offset + i + 1}`, i === 1 ? null : (offset + i) * 10],
    })),
  };
}

/**
 * Route `POST` requests by the last part of the path.
 *
 * @param handlers - Response data by path, e.g. `select` or `fields/delete`.
 */
export function servePosts(
  handlers: Record<string, (body: never) => unknown> = {},
): void {
  axiosSpies.post.mockImplementation(async (url: string, body: never) => {
    const path = url.replace(/^.*\/api\/layers\/[^/]+\//, "");
    const handler = handlers[path] ?? (path === "rows" ? rowsPage : null);
    if (!handler) {
      throw new Error(`Unexpected POST ${path}`);
    }
    return { data: await handler(body) };
  });
}

/** Bodies of the `POST` requests to a path. */
export const postsTo = (path: string): Record<string, unknown>[] =>
  axiosSpies.post.mock.calls
    .filter(([url]) => String(url).endsWith(`/${path}`))
    .map(([, body]) => body as Record<string, unknown>);

/** A table without geometry. */
export const tableLayer: LayerMetadata = {
  id: "t1",
  name: "population",
  source: "population.csv",
  provider: "table",
  geom_type: null,
  srid: null,
  bbox: null,
  bbox_lonlat: null,
  created_at: "2026-01-03T00:00:00Z",
  data_version: 1,
};

/** Build an input or output of a tool. */
export const toolPort = (
  name: string,
  type: ToolPort["type"],
  extra: Partial<ToolPort> = {},
): ToolPort => ({
  name,
  type,
  many: false,
  optional: false,
  help: "",
  follows: "",
  ...extra,
});

/** Build a setting of a tool. */
export const toolParam = (
  name: string,
  kind: ToolParam["kind"],
  extra: Partial<ToolParam> = {},
): ToolParam => ({
  name,
  kind,
  default: null,
  required: false,
  choices: [],
  minimum: null,
  maximum: null,
  help: "",
  ...extra,
});

/** A tool with one vector input and settings of common kinds. */
export const bufferTool: ToolDescription = {
  id: "buffer",
  name: "Buffer",
  category: "Vector geometry",
  group: "Shape and outline",
  description: "Area within a distance of each feature",
  engine: "postgis",
  functions: ["ST_Buffer"],
  help: "Create the area within a distance.\n\n- Distances are metres.",
  inputs: [toolPort("layer", "vector", { help: "Layer to process" })],
  outputs: [toolPort("result", "vector")],
  params: [
    toolParam("distance", "number", { required: true, help: "Metres" }),
    toolParam("segments", "integer", { default: 8, minimum: 1, maximum: 100 }),
    toolParam("cap", "choice", {
      default: "round",
      choices: ["round", "flat"],
    }),
    toolParam("dissolve", "boolean", { default: false }),
  ],
  delivery: ["new", "in_place", "export"],
  formats: [
    { id: "gpkg", name: "GeoPackage", types: ["vector"] },
    { id: "geojson", name: "GeoJSON", types: ["vector"] },
  ],
};

/** Build an entry of the catalogue. */
export const toolSummary = (
  name: string,
  extra: Partial<ToolSummary> = {},
): ToolSummary => ({
  id: name.toLowerCase().replaceAll(" ", "_"),
  name,
  category: "Vector geometry",
  group: "Shape and outline",
  description: "",
  stage: 1,
  available: true,
  ...extra,
});

/** Build a run; it is still processing unless said otherwise. */
export const toolRun = (extra: Partial<ToolRun> = {}): ToolRun => ({
  id: "run1",
  tool: "buffer",
  name: "Buffer",
  status: "processing",
  progress: 0.4,
  log: [],
  error: null,
  layers: [],
  files: [],
  reports: [],
  selections: [],
  items: [],
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
  ...extra,
});
