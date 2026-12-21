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
import type { LayerMetadata } from "../api";
import type { MapCallbacks } from "../map/MapController";

/** Spies shared by every mocked `MapController` instance. */
export const controllerSpies = {
  dispose: vi.fn(),
  setBasemap: vi.fn(),
  setTool: vi.fn(),
  sync: vi.fn(),
  zoomToExtent: vi.fn(),
  zoomToLayer: vi.fn(),
  zoomFull: vi.fn(),
  setScale: vi.fn(),
  getView: vi.fn(() => ({ center: [0, 0] as [number, number], zoom: 5 })),
  back: vi.fn(),
  forward: vi.fn(),
  clearGraphics: vi.fn(),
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
    Object.assign(this, controllerSpies);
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
  for (const spy of Object.values(controllerSpies)) {
    spy.mockClear();
  }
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
};
