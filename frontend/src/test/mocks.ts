/**
 * Shared Vitest mocks for maplibre-gl and axios.
 *
 * Usage (mocks must be registered in each test file):
 *
 * ```ts
 * vi.mock("maplibre-gl", async () => (await import("./test/mocks")).maplibreModule);
 * vi.mock("axios", async () => (await import("./test/mocks")).axiosModule);
 * ```
 */
import { vi } from "vitest";
import type { LayerMetadata } from "../api";

/** Spies shared by every mocked `maplibregl.Map` instance. */
export const mapSpies = {
  addControl: vi.fn(),
  addSource: vi.fn(),
  addLayer: vi.fn(),
  getSource: vi.fn(),
  getLayer: vi.fn(),
  removeLayer: vi.fn(),
  removeSource: vi.fn(),
  fitBounds: vi.fn(),
  remove: vi.fn(),
};

export const MockMap = vi.fn(function MockMap(this: object) {
  Object.assign(this, mapSpies);
});

/** Stand-in for the `maplibre-gl` module (v6 has named exports only). */
export const maplibreModule = {
  Map: MockMap,
  NavigationControl: vi.fn(),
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

export function resetMocks(): void {
  for (const spy of Object.values(mapSpies)) {
    spy.mockReset();
  }
  MockMap.mockClear();
  axiosSpies.get.mockReset();
  axiosSpies.post.mockReset();
  axiosSpies.delete.mockReset();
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

export const rasterLayer: LayerMetadata = {
  id: "r1",
  name: "dem",
  source: "dem.tif",
  provider: "cog",
  geom_type: null,
  srid: 3857,
  bbox: [5, 6, 7, 8],
  bbox_lonlat: [-74, 40, -73, 41],
  created_at: "2026-01-02T00:00:00Z",
};
