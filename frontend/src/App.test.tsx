import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/preact";
import { beforeEach, describe, expect, it, vi } from "vitest";

import App, { addLayerToMap, removeLayerFromMap } from "./App";
import type { Map } from "maplibre-gl";
import {
  MockMap,
  axiosError,
  axiosSpies,
  mapSpies,
  rasterLayer,
  resetMocks,
  vectorLayer,
} from "./test/mocks";

vi.mock(
  "maplibre-gl",
  async () => (await import("./test/mocks")).maplibreModule,
);
vi.mock("axios", async () => (await import("./test/mocks")).axiosModule);

const fakeMap = mapSpies as unknown as Map;

beforeEach(resetMocks);

describe("App", () => {
  it("renders header and empty state", async () => {
    axiosSpies.get.mockResolvedValue({ data: [] });
    render(<App />);
    expect(screen.getByText(/Map Viewer/)).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.getByText(/No layers yet/)).toBeInTheDocument(),
    );
    expect(axiosSpies.get).toHaveBeenCalledWith(
      expect.stringMatching(/\/api\/layers$/),
    );
  });

  it("creates the map once and removes it on unmount", () => {
    axiosSpies.get.mockResolvedValue({ data: [] });
    const { unmount } = render(<App />);
    expect(MockMap).toHaveBeenCalledTimes(1);
    expect(mapSpies.addControl).toHaveBeenCalled();
    unmount();
    expect(mapSpies.remove).toHaveBeenCalled();
  });

  it("shows the error message when the request fails", async () => {
    axiosSpies.get.mockRejectedValue(new Error("boom"));
    render(<App />);
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent("boom"),
    );
  });

  it("prefers the backend detail in error messages", async () => {
    axiosSpies.get.mockRejectedValue(axiosError("Database unavailable", 503));
    render(<App />);
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Database unavailable",
      ),
    );
  });

  it("lists layers with their type", async () => {
    axiosSpies.get.mockResolvedValue({ data: [vectorLayer, rasterLayer] });
    render(<App />);
    await waitFor(() => screen.getByText("roads"));
    expect(screen.getByText("(MULTILINESTRING)")).toBeInTheDocument();
    expect(screen.getByText("(raster)")).toBeInTheDocument();
  });

  it("adds the vector layer and zooms to its lon/lat bbox on View", async () => {
    axiosSpies.get.mockResolvedValue({ data: [vectorLayer] });
    mapSpies.getSource.mockReturnValue(undefined);
    render(<App />);
    await waitFor(() => screen.getByText("roads"));
    fireEvent.click(screen.getByRole("button", { name: "View" }));

    expect(mapSpies.addSource).toHaveBeenCalledWith("src-v1", {
      type: "vector",
      tiles: [
        expect.stringMatching(/\/tiles\/vector\/v1\/\{z\}\/\{x\}\/\{y\}\.pbf$/),
      ],
      bounds: [15, 45, 16, 46],
    });
    expect(mapSpies.fitBounds).toHaveBeenCalledWith(
      [
        [15, 45],
        [16, 46],
      ],
      { padding: 32, maxZoom: 16 },
    );
    expect(screen.getByText("roads").closest("li")).toHaveClass("selected");
  });
});

describe("addLayerToMap", () => {
  it("adds fill, line and point styles on the MVT source-layer", () => {
    mapSpies.getSource.mockReturnValue(undefined);
    addLayerToMap(fakeMap, vectorLayer);
    const added = mapSpies.addLayer.mock.calls.map(([spec]) => spec);
    expect(added.map((s) => [s.id, s.type])).toEqual([
      ["v1-fill", "fill"],
      ["v1-line", "line"],
      ["v1-point", "circle"],
    ]);
    for (const spec of added) {
      expect(spec).toMatchObject({ source: "src-v1", "source-layer": "layer" });
    }
  });

  it("adds a raster source with the PNG tile URL", () => {
    mapSpies.getSource.mockReturnValue(undefined);
    addLayerToMap(fakeMap, rasterLayer);
    expect(mapSpies.addSource).toHaveBeenCalledWith("src-r1", {
      type: "raster",
      tiles: [
        expect.stringMatching(/\/tiles\/raster\/r1\/\{z\}\/\{x\}\/\{y\}\.png$/),
      ],
      tileSize: 256,
      bounds: [-74, 40, -73, 41],
    });
    expect(mapSpies.addLayer).toHaveBeenCalledWith(
      expect.objectContaining({
        id: "r1-raster",
        type: "raster",
        source: "src-r1",
      }),
    );
  });

  it("is idempotent when the source already exists", () => {
    mapSpies.getSource.mockReturnValue({});
    addLayerToMap(fakeMap, vectorLayer);
    expect(mapSpies.addSource).not.toHaveBeenCalled();
    expect(mapSpies.addLayer).not.toHaveBeenCalled();
  });

  it("omits bounds when bbox_lonlat is missing", () => {
    mapSpies.getSource.mockReturnValue(undefined);
    addLayerToMap(fakeMap, { ...rasterLayer, bbox_lonlat: null });
    expect(mapSpies.addSource.mock.calls[0][1].bounds).toBeUndefined();
  });
});

describe("removeLayerFromMap", () => {
  it("removes existing style layers and the source", () => {
    mapSpies.getLayer.mockImplementation((id: string) =>
      id === "v1-point" ? undefined : {},
    );
    mapSpies.getSource.mockReturnValue({});
    removeLayerFromMap(fakeMap, vectorLayer);
    expect(mapSpies.removeLayer.mock.calls).toEqual([["v1-fill"], ["v1-line"]]);
    expect(mapSpies.removeSource).toHaveBeenCalledWith("src-v1");
  });

  it("does nothing when the layer was never added", () => {
    mapSpies.getLayer.mockReturnValue(undefined);
    mapSpies.getSource.mockReturnValue(undefined);
    removeLayerFromMap(fakeMap, rasterLayer);
    expect(mapSpies.removeLayer).not.toHaveBeenCalled();
    expect(mapSpies.removeSource).not.toHaveBeenCalled();
  });
});
