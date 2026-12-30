/**
 * Smoke tests for {@link MapController} with real OpenLayers in jsdom.
 *
 * jsdom has no canvas, so nothing is drawn; these tests cover layer
 * management, navigation history and tool switching. Rendering and
 * identify are covered by the Playwright tests.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import DoubleClickZoom from "ol/interaction/DoubleClickZoom";
import LineString from "ol/geom/LineString";
import Polygon from "ol/geom/Polygon";
import TileLayer from "ol/layer/Tile";
import VectorTileLayer from "ol/layer/VectorTile";
import type XYZ from "ol/source/XYZ";
import type { LayerMetadata } from "../api";
import * as api from "../api";
import { MapController, measureText, WORLD_EXTENT } from "./MapController";
import { defaultStyle } from "./symbology";

vi.mock("../api", async (original) => ({
  ...(await original<typeof api>()),
  queryFeatures: vi.fn(() =>
    Promise.resolve({ features: [], truncated: false }),
  ),
}));

class NoopResizeObserver {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}

const vector: LayerMetadata = {
  id: "v1",
  name: "Cities",
  source: "cities.geojson",
  provider: "postgis",
  geom_type: "POINT",
  srid: 3857,
  bbox: [1_500_000, 5_000_000, 2_000_000, 5_800_000],
  bbox_lonlat: [13.5, 40.9, 18, 46.1],
  created_at: "2026-01-01T00:00:00Z",
  data_version: 1,
};

const raster: LayerMetadata = {
  ...vector,
  id: "r1",
  name: "DEM",
  source: "dem.tif",
  provider: "cog",
  geom_type: null,
};

function dataLayers(controller: MapController) {
  return controller.map
    .getLayers()
    .getArray()
    .filter((l) => typeof l.get("layerId") === "string");
}

describe("MapController", () => {
  let target: HTMLDivElement;
  let controller: MapController;

  beforeEach(() => {
    vi.stubGlobal("ResizeObserver", NoopResizeObserver);
    target = document.createElement("div");
    document.body.appendChild(target);
  });

  afterEach(() => {
    controller?.dispose();
    target.remove();
    vi.unstubAllGlobals();
  });

  it("starts at the saved view and keeps the view inside the world", () => {
    controller = new MapController(target, {}, { center: [100, 200], zoom: 7 });
    expect(controller.getView()).toEqual({ center: [100, 200], zoom: 7 });
    const view = controller.map.getView();
    expect(view.getRotation()).toBe(0);
    expect(view.getMinZoom()).toBe(1);
    expect(WORLD_EXTENT[2]).toBeCloseTo(20_037_508.34, 1);
  });

  it("loads new tiles when the data version changes", () => {
    controller = new MapController(target);
    const styles = { v1: defaultStyle(vector, 0) };
    controller.sync([vector], ["v1"], styles);
    const source = (dataLayers(controller)[0] as VectorTileLayer).getSource();
    expect(source?.getUrls()?.[0]).toMatch(/\.pbf\?v=1$/);
    controller.sync([{ ...vector, data_version: 2 }], ["v1"], styles);
    expect(source?.getUrls()?.[0]).toMatch(/\.pbf\?v=2$/);
  });

  it("restyles a layer when its selection changes", () => {
    controller = new MapController(target);
    controller.sync([vector], ["v1"], { v1: defaultStyle(vector, 0) });
    const managed = dataLayers(controller)[0] as VectorTileLayer;
    const before = managed.getStyle();
    const selection = new Set([1]);
    controller.setSelection("v1", selection);
    const after = managed.getStyle();
    expect(after).not.toBe(before);
    controller.setSelection("v1", selection);
    expect(managed.getStyle()).toBe(after);
    controller.setSelection("missing", selection);
  });

  it("starts and stops editing a layer", () => {
    const onState = vi.fn();
    controller = new MapController(target, { edit: { onState } });
    controller.startEditing(vector);
    expect(controller.editor.layerId).toBeNull();

    controller.sync([vector], ["v1"], { v1: defaultStyle(vector, 0) });
    controller.startEditing(vector);
    expect(controller.editor.layerId).toBe("v1");
    expect(onState.mock.lastCall?.[0]).toMatchObject({ layerId: "v1" });

    controller.sync([], [], {});
    expect(controller.editor.layerId).toBeNull();
    expect(onState).toHaveBeenLastCalledWith(null);
  });

  it("starts editing a new layer as soon as it is on the map", () => {
    controller = new MapController(target);
    controller.startEditing(vector);
    controller.sync([], [], {});
    expect(controller.editor.layerId).toBeNull();
    controller.sync([vector], ["v1"], { v1: defaultStyle(vector, 0) });
    expect(controller.editor.layerId).toBe("v1");

    // It starts once: the layer is not edited again after stopping.
    controller.editor.stop();
    controller.sync([vector], ["v1"], { v1: defaultStyle(vector, 0) });
    expect(controller.editor.layerId).toBeNull();
  });

  it("turns double-click zoom off for editing tools", () => {
    controller = new MapController(target);
    const zoom = controller.map
      .getInteractions()
      .getArray()
      .find((i) => i instanceof DoubleClickZoom);
    controller.setTool("add");
    expect(zoom?.getActive()).toBe(false);
    expect(target.style.cursor).toBe("crosshair");
    controller.setTool("pan");
    expect(zoom?.getActive()).toBe(true);
  });

  it("widens the tile extent when features moved outside it", () => {
    controller = new MapController(target);
    const styles = { v1: defaultStyle(vector, 0) };
    controller.sync([vector], ["v1"], styles);
    const bbox: LayerMetadata["bbox"] = [0, 0, 9_000_000, 9_000_000];
    controller.sync([{ ...vector, bbox, data_version: 2 }], ["v1"], styles);
    const extent = dataLayers(controller)[0]?.getExtent() ?? [];
    expect(extent[0]).toBeLessThanOrEqual(0);
    expect(extent[2]).toBeGreaterThanOrEqual(9_000_000);
  });

  it("leaves room for symbols at the edge of a vector layer", () => {
    controller = new MapController(target);
    controller.sync([vector, raster], ["v1", "r1"], {
      v1: defaultStyle(vector, 0),
      r1: defaultStyle(raster, 1),
    });
    const [west = 0] = vector.bbox ?? [];
    for (const resolution of [100, 1000]) {
      controller.map.getView().setResolution(resolution);
      const used = controller.map.getView().getResolution() ?? 0;
      const wests = dataLayers(controller).map((l) => l.getExtent()?.[0]);
      expect(wests).toHaveLength(2);
      // The raster ends exactly where its cells end.
      expect(wests).toContain(west);
      expect(Math.min(...wests.map(Number))).toBeCloseTo(west - 48 * used, 3);
    }
  });

  it("zooms to a single point with some space around it", () => {
    controller = new MapController(target);
    const zoom = vi.spyOn(controller, "zoomToExtent");
    controller.zoomToFeatures([10, 20, 10, 20]);
    expect(zoom).toHaveBeenCalledWith([-90, -80, 110, 120]);
    controller.zoomToFeatures([0, 0, 1000, 1000]);
    expect(zoom).toHaveBeenLastCalledWith([0, 0, 1000, 1000]);
  });

  it("adds, styles, orders and removes data layers", () => {
    controller = new MapController(target);
    const styles = {
      v1: defaultStyle(vector, 0),
      r1: { ...defaultStyle(raster, 1), colormap: "viridis" as const },
    };
    controller.sync([vector, raster], ["r1", "v1"], styles);

    const layers = dataLayers(controller);
    expect(layers).toHaveLength(2);
    const vectorLayer = layers.find((l) => l.get("layerId") === "v1");
    const rasterLayer = layers.find((l) => l.get("layerId") === "r1");
    expect(vectorLayer).toBeInstanceOf(VectorTileLayer);
    expect(rasterLayer).toBeInstanceOf(TileLayer);
    expect(rasterLayer?.getZIndex()).toBeGreaterThan(
      vectorLayer?.getZIndex() ?? 0,
    );
    const url = (
      (rasterLayer as TileLayer<XYZ>).getSource() as XYZ
    ).getUrls()?.[0];
    expect(url).toContain("colormap=viridis");

    // Hide and fade the vector layer; it keeps its OpenLayers layer.
    controller.sync([vector, raster], ["v1", "r1"], {
      ...styles,
      v1: { ...styles.v1, visible: false, opacity: 0.4 },
    });
    expect(vectorLayer?.getVisible()).toBe(false);
    expect(vectorLayer?.getOpacity()).toBe(0.4);
    expect(vectorLayer?.getZIndex()).toBeGreaterThan(
      rasterLayer?.getZIndex() ?? 0,
    );
    expect(dataLayers(controller)).toHaveLength(2);

    controller.sync([raster], ["r1"], styles);
    expect(dataLayers(controller).map((l) => l.get("layerId"))).toEqual(["r1"]);
  });

  it("loads new raster tiles when the data version changes", () => {
    controller = new MapController(target);
    const styles = {
      r1: { ...defaultStyle(raster, 0), colormap: "viridis" as const },
    };
    controller.sync([raster], ["r1"], styles);
    controller.sync([{ ...raster, data_version: 2 }], ["r1"], styles);
    const source = (dataLayers(controller)[0] as TileLayer<XYZ>).getSource();
    expect(source?.getUrls()?.[0]).toMatch(/colormap=viridis&v=2$/);
  });

  it("ignores tables without geometry", () => {
    controller = new MapController(target);
    const table: LayerMetadata = {
      ...vector,
      id: "t1",
      provider: "table",
      geom_type: null,
      srid: null,
      bbox: null,
    };
    controller.sync([table, vector], ["t1", "v1"], {
      t1: defaultStyle(table, 0),
      v1: defaultStyle(vector, 1),
    });
    expect(dataLayers(controller).map((l) => l.get("layerId"))).toEqual(["v1"]);
    expect(() => controller.setSelection("t1", new Set([1]))).not.toThrow();
  });

  it("knows the extent of the view", () => {
    controller = new MapController(target, {}, { center: [100, 200], zoom: 7 });
    const [minX, minY, maxX, maxY] = controller.getExtent();
    expect((minX + maxX) / 2).toBeCloseTo(100);
    expect((minY + maxY) / 2).toBeCloseTo(200);
  });

  it("skips layers without a style yet", () => {
    controller = new MapController(target);
    controller.sync([vector], ["v1"], {});
    expect(dataLayers(controller)).toHaveLength(0);
  });

  it("switches basemaps and can show none", () => {
    controller = new MapController(target);
    const basemap = controller.map
      .getLayers()
      .getArray()
      .find((l) => l.get("basemap")) as TileLayer<XYZ>;
    controller.setBasemap("osm");
    expect(basemap.getSource()).not.toBeNull();
    controller.setBasemap("none");
    expect(basemap.getSource()).toBeNull();
  });

  it("ignores empty or invalid extents", () => {
    controller = new MapController(target, {}, { center: [0, 0], zoom: 3 });
    const fit = vi.spyOn(controller.map.getView(), "fit");
    controller.zoomToExtent([0, 0, 0, Number.NaN]);
    controller.zoomToExtent([10, 10, 0, 0]);
    expect(fit).not.toHaveBeenCalled();
    controller.zoomToLayer({ ...vector, bbox: null });
    expect(fit).not.toHaveBeenCalled();
    controller.zoomFull();
    expect(fit).toHaveBeenCalledWith(WORLD_EXTENT, expect.anything());
  });

  it("records view history and walks back and forward", () => {
    const onView = vi.fn();
    controller = new MapController(
      target,
      { onView },
      { center: [0, 0], zoom: 3 },
    );
    const view = controller.map.getView();
    const moveEnd = () => controller.map.dispatchEvent("moveend");

    moveEnd();
    view.setCenter([1_000, 1_000]);
    moveEnd();
    expect(onView).toHaveBeenLastCalledWith(
      expect.objectContaining({ canBack: true, canForward: false }),
    );
    expect(onView.mock.lastCall?.[0].scale).toBeGreaterThan(0);

    const animate = vi.spyOn(view, "animate").mockImplementation(() => {});
    controller.back();
    expect(animate).toHaveBeenLastCalledWith(
      expect.objectContaining({ center: [0, 0] }),
    );
    view.setCenter([0, 0]);
    moveEnd();
    expect(onView).toHaveBeenLastCalledWith(
      expect.objectContaining({ canBack: false, canForward: true }),
    );
    controller.forward();
    expect(animate).toHaveBeenLastCalledWith(
      expect.objectContaining({ center: [1_000, 1_000] }),
    );
    controller.forward(); // nothing further: no-op
    expect(animate).toHaveBeenCalledTimes(2);

    controller.animateZoom(1);
    controller.setScale(25_000);
    expect(animate).toHaveBeenCalledTimes(4);
  });

  it("switches tools and cursors and adds a draw interaction for measuring", () => {
    controller = new MapController(target);
    const interactions = () => controller.map.getInteractions().getLength();
    const base = interactions();

    controller.setTool("identify");
    expect(target.style.cursor).toBe("help");
    controller.setTool("measureLine");
    expect(target.style.cursor).toBe("crosshair");
    expect(interactions()).toBe(base + 1);
    expect(controller.map.getOverlays().getLength()).toBe(1);
    controller.setTool("measureArea");
    expect(interactions()).toBe(base + 1);
    controller.setTool("zoomIn");
    expect(target.style.cursor).toBe("zoom-in");
    expect(interactions()).toBe(base);
    expect(controller.map.getOverlays().getLength()).toBe(0);
    controller.setTool("pan");
    expect(target.style.cursor).toBe("");
    controller.clearGraphics();
  });

  it("reports when the pointer leaves the map", () => {
    const onPointer = vi.fn();
    controller = new MapController(target, { onPointer });
    target.dispatchEvent(new Event("pointerleave"));
    expect(onPointer).toHaveBeenCalledWith(null);
  });
});

describe("measureText", () => {
  it("formats lines as length and polygons as area with perimeter", () => {
    expect(
      measureText(
        new LineString([
          [0, 0],
          [1_000, 0],
        ]),
      ),
    ).toMatch(/km|m/);
    const square = new Polygon([
      [
        [0, 0],
        [1_000, 0],
        [1_000, 1_000],
        [0, 1_000],
        [0, 0],
      ],
    ]);
    expect(measureText(square)).toMatch(/perimeter/);
  });
});
