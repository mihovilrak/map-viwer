/**
 * Tests of the geometry editor with real OpenLayers in jsdom.
 *
 * Pointer events are handed to the editor's interaction directly, because
 * jsdom draws no frames and OpenLayers ignores events before the first one.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import OlMap from "ol/Map";
import View from "ol/View";
import { toLonLat } from "ol/proj";
import type VectorSource from "ol/source/Vector";
import type VectorLayer from "ol/layer/Vector";

import type { EditGeometry, LayerMetadata, Position } from "../api";
import * as api from "../api";
import { defaultStyle } from "../map/symbology";
import { type EditState, EditController } from "./EditController";
import { pathsOf } from "./geometryOps";
import { DEFAULT_SNAPPING } from "./snapping";
import type { EditTool } from "./tools";

vi.mock("../api", async (original) => ({
  ...(await original<typeof api>()),
  queryFeatures: vi.fn(),
  saveFeatures: vi.fn(),
  offsetGeometry: vi.fn(),
}));
const query = vi.mocked(api.queryFeatures);
const store = vi.mocked(api.saveFeatures);
const offset = vi.mocked(api.offsetGeometry);

const layer: LayerMetadata = {
  id: "v1",
  name: "Parcels",
  source: "parcels.gpkg",
  provider: "postgis",
  geom_type: "MultiPolygon",
  srid: 3857,
  bbox: [0, 0, 200, 100],
  bbox_lonlat: [0, 0, 0.002, 0.001],
  created_at: "2026-01-01T00:00:00Z",
  data_version: 1,
};

const square = (x0: number, y0: number, size = 100): EditGeometry => ({
  type: "MultiPolygon",
  coordinates: [
    [
      [
        [x0, y0],
        [x0 + size, y0],
        [x0 + size, y0 + size],
        [x0, y0 + size],
        [x0, y0],
      ],
    ],
  ],
});

const line = (...points: Position[]): EditGeometry => ({
  type: "LineString",
  coordinates: points,
});

const positions = (geometry?: EditGeometry): Position[] =>
  geometry ? pathsOf(geometry).flat() : [];

const hasCorner = (geometry: EditGeometry | undefined, x: number, y: number) =>
  positions(geometry).some(
    (p) => Math.abs((p[0] ?? 0) - x) < 1e-6 && Math.abs((p[1] ?? 0) - y) < 1e-6,
  );

describe("EditController", () => {
  let target: HTMLDivElement;
  let map: OlMap;
  let editor: EditController;
  let state: EditState | null;
  let selection: Set<number>;
  let hidden: ReadonlySet<number>;
  const onDrawn = vi.fn();
  const onMessage = vi.fn();
  const onReading = vi.fn();

  /** Send one event; one map unit is one pixel. */
  function send(type: string, at: Position, extra: object = {}): boolean {
    const interaction = map.getInteractions().getArray().at(-1);
    const event = {
      type,
      map,
      coordinate: at,
      pixel: [at[0], -(at[1] ?? 0)],
      activePointers: [{}],
      originalEvent: { button: 0, ...extra },
    };
    return interaction?.handleEvent(event as never) ?? true;
  }

  function click(at: Position, extra: object = {}): void {
    send("pointermove", at, extra);
    send("pointerdown", at, extra);
    send("pointerup", at, extra);
    send("click", at, extra);
  }

  function drag(from: Position, to: Position, extra: object = {}): void {
    send("pointermove", from, extra);
    send("pointerdown", from, extra);
    send("pointerdrag", to, extra);
    send("pointerup", to, extra);
  }

  function draw(...points: Position[]): void {
    for (const point of points) click(point);
    editor.enter();
  }

  async function start(
    features: EditGeometry[],
    tool: EditTool,
    meta = layer,
  ): Promise<void> {
    query.mockResolvedValue({
      features: features.map((geometry, i) => ({
        fid: i + 1,
        hash: `h${i + 1}`,
        geometry,
      })),
      truncated: false,
    });
    editor.start(meta);
    editor.setAppearance(defaultStyle(meta, 0), 1.5);
    editor.setTool(tool);
    await vi.waitFor(() => expect(state?.status).toBe("ready"));
  }

  const geometryOf = (id: number) => editor.features.get(id)?.geometry;
  const sourceAt = (index: number) =>
    (
      map.getLayers().getArray()[index] as VectorLayer<VectorSource>
    ).getSource() as VectorSource;

  beforeEach(() => {
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe(): void {}
        unobserve(): void {}
        disconnect(): void {}
      },
    );
    target = document.createElement("div");
    document.body.appendChild(target);
    map = new OlMap({
      target,
      controls: [],
      view: new View({ center: [100, 50], resolution: 1 }),
    });
    // jsdom has no canvas to draw on.
    (map as unknown as { renderFrame_: () => void }).renderFrame_ = () => {};
    map.setSize([800, 600]);
    state = null;
    selection = new Set();
    hidden = new Set();
    for (const mock of [query, store, offset]) mock.mockReset();
    for (const mock of [onDrawn, onMessage, onReading]) mock.mockReset();
    editor = new EditController(
      map,
      {
        onState: (next) => (state = next),
        onSelection: (ids) => (selection = ids),
        onDrawn,
        onMessage,
        onReading,
      },
      (_id, ids) => (hidden = ids),
    );
  });

  afterEach(() => {
    editor.dispose();
    map.setTarget(undefined);
    target.remove();
    vi.unstubAllGlobals();
  });

  describe("session", () => {
    it("loads the view and hides its features from the tiles", async () => {
      await start([square(0, 0), square(100, 0)], "select");
      expect(query).toHaveBeenCalledTimes(1);
      expect([...hidden]).toEqual([1, 2]);
      expect(sourceAt(0).getFeatures()).toHaveLength(2);
      expect(state).toMatchObject({
        layerId: "v1",
        family: "polygon",
        dirty: false,
      });
    });

    it("keeps the tiles when there are too many features", async () => {
      query.mockResolvedValue({ features: [], truncated: true });
      editor.start(layer);
      await vi.waitFor(() => expect(state?.status).toBe("tooMany"));
      expect(hidden.size).toBe(0);
    });

    it("reports why loading failed", async () => {
      query.mockRejectedValue(new Error("offline"));
      editor.start(layer);
      await vi.waitFor(() => expect(state?.status).toBe("error"));
      expect(state?.error).toContain("offline");
    });

    it("undoes and redoes changes", async () => {
      await start([square(0, 0)], "move");
      drag([50, 50], [80, 50]);
      expect(hasCorner(geometryOf(1), 30, 0)).toBe(true);
      expect(state).toMatchObject({ dirty: true, undoLabel: "Move feature" });
      editor.undo();
      expect(hasCorner(geometryOf(1), 0, 0)).toBe(true);
      expect(state).toMatchObject({ dirty: false, redoLabel: "Move feature" });
      editor.redo();
      expect(hasCorner(geometryOf(1), 30, 0)).toBe(true);
    });

    it("saves, and continues with the ids from the database", async () => {
      await start([square(0, 0)], "add");
      draw([200, 0], [250, 0], [250, 50]);
      editor.addDrawn({ name: "New" });
      const [id] = [...selection];
      expect(id).toBeLessThan(0);
      store.mockResolvedValue({
        layer: { ...layer, data_version: 2 },
        saved: [{ id: id as number, fid: 7, hash: "h7" }],
      });
      const saved = await editor.save();
      expect(saved?.data_version).toBe(2);
      expect(store.mock.calls[0]?.[1]).toMatchObject({
        added: [{ id, values: { name: "New" } }],
        updated: [],
        deleted: [],
        overwrite: false,
      });
      expect([...selection]).toEqual([7]);
      expect(editor.features.has(7)).toBe(true);
      expect([...hidden].sort()).toEqual([1, 7]);
      expect(state).toMatchObject({ dirty: false, undoLabel: null });
    });

    it("keeps the changes when saving fails", async () => {
      await start([square(0, 0)], "move");
      drag([50, 50], [80, 50]);
      store.mockRejectedValue(new Error("conflict"));
      await expect(editor.save()).rejects.toThrow("conflict");
      expect(state).toMatchObject({ dirty: true, busy: false });
    });

    it("does not send a request when nothing changed", async () => {
      await start([square(0, 0)], "select");
      expect(await editor.save()).toBeNull();
      expect(store).not.toHaveBeenCalled();
    });

    it("discards all changes", async () => {
      await start([square(0, 0)], "move");
      drag([50, 50], [80, 50]);
      editor.discard();
      expect(hasCorner(geometryOf(1), 0, 0)).toBe(true);
      expect(state?.dirty).toBe(false);
    });

    it("clears the map when it stops", async () => {
      await start([square(0, 0)], "add");
      click([10, 10]);
      editor.stop();
      expect(state).toBeNull();
      expect(hidden.size).toBe(0);
      expect(sourceAt(0).getFeatures()).toHaveLength(0);
      expect(sourceAt(1).getFeatures()).toHaveLength(0);
    });

    it("leaves the map alone without a tool", async () => {
      await start([square(0, 0)], "select");
      editor.setTool(null);
      expect(send("pointerdown", [50, 50])).toBe(true);
      expect(send("click", [50, 50])).toBe(true);
    });
  });

  describe("selecting", () => {
    it("selects by click, adds with shift and clears on empty ground", async () => {
      await start([square(0, 0), square(200, 0)], "select");
      click([50, 50]);
      expect([...selection]).toEqual([1]);
      click([250, 50], { shiftKey: true });
      expect([...selection]).toEqual([1, 2]);
      click([50, 50], { shiftKey: true });
      expect([...selection]).toEqual([2]);
      click([150, 200]);
      expect(selection.size).toBe(0);
    });

    it("selects with a box", async () => {
      await start([square(0, 0), square(200, 0)], "select");
      drag([-20, -20], [220, 20], { shiftKey: true });
      expect([...selection].sort()).toEqual([1, 2]);
    });

    it("deletes the selected features in one step", async () => {
      await start([square(0, 0), square(200, 0)], "select");
      editor.deleteSelected();
      expect(onMessage).toHaveBeenCalled();
      editor.setSelection(new Set([1, 2]));
      editor.deleteSelected();
      expect(editor.features.size).toBe(0);
      expect(selection.size).toBe(0);
      // The tiles must not show them again.
      expect([...hidden].sort()).toEqual([1, 2]);
      editor.undo();
      expect(editor.features.size).toBe(2);
    });
  });

  describe("drawing", () => {
    it("draws a polygon and waits for its attributes", async () => {
      await start([], "add");
      draw([200, 0], [250, 0], [250, 50]);
      expect(onDrawn).toHaveBeenCalledTimes(1);
      expect(onDrawn.mock.calls[0]?.[0].type).toBe("MultiPolygon");
      expect(editor.features.size).toBe(0);
      click([300, 300]);
      expect(state?.sketched).toBe(0);
      editor.dropDrawn();
      expect(state?.dirty).toBe(false);
    });

    it("finishes with a double click, without an extra point", async () => {
      await start([], "add", { ...layer, geom_type: "LINESTRING" });
      click([0, 0]);
      click([50, 0]);
      click([100, 0]);
      send("click", [100, 0]);
      send("dblclick", [100, 0]);
      expect(positions(onDrawn.mock.calls[0]?.[0])).toHaveLength(3);
    });

    it("goes on when two fast clicks are far apart", async () => {
      await start([], "add");
      click([0, 0]);
      click([50, 0]);
      send("dblclick", [50, 0]);
      expect(state?.sketched).toBe(2);
      expect(onDrawn).not.toHaveBeenCalled();
    });

    it("finishes with a right click", async () => {
      await start([], "add");
      for (const p of [
        [0, 0],
        [50, 0],
        [50, 50],
      ])
        click(p);
      const event = new Event("contextmenu", { cancelable: true });
      map.getViewport()?.dispatchEvent(event);
      expect(event.defaultPrevented).toBe(true);
      expect(onDrawn).toHaveBeenCalledTimes(1);
    });

    it("places points with one click", async () => {
      await start([], "add", { ...layer, geom_type: "MultiPoint" });
      click([5, 5]);
      expect(onDrawn.mock.calls[0]?.[0]).toEqual({
        type: "MultiPoint",
        coordinates: [[5, 5]],
      });
    });

    it("undo removes the last point of the sketch", async () => {
      await start([], "add");
      click([0, 0]);
      click([50, 0]);
      editor.undo();
      expect(state?.sketched).toBe(1);
      expect(editor.cancel()).toBe(true);
      expect(state?.sketched).toBe(0);
      expect(editor.cancel()).toBe(false);
    });

    it("asks for more points instead of finishing too early", async () => {
      await start([], "add");
      draw([0, 0], [50, 0]);
      expect(onDrawn).not.toHaveBeenCalled();
      expect(state?.sketched).toBe(2);
      expect(onMessage).toHaveBeenCalled();
    });

    it("snaps to a corner", async () => {
      await start([square(0, 0)], "add");
      draw([104, 97], [150, 97], [150, 150]);
      expect(hasCorner(onDrawn.mock.calls[0]?.[0], 100, 100)).toBe(true);
    });

    it("does not snap when snapping is off", async () => {
      await start([square(0, 0)], "add");
      editor.setSnapping({ ...DEFAULT_SNAPPING, enabled: false }, []);
      draw([104, 97], [150, 97], [150, 150]);
      expect(hasCorner(onDrawn.mock.calls[0]?.[0], 104, 97)).toBe(true);
    });

    it("snaps to another layer", async () => {
      const other = { ...layer, id: "v2" };
      query.mockImplementation(async (id) => ({
        features:
          id === "v2" ? [{ fid: 9, hash: "h", geometry: square(300, 0) }] : [],
        truncated: false,
      }));
      editor.setSnapping(DEFAULT_SNAPPING, [layer, other]);
      editor.start(layer);
      editor.setTool("add");
      await vi.waitFor(() => expect(query).toHaveBeenCalledTimes(2));
      await vi.waitFor(() => expect(state?.status).toBe("ready"));
      draw([296, 3], [250, 40], [250, 0]);
      expect(hasCorner(onDrawn.mock.calls[0]?.[0], 300, 0)).toBe(true);
    });
  });

  describe("construction", () => {
    const roads = { ...layer, geom_type: "LINESTRING" };

    it("places a point at a locked distance and angle", async () => {
      await start([], "add", roads);
      click([0, 0]);
      editor.setLocks({ distance: 100, angle: 90 });
      editor.enter();
      expect(state?.sketched).toBe(2);
      // The locks hold for one segment.
      expect(state?.locks).toMatchObject({ distance: null, angle: null });
      editor.enter();
      const [, end] = positions(onDrawn.mock.calls[0]?.[0]);
      expect(end?.[0]).toBeCloseTo(0, 6);
      // 100 m on the sphere, a little more in map units.
      expect(end?.[1]).toBeGreaterThan(99);
      expect(end?.[1]).toBeLessThan(101);
    });

    it("places nothing until the locks leave one possible point", async () => {
      await start([], "add", roads);
      editor.setLocks({ distance: 100, angle: 0 });
      // There is no point yet to measure from.
      expect(editor.placeLocked()).toBe(false);
      editor.setLocks({ distance: null, angle: null });
      click([0, 0]);
      expect(editor.placeLocked()).toBe(false);
      editor.setLocks({ distance: 100 });
      expect(editor.placeLocked()).toBe(false);
      expect(state?.sketched).toBe(1);
      editor.setLocks({ angle: 0 });
      expect(editor.placeLocked()).toBe(true);
      expect(state?.sketched).toBe(2);
    });

    it("puts a vertex that is being moved at a typed place", async () => {
      await start([square(0, 0)], "vertex");
      click([100, 100]);
      expect(state?.holding).toBe(true);
      send("pointermove", [120, 130]);
      // Typed as longitude and latitude.
      const [x, y] = toLonLat([150, 160]);
      editor.setLocks({ x, y });
      expect(editor.placeLocked()).toBe(true);
      expect(state?.holding).toBe(false);
      expect(hasCorner(geometryOf(1), 150, 160)).toBe(true);
      expect(hasCorner(geometryOf(1), 100, 100)).toBe(false);
    });

    it("follows the direction of a picked line", async () => {
      await start([line([0, 200], [100, 300])], "add", roads);
      click([0, 0]);
      editor.pickDirection("perpendicular");
      expect(state?.picking).toBe("perpendicular");
      click([50, 250]);
      expect(state?.picking).toBeNull();
      click([-50, 60]);
      editor.enter();
      const [, end] = positions(onDrawn.mock.calls[0]?.[0]);
      expect(end).toBeDefined();
      expect(end![0]).toBeLessThan(-10);
      expect(end![0]! + end![1]!).toBeCloseTo(0, 3);
    });

    it("reads distance and angle at the pointer", async () => {
      await start([], "add", roads);
      click([0, 0]);
      send("pointermove", [0, 50]);
      const reading = onReading.mock.lastCall?.[0];
      expect(reading.angle).toBeCloseTo(90);
      expect(reading.distance).toBeCloseTo(50, 0);
    });
  });

  describe("vertex tool", () => {
    it("drags a vertex", async () => {
      await start([square(0, 0)], "vertex");
      drag([100, 100], [140, 140]);
      expect(hasCorner(geometryOf(1), 140, 140)).toBe(true);
      expect(hasCorner(geometryOf(1), 100, 100)).toBe(false);
      expect(state?.undoLabel).toBe("Move vertex");
    });

    it("moves a vertex with two clicks", async () => {
      await start([square(0, 0)], "vertex");
      click([100, 100]);
      expect(state?.holding).toBe(true);
      click([140, 140]);
      expect(hasCorner(geometryOf(1), 140, 140)).toBe(true);
    });

    it("adds a vertex on an edge", async () => {
      await start([square(0, 0)], "vertex");
      drag([50, 100], [50, 130]);
      expect(positions(geometryOf(1))).toHaveLength(6);
      expect(hasCorner(geometryOf(1), 50, 130)).toBe(true);
    });

    it("keeps the first and last point of a ring together", async () => {
      await start([square(0, 0)], "vertex");
      drag([0, 0], [-30, -30]);
      const ring = positions(geometryOf(1));
      expect(ring[0]).toEqual(ring.at(-1));
      expect(ring).toHaveLength(5);
    });

    it("moves only one feature without topological editing", async () => {
      await start([square(0, 0), square(100, 0)], "vertex");
      editor.setSelection(new Set([1]));
      drag([100, 100], [130, 140]);
      expect(hasCorner(geometryOf(1), 130, 140)).toBe(true);
      expect(hasCorner(geometryOf(2), 100, 100)).toBe(true);
    });

    it("moves the shared vertex of neighbours in one step", async () => {
      await start([square(0, 0), square(100, 0)], "vertex");
      editor.setSnapping({ ...DEFAULT_SNAPPING, topological: true }, []);
      drag([100, 100], [130, 140]);
      expect(hasCorner(geometryOf(1), 130, 140)).toBe(true);
      expect(hasCorner(geometryOf(2), 130, 140)).toBe(true);
      editor.undo();
      expect(hasCorner(geometryOf(1), 100, 100)).toBe(true);
      expect(hasCorner(geometryOf(2), 100, 100)).toBe(true);
    });

    it("deletes the vertex under the pointer, but not the last corners", async () => {
      await start([square(0, 0)], "vertex");
      send("pointermove", [100, 100]);
      editor.deleteSelected();
      expect(positions(geometryOf(1))).toHaveLength(4);
      send("pointermove", [0, 0]);
      editor.deleteSelected();
      expect(positions(geometryOf(1))).toHaveLength(4);
      expect(onMessage).toHaveBeenCalledWith(
        expect.stringContaining("needs this vertex"),
        "error",
      );
    });

    it("says when a border crosses itself", async () => {
      await start([square(0, 0)], "vertex");
      drag([100, 100], [50, -50]);
      expect(onMessage).toHaveBeenCalledWith(
        expect.stringContaining("crosses itself"),
        "error",
      );
    });
  });

  describe("moving and transforming", () => {
    it("lets the map pan where there is no feature", async () => {
      await start([square(0, 0)], "move");
      expect(send("pointerdown", [400, 200])).toBe(true);
      expect(send("pointerdrag", [410, 200])).toBe(true);
    });

    it("copies a feature with its attributes", async () => {
      await start([square(0, 0)], "copy");
      drag([50, 50], [250, 50]);
      expect(editor.features.size).toBe(2);
      const [id] = [...selection];
      expect(id).toBeLessThan(0);
      expect(editor.features.get(id as number)?.copyFrom).toBe(1);
      expect(hasCorner(geometryOf(1), 0, 0)).toBe(true);
    });

    it("rotates clockwise and scales by typed values", async () => {
      await start([square(0, 0)], "rotate");
      editor.rotateSelected(90);
      expect(state?.dirty).toBe(false);
      editor.setSelection(new Set([1]));
      editor.rotateSelected(45);
      expect(hasCorner(geometryOf(1), 50, 50 + Math.SQRT2 * 50)).toBe(true);
      editor.undo();
      editor.scaleSelected(2);
      expect(hasCorner(geometryOf(1), -50, -50)).toBe(true);
    });

    it("rotates with the mouse", async () => {
      await start([square(0, 0)], "rotate");
      drag([90, 50], [50, 90]);
      expect(state?.undoLabel).toBe("Rotate feature");
      expect(hasCorner(geometryOf(1), 0, 0)).toBe(true);
    });

    it("gives up a move with cancel", async () => {
      await start([square(0, 0)], "move");
      click([50, 50]);
      send("pointermove", [80, 80]);
      expect(editor.cancel()).toBe(true);
      expect(state).toMatchObject({ holding: false, dirty: false });
    });
  });

  describe("shapes and parts", () => {
    it("splits a feature and copies the attributes", async () => {
      await start([square(0, 0)], "split");
      draw([30, -20], [30, 120]);
      expect(editor.features.size).toBe(2);
      expect(hasCorner(geometryOf(1), 100, 100)).toBe(true);
      const [, piece] = [...editor.features.values()];
      expect(piece?.copyFrom).toBe(1);
      expect(state?.undoLabel).toBe("Split feature");
    });

    it("says when a line cuts nothing", async () => {
      await start([square(0, 0)], "split");
      draw([30, -20], [30, 50]);
      expect(editor.features.size).toBe(1);
      expect(onMessage).toHaveBeenCalledWith(expect.any(String), "error");
    });

    it("reshapes an edge", async () => {
      await start([square(0, 0)], "reshape");
      draw([20, 80], [20, 140], [80, 140], [80, 80]);
      expect(hasCorner(geometryOf(1), 20, 140)).toBe(true);
    });

    it("merges into the chosen feature", async () => {
      await start([square(0, 0), square(100, 0)], "select");
      editor.setSelection(new Set([1, 2]));
      editor.mergeSelected(2);
      expect([...editor.features.keys()]).toEqual([2]);
      expect(hasCorner(geometryOf(2), 0, 0)).toBe(true);
      expect([...selection]).toEqual([2]);
    });

    it("adds, fills and deletes a hole", async () => {
      await start([square(0, 0)], "addRing");
      draw([30, 30], [70, 30], [70, 70]);
      expect(positions(geometryOf(1))).toHaveLength(9);
      editor.setTool("fillRing");
      click([60, 40]);
      expect(positions(onDrawn.mock.calls[0]?.[0])).toHaveLength(4);
      editor.dropDrawn();
      editor.setTool("deleteRing");
      click([60, 40]);
      expect(positions(geometryOf(1))).toHaveLength(5);
      click([60, 40]);
      expect(onMessage).toHaveBeenCalledWith("There is no hole here.", "info");
    });

    it("adds and deletes a part", async () => {
      await start([square(0, 0)], "addPart");
      click([200, 0]);
      expect(state?.sketched).toBe(0);
      editor.setSelection(new Set([1]));
      draw([200, 0], [250, 0], [250, 50]);
      expect(geometryOf(1)?.coordinates).toHaveLength(2);
      editor.setTool("deletePart");
      click([240, 20]);
      expect(geometryOf(1)?.coordinates).toHaveLength(1);
      click([50, 50]);
      expect(geometryOf(1)?.coordinates).toHaveLength(1);
    });

    it("offsets into a new feature or in place", async () => {
      await start([square(0, 0)], "offset");
      offset.mockResolvedValue({
        type: "Polygon",
        coordinates: square(-10, -10, 120).coordinates[0] as Position[][],
      });
      editor.setSelection(new Set([1]));
      await editor.offsetSelected(10, { join: "mitre", replace: false });
      expect(editor.features.size).toBe(2);
      editor.undo();
      editor.setSelection(new Set([1]));
      await editor.offsetSelected(10, { join: "mitre", replace: true });
      expect(editor.features.size).toBe(1);
      expect(geometryOf(1)?.type).toBe("MultiPolygon");
      expect(hasCorner(geometryOf(1), -10, -10)).toBe(true);
    });

    it("previews and applies simplifying", async () => {
      await start([line([0, 0], [50, 1], [100, 0])], "simplify", {
        ...layer,
        geom_type: "LINESTRING",
      });
      editor.setSelection(new Set([1]));
      editor.previewSimplify(5);
      expect(sourceAt(1).getFeatures()).toHaveLength(1);
      expect(state?.dirty).toBe(false);
      editor.simplifySelected(5);
      expect(positions(geometryOf(1))).toHaveLength(2);
    });
  });
});
