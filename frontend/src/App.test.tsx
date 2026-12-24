import "@testing-library/jest-dom/vitest";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/preact";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App, {
  dropInOrder,
  identifyRasters,
  moveInOrder,
  reconcileOrder,
  unionExtent,
} from "./App";
import type { LayerMetadata } from "./api";
import {
  axiosError,
  axiosSpies,
  controllerSpies,
  lastController,
  pointLayer,
  rasterLayer,
  resetMocks,
  serveLayers,
  servePosts,
  vectorLayer,
} from "./test/mocks";
import { toast } from "./toast";

vi.mock(
  "./map/MapController",
  async () => (await import("./test/mocks")).mapControllerModule,
);
vi.mock("axios", async () => (await import("./test/mocks")).axiosModule);
vi.mock("./toast", () => ({
  toast: { error: vi.fn(), success: vi.fn(), info: vi.fn(), loading: vi.fn() },
}));
// The real dialog is covered by its own tests; here it only reports an upload.
vi.mock("./components/UploadDialog", async () => {
  const { pointLayer: uploaded } = await import("./test/mocks");
  return {
    UploadDialog: (props: {
      isOpen: boolean;
      onClose: () => void;
      onSuccess: (layer?: LayerMetadata | null) => void;
    }) =>
      props.isOpen ? (
        <div role="dialog" aria-label="Upload">
          <button type="button" onClick={() => props.onSuccess(uploaded)}>
            finish upload
          </button>
          <button type="button" onClick={props.onClose}>
            close upload
          </button>
        </div>
      ) : null,
  };
});

const layer = (
  id: string,
  bbox: LayerMetadata["bbox"] = null,
): LayerMetadata => ({
  ...vectorLayer,
  id,
  name: id,
  bbox,
});

/** Style passed to the controller for `id` in the latest sync call. */
const syncedStyle = (id: string) => {
  const calls = controllerSpies.sync.mock.calls;
  const last = calls[calls.length - 1] as [
    unknown,
    string[],
    Record<string, { visible: boolean; fill: string; colormap: string | null }>,
  ];
  return last[2][id];
};

const rowOf = (name: string) =>
  screen
    .getByRole("treeitem", { name })
    .querySelector<HTMLElement>(".tree-row")!;

beforeEach(resetMocks);
afterEach(() => vi.restoreAllMocks());

describe("pure helpers", () => {
  it("reconcileOrder keeps known ids and puts new layers on top, newest first", () => {
    const layers = [layer("a"), layer("b"), layer("c")];
    expect(reconcileOrder([], layers)).toEqual(["c", "b", "a"]);
    expect(reconcileOrder(["a", "gone", "b"], layers)).toEqual(["c", "a", "b"]);
  });

  it("moveInOrder handles every target and ignores unknown ids", () => {
    const order = ["a", "b", "c"];
    expect(moveInOrder(order, "c", "top")).toEqual(["c", "a", "b"]);
    expect(moveInOrder(order, "a", "bottom")).toEqual(["b", "c", "a"]);
    expect(moveInOrder(order, "b", "up")).toEqual(["b", "a", "c"]);
    expect(moveInOrder(order, "b", "down")).toEqual(["a", "c", "b"]);
    expect(moveInOrder(order, "a", "up")).toEqual(["a", "b", "c"]);
    expect(moveInOrder(order, "c", "down")).toEqual(["a", "b", "c"]);
    expect(moveInOrder(order, "x", "top")).toBe(order);
  });

  it("dropInOrder puts a layer before or after the target", () => {
    const order = ["a", "b", "c"];
    expect(dropInOrder(order, "a", "c", false)).toEqual(["b", "a", "c"]);
    expect(dropInOrder(order, "a", "c", true)).toEqual(["b", "c", "a"]);
    expect(dropInOrder(order, "a", "a", true)).toBe(order);
    expect(dropInOrder(order, "x", "a", true)).toBe(order);
    expect(dropInOrder(order, "a", "x", true)).toBe(order);
  });

  it("unionExtent covers all boxes and skips layers without one", () => {
    expect(
      unionExtent([
        layer("a", [0, 0, 1, 1]),
        layer("b", [-5, 2, 3, 9]),
        layer("c"),
      ]),
    ).toEqual([-5, 0, 3, 9]);
    expect(unionExtent([layer("c")])).toBeNull();
  });
});

describe("identifyRasters", () => {
  it("queries rasters containing the point and labels bands", async () => {
    const rgb = { ...rasterLayer, id: "r2", name: "ortho" };
    const broken = { ...rasterLayer, id: "r3", name: "broken" };
    const far = { ...rasterLayer, id: "r4", bbox_lonlat: [0, 0, 1, 1] };
    axiosSpies.get.mockImplementation((url: string) => {
      if (url.includes("/r3/")) {
        return Promise.reject(axiosError("gone", 404));
      }
      return Promise.resolve({
        data: {
          values: url.includes("/r2/")
            ? [
                { band: 1, value: 10, label: null },
                { band: 2, value: null, label: "x" },
              ]
            : [],
        },
      });
    });
    const results = await identifyRasters(
      [vectorLayer, rgb, broken, far as LayerMetadata, rasterLayer],
      [15, 45],
    );
    expect(results).toEqual([
      {
        layerId: "r2",
        layerName: "ortho",
        geometryType: "Raster",
        properties: { "Band 1": 10, "Band 2": null, "Band 2 class": "x" },
      },
    ]);
    expect(axiosSpies.get).toHaveBeenCalledTimes(3);
  });
});

describe("App", () => {
  it("shows the empty state and creates one map controller", async () => {
    serveLayers([]);
    const { unmount } = render(<App />);
    expect(
      screen.getByRole("heading", { name: "Map Viewer" }),
    ).toBeInTheDocument();
    expect(await screen.findByText("No layers yet.")).toBeInTheDocument();
    expect(lastController.count).toBe(1);
    expect(controllerSpies.setBasemap).toHaveBeenCalledWith("osm");
    act(() => unmount());
    await waitFor(() =>
      expect(controllerSpies.dispose).toHaveBeenCalledTimes(1),
    );
  });

  it("shows an error banner and retries", async () => {
    axiosSpies.get.mockRejectedValueOnce(axiosError("database down", 500));
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load layers: database down",
    );
    serveLayers([vectorLayer]);
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() =>
      expect(screen.queryByRole("alert")).not.toBeInTheDocument(),
    );
    expect(screen.getByRole("treeitem", { name: "roads" })).toBeInTheDocument();
  });

  it("lists layers newest first, syncs them and zooms to fit on first load", async () => {
    serveLayers([vectorLayer, pointLayer]);
    render(<App />);
    await screen.findByRole("treeitem", { name: "roads" });
    const names = screen
      .getAllByRole("treeitem")
      .map((el) => el.getAttribute("aria-label"));
    expect(names.slice(0, 2)).toEqual(["cities", "roads"]);
    await waitFor(() =>
      expect(controllerSpies.zoomToExtent).toHaveBeenCalledWith([0, 0, 10, 10]),
    );
    await waitFor(() => expect(syncedStyle("v1")?.visible).toBe(true));
    // Each layer gets its own palette colour.
    expect(syncedStyle("v1")?.fill).not.toBe(syncedStyle("p1")?.fill);
  });

  it("restores the saved view instead of zooming to the layers", async () => {
    localStorage.setItem(
      "mapviewer:v1",
      JSON.stringify({
        styles: {},
        order: [],
        basemap: "dark",
        view: { center: [1, 2], zoom: 7 },
      }),
    );
    serveLayers([vectorLayer]);
    render(<App />);
    await screen.findByRole("treeitem", { name: "roads" });
    expect(controllerSpies.zoomToExtent).not.toHaveBeenCalled();
    expect(controllerSpies.setBasemap).toHaveBeenCalledWith("dark");
  });

  it("toggles visibility from the checkbox and persists styles", async () => {
    serveLayers([vectorLayer]);
    render(<App />);
    fireEvent.click(
      await screen.findByRole("checkbox", { name: "Show roads" }),
    );
    await waitFor(() => expect(syncedStyle("v1")?.visible).toBe(false));
    const saved = JSON.parse(localStorage.getItem("mapviewer:v1")!);
    expect(saved.styles.v1.visible).toBe(false);
    expect(saved.order).toEqual(["v1"]);
  });

  it("removes a layer after confirmation", async () => {
    serveLayers([vectorLayer, pointLayer]);
    axiosSpies.delete.mockResolvedValue({});
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    render(<App />);
    fireEvent.click(
      await screen
        .findByRole("treeitem", { name: "roads" })
        .then(() => rowOf("roads")),
    );
    fireEvent.click(screen.getByRole("button", { name: "Remove layer…" }));
    expect(confirm).toHaveBeenCalled();
    await waitFor(() =>
      expect(
        screen.queryByRole("treeitem", { name: "roads" }),
      ).not.toBeInTheDocument(),
    );
    expect(axiosSpies.delete).toHaveBeenCalledWith(
      expect.stringContaining("/api/layers/v1"),
    );
    expect(toast.success).toHaveBeenCalledWith('Removed "roads"');
  });

  it("does nothing when removal is not confirmed, and reports failures", async () => {
    serveLayers([vectorLayer]);
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<App />);
    await screen.findByRole("treeitem", { name: "roads" });
    fireEvent.keyDown(rowOf("roads"), { key: "Delete" });
    expect(axiosSpies.delete).not.toHaveBeenCalled();

    confirm.mockReturnValue(true);
    axiosSpies.delete.mockRejectedValue(axiosError("locked", 409));
    fireEvent.keyDown(rowOf("roads"), { key: "Delete" });
    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith("Remove failed: locked"),
    );
    expect(screen.getByRole("treeitem", { name: "roads" })).toBeInTheDocument();
  });

  it("selects and zooms to an uploaded layer", async () => {
    serveLayers([]);
    render(<App />);
    await screen.findByText("No layers yet.");
    serveLayers([pointLayer]);
    fireEvent.click(screen.getByRole("button", { name: "Add Layer" }));
    fireEvent.click(screen.getByRole("button", { name: "finish upload" }));
    await waitFor(() =>
      expect(controllerSpies.zoomToLayer).toHaveBeenCalledWith(pointLayer),
    );
    expect(screen.getByRole("treeitem", { name: "cities" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    fireEvent.click(screen.getByRole("button", { name: "close upload" }));
    expect(
      screen.queryByRole("dialog", { name: "Upload" }),
    ).not.toBeInTheDocument();
  });

  it("switches tools with the keyboard, except while typing or in a dialog", async () => {
    serveLayers([vectorLayer]);
    render(<App />);
    await screen.findByRole("treeitem", { name: "roads" });
    fireEvent.keyDown(document, { key: "i" });
    expect(
      screen.getByRole("button", { name: "Identify features" }),
    ).toHaveAttribute("aria-pressed", "true");
    expect(controllerSpies.setTool).toHaveBeenLastCalledWith("identify");
    fireEvent.keyDown(document, { key: "=" });
    expect(controllerSpies.setTool).toHaveBeenLastCalledWith("zoomIn");
    fireEvent.keyDown(document, { key: "Escape" });
    expect(controllerSpies.setTool).toHaveBeenLastCalledWith("pan");
    fireEvent.keyDown(document, { key: "m", ctrlKey: true });
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Map scale" }), {
      key: "m",
    });
    fireEvent.keyDown(document, { key: "x" });
    expect(controllerSpies.setTool).toHaveBeenLastCalledWith("pan");

    fireEvent.click(screen.getByRole("button", { name: "Add Layer" }));
    fireEvent.keyDown(document, { key: "a" });
    expect(controllerSpies.setTool).toHaveBeenLastCalledWith("pan");
  });

  it("runs toolbar actions on the controller", async () => {
    serveLayers([vectorLayer]);
    render(<App />);
    await screen.findByRole("treeitem", { name: "roads" });
    act(() =>
      lastController.callbacks.onView?.({
        zoom: 9,
        scale: 25000,
        canBack: true,
        canForward: true,
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Previous extent" }));
    fireEvent.click(screen.getByRole("button", { name: "Next extent" }));
    expect(controllerSpies.back).toHaveBeenCalled();
    expect(controllerSpies.forward).toHaveBeenCalled();
    expect(screen.getByRole("textbox", { name: "Map scale" })).toHaveValue(
      "1:25,000",
    );

    controllerSpies.zoomToExtent.mockClear();
    fireEvent.click(
      screen.getByRole("button", { name: "Zoom to full extent" }),
    );
    expect(controllerSpies.zoomToExtent).toHaveBeenCalledWith([1, 2, 3, 4]);

    fireEvent.click(screen.getByRole("checkbox", { name: "Show roads" }));
    fireEvent.click(
      screen.getByRole("button", { name: "Zoom to full extent" }),
    );
    expect(controllerSpies.zoomFull).toHaveBeenCalled();

    act(() => lastController.callbacks.onMeasure?.("12.5 km"));
    expect(screen.getByText("12.5 km")).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: "Clear measurements and selection" }),
    );
    expect(controllerSpies.clearGraphics).toHaveBeenCalled();
    expect(screen.queryByText("12.5 km")).not.toBeInTheDocument();

    const scale = screen.getByRole("textbox", { name: "Map scale" });
    fireEvent.focus(scale);
    fireEvent.input(scale, { target: { value: "1:50 000" } });
    fireEvent.keyDown(scale, { key: "Enter" });
    fireEvent.blur(scale);
    expect(controllerSpies.setScale).toHaveBeenCalledWith(50000);
  });

  it("shows identify results and pointer coordinates", async () => {
    serveLayers([vectorLayer]);
    render(<App />);
    await screen.findByRole("treeitem", { name: "roads" });
    act(() => lastController.callbacks.onPointer?.([15.5, 45.25]));
    expect(screen.getByText("15.50000°, 45.25000°")).toBeInTheDocument();
    act(() =>
      lastController.callbacks.onIdentify?.(
        [
          {
            layerId: "v1",
            layerName: "roads",
            geometryType: "LineString",
            properties: { ref: "A1" },
          },
        ],
        [15.5, 45.25],
      ),
    );
    expect(screen.getByText("Identify Results")).toBeInTheDocument();
    expect(screen.getByText("A1")).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: "Close identify results" }),
    );
    expect(screen.queryByText("Identify Results")).not.toBeInTheDocument();
    expect(controllerSpies.clearGraphics).toHaveBeenCalled();
  });

  it("adds raster pixel values to identify results", async () => {
    serveLayers([vectorLayer, rasterLayer]);
    render(<App />);
    await screen.findByRole("treeitem", { name: "dem" });
    act(() => lastController.callbacks.onIdentify?.([], [15.5, 45.25]));
    expect(await screen.findByText("Urban")).toBeInTheDocument();
    expect(screen.getByText("Raster")).toBeInTheDocument();
    expect(axiosSpies.get).toHaveBeenCalledWith(
      expect.stringMatching(/\/api\/layers\/r1\/value$/),
      { params: { lon: 15.5, lat: 45.25 } },
    );
  });

  it("changes the basemap and moves layers from the context menu", async () => {
    serveLayers([vectorLayer, pointLayer]);
    render(<App />);
    await screen.findByRole("treeitem", { name: "roads" });
    fireEvent.click(screen.getByRole("radio", { name: "Esri Dark Gray" }));
    expect(controllerSpies.setBasemap).toHaveBeenLastCalledWith("dark");

    fireEvent.contextMenu(rowOf("roads"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Move to Top" }));
    await waitFor(() => {
      const names = screen
        .getAllByRole("treeitem")
        .map((el) => el.getAttribute("aria-label"));
      expect(names.slice(0, 2)).toEqual(["roads", "cities"]);
    });

    fireEvent.contextMenu(rowOf("cities"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Zoom to Layer" }));
    expect(controllerSpies.zoomToLayer).toHaveBeenCalledWith(pointLayer);
  });

  it("opens the attribute table and highlights its selection on the map", async () => {
    serveLayers([pointLayer, rasterLayer]);
    servePosts({ select: () => ({ fids: [1, 2] }) });
    render(<App />);
    await screen.findByRole("treeitem", { name: "cities" });
    fireEvent.click(rowOf("cities"));
    fireEvent.keyDown(document, { key: "F6" });
    await screen.findByText("city 1");
    fireEvent.click(screen.getByRole("button", { name: "Select all" }));
    await waitFor(() =>
      expect(controllerSpies.setSelection).toHaveBeenCalledWith(
        "p1",
        new Set([1, 2]),
      ),
    );
    fireEvent.keyDown(document, { key: "F6" });
    expect(screen.queryByRole("grid")).toBeNull();
  });

  it("keeps labels of a renamed field", async () => {
    serveLayers([pointLayer]);
    servePosts({
      "fields/rename": () => ({ ...pointLayer, data_version: 2 }),
    });
    render(<App />);
    await screen.findByRole("treeitem", { name: "cities" });
    act(() =>
      lastController.callbacks.onFields?.("p1", ["name", "population"]),
    );
    fireEvent.dblClick(rowOf("cities"));
    const dialog = screen.getByRole("dialog");
    fireEvent.click(within(dialog).getByRole("tab", { name: "Labels" }));
    fireEvent.change(within(dialog).getByRole("combobox"), {
      target: { value: "name" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "OK" }));
    fireEvent.click(rowOf("cities"));
    fireEvent.click(
      screen.getByRole("button", { name: /open attribute table/i }),
    );
    await screen.findByText("city 1");
    fireEvent.click(screen.getByRole("button", { name: "Rename field…" }));
    fireEvent.input(screen.getByLabelText("New name"), {
      target: { value: "title" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Rename" }));
    await waitFor(() =>
      expect(syncedStyle("p1")).toMatchObject({ labelField: "title" }),
    );
  });

  it("drops labels and identify results of a deleted field", async () => {
    serveLayers([pointLayer]);
    servePosts({
      "fields/delete": () => ({ ...pointLayer, data_version: 2 }),
    });
    vi.spyOn(window, "confirm").mockReturnValue(true);
    render(<App />);
    await screen.findByRole("treeitem", { name: "cities" });
    act(() =>
      lastController.callbacks.onFields?.("p1", ["name", "population"]),
    );
    fireEvent.dblClick(rowOf("cities"));
    const dialog = screen.getByRole("dialog");
    fireEvent.click(within(dialog).getByRole("tab", { name: "Labels" }));
    fireEvent.change(within(dialog).getByRole("combobox"), {
      target: { value: "population" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "OK" }));
    await waitFor(() =>
      expect(syncedStyle("p1")).toMatchObject({ labelField: "population" }),
    );
    act(() =>
      lastController.callbacks.onIdentify?.(
        [
          {
            layerId: "p1",
            layerName: "cities",
            geometryType: "Point",
            properties: { population: 1 },
          },
        ],
        [15.5, 45.25],
      ),
    );
    fireEvent.click(rowOf("cities"));
    fireEvent.click(
      screen.getByRole("button", { name: /open attribute table/i }),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Delete fields…" }),
    );
    await screen.findByText("city 1");
    fireEvent.click(screen.getByRole("checkbox", { name: /population/ }));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() =>
      expect(syncedStyle("p1")).toMatchObject({ labelField: null }),
    );
    expect(screen.queryByText("Identify Results")).toBeNull();
    const layers = controllerSpies.sync.mock.lastCall?.[0] as LayerMetadata[];
    expect(layers[0].data_version).toBe(2);
  });

  it("edits a vector style in the properties dialog; Cancel restores it", async () => {
    serveLayers([pointLayer]);
    render(<App />);
    await screen.findByRole("treeitem", { name: "cities" });
    act(() =>
      lastController.callbacks.onFields?.("p1", ["name", "population"]),
    );
    fireEvent.dblClick(rowOf("cities"));
    const dialog = screen.getByRole("dialog", {
      name: /Layer Properties — cities/,
    });
    fireEvent.input(within(dialog).getByLabelText("Fill colour"), {
      target: { value: "#ff0000" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(syncedStyle("p1")?.fill).toBe("#ff0000"));

    fireEvent.click(within(dialog).getByRole("tab", { name: "Labels" }));
    expect(
      within(dialog).getByRole("option", { name: "population" }),
    ).toBeInTheDocument();

    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await waitFor(() => expect(syncedStyle("p1")?.fill).not.toBe("#ff0000"));
  });

  it("loads raster legends and refetches them for a new colour ramp", async () => {
    serveLayers([rasterLayer]);
    render(<App />);
    expect(
      await screen.findByRole("button", { name: "Collapse legend" }),
    ).toBeInTheDocument();
    await waitFor(() =>
      expect(axiosSpies.get).toHaveBeenCalledWith(
        expect.stringContaining("/api/layers/r1/legend"),
        undefined,
      ),
    );
    expect(await screen.findByText("100")).toBeInTheDocument();

    fireEvent.click(rowOf("dem"));
    fireEvent.click(screen.getByRole("button", { name: "Layer properties…" }));
    const dialog = screen.getByRole("dialog");
    fireEvent.change(within(dialog).getByLabelText("Colour ramp"), {
      target: { value: "viridis" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "OK" }));
    await waitFor(() => expect(syncedStyle("r1")?.colormap).toBe("viridis"));
    await waitFor(() =>
      expect(axiosSpies.get).toHaveBeenCalledWith(
        expect.stringContaining("/api/layers/r1/legend"),
        { params: { colormap: "viridis" } },
      ),
    );

    fireEvent.click(screen.getByRole("button", { name: "Collapse all" }));
    expect(
      screen.getByRole("button", { name: "Expand legend" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Expand all" }));
    expect(
      screen.getByRole("button", { name: "Collapse legend" }),
    ).toBeInTheDocument();
  });
});
