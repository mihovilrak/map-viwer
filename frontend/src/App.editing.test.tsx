/** Geometry editing seen from the user interface; the map is a mock. */
import "@testing-library/jest-dom/vitest";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/preact";
import { beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import type { EditGeometry, LayerMetadata } from "./api";
import type { EditState } from "./edit/EditController";
import {
  axiosError,
  axiosSpies,
  controllerSpies,
  editor,
  editorSpies,
  lastController,
  pointLayer,
  rasterLayer,
  resetMocks,
  tableFields,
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

const idle: EditState = {
  layerId: "v1",
  family: "line",
  dirty: false,
  busy: false,
  undoLabel: null,
  redoLabel: null,
  status: "ready",
  error: "",
  sketched: 0,
  holding: false,
  picking: null,
  locks: {
    distance: null,
    angle: null,
    relative: false,
    x: null,
    y: null,
    direction: null,
  },
  snapTooMany: [],
};

/** What the user drew. */
const drawn: EditGeometry = {
  type: "LineString",
  coordinates: [
    [0, 0],
    [5, 5],
  ],
};

let current: EditState = idle;

/** Report a new editor state, like the real editor does. */
const report = (change: Partial<EditState> | null) =>
  act(() => {
    current = { ...current, ...change };
    lastController.callbacks.edit?.onState?.(change && current);
  });

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const press = (key: string, options: object = {}) =>
  fireEvent.keyDown(document, { key, ...options });
const lastTool = () => controllerSpies.setTool.mock.lastCall?.[0] as unknown;

let served: LayerMetadata[] = [];
let fields = tableFields;

/** Render the app and start editing the roads. */
async function startEditing(): Promise<void> {
  render(<App />);
  fireEvent.click(await screen.findByText("roads"));
  fireEvent.click(button("Toggle editing"));
  await waitFor(() => expect(controllerSpies.startEditing).toHaveBeenCalled());
  await screen.findByRole("toolbar", { name: "Editing tools" });
}

beforeEach(() => {
  resetMocks();
  vi.mocked(toast.error).mockClear();
  vi.mocked(toast.success).mockClear();
  current = idle;
  served = [vectorLayer, pointLayer, rasterLayer];
  fields = tableFields;
  axiosSpies.get.mockImplementation((url: string) =>
    Promise.resolve({
      data: url.endsWith("/fields")
        ? fields
        : url.includes("/legend")
          ? { kind: "continuous", entries: [], min: 0, max: 1 }
          : served,
    }),
  );
  controllerSpies.startEditing.mockImplementation((layer: LayerMetadata) => {
    editor.layerId = layer.id;
    current = { ...idle, layerId: layer.id };
    lastController.callbacks.edit?.onState?.(current);
  });
  editorSpies.stop.mockImplementation(() => {
    editor.layerId = null;
    lastController.callbacks.edit?.onState?.(null);
  });
});

describe("starting and stopping", () => {
  it("edits the selected layer and goes back to panning", async () => {
    await startEditing();
    expect(controllerSpies.startEditing.mock.lastCall?.[0]).toMatchObject({
      id: "v1",
    });
    expect(lastTool()).toBe("select");
    expect(screen.getByTitle("Being edited")).toBeInTheDocument();

    fireEvent.click(button("Stop Editing"));
    expect(editorSpies.stop).toHaveBeenCalledTimes(1);
    expect(
      screen.queryByRole("toolbar", { name: "Editing tools" }),
    ).not.toBeInTheDocument();
    expect(lastTool()).toBe("pan");
    expect(toast.error).not.toHaveBeenCalled();
  });

  it("does not offer editing for rasters", async () => {
    render(<App />);
    fireEvent.click(await screen.findByText("dem"));
    expect(button("Toggle editing")).toBeDisabled();
  });

  it("does not let the edited layer be removed", async () => {
    await startEditing();
    expect(button(/^Remove layer/)).toBeDisabled();
    fireEvent.click(screen.getByText("cities"));
    expect(button(/^Remove layer/)).toBeEnabled();
  });

  it("asks before stopping with changes, and can save them", async () => {
    await startEditing();
    report({ dirty: true });
    fireEvent.click(button("Stop Editing"));
    const dialog = screen.getByRole("dialog", { name: "Unsaved Changes" });
    expect(editorSpies.stop).not.toHaveBeenCalled();

    editorSpies.save.mockResolvedValue({ ...vectorLayer, data_version: 2 });
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }));
    await waitFor(() => expect(editorSpies.stop).toHaveBeenCalled());
    expect(toast.success).toHaveBeenCalledWith('Saved "roads"');
  });

  it("can stop without saving, or keep editing", async () => {
    await startEditing();
    report({ dirty: true });
    fireEvent.click(button("Stop Editing"));
    fireEvent.click(button("Cancel"));
    expect(editorSpies.stop).not.toHaveBeenCalled();

    fireEvent.click(button("Stop Editing"));
    const dialog = screen.getByRole("dialog", { name: "Unsaved Changes" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Discard" }));
    expect(editorSpies.stop).toHaveBeenCalled();
    expect(editorSpies.save).not.toHaveBeenCalled();
  });

  it("asks before moving on to another layer", async () => {
    await startEditing();
    report({ dirty: true });
    fireEvent.click(screen.getByText("cities"));
    fireEvent.click(button("Toggle editing"));
    expect(controllerSpies.startEditing).toHaveBeenCalledTimes(1);
    const dialog = screen.getByRole("dialog", { name: "Unsaved Changes" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Discard" }));
    expect(controllerSpies.startEditing.mock.lastCall?.[0]).toMatchObject({
      id: "p1",
    });
  });

  it("says so when the layer goes away", async () => {
    await startEditing();
    editor.layerId = null;
    report(null);
    expect(toast.error).toHaveBeenCalledWith(
      "Editing stopped: the layer was removed.",
    );
  });

  it("warns before the page is left with changes", async () => {
    await startEditing();
    const leave = () => {
      const event = new Event("beforeunload", { cancelable: true });
      window.dispatchEvent(event);
      return event.defaultPrevented;
    };
    expect(leave()).toBe(false);
    report({ dirty: true });
    expect(leave()).toBe(true);
    report({ dirty: false });
    expect(leave()).toBe(false);
  });
});

describe("shortcuts", () => {
  it("undoes, redoes, saves and deletes", async () => {
    await startEditing();
    press("z", { ctrlKey: true });
    expect(editorSpies.undo).toHaveBeenCalledTimes(1);
    press("Z", { ctrlKey: true, shiftKey: true });
    press("y", { ctrlKey: true });
    expect(editorSpies.redo).toHaveBeenCalledTimes(2);
    press("Delete");
    expect(editorSpies.deleteSelected).toHaveBeenCalledTimes(1);
    press("s", { ctrlKey: true });
    expect(editorSpies.save).toHaveBeenCalledTimes(1);
  });

  it("leaves undo in text inputs to the browser", async () => {
    await startEditing();
    fireEvent.click(button("Add feature"));
    const input = screen.getByLabelText("Distance");
    fireEvent.keyDown(input, { key: "z", ctrlKey: true });
    fireEvent.keyDown(input, { key: "Delete" });
    expect(editorSpies.undo).not.toHaveBeenCalled();
    expect(editorSpies.deleteSelected).not.toHaveBeenCalled();
  });

  it("does nothing when no layer is edited", async () => {
    render(<App />);
    await screen.findByText("roads");
    press("z", { ctrlKey: true });
    press("Delete");
    expect(editorSpies.undo).not.toHaveBeenCalled();
    expect(editorSpies.deleteSelected).not.toHaveBeenCalled();
  });

  it("gives up the sketch first, then the tool", async () => {
    await startEditing();
    fireEvent.click(button("Add feature"));
    editorSpies.cancel.mockReturnValueOnce(true);
    press("Escape");
    expect(lastTool()).toBe("add");
    press("Escape");
    expect(lastTool()).not.toBe("add");
  });

  it("finishes with Enter only when there is something to finish", async () => {
    await startEditing();
    fireEvent.click(button("Add feature"));
    press("Enter");
    expect(editorSpies.enter).not.toHaveBeenCalled();
    report({ sketched: 2 });
    press("Enter");
    expect(editorSpies.enter).toHaveBeenCalledTimes(1);
  });

  it("switches snapping, and remembers it", async () => {
    await startEditing();
    const before = button(/^Snapping \(S\)/).getAttribute("aria-pressed");
    press("s");
    const after = button(/^Snapping \(S\)/).getAttribute("aria-pressed");
    expect(after).not.toBe(before);
    const passed = editorSpies.setSnapping.mock.lastCall?.[0] as {
      enabled: boolean;
    };
    expect(String(passed.enabled)).toBe(after);
    await waitFor(() =>
      expect(JSON.stringify({ ...localStorage })).toContain("snapping"),
    );
  });

  it("jumps to a construction field while drawing", async () => {
    await startEditing();
    press("d");
    expect(screen.queryByLabelText("Distance")).not.toBeInTheDocument();
    fireEvent.click(button("Add feature"));
    press("d");
    await waitFor(() =>
      expect(screen.getByLabelText("Distance")).toHaveFocus(),
    );
  });
});

describe("features", () => {
  it("asks for the attributes of a drawn feature", async () => {
    await startEditing();
    await waitFor(() =>
      expect(axiosSpies.get).toHaveBeenCalledWith(
        expect.stringContaining("/fields"),
      ),
    );
    act(() => lastController.callbacks.edit?.onDrawn?.(drawn));
    const dialog = await screen.findByRole("dialog", { name: "New Feature" });
    fireEvent.input(within(dialog).getByLabelText(/^name/), {
      target: { value: "Ilica" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Add" }));
    expect(editorSpies.addDrawn).toHaveBeenCalledWith({ name: "Ilica" });
    expect(dialog).not.toBeInTheDocument();
  });

  it("drops the feature when the form is cancelled", async () => {
    await startEditing();
    act(() => lastController.callbacks.edit?.onDrawn?.(drawn));
    await screen.findByRole("dialog", { name: "New Feature" });
    fireEvent.click(button("Cancel"));
    expect(editorSpies.dropDrawn).toHaveBeenCalled();
    expect(editorSpies.addDrawn).not.toHaveBeenCalled();
  });

  it("does not ask when the layer has no fields", async () => {
    fields = [];
    await startEditing();
    await act(() => new Promise((done) => setTimeout(done)));
    act(() => lastController.callbacks.edit?.onDrawn?.(drawn));
    expect(editorSpies.addDrawn).toHaveBeenCalledWith({});
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("merges into the feature that the user picks", async () => {
    await startEditing();
    expect(button(/^Merge selected features/)).toBeDisabled();
    act(() => lastController.callbacks.edit?.onSelection?.(new Set([4, -1])));
    fireEvent.click(button(/^Merge selected features/));
    const dialog = screen.getByRole("dialog", { name: "Merge Features" });
    fireEvent.click(within(dialog).getByLabelText(/^New feature 1/));
    fireEvent.click(within(dialog).getByRole("button", { name: "Merge" }));
    expect(editorSpies.mergeSelected).toHaveBeenCalledWith(-1);
  });

  it("asks before it discards", async () => {
    await startEditing();
    report({ dirty: true });
    fireEvent.click(button(/^Discard changes/));
    expect(editorSpies.discard).not.toHaveBeenCalled();
    const dialog = screen.getByRole("dialog", { name: "Discard Changes" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Discard" }));
    expect(editorSpies.discard).toHaveBeenCalledTimes(1);
  });
});

describe("saving problems", () => {
  const refusal = (reason: string, status: number, ids: number[]) =>
    Object.assign(new Error("refused"), {
      isAxiosError: true,
      response: { status, data: { detail: "It is wrong.", reason, ids } },
    });

  const saveWith = async (error: Error) => {
    await startEditing();
    report({ dirty: true });
    editorSpies.save.mockRejectedValueOnce(error);
    fireEvent.click(button(/^Save changes/));
  };

  it("can overwrite what someone else changed", async () => {
    await saveWith(refusal("changed", 409, [7]));
    const dialog = await screen.findByRole("dialog", {
      name: "Changed by Someone Else",
    });
    editorSpies.save.mockResolvedValueOnce(vectorLayer);
    fireEvent.click(within(dialog).getByRole("button", { name: "Overwrite" }));
    expect(editorSpies.save).toHaveBeenLastCalledWith({ overwrite: true });
    await waitFor(() => expect(toast.success).toHaveBeenCalled());
  });

  it("keeps the first answer when a second problem follows", async () => {
    await saveWith(refusal("changed", 409, [7]));
    await screen.findByRole("dialog", { name: "Changed by Someone Else" });
    editorSpies.save.mockRejectedValueOnce(refusal("invalid", 400, [7]));
    fireEvent.click(button("Overwrite"));
    await screen.findByRole("dialog", { name: "Invalid Geometry" });
    editorSpies.save.mockResolvedValueOnce(vectorLayer);
    fireEvent.click(button("Save Anyway"));
    expect(editorSpies.save).toHaveBeenLastCalledWith({
      overwrite: true,
      allowInvalid: true,
    });
  });

  it("shows the features in question", async () => {
    editor.features = new Map([
      [
        7,
        {
          geometry: {
            type: "LineString",
            coordinates: [
              [0, 0],
              [10, 20],
            ],
          },
          values: {},
        },
      ],
    ]);
    await saveWith(refusal("rejected", 400, [7]));
    await screen.findByRole("dialog", { name: "Changes Not Saved" });
    fireEvent.click(button("Show Features"));
    expect(controllerSpies.zoomToFeatures).toHaveBeenCalledWith([0, 0, 10, 20]);
  });

  it("reports other errors and keeps the changes", async () => {
    await saveWith(axiosError("The database is down.", 503));
    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith(
        "Save failed: The database is down.",
      ),
    );
    expect(editorSpies.stop).not.toHaveBeenCalled();
    expect(editorSpies.discard).not.toHaveBeenCalled();
  });
});

describe("new layers", () => {
  it("creates a layer and starts drawing in it", async () => {
    render(<App />);
    await screen.findByText("roads");
    fireEvent.click(button("New Layer"));
    const dialog = screen.getByRole("dialog", { name: "New Layer" });
    fireEvent.input(within(dialog).getByLabelText("Name"), {
      target: { value: "parcels" },
    });
    const parcels: LayerMetadata = {
      ...vectorLayer,
      id: "n1",
      name: "parcels",
      geom_type: "MULTIPOLYGON",
      bbox: null,
      bbox_lonlat: null,
    };
    axiosSpies.post.mockImplementation(() => {
      served = [...served, parcels];
      return Promise.resolve({ data: parcels });
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Create" }));
    await waitFor(() =>
      expect(controllerSpies.startEditing.mock.lastCall?.[0]).toMatchObject({
        id: "n1",
      }),
    );
    await waitFor(() => expect(lastTool()).toBe("add"));
  });
});

it("locks the fields of the edited layer in the attribute table", async () => {
  axiosSpies.post.mockResolvedValue({
    data: { total: 0, matched: 0, fields: tableFields, rows: [] },
  });
  await startEditing();
  fireEvent.click(button(/^Open attribute table/));
  expect(
    await screen.findByRole("button", { name: /^Add field/ }),
  ).toBeDisabled();
});
