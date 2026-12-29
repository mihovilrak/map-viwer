/** Tests of the tools and of plain tables in the whole application. */
import "@testing-library/jest-dom/vitest";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/preact";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import type { LayerMetadata } from "./api";
import {
  axiosSpies,
  bufferTool,
  controllerSpies,
  pointLayer,
  resetMocks,
  servePosts,
  tableFields,
  tableLayer,
  toolRun,
  toolSummary,
  vectorLayer,
} from "./test/mocks";
import { toast } from "./toast";
import type { ToolRun } from "./toolsApi";

vi.mock(
  "./map/MapController",
  async () => (await import("./test/mocks")).mapControllerModule,
);
vi.mock("axios", async () => (await import("./test/mocks")).axiosModule);
vi.mock("./toast", () => ({
  toast: { error: vi.fn(), success: vi.fn(), info: vi.fn(), loading: vi.fn() },
}));

/** What the server has; tests change it. */
let layers: LayerMetadata[];
let run: ToolRun;

beforeEach(() => {
  resetMocks();
  vi.clearAllMocks();
  layers = [vectorLayer, pointLayer];
  run = toolRun();
  axiosSpies.get.mockImplementation((url: string) =>
    Promise.resolve({
      data: url.endsWith("/api/layers")
        ? layers
        : url.endsWith("/api/tools")
          ? [toolSummary("Buffer"), toolSummary("Slope", { available: false })]
          : url.endsWith("/api/tools/buffer")
            ? bufferTool
            : url.includes("/api/tools/runs/")
              ? run
              : tableFields,
    }),
  );
  axiosSpies.post.mockImplementation(() => Promise.resolve({ data: run }));
});
afterEach(() => vi.restoreAllMocks());

/** Open the app, select the roads and open the buffer tool for them. */
async function openBuffer() {
  render(<App />);
  const roads = await screen.findByRole("treeitem", { name: "roads" });
  fireEvent.click(roads.querySelector(".tree-row")!);
  fireEvent.keyDown(document, { key: "t" });
  await screen.findByRole("treeitem", { name: /Vector geometry/ });
  fireEvent.input(screen.getByRole("searchbox", { name: "Search tools" }), {
    target: { value: "buffer" },
  });
  fireEvent.click(screen.getByRole("treeitem", { name: "Buffer" }));
  const dialog = await screen.findByRole("dialog", { name: "Buffer" });
  await within(dialog).findByLabelText("Distance");
  return dialog;
}

/** Fill in the distance and start. */
async function start(dialog: HTMLElement) {
  fireEvent.input(within(dialog).getByLabelText("Distance"), {
    target: { value: "10" },
  });
  fireEvent.click(within(dialog).getByRole("button", { name: "Run" }));
  await within(dialog).findByRole("progressbar");
}

describe("tools", () => {
  it("opens and closes the panel, and loads the list once", async () => {
    render(<App />);
    await screen.findByRole("treeitem", { name: "roads" });
    const button = screen.getByRole("button", { name: "Tools" });
    expect(button).toHaveAttribute("title", "Tools (T)");
    fireEvent.click(button);
    expect(await screen.findByText("1 tool")).toBeInTheDocument();
    expect(button).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: "Close tools" }));
    expect(screen.queryByRole("searchbox")).toBeNull();
    fireEvent.click(button);
    expect(
      axiosSpies.get.mock.calls.filter(([url]) =>
        String(url).endsWith("/api/tools"),
      ),
    ).toHaveLength(1);
  });

  it("runs a tool and shows its new layer", async () => {
    const dialog = await openBuffer();
    expect(within(dialog).getByLabelText("Layer")).toHaveValue("v1");
    await start(dialog);
    expect(axiosSpies.post).toHaveBeenCalledWith(
      expect.stringMatching(/\/api\/tools\/buffer\/run$/),
      expect.objectContaining({ inputs: { layer: { layer: "v1" } } }),
    );
    const added = { ...vectorLayer, id: "n1", name: "Buffer of roads" };
    layers = [...layers, added];
    run = toolRun({ status: "completed", progress: 1, layers: [added] });
    await waitFor(
      () =>
        expect(
          screen.getByRole("treeitem", { name: "Buffer of roads" }),
        ).toHaveAttribute("aria-selected", "true"),
      { timeout: 3000 },
    );
    expect(
      within(dialog).getByRole("tab", { name: "Results" }),
    ).toHaveAttribute("aria-selected", "true");
    // The dialog tells it already.
    expect(toast.success).not.toHaveBeenCalled();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("goes on when the dialog is closed", async () => {
    const click = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);
    const dialog = await openBuffer();
    await start(dialog);
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    const changed = { ...vectorLayer, data_version: 2 };
    layers = [changed, pointLayer];
    run = toolRun({
      status: "completed",
      layers: [changed],
      files: [{ name: "roads.gpkg", size: 10 }],
      selections: [{ layer_id: "p1", fids: [1, 2] }],
    });
    await waitFor(
      () => expect(toast.success).toHaveBeenCalledWith("Buffer is done"),
      { timeout: 3000 },
    );
    expect(click).toHaveBeenCalledTimes(1);
    await waitFor(() =>
      expect(controllerSpies.setSelection).toHaveBeenCalledWith(
        "p1",
        new Set([1, 2]),
      ),
    );
    const synced = controllerSpies.sync.mock.lastCall?.[0] as LayerMetadata[];
    expect(synced.find((l) => l.id === "v1")?.data_version).toBe(2);

    // The run can be looked at later.
    fireEvent.click(screen.getByRole("button", { name: /Buffer: roads/ }));
    expect(
      screen.getByRole("link", { name: "roads.gpkg" }),
    ).toBeInTheDocument();
  });

  it("cancels a run, and tells about failures", async () => {
    const dialog = await openBuffer();
    await start(dialog);
    run = toolRun({ status: "cancelled" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel run" }));
    expect(await within(dialog).findByText("Cancelled")).toBeInTheDocument();
    expect(axiosSpies.post).toHaveBeenLastCalledWith(
      expect.stringMatching(/\/api\/tools\/runs\/run1\/cancel$/),
    );

    run = toolRun({ id: "run2" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Run again" }));
    await within(dialog).findByRole("progressbar");
    fireEvent.keyDown(document, { key: "Escape" });
    run = toolRun({ id: "run2", status: "failed", error: "No space" });
    await waitFor(
      () => expect(toast.error).toHaveBeenCalledWith("Buffer failed: No space"),
      { timeout: 3000 },
    );
  });
});

describe("tables without geometry", () => {
  it("open their rows, and show their fields in the properties", async () => {
    layers = [vectorLayer, tableLayer];
    servePosts();
    render(<App />);
    const item = await screen.findByRole("treeitem", { name: "population" });
    const row = item.querySelector(".tree-row")!;
    fireEvent.dblClick(row);
    expect(
      await screen.findByRole("grid", { name: "Attributes of population" }),
    ).toBeInTheDocument();

    fireEvent.contextMenu(row);
    fireEvent.click(screen.getByRole("menuitem", { name: "Properties…" }));
    const dialog = screen.getByRole("dialog");
    expect(
      within(dialog)
        .getAllByRole("tab")
        .map((tab) => tab.textContent),
    ).toEqual(["Information"]);
    expect(
      await within(dialog).findByText("name, population"),
    ).toBeInTheDocument();
    expect(within(dialog).queryByText("CRS")).toBeNull();
  });
});
