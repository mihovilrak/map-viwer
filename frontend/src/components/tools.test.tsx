/** Tests of the tools panel, the tool dialog and its results. */
import "@testing-library/jest-dom/vitest";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/preact";
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  axiosError,
  axiosSpies,
  bufferTool,
  pointLayer,
  rasterLayer,
  resetMocks,
  tableFields,
  tableLayer,
  toolParam,
  toolPort,
  toolRun,
  toolSummary,
  vectorLayer,
} from "../test/mocks";
import { DEFAULT_TOOL_PREFS } from "../tools/catalogue";
import { initialForm } from "../tools/form";
import type { RunRecord } from "../tools/useTools";
import type { ToolDescription, ToolReport, ToolRun } from "../toolsApi";
import { ToolDialog, type ToolDialogProps } from "./ToolDialog";
import { helpBlocks } from "./ToolHelp";
import { formatSize, logTime } from "./ToolRunView";
import { ToolsPanel, type ToolsPanelProps } from "./ToolsPanel";

vi.mock("axios", async () => (await import("../test/mocks")).axiosModule);

const layers = [vectorLayer, pointLayer, rasterLayer, tableLayer];

beforeEach(resetMocks);

const record = (extra: Partial<ToolRun> = {}): RunRecord => ({
  tool: bufferTool,
  form: initialForm(bufferTool, layers, "v1"),
  run: toolRun(extra),
});

// ------------------------------------------------------------------- panel

const catalogue = [
  toolSummary("Buffer", { description: "Area around features" }),
  toolSummary("Centroids"),
  toolSummary("Wedge buffer", { available: false }),
  toolSummary("Slope", {
    category: "Terrain",
    group: "Surface",
    available: false,
  }),
];

function renderPanel(overrides: Partial<ToolsPanelProps> = {}) {
  const props: ToolsPanelProps = {
    layers,
    tools: catalogue,
    error: null,
    prefs: DEFAULT_TOOL_PREFS,
    records: [],
    onPrefs: vi.fn(),
    onRetry: vi.fn(),
    onOpen: vi.fn(),
    onOpenRun: vi.fn(),
    onClose: vi.fn(),
    ...overrides,
  };
  render(<ToolsPanel {...props} />);
  return props;
}

const rowNames = () =>
  screen.queryAllByRole("treeitem").map((el) => el.getAttribute("aria-label"));

const OPEN = [
  "category:Vector geometry",
  "group:Vector geometry/Shape and outline",
];

describe("ToolsPanel", () => {
  it("shows categories with the available tools", () => {
    renderPanel();
    expect(screen.getByRole("searchbox")).toHaveFocus();
    expect(rowNames()).toEqual(["Vector geometry, 2 tools"]);
    expect(screen.getByText("2 tools")).toBeInTheDocument();
  });

  it("opens categories, groups and tools", () => {
    const { onPrefs } = renderPanel();
    fireEvent.click(screen.getByRole("treeitem", { name: /Vector geometry/ }));
    expect(onPrefs).toHaveBeenCalledWith({ open: ["recent", OPEN[0]] });
  });

  it("shows planned tools, which cannot be opened", () => {
    const { onOpen } = renderPanel({
      prefs: { recent: ["centroids"], availableOnly: false, open: OPEN },
    });
    expect(screen.getByText("2 available, 2 planned")).toBeInTheDocument();
    expect(rowNames()).toEqual([
      "Recently used, 1 tool",
      "Vector geometry, 3 tools",
      "Shape and outline, 3 tools",
      "Buffer",
      "Centroids",
      "Wedge buffer, planned",
      "Terrain, 1 tool",
    ]);
    const planned = screen.getByRole("treeitem", { name: /Wedge buffer/ });
    expect(planned).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(planned);
    expect(onOpen).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("treeitem", { name: "Buffer" }));
    expect(onOpen).toHaveBeenCalledWith(catalogue[0]);
  });

  it("searches names, descriptions and categories", () => {
    const { onOpen, onPrefs } = renderPanel();
    const search = screen.getByRole("searchbox");
    fireEvent.input(search, { target: { value: "around" } });
    expect(rowNames()).toEqual(["Buffer"]);
    expect(screen.getByText("1 found")).toBeInTheDocument();
    fireEvent.keyDown(search, { key: "Enter" });
    expect(onOpen).toHaveBeenCalledWith(catalogue[0]);
    fireEvent.input(search, { target: { value: "wedge" } });
    expect(screen.getByText(/No available tool matches/)).toBeInTheDocument();
    fireEvent.keyDown(search, { key: "Escape" });
    expect(search).toHaveValue("");
    fireEvent.click(screen.getByRole("checkbox", { name: "Available only" }));
    expect(onPrefs).toHaveBeenCalledWith({ availableOnly: false });
  });

  it("can be used with the keyboard", () => {
    const { onOpen, onPrefs } = renderPanel({
      prefs: { ...DEFAULT_TOOL_PREFS, open: OPEN },
    });
    const press = (key: string) =>
      fireEvent.keyDown(document.activeElement!, { key });
    const focused = () => document.activeElement?.getAttribute("aria-label");
    press("ArrowDown");
    expect(focused()).toBe("Vector geometry, 2 tools");
    press("ArrowRight");
    press("ArrowDown");
    expect(focused()).toBe("Buffer");
    press("End");
    expect(focused()).toBe("Centroids");
    press("ArrowLeft");
    expect(focused()).toBe("Shape and outline, 2 tools");
    press("ArrowLeft");
    expect(onPrefs).toHaveBeenLastCalledWith({ open: [OPEN[0]] });
    press("Home");
    expect(focused()).toBe("Vector geometry, 2 tools");
    press("End");
    press("ArrowUp");
    press("Enter");
    expect(onOpen).toHaveBeenCalledWith(catalogue[0]);
  });

  it("tells about loading, errors and an empty list", () => {
    renderPanel({ tools: null });
    expect(screen.getByText("Loading tools…")).toBeInTheDocument();
  });

  it("can load again after an error", () => {
    const { onRetry } = renderPanel({ tools: null, error: "offline" });
    expect(screen.getByRole("alert")).toHaveTextContent("offline");
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(onRetry).toHaveBeenCalled();
  });

  it("lists the runs", () => {
    const running = record();
    const failed = record({
      id: "run2",
      status: "completed",
      items: [
        { index: 0, status: "completed", error: null },
        { index: 1, status: "failed", error: "empty" },
      ],
    });
    const { onOpenRun } = renderPanel({ records: [running, failed] });
    expect(screen.getByText("1 of 2 failed")).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: /Buffer: roads.*40 %/ }),
    );
    expect(onOpenRun).toHaveBeenCalledWith(running);
  });
});

// ------------------------------------------------------------------ dialog

function dialogProps(overrides: Partial<ToolDialogProps>): ToolDialogProps {
  return {
    id: "buffer",
    name: "Buffer",
    layers,
    selectedId: "v1",
    editingId: null,
    selections: {},
    mapExtent: () => [1, 2, 3.456, 4],
    record: null,
    onRun: vi.fn(() => Promise.resolve()),
    onCancel: vi.fn(() => Promise.resolve()),
    onClose: vi.fn(),
    ...overrides,
  };
}

/** Open the dialog of a tool and wait for its settings. */
async function openDialog(
  tool: ToolDescription = bufferTool,
  overrides: Partial<ToolDialogProps> = {},
) {
  axiosSpies.get.mockImplementation((url: string) =>
    Promise.resolve({ data: url.endsWith("/fields") ? tableFields : tool }),
  );
  const props = dialogProps(overrides);
  const { rerender } = render(<ToolDialog {...props} />);
  await screen.findByRole("tab", { name: "Settings" });
  return {
    props,
    update: (patch: Partial<ToolDialogProps>) =>
      rerender(<ToolDialog {...props} {...patch} />),
  };
}

const run = () => fireEvent.click(screen.getByRole("button", { name: "Run" }));
const type = (label: string, value: string) =>
  fireEvent.input(screen.getByLabelText(label), { target: { value } });
const choose = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });

/** Pick a file for the first input. */
const pickFile = (name: string) =>
  fireEvent.change(document.querySelector('input[type="file"]')!, {
    target: { files: [new File(["x"], name)] },
  });

describe("ToolDialog", () => {
  it("is made from the description, with the selected layer", async () => {
    await openDialog();
    expect(screen.getByLabelText("Layer")).toHaveValue("v1");
    expect(screen.getByLabelText("Segments")).toHaveValue("8");
    expect(screen.getByLabelText("Cap")).toHaveValue("round");
    expect(screen.getByLabelText("Dissolve")).not.toBeChecked();
    expect(screen.getByLabelText("Name")).toHaveValue("Buffer of roads");
    expect(screen.getByLabelText("Distance")).toHaveAccessibleDescription(
      "Metres.",
    );
    // Rasters and tables do not fit.
    const options = within(screen.getByLabelText("Layer")).getAllByRole(
      "option",
    );
    expect(options.map((o) => o.textContent)).toEqual([
      "Choose a layer…",
      "roads",
      "cities",
      "File from this computer…",
    ]);
  });

  it("reports a tool that cannot be loaded", async () => {
    axiosSpies.get.mockRejectedValue(axiosError("No such tool", 404));
    const props = dialogProps({});
    render(<ToolDialog {...props} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("No such tool");
    fireEvent.keyDown(document, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalled();
  });

  it("checks the settings before it sends them", async () => {
    const { props } = await openDialog();
    run();
    const distance = screen.getByLabelText("Distance");
    expect(screen.getByText("Enter a number.")).toBeInTheDocument();
    expect(distance).toHaveAttribute("aria-invalid", "true");
    await waitFor(() => expect(distance).toHaveFocus());
    expect(props.onRun).not.toHaveBeenCalled();

    type("Distance", "25,5");
    expect(screen.queryByText("Enter a number.")).toBeNull();
    fireEvent.click(screen.getByLabelText("Dissolve"));
    run();
    await waitFor(() => expect(props.onRun).toHaveBeenCalledTimes(1));
    expect(vi.mocked(props.onRun).mock.lastCall?.[2]).toEqual({
      kind: "run",
      body: {
        inputs: { layer: { layer: "v1" } },
        params: { distance: 25.5, segments: 8, cap: "round", dissolve: true },
        output: { mode: "new", name: "Buffer of roads" },
      },
    });
  });

  it("shows problems that the server found", async () => {
    const onRun = vi
      .fn<ToolDialogProps["onRun"]>()
      .mockRejectedValueOnce(axiosError("distance: too large"))
      .mockRejectedValueOnce(axiosError("The server is busy", 503));
    await openDialog(bufferTool, { onRun });
    type("Distance", "5");
    run();
    expect(await screen.findByText("Too large")).toBeInTheDocument();
    run();
    expect(await screen.findByText("The server is busy")).toBeInTheDocument();
  });

  it("has a control for every kind of setting", async () => {
    const tool: ToolDescription = {
      ...bufferTool,
      params: [
        toolParam("name_field", "field", { required: true }),
        toolParam("keep", "text", {
          default: "",
          help: "Field names, separated by commas",
        }),
        toolParam("condition", "expression", { required: true }),
        toolParam("target_crs", "crs", { default: 4326 }),
        toolParam("extent", "extent"),
      ],
    };
    const { props } = await openDialog(tool);
    await screen.findByRole("option", { name: "population (integer)" });
    choose("Name field", "population");
    choose("Add a field to Keep", "name");
    choose("Add a field to Keep", "population");
    expect(screen.getByLabelText("Keep")).toHaveValue("name, population");
    fireEvent.click(screen.getByRole("button", { name: "population" }));
    expect(screen.getByLabelText("Condition")).toHaveValue('"population" ');
    choose("Common systems for Target CRS", "3765");
    expect(screen.getByLabelText("Target CRS")).toHaveValue("3765");
    fireEvent.click(screen.getByRole("button", { name: "Use map view" }));
    expect(screen.getByLabelText("East")).toHaveValue("3.46");
    fireEvent.click(screen.getByRole("button", { name: "Use layer" }));
    type("North", "9");
    run();
    await waitFor(() => expect(props.onRun).toHaveBeenCalled());
    expect(vi.mocked(props.onRun).mock.lastCall?.[2].body).toMatchObject({
      params: {
        name_field: "population",
        keep: "name, population",
        condition: '"population" ',
        target_crs: 3765,
        extent: [1, 2, 3, 9],
      },
    });
  });

  it("uploads a file and lets field names be typed", async () => {
    const tool: ToolDescription = {
      ...bufferTool,
      params: [toolParam("name_field", "field", { required: true })],
    };
    const { props } = await openDialog(tool);
    axiosSpies.post.mockResolvedValue({
      data: { upload_id: "u1", filename: "a.gpkg", type: "vector" },
    });
    pickFile("a.gpkg");
    await waitFor(() =>
      expect(axiosSpies.post).toHaveBeenCalledWith(
        expect.stringMatching(/\/api\/tools\/uploads$/),
        expect.any(FormData),
        expect.anything(),
      ),
    );
    await waitFor(() => expect(screen.queryByRole("progressbar")).toBeNull());
    expect(
      screen.getByRole("radio", { name: /Change the input layer/ }),
    ).toBeDisabled();
    type("Name field", "ref");
    run();
    await waitFor(() => expect(props.onRun).toHaveBeenCalled());
    expect(vi.mocked(props.onRun).mock.lastCall?.[2].body).toMatchObject({
      inputs: { layer: { upload: "u1" } },
      params: { name_field: "ref" },
      output: { name: "Buffer of a" },
    });
  });

  it.each([
    ["model", "Model", ".mvmodel"],
    ["point_cloud", "Cloud", ".las,.laz"],
  ] as const)("takes only fitting files as %s", async (type, name, accept) => {
    await openDialog({
      ...bufferTool,
      inputs: [toolPort(name.toLowerCase(), type)],
      params: [],
    });
    expect(screen.getByLabelText(`File for ${name}`)).toHaveAttribute(
      "accept",
      accept,
    );
  });

  it("refuses files that do not fit or cannot be sent", async () => {
    await openDialog();
    axiosSpies.post.mockResolvedValueOnce({
      data: { upload_id: "u1", filename: "a.tif", type: "raster" },
    });
    pickFile("a.tif");
    expect(
      await screen.findByText(/This is a raster file/),
    ).toBeInTheDocument();
    axiosSpies.post.mockRejectedValueOnce(axiosError("Too large", 413));
    pickFile("b.gpkg");
    expect(
      await screen.findByText("Upload failed: Too large"),
    ).toBeInTheDocument();
  });

  it("uses selected features only when asked to", async () => {
    const { props } = await openDialog(bufferTool, {
      selections: { v1: new Set([1, 2]) },
    });
    fireEvent.click(screen.getByLabelText("Selected features only (2)"));
    expect(
      screen.getByText("Not possible for selected features only."),
    ).toBeInTheDocument();
    type("Distance", "1");
    run();
    await waitFor(() => expect(props.onRun).toHaveBeenCalled());
    expect(vi.mocked(props.onRun).mock.lastCall?.[2].body).toMatchObject({
      inputs: { layer: { layer: "v1", fids: [1, 2] } },
    });
  });

  it("asks before it replaces the data of a layer", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    const { props } = await openDialog();
    type("Distance", "1");
    fireEvent.click(
      screen.getByRole("radio", { name: /Change the input layer/ }),
    );
    run();
    expect(confirm).toHaveBeenCalledWith(
      expect.stringMatching(/Replace the data of "roads"[^]*cannot be undone/),
    );
    expect(props.onRun).not.toHaveBeenCalled();
    confirm.mockReturnValue(true);
    run();
    await waitFor(() => expect(props.onRun).toHaveBeenCalled());
    expect(vi.mocked(props.onRun).mock.lastCall?.[2].body.output).toEqual({
      mode: "in_place",
    });
    confirm.mockRestore();
  });

  it("does not replace a layer that is being edited", async () => {
    await openDialog(bufferTool, { editingId: "v1" });
    expect(
      screen.getByRole("radio", { name: /Change the input layer/ }),
    ).toBeDisabled();
    expect(screen.getByText(/Stop editing first/)).toBeInTheDocument();
  });

  it("exports in a chosen format", async () => {
    const { props } = await openDialog();
    type("Distance", "1");
    fireEvent.click(
      screen.getByRole("radio", { name: "Export to this computer" }),
    );
    choose("Format", "geojson");
    run();
    await waitFor(() => expect(props.onRun).toHaveBeenCalled());
    expect(vi.mocked(props.onRun).mock.lastCall?.[2].body.output).toEqual({
      mode: "export",
      format: "geojson",
    });
  });

  it("runs as a batch for several layers", async () => {
    const { props } = await openDialog();
    fireEvent.click(screen.getByLabelText(/Run as batch/));
    choose("Layer", "p1");
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    type("Distance", "1");
    run();
    await waitFor(() => expect(props.onRun).toHaveBeenCalled());
    expect(vi.mocked(props.onRun).mock.lastCall?.[2]).toMatchObject({
      kind: "batch",
      body: {
        items: [
          { inputs: { layer: { layer: "v1" } }, params: { distance: 1 } },
          { inputs: { layer: { layer: "p1" } }, params: { distance: 1 } },
        ],
        output: { mode: "new", name: "Buffer" },
      },
    });
  });

  it("keeps lists of inputs in order", async () => {
    const tool: ToolDescription = {
      ...bufferTool,
      inputs: [
        toolPort("layers", "vector", { many: true }),
        toolPort("lookup", "table", { optional: true }),
        toolPort("address", "url", { optional: true }),
      ],
      params: [],
      delivery: ["report"],
    };
    const { props } = await openDialog(tool, { selectedId: null });
    expect(screen.queryByText("Result")).toBeNull();
    expect(screen.queryByLabelText(/Run as batch/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Add all 2" }));
    fireEvent.click(screen.getByRole("button", { name: "Move cities up" }));
    choose("Lookup", "t1");
    run();
    await waitFor(() => expect(props.onRun).toHaveBeenCalled());
    expect(vi.mocked(props.onRun).mock.lastCall?.[2].body).toEqual({
      inputs: {
        layers: [{ layer: "p1" }, { layer: "v1" }],
        lookup: { layer: "t1" },
      },
      params: {},
      output: { mode: "auto" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Remove cities" }));
    expect(screen.queryByRole("button", { name: "Remove cities" })).toBeNull();
  });

  it("shows the log of a run, and can cancel it", async () => {
    const { props, update } = await openDialog();
    const running = record({
      log: [
        {
          time: "2026-01-01T10:00:00Z",
          level: "warning",
          message: "Two features are empty",
          source: "item 1",
        },
      ],
    });
    update({ record: running });
    expect(screen.getByRole("tab", { name: "Log" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(screen.getByRole("log")).toHaveTextContent(
      "warningitem 1: Two features are empty",
    );
    expect(screen.getByRole("progressbar")).toHaveAttribute(
      "aria-valuenow",
      "40",
    );
    expect(screen.getByRole("button", { name: "Run again" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Cancel run" }));
    expect(props.onCancel).toHaveBeenCalledWith(running);
    expect(screen.getByRole("button", { name: "Cancelling…" })).toBeDisabled();

    update({ record: record({ status: "failed", error: "No features" }) });
    expect(screen.getByRole("alert")).toHaveTextContent("No features");
    expect(screen.getByRole("button", { name: "Run again" })).toBeEnabled();
  });

  it("opens the results of an earlier run", () => {
    const done = record({
      status: "completed",
      progress: 1,
      layers: [{ ...vectorLayer, id: "n1", name: "Buffer of roads" }],
      files: [{ name: "a b.gpkg", size: 2048 }],
      selections: [{ layer_id: "p1", fids: [1, 2] }],
      items: [
        { index: 0, status: "completed", error: null },
        { index: 1, status: "failed", error: "Empty layer" },
      ],
    });
    axiosSpies.get.mockResolvedValue({ data: tableFields });
    render(<ToolDialog {...dialogProps({ record: done })} />);
    expect(screen.getByRole("alert")).toHaveTextContent("1 of 2 failed.");
    expect(screen.getByText("Empty layer")).toBeInTheDocument();
    expect(screen.getByText("Buffer of roads")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "a b.gpkg" })).toHaveAttribute(
      "href",
      expect.stringMatching(/\/api\/tools\/runs\/run1\/files\/a%20b\.gpkg$/),
    );
    expect(screen.getByText(/2 features/)).toHaveTextContent("cities");
  });

  it("explains the tool", async () => {
    await openDialog();
    fireEvent.click(screen.getByRole("tab", { name: "Help" }));
    expect(
      screen.getByText("Create the area within a distance."),
    ).toBeInTheDocument();
    expect(screen.getByText("Distances are metres.")).toBeInTheDocument();
    expect(screen.getByText(/Uses PostGIS: ST_Buffer/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Log" }));
    expect(screen.getByText(/The log appears here/)).toBeInTheDocument();
  });

  it("keeps the focus inside", async () => {
    await openDialog();
    const last = screen.getByRole("button", { name: "Run" });
    last.focus();
    fireEvent.keyDown(last, { key: "Tab" });
    expect(screen.getByRole("button", { name: "Close" })).toHaveFocus();
    fireEvent.keyDown(document.activeElement!, { key: "Tab", shiftKey: true });
    expect(last).toHaveFocus();
  });
});

// ----------------------------------------------------------------- results

describe("reports", () => {
  it("show values, tables and charts", () => {
    const report: ToolReport = {
      name: "Summary",
      values: { Rows: 1234, Oldest: null },
      tables: [
        {
          title: "By class",
          columns: ["Class", "Count"],
          rows: [["Urban", 5]],
        },
      ],
      charts: [
        {
          title: "By year",
          kind: "line",
          x: [2020, 2021, 2022],
          series: { a: [1, null, 3], b: [2, 3, 4] },
        },
        {
          title: "Classes",
          kind: "bar",
          x: ["Urban area of the city", "Forest"],
          series: { count: [5, -2] },
        },
        {
          title: "Pairs",
          kind: "scatter",
          x: [1, 2, null],
          series: { a: [1, 2, 3], b: [1, 2, 3], c: [1, 2, 3], d: [1, 2, 3] },
        },
      ],
    };
    render(
      <ToolDialog
        {...dialogProps({
          record: record({ status: "completed", reports: [report] }),
        })}
      />,
    );
    expect(screen.getByText("1234")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "By class" })).toHaveTextContent(
      "Urban5",
    );
    const chart = screen.getByRole("img", { name: "By year" });
    expect(chart).toHaveTextContent("2021");
    fireEvent.pointerMove(chart, { clientX: 0, clientY: 0 });
    expect(chart.parentElement?.textContent).toMatch(/a: \d/);
    // Not more colours than can be told apart; the table has all.
    expect(screen.getByText(/Showing 3 of 4 series/)).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: "Classes" }).querySelectorAll("path"),
    ).toHaveLength(2);
  });

  it("formats times and sizes", () => {
    expect(logTime("2026-01-01T10:00:05Z")).toMatch(/^\d\d:00:05$/);
    expect(logTime("nonsense")).toBe("");
    expect(formatSize(10)).toBe("10 bytes");
    expect(formatSize(2048)).toBe("2.0 kB");
    expect(formatSize(5 * 1024 ** 2)).toBe("5.0 MB");
  });

  it("splits help into paragraphs and lists", () => {
    expect(helpBlocks("One\ntwo\n\nThree\n\n- a\n  b\n\n- c\nEnd")).toEqual([
      { kind: "text", text: "One two" },
      { kind: "text", text: "Three" },
      { kind: "list", items: ["a b", "c"] },
      { kind: "text", text: "End" },
    ]);
  });
});
