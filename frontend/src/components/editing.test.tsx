/** Forms and panels of the geometry editor, each on its own. */
import "@testing-library/jest-dom/vitest";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/preact";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { EditState } from "../edit/EditController";
import { DEFAULT_SNAPPING, type SnapSettings } from "../edit/snapping";
import type { EditTool } from "../edit/tools";
import type { Editing } from "../edit/useEditing";
import {
  axiosError,
  axiosSpies,
  editor,
  editorSpies,
  pointLayer,
  resetMocks,
  vectorLayer,
} from "../test/mocks";
import { ConstructionPanel } from "./ConstructionPanel";
import { EditToolbar } from "./EditToolbar";
import { EditToolOptions } from "./EditToolOptions";
import { Modal } from "./Modal";
import { NewLayerDialog } from "./NewLayerDialog";
import { SnappingDialog } from "./SnappingDialog";

vi.mock("axios", async () => (await import("../test/mocks")).axiosModule);

const locks: EditState["locks"] = {
  distance: null,
  angle: null,
  relative: false,
  x: null,
  y: null,
  direction: null,
};

const state = (change: Partial<EditState> = {}): EditState => ({
  layerId: "v1",
  family: "polygon",
  dirty: false,
  busy: false,
  undoLabel: null,
  redoLabel: null,
  status: "ready",
  error: "",
  sketched: 0,
  holding: false,
  picking: null,
  locks,
  snapTooMany: [],
  ...change,
});

const offset = vi.fn();

const editing = (change: Partial<Editing> = {}): Editing =>
  ({
    state: state(),
    reading: null,
    selection: new Set([1]),
    panelOpen: true,
    setPanelOpen: vi.fn(),
    setDialog: vi.fn(),
    editor: () => editor,
    offset,
    save: vi.fn(),
    stop: vi.fn(),
    askMerge: vi.fn(),
    toggleSnapping: vi.fn(),
    ...change,
  }) as unknown as Editing;

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const type = (label: string, value: string) =>
  fireEvent.input(screen.getByLabelText(label), { target: { value } });

beforeEach(() => {
  resetMocks();
  offset.mockClear();
});

describe("EditToolbar", () => {
  const renderBar = (edit: Editing, tool: EditTool = "select") =>
    render(
      <EditToolbar
        layer={vectorLayer}
        edit={edit}
        tool={tool}
        onTool={vi.fn()}
        snapping={DEFAULT_SNAPPING}
        onSnapping={vi.fn()}
      />,
    );

  it("names the step to undo and to redo", () => {
    renderBar(
      editing({
        state: state({
          dirty: true,
          undoLabel: "Move vertex",
          redoLabel: "Split",
        }),
      }),
    );
    fireEvent.click(button("Undo: Move vertex (Ctrl+Z)"));
    fireEvent.click(button("Redo: Split (Ctrl+Y)"));
    expect(editorSpies.undo).toHaveBeenCalled();
    expect(editorSpies.redo).toHaveBeenCalled();
    expect(button(/^Save changes/)).toBeEnabled();
  });

  it("has nothing to save, undo or redo at first", () => {
    renderBar(editing());
    for (const name of [/^Save changes/, /^Discard/, /^Undo/, /^Redo/]) {
      expect(button(name)).toBeDisabled();
    }
  });

  it("only offers tools that fit the geometry", () => {
    renderBar(editing({ state: state({ family: "point" }) }));
    expect(button("Move features")).toBeEnabled();
    for (const name of ["Split features", "Add ring", "Offset features"]) {
      const found = screen.queryByRole("button", { name });
      if (found) expect(found).toBeDisabled();
    }
  });

  it.each<[Partial<EditState>, RegExp]>([
    [{ status: "tooMany" }, /Zoom in to edit/],
    [{ status: "loading" }, /Loading features/],
    [{ status: "error", error: "offline" }, /offline/],
    [{ busy: true }, /Saving/],
    [{ picking: "parallel" }, /to be parallel to it/],
  ])("explains %j", (change, text) => {
    renderBar(editing({ state: state(change) }));
    expect(screen.getByRole("status")).toHaveTextContent(text);
  });
});

describe("EditToolOptions", () => {
  const renderTool = (tool: EditTool, edit = editing()) =>
    render(<EditToolOptions tool={tool} edit={edit} />);

  it("rotates and scales by typed values", () => {
    const { unmount } = renderTool("rotate");
    type("Angle", "-12,5");
    fireEvent.click(button("Apply"));
    expect(editorSpies.rotateSelected).toHaveBeenCalledWith(-12.5);
    unmount();
    renderTool("scale");
    type("Factor", "0.5");
    fireEvent.click(button("Apply"));
    expect(editorSpies.scaleSelected).toHaveBeenCalledWith(0.5);
  });

  it.each<[EditTool, string, string[]]>([
    ["rotate", "Angle", ["", "abc", "0", "360"]],
    ["scale", "Factor", ["", "0", "-1", "1"]],
    ["offset", "Distance", ["", "0", "1e999"]],
    ["simplify", "Tolerance", ["", "0", "-2"]],
  ])("does not apply a wrong value of %s", (tool, label, values) => {
    renderTool(tool);
    for (const value of values) {
      type(label, value);
      expect(button("Apply"), value).toBeDisabled();
    }
  });

  it("needs a selection", () => {
    renderTool("rotate", editing({ selection: new Set() }));
    expect(button("Apply")).toBeDisabled();
  });

  it("offsets, keeping the original or not", () => {
    renderTool("offset");
    type("Distance", "-3");
    fireEvent.change(screen.getByLabelText("Corners"), {
      target: { value: "mitre" },
    });
    fireEvent.click(button("Apply"));
    expect(offset).toHaveBeenLastCalledWith(-3, {
      join: "mitre",
      replace: false,
    });
    fireEvent.click(screen.getByLabelText("Keep the original"));
    fireEvent.click(button("Apply"));
    expect(offset).toHaveBeenLastCalledWith(-3, {
      join: "mitre",
      replace: true,
    });
  });

  it("previews simplifying and clears the preview", async () => {
    const { unmount } = renderTool("simplify");
    type("Tolerance", "4");
    expect(editorSpies.previewSimplify).toHaveBeenLastCalledWith(4);
    type("Tolerance", "x");
    expect(editorSpies.previewSimplify).toHaveBeenLastCalledWith(null);
    type("Tolerance", "5");
    fireEvent.click(button("Apply"));
    expect(editorSpies.simplifySelected).toHaveBeenCalledWith(5);
    unmount();
    await waitFor(() =>
      expect(editorSpies.previewSimplify).toHaveBeenLastCalledWith(null),
    );
  });
});

describe("ConstructionPanel", () => {
  const reading = { distance: 12.3456, angle: 45, x: 15.98, y: 45.81 };
  const renderPanel = (
    change: Partial<EditState> = {},
    tool: EditTool = "add",
  ) =>
    render(
      <ConstructionPanel
        tool={tool}
        edit={editing({ state: state(change), reading })}
      />,
    );

  it("shows where the pointer is and locks that", () => {
    renderPanel();
    expect(screen.getByLabelText("Distance")).toHaveValue("12.35");
    fireEvent.click(button("Lock distance"));
    expect(editorSpies.setLocks).toHaveBeenCalledWith({ distance: 12.3456 });
  });

  it("releases a lock", () => {
    renderPanel({ locks: { ...locks, angle: 90 } });
    expect(button("Lock angle")).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(button("Lock angle"));
    expect(editorSpies.setLocks).toHaveBeenCalledWith({ angle: null });
  });

  it("locks a typed value with Enter and places the point", () => {
    renderPanel();
    const input = screen.getByLabelText("Distance");
    input.focus();
    type("Distance", "100,5");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(editorSpies.setLocks).toHaveBeenCalledWith({ distance: 100.5 });
    expect(editorSpies.placeLocked).toHaveBeenCalledTimes(1);
    expect(input).not.toHaveFocus();
  });

  it("marks a wrong value and locks nothing", () => {
    renderPanel();
    for (const [label, value] of [
      ["Distance", "-5"],
      ["Distance", "far"],
      ["Longitude", "181"],
      ["Latitude", "86"],
    ] as const) {
      const input = screen.getByLabelText(label);
      input.focus();
      type(label, value);
      fireEvent.keyDown(input, { key: "Enter" });
      expect(input).toHaveAttribute("aria-invalid", "true");
      fireEvent.keyDown(input, { key: "Escape" });
    }
    expect(editorSpies.setLocks).not.toHaveBeenCalled();
    expect(editorSpies.placeLocked).not.toHaveBeenCalled();
  });

  it("does not lock a value that was only looked at", () => {
    renderPanel();
    const input = screen.getByLabelText("Angle");
    input.focus();
    input.blur();
    expect(editorSpies.setLocks).not.toHaveBeenCalled();
  });

  it("picks a line to follow, and gives up on a second click", () => {
    const { unmount } = renderPanel();
    fireEvent.click(button("Parallel to a line"));
    expect(editorSpies.pickDirection).toHaveBeenLastCalledWith("parallel");
    unmount();
    renderPanel({ picking: "parallel", locks: { ...locks, direction: 30 } });
    fireEvent.click(button("Parallel to a line"));
    expect(editorSpies.pickDirection).toHaveBeenLastCalledWith(null);
    fireEvent.click(button("Release direction"));
    expect(editorSpies.setLocks).toHaveBeenLastCalledWith({ direction: null });
  });

  it("is only there for tools that place points", () => {
    renderPanel({}, "select");
    expect(screen.queryByLabelText("Distance")).not.toBeInTheDocument();
  });
});

describe("SnappingDialog", () => {
  const onSave = vi.fn<(settings: SnapSettings) => void>();
  const onClose = vi.fn();
  const renderDialog = (
    settings: SnapSettings = DEFAULT_SNAPPING,
    tooMany: string[] = [],
  ) =>
    render(
      <SnappingDialog
        settings={settings}
        layers={[vectorLayer, pointLayer]}
        tooMany={tooMany}
        onSave={onSave}
        onClose={onClose}
      />,
    );

  beforeEach(() => {
    onSave.mockClear();
    onClose.mockClear();
  });

  it("changes the rule for all layers", () => {
    renderDialog();
    const before = DEFAULT_SNAPPING.all.types.includes("midpoint");
    fireEvent.click(screen.getByLabelText(/^All layers: midpoint/i));
    type("All layers: tolerance", "2,5");
    fireEvent.change(screen.getByLabelText("All layers: tolerance unit"), {
      target: { value: "m" },
    });
    fireEvent.click(button("OK"));
    const saved = onSave.mock.lastCall?.[0];
    expect(saved?.all).toMatchObject({ tolerance: 2.5, unit: "m" });
    expect(saved?.all.types.includes("midpoint")).toBe(!before);
    expect(onClose).toHaveBeenCalled();
  });

  it("keeps rules per layer", () => {
    renderDialog();
    fireEvent.click(screen.getByLabelText("Per layer"));
    fireEvent.click(screen.getByLabelText("cities"));
    type("roads: tolerance", "20");
    fireEvent.click(button("OK"));
    const saved = onSave.mock.lastCall?.[0];
    expect(saved?.mode).toBe("layers");
    expect(saved?.layers["p1"]?.enabled).toBe(false);
    expect(saved?.layers["v1"]).toMatchObject({ enabled: true, tolerance: 20 });
    expect(saved?.all).toEqual(DEFAULT_SNAPPING.all);
  });

  it("does not take a wrong tolerance", () => {
    renderDialog();
    for (const value of ["", "0", "-1", "wide"]) {
      type("All layers: tolerance", value);
      expect(button("OK"), value).toBeDisabled();
    }
  });

  it("marks layers that need a closer view", () => {
    renderDialog({ ...DEFAULT_SNAPPING, mode: "layers" }, ["p1"]);
    const row = screen.getByLabelText("cities").closest("tr");
    expect(row).toHaveTextContent("zoom in to snap");
    expect(screen.getAllByText(/zoom in to snap/)).toHaveLength(1);
  });
});

describe("NewLayerDialog", () => {
  const onCreated = vi.fn();
  const onClose = vi.fn();
  const renderDialog = () =>
    render(<NewLayerDialog onCreated={onCreated} onClose={onClose} />);

  beforeEach(() => {
    onCreated.mockClear();
    onClose.mockClear();
  });

  it("creates a layer with its fields", async () => {
    renderDialog();
    expect(button("Create")).toBeDisabled();
    type("Name", " wells ");
    fireEvent.change(screen.getByLabelText("Geometry"), {
      target: { value: "Point" },
    });
    fireEvent.click(button("Add Field"));
    expect(button("Create")).toBeDisabled();
    type("Name of field 2", "depth");
    fireEvent.click(button("Remove field 1"));
    axiosSpies.post.mockResolvedValue({ data: pointLayer });
    fireEvent.click(button("Create"));
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(pointLayer));
    expect(axiosSpies.post.mock.lastCall?.[1]).toEqual({
      name: "wells",
      geometry_type: "Point",
      fields: [{ name: "depth", type: "text" }],
    });
    expect(onClose).toHaveBeenCalled();
  });

  it("stays open when the server refuses", async () => {
    renderDialog();
    type("Name", "wells");
    axiosSpies.post.mockRejectedValue(axiosError("Bad field name."));
    fireEvent.click(button("Create"));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Bad field name.",
    );
    expect(button("Create")).toBeEnabled();
    expect(onClose).not.toHaveBeenCalled();
  });
});

it("shows a third choice in a dialog", () => {
  const other = vi.fn();
  const submit = vi.fn();
  render(
    <Modal
      title="Question"
      icon="save"
      submitLabel="Yes"
      extra={{ label: "Other", onClick: other }}
      onSubmit={submit}
      onClose={vi.fn()}
    >
      <p>Which one?</p>
    </Modal>,
  );
  const dialog = screen.getByRole("dialog", { name: "Question" });
  fireEvent.click(within(dialog).getByRole("button", { name: "Other" }));
  expect(other).toHaveBeenCalledTimes(1);
  expect(submit).not.toHaveBeenCalled();
});
