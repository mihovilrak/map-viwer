import "@testing-library/jest-dom/vitest";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/preact";
import { useState } from "preact/hooks";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  axiosError,
  pointLayer,
  postsTo,
  resetMocks,
  rowsPage,
  servePosts,
} from "../test/mocks";
import { toast } from "../toast";
import { AttributeTable, type AttributeTableProps } from "./AttributeTable";
import { combineSelection, quoteField } from "./ExpressionEditor";

vi.mock("axios", async () => (await import("../test/mocks")).axiosModule);
vi.mock("../toast", () => ({
  toast: { error: vi.fn(), success: vi.fn(), loading: vi.fn() },
}));

const callbacks = {
  onHeight: vi.fn(),
  onSelection: vi.fn(),
  onZoom: vi.fn(),
  onChanged: vi.fn(),
  onClose: vi.fn(),
};

/** Table that keeps its own selection, like the app does. */
function Table(props: Partial<AttributeTableProps>) {
  const [selection, setSelection] = useState<ReadonlySet<number>>(
    props.selection ?? new Set(),
  );
  return (
    <AttributeTable
      layer={pointLayer}
      height={300}
      {...callbacks}
      {...props}
      selection={selection}
      onSelection={(next) => {
        callbacks.onSelection([...next]);
        setSelection(next);
      }}
    />
  );
}

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const row = (text: string) => screen.getByText(text).closest("tr")!;
const lastRows = () => postsTo("rows").at(-1);
const open = async (props: Partial<AttributeTableProps> = {}) => {
  const result = render(<Table {...props} />);
  await screen.findByText("city 1");
  return result;
};
const type = (label: string | RegExp, value: string) =>
  fireEvent.input(screen.getByLabelText(label), { target: { value } });

beforeEach(() => {
  resetMocks();
  vi.clearAllMocks();
  servePosts();
});
afterEach(() => vi.restoreAllMocks());

describe("AttributeTable", () => {
  it("shows values, NULLs and counts", async () => {
    await open();
    expect(within(row("city 2")).getByText("NULL")).toHaveClass("null");
    expect(screen.getByText(/3 total · 0 selected/)).toBeInTheDocument();
    expect(
      screen.getByRole("grid", { name: "Attributes of cities" }),
    ).toBeInTheDocument();
  });

  it("sorts ascending, descending and not at all", async () => {
    await open();
    const states = [
      ["ascending", "population", false],
      ["descending", "population", true],
      ["none", null, false],
    ] as const;
    for (const [aria, sort, descending] of states) {
      fireEvent.click(button(/^population/));
      expect(
        screen.getByRole("columnheader", { name: /population/ }),
      ).toHaveAttribute("aria-sort", aria);
      await waitFor(() =>
        expect(lastRows()).toMatchObject({ sort, descending }),
      );
    }
  });

  it("selects rows with click, Ctrl and Shift", async () => {
    await open();
    fireEvent.click(row("city 1"));
    expect(callbacks.onSelection).toHaveBeenLastCalledWith([1]);
    fireEvent.click(row("city 3"), { shiftKey: true });
    await waitFor(() =>
      expect(callbacks.onSelection).toHaveBeenLastCalledWith([1, 2, 3]),
    );
    await waitFor(() => expect(button("Select all")).toBeEnabled());
    fireEvent.click(row("city 2"), { ctrlKey: true });
    expect(callbacks.onSelection).toHaveBeenLastCalledWith([1, 3]);
    expect(row("city 1")).toHaveAttribute("aria-selected", "true");
    expect(row("city 2")).toHaveAttribute("aria-selected", "false");
  });

  it("can be used with the keyboard", async () => {
    await open();
    const grid = screen.getByRole("grid");
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: " " });
    expect(callbacks.onSelection).toHaveBeenLastCalledWith([2]);
    fireEvent.keyDown(grid, { key: "End" });
    fireEvent.keyDown(grid, { key: "Enter" });
    expect(callbacks.onSelection).toHaveBeenLastCalledWith([3]);
    fireEvent.keyDown(screen.getByRole("separator"), { key: "ArrowUp" });
    expect(callbacks.onHeight).toHaveBeenCalledWith(324);
  });

  it("selects all, inverts, zooms and deselects", async () => {
    servePosts({
      select: (body: { invert?: number[] }) => ({
        fids: body.invert ? [3] : [1, 2],
      }),
      "selection/bbox": () => ({ bbox: [1, 2, 3, 4] }),
    });
    await open();
    fireEvent.click(button("Select all"));
    await waitFor(() =>
      expect(callbacks.onSelection).toHaveBeenLastCalledWith([1, 2]),
    );
    await waitFor(() => expect(button("Invert selection")).toBeEnabled());
    fireEvent.click(button("Invert selection"));
    await waitFor(() =>
      expect(callbacks.onSelection).toHaveBeenLastCalledWith([3]),
    );
    expect(postsTo("select").at(-1)).toEqual({ filter: null, invert: [1, 2] });
    await waitFor(() => expect(button("Zoom to selection")).toBeEnabled());
    fireEvent.click(button("Zoom to selection"));
    await waitFor(() =>
      expect(callbacks.onZoom).toHaveBeenCalledWith([1, 2, 3, 4]),
    );
    await waitFor(() => expect(button("Deselect all")).toBeEnabled());
    fireEvent.click(button("Deselect all"));
    expect(callbacks.onSelection).toHaveBeenLastCalledWith([]);
  });

  it("sends the selection only when it affects the rows", async () => {
    await open({ selection: new Set([2]) });
    expect(lastRows()).toMatchObject({ selected: [], selected_first: false });
    fireEvent.click(button("Move selection to top"));
    await waitFor(() =>
      expect(lastRows()).toMatchObject({ selected: [2], selected_first: true }),
    );
    fireEvent.click(button("Show only selected"));
    await waitFor(() =>
      expect(lastRows()).toMatchObject({ selected: [2], only_selected: true }),
    );
    expect(button("Show only selected")).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("draws only visible rows and loads pages while scrolling", async () => {
    servePosts({ rows: (q: object) => rowsPage(q, 1000) });
    const { container } = await open();
    expect(container.querySelectorAll("tbody tr").length).toBeLessThan(60);
    expect(postsTo("rows")).toHaveLength(1);
    const box = container.querySelector(".attribute-scroll")!;
    box.scrollTop = 24 * 500;
    fireEvent.scroll(box);
    expect(await screen.findByText("city 501")).toBeInTheDocument();
    expect(lastRows()).toMatchObject({ offset: 400, limit: 200 });
    expect(screen.queryByText("city 1")).toBeNull();
  });

  it("ignores answers to an older query", async () => {
    let answerOld: (page: unknown) => void = () => {};
    servePosts({
      rows: (q: { sort?: string | null; descending?: boolean }) =>
        q.sort && !q.descending
          ? new Promise((resolve) => (answerOld = resolve))
          : rowsPage(q),
    });
    await open();
    fireEvent.click(button(/^population/));
    await waitFor(() => expect(lastRows()?.["sort"]).toBe("population"));
    fireEvent.click(button(/^population/));
    await waitFor(() => expect(lastRows()?.["descending"]).toBe(true));
    answerOld(rowsPage({}, 1));
    await waitFor(() => expect(screen.queryByText(/Loading/)).toBeNull());
    expect(screen.getByText("city 3")).toBeInTheDocument();
  });

  it("reloads after data changes and shows load errors", async () => {
    const { rerender } = await open();
    rerender(<Table layer={{ ...pointLayer, data_version: 2 }} />);
    await waitFor(() => expect(postsTo("rows")).toHaveLength(2));
    servePosts({
      rows: () => Promise.reject(axiosError("Layer not found", 404)),
    });
    fireEvent.click(button("Reload table"));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Layer not found",
    );
    fireEvent.click(button("Close attribute table"));
    expect(callbacks.onClose).toHaveBeenCalled();
  });
});

describe("select and filter dialogs", () => {
  it("selects by expression and reports mistakes", async () => {
    let fail = true;
    servePosts({
      select: () => {
        if (fail) {
          throw axiosError("Unknown field (at character 1)");
        }
        return { fids: [2, 3] };
      },
    });
    await open({ selection: new Set([1, 2]) });
    fireEvent.click(button("Select by expression…"));
    const dialog = screen.getByRole("dialog", { name: "Select by Expression" });
    expect(within(dialog).getByLabelText("Expression")).toHaveFocus();

    // Compose with the lists.
    fireEvent.click(within(dialog).getByRole("button", { name: "population" }));
    fireEvent.click(within(dialog).getByRole("button", { name: ">" }));
    expect(within(dialog).getByLabelText("Expression")).toHaveValue(
      '"population" > ',
    );
    type("Expression", '"population" > 5');
    fireEvent.click(within(dialog).getByRole("button", { name: "Select" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      "Unknown field",
    );
    expect(callbacks.onSelection).not.toHaveBeenCalled();

    fail = false;
    fireEvent.change(within(dialog).getByLabelText("Selection"), {
      target: { value: "within" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Select" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(callbacks.onSelection).toHaveBeenLastCalledWith([2]);
  });

  it("combines selections and quotes fields", () => {
    const current = new Set([1, 2]);
    expect([...combineSelection(current, [2, 3], "new")]).toEqual([2, 3]);
    expect([...combineSelection(current, [2, 3], "add")]).toEqual([1, 2, 3]);
    expect([...combineSelection(current, [2, 3], "remove")]).toEqual([1]);
    expect([...combineSelection(current, [2, 3], "within")]).toEqual([2]);
    expect(quoteField('a "b"')).toBe('"a ""b"""');
  });

  it("filters rows and clears the filter", async () => {
    await open();
    fireEvent.click(button("Filter rows…"));
    type("Expression", " population > 5 ");
    fireEvent.click(button("Apply"));
    await screen.findByText("population > 5");
    await waitFor(() =>
      expect(lastRows()).toMatchObject({
        filter: "population > 5",
        limit: 200,
      }),
    );
    fireEvent.click(button("Clear filter"));
    await waitFor(() => expect(lastRows()?.["filter"]).toBeNull());
  });

  it("closes with Escape and returns the focus", async () => {
    await open();
    const opener = button("Filter rows…");
    opener.focus();
    fireEvent.click(opener);
    fireEvent.keyDown(document.activeElement!, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(opener).toHaveFocus();
  });
});

describe("field dialogs", () => {
  const updated = { ...pointLayer, data_version: 2 };

  it("adds a field", async () => {
    servePosts({ fields: () => updated });
    await open();
    fireEvent.click(button("Add field…"));
    expect(button("Add")).toBeDisabled();
    type("Name", " density ");
    fireEvent.change(screen.getByLabelText("Type"), {
      target: { value: "decimal" },
    });
    fireEvent.click(button("Add"));
    await waitFor(() =>
      expect(callbacks.onChanged).toHaveBeenCalledWith(updated, []),
    );
    expect(postsTo("fields")).toEqual([{ name: "density", type: "decimal" }]);
    expect(toast.success).toHaveBeenCalled();
  });

  it("shows why a field cannot be added", async () => {
    servePosts({
      fields: () => Promise.reject(axiosError("Field exists", 409)),
    });
    await open();
    fireEvent.click(button("Add field…"));
    type("Name", "name");
    fireEvent.click(button("Add"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Field exists");
    expect(callbacks.onChanged).not.toHaveBeenCalled();
  });

  it("deletes fields only after a confirmation", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    servePosts({ "fields/delete": () => updated });
    await open();
    fireEvent.click(button("Delete fields…"));
    fireEvent.click(screen.getByRole("checkbox", { name: /population/ }));
    fireEvent.click(button("Delete"));
    expect(confirm).toHaveBeenCalled();
    expect(postsTo("fields/delete")).toHaveLength(0);
    confirm.mockReturnValue(true);
    fireEvent.click(button("Delete"));
    await waitFor(() =>
      expect(callbacks.onChanged).toHaveBeenCalledWith(updated, ["population"]),
    );
  });

  it("previews and calculates a new field for selected rows", async () => {
    servePosts({
      calculate: (body: { preview?: boolean }) => ({
        layer: updated,
        updated: body.preview ? 0 : 2,
        preview_fid: body.preview ? 2 : null,
        preview_value: body.preview ? 1.5 : null,
      }),
    });
    await open({ selection: new Set([3, 2]) });
    fireEvent.click(button("Field calculator…"));
    type("Name", "ratio");
    type("Expression", "population / 2");
    expect(await screen.findByText("1.5")).toBeInTheDocument();
    expect(postsTo("calculate")[0]).toMatchObject({ preview: true, fids: [2] });
    fireEvent.click(button("Calculate"));
    await waitFor(() =>
      expect(callbacks.onChanged).toHaveBeenCalledWith(updated, []),
    );
    expect(postsTo("calculate").at(-1)).toEqual({
      field: "ratio",
      new_type: "decimal",
      expression: "population / 2",
      fids: [3, 2],
    });
  });

  it("confirms before overwriting an existing field", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await open();
    fireEvent.click(button("Field calculator…"));
    fireEvent.click(screen.getByLabelText("Update an existing field"));
    fireEvent.change(screen.getByLabelText("Field"), {
      target: { value: "population" },
    });
    type("Expression", "1");
    fireEvent.click(button("Calculate"));
    expect(confirm.mock.calls[0][0]).toContain('Overwrite "population" in all');
    expect(postsTo("calculate").filter((b) => !b["preview"])).toHaveLength(0);
  });
});
