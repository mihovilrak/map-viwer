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
  tableLayer,
} from "../test/mocks";
import { toast } from "../toast";
import { AttributeTable, type AttributeTableProps } from "./AttributeTable";
import {
  combineSelection,
  quoteField,
  renameInExpression,
} from "./ExpressionEditor";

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

  it("has no map tools for a table without geometry", async () => {
    await open({ layer: tableLayer });
    expect(
      screen.queryByRole("button", { name: "Zoom to selection" }),
    ).toBeNull();
    fireEvent.click(button("Select by expression…"));
    expect(screen.queryByRole("button", { name: "$area" })).toBeNull();
    expect(button("$id")).toBeInTheDocument();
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

describe("renaming a field", () => {
  it("rewrites only the field in expressions", () => {
    const rename = (e: string) => renameInExpression(e, "name", "new name");
    expect(rename(`name = 'name' AND "name" <> "names"`)).toBe(
      `"new name" = 'name' AND "new name" <> "names"`,
    );
    expect(rename("$name + name (1) + Name")).toBe("$name + name (1) + Name");
    expect(renameInExpression("lower(lower) = 1e5", "lower", "x")).toBe(
      'lower("x") = 1e5',
    );
    expect(renameInExpression("1e5 + e5", "e5", "x")).toBe('1e5 + "x"');
    expect(renameInExpression('NOT a AND "AND"', "AND", "$&")).toBe(
      'NOT a AND "$&"',
    );
  });

  it("renames it and keeps the sort order and filter", async () => {
    const updated = { ...pointLayer, data_version: 2 };
    servePosts({ "fields/rename": () => updated });
    await open();
    fireEvent.click(button(/^population/));
    fireEvent.click(button("Filter rows…"));
    type("Expression", "population > 1");
    fireEvent.click(button("Apply"));
    await waitFor(() =>
      expect(lastRows()).toMatchObject({ filter: "population > 1" }),
    );
    fireEvent.click(button("Rename field…"));
    fireEvent.change(screen.getByLabelText("Field"), {
      target: { value: "population" },
    });
    expect(button("Rename")).toBeDisabled();
    type("New name", " people ");
    fireEvent.click(button("Rename"));
    await waitFor(() =>
      expect(callbacks.onChanged).toHaveBeenCalledWith(updated, [], {
        from: "population",
        to: "people",
      }),
    );
    expect(postsTo("fields/rename")).toEqual([
      { name: "population", new_name: "people" },
    ]);
    await waitFor(() =>
      expect(lastRows()).toMatchObject({
        sort: "people",
        filter: '"people" > 1',
      }),
    );
  });

  it("shows why a name was refused", async () => {
    servePosts({
      "fields/rename": () => {
        throw axiosError("Field exists", 409);
      },
    });
    await open();
    fireEvent.click(button("Rename field…"));
    type("New name", "population");
    fireEvent.click(button("Rename"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Field exists");
    expect(callbacks.onChanged).not.toHaveBeenCalled();
  });
});

describe("cell editing", () => {
  const updated = { ...pointLayer, data_version: 2 };
  const editor = (label: string) => screen.findByLabelText(label);
  const startEditing = async () => {
    await open();
    fireEvent.click(button("Edit cells"));
  };

  it("only edits when switched on", async () => {
    await open();
    fireEvent.click(screen.getByText("city 1"));
    expect(screen.queryByLabelText("name of feature 1")).toBeNull();
    expect(callbacks.onSelection).toHaveBeenLastCalledWith([1]);
  });

  it("saves with Enter and shows the stored value", async () => {
    servePosts({ cell: () => ({ layer: updated, value: "Zadar" }) });
    await startEditing();
    fireEvent.click(screen.getByText("city 1"));
    const input = await editor("name of feature 1");
    expect(input).toHaveFocus();
    expect(input).toHaveValue("city 1");
    type("name of feature 1", "Zadar ");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(await screen.findByText("Zadar")).toBeInTheDocument();
    expect(screen.queryByLabelText("name of feature 1")).toBeNull();
    expect(postsTo("cell")).toEqual([
      { fid: 1, field: "name", value: "Zadar " },
    ]);
    expect(callbacks.onChanged).toHaveBeenCalledWith(updated, []);
    expect(callbacks.onSelection).not.toHaveBeenCalled();
    expect(screen.getByRole("grid")).toHaveFocus();
  });

  it("sends nothing for Escape or an unchanged value", async () => {
    await startEditing();
    fireEvent.click(screen.getByText("city 1"));
    type("name of feature 1", "other");
    fireEvent.keyDown(await editor("name of feature 1"), { key: "Escape" });
    fireEvent.click(await screen.findByText("city 1"));
    fireEvent.keyDown(await editor("name of feature 1"), { key: "Enter" });
    expect(await screen.findByText("city 1")).toBeInTheDocument();
    expect(postsTo("cell")).toHaveLength(0);
  });

  it("keeps the text when the value is refused", async () => {
    servePosts({
      cell: () => {
        throw axiosError("Not a whole number", 400);
      },
    });
    await startEditing();
    fireEvent.click(screen.getByText("20"));
    type("population of feature 3", "abc");
    fireEvent.keyDown(await editor("population of feature 3"), {
      key: "Enter",
    });
    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith(
        '"population" was not saved: Not a whole number',
      ),
    );
    const input = await editor("population of feature 3");
    expect(input).toHaveValue("abc");
    expect(callbacks.onChanged).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: "Escape" });
    expect(await screen.findByText("20")).toBeInTheDocument();
  });

  it("moves with Tab, and saves when the focus is lost", async () => {
    servePosts({
      cell: ({ value }: { value: string | null }) => ({
        layer: updated,
        value: value && Number(value),
      }),
    });
    await startEditing();
    fireEvent.click(screen.getByText("city 2"));
    fireEvent.keyDown(await editor("name of feature 2"), { key: "Tab" });
    fireEvent.keyDown(await editor("population of feature 2"), { key: "Tab" });
    fireEvent.keyDown(await editor("name of feature 3"), {
      key: "Tab",
      shiftKey: true,
    });
    const input = await editor("population of feature 2");
    type("population of feature 2", "77");
    fireEvent.blur(input);
    expect(await screen.findByText("77")).toBeInTheDocument();
    fireEvent.click(screen.getByText("20"));
    type("population of feature 3", "");
    fireEvent.keyDown(await editor("population of feature 3"), {
      key: "Enter",
    });
    await waitFor(() =>
      expect(postsTo("cell")).toEqual([
        { fid: 2, field: "population", value: "77" },
        { fid: 3, field: "population", value: null },
      ]),
    );
  });

  it("starts with the keyboard and can clear a text", async () => {
    servePosts({ cell: () => ({ layer: updated, value: null }) });
    await startEditing();
    const grid = screen.getByRole("grid");
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    fireEvent.keyDown(grid, { key: "F2" });
    const input = await editor("name of feature 1");
    fireEvent.click(button("NULL"));
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() =>
      expect(postsTo("cell")).toEqual([{ fid: 1, field: "name", value: null }]),
    );
  });
});

describe("CSV export", () => {
  it("exports the rows in the table or the selected ones", async () => {
    servePosts({ export: () => new Blob(["fid"]) });
    const createObjectURL = vi.fn(() => "blob:x");
    Object.assign(URL, { createObjectURL, revokeObjectURL: vi.fn() });
    const names: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      names.push(this.download);
    });
    await open({ selection: new Set([2]) });
    fireEvent.click(button("Export to CSV…"));
    expect(screen.getByLabelText("Rows in the table (3 rows)")).toBeChecked();
    fireEvent.click(button("Export"));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    fireEvent.click(button("Export to CSV…"));
    fireEvent.click(screen.getByLabelText("Selected features (1 row)"));
    fireEvent.click(button("Export"));
    await waitFor(() => expect(names).toEqual(["cities.csv", "cities.csv"]));
    expect(postsTo("export")[1]).toMatchObject({
      only_selected: true,
      selected: [2],
    });
  });

  it("shows errors and needs a selection to export one", async () => {
    servePosts({
      export: () => {
        throw axiosError("Layer is busy", 409);
      },
    });
    await open();
    fireEvent.click(button("Export to CSV…"));
    expect(screen.getByLabelText(/^Selected features/)).toBeDisabled();
    fireEvent.click(button("Export"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Layer is busy");
  });
});
