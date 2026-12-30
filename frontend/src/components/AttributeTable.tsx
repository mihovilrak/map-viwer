/**
 * Attribute table dock: a QGIS-like table of the features of one vector
 * layer, or of the rows of a table without geometry, with sorting, filtering, selection, field tools, cell editing and export. Rows are loaded in
 * pages while scrolling.
 *
 * @module
 */

import {
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "preact/hooks";

import {
  type AttributeRow,
  type BBox,
  errorMessage,
  getRows,
  getSelectionBBox,
  type LayerField,
  type LayerMetadata,
  type RowsQuery,
  selectFeatures,
  setCell,
} from "../api";
import { toast } from "../toast";
import { CellEditor, type CellExit, isEditable } from "./CellEditor";
import { ExportDialog } from "./ExportDialog";
import {
  FilterDialog,
  renameInExpression,
  SelectDialog,
} from "./ExpressionEditor";
import {
  AddFieldDialog,
  CalculatorDialog,
  DeleteFieldsDialog,
  type FieldDialogProps,
  type Rename,
  RenameFieldDialog,
} from "./FieldDialogs";
import { Icon } from "./Icons";
import { show } from "./IdentifyPanel";
import { ToolButton } from "./ToolButton";

/** Height of a table row in pixels; must match `.attribute-grid` in CSS. */
const ROW_HEIGHT = 24;
const PAGE_SIZE = 200;
/** Extra rows drawn above and below the visible ones. */
const OVERSCAN = 8;
/** Delay before loading rows, so fast scrolling sends few requests. */
const LOAD_DELAY = 150;
/** Browsers limit element heights, so later rows cannot be scrolled to. */
const MAX_ROWS = 600_000;
/** Longest range that can be selected with Shift. */
const MAX_RANGE = 5_000;
const MIN_HEIGHT = 140;
/** Space kept for the map when the dock is enlarged. */
const MAP_SPACE = 220;

type Dialog =
  "select" | "filter" | "add" | "rename" | "delete" | "calculate" | "export";

/** The cell being edited: a row position, its feature and a field name. */
type Cell = { index: number; fid: number; field: string };

type Sort = { field: string; descending: boolean };

/** Loaded rows, with the query they answer. */
type View = {
  query: RowsQuery;
  total: number;
  matched: number;
  fields: LayerField[];
  pages: ReadonlyMap<number, AttributeRow[]>;
};

/** Props of {@link AttributeTable}. */
export type AttributeTableProps = {
  layer: LayerMetadata;
  /** Selected feature ids. */
  selection: ReadonlySet<number>;
  /** The geometry is being edited, so the fields must stay as they are. */
  fieldsLocked?: boolean;
  /** Height of the dock in pixels. */
  height: number;
  onHeight: (height: number) => void;
  onSelection: (selection: ReadonlySet<number>) => void;
  /** Zoom the map to an EPSG:3857 extent. */
  onZoom: (extent: BBox) => void;
  /** Fields or values were changed. */
  onChanged: FieldDialogProps["onChanged"];
  onClose: () => void;
};

const count = (n: number): string => n.toLocaleString("en");

const rowAt = (view: View, index: number): AttributeRow | undefined =>
  view.pages.get(Math.floor(index / PAGE_SIZE))?.[index % PAGE_SIZE];

/** A view with one value replaced, if its row is loaded. */
function withValue(view: View, fid: number, name: string, value: unknown) {
  const column = view.fields.findIndex((f) => f.name === name);
  const pages = new Map(view.pages);
  for (const [page, rows] of pages) {
    if (column >= 0 && rows.some((r) => r.fid === fid)) {
      pages.set(
        page,
        rows.map((r) =>
          r.fid === fid
            ? {
                fid,
                values: r.values.map((v, i) => (i === column ? value : v)),
              }
            : r,
        ),
      );
    }
  }
  return { ...view, pages };
}

/** Dock with the attributes of all features of a vector layer. */
export function AttributeTable(props: AttributeTableProps) {
  const { layer, selection, height, onHeight, onSelection } = props;
  const { onZoom, onChanged, onClose, fieldsLocked = false } = props;
  const id = useId();
  const scrollRef = useRef<HTMLDivElement>(null);
  const gridRef = useRef<HTMLTableElement>(null);

  const [sort, setSort] = useState<Sort | null>(null);
  const [filter, setFilter] = useState<string | null>(null);
  const [onlySelected, setOnlySelected] = useState(false);
  const [selectedFirst, setSelectedFirst] = useState(false);
  const [reloads, setReloads] = useState(0);
  const [lastExpression, setLastExpression] = useState("");
  const [dialog, setDialog] = useState<Dialog | null>(null);
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const [cell, setOpenCell] = useState<Cell | null>(null);

  const [view, setView] = useState<View | null>(null);
  const [failure, setFailure] = useState<{
    query: RowsQuery;
    message: string;
  } | null>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [cursor, setCursor] = useState<number | null>(null);
  // Start of a Shift range; only valid for the row order it was set in.
  const anchorRef = useRef<{ query: RowsQuery; index: number } | null>(null);

  // The selection is part of the query only when it affects the rows.
  const sent = onlySelected || selectedFirst ? selection : null;
  const version = layer.data_version;
  const query = useMemo<RowsQuery>(
    () => ({
      filter,
      sort: sort?.field ?? null,
      descending: sort?.descending ?? false,
      only_selected: onlySelected,
      selected_first: selectedFirst,
      selected: sent ? [...sent] : [],
    }),
    // A new object is a new load: after data changes and on "Reload" too.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [filter, sort, onlySelected, selectedFirst, sent, version, reloads],
  );
  const queryRef = useRef(query);
  useLayoutEffect(() => {
    queryRef.current = query;
  }, [query]);

  // ---------------------------------------------------------------- loading

  const rowCount = Math.min(view?.matched ?? 0, MAX_ROWS);
  const top = Math.min(
    Math.floor(scrollTop / ROW_HEIGHT),
    Math.max(0, rowCount - 1),
  );
  const first = Math.max(0, top - OVERSCAN);
  const last = Math.min(
    rowCount,
    top + Math.ceil(height / ROW_HEIGHT) + OVERSCAN,
  );
  const firstPage = Math.floor(first / PAGE_SIZE);
  const lastPage = Math.floor(Math.max(first, last - 1) / PAGE_SIZE);

  const inFlightRef = useRef<{ query: RowsQuery; pages: Set<number> }>({
    query,
    pages: new Set(),
  });

  useEffect(() => {
    if (failure?.query === query) {
      return undefined;
    }
    // Rows must not move under an open editor; load when it closes.
    if (cell && view?.query !== query) {
      return undefined;
    }
    if (inFlightRef.current.query !== query) {
      inFlightRef.current = { query, pages: new Set() };
    }
    const { pages: inFlight } = inFlightRef.current;
    const loaded = view?.query === query ? view.pages : null;
    const missing: number[] = [];
    for (let page = firstPage; page <= lastPage; page++) {
      if (!loaded?.has(page) && !inFlight.has(page)) {
        missing.push(page);
      }
    }
    if (missing.length === 0) {
      return undefined;
    }
    const load = async (page: number) => {
      inFlight.add(page);
      try {
        const data = await getRows(layer.id, {
          ...query,
          offset: page * PAGE_SIZE,
          limit: PAGE_SIZE,
        });
        if (queryRef.current !== query) {
          return;
        }
        setView((cur) => ({
          query,
          total: data.total,
          matched: data.matched,
          fields: data.fields,
          pages: new Map([
            ...(cur?.query === query ? cur.pages : []),
            [page, data.rows],
          ]),
        }));
      } catch (err: unknown) {
        if (queryRef.current === query) {
          setFailure({ query, message: errorMessage(err) });
        }
      } finally {
        inFlight.delete(page);
      }
    };
    const timer = setTimeout(
      () => missing.forEach((page) => void load(page)),
      view ? LOAD_DELAY : 0,
    );
    return () => clearTimeout(timer);
  }, [layer.id, query, view, failure, firstPage, lastPage, cell]);

  /** Show the first rows, after a change of the row order. */
  const toTop = () => {
    scrollRef.current?.scrollTo?.({ top: 0 });
    setScrollTop(0);
    setCursor(null);
  };

  const fields = view?.fields ?? [];
  const error = failure?.query === query ? failure.message : null;
  const loading = !error && !cell && view?.query !== query;

  // -------------------------------------------------------------- selection

  /** Run a selection tool, reporting errors. */
  const run = async (action: () => Promise<void>) => {
    setBusy(true);
    try {
      await action();
    } catch (err: unknown) {
      toast.error(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const selectAll = () =>
    run(async () => {
      const found = await selectFeatures(layer.id, { filter });
      onSelection(new Set([...selection, ...found]));
    });

  const invert = () =>
    run(async () => {
      const found = await selectFeatures(layer.id, {
        filter,
        invert: [...selection],
      });
      onSelection(new Set(found));
    });

  const zoomToSelection = () =>
    run(async () => {
      const bbox = await getSelectionBBox(layer.id, [...selection]);
      if (bbox) {
        onZoom(bbox);
      } else {
        toast.error("The selected features have no geometry");
      }
    });

  /** Select the rows between two positions, loading the ones not seen yet. */
  const selectRange = (shown: View, a: number, b: number, add: boolean) =>
    run(async () => {
      const from = Math.min(a, b);
      const to = Math.max(a, b);
      if (to - from >= MAX_RANGE) {
        toast.error(
          `Shift selects at most ${count(MAX_RANGE)} rows; use a filter and "Select all" instead`,
        );
        return;
      }
      const next = new Set(add ? selection : []);
      const end = Math.floor(to / PAGE_SIZE);
      for (let page = Math.floor(from / PAGE_SIZE); page <= end; page++) {
        const rows =
          shown.pages.get(page) ??
          (
            await getRows(layer.id, {
              ...shown.query,
              offset: page * PAGE_SIZE,
              limit: PAGE_SIZE,
            })
          ).rows;
        rows.forEach((row, i) => {
          const index = page * PAGE_SIZE + i;
          if (index >= from && index <= to) {
            next.add(row.fid);
          }
        });
      }
      onSelection(next);
    });

  const pick = (index: number, toggle: boolean, range: boolean) => {
    const row = view && rowAt(view, index);
    if (!row || busy) {
      return;
    }
    setCursor(index);
    const anchor = anchorRef.current;
    if (range && anchor?.query === view.query) {
      void selectRange(view, anchor.index, index, toggle);
      return;
    }
    anchorRef.current = { query: view.query, index };
    if (!toggle) {
      onSelection(new Set([row.fid]));
      return;
    }
    const next = new Set(selection);
    if (!next.delete(row.fid)) {
      next.add(row.fid);
    }
    onSelection(next);
  };

  // ---------------------------------------------------------------- editing

  // Saved values can arrive after a new render of the app.
  const onChangedRef = useRef(onChanged);
  useLayoutEffect(() => {
    onChangedRef.current = onChanged;
  });
  // Values are saved one after the other, so the newest version comes last.
  const savesRef = useRef<Promise<unknown>>(Promise.resolve());

  const saveCell = (
    { fid, field }: Cell,
    value: string | null,
  ): Promise<boolean> => {
    const save = async () => {
      try {
        const result = await setCell(layer.id, fid, field, value);
        // Show it now; the table is loaded again for the row order.
        setView((cur) => cur && withValue(cur, fid, field, result.value));
        onChangedRef.current(result.layer, []);
        return true;
      } catch (err: unknown) {
        toast.error(`"${field}" was not saved: ${errorMessage(err)}`);
        return false;
      }
    };
    const saved = savesRef.current.then(save);
    savesRef.current = saved;
    return saved;
  };

  const editCell = (index: number, field: string | undefined): boolean => {
    const row = view && rowAt(view, index);
    if (!row || field === undefined) {
      return false;
    }
    setCursor(index);
    setOpenCell({ index, fid: row.fid, field });
    return true;
  };

  const closeCell = (closed: Cell, exit: CellExit) => {
    // Another cell may be open already.
    setOpenCell((cur) => (cur === closed ? null : cur));
    if (exit === "blur") {
      return;
    }
    if (exit !== "stay") {
      const names = fields.filter(isEditable).map((f) => f.name);
      const at = names.indexOf(closed.field) + (exit === "next" ? 1 : -1);
      if (
        at < 0
          ? editCell(closed.index - 1, names.at(-1))
          : at < names.length
            ? editCell(closed.index, names[at])
            : editCell(closed.index + 1, names[0])
      ) {
        return;
      }
    }
    gridRef.current?.focus({ preventScroll: true });
  };

  const onGridKey = (e: KeyboardEvent) => {
    const page = Math.max(1, Math.floor(height / ROW_HEIGHT) - 4);
    const at = cursor ?? -1;
    const moves: Record<string, number> = {
      ArrowDown: at + 1,
      ArrowUp: at - 1,
      PageDown: at + page,
      PageUp: at - page,
      Home: 0,
      End: rowCount - 1,
    };
    const target = moves[e.key];
    if (target !== undefined && rowCount > 0) {
      e.preventDefault();
      const next = Math.min(rowCount - 1, Math.max(0, target));
      setCursor(next);
      const box = scrollRef.current;
      if (box) {
        // The sticky header covers one row.
        const visible = box.clientHeight - 2 * ROW_HEIGHT;
        const y = next * ROW_HEIGHT;
        if (y < box.scrollTop) {
          box.scrollTop = y;
        } else if (y > box.scrollTop + visible) {
          box.scrollTop = y - visible;
        }
      }
    } else if (
      editing &&
      cursor !== null &&
      (e.key === "F2" || e.key === "Enter")
    ) {
      e.preventDefault();
      editCell(cursor, fields.find(isEditable)?.name);
    } else if ((e.key === " " || e.key === "Enter") && cursor !== null) {
      e.preventDefault();
      pick(cursor, e.key === " " || e.ctrlKey || e.metaKey, e.shiftKey);
    } else if (e.key.toLowerCase() === "a" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      void selectAll();
    }
  };

  const onSort = (field: string) => {
    setSort((cur) =>
      cur?.field !== field
        ? { field, descending: false }
        : cur.descending
          ? null
          : { field, descending: true },
    );
    toTop();
  };

  const changed = (
    updated: LayerMetadata,
    deleted: string[],
    renamed?: Rename,
  ) => {
    if (sort && deleted.includes(sort.field)) {
      setSort(null);
    }
    if (!renamed) {
      onChanged(updated, deleted);
      return;
    }
    const { from, to } = renamed;
    if (sort?.field === from) {
      setSort({ ...sort, field: to });
    }
    setFilter((cur) => cur && renameInExpression(cur, from, to));
    setLastExpression((cur) => renameInExpression(cur, from, to));
    onChanged(updated, deleted, renamed);
  };

  // ----------------------------------------------------------------- resize

  const resize = (value: number) =>
    onHeight(
      Math.round(
        Math.max(MIN_HEIGHT, Math.min(value, window.innerHeight - MAP_SPACE)),
      ),
    );
  const dragRef = useRef<{ y: number; height: number } | null>(null);

  // ----------------------------------------------------------------- render

  const header = (name: string, type: string, number: boolean) => {
    const sorted = sort?.field === name ? sort : null;
    return (
      <th
        key={name}
        scope="col"
        class={number ? "number" : undefined}
        aria-sort={
          sorted ? (sorted.descending ? "descending" : "ascending") : "none"
        }
      >
        <button
          type="button"
          title={`${name} (${type})`}
          onClick={() => onSort(name)}
        >
          <span>{name}</span>
          {sorted && (
            <span aria-hidden="true">{sorted.descending ? "▼" : "▲"}</span>
          )}
        </button>
      </th>
    );
  };

  const spacer = (rows: number) =>
    rows > 0 && (
      <tr class="spacer" aria-hidden="true">
        <td
          colSpan={fields.length + 1}
          style={{ height: `${rows * ROW_HEIGHT}px` }}
        />
      </tr>
    );

  const rows = [];
  for (let index = first; view && index < last; index++) {
    const row = rowAt(view, index);
    const classes = [
      row && selection.has(row.fid) ? "selected" : "",
      index === cursor ? "cursor" : "",
    ];
    rows.push(
      <tr
        key={index}
        id={`${id}-row-${index}`}
        class={classes.filter(Boolean).join(" ") || undefined}
        aria-rowindex={index + 2}
        aria-selected={!!row && selection.has(row.fid)}
        onClick={(e) => pick(index, e.ctrlKey || e.metaKey, e.shiftKey)}
      >
        <td class="number">{row ? row.fid : "…"}</td>
        {fields.map((f, i) => {
          const value = row?.values[i];
          const text = row ? show(value) : "";
          const isNull = value === null || value === undefined;
          const canEdit = editing && !!row && isEditable(f);
          if (
            row &&
            cell?.index === index &&
            cell.fid === row.fid &&
            cell.field === f.name
          ) {
            return (
              <td key={f.name} class="editing">
                <CellEditor
                  key={`${cell.fid}`}
                  field={f}
                  value={value}
                  label={`${f.name} of feature ${row.fid}`}
                  onSave={(next) => saveCell(cell, next)}
                  onClose={(exit) => closeCell(cell, exit)}
                />
              </td>
            );
          }
          return (
            <td
              key={f.name}
              title={text}
              class={
                [
                  isNull ? "null" : f.kind === "number" ? "number" : "",
                  canEdit ? "editable" : "",
                ]
                  .filter(Boolean)
                  .join(" ") || undefined
              }
              onClick={(e) => {
                if (canEdit && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
                  e.stopPropagation();
                  editCell(index, f.name);
                }
              }}
            >
              {text}
            </td>
          );
        })}
      </tr>,
    );
  }

  const none = selection.size === 0;
  const dialogProps = { layer, fields, onClose: () => setDialog(null) };

  return (
    <section
      class="panel attribute-table"
      aria-labelledby={`${id}-title`}
      style={{ height: `${height}px` }}
    >
      <div
        class="resize-handle"
        role="separator"
        aria-orientation="horizontal"
        aria-label="Resize attribute table"
        aria-valuenow={height}
        aria-valuemin={MIN_HEIGHT}
        tabIndex={0}
        onPointerDown={(e) => {
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          dragRef.current = { y: e.clientY, height };
        }}
        onPointerMove={(e) => {
          const drag = dragRef.current;
          if (drag) {
            resize(drag.height + drag.y - e.clientY);
          }
        }}
        onPointerUp={() => (dragRef.current = null)}
        onPointerCancel={() => (dragRef.current = null)}
        onKeyDown={(e) => {
          if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            e.preventDefault();
            resize(height + (e.key === "ArrowUp" ? 24 : -24));
          }
        }}
      />
      <header class="panel-header">
        <h2 id={`${id}-title`}>
          <Icon name="table" size={16} /> {layer.name}
        </h2>
        <span class="table-counts" aria-live="polite">
          {view && (
            <>
              {count(view.total)} total
              {(filter !== null || onlySelected) &&
                ` · ${count(view.matched)} shown`}
              {` · ${count(selection.size)} selected`}
            </>
          )}
          {loading && " · Loading…"}
        </span>
        <button
          type="button"
          class="icon-button"
          aria-label="Close attribute table"
          onClick={onClose}
        >
          <Icon name="close" size={16} />
        </button>
      </header>
      <div class="panel-toolbar" role="toolbar" aria-label="Table tools">
        <ToolButton
          icon="selectExpression"
          label="Select by expression…"
          disabled={!view || busy}
          onClick={() => setDialog("select")}
        />
        <ToolButton
          icon="selectAll"
          label="Select all"
          disabled={busy}
          onClick={() => void selectAll()}
        />
        <ToolButton
          icon="invertSelection"
          label="Invert selection"
          disabled={busy}
          onClick={() => void invert()}
        />
        <ToolButton
          icon="deselect"
          label="Deselect all"
          disabled={busy || none}
          onClick={() => onSelection(new Set())}
        />
        <span class="toolbar-separator" />
        <ToolButton
          icon="moveTop"
          label="Move selection to top"
          pressed={selectedFirst}
          onClick={() => {
            setSelectedFirst(!selectedFirst);
            toTop();
          }}
        />
        <ToolButton
          icon="onlySelected"
          label="Show only selected"
          pressed={onlySelected}
          onClick={() => {
            setOnlySelected(!onlySelected);
            toTop();
          }}
        />
        {layer.provider !== "table" && (
          <ToolButton
            icon="zoomLayer"
            label="Zoom to selection"
            disabled={busy || none}
            onClick={() => void zoomToSelection()}
          />
        )}
        <span class="toolbar-separator" />
        <ToolButton
          icon="filter"
          label="Filter rows…"
          disabled={!view}
          pressed={filter !== null}
          onClick={() => setDialog("filter")}
        />
        <span class="toolbar-separator" />
        <ToolButton
          icon="edit"
          label="Edit cells"
          disabled={!fields.some(isEditable)}
          pressed={editing}
          onClick={() => setEditing(!editing)}
        />
        <ToolButton
          icon="addColumn"
          label="Add field…"
          disabled={!view || fieldsLocked}
          onClick={() => setDialog("add")}
        />
        <ToolButton
          icon="renameColumn"
          label="Rename field…"
          disabled={fields.length === 0 || fieldsLocked}
          onClick={() => setDialog("rename")}
        />
        <ToolButton
          icon="deleteColumn"
          label="Delete fields…"
          disabled={fields.length === 0 || fieldsLocked}
          onClick={() => setDialog("delete")}
        />
        <ToolButton
          icon="calculator"
          label="Field calculator…"
          disabled={!view}
          onClick={() => setDialog("calculate")}
        />
        <span class="toolbar-separator" />
        <ToolButton
          icon="download"
          label="Export to CSV…"
          disabled={!view}
          onClick={() => setDialog("export")}
        />
        <span class="toolbar-spacer" />
        <ToolButton
          icon="reload"
          label="Reload table"
          onClick={() => setReloads((n) => n + 1)}
        />
      </div>

      {filter !== null && (
        <div class="filter-strip">
          <span>
            Filter: <code>{filter}</code>
          </span>
          <button
            type="button"
            class="link-button"
            onClick={() => {
              setFilter(null);
              toTop();
            }}
          >
            Clear filter
          </button>
        </div>
      )}
      {error && (
        <div class="table-message form-error" role="alert">
          Could not load rows: {error}
        </div>
      )}
      {view && view.matched > MAX_ROWS && (
        <div class="table-message hint">
          Showing the first {count(MAX_ROWS)} rows. Use a filter to see others.
        </div>
      )}

      <div
        ref={scrollRef}
        class="attribute-scroll"
        onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
      >
        {view && (
          <table
            ref={gridRef}
            class="attribute-grid"
            role="grid"
            aria-label={`Attributes of ${layer.name}`}
            aria-multiselectable="true"
            aria-rowcount={rowCount + 1}
            aria-busy={loading}
            aria-activedescendant={
              cursor !== null && cursor >= first && cursor < last
                ? `${id}-row-${cursor}`
                : undefined
            }
            tabIndex={0}
            style={{
              width: `${fields.reduce(
                (sum, f) => sum + (f.kind === "number" ? 120 : 180),
                80,
              )}px`,
            }}
            onKeyDown={(e) => {
              // Header buttons keep their own Space and Enter.
              if (e.target === e.currentTarget) {
                onGridKey(e);
              }
            }}
          >
            <colgroup>
              <col style={{ width: "80px" }} />
              {fields.map((f) => (
                <col
                  key={f.name}
                  style={{ width: f.kind === "number" ? "120px" : "180px" }}
                />
              ))}
            </colgroup>
            <thead>
              <tr aria-rowindex={1}>
                {header("fid", "feature id", true)}
                {fields.map((f) => header(f.name, f.type, f.kind === "number"))}
              </tr>
            </thead>
            <tbody>
              {spacer(first)}
              {rows}
              {spacer(rowCount - last)}
            </tbody>
          </table>
        )}
        {view?.matched === 0 && !loading && (
          <p class="table-message hint">
            {view.total === 0
              ? layer.provider === "table"
                ? "This table has no rows."
                : "This layer has no features."
              : onlySelected && none
                ? "No features are selected."
                : "No rows match."}
          </p>
        )}
      </div>

      {dialog === "select" && (
        <SelectDialog
          {...dialogProps}
          selection={selection}
          initial={lastExpression}
          filtered={filter !== null}
          onSelect={(next, expression) => {
            setLastExpression(expression);
            onSelection(next);
          }}
        />
      )}
      {dialog === "filter" && (
        <FilterDialog
          {...dialogProps}
          initial={filter ?? ""}
          onApply={(next) => {
            setFilter(next);
            toTop();
          }}
        />
      )}
      {dialog === "add" && (
        <AddFieldDialog {...dialogProps} onChanged={changed} />
      )}
      {dialog === "rename" && (
        <RenameFieldDialog {...dialogProps} onChanged={changed} />
      )}
      {dialog === "export" && view && (
        <ExportDialog
          layer={layer}
          query={query}
          matched={view.matched}
          selection={selection}
          onClose={() => setDialog(null)}
        />
      )}
      {dialog === "delete" && (
        <DeleteFieldsDialog {...dialogProps} onChanged={changed} />
      )}
      {dialog === "calculate" && (
        <CalculatorDialog
          {...dialogProps}
          selection={selection}
          onChanged={changed}
        />
      )}
    </section>
  );
}
