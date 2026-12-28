/**
 * Right-hand dock with all tools: a tree of categories and groups, a search,
 * the recently used tools and the runs of this session.
 *
 * Keyboard in the tree: up and down move, right and left open and close,
 * Enter opens a tool.
 *
 * @module
 */

import type { TargetedKeyboardEvent } from "preact";
import { useEffect, useId, useMemo, useRef, useState } from "preact/hooks";

import type { LayerMetadata } from "../api";
import {
  foundRows,
  indexTools,
  MAX_FOUND,
  searchTools,
  type ToolPrefs,
  type ToolRow,
  treeRows,
} from "../tools/catalogue";
import { sourceName } from "../tools/form";
import { failedItems, isFinished, runLabel } from "../tools/runs";
import type { RunRecord } from "../tools/useTools";
import type { RunStatus, ToolSummary } from "../toolsApi";
import { Icon, type IconName } from "./Icons";

/** Props of {@link ToolsPanel}. */
export type ToolsPanelProps = {
  /** Layers of the application, for their names. */
  layers: LayerMetadata[];
  /** All tools; `null` while they are loading. */
  tools: ToolSummary[] | null;
  error: string | null;
  prefs: ToolPrefs;
  /** Runs of this session, latest first. */
  records: RunRecord[];
  onPrefs: (patch: Partial<ToolPrefs>) => void;
  onRetry: () => void;
  onOpen: (tool: ToolSummary) => void;
  /** Show a run in its dialog. */
  onOpenRun: (record: RunRecord) => void;
  onClose: () => void;
};

const count = (n: number): string => n.toLocaleString("en");

const toolCount = (n: number): string =>
  `${count(n)} ${n === 1 ? "tool" : "tools"}`;

const RUN_ICONS: Record<RunStatus, IconName | null> = {
  pending: null,
  processing: null,
  completed: "check",
  failed: "alert",
  cancelled: "close",
};

/** Tool and data of a run, such as "Buffer: roads". */
function runTitle({ tool, form }: RunRecord, layers: LayerMetadata[]): string {
  const sources = form.inputs[tool.inputs[0]?.name ?? ""] ?? [];
  const [first] = sources;
  return first
    ? `${tool.name}: ${sourceName(first, layers)}${
        sources.length > 1 ? ` and ${sources.length - 1} more` : ""
      }`
    : tool.name;
}

/** The tools panel. */
export function ToolsPanel(props: ToolsPanelProps) {
  const { layers, tools, error, prefs, records, onPrefs, onRetry } = props;
  const { onOpen, onOpenRun, onClose } = props;
  const id = useId();
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const treeRef = useRef<HTMLUListElement>(null);

  useEffect(() => {
    searchRef.current?.focus();
  }, []);

  const searching = /[\p{L}\p{N}]/u.test(query);
  const { availableOnly } = prefs;
  const shown = useMemo(
    () => (tools ?? []).filter((t) => t.available || !availableOnly),
    [tools, availableOnly],
  );
  const index = useMemo(() => indexTools(shown), [shown]);
  const found = useMemo(
    () => (searching ? searchTools(index, query) : null),
    [index, query, searching],
  );
  const open = useMemo(() => new Set(prefs.open), [prefs.open]);
  const rows = useMemo(
    () => (found ? foundRows(found) : treeRows(shown, open, prefs.recent)),
    [found, shown, open, prefs.recent],
  );
  const available = useMemo(
    () => (tools ?? []).filter((t) => t.available).length,
    [tools],
  );
  const planned = (tools?.length ?? 0) - available;
  // The row that Tab goes to.
  const current = rows.find((r) => r.id === cursor)?.id ?? rows[0]?.id;

  const toggle = (rowId: string) =>
    onPrefs({
      open: open.has(rowId)
        ? prefs.open.filter((o) => o !== rowId)
        : [...prefs.open, rowId],
    });

  const activate = (row: ToolRow) => {
    setCursor(row.id);
    if (row.kind !== "tool") {
      toggle(row.id);
    } else if (row.tool.available) {
      onOpen(row.tool);
    }
  };

  const focusRow = (row: ToolRow | undefined) => {
    if (row) {
      setCursor(row.id);
      treeRef.current
        ?.querySelector<HTMLElement>(`[data-row-id="${CSS.escape(row.id)}"]`)
        ?.focus();
    }
  };

  const onRowKey = (
    event: TargetedKeyboardEvent<HTMLElement>,
    row: ToolRow,
    at: number,
  ) => {
    const isOpen = row.kind !== "tool" && row.open;
    switch (event.key) {
      case "ArrowDown":
        focusRow(rows[at + 1]);
        break;
      case "ArrowUp":
        focusRow(rows[at - 1]);
        break;
      case "Home":
        focusRow(rows[0]);
        break;
      case "End":
        focusRow(rows.at(-1));
        break;
      case "ArrowRight":
        if (row.kind !== "tool" && !isOpen) {
          toggle(row.id);
        } else if (isOpen) {
          focusRow(rows[at + 1]);
        }
        break;
      case "ArrowLeft":
        if (isOpen) {
          toggle(row.id);
        } else {
          focusRow(rows.slice(0, at).findLast((r) => r.level < row.level));
        }
        break;
      case "Enter":
      case " ":
        activate(row);
        break;
      default:
        return;
    }
    event.preventDefault();
  };

  const rowView = (row: ToolRow, at: number) => {
    const common = {
      role: "treeitem" as const,
      "aria-level": row.level,
      "data-row-id": row.id,
      tabIndex: row.id === current ? 0 : -1,
      onClick: () => activate(row),
      onKeyDown: (e: TargetedKeyboardEvent<HTMLElement>) =>
        onRowKey(e, row, at),
    };
    if (row.kind !== "tool") {
      return (
        <li
          key={row.id}
          {...common}
          class={`tree-row tools-row tools-${row.kind}`}
          aria-expanded={row.open}
          aria-label={`${row.name}, ${toolCount(row.count)}`}
        >
          <span class={`tree-caret${row.open ? " open" : ""}`}>
            <Icon name="caret" size={14} />
          </span>
          <span class="tree-name">{row.name}</span>
          <span class="tree-meta">{count(row.count)}</span>
        </li>
      );
    }
    const { tool, path } = row;
    return (
      <li
        key={row.id}
        {...common}
        class={[
          "tree-row tools-row tools-tool",
          path && "tools-found",
          !tool.available && "tools-planned",
        ]
          .filter(Boolean)
          .join(" ")}
        aria-label={tool.available ? tool.name : `${tool.name}, planned`}
        aria-disabled={!tool.available || undefined}
        title={
          tool.available
            ? tool.description
            : `${tool.description}\nPlanned, not available yet`
        }
      >
        <Icon name="tools" size={14} class="tree-group-icon" />
        <span class="tree-name">
          {tool.name}
          {path && <small>{path}</small>}
        </span>
        {!tool.available && <span class="tree-meta">planned</span>}
      </li>
    );
  };

  return (
    <aside class="panel tools-panel" aria-labelledby={`${id}-title`}>
      <header class="panel-header">
        <h2 id={`${id}-title`}>
          <Icon name="tools" size={16} /> Tools
        </h2>
        <button
          type="button"
          class="icon-button"
          aria-label="Close tools"
          onClick={onClose}
        >
          <Icon name="close" size={16} />
        </button>
      </header>
      <div class="tools-search">
        <input
          ref={searchRef}
          type="search"
          placeholder="Search tools…"
          aria-label="Search tools"
          autocomplete="off"
          spellcheck={false}
          value={query}
          onInput={(e) => setQuery(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") {
              e.preventDefault();
              focusRow(rows[0]);
            } else if (e.key === "Enter") {
              const first = found?.find((t) => t.available);
              if (first) {
                onOpen(first);
              }
            } else if (e.key === "Escape" && query) {
              e.preventDefault();
              e.stopPropagation();
              setQuery("");
            }
          }}
        />
        <div class="tools-filter">
          <label>
            <input
              type="checkbox"
              checked={availableOnly}
              onChange={(e) =>
                onPrefs({ availableOnly: e.currentTarget.checked })
              }
            />
            Available only
          </label>
          {tools && (
            <span class="hint" aria-live="polite">
              {found
                ? `${count(found.length)} found`
                : availableOnly
                  ? toolCount(available)
                  : `${count(available)} available, ${count(planned)} planned`}
            </span>
          )}
        </div>
      </div>

      <div class="tree-scroll">
        {error && (
          <div class="tree-empty" role="alert">
            <p class="form-error">Could not load the tools: {error}</p>
            <button type="button" class="button" onClick={onRetry}>
              Retry
            </button>
          </div>
        )}
        {!tools && !error && <p class="hint tools-message">Loading tools…</p>}
        {rows.length > 0 && (
          <ul class="tree" role="tree" aria-label="Tools" ref={treeRef}>
            {rows.map(rowView)}
          </ul>
        )}
        {tools && rows.length === 0 && (
          <p class="hint tools-message">
            {found
              ? availableOnly && planned > 0
                ? "No available tool matches. Turn off “Available only” to search the planned ones."
                : "No tool matches."
              : "No tools are available yet."}
          </p>
        )}
        {found && found.length > MAX_FOUND && (
          <p class="hint tools-message">
            Showing the first {MAX_FOUND}. Type more to narrow the search.
          </p>
        )}
      </div>

      {records.length > 0 && (
        <section class="tools-runs" aria-labelledby={`${id}-runs`}>
          <h3 id={`${id}-runs`}>Runs</h3>
          <ul>
            {records.map((record) => {
              const { status, progress, items, id: runId } = record.run;
              const failed = isFinished(status) ? failedItems(record.run) : 0;
              const icon = failed > 0 ? "alert" : RUN_ICONS[status];
              const name = runTitle(record, layers);
              return (
                <li key={runId}>
                  <button
                    type="button"
                    class={`menu-item run-${failed > 0 ? "failed" : status}`}
                    title={name}
                    onClick={() => onOpenRun(record)}
                  >
                    {icon ? (
                      <Icon name={icon} size={14} />
                    ) : (
                      <span class="spinner" aria-hidden="true" />
                    )}
                    <span class="tree-name">{name}</span>{" "}
                    <span class="tree-meta">
                      {failed > 0
                        ? `${failed} of ${items.length} failed`
                        : runLabel(status, progress)}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </aside>
  );
}
