/**
 * The tool catalogue as rows of the tools panel: tree, search and saved
 * preferences.
 *
 * @module
 */

import type { ToolSummary } from "../toolsApi";

/** Most tools shown for a search. */
export const MAX_FOUND = 100;

/** Most tools remembered as recently used. */
export const MAX_RECENT = 8;

/** One visible row of the tree. */
export type ToolRow =
  | {
      kind: "category" | "group";
      /** Id of the row, also used to remember that it is open. */
      id: string;
      level: number;
      name: string;
      count: number;
      open: boolean;
    }
  | {
      kind: "tool";
      id: string;
      level: number;
      tool: ToolSummary;
      /** Category and group, shown when the tree does not. */
      path?: string;
    };

/** What the panel remembers in `localStorage`. */
export type ToolPrefs = {
  /** Tool ids, latest first. */
  recent: string[];
  availableOnly: boolean;
  /** Ids of open rows. */
  open: string[];
};

const RECENT_ID = "recent";

/** Preferences of a first visit. */
export const DEFAULT_TOOL_PREFS: ToolPrefs = {
  recent: [],
  availableOnly: true,
  open: [RECENT_ID],
};

const STORAGE_KEY = "mapviewer:tools:v1";

const strings = (value: unknown): string[] | null =>
  Array.isArray(value)
    ? value.filter((v): v is string => typeof v === "string")
    : null;

/** Read the preferences; returns defaults when missing or unreadable. */
export function loadToolPrefs(): ToolPrefs {
  try {
    const raw = globalThis.localStorage?.getItem(STORAGE_KEY);
    const saved = (raw ? JSON.parse(raw) : {}) as Partial<ToolPrefs>;
    return {
      recent: strings(saved.recent) ?? DEFAULT_TOOL_PREFS.recent,
      availableOnly: saved.availableOnly !== false,
      open: strings(saved.open) ?? DEFAULT_TOOL_PREFS.open,
    };
  } catch {
    return DEFAULT_TOOL_PREFS;
  }
}

/** Save the preferences; storage errors are ignored. */
export function saveToolPrefs(prefs: ToolPrefs): void {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Persistence is a convenience; the panel works without it.
  }
}

/** Put a tool at the start of the recently used ones. */
export const withRecent = (recent: string[], id: string): string[] =>
  [id, ...recent.filter((r) => r !== id)].slice(0, MAX_RECENT);

/** Lower case words, without punctuation: "Multi-ring" is "multi ring". */
const normalize = (text: string): string =>
  text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();

/** A tool with the texts that a search looks at. */
export type IndexedTool = { tool: ToolSummary; name: string; all: string };

/** Prepare the tools for {@link searchTools}. */
export const indexTools = (tools: ToolSummary[]): IndexedTool[] =>
  tools.map((tool) => ({
    tool,
    name: normalize(tool.name),
    all: normalize(
      [tool.name, tool.category, tool.group, tool.description].join(" "),
    ),
  }));

/**
 * Tools that contain every word of a query, best matches first: names that
 * start with it, names with a word that starts with it, other names, then
 * matches in the category or description.
 *
 * @param index - Tools from {@link indexTools}.
 * @param query - What the user typed; must not be blank.
 */
export function searchTools(
  index: IndexedTool[],
  query: string,
): ToolSummary[] {
  const text = normalize(query);
  const words = text.split(" ");
  const ranks: ToolSummary[][] = [[], [], [], []];
  for (const { tool, name, all } of index) {
    if (!words.every((w) => all.includes(w))) {
      continue;
    }
    const rank = name.startsWith(text)
      ? 0
      : words.every((w) => ` ${name}`.includes(` ${w}`))
        ? 1
        : words.every((w) => name.includes(w))
          ? 2
          : 3;
    ranks[rank]?.push(tool);
  }
  return ranks.flat();
}

/** Rows for the results of a search. */
export const foundRows = (tools: ToolSummary[]): ToolRow[] =>
  tools.slice(0, MAX_FOUND).map((tool) => ({
    kind: "tool",
    id: `tool:${tool.id}`,
    level: 1,
    tool,
    path: `${tool.category} › ${tool.group}`,
  }));

/**
 * Rows of the tree; only the contents of open rows are listed.
 *
 * @param tools - Tools to show, in catalogue order.
 * @param open - Ids of open rows.
 * @param recent - Ids of recently used tools, latest first.
 */
export function treeRows(
  tools: ToolSummary[],
  open: ReadonlySet<string>,
  recent: string[],
): ToolRow[] {
  const rows: ToolRow[] = [];
  const byId = new Map(tools.map((t) => [t.id, t]));
  const used = recent.flatMap((id) => byId.get(id) ?? []);
  if (used.length > 0) {
    const isOpen = open.has(RECENT_ID);
    rows.push({
      kind: "category",
      id: RECENT_ID,
      level: 1,
      name: "Recently used",
      count: used.length,
      open: isOpen,
    });
    if (isOpen) {
      for (const tool of used) {
        rows.push({ kind: "tool", id: `recent:${tool.id}`, level: 2, tool });
      }
    }
  }

  const categories = new Map<string, Map<string, ToolSummary[]>>();
  for (const tool of tools) {
    const groups =
      categories.get(tool.category) ?? new Map<string, ToolSummary[]>();
    categories.set(tool.category, groups);
    groups.set(tool.group, [...(groups.get(tool.group) ?? []), tool]);
  }
  for (const [category, groups] of categories) {
    const id = `category:${category}`;
    const isOpen = open.has(id);
    let count = 0;
    for (const list of groups.values()) {
      count += list.length;
    }
    rows.push({
      kind: "category",
      id,
      level: 1,
      name: category,
      count,
      open: isOpen,
    });
    if (!isOpen) {
      continue;
    }
    for (const [group, list] of groups) {
      const groupId = `group:${category}/${group}`;
      const groupOpen = open.has(groupId);
      rows.push({
        kind: "group",
        id: groupId,
        level: 2,
        name: group,
        count: list.length,
        open: groupOpen,
      });
      if (groupOpen) {
        for (const tool of list) {
          rows.push({ kind: "tool", id: `tool:${tool.id}`, level: 3, tool });
        }
      }
    }
  }
  return rows;
}
