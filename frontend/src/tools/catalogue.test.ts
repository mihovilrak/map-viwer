import { beforeEach, describe, expect, it, vi } from "vitest";

import { toolSummary } from "../test/mocks";
import {
  DEFAULT_TOOL_PREFS,
  foundRows,
  indexTools,
  loadToolPrefs,
  MAX_FOUND,
  MAX_RECENT,
  saveToolPrefs,
  searchTools,
  treeRows,
  withRecent,
} from "./catalogue";

const tools = [
  toolSummary("Dissolve", { description: "Merge a buffer or other shapes" }),
  toolSummary("Multi-ring buffer"),
  toolSummary("Buffer"),
  toolSummary("Slope", { category: "Terrain", group: "Surface" }),
];
const search = (query: string) =>
  searchTools(indexTools(tools), query).map((t) => t.name);

beforeEach(() => localStorage.clear());

describe("searchTools", () => {
  it("puts names before descriptions", () => {
    expect(search("buffer")).toEqual([
      "Buffer",
      "Multi-ring buffer",
      "Dissolve",
    ]);
  });

  it("needs every word, in any order and without punctuation", () => {
    expect(search("BUFFER multi ring")).toEqual(["Multi-ring buffer"]);
    expect(search("terrain")).toEqual(["Slope"]);
    expect(search("buffer slope")).toEqual([]);
  });

  it("limits the rows", () => {
    const many = Array.from({ length: MAX_FOUND + 5 }, (_, i) =>
      toolSummary(`Tool ${i}`),
    );
    expect(foundRows(many)).toHaveLength(MAX_FOUND);
  });
});

describe("treeRows", () => {
  const names = (open: string[], recent: string[] = []) =>
    treeRows(tools, new Set(open), recent).map((r) =>
      r.kind === "tool" ? `- ${r.tool.name}` : `${r.name} ${r.count}`,
    );

  it("lists only what is open", () => {
    expect(names([])).toEqual(["Vector geometry 3", "Terrain 1"]);
    expect(names(["category:Terrain"])).toEqual([
      "Vector geometry 3",
      "Terrain 1",
      "Surface 1",
    ]);
    expect(names(["category:Terrain", "group:Terrain/Surface"])).toEqual([
      "Vector geometry 3",
      "Terrain 1",
      "Surface 1",
      "- Slope",
    ]);
  });

  it("starts with the recently used tools", () => {
    expect(names(["recent"], ["slope", "gone"]).slice(0, 2)).toEqual([
      "Recently used 1",
      "- Slope",
    ]);
  });
});

describe("preferences", () => {
  it("are saved", () => {
    const prefs = { recent: ["buffer"], availableOnly: false, open: ["x"] };
    saveToolPrefs(prefs);
    expect(loadToolPrefs()).toEqual(prefs);
  });

  it("fall back to the defaults", () => {
    expect(loadToolPrefs()).toEqual(DEFAULT_TOOL_PREFS);
    localStorage.setItem("mapviewer:tools:v1", "{broken");
    expect(loadToolPrefs()).toEqual(DEFAULT_TOOL_PREFS);
    localStorage.setItem("mapviewer:tools:v1", '{"recent": 5, "open": [1]}');
    expect(loadToolPrefs()).toEqual({ ...DEFAULT_TOOL_PREFS, open: [] });
    vi.stubGlobal("localStorage", undefined);
    expect(() => saveToolPrefs(DEFAULT_TOOL_PREFS)).not.toThrow();
    vi.unstubAllGlobals();
  });

  it("remember the latest tools once", () => {
    expect(withRecent(["a", "b"], "b")).toEqual(["b", "a"]);
    const full = Array.from({ length: MAX_RECENT }, (_, i) => `t${i}`);
    expect(withRecent(full, "new")).toHaveLength(MAX_RECENT);
  });
});
