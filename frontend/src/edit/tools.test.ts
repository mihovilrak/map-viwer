import { describe, expect, it } from "vitest";

import {
  EDIT_TOOLS,
  isEditTool,
  isGrabTool,
  isSketchTool,
  layerFamily,
  toolFits,
  toolHint,
} from "./tools";

describe("edit tools", () => {
  it("tells edit tools from map tools", () => {
    expect(isEditTool("split")).toBe(true);
    expect(isEditTool("pan")).toBe(false);
    expect(isSketchTool("add")).toBe(true);
    expect(isSketchTool("move")).toBe(false);
    expect(isGrabTool("vertex")).toBe(true);
    expect(isGrabTool("split")).toBe(false);
  });

  it.each([
    ["MultiPolygon", "polygon"],
    ["MultiLineStringZ", "line"],
    ["Point", "point"],
    ["Geometry", null],
    [null, null],
  ])("finds the family of %s", (type, family) => {
    expect(layerFamily(type)).toBe(family);
  });

  it("offers each tool only where it makes sense", () => {
    expect(toolFits("addRing", "line")).toBe(false);
    expect(toolFits("split", "line")).toBe(true);
    expect(toolFits("split", "point")).toBe(false);
    expect(toolFits("move", "point")).toBe(true);
    expect(toolFits("add", null)).toBe(false);
    expect(toolFits("vertex", null)).toBe(true);
  });

  it("explains every tool", () => {
    for (const tool of EDIT_TOOLS) {
      expect(toolHint(tool, "polygon")).not.toBe("");
    }
    expect(toolHint("add", "point")).not.toContain("Double-click");
    expect(toolHint("addPart", "point")).not.toContain("Double-click");
  });
});
