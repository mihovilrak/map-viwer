/** The editing tools, and what each of them asks the user to do. */
import type { Family } from "./geometryOps";

/** Tools that change geometries on the map. */
export const EDIT_TOOLS = [
  "select",
  "add",
  "vertex",
  "move",
  "copy",
  "rotate",
  "scale",
  "split",
  "reshape",
  "addRing",
  "fillRing",
  "deleteRing",
  "addPart",
  "deletePart",
  "offset",
  "simplify",
] as const;

/** One of {@link EDIT_TOOLS}. */
export type EditTool = (typeof EDIT_TOOLS)[number];

/** Tools that draw a line or shape point by point. */
export type SketchTool = "add" | "split" | "reshape" | "addRing" | "addPart";

/** Tools that take hold of something and put it down elsewhere. */
export type GrabTool = "vertex" | "move" | "copy" | "rotate" | "scale";

/** Whether a tool name is an editing tool. */
export const isEditTool = (tool: string): tool is EditTool =>
  (EDIT_TOOLS as readonly string[]).includes(tool);

/** Whether a tool draws point by point. */
export const isSketchTool = (tool: EditTool): tool is SketchTool =>
  ["add", "split", "reshape", "addRing", "addPart"].includes(tool);

/** Whether a tool moves something. */
export const isGrabTool = (tool: EditTool): tool is GrabTool =>
  ["vertex", "move", "copy", "rotate", "scale"].includes(tool);

const FAMILIES: Partial<Record<EditTool, Family[]>> = {
  split: ["line", "polygon"],
  reshape: ["line", "polygon"],
  addRing: ["polygon"],
  fillRing: ["polygon"],
  deleteRing: ["polygon"],
  offset: ["line", "polygon"],
  simplify: ["line", "polygon"],
};

/** Whether a tool makes sense for a kind of geometry. */
export const toolFits = (tool: EditTool, family: Family | null): boolean =>
  family === null ? tool !== "add" : (FAMILIES[tool]?.includes(family) ?? true);

/** Kind of geometry in a layer. `null` for layers of mixed kinds. */
export function layerFamily(type: string | null): Family | null {
  const name = (type ?? "").toLowerCase();
  if (name.includes("point")) return "point";
  if (name.includes("line")) return "line";
  return name.includes("polygon") ? "polygon" : null;
}

const FINISH = "Double-click, right-click or Enter finishes.";

/** One-line instructions for a tool. */
export function toolHint(tool: EditTool, family: Family | null): string {
  switch (tool) {
    case "select":
      return "Click a feature to select it. Shift adds, Shift+drag draws a box.";
    case "add":
      return family === "point"
        ? "Click to place a point."
        : `Click to add points. ${FINISH}`;
    case "vertex":
      return "Drag a vertex, or a line to add one. Delete removes the vertex under the pointer.";
    case "move":
      return "Drag a feature, or click it and click its new place.";
    case "copy":
      return "Drag a feature, or click it and click where the copy goes.";
    case "rotate":
      return "Drag a selected feature around its centre, or type an angle.";
    case "scale":
      return "Drag a selected feature from its centre, or type a factor.";
    case "split":
      return `Draw a line across the features to cut. ${FINISH}`;
    case "reshape":
      return `Draw the new edge, starting and ending on the old one. ${FINISH}`;
    case "addRing":
      return `Draw a hole inside a polygon. ${FINISH}`;
    case "fillRing":
      return "Click a hole to fill it with a new feature.";
    case "deleteRing":
      return "Click a hole to remove it.";
    case "addPart":
      return family === "point"
        ? "Select one feature, then click to add a point to it."
        : `Select one feature, then draw its new part. ${FINISH}`;
    case "deletePart":
      return "Click the part to remove.";
    case "offset":
      return "Select features, then type a distance.";
    case "simplify":
      return "Select features, then type a tolerance.";
  }
}
