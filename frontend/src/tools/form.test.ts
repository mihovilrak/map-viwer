import { describe, expect, it } from "vitest";

import {
  bufferTool,
  pointLayer,
  rasterLayer,
  tableFields,
  tableLayer,
  toolParam,
  toolPort,
  vectorLayer,
} from "../test/mocks";
import type { ToolDescription, ToolParam } from "../toolsApi";
import {
  buildRequest,
  checkParam,
  fieldsFor,
  fileSource,
  fittingLayers,
  formatsFor,
  type FormContext,
  initialForm,
  inPlaceProblem,
  labelOf,
  layerSource,
  outputModes,
  placeError,
  portOfParam,
  pruneForm,
  suggestName,
  type ToolForm,
} from "./form";

const layers = [vectorLayer, pointLayer, rasterLayer, tableLayer];
const ctx: FormContext = {
  layers,
  selections: { v1: new Set([3, 4, -1]) },
  editingId: null,
  fields: { v1: tableFields, p1: tableFields.slice(0, 1) },
};

const formOf = (
  tool: ToolDescription,
  patch: Partial<ToolForm> = {},
): ToolForm => ({ ...initialForm(tool, layers, "v1"), ...patch });

/** A complete form of the buffer tool. */
const buffer = (patch: Partial<ToolForm> = {}): ToolForm => {
  const form = formOf(bufferTool, patch);
  return { ...form, params: { ...form.params, distance: "10" } };
};

const uploaded = (type: "vector" | "raster" = "vector") => ({
  ...fileSource("roads.gpkg"),
  upload: { upload_id: "u1", filename: "roads.gpkg", type },
});

describe("labels and layers", () => {
  it("makes names readable", () => {
    expect(labelOf("target_crs")).toBe("Target CRS");
    expect(labelOf("overlay_field")).toBe("Overlay field");
  });

  it("offers the layers that fit", () => {
    const names = (type: Parameters<typeof toolPort>[1]) =>
      fittingLayers(toolPort("layer", type), layers).map((l) => l.id);
    expect(names("vector")).toEqual(["v1", "p1"]);
    expect(names("raster")).toEqual(["r1"]);
    expect(names("table")).toEqual(["v1", "p1", "t1"]);
    expect(names("any")).toHaveLength(4);
    expect(names("model")).toEqual([]);
  });
});

describe("initialForm", () => {
  it("uses the selected layer, or the only one that fits", () => {
    const first = (tool: ToolDescription, selected: string | null) =>
      initialForm(tool, layers, selected).inputs["layer"];
    expect(first(bufferTool, "p1")).toEqual([layerSource("p1")]);
    expect(first(bufferTool, "r1")).toEqual([]);
    expect(
      first({ ...bufferTool, inputs: [toolPort("layer", "raster")] }, "v1"),
    ).toEqual([layerSource("r1")]);
  });

  it("fills in the defaults", () => {
    expect(formOf(bufferTool)).toMatchObject({
      params: { distance: "", segments: "8", cap: "round", dissolve: false },
      mode: "new",
      format: "gpkg",
    });
  });

  it("knows how results can be delivered", () => {
    expect(outputModes({ ...bufferTool, delivery: ["selection"] })).toEqual([
      "auto",
    ]);
    expect(
      outputModes({ ...bufferTool, delivery: ["report", "export"] }),
    ).toEqual(["auto", "export"]);
  });

  it("drops layers that are gone when opened once more", () => {
    const form = buffer({ inputs: { layer: [layerSource("gone")] } });
    expect(pruneForm(form, layers).inputs).toEqual({ layer: [] });
  });
});

describe("checkParam", () => {
  const check = (
    kind: ToolParam["kind"],
    draft: string | string[],
    extra: Partial<ToolParam> = {},
  ) => checkParam(toolParam("p", kind, { required: true, ...extra }), draft);

  it.each([
    ["number", "1.5", 1.5],
    ["number", "1,5", 1.5],
    ["integer", "12", 12],
    ["crs", "3765", 3765],
    ["crs", "EPSG:4326", 4326],
    ["text", "abc", "abc"],
    ["expression", '"a" > 1', '"a" > 1'],
    ["choice", "round", "round"],
  ] as const)("accepts %s %s", (kind, draft, value) => {
    expect(check(kind, draft)).toEqual({ value });
  });

  it.each([
    ["number", "", "Enter a number."],
    ["number", "abc", "Enter a number."],
    ["integer", "1.5", "Enter a whole number."],
    ["crs", "zagreb", "Enter an EPSG code, such as 3765."],
    ["choice", "", "Choose a value."],
    ["field", "", "Choose a field."],
    ["text", "", "Enter a value."],
  ] as const)("refuses %s '%s'", (kind, draft, error) => {
    expect(check(kind, draft)).toEqual({ error });
  });

  it("checks limits", () => {
    const limits = { minimum: 1, maximum: 5 };
    expect(check("number", "0", limits)).toEqual({
      error: "Must be at least 1.",
    });
    expect(check("number", "6", limits)).toEqual({
      error: "Must be at most 5.",
    });
  });

  it("checks extents", () => {
    expect(check("extent", ["1", "2", "3", "4"])).toEqual({
      value: [1, 2, 3, 4],
    });
    expect(check("extent", ["", "", "", ""])).toEqual({
      error: "Enter an extent.",
    });
    expect(check("extent", ["1", "", "3", "4"])).toEqual({
      error: "Enter four numbers.",
    });
    expect(check("extent", ["3", "2", "1", "4"])).toHaveProperty("error");
  });

  it("leaves empty optional settings to the server", () => {
    const optional = { required: false };
    expect(check("number", "", optional)).toBe("default");
    expect(check("extent", ["", "", "", ""], optional)).toBe("default");
    expect(check("text", "", { ...optional, default: "" })).toEqual({
      value: "",
    });
    expect(check("number", "", { ...optional, default: 5 })).toHaveProperty(
      "error",
    );
  });
});

describe("fields", () => {
  const tool: ToolDescription = {
    ...bufferTool,
    inputs: [toolPort("layer", "vector"), toolPort("overlay", "vector")],
    params: [toolParam("overlay_field", "field"), toolParam("field", "field")],
  };

  it("belong to the input in the name, or the first one", () => {
    expect(portOfParam(tool, tool.params[0]!)?.name).toBe("overlay");
    expect(portOfParam(tool, tool.params[1]!)?.name).toBe("layer");
  });

  it("are loaded, missing or free", () => {
    const fields = (inputs: ToolForm["inputs"], fieldCtx = ctx) => {
      const { state, fields: list } = fieldsFor(
        tool,
        formOf(tool, { inputs }),
        tool.params[1]!,
        fieldCtx,
      );
      return [state, ...list.map((f) => f.name)];
    };
    expect(fields({ layer: [layerSource("v1")] })).toEqual([
      "list",
      "name",
      "population",
    ]);
    // Only what all layers of a batch have.
    expect(fields({ layer: [layerSource("v1"), layerSource("p1")] })).toEqual([
      "list",
      "name",
    ]);
    expect(fields({ layer: [] })).toEqual(["empty"]);
    expect(fields({ layer: [uploaded()] })).toEqual(["free"]);
    expect(
      fields({ layer: [layerSource("v1")] }, { ...ctx, fields: {} }),
    ).toEqual(["loading"]);
    expect(
      fields({ layer: [layerSource("v1")] }, { ...ctx, fields: { v1: null } }),
    ).toEqual(["free"]);
  });
});

describe("buildRequest", () => {
  it("builds a run", () => {
    expect(buildRequest(bufferTool, buffer(), ctx)).toEqual({
      request: {
        kind: "run",
        body: {
          inputs: { layer: { layer: "v1" } },
          params: { distance: 10, segments: 8, cap: "round", dissolve: false },
          output: { mode: "new", name: "Buffer of roads" },
        },
      },
    });
  });

  it("sends the stored selected features only", () => {
    const selected = { ...layerSource("v1"), selectedOnly: true };
    const form = buffer({ inputs: { layer: [selected] } });
    expect(buildRequest(bufferTool, form, ctx)).toMatchObject({
      request: { body: { inputs: { layer: { layer: "v1", fids: [3, 4] } } } },
    });
    expect(buildRequest(bufferTool, form, { ...ctx, selections: {} })).toEqual({
      errors: { "input:layer": "No features are selected any more." },
    });
  });

  it("builds a batch with one item for each source", () => {
    const form = buffer({
      batch: true,
      inputs: { layer: [layerSource("v1"), uploaded()] },
    });
    expect(buildRequest(bufferTool, form, ctx)).toMatchObject({
      request: {
        kind: "batch",
        body: {
          items: [
            { inputs: { layer: { layer: "v1" } } },
            { inputs: { layer: { upload: "u1" } } },
          ],
          output: { mode: "new", name: "Buffer" },
        },
      },
    });
    expect(
      buildRequest(bufferTool, { ...form, inputs: { layer: [] } }, ctx),
    ).toHaveProperty("errors");
  });

  it("sends lists in order, and leaves out empty optional inputs", () => {
    const tool: ToolDescription = {
      ...bufferTool,
      inputs: [
        toolPort("layers", "vector", { many: true }),
        toolPort("mask", "vector", { optional: true }),
      ],
      params: [],
      delivery: ["export"],
    };
    const form = formOf(tool, {
      inputs: { layers: [layerSource("p1"), layerSource("v1")], mask: [] },
    });
    expect(buildRequest(tool, form, ctx)).toEqual({
      request: {
        kind: "run",
        body: {
          inputs: { layers: [{ layer: "p1" }, { layer: "v1" }] },
          params: {},
          output: { mode: "export", format: "gpkg" },
        },
      },
    });
  });

  it("offers the formats that fit the result", () => {
    const tool: ToolDescription = {
      ...bufferTool,
      inputs: [toolPort("rows", "table")],
      outputs: [toolPort("result", "table", { follows: "rows" })],
      params: [],
      formats: [
        { id: "gpkg", name: "GeoPackage", types: ["vector"] },
        { id: "csv", name: "CSV", types: ["vector", "table"] },
        { id: "xlsx", name: "Excel", types: ["table"] },
      ],
    };
    const form = (id: string) =>
      formOf(tool, { inputs: { rows: [layerSource(id)] }, mode: "export" });
    const ids = (id: string) =>
      formatsFor(tool, form(id), layers).map((f) => f.id);
    expect(ids("v1")).toEqual(["gpkg", "csv"]);
    expect(ids("t1")).toEqual(["csv", "xlsx"]);
    // The first format of the tool does not fit a table.
    expect(buildRequest(tool, form("t1"), ctx)).toMatchObject({
      request: { body: { output: { mode: "export", format: "csv" } } },
    });
    // Results that are files already.
    expect(
      buildRequest({ ...tool, formats: [] }, form("t1"), ctx),
    ).toMatchObject({ request: { body: { output: { mode: "export" } } } });
  });

  it("names every problem", () => {
    const form = formOf(bufferTool, {
      inputs: { layer: [] },
      name: "<name>",
    });
    expect(buildRequest(bufferTool, form, ctx)).toEqual({
      errors: {
        "input:layer": "Choose a layer or a file.",
        "param:distance": "Enter a number.",
        name: expect.stringContaining("Use up to 100"),
      },
    });
    const waiting = buffer({ inputs: { layer: [fileSource("a.gpkg")] } });
    expect(buildRequest(bufferTool, waiting, ctx)).toEqual({
      errors: { "input:layer": "Wait until the file has been uploaded." },
    });
  });

  it("does not replace what cannot be replaced", () => {
    const problem = (
      source: ToolForm["inputs"][string][number],
      editingId: string | null = null,
    ) =>
      inPlaceProblem(bufferTool, buffer({ inputs: { layer: [source] } }), {
        ...ctx,
        editingId,
      });
    expect(problem(layerSource("v1"))).toBeNull();
    expect(problem(uploaded())).toMatch(/uploaded file/);
    expect(problem({ ...layerSource("v1"), selectedOnly: true })).toMatch(
      /selected features/,
    );
    expect(problem(layerSource("v1"), "v1")).toMatch(/being edited/);
    expect(
      buildRequest(
        bufferTool,
        buffer({ mode: "in_place", inputs: { layer: [uploaded()] } }),
        ctx,
      ),
    ).toEqual({ errors: { output: "Not possible for an uploaded file." } });
  });
});

describe("texts", () => {
  it("suggests names that the server accepts", () => {
    const named = (name: string) =>
      suggestName(bufferTool, buffer(), [{ ...vectorLayer, name }]);
    expect(named("općine 2024")).toBe("Buffer of općine 2024");
    expect(named("a/b: c")).toBe("Buffer of a b c");
    expect(named("x".repeat(200))).toHaveLength(100);
    expect(
      suggestName(bufferTool, buffer({ inputs: { layer: [uploaded()] } }), []),
    ).toBe("Buffer of roads");
  });

  it("puts messages of the server where they belong", () => {
    expect(placeError(bufferTool, "distance: must be at least 1")).toEqual({
      "param:distance": "Must be at least 1",
    });
    expect(placeError(bufferTool, "Item 2: segments: too many")).toEqual({
      "param:segments": "Too many",
    });
    expect(placeError(bufferTool, "layer: an input is needed")).toEqual({
      "input:layer": "An input is needed",
    });
    expect(placeError(bufferTool, "database: down")).toEqual({
      form: "database: down",
    });
  });
});
