/**
 * What the user fills in for a tool: defaults, checks, and the request that
 * is sent. Independent of the dialog that shows it.
 *
 * @module
 */

import type { LayerField, LayerMetadata } from "../api";
import { parseNumber } from "../edit/construction";
import type {
  BatchRequest,
  RunItem,
  RunOutput,
  RunRequest,
  RunSource,
  ToolDataType,
  ToolDescription,
  ToolFormat,
  ToolParam,
  ToolPort,
  ToolUpload,
} from "../toolsApi";

/** A layer chosen for an input. */
export type LayerSource = {
  kind: "layer";
  layerId: string;
  /** Use only the features that are selected on the map. */
  selectedOnly: boolean;
};

/** A file chosen for an input; `upload` is set once the server has it. */
export type FileSource = {
  kind: "file";
  key: number;
  filename: string;
  /** Percent sent. */
  progress: number;
  upload: ToolUpload | null;
  error: string | null;
};

/** Something chosen for an input. */
export type SourceDraft = LayerSource | FileSource;

/** A setting as typed; extents are four texts. */
export type ParamDraft = string | boolean | string[];

/** Where the result goes; `auto` shows it in the dialog or on the map. */
export type OutputMode = RunOutput["mode"];

/** Everything the user entered for a tool. */
export type ToolForm = {
  /** Sources by input name; at most one, unless several are allowed. */
  inputs: Record<string, SourceDraft[]>;
  params: Record<string, ParamDraft>;
  mode: OutputMode;
  /** Name of the result; `null` follows the input. */
  name: string | null;
  /** Id of the export format; see {@link formatsFor}. */
  format: string;
  /** Run once for each source of the first input. */
  batch: boolean;
};

/** Fields of a layer; `null` if they could not be loaded. */
export type FieldsByLayer = Record<string, LayerField[] | null | undefined>;

/** What a form is checked against. */
export type FormContext = {
  layers: LayerMetadata[];
  /** Selected features by layer id. */
  selections: Record<string, ReadonlySet<number>>;
  /** The layer whose geometry is being edited. */
  editingId: string | null;
  fields: FieldsByLayer;
};

/**
 * Problems by place: `input:<name>`, `param:<name>`, `output`, `name` or
 * `form` for the rest.
 */
export type FormErrors = Record<string, string>;

/** A checked form, ready to be sent. */
export type ToolRequest =
  { kind: "run"; body: RunRequest } | { kind: "batch"; body: BatchRequest };

const WORDS: Record<string, string> = {
  crs: "CRS",
  srid: "SRID",
  dem: "DEM",
  id: "ID",
  x: "X",
  y: "Y",
  z: "Z",
};

/** Name of an input or setting for the user: `target_crs` is "Target CRS". */
export function labelOf(name: string): string {
  const text = name
    .split("_")
    .filter(Boolean)
    .map((word) => WORDS[word] ?? word)
    .join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Kind of data in a layer. */
export const layerType = (
  layer: LayerMetadata,
): "vector" | "raster" | "table" =>
  layer.provider === "cog"
    ? "raster"
    : layer.provider === "table"
      ? "table"
      : "vector";

/** Inputs that only take files. */
const FILE_TYPES: ToolDataType[] = ["point_cloud", "file", "model"];

/** Whether an input takes files only, never layers. */
export const onlyFiles = (port: ToolPort): boolean =>
  FILE_TYPES.includes(port.type);

/** Whether data can be used for an input. A vector layer is also a table. */
export function fitsPort(
  port: ToolPort,
  type: ToolUpload["type"] | ReturnType<typeof layerType>,
): boolean {
  return (
    port.type === "any" ||
    port.type === type ||
    (port.type === "table" && type === "vector") ||
    onlyFiles(port)
  );
}

/** Layers that can be used for an input. */
export const fittingLayers = (
  port: ToolPort,
  layers: LayerMetadata[],
): LayerMetadata[] =>
  onlyFiles(port) ? [] : layers.filter((l) => fitsPort(port, layerType(l)));

/** Choose a layer for an input. */
export const layerSource = (layerId: string): LayerSource => ({
  kind: "layer",
  layerId,
  selectedOnly: false,
});

let lastKey = 0;

/** Choose a file for an input; it still has to be sent. */
export const fileSource = (filename: string): FileSource => ({
  kind: "file",
  key: ++lastKey,
  filename,
  progress: 0,
  upload: null,
  error: null,
});

/** The selected features of a layer that are stored; new ones are negative. */
export const selectedFids = (ctx: FormContext, layerId: string): number[] =>
  [...(ctx.selections[layerId] ?? [])].filter((fid) => fid > 0);

/** Ways to deliver the result, in the order of the tool. */
export function outputModes(tool: ToolDescription): OutputMode[] {
  const modes = tool.delivery.map((d) =>
    d === "report" || d === "selection" ? "auto" : d,
  );
  return modes.length > 0 ? [...new Set(modes)] : ["auto"];
}

/**
 * Export formats that fit the first output. It can follow an input: a tool
 * for tables then returns a vector layer if it was given one.
 */
export function formatsFor(
  tool: ToolDescription,
  form: ToolForm,
  layers: LayerMetadata[],
): ToolFormat[] {
  const output = tool.outputs[0];
  if (!output?.follows) {
    return tool.formats;
  }
  const sources = form.inputs[output.follows] ?? [];
  const isVector = (source: SourceDraft): boolean => {
    if (source.kind === "file") {
      return source.upload?.type === "vector";
    }
    const layer = layers.find((l) => l.id === source.layerId);
    return !!layer && layerType(layer) === "vector";
  };
  const type =
    sources.length > 0 && sources.every(isVector) ? "vector" : output.type;
  return tool.formats.filter((f) => f.types.includes(type));
}

/** The chosen export format, or the first one if it does not fit any more. */
export function formatOf(
  tool: ToolDescription,
  form: ToolForm,
  layers: LayerMetadata[],
): ToolFormat | undefined {
  const formats = formatsFor(tool, form, layers);
  return formats.find((f) => f.id === form.format) ?? formats[0];
}

/** Whether the tool can run once for each of several inputs. */
export const canBatch = (tool: ToolDescription): boolean =>
  !!tool.inputs[0] && !tool.inputs[0].many;

/** Whether an input takes a list of sources now. */
export const takesList = (
  tool: ToolDescription,
  form: ToolForm,
  port: ToolPort,
): boolean => port.many || (form.batch && port === tool.inputs[0]);

function draftOf(param: ToolParam): ParamDraft {
  const value = param.default;
  switch (param.kind) {
    case "boolean":
      return value === true;
    case "extent":
      return Array.isArray(value) && value.length === 4
        ? value.map(String)
        : ["", "", "", ""];
    default:
      return value === null || value === undefined ? "" : String(value);
  }
}

/**
 * The form a dialog opens with. The first input gets the layer selected in
 * the tree, or the only one that fits.
 */
export function initialForm(
  tool: ToolDescription,
  layers: LayerMetadata[],
  selectedId: string | null,
): ToolForm {
  const inputs: ToolForm["inputs"] = {};
  tool.inputs.forEach((port, index) => {
    inputs[port.name] = [];
    if (index === 0) {
      const fitting = fittingLayers(port, layers);
      const layer =
        fitting.find((l) => l.id === selectedId) ??
        (fitting.length === 1 ? fitting[0] : undefined);
      if (layer) {
        inputs[port.name] = [layerSource(layer.id)];
      }
    }
  });
  return {
    inputs,
    params: Object.fromEntries(tool.params.map((p) => [p.name, draftOf(p)])),
    mode: outputModes(tool)[0] ?? "auto",
    name: null,
    format: tool.formats[0]?.id ?? "",
    batch: false,
  };
}

/** A form without the layers that are gone, to open it once more. */
export const pruneForm = (
  form: ToolForm,
  layers: LayerMetadata[],
): ToolForm => ({
  ...form,
  inputs: Object.fromEntries(
    Object.entries(form.inputs).map(([name, sources]) => [
      name,
      sources.filter((s) =>
        s.kind === "layer"
          ? layers.some((l) => l.id === s.layerId)
          : s.upload !== null,
      ),
    ]),
  ),
});

/** Name of a source for the user. */
export const sourceName = (
  source: SourceDraft,
  layers: LayerMetadata[],
): string =>
  source.kind === "file"
    ? source.filename
    : (layers.find((l) => l.id === source.layerId)?.name ?? "Removed layer");

/** Same rule as the backend's `validate_layer_name`. */
const NAME_PATTERN = /^[\p{L}\p{N}_][\p{L}\p{N}_ .\-()]{0,99}$/u;

/** Suggested name of the result: "Buffer of roads". */
export function suggestName(
  tool: ToolDescription,
  form: ToolForm,
  layers: LayerMetadata[],
): string {
  const first = tool.inputs[0] && form.inputs[tool.inputs[0].name]?.[0];
  const name =
    first && !form.batch
      ? `${tool.name} of ${sourceName(first, layers).replace(/\.\w+$/, "")}`
      : tool.name;
  return name
    .replace(/[^\p{L}\p{N}_ .\-()]+/gu, " ")
    .replace(/ +/g, " ")
    .trim()
    .slice(0, 100)
    .trim();
}

/**
 * The input whose fields a setting is about: the one it is named after, such
 * as `overlay_field`, or else the first input with fields.
 */
export function portOfParam(
  tool: ToolDescription,
  param: ToolParam,
): ToolPort | undefined {
  const ports = tool.inputs.filter((p) =>
    ["vector", "table", "any"].includes(p.type),
  );
  const named = ports.filter((p) =>
    [p.name, p.name.replace(/s$/, "")].some(
      (name) =>
        param.name.startsWith(`${name}_`) || param.name.endsWith(`_${name}`),
    ),
  );
  // The longest name fits best: "lines_2_field" is not about "lines".
  named.sort((a, b) => b.name.length - a.name.length);
  return named[0] ?? ports[0];
}

/** Fields to choose from, or why there are none. */
export type FieldChoice = {
  /**
   * `free`: the names are not known, so any can be typed. `empty`: no input
   * is chosen yet.
   */
  state: "list" | "free" | "loading" | "empty";
  fields: LayerField[];
  /** Whether features have geometries, for expressions. */
  geometry: boolean;
};

/** Fields that a setting can use: those that all its layers have. */
export function fieldsFor(
  tool: ToolDescription,
  form: ToolForm,
  param: ToolParam,
  ctx: FormContext,
): FieldChoice {
  const port = portOfParam(tool, param);
  const sources = port ? (form.inputs[port.name] ?? []) : [];
  const ids = sources.flatMap((s) => (s.kind === "layer" ? [s.layerId] : []));
  const layers = ids.flatMap((id) => ctx.layers.find((l) => l.id === id) ?? []);
  const geometry =
    port?.type === "vector" ||
    (layers.length > 0 && layers.every((l) => layerType(l) === "vector"));
  const result = (state: FieldChoice["state"], fields: LayerField[] = []) => ({
    state,
    fields,
    geometry,
  });
  if (!port) {
    return result("free");
  }
  if (sources.length === 0) {
    return result("empty");
  }
  if (layers.length === 0) {
    return result("free");
  }
  const lists: LayerField[][] = [];
  for (const { id } of layers) {
    const list = ctx.fields[id];
    if (list === undefined) {
      return result("loading");
    }
    if (list === null) {
      return result("free");
    }
    lists.push(list);
  }
  const [first = [], ...others] = lists;
  return result(
    "list",
    first.filter((f) =>
      others.every((list) => list.some((o) => o.name === f.name)),
    ),
  );
}

/** Why the result cannot replace the first input; `null` if it can. */
export function inPlaceProblem(
  tool: ToolDescription,
  form: ToolForm,
  ctx: FormContext,
): string | null {
  const port = tool.inputs[0];
  const sources = port ? (form.inputs[port.name] ?? []) : [];
  if (sources.length === 0) {
    return "Choose a layer first.";
  }
  for (const source of sources) {
    if (source.kind === "file") {
      return "Not possible for an uploaded file.";
    }
    if (source.selectedOnly) {
      return "Not possible for selected features only.";
    }
    if (source.layerId === ctx.editingId) {
      return `"${sourceName(source, ctx.layers)}" is being edited. Stop editing first.`;
    }
  }
  return null;
}

type Checked = { value: unknown } | { error: string } | "default";

function checkNumber(param: ToolParam, text: string): Checked {
  const value = parseNumber(text);
  if (value === null || (param.kind === "integer" && value % 1 !== 0)) {
    return {
      error:
        param.kind === "integer" ? "Enter a whole number." : "Enter a number.",
    };
  }
  if (param.minimum !== null && value < param.minimum) {
    return { error: `Must be at least ${param.minimum}.` };
  }
  if (param.maximum !== null && value > param.maximum) {
    return { error: `Must be at most ${param.maximum}.` };
  }
  return { value };
}

function checkCrs(text: string): Checked {
  const code = /^(?:epsg:)?(\d{4,6})$/i.exec(text)?.[1];
  if (code) {
    return { value: Number(code) };
  }
  // A definition in WKT.
  return text.includes("[")
    ? { value: text }
    : { error: "Enter an EPSG code, such as 3765." };
}

function checkExtent(param: ToolParam, texts: string[]): Checked {
  if (texts.every((t) => !t.trim())) {
    return param.required ? { error: "Enter an extent." } : "default";
  }
  const [minX, minY, maxX, maxY] = texts.map(parseNumber);
  if (
    typeof minX !== "number" ||
    typeof minY !== "number" ||
    typeof maxX !== "number" ||
    typeof maxY !== "number"
  ) {
    return { error: "Enter four numbers." };
  }
  if (minX >= maxX || minY >= maxY) {
    return { error: "West must be less than east, and south than north." };
  }
  return { value: [minX, minY, maxX, maxY] };
}

const MISSING: Partial<Record<ToolParam["kind"], string>> = {
  choice: "Choose a value.",
  field: "Choose a field.",
  expression: "Enter an expression.",
  crs: "Enter an EPSG code.",
  number: "Enter a number.",
  integer: "Enter a whole number.",
};

/**
 * Check one setting.
 *
 * @returns Its value, a problem, or `"default"` to leave it to the server.
 */
export function checkParam(
  param: ToolParam,
  draft: ParamDraft | undefined,
  choice?: FieldChoice,
): Checked {
  if (typeof draft === "boolean") {
    return { value: draft };
  }
  if (Array.isArray(draft)) {
    return checkExtent(param, draft);
  }
  const text = draft ?? "";
  if (!text.trim()) {
    if (!param.required && param.default === null) {
      return "default";
    }
    // Only texts can be empty on purpose, unless empty is the default.
    return !param.required && (param.kind === "text" || param.default === "")
      ? { value: text }
      : { error: MISSING[param.kind] ?? "Enter a value." };
  }
  switch (param.kind) {
    case "number":
    case "integer":
      return checkNumber(param, text);
    case "crs":
      return checkCrs(text.trim());
    case "field":
      return choice?.state === "list" &&
        !choice.fields.some((f) => f.name === text)
        ? { error: "Choose a field." }
        : { value: text };
    default:
      return { value: text };
  }
}

function checkSources(
  port: ToolPort,
  sources: SourceDraft[],
  ctx: FormContext,
): { value: RunSource[] } | { error: string } {
  const value: RunSource[] = [];
  for (const source of sources) {
    if (source.kind === "file") {
      if (!source.upload) {
        return {
          error: source.error ?? "Wait until the file has been uploaded.",
        };
      }
      value.push({ upload: source.upload.upload_id });
      continue;
    }
    if (!ctx.layers.some((l) => l.id === source.layerId)) {
      return { error: "This layer does not exist any more." };
    }
    const fids = source.selectedOnly ? selectedFids(ctx, source.layerId) : null;
    if (fids?.length === 0) {
      return { error: "No features are selected any more." };
    }
    value.push(
      fids ? { layer: source.layerId, fids } : { layer: source.layerId },
    );
  }
  if (value.length === 0 && !port.optional) {
    return {
      error: onlyFiles(port) ? "Choose a file." : "Choose a layer or a file.",
    };
  }
  return { value };
}

/**
 * Check the form and build the request.
 *
 * @returns The request, or the problems by place.
 */
export function buildRequest(
  tool: ToolDescription,
  form: ToolForm,
  ctx: FormContext,
): { request: ToolRequest } | { errors: FormErrors } {
  const errors: FormErrors = {};
  const inputs: RunItem["inputs"] = {};
  let firstSources: RunSource[] = [];
  tool.inputs.forEach((port, index) => {
    const checked = checkSources(port, form.inputs[port.name] ?? [], ctx);
    if ("error" in checked) {
      errors[`input:${port.name}`] = checked.error;
      return;
    }
    const [first] = checked.value;
    if (index === 0 && form.batch) {
      if (!first) {
        errors[`input:${port.name}`] = "Add at least one layer or file.";
      }
      firstSources = checked.value;
    } else if (first) {
      inputs[port.name] = port.many ? checked.value : first;
    }
  });

  const params: RunItem["params"] = {};
  for (const param of tool.params) {
    const checked = checkParam(
      param,
      form.params[param.name],
      param.kind === "field" ? fieldsFor(tool, form, param, ctx) : undefined,
    );
    if (checked === "default") {
      continue;
    }
    if ("error" in checked) {
      errors[`param:${param.name}`] = checked.error;
    } else {
      params[param.name] = checked.value;
    }
  }

  let output: RunOutput;
  switch (form.mode) {
    case "new": {
      const name = (form.name ?? suggestName(tool, form, ctx.layers)).trim();
      if (name && !NAME_PATTERN.test(name)) {
        errors["name"] =
          "Use up to 100 letters, digits, spaces, '_', '-', '.', '(' or ')'.";
      }
      output = name ? { mode: "new", name } : { mode: "new" };
      break;
    }
    case "in_place": {
      const problem = inPlaceProblem(tool, form, ctx);
      if (problem) {
        errors["output"] = problem;
      }
      output = { mode: "in_place" };
      break;
    }
    case "export": {
      const format = formatOf(tool, form, ctx.layers);
      output = format
        ? { mode: "export", format: format.id }
        : { mode: "export" };
      break;
    }
    case "auto":
      output = { mode: "auto" };
      break;
  }

  if (Object.keys(errors).length > 0) {
    return { errors };
  }
  const firstName = tool.inputs[0]?.name;
  return {
    request:
      form.batch && firstName
        ? {
            kind: "batch",
            body: {
              items: firstSources.map((source) => ({
                inputs: { ...inputs, [firstName]: source },
                params,
              })),
              output,
            },
          }
        : { kind: "run", body: { inputs, params, output } },
  };
}

/**
 * Put a message of the server next to the control it is about. The server
 * writes them as `distance: must be at least 1`, in batches after `Item 2: `.
 */
export function placeError(tool: ToolDescription, message: string): FormErrors {
  const [, name = "", text = ""] =
    /^(?:Item \d+: )?(\w+): (.+)$/s.exec(message) ?? [];
  const capital = text.charAt(0).toUpperCase() + text.slice(1);
  if (tool.params.some((p) => p.name === name)) {
    return { [`param:${name}`]: capital };
  }
  if (tool.inputs.some((p) => p.name === name)) {
    return { [`input:${name}`]: capital };
  }
  return { form: message };
}
