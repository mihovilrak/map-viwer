/**
 * Help section of a tool, made from its description.
 *
 * @module
 */

import { labelOf } from "../tools/form";
import type { ToolDescription, ToolPort } from "../toolsApi";

const TYPES: Record<ToolPort["type"], [one: string, many: string]> = {
  vector: ["vector layer", "vector layers"],
  raster: ["raster layer", "raster layers"],
  table: ["table or vector layer", "tables or vector layers"],
  point_cloud: ["point cloud", "point clouds"],
  file: ["file", "files"],
  url: ["web address", "web addresses"],
  model: ["trained model", "trained models"],
  selection: ["selection on the map", "selections on the map"],
  report: ["report", "reports"],
  any: ["any data", "any data"],
};

const ENGINES: Record<string, string> = {
  postgis: "PostGIS",
  sfcgal: "SFCGAL",
  postgresql: "PostgreSQL",
  gdal: "GDAL",
  ogr: "GDAL/OGR",
  laspy: "laspy",
  opencv: "OpenCV",
  numpy: "NumPy",
  scipy: "SciPy",
  numexpr: "numexpr",
  rasterio: "Rasterio",
  sklearn: "scikit-learn",
  onnxruntime: "ONNX Runtime",
  pyproj: "pyproj",
  pillow: "Pillow",
  python: "Python",
};

/** A paragraph or a list of the help text. */
export type HelpBlock =
  { kind: "text"; text: string } | { kind: "list"; items: string[] };

/**
 * Split a help text: blank lines separate paragraphs, `- ` or `* ` starts a
 * list item, and an indented line continues it.
 */
export function helpBlocks(help: string): HelpBlock[] {
  const blocks: HelpBlock[] = [];
  let blank = true;
  for (const line of help.split("\n")) {
    const text = line.trim();
    const item = /^[-*] +(.*)/.exec(text)?.[1];
    const last = blocks.at(-1);
    if (!text) {
      blank = true;
      continue;
    }
    if (item !== undefined) {
      if (last?.kind === "list") {
        last.items.push(item);
      } else {
        blocks.push({ kind: "list", items: [item] });
      }
    } else if (last?.kind === "list" && /^\s/.test(line)) {
      last.items.push(`${last.items.pop() ?? ""} ${text}`.trim());
    } else if (last?.kind === "text" && !blank) {
      last.text += ` ${text}`;
    } else {
      blocks.push({ kind: "text", text });
    }
    blank = false;
  }
  return blocks;
}

/** Text with ``code`` marked. */
function Rich({ text }: { text: string }) {
  return (
    <>
      {text
        .split(/``(.+?)``/)
        .map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part))}
    </>
  );
}

const portText = ({ type, many, optional, help }: ToolPort): string =>
  [
    TYPES[type][many ? 1 : 0],
    many && "(several)",
    optional && "(optional)",
    help && `– ${help}`,
  ]
    .filter(Boolean)
    .join(" ");

/** What a tool does, what goes in and out, and what does the work. */
export function ToolHelp({ tool }: { tool: ToolDescription }) {
  const { inputs, outputs, params, functions } = tool;
  const list = (title: string, rows: [name: string, text: string][]) =>
    rows.length > 0 && (
      <>
        <h3>{title}</h3>
        <dl class="info-grid">
          {rows.map(([name, text]) => (
            <div key={name} class="info-row">
              <dt>{name}</dt>
              <dd>
                <Rich text={text} />
              </dd>
            </div>
          ))}
        </dl>
      </>
    );
  return (
    <div class="tool-help">
      {helpBlocks(tool.help || tool.description).map((block, i) =>
        block.kind === "text" ? (
          <p key={i}>
            <Rich text={block.text} />
          </p>
        ) : (
          <ul key={i}>
            {block.items.map((item, j) => (
              <li key={j}>
                <Rich text={item} />
              </li>
            ))}
          </ul>
        ),
      )}
      {list(
        "Inputs",
        inputs.map((p) => [labelOf(p.name), portText(p)]),
      )}
      {list(
        "Settings",
        params.map((p) => [
          labelOf(p.name),
          p.help ||
            (p.choices.length > 0 ? p.choices.map(labelOf).join(", ") : "–"),
        ]),
      )}
      {list(
        "Results",
        outputs.map((p) => [labelOf(p.name), portText(p)]),
      )}
      <p class="hint">
        {tool.category} › {tool.group}. Uses{" "}
        {ENGINES[tool.engine] ?? tool.engine}
        {functions.length > 0 && `: ${functions.join(", ")}`}.
      </p>
    </div>
  );
}
