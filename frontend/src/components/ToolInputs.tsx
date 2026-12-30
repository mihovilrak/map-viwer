/**
 * Choice of the data for one input of a tool: a layer, or a file from the
 * computer. Inputs that take several, and batches, show a list.
 *
 * @module
 */

import { useId, useRef, useState } from "preact/hooks";

import type { LayerMetadata } from "../api";
import {
  fittingLayers,
  type FormContext,
  labelOf,
  layerSource,
  onlyFiles,
  selectedFids,
  type SourceDraft,
  sourceName,
} from "../tools/form";
import type { ToolDataType, ToolPort } from "../toolsApi";
import { Icon } from "./Icons";
import { ToolButton } from "./ToolButton";
import {
  MODEL_EXTENSIONS,
  POINT_CLOUD_EXTENSIONS,
  RASTER_EXTENSIONS,
  TABLE_EXTENSIONS,
  VECTOR_EXTENSIONS,
} from "../fileTypes";

/** Value of the "file" entry; layer ids are UUIDs. */
const FILE = "file:";

const ACCEPT: Partial<Record<ToolDataType, string[]>> = {
  vector: VECTOR_EXTENSIONS,
  raster: RASTER_EXTENSIONS,
  table: [...TABLE_EXTENSIONS, ...VECTOR_EXTENSIONS],
  model: MODEL_EXTENSIONS,
  point_cloud: POINT_CLOUD_EXTENSIONS,
};

/** Props of {@link ToolInput}. */
export type ToolInputProps = {
  port: ToolPort;
  sources: SourceDraft[];
  /** Take a list of sources, in order. */
  list: boolean;
  /** Each source is processed on its own. */
  batch: boolean;
  ctx: FormContext;
  error?: string;
  onChange: (sources: SourceDraft[]) => void;
  /** Send a file and use it; it replaces the source unless `list` is on. */
  onFile: (file: File) => void;
};

const needsText = (type: ToolDataType): string | null =>
  ["url", "selection", "report"].includes(type)
    ? "This kind of input cannot be given here yet."
    : null;

/** Controls for one input. */
export function ToolInput(props: ToolInputProps) {
  const { port, sources, list, batch, ctx, error, onChange, onFile } = props;
  const id = useId();
  const fileRef = useRef<HTMLInputElement>(null);
  const [picked, setPicked] = useState("");

  const label = labelOf(port.name);
  const layers = fittingLayers(port, ctx.layers);
  const used = new Set(
    sources.flatMap((s) => (s.kind === "layer" ? [s.layerId] : [])),
  );
  const unused = layers.filter((l) => !used.has(l.id));
  const [source] = sources;
  const unsupported = needsText(port.type);
  const help = [
    batch ? "The tool runs once for each of these." : "",
    port.help,
    port.optional ? "Can stay empty." : "",
  ]
    .filter(Boolean)
    .join(" ");
  const described =
    [error && `${id}-error`, help && `${id}-help`].filter(Boolean).join(" ") ||
    undefined;

  const change = (index: number, next: SourceDraft) =>
    onChange(sources.map((s, i) => (i === index ? next : s)));
  const remove = (index: number) =>
    onChange(sources.filter((_, i) => i !== index));
  const move = (index: number, by: number) => {
    const next = [...sources];
    const [moved] = next.splice(index, 1);
    if (moved) {
      next.splice(index + by, 0, moved);
      onChange(next);
    }
  };

  const options = (choices: LayerMetadata[]) =>
    choices.map((l) => (
      <option key={l.id} value={l.id}>
        {l.name}
      </option>
    ));

  /** Notes on a source: selected features, upload progress. */
  const details = (shown: SourceDraft, index: number) => {
    if (shown.kind === "file") {
      return shown.error ? (
        <p class="form-error" role="alert">
          {shown.error}
        </p>
      ) : shown.upload ? null : (
        <div
          class="upload-progress-bar"
          role="progressbar"
          aria-label={`Uploading ${shown.filename}`}
          aria-valuenow={shown.progress}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <div
            class="upload-progress-fill"
            style={{ width: `${shown.progress}%` }}
          />
        </div>
      );
    }
    const selected = selectedFids(ctx, shown.layerId).length;
    return (
      <>
        {(selected > 0 || shown.selectedOnly) && (
          <label class="check-row">
            <input
              type="checkbox"
              checked={shown.selectedOnly}
              onChange={(e) =>
                change(index, {
                  ...shown,
                  selectedOnly: e.currentTarget.checked,
                })
              }
            />
            Selected features only ({selected.toLocaleString("en")})
          </label>
        )}
        {shown.layerId === ctx.editingId && (
          <p class="hint">Being edited: unsaved changes are not used.</p>
        )}
      </>
    );
  };

  const fileInput = (
    <input
      ref={fileRef}
      type="file"
      hidden
      aria-label={`File for ${label}`}
      accept={ACCEPT[port.type]?.join(",")}
      onChange={(e) => {
        const file = e.currentTarget.files?.[0];
        // Choosing the same file again has to be a change too.
        e.currentTarget.value = "";
        if (file) {
          onFile(file);
        }
      }}
    />
  );
  const chooseFile = (text: string) => (
    <button
      type="button"
      class="button"
      onClick={() => fileRef.current?.click()}
    >
      <Icon name="upload" size={16} /> {text}
    </button>
  );

  const single = () => (
    <>
      <div class="tool-source">
        <select
          id={id}
          value={source?.kind === "layer" ? source.layerId : source ? FILE : ""}
          aria-invalid={!!error}
          aria-describedby={described}
          onChange={(e) => {
            const { value } = e.currentTarget;
            if (value === FILE) {
              fileRef.current?.click();
              // Nothing changes until a file is chosen.
              e.currentTarget.value =
                source?.kind === "layer" ? source.layerId : source ? FILE : "";
            } else {
              onChange(value ? [layerSource(value)] : []);
            }
          }}
        >
          <option value="">
            {port.optional
              ? "None"
              : onlyFiles(port)
                ? "Choose a file…"
                : layers.length > 0
                  ? "Choose a layer…"
                  : "No layer fits, use a file…"}
          </option>
          {options(layers)}
          <option value={FILE}>
            {source?.kind === "file"
              ? `File: ${source.filename}`
              : "File from this computer…"}
          </option>
        </select>
        <ToolButton
          icon="upload"
          label={`Choose a file for ${label}`}
          onClick={() => fileRef.current?.click()}
        />
      </div>
      {source && details(source, 0)}
    </>
  );

  const multiple = () => (
    <>
      {sources.length > 0 && (
        <ol class="tool-sources" aria-label={`Chosen for ${label}`}>
          {sources.map((s, index) => {
            const name = sourceName(s, ctx.layers);
            return (
              <li key={s.kind === "file" ? `file-${s.key}` : s.layerId}>
                <div class="tool-source">
                  <span class="tree-name" title={name}>
                    {name}
                  </span>
                  {port.many && (
                    <>
                      <ToolButton
                        icon="up"
                        label={`Move ${name} up`}
                        disabled={index === 0}
                        onClick={() => move(index, -1)}
                      />
                      <ToolButton
                        icon="down"
                        label={`Move ${name} down`}
                        disabled={index === sources.length - 1}
                        onClick={() => move(index, 1)}
                      />
                    </>
                  )}
                  <ToolButton
                    icon="close"
                    label={`Remove ${name}`}
                    onClick={() => remove(index)}
                  />
                </div>
                {details(s, index)}
              </li>
            );
          })}
        </ol>
      )}
      {!onlyFiles(port) && (
        <div class="tool-source">
          <select
            id={id}
            value={unused.some((l) => l.id === picked) ? picked : ""}
            aria-invalid={!!error}
            aria-describedby={described}
            onChange={(e) => setPicked(e.currentTarget.value)}
          >
            <option value="">
              {unused.length > 0 ? "Choose a layer to add…" : "No more layers"}
            </option>
            {options(unused)}
          </select>
          <button
            type="button"
            class="button"
            disabled={!unused.some((l) => l.id === picked)}
            onClick={() => {
              onChange([...sources, layerSource(picked)]);
              setPicked("");
            }}
          >
            Add
          </button>
          {unused.length > 1 && (
            <button
              type="button"
              class="button"
              onClick={() =>
                onChange([...sources, ...unused.map((l) => layerSource(l.id))])
              }
            >
              Add all {unused.length}
            </button>
          )}
        </div>
      )}
      <div>{chooseFile("Add file…")}</div>
    </>
  );

  return (
    <>
      <label for={id}>{label}</label>
      <div class="tool-control">
        {unsupported ? (
          <p class="hint">{unsupported}</p>
        ) : (
          <>
            {list ? multiple() : single()}
            {fileInput}
          </>
        )}
        {error && (
          <p id={`${id}-error`} class="form-error" role="alert">
            {error}
          </p>
        )}
        {help && (
          <p id={`${id}-help`} class="hint">
            {help}
          </p>
        )}
      </div>
    </>
  );
}
