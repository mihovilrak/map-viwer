/**
 * One control for each kind of tool setting.
 *
 * @module
 */

import { useId } from "preact/hooks";

import type { BBox } from "../api";
import {
  type FieldChoice,
  labelOf,
  type ParamDraft,
  type ToolForm,
} from "../tools/form";
import type { ToolParam } from "../toolsApi";
import { ExpressionEditor } from "./ExpressionEditor";

/** Coordinate systems offered next to the EPSG code. */
const COMMON_CRS: { code: number; name: string }[] = [
  { code: 3765, name: "HTRS96 / Croatia TM" },
  { code: 3857, name: "Web Mercator" },
  { code: 4326, name: "WGS 84, degrees" },
  { code: 32633, name: "WGS 84 / UTM zone 33N" },
  { code: 32634, name: "WGS 84 / UTM zone 34N" },
  { code: 3035, name: "ETRS89 / LAEA Europe" },
];

const EXTENT_LABELS = ["West", "South", "East", "North"];

/** Props of {@link ToolParamField}. */
export type ToolParamFieldProps = {
  param: ToolParam;
  value: ParamDraft;
  /** Fields that `field` and `expression` settings can use. */
  choice: FieldChoice;
  error?: string;
  /** Extent of the map view in EPSG:3857. */
  mapExtent: () => BBox | null;
  /** Extent of the first input in EPSG:3857. */
  layerExtent: BBox | null;
  onChange: (value: ToolForm["params"][string]) => void;
};

const round = (value: number): string => String(Math.round(value * 100) / 100);

/** Whether a text holds several field names, by the wording of its help. */
const isFieldList = (param: ToolParam): boolean =>
  param.kind === "text" && /\bfield names?\b.*\bcommas?\b/i.test(param.help);

const NO_FIELDS: Record<FieldChoice["state"], string> = {
  empty: "Choose the input first",
  loading: "Loading fields…",
  list: "The input has no fields",
  free: "",
};

/** Label, control, problem and help of one setting. */
export function ToolParamField(props: ToolParamFieldProps) {
  const { param, value, choice, error, mapExtent, layerExtent } = props;
  const { onChange } = props;
  const id = useId();
  const label = labelOf(param.name);
  const text = typeof value === "string" ? value : "";
  const canBeEmpty = !param.required && param.default === null;
  const range = [
    param.minimum !== null && `at least ${param.minimum}`,
    param.maximum !== null && `at most ${param.maximum}`,
  ]
    .filter(Boolean)
    .join(", ");
  const help = [
    param.help && (/[.!?)]$/.test(param.help) ? param.help : `${param.help}.`),
    range && `${range.charAt(0).toUpperCase()}${range.slice(1)}.`,
  ]
    .filter(Boolean)
    .join(" ");

  const common = {
    id,
    "aria-invalid": !!error,
    "aria-required": param.required,
    "aria-describedby":
      [error && `${id}-error`, help && `${id}-help`]
        .filter(Boolean)
        .join(" ") || undefined,
  };

  const notes = (
    <>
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
    </>
  );

  if (param.kind === "expression") {
    return (
      <div class="form-span">
        <ExpressionEditor
          value={text}
          onChange={onChange}
          fields={choice.fields}
          label={label}
          help={help}
          geometry={choice.geometry}
          placeholder={choice.geometry ? `$area > 1000` : `"population" > 1000`}
          error={error}
        />
      </div>
    );
  }

  if (param.kind === "boolean") {
    return (
      <div class="tool-control tool-check">
        <label class="check-row">
          <input
            id={id}
            type="checkbox"
            aria-describedby={common["aria-describedby"]}
            checked={value === true}
            onChange={(e) => onChange(e.currentTarget.checked)}
          />
          {label}
        </label>
        {notes}
      </div>
    );
  }

  if (param.kind === "extent") {
    const parts = Array.isArray(value) ? value : ["", "", "", ""];
    const use = (extent: BBox | null) => {
      if (extent) {
        onChange(extent.map(round));
      }
    };
    return (
      <>
        <span class="tool-label" id={`${id}-label`}>
          {label}
        </span>
        <div class="tool-control">
          <div
            class="tool-extent"
            role="group"
            aria-labelledby={`${id}-label`}
            aria-describedby={common["aria-describedby"]}
          >
            {EXTENT_LABELS.map((side, index) => (
              <label key={side}>
                {side}
                <input
                  type="text"
                  inputMode="decimal"
                  autocomplete="off"
                  value={parts[index] ?? ""}
                  aria-invalid={!!error}
                  onInput={(e) => {
                    const next = [...parts];
                    next[index] = e.currentTarget.value;
                    onChange(next);
                  }}
                />
              </label>
            ))}
          </div>
          <div class="tool-buttons">
            <button
              type="button"
              class="button"
              onClick={() => use(mapExtent())}
            >
              Use map view
            </button>
            <button
              type="button"
              class="button"
              disabled={!layerExtent}
              onClick={() => use(layerExtent)}
            >
              Use layer
            </button>
          </div>
          {notes}
          <p class="hint">In metres of Web Mercator (EPSG:3857).</p>
        </div>
      </>
    );
  }

  const input = (inputMode?: "decimal" | "numeric") => (
    <input
      {...common}
      type="text"
      inputMode={inputMode}
      autocomplete="off"
      value={text}
      onInput={(e) => onChange(e.currentTarget.value)}
    />
  );

  const control = () => {
    switch (param.kind) {
      case "number":
        return input("decimal");
      case "integer":
        return input("numeric");
      case "choice":
        return (
          <select
            {...common}
            value={text}
            onChange={(e) => onChange(e.currentTarget.value)}
          >
            {(canBeEmpty || param.required || !text) && (
              <option value="">{canBeEmpty ? "None" : "Choose…"}</option>
            )}
            {param.choices.map((c) => (
              <option key={c} value={c}>
                {labelOf(c)}
              </option>
            ))}
          </select>
        );
      case "field": {
        if (choice.state === "free") {
          return input();
        }
        const known = choice.fields.some((f) => f.name === text);
        return (
          <select
            {...common}
            value={known ? text : ""}
            disabled={choice.fields.length === 0}
            onChange={(e) => onChange(e.currentTarget.value)}
          >
            <option value="">
              {choice.fields.length === 0
                ? NO_FIELDS[choice.state]
                : param.required
                  ? "Choose a field…"
                  : "None"}
            </option>
            {choice.fields.map((f) => (
              <option key={f.name} value={f.name}>
                {f.name} ({f.type})
              </option>
            ))}
          </select>
        );
      }
      case "crs":
        return (
          <div class="tool-source">
            {input()}
            <select
              aria-label={`Common systems for ${label}`}
              value={
                COMMON_CRS.some((c) => String(c.code) === text) ? text : ""
              }
              onChange={(e) => {
                if (e.currentTarget.value) {
                  onChange(e.currentTarget.value);
                }
              }}
            >
              <option value="">Common systems…</option>
              {COMMON_CRS.map((c) => (
                <option key={c.code} value={c.code}>
                  {c.code} – {c.name}
                </option>
              ))}
            </select>
          </div>
        );
      default: {
        if (!isFieldList(param) || choice.fields.length === 0) {
          return input();
        }
        const names = text
          .split(",")
          .map((n) => n.trim())
          .filter(Boolean);
        return (
          <div class="tool-source">
            {input()}
            <select
              aria-label={`Add a field to ${label}`}
              value=""
              onChange={(e) => {
                const { value: name } = e.currentTarget;
                e.currentTarget.value = "";
                if (name) {
                  onChange([...names, name].join(", "));
                }
              }}
            >
              <option value="">Add a field…</option>
              {choice.fields
                .filter((f) => !names.includes(f.name))
                .map((f) => (
                  <option key={f.name} value={f.name}>
                    {f.name}
                  </option>
                ))}
            </select>
          </div>
        );
      }
    }
  };

  return (
    <>
      <label for={id}>{label}</label>
      <div class="tool-control">
        {control()}
        {notes}
      </div>
    </>
  );
}
