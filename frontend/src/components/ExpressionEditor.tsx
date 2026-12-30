/**
 * Editor for the QGIS-like expression language, and the two dialogs built
 * directly on it: select by expression and filter.
 *
 * @module
 */

import { useId, useRef, useState } from "preact/hooks";

import {
  errorMessage,
  getRows,
  type LayerField,
  type LayerMetadata,
  selectFeatures,
} from "../api";
import { Modal } from "./Modal";

/** A clickable piece of the expression language. */
type Snippet = { text: string; help: string };

const OPERATORS: Snippet[] = [
  { text: "=", help: "Equal" },
  { text: "<>", help: "Not equal" },
  { text: "<", help: "Less than" },
  { text: ">", help: "Greater than" },
  { text: "<=", help: "Less than or equal" },
  { text: ">=", help: "Greater than or equal" },
  { text: "+", help: "Add" },
  { text: "-", help: "Subtract" },
  { text: "*", help: "Multiply" },
  { text: "/", help: "Divide; NULL when dividing by zero" },
  { text: "%", help: "Remainder" },
  { text: "||", help: "Join texts" },
  { text: "AND", help: "Both conditions are true" },
  { text: "OR", help: "At least one condition is true" },
  { text: "NOT", help: "The condition is not true" },
  { text: "IN (", help: "One of a list: \"type\" IN ('a', 'b')" },
  { text: "LIKE", help: "Text pattern, % matches anything: 'Z%'" },
  { text: "ILIKE", help: "Like LIKE, ignoring upper and lower case" },
  { text: "IS NULL", help: "Has no value" },
  { text: "IS NOT NULL", help: "Has a value" },
  { text: "BETWEEN", help: 'Within a range: "a" BETWEEN 1 AND 5' },
  {
    text: "CASE WHEN  THEN  ELSE  END",
    help: "Different values depending on conditions",
  },
];

const FUNCTIONS: Snippet[] = [
  { text: "$id", help: "Feature id (fid)" },
  { text: "$area", help: "Area in square metres, on the ellipsoid" },
  { text: "$length", help: "Line length in metres, on the ellipsoid" },
  { text: "$x", help: "Longitude of the centroid" },
  { text: "$y", help: "Latitude of the centroid" },
  { text: "round(", help: "round(number, decimals)" },
  { text: "abs(", help: "abs(number): without the sign" },
  { text: "floor(", help: "floor(number): round down" },
  { text: "ceil(", help: "ceil(number): round up" },
  { text: "sqrt(", help: "sqrt(number): square root" },
  { text: "min(", help: "min(a, b, …): smallest value" },
  { text: "max(", help: "max(a, b, …): largest value" },
  { text: "lower(", help: "lower(text)" },
  { text: "upper(", help: "upper(text)" },
  { text: "trim(", help: "trim(text): without surrounding spaces" },
  { text: "length(", help: "length(text): number of characters" },
  { text: "substr(", help: "substr(text, start, length), start from 1" },
  { text: "replace(", help: "replace(text, old, new)" },
  { text: "concat(", help: "concat(a, b, …): join, skipping NULL" },
  { text: "coalesce(", help: "coalesce(a, b, …): first value not NULL" },
  { text: "if(", help: "if(condition, then, else)" },
  { text: "to_int(", help: "to_int(value): whole number" },
  { text: "to_real(", help: "to_real(value): decimal number" },
  { text: "to_string(", help: "to_string(value)" },
  { text: "to_date(", help: "to_date(value)" },
  { text: "year(", help: "year(date)" },
  { text: "month(", help: "month(date)" },
  { text: "day(", help: "day(date)" },
  { text: "now()", help: "Current date and time" },
];

/**
 * Quote a field name for use in an expression.
 *
 * @param name - Field name.
 */
export const quoteField = (name: string): string =>
  `"${name.replaceAll('"', '""')}"`;

/** Words that are never field names unless quoted. */
const KEYWORDS =
  /^(and|or|not|in|like|ilike|is|null|between|case|when|then|else|end|true|false)$/i;

/**
 * Use a field's new name in an expression. Texts, functions and keywords
 * that look like the old name are left alone.
 */
export const renameInExpression = (
  expression: string,
  from: string,
  to: string,
): string =>
  expression.replace(
    // Like the tokens of the server: text, field, variable or number, word.
    /'(?:[^']|'')*'|"(?:[^"]|"")*"|\$[a-z]+|(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?|[\p{L}_][\p{L}\p{N}_]*(\s*\()?/giu,
    (token: string, call: string | undefined) =>
      token === quoteField(from) ||
      (token === from && !call && !KEYWORDS.test(token))
        ? quoteField(to)
        : token,
  );

/** Props of {@link ExpressionEditor}. */
export type ExpressionEditorProps = {
  value: string;
  onChange: (value: string) => void;
  fields: LayerField[];
  /** Example shown while empty. */
  placeholder: string;
  /** Problem with the expression, from the server. */
  error?: string | null;
  /** Name of the text area. */
  label?: string;
  /** Explanation under the text area. */
  help?: string;
  /** Whether the rows have geometries; without, there is no `$area`. */
  geometry?: boolean;
};

/** Functions that need a geometry. */
const GEOMETRY_FUNCTIONS = ["$area", "$length", "$x", "$y"];

/** Expression text area with clickable fields, operators and functions. */
export function ExpressionEditor(props: ExpressionEditorProps) {
  const { value, onChange, fields, placeholder, error } = props;
  const { label = "Expression", help, geometry = true } = props;
  const id = useId();
  const ref = useRef<HTMLTextAreaElement>(null);

  const insert = (text: string) => {
    const area = ref.current;
    if (!area) {
      return;
    }
    const before = value.slice(0, area.selectionStart);
    const after = value.slice(area.selectionEnd);
    const lead = before && !/[\s(]$/.test(before) ? " " : "";
    const trail = text.endsWith("(") || /^[\s),]/.test(after) ? "" : " ";
    const inserted = `${before}${lead}${text}${trail}`;
    // Set directly too, so the cursor can be placed before the next render.
    area.value = inserted + after;
    area.focus();
    area.setSelectionRange(inserted.length, inserted.length);
    onChange(inserted + after);
  };

  const list = (title: string, items: (Snippet & { label?: string })[]) => (
    <section class="snippet-list" aria-label={title}>
      <h3>{title}</h3>
      <div>
        {items.map((item) => (
          <button
            key={item.text}
            type="button"
            title={item.help}
            onClick={() => insert(item.text)}
          >
            {item.label ?? item.text}
          </button>
        ))}
      </div>
    </section>
  );

  return (
    <div class="expression-editor">
      <label for={id}>{label}</label>
      <textarea
        id={id}
        ref={ref}
        rows={3}
        spellcheck={false}
        placeholder={placeholder}
        value={value}
        aria-invalid={!!error}
        aria-describedby={
          error ? `${id}-error` : help ? `${id}-help` : undefined
        }
        onInput={(e) => onChange(e.currentTarget.value)}
      />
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
      <div class="snippets">
        {list(
          "Fields",
          fields.map((f) => ({
            text: quoteField(f.name),
            label: f.name,
            help: f.type,
          })),
        )}
        {list("Operators", OPERATORS)}
        {list(
          "Functions",
          geometry
            ? FUNCTIONS
            : FUNCTIONS.filter((f) => !GEOMETRY_FUNCTIONS.includes(f.text)),
        )}
      </div>
    </div>
  );
}

/** How found features change the selection. */
export type SelectMode = "new" | "add" | "remove" | "within";

/**
 * Combine found features with the current selection.
 *
 * @param current - Selected feature ids.
 * @param found - Ids matching the expression.
 * @param mode - How to combine them.
 */
export function combineSelection(
  current: ReadonlySet<number>,
  found: number[],
  mode: SelectMode,
): Set<number> {
  switch (mode) {
    case "new":
      return new Set(found);
    case "add":
      return new Set([...current, ...found]);
    case "remove": {
      const next = new Set(current);
      for (const fid of found) {
        next.delete(fid);
      }
      return next;
    }
    case "within":
      return new Set(found.filter((fid) => current.has(fid)));
  }
}

/** Props of {@link SelectDialog}. */
export type SelectDialogProps = {
  layer: LayerMetadata;
  fields: LayerField[];
  selection: ReadonlySet<number>;
  /** Expression to start with (the previous one). */
  initial: string;
  /** Whether the table is filtered; selecting ignores the filter. */
  filtered: boolean;
  onSelect: (selection: Set<number>, expression: string) => void;
  onClose: () => void;
};

/** Select features by expression. */
export function SelectDialog(props: SelectDialogProps) {
  const { layer, fields, selection, filtered, onSelect, onClose } = props;
  const id = useId();
  const [expression, setExpression] = useState(props.initial);
  const [mode, setMode] = useState<SelectMode>("new");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    setBusy(true);
    try {
      const found = await selectFeatures(layer.id, { expression });
      onSelect(combineSelection(selection, found, mode), expression);
      onClose();
    } catch (err: unknown) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      title="Select by Expression"
      icon="selectExpression"
      submitLabel="Select"
      wide
      busy={busy}
      disabled={!expression.trim()}
      onSubmit={() => void submit()}
      onClose={onClose}
    >
      <ExpressionEditor
        value={expression}
        onChange={(v) => {
          setExpression(v);
          setError(null);
        }}
        fields={fields}
        placeholder={`"population" > 100000 AND "name" LIKE 'Z%'`}
        error={error}
        geometry={layer.provider !== "table"}
      />
      <div class="form-grid">
        <label for={id}>Selection</label>
        <select
          id={id}
          value={mode}
          onChange={(e) => setMode(e.currentTarget.value as SelectMode)}
        >
          <option value="new">Create new selection</option>
          <option value="add">Add to current selection</option>
          <option value="remove">Remove from current selection</option>
          <option value="within">Select within current selection</option>
        </select>
      </div>
      {filtered && (
        <p class="hint">
          Searches the whole layer, including rows hidden by the table filter.
        </p>
      )}
    </Modal>
  );
}

/** Props of {@link FilterDialog}. */
export type FilterDialogProps = {
  layer: LayerMetadata;
  fields: LayerField[];
  /** Current filter. */
  initial: string;
  /** Apply a valid filter; `null` shows all rows. */
  onApply: (filter: string | null) => void;
  onClose: () => void;
};

/** Filter the rows of the attribute table. */
export function FilterDialog(props: FilterDialogProps) {
  const { layer, fields, initial, onApply, onClose } = props;
  const [expression, setExpression] = useState(initial);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    const filter = expression.trim() || null;
    setBusy(true);
    try {
      if (filter) {
        await getRows(layer.id, { filter, limit: 1 });
      }
      onApply(filter);
      onClose();
    } catch (err: unknown) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      title="Filter Rows"
      icon="filter"
      submitLabel="Apply"
      wide
      busy={busy}
      onSubmit={() => void submit()}
      onClose={onClose}
    >
      <ExpressionEditor
        value={expression}
        onChange={(v) => {
          setExpression(v);
          setError(null);
        }}
        fields={fields}
        placeholder={`"population" > 100000`}
        error={error}
        geometry={layer.provider !== "table"}
      />
      <p class="hint">
        Hides rows in the table only; the map keeps showing every feature. Leave
        empty to show all rows.
      </p>
    </Modal>
  );
}
