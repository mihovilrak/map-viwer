/**
 * Editor for a single cell of the attribute table.
 *
 * @module
 */

import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";

import type { LayerField } from "../api";

/** Why an editor closed: a key that moves on, or losing the focus. */
export type CellExit = "stay" | "next" | "previous" | "blur";

/** Props of {@link CellEditor}. */
export type CellEditorProps = {
  field: LayerField;
  /** Current value of the cell. */
  value: unknown;
  /** Accessible name, e.g. `name of feature 3`. */
  label: string;
  /**
   * Store a changed value.
   *
   * @param value - Value as text; `null` clears the cell.
   * @returns Whether the value was stored; errors are already reported.
   */
  onSave: (value: string | null) => Promise<boolean>;
  onClose: (exit: CellExit) => void;
};

/** Whether the table can edit values of a field. */
export const isEditable = (field: LayerField): boolean =>
  field.kind !== "other";

/** Text to edit for a value. */
const toDraft = (value: unknown): string | null =>
  value === null || value === undefined ? null : String(value);

/** How to type values of some kinds. */
export const PLACEHOLDERS: Partial<Record<LayerField["kind"], string>> = {
  date: "YYYY-MM-DD",
  datetime: "YYYY-MM-DD HH:MM:SS",
};

/**
 * Input that replaces a cell's text. Enter and Tab save, Escape cancels, and
 * leaving the input saves too. Nothing is sent if the value did not change.
 */
export function CellEditor(props: CellEditorProps) {
  const { field, value, label } = props;
  const [initial] = useState(() => toDraft(value));
  const [draft, setDraft] = useState(initial);
  const [saving, setSaving] = useState(false);
  const inputRef = useRef<HTMLTextAreaElement & HTMLSelectElement>(null);
  // Closed or being saved: do not save again when the focus is lost.
  const doneRef = useRef(false);
  const latestRef = useRef({ props, draft });
  useLayoutEffect(() => {
    latestRef.current = { props, draft };
  });

  const save = async (exit: CellExit) => {
    if (doneRef.current) {
      return;
    }
    doneRef.current = true;
    const { props: current, draft: text } = latestRef.current;
    if (text === initial) {
      current.onClose(exit);
      return;
    }
    if (exit === "blur") {
      // The user has moved on, so do not make them wait.
      current.onClose(exit);
      await current.onSave(text);
      return;
    }
    setSaving(true);
    if (await current.onSave(text)) {
      latestRef.current.props.onClose(exit);
    } else {
      // Keep what was typed, so it can be corrected.
      doneRef.current = false;
      setSaving(false);
      if (document.activeElement !== inputRef.current) {
        doneRef.current = true;
        latestRef.current.props.onClose("blur");
      }
    }
  };
  const saveRef = useRef(save);

  useEffect(() => {
    inputRef.current?.focus();
    if (inputRef.current?.tagName === "TEXTAREA") {
      inputRef.current.select();
    }
    // Scrolled out of view: the browser may not report the lost focus.
    const { current: saveOnUnmount } = saveRef;
    return () => void saveOnUnmount("blur");
  }, []);

  const onKeyDown = (e: KeyboardEvent) => {
    e.stopPropagation();
    if (e.isComposing) {
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      if (!doneRef.current) {
        doneRef.current = true;
        props.onClose("stay");
      }
    } else if (e.key === "Tab") {
      e.preventDefault();
      void save(e.shiftKey ? "previous" : "next");
    } else if (e.key === "Enter" && !(e.shiftKey && field.kind === "text")) {
      e.preventDefault();
      void save("stay");
    }
  };

  const shared = {
    ref: inputRef,
    "aria-label": label,
    "aria-busy": saving,
    onKeyDown,
    onBlur: () => void save("blur"),
  };

  return (
    <div class="cell-editor" onClick={(e) => e.stopPropagation()}>
      {field.kind === "boolean" ? (
        <select
          {...shared}
          value={draft ?? ""}
          onChange={(e) => {
            if (!doneRef.current) {
              setDraft(e.currentTarget.value || null);
            }
          }}
        >
          <option value="">NULL</option>
          <option value="true">true</option>
          <option value="false">false</option>
        </select>
      ) : (
        <textarea
          {...shared}
          rows={1}
          spellcheck={false}
          readOnly={saving}
          placeholder={
            draft === null ? (PLACEHOLDERS[field.kind] ?? "NULL") : ""
          }
          value={draft ?? ""}
          onInput={(e) => {
            const text = e.currentTarget.value;
            // Text can be empty; for other types empty means no value.
            setDraft(field.kind === "text" || text.trim() ? text : null);
          }}
        />
      )}
      {field.kind === "text" && draft !== null && (
        <button
          type="button"
          tabIndex={-1}
          title="Clear the value (NULL)"
          // Keep the focus in the input.
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => {
            if (!doneRef.current) {
              setDraft(null);
            }
          }}
        >
          NULL
        </button>
      )}
    </div>
  );
}
