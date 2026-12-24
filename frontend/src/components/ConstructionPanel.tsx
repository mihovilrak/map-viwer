/**
 * Construction panel: type or lock the distance, angle and coordinates of
 * the point that is being placed.
 *
 * @module
 */

import { useRef, useState } from "preact/hooks";

import { type Locks, parseNumber, type Reading } from "../edit/construction";
import { isEditTool, isGrabTool, isSketchTool } from "../edit/tools";
import { constructionInputId, type Editing } from "../edit/useEditing";
import type { Tool } from "../map/MapController";
import { Icon } from "./Icons";
import { ToolButton } from "./ToolButton";

type Value = "distance" | "angle" | "x" | "y";

type FieldInfo = {
  value: Value;
  /** Shortcut key, also part of the input's id. */
  key: string;
  label: string;
  unit: string;
  digits: number;
  allows: (value: number) => boolean;
};

const FIELDS: FieldInfo[] = [
  {
    value: "distance",
    key: "d",
    label: "Distance",
    unit: "m",
    digits: 2,
    allows: (v) => v > 0,
  },
  {
    value: "angle",
    key: "a",
    label: "Angle",
    unit: "°",
    digits: 2,
    allows: () => true,
  },
  {
    value: "x",
    key: "x",
    label: "Longitude",
    unit: "°",
    digits: 6,
    allows: (v) => Math.abs(v) <= 180,
  },
  {
    value: "y",
    key: "y",
    label: "Latitude",
    unit: "°",
    digits: 6,
    allows: (v) => Math.abs(v) <= 85,
  },
];

type LockFieldProps = {
  info: FieldInfo;
  /** Value at the pointer. */
  current: number | null;
  locked: number | null;
  onLock: (value: number | null) => void;
  /** Enter was pressed, after the value was locked. */
  onEnter: () => void;
};

function LockField({ info, current, locked, onLock, onEnter }: LockFieldProps) {
  const { key, label, unit, digits, allows } = info;
  // What is typed, while the input has the focus.
  const [draft, setDraft] = useState<string | null>(null);
  const [wrong, setWrong] = useState(false);
  // Read when the focus is lost, which can be before the next render.
  const typedRef = useRef<{ text: string; from: string } | null>(null);
  const format = (value: number | null) =>
    value === null ? "" : String(Number(value.toFixed(digits)));
  // A locked value is shown as it was typed, not rounded.
  const shown = locked === null ? format(current) : String(locked);

  const close = () => {
    typedRef.current = null;
    setDraft(null);
    setWrong(false);
  };

  /** Lock what was typed; an empty input unlocks. */
  const commit = (): boolean => {
    const typed = typedRef.current;
    if (!typed) return true;
    const value = parseNumber(typed.text);
    if (typed.text.trim() && (value === null || !allows(value))) return false;
    onLock(value);
    close();
    return true;
  };

  return (
    <div class="construct-field">
      <label for={constructionInputId(key)}>{label}</label>
      <input
        id={constructionInputId(key)}
        type="text"
        inputMode="decimal"
        autocomplete="off"
        title={`Press ${key.toUpperCase()} while drawing to type a value`}
        value={draft ?? shown}
        aria-invalid={wrong}
        onFocus={() => {
          typedRef.current = { text: shown, from: shown };
          setDraft(shown);
        }}
        onInput={(e) => {
          const text = e.currentTarget.value;
          if (typedRef.current) typedRef.current.text = text;
          setDraft(text);
          setWrong(false);
        }}
        onBlur={() => {
          const typed = typedRef.current;
          if (typed && typed.text !== typed.from) commit();
          close();
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            if (!commit()) {
              setWrong(true);
              return;
            }
            onEnter();
            e.currentTarget.blur();
          } else if (e.key === "Escape") {
            e.preventDefault();
            close();
            e.currentTarget.blur();
          }
        }}
      />
      <span class="hint">{unit}</span>
      <ToolButton
        icon={locked === null ? "unlock" : "lock"}
        label={`Lock ${label.toLowerCase()}`}
        pressed={locked !== null}
        disabled={locked === null && current === null}
        onClick={() => onLock(locked === null ? current : null)}
      />
    </div>
  );
}

/** Props of {@link ConstructionPanel}. */
export type ConstructionPanelProps = { edit: Editing; tool: Tool };

/** Panel over the map; only shown for tools that place points. */
export function ConstructionPanel({ edit, tool }: ConstructionPanelProps) {
  const { state, reading, panelOpen } = edit;
  if (
    !state ||
    !panelOpen ||
    !isEditTool(tool) ||
    !(isSketchTool(tool) || isGrabTool(tool))
  ) {
    return null;
  }
  const { locks, picking } = state;
  const editor = edit.editor();
  const setLocks = (change: Partial<Locks>) => editor?.setLocks(change);
  const pick = (mode: "parallel" | "perpendicular") => () => {
    // A second click gives up the direction.
    if (picking === mode) editor?.pickDirection(null);
    else editor?.pickDirection(mode);
  };
  const current = (value: Value): number | null =>
    reading ? (reading as Reading)[value] : null;

  return (
    <section class="construction-panel" aria-label="Construction">
      <h2>
        <Icon name="construct" size={14} /> Construction
      </h2>
      {FIELDS.map((info) => (
        <LockField
          key={info.value}
          info={info}
          current={current(info.value)}
          locked={locks[info.value]}
          onLock={(value) => setLocks({ [info.value]: value })}
          onEnter={() => editor?.placeLocked()}
        />
      ))}
      <label class="construct-check">
        <input
          type="checkbox"
          checked={locks.relative}
          onChange={(e) => setLocks({ relative: e.currentTarget.checked })}
        />{" "}
        Angle from the last segment
      </label>
      <div class="construct-direction">
        <ToolButton
          icon="parallel"
          label="Parallel to a line"
          pressed={picking === "parallel"}
          onClick={pick("parallel")}
        />
        <ToolButton
          icon="perpendicular"
          label="Perpendicular to a line"
          pressed={picking === "perpendicular"}
          onClick={pick("perpendicular")}
        />
        {locks.direction !== null && (
          <button
            type="button"
            class="button"
            onClick={() => setLocks({ direction: null })}
          >
            Release direction
          </button>
        )}
      </div>
    </section>
  );
}
