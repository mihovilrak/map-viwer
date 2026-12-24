/**
 * Typed values for the editing tools: angle, factor, distance, tolerance.
 *
 * @module
 */

import type { ComponentChildren } from "preact";
import { useEffect, useId, useState } from "preact/hooks";

import type { OffsetJoin } from "../api";
import { parseNumber } from "../edit/construction";
import type { EditTool } from "../edit/tools";
import type { Editing } from "../edit/useEditing";

type OptionsProps = { edit: Editing };

type FormProps = {
  /** Label of the value. */
  label: string;
  unit: string;
  text: string;
  onText: (text: string) => void;
  /** Whether the value can be applied. */
  valid: boolean;
  disabled: boolean;
  onApply: () => void;
  children?: ComponentChildren;
};

/** One number with an Apply button. */
function ValueForm(props: FormProps) {
  const { label, unit, text, onText, valid, disabled } = props;
  const id = useId();
  return (
    <form
      class="edit-options"
      noValidate
      onSubmit={(e) => {
        e.preventDefault();
        if (valid && !disabled) props.onApply();
      }}
    >
      <label for={id}>{label}</label>
      <input
        id={id}
        type="text"
        inputMode="decimal"
        autocomplete="off"
        value={text}
        aria-invalid={!valid}
        onInput={(e) => onText(e.currentTarget.value)}
      />
      <span class="hint">{unit}</span>
      {props.children}
      <button type="submit" class="button" disabled={!valid || disabled}>
        Apply
      </button>
    </form>
  );
}

const cannotApply = ({ state, selection }: Editing): boolean =>
  !state || state.busy || selection.size === 0;

function RotateOptions({ edit }: OptionsProps) {
  const [text, setText] = useState("90");
  const degrees = parseNumber(text);
  return (
    <ValueForm
      label="Angle"
      unit="° clockwise"
      text={text}
      onText={setText}
      valid={degrees !== null && degrees % 360 !== 0}
      disabled={cannotApply(edit)}
      onApply={() => edit.editor()?.rotateSelected(degrees ?? 0)}
    />
  );
}

function ScaleOptions({ edit }: OptionsProps) {
  const [text, setText] = useState("2");
  const factor = parseNumber(text);
  return (
    <ValueForm
      label="Factor"
      unit="×"
      text={text}
      onText={setText}
      valid={factor !== null && factor > 0 && factor !== 1}
      disabled={cannotApply(edit)}
      onApply={() => edit.editor()?.scaleSelected(factor ?? 1)}
    />
  );
}

function OffsetOptions({ edit }: OptionsProps) {
  const [text, setText] = useState("10");
  const [join, setJoin] = useState<OffsetJoin>("round");
  const [keep, setKeep] = useState(true);
  const metres = parseNumber(text);
  const joinId = useId();
  return (
    <ValueForm
      label="Distance"
      unit={
        edit.state?.family === "polygon"
          ? "m (negative: inwards)"
          : "m to the left (negative: right)"
      }
      text={text}
      onText={setText}
      valid={metres !== null && metres !== 0}
      disabled={cannotApply(edit)}
      onApply={() => void edit.offset(metres ?? 0, { join, replace: !keep })}
    >
      <label for={joinId}>Corners</label>
      <select
        id={joinId}
        value={join}
        onChange={(e) => setJoin(e.currentTarget.value as OffsetJoin)}
      >
        <option value="round">Round</option>
        <option value="mitre">Pointed</option>
        <option value="bevel">Cut off</option>
      </select>
      <label>
        <input
          type="checkbox"
          checked={keep}
          onChange={(e) => setKeep(e.currentTarget.checked)}
        />{" "}
        Keep the original
      </label>
    </ValueForm>
  );
}

function SimplifyOptions({ edit }: OptionsProps) {
  const [text, setText] = useState("1");
  const { editor, selection } = edit;
  const metres = parseNumber(text);
  const valid = metres !== null && metres > 0;
  const preview = valid ? metres : null;
  useEffect(() => {
    const active = editor();
    active?.previewSimplify(preview);
    return () => active?.previewSimplify(null);
    // `editor` only reads a ref, so it does not matter that it changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [preview, selection]);
  return (
    <ValueForm
      label="Tolerance"
      unit="m"
      text={text}
      onText={setText}
      valid={valid}
      disabled={cannotApply(edit)}
      onApply={() => editor()?.simplifySelected(metres ?? 0)}
    />
  );
}

/** Options of the active tool, if it has any. */
export function EditToolOptions(props: OptionsProps & { tool: EditTool }) {
  const { edit, tool } = props;
  switch (tool) {
    case "rotate":
      return <RotateOptions edit={edit} />;
    case "scale":
      return <ScaleOptions edit={edit} />;
    case "offset":
      return <OffsetOptions edit={edit} />;
    case "simplify":
      return <SimplifyOptions edit={edit} />;
    default:
      return null;
  }
}
