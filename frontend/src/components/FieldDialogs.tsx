/**
 * Dialogs that change a vector layer's fields: add, rename, delete and
 * the field calculator. Changes are permanent.
 *
 * @module
 */

import { useEffect, useId, useState } from "preact/hooks";

import {
  addField,
  calculateField,
  deleteFields,
  errorMessage,
  type FieldType,
  type LayerField,
  type LayerMetadata,
  renameField,
} from "../api";
import { toast } from "../toast";
import { ExpressionEditor } from "./ExpressionEditor";
import { show } from "./IdentifyPanel";
import { Modal } from "./Modal";

const TYPES: { value: FieldType; label: string }[] = [
  { value: "text", label: "Text" },
  { value: "integer", label: "Integer (whole number)" },
  { value: "decimal", label: "Decimal number" },
  { value: "boolean", label: "Boolean (true/false)" },
  { value: "date", label: "Date" },
  { value: "datetime", label: "Date and time" },
];

const PREVIEW_DELAY = 400;

/** Old and new name of a renamed field. */
export type Rename = { from: string; to: string };

/** Props shared by the field dialogs. */
export type FieldDialogProps = {
  layer: LayerMetadata;
  fields: LayerField[];
  /**
   * The layer was changed on the server.
   *
   * @param layer - Updated metadata.
   * @param deleted - Names of deleted fields.
   * @param renamed - The field that was renamed, if any.
   */
  onChanged: (
    layer: LayerMetadata,
    deleted: string[],
    renamed?: Rename,
  ) => void;
  onClose: () => void;
};

/** Props of {@link TypeSelect}. */
export type TypeSelectProps = {
  id: string;
  /** Accessible name, if there is no `<label>`. */
  label?: string;
  value: FieldType;
  onChange: (type: FieldType) => void;
};

/** Choice of a field type. */
export function TypeSelect({ id, label, value, onChange }: TypeSelectProps) {
  return (
    <select
      id={id}
      aria-label={label}
      value={value}
      onChange={(e) => onChange(e.currentTarget.value as FieldType)}
    >
      {TYPES.map((t) => (
        <option key={t.value} value={t.value}>
          {t.label}
        </option>
      ))}
    </select>
  );
}

/** Add an empty field. */
export function AddFieldDialog(props: FieldDialogProps) {
  const { layer, onChanged, onClose } = props;
  const id = useId();
  const [name, setName] = useState("");
  const [type, setType] = useState<FieldType>("text");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    setBusy(true);
    try {
      const updated = await addField(layer.id, name.trim(), type);
      onChanged(updated, []);
      toast.success(`Added field "${name.trim()}"`);
      onClose();
    } catch (err: unknown) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      title="Add Field"
      icon="addColumn"
      submitLabel="Add"
      busy={busy}
      disabled={!name.trim()}
      onSubmit={() => void submit()}
      onClose={onClose}
    >
      <div class="form-grid">
        <label for={`${id}-name`}>Name</label>
        <input
          id={`${id}-name`}
          type="text"
          autocomplete="off"
          value={name}
          onInput={(e) => {
            setName(e.currentTarget.value);
            setError(null);
          }}
        />
        <label for={`${id}-type`}>Type</label>
        <TypeSelect id={`${id}-type`} value={type} onChange={setType} />
      </div>
      {error && (
        <p class="form-error" role="alert">
          {error}
        </p>
      )}
      <p class="hint">
        The field starts empty (NULL). Fill it with the field calculator.
      </p>
    </Modal>
  );
}

/** Rename a field. */
export function RenameFieldDialog(props: FieldDialogProps) {
  const { layer, fields, onChanged, onClose } = props;
  const id = useId();
  const [from, setFrom] = useState(fields[0]?.name ?? "");
  const [name, setName] = useState(from);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const to = name.trim();

  const submit = async () => {
    setBusy(true);
    try {
      const updated = await renameField(layer.id, from, to);
      onChanged(updated, [], { from, to });
      toast.success(`Renamed "${from}" to "${to}"`);
      onClose();
    } catch (err: unknown) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      title="Rename Field"
      icon="renameColumn"
      submitLabel="Rename"
      busy={busy}
      disabled={!to || to === from}
      onSubmit={() => void submit()}
      onClose={onClose}
    >
      <div class="form-grid">
        <label for={`${id}-field`}>Field</label>
        <select
          id={`${id}-field`}
          value={from}
          onChange={(e) => {
            setFrom(e.currentTarget.value);
            setName(e.currentTarget.value);
            setError(null);
          }}
        >
          {fields.map((f) => (
            <option key={f.name} value={f.name}>
              {f.name}
            </option>
          ))}
        </select>
        <label for={`${id}-name`}>New name</label>
        <input
          id={`${id}-name`}
          type="text"
          autocomplete="off"
          value={name}
          onInput={(e) => {
            setName(e.currentTarget.value);
            setError(null);
          }}
        />
      </div>
      {error && (
        <p class="form-error" role="alert">
          {error}
        </p>
      )}
    </Modal>
  );
}

/** Delete one or more fields, after a confirmation. */
export function DeleteFieldsDialog(props: FieldDialogProps) {
  const { layer, fields, onChanged, onClose } = props;
  const [names, setNames] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    const list = names.map((n) => `"${n}"`).join(", ");
    if (
      !window.confirm(
        `Delete ${list} from "${layer.name}"?\n\nAll values in ${
          names.length === 1 ? "this field" : "these fields"
        } are deleted from the server and cannot be restored.`,
      )
    ) {
      return;
    }
    setBusy(true);
    try {
      const updated = await deleteFields(layer.id, names);
      onChanged(updated, names);
      toast.success(`Deleted ${list}`);
      onClose();
    } catch (err: unknown) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      title="Delete Fields"
      icon="deleteColumn"
      submitLabel="Delete"
      danger
      busy={busy}
      disabled={names.length === 0}
      onSubmit={() => void submit()}
      onClose={onClose}
    >
      {fields.length === 0 ? (
        <p>This layer has no fields to delete.</p>
      ) : (
        <ul class="field-checks" aria-label="Fields to delete">
          {fields.map((f) => (
            <li key={f.name}>
              <label>
                <input
                  type="checkbox"
                  checked={names.includes(f.name)}
                  onChange={(e) => {
                    const { checked } = e.currentTarget;
                    setNames((cur) =>
                      checked
                        ? [...cur, f.name]
                        : cur.filter((n) => n !== f.name),
                    );
                    setError(null);
                  }}
                />
                {f.name} <span class="hint">{f.type}</span>
              </label>
            </li>
          ))}
        </ul>
      )}
      {error && (
        <p class="form-error" role="alert">
          {error}
        </p>
      )}
    </Modal>
  );
}

/** A name that no field has, to preview a field that is not named yet. */
function unusedName(fields: LayerField[]): string {
  let name = "preview";
  while (fields.some((f) => f.name === name)) {
    name += "_";
  }
  return name;
}

/** Props of {@link CalculatorDialog}. */
export type CalculatorDialogProps = FieldDialogProps & {
  selection: ReadonlySet<number>;
};

type Preview = { fid: number | null; value: unknown };

/** Fill a new or existing field from an expression. */
export function CalculatorDialog(props: CalculatorDialogProps) {
  const { layer, fields, selection, onChanged, onClose } = props;
  const id = useId();
  const [create, setCreate] = useState(true);
  const [name, setName] = useState("");
  const [type, setType] = useState<FieldType>("decimal");
  const [existing, setExisting] = useState(fields[0]?.name ?? "");
  const [onlySelected, setOnlySelected] = useState(selection.size > 0);
  const [expression, setExpression] = useState("");
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Evaluate the expression for the first affected row while typing.
  useEffect(() => {
    setPreview(null);
    setError(null);
    if (!expression.trim() || (!create && !existing)) {
      return undefined;
    }
    let current = true;
    const timer = setTimeout(() => {
      let first = Infinity;
      for (const fid of selection) {
        first = Math.min(first, fid);
      }
      calculateField(layer.id, {
        field: create ? unusedName(fields) : existing,
        new_type: create ? type : null,
        expression,
        fids: onlySelected && selection.size > 0 ? [first] : null,
        preview: true,
      })
        .then((r) => {
          if (current) {
            setPreview({ fid: r.preview_fid, value: r.preview_value });
          }
        })
        .catch((err: unknown) => {
          if (current) {
            setError(errorMessage(err));
          }
        });
    }, PREVIEW_DELAY);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [
    layer.id,
    fields,
    selection,
    create,
    type,
    existing,
    onlySelected,
    expression,
  ]);

  const field = create ? name.trim() : existing;

  const submit = async () => {
    if (
      !create &&
      !window.confirm(
        `Overwrite "${field}" in ${
          onlySelected ? `${selection.size} selected` : "all"
        } row(s) of "${layer.name}"?\n\nThe old values cannot be restored.`,
      )
    ) {
      return;
    }
    setBusy(true);
    try {
      const result = await calculateField(layer.id, {
        field,
        new_type: create ? type : null,
        expression,
        fids: onlySelected ? [...selection] : null,
      });
      onChanged(result.layer, []);
      toast.success(`Calculated "${field}" for ${result.updated} row(s)`);
      onClose();
    } catch (err: unknown) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      title="Field Calculator"
      icon="calculator"
      submitLabel="Calculate"
      wide
      busy={busy}
      disabled={!field || !expression.trim()}
      onSubmit={() => void submit()}
      onClose={onClose}
    >
      <div class="form-grid">
        <div
          class="form-span radio-row"
          role="radiogroup"
          aria-label="Target field"
        >
          <label>
            <input
              type="radio"
              name={`${id}-target`}
              checked={create}
              onChange={() => setCreate(true)}
            />
            Create a new field
          </label>
          <label>
            <input
              type="radio"
              name={`${id}-target`}
              checked={!create}
              disabled={fields.length === 0}
              onChange={() => setCreate(false)}
            />
            Update an existing field
          </label>
        </div>
        {create ? (
          <>
            <label for={`${id}-name`}>Name</label>
            <input
              id={`${id}-name`}
              type="text"
              autocomplete="off"
              value={name}
              onInput={(e) => {
                setName(e.currentTarget.value);
                setError(null);
              }}
            />
            <label for={`${id}-type`}>Type</label>
            <TypeSelect id={`${id}-type`} value={type} onChange={setType} />
          </>
        ) : (
          <>
            <label for={`${id}-field`}>Field</label>
            <select
              id={`${id}-field`}
              value={existing}
              onChange={(e) => setExisting(e.currentTarget.value)}
            >
              {fields.map((f) => (
                <option key={f.name} value={f.name}>
                  {f.name} ({f.type})
                </option>
              ))}
            </select>
          </>
        )}
        <label class="form-span check-row">
          <input
            type="checkbox"
            checked={onlySelected}
            disabled={selection.size === 0}
            onChange={(e) => setOnlySelected(e.currentTarget.checked)}
          />
          Only the {selection.size} selected row(s)
        </label>
      </div>
      <ExpressionEditor
        value={expression}
        onChange={setExpression}
        fields={fields}
        placeholder={`round("population" / 1000, 1)`}
        error={error}
        geometry={layer.provider !== "table"}
      />
      <p class="expression-preview" aria-live="polite">
        Preview:{" "}
        {preview &&
          (preview.fid === null ? (
            "the layer has no rows"
          ) : (
            <>
              <strong>{show(preview.value)}</strong> (fid {preview.fid})
            </>
          ))}
      </p>
    </Modal>
  );
}
