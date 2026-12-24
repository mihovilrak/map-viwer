/**
 * Dialog that creates an empty vector layer.
 *
 * @module
 */

import { useId, useRef, useState } from "preact/hooks";

import {
  createLayer,
  errorMessage,
  type FieldType,
  type LayerMetadata,
  type NewGeometryType,
} from "../api";
import { TypeSelect } from "./FieldDialogs";
import { Icon } from "./Icons";
import { Modal } from "./Modal";

const GEOMETRY_TYPES: { value: NewGeometryType; label: string }[] = [
  { value: "Point", label: "Points" },
  { value: "LineString", label: "Lines" },
  { value: "Polygon", label: "Polygons" },
];

type FieldRow = { key: number; name: string; type: FieldType };

/** Props of {@link NewLayerDialog}. */
export type NewLayerDialogProps = {
  onCreated: (layer: LayerMetadata) => void;
  onClose: () => void;
};

/** Choose a name, a geometry type and fields for a new layer. */
export function NewLayerDialog({ onCreated, onClose }: NewLayerDialogProps) {
  const id = useId();
  const [name, setName] = useState("");
  const [geometry, setGeometry] = useState<NewGeometryType>("Polygon");
  const [fields, setFields] = useState<FieldRow[]>([
    { key: 0, name: "name", type: "text" },
  ]);
  const nextKeyRef = useRef(1);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const change = (key: number, update: Partial<FieldRow>) =>
    setFields((prev) =>
      prev.map((f) => (f.key === key ? { ...f, ...update } : f)),
    );

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const layer = await createLayer({
        name: name.trim(),
        geometry_type: geometry,
        fields: fields.map((f) => ({ name: f.name.trim(), type: f.type })),
      });
      onCreated(layer);
      onClose();
    } catch (err: unknown) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      title="New Layer"
      icon="newLayer"
      submitLabel="Create"
      busy={busy}
      disabled={!name.trim() || fields.some((f) => !f.name.trim())}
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
          onInput={(e) => setName(e.currentTarget.value)}
        />
        <label for={`${id}-geometry`}>Geometry</label>
        <select
          id={`${id}-geometry`}
          value={geometry}
          onChange={(e) =>
            setGeometry(e.currentTarget.value as NewGeometryType)
          }
        >
          {GEOMETRY_TYPES.map((t) => (
            <option key={t.value} value={t.value}>
              {t.label}
            </option>
          ))}
        </select>
      </div>
      <fieldset class="new-fields">
        <legend>Fields</legend>
        {fields.map((field, i) => (
          <div class="new-field" key={field.key}>
            <input
              type="text"
              autocomplete="off"
              aria-label={`Name of field ${i + 1}`}
              value={field.name}
              onInput={(e) =>
                change(field.key, { name: e.currentTarget.value })
              }
            />
            <TypeSelect
              id={`${id}-type-${field.key}`}
              label={`Type of field ${i + 1}`}
              value={field.type}
              onChange={(type) => change(field.key, { type })}
            />
            <button
              type="button"
              class="icon-button"
              aria-label={`Remove field ${i + 1}`}
              onClick={() =>
                setFields((prev) => prev.filter((f) => f.key !== field.key))
              }
            >
              <Icon name="close" size={16} />
            </button>
          </div>
        ))}
        <button
          type="button"
          class="button"
          onClick={() => {
            const key = nextKeyRef.current++;
            setFields((prev) => [...prev, { key, name: "", type: "text" }]);
          }}
        >
          Add Field
        </button>
      </fieldset>
      {error && (
        <p class="form-error" role="alert">
          {error}
        </p>
      )}
    </Modal>
  );
}
