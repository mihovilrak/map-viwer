/**
 * Questions of the geometry editor: attributes of a new feature, unsaved
 * changes, merging, and what to do when the server refuses to save.
 *
 * @module
 */

import { useEffect, useId, useState } from "preact/hooks";

import {
  errorMessage,
  getRows,
  type LayerField,
  type LayerMetadata,
  type RowsPage,
} from "../api";
import type { SnapSettings } from "../edit/snapping";
import type { EditDialog, Editing } from "../edit/useEditing";
import { isEditable, PLACEHOLDERS } from "./CellEditor";
import { show } from "./IdentifyPanel";
import { Modal } from "./Modal";
import { SnappingDialog } from "./SnappingDialog";

type NewFeatureProps = {
  /** `null` while they load. */
  fields: LayerField[] | null;
  /**
   * Add the feature.
   *
   * @param values - The filled-in values by field name.
   */
  onAdd: (values: Record<string, string | null>) => void;
  onClose: () => void;
};

/** Attribute form of a feature that was just drawn. */
export function NewFeatureDialog({ fields, onAdd, onClose }: NewFeatureProps) {
  const id = useId();
  const [values, setValues] = useState<Record<string, string>>({});
  const set = (name: string, value: string) =>
    setValues((prev) => ({ ...prev, [name]: value }));
  const editable = fields?.filter(isEditable) ?? [];

  const submit = () =>
    onAdd(
      Object.fromEntries(
        // Untouched and emptied fields stay empty in the database.
        Object.entries(values).filter(([, value]) => value !== ""),
      ),
    );

  return (
    <Modal
      title="New Feature"
      icon="editAdd"
      submitLabel="Add"
      disabled={!fields}
      onSubmit={submit}
      onClose={onClose}
    >
      {!fields && <p class="hint">Loading fields…</p>}
      <div class="form-grid">
        {editable.map((field, i) => {
          const inputId = `${id}-${i}`;
          const value = values[field.name] ?? "";
          return [
            <label key={`${field.name}-label`} for={inputId}>
              {field.name}
            </label>,
            field.kind === "boolean" ? (
              <select
                key={field.name}
                id={inputId}
                value={value}
                onChange={(e) => set(field.name, e.currentTarget.value)}
              >
                <option value="">NULL</option>
                <option value="true">true</option>
                <option value="false">false</option>
              </select>
            ) : (
              <input
                key={field.name}
                id={inputId}
                type="text"
                autocomplete="off"
                placeholder={PLACEHOLDERS[field.kind] ?? "NULL"}
                value={value}
                onInput={(e) => set(field.name, e.currentTarget.value)}
              />
            ),
          ];
        })}
      </div>
    </Modal>
  );
}

/** Attributes shown per feature in the merge dialog. */
const SHOWN_FIELDS = 5;

type MergeProps = {
  layer: LayerMetadata;
  ids: number[];
  onMerge: (keepId: number) => void;
  onClose: () => void;
};

/** Asks which feature's attributes the merged one gets. */
export function MergeDialog({ layer, ids, onMerge, onClose }: MergeProps) {
  const [keep, setKeep] = useState(ids[0]);
  const [page, setPage] = useState<RowsPage | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // New features have no row yet.
    const saved = ids.filter((id) => id > 0);
    if (saved.length === 0) return undefined;
    let current = true;
    getRows(layer.id, {
      filter: null,
      sort: null,
      descending: false,
      selected: saved,
      only_selected: true,
      selected_first: false,
      offset: 0,
      limit: 100,
    })
      .then((result) => {
        if (current) setPage(result);
      })
      .catch((err: unknown) => {
        if (current) setError(errorMessage(err));
      });
    return () => {
      current = false;
    };
  }, [layer.id, ids]);

  const describe = (id: number): string => {
    if (id < 0) return "not saved yet";
    const row = page?.rows.find((r) => r.fid === id);
    if (!page || !row) return "";
    return page.fields
      .map((field, i) => ({ name: field.name, value: row.values[i] }))
      .filter(({ value }) => value !== null && value !== undefined)
      .slice(0, SHOWN_FIELDS)
      .map(({ name, value }) => `${name}: ${show(value)}`)
      .join(", ");
  };

  return (
    <Modal
      title="Merge Features"
      icon="editMerge"
      submitLabel="Merge"
      onSubmit={() => {
        if (keep !== undefined) onMerge(keep);
      }}
      onClose={onClose}
    >
      <p>{ids.length} features become one. Which attributes should it have?</p>
      <div class="merge-list" role="radiogroup" aria-label="Keep attributes of">
        {ids.map((id) => (
          <label key={id}>
            <input
              type="radio"
              name="merge-keep"
              checked={keep === id}
              onChange={() => setKeep(id)}
            />
            <span>
              {id > 0 ? `Feature ${id}` : `New feature ${-id}`}{" "}
              <span class="hint">{describe(id)}</span>
            </span>
          </label>
        ))}
      </div>
      {error && (
        <p class="form-error" role="alert">
          Could not load the attributes: {error}
        </p>
      )}
    </Modal>
  );
}

type ProblemProps = {
  edit: Editing;
  dialog: Extract<EditDialog, { kind: "problem" }>;
};

/** The server refused to save: explain, and offer a way on. */
function ProblemDialog({ edit, dialog }: ProblemProps) {
  const { problem, options, then } = dialog;
  const close = () => edit.setDialog(null);
  const showThem = () => {
    close();
    edit.showFeatures(problem.ids);
  };
  const canShow = problem.ids.length > 0;
  const message = (
    <p class="form-error" role="alert">
      {problem.detail}
    </p>
  );
  if (problem.reason === "rejected") {
    return (
      <Modal
        title="Changes Not Saved"
        icon="alert"
        submitLabel={canShow ? "Show Features" : "OK"}
        onSubmit={canShow ? showThem : close}
        onClose={close}
      >
        {message}
        <p>Nothing was saved. Correct the features and save again.</p>
      </Modal>
    );
  }
  const changed = problem.reason === "changed";
  return (
    <Modal
      title={changed ? "Changed by Someone Else" : "Invalid Geometry"}
      icon="alert"
      danger
      submitLabel={changed ? "Overwrite" : "Save Anyway"}
      extra={
        canShow ? { label: "Show Features", onClick: showThem } : undefined
      }
      onSubmit={() =>
        void edit.save(
          {
            ...options,
            ...(changed ? { overwrite: true } : { allowInvalid: true }),
          },
          then,
        )
      }
      onClose={close}
    >
      {message}
      <p>
        {changed
          ? "Nothing was saved. Overwriting replaces the other person's geometry with yours."
          : "Nothing was saved. Invalid geometries can give wrong results in other programs."}
      </p>
    </Modal>
  );
}

/** Props of {@link EditDialogs}. */
export type EditDialogsProps = {
  edit: Editing;
  /** Layer being edited. */
  layer: LayerMetadata;
  /** All vector layers. */
  vectorLayers: LayerMetadata[];
  snapping: SnapSettings;
  onSnapping: (settings: SnapSettings) => void;
};

/** The dialog that the editor needs now, if any. */
export function EditDialogs(props: EditDialogsProps) {
  const { edit, layer, vectorLayers, snapping, onSnapping } = props;
  const { dialog, setDialog } = edit;
  const close = () => setDialog(null);
  switch (dialog?.kind) {
    case "drawn":
      return (
        <NewFeatureDialog
          fields={edit.fields}
          onAdd={(values) => {
            close();
            edit.editor()?.addDrawn(values);
          }}
          onClose={() => {
            close();
            edit.editor()?.dropDrawn();
          }}
        />
      );
    case "stop": {
      const { next } = dialog;
      const finish = () => {
        close();
        edit.stopNow();
        next?.();
      };
      return (
        <Modal
          title="Unsaved Changes"
          icon="edit"
          submitLabel="Save"
          extra={{ label: "Discard", danger: true, onClick: finish }}
          onSubmit={() => void edit.save({}, finish)}
          onClose={close}
        >
          <p>Save the changes to "{layer.name}" before you stop editing?</p>
        </Modal>
      );
    }
    case "discard":
      return (
        <Modal
          title="Discard Changes"
          icon="discard"
          submitLabel="Discard"
          danger
          onSubmit={edit.discardNow}
          onClose={close}
        >
          <p>
            Discard all changes to "{layer.name}" since the last save? This
            cannot be undone.
          </p>
        </Modal>
      );
    case "merge":
      return (
        <MergeDialog
          layer={layer}
          ids={dialog.ids}
          onMerge={(keepId) => {
            close();
            edit.editor()?.mergeSelected(keepId);
          }}
          onClose={close}
        />
      );
    case "snapping":
      return (
        <SnappingDialog
          settings={snapping}
          layers={vectorLayers}
          tooMany={edit.state?.snapTooMany ?? []}
          onSave={onSnapping}
          onClose={close}
        />
      );
    case "problem":
      return <ProblemDialog edit={edit} dialog={dialog} />;
    default:
      return null;
  }
}
