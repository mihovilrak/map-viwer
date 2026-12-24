/**
 * Snapping settings: what the pointer snaps to, and from how far.
 *
 * @module
 */

import { useState } from "preact/hooks";

import type { LayerMetadata } from "../api";
import { parseNumber } from "../edit/construction";
import {
  SNAP_TYPES,
  type SnapRule,
  type SnapSettings,
  type SnapType,
} from "../edit/snapping";
import { Modal } from "./Modal";

const TYPE_LABELS: Record<SnapType, string> = {
  vertex: "Vertex",
  segment: "Segment",
  midpoint: "Midpoint",
  intersection: "Intersection",
};

/** A rule whose tolerance is still being typed. */
type Draft = Omit<SnapRule, "tolerance"> & { tolerance: string };

const toDraft = (rule: SnapRule): Draft => ({
  ...rule,
  tolerance: String(rule.tolerance),
});

const toleranceOf = ({ tolerance }: Draft): number | null => {
  const value = parseNumber(tolerance);
  return value !== null && value > 0 ? value : null;
};

type RowProps = {
  /** Layer name, or "All layers". */
  name: string;
  draft: Draft;
  tooMany: boolean;
  onChange: (draft: Draft) => void;
};

function RuleRow({ name, draft, tooMany, onChange }: RowProps) {
  return (
    <tr>
      <th scope="row">
        <label>
          <input
            type="checkbox"
            checked={draft.enabled}
            onChange={(e) =>
              onChange({ ...draft, enabled: e.currentTarget.checked })
            }
          />{" "}
          {name}
        </label>
        {tooMany && (
          <p class="hint">Too many features in view: zoom in to snap.</p>
        )}
      </th>
      {SNAP_TYPES.map((type) => (
        <td key={type}>
          <input
            type="checkbox"
            aria-label={`${name}: ${TYPE_LABELS[type]}`}
            disabled={!draft.enabled}
            checked={draft.types.includes(type)}
            onChange={(e) => {
              const { checked } = e.currentTarget;
              onChange({
                ...draft,
                types: SNAP_TYPES.filter((t) =>
                  t === type ? checked : draft.types.includes(t),
                ),
              });
            }}
          />
        </td>
      ))}
      <td class="snap-tolerance">
        <input
          type="text"
          inputMode="decimal"
          aria-label={`${name}: tolerance`}
          aria-invalid={toleranceOf(draft) === null}
          disabled={!draft.enabled}
          value={draft.tolerance}
          onInput={(e) =>
            onChange({ ...draft, tolerance: e.currentTarget.value })
          }
        />
        <select
          aria-label={`${name}: tolerance unit`}
          disabled={!draft.enabled}
          value={draft.unit}
          onChange={(e) =>
            onChange({
              ...draft,
              unit: e.currentTarget.value as SnapRule["unit"],
            })
          }
        >
          <option value="px">pixels</option>
          <option value="m">metres</option>
        </select>
      </td>
    </tr>
  );
}

/** Props of {@link SnappingDialog}. */
export type SnappingDialogProps = {
  settings: SnapSettings;
  /** Vector layers, top one first. */
  layers: LayerMetadata[];
  /** Layers with too many features in view to snap to. */
  tooMany: string[];
  onSave: (settings: SnapSettings) => void;
  onClose: () => void;
};

/** Dialog with the snapping settings. */
export function SnappingDialog(props: SnappingDialogProps) {
  const { settings, layers, tooMany, onSave, onClose } = props;
  const [enabled, setEnabled] = useState(settings.enabled);
  const [topological, setTopological] = useState(settings.topological);
  const [mode, setMode] = useState(settings.mode);
  const [all, setAll] = useState(() => toDraft(settings.all));
  const [rules, setRules] = useState<Record<string, Draft>>(() =>
    Object.fromEntries(
      layers.map((layer) => [
        layer.id,
        toDraft(settings.layers[layer.id] ?? settings.all),
      ]),
    ),
  );
  const used = mode === "all" ? [all] : Object.values(rules);
  const complete = used.every((r) => toleranceOf(r) !== null);

  const submit = () => {
    const finish = (draft: Draft, before: SnapRule): SnapRule => ({
      ...draft,
      tolerance: toleranceOf(draft) ?? before.tolerance,
    });
    onSave({
      enabled,
      topological,
      mode,
      all: finish(all, settings.all),
      // Only existing layers, so rules of removed ones do not pile up.
      layers: Object.fromEntries(
        Object.entries(rules).map(([id, draft]) => [
          id,
          finish(draft, settings.all),
        ]),
      ),
    });
    onClose();
  };

  return (
    <Modal
      title="Snapping Settings"
      icon="magnet"
      submitLabel="OK"
      wide
      disabled={!complete}
      onSubmit={submit}
      onClose={onClose}
    >
      <div class="check-row">
        <label>
          <input
            type="checkbox"
            checked={enabled}
            onChange={(e) => setEnabled(e.currentTarget.checked)}
          />{" "}
          Snapping
        </label>
        <label title="Moving a vertex that features share moves it in all of them">
          <input
            type="checkbox"
            checked={topological}
            onChange={(e) => setTopological(e.currentTarget.checked)}
          />{" "}
          Topological editing
        </label>
      </div>
      <div class="radio-row" role="radiogroup" aria-label="Snap to">
        <label>
          <input
            type="radio"
            name="snap-mode"
            checked={mode === "all"}
            onChange={() => setMode("all")}
          />{" "}
          Same for all visible vector layers
        </label>
        <label>
          <input
            type="radio"
            name="snap-mode"
            checked={mode === "layers"}
            onChange={() => setMode("layers")}
          />{" "}
          Per layer
        </label>
      </div>
      <div class="snap-rules">
        <table>
          <thead>
            <tr>
              <th scope="col">Layer</th>
              {SNAP_TYPES.map((type) => (
                <th scope="col" key={type}>
                  {TYPE_LABELS[type]}
                </th>
              ))}
              <th scope="col">Tolerance</th>
            </tr>
          </thead>
          <tbody>
            {mode === "all" ? (
              <RuleRow
                name="All layers"
                draft={all}
                tooMany={tooMany.length > 0}
                onChange={setAll}
              />
            ) : (
              layers.map((layer) => (
                <RuleRow
                  key={layer.id}
                  name={layer.name}
                  draft={rules[layer.id] ?? all}
                  tooMany={tooMany.includes(layer.id)}
                  onChange={(draft) =>
                    setRules((prev) => ({ ...prev, [layer.id]: draft }))
                  }
                />
              ))
            )}
          </tbody>
        </table>
      </div>
      <p class="hint">Hidden layers are never snapped to.</p>
    </Modal>
  );
}
