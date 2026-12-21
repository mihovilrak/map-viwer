/**
 * Identify results dock: features under the clicked point with their
 * attributes, grouped by layer.
 *
 * @module
 */

import type { IdentifyResult } from "../map/MapController";
import { formatLonLat } from "../map/measure";
import { Icon } from "./Icons";

/** Props of {@link IdentifyPanel}. */
export type IdentifyPanelProps = {
  results: IdentifyResult[];
  lonLat: [number, number] | null;
  onClose: () => void;
};

/**
 * Attribute value as text; missing values read `NULL`.
 *
 * @param value - Attribute value.
 */
export function show(value: unknown): string {
  if (value === null || value === undefined) {
    return "NULL";
  }
  if (typeof value === "object") {
    return JSON.stringify(value);
  }
  return String(value);
}

/** Right-hand dock with identify results. */
export function IdentifyPanel({
  results,
  lonLat,
  onClose,
}: IdentifyPanelProps) {
  return (
    <aside class="panel identify-panel" aria-labelledby="identify-title">
      <header class="panel-header">
        <h2 id="identify-title">
          <Icon name="identify" size={16} /> Identify Results
        </h2>
        <button
          type="button"
          class="icon-button"
          aria-label="Close identify results"
          onClick={onClose}
        >
          <Icon name="close" size={16} />
        </button>
      </header>
      {lonLat && (
        <p class="identify-where">{formatLonLat(lonLat[0], lonLat[1])}</p>
      )}
      <div class="identify-scroll">
        {results.length === 0 ? (
          <p class="hint identify-empty">No features at this location.</p>
        ) : (
          results.map((r, i) => {
            const entries = Object.entries(r.properties);
            return (
              <details
                key={`${r.layerId}-${i}`}
                class="identify-feature"
                open={i < 3}
              >
                <summary>
                  <span class="identify-layer">{r.layerName}</span>
                  <span class="identify-type">{r.geometryType}</span>
                </summary>
                {entries.length === 0 ? (
                  <p class="hint">No attributes.</p>
                ) : (
                  <table class="attr-table">
                    <thead>
                      <tr>
                        <th scope="col">Field</th>
                        <th scope="col">Value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {entries.map(([k, v]) => (
                        <tr key={k}>
                          <th scope="row">{k}</th>
                          <td
                            class={v === null || v === undefined ? "null" : ""}
                          >
                            {show(v)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </details>
            );
          })
        )}
      </div>
    </aside>
  );
}
