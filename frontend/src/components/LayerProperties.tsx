/**
 * Layer properties dialog (Information, Symbology, Labels), modelled on the
 * QGIS layer properties window. Changes preview live with Apply and are
 * kept with OK; Cancel restores the style the dialog opened with.
 *
 * @module
 */

import { useEffect, useRef, useState } from "preact/hooks";

import {
  COLOR_RAMPS,
  type ColorRamp,
  errorMessage,
  type LayerMetadata,
  listFields,
  type RasterLegend,
} from "../api";
import { geometryKind, type LayerStyle } from "../map/symbology";
import { Icon } from "./Icons";
import { RasterLegendRows, Swatch } from "./Swatch";

type Tab = "info" | "symbology" | "labels";

/** Props of {@link LayerProperties}. */
export type LayerPropertiesProps = {
  layer: LayerMetadata;
  style: LayerStyle;
  legend: RasterLegend | null | undefined;
  /** Attribute names seen in the layer's tiles (vector layers). */
  fields: string[];
  /** Apply a style (Apply, OK, or Cancel restoring the original). */
  onApply: (style: LayerStyle) => void;
  onClose: () => void;
};

const fmt = (v: number) => v.toLocaleString("en", { maximumFractionDigits: 2 });

/** Modal layer properties dialog. */
export function LayerProperties(props: LayerPropertiesProps) {
  const { layer, style, legend, fields, onApply, onClose } = props;
  const kind = geometryKind(layer);
  const isRaster = kind === "raster";
  const isTable = kind === "table";
  const [tab, setTab] = useState<Tab>(isTable ? "info" : "symbology");
  // Tables have no tiles to read the fields from.
  const [tableFields, setTableFields] = useState("Loading…");
  const [draft, setDraft] = useState<LayerStyle>(style);
  const original = useRef(style);
  const dialogRef = useRef<HTMLDivElement>(null);

  const set = <K extends keyof LayerStyle>(key: K, value: LayerStyle[K]) =>
    setDraft((d) => ({ ...d, [key]: value }));

  const cancel = () => {
    onApply(original.current);
    onClose();
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        cancel();
      }
    };
    document.addEventListener("keydown", onKey);
    dialogRef.current?.focus();
    return () => document.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!isTable) {
      return undefined;
    }
    let current = true;
    const take = (text: string) => {
      if (current) {
        setTableFields(text);
      }
    };
    listFields(layer.id)
      .then((list) => take(list.map((f) => f.name).join(", ") || "None"))
      .catch((err: unknown) => take(errorMessage(err)));
    return () => {
      current = false;
    };
  }, [isTable, layer.id]);

  const tabs: { id: Tab; label: string; show: boolean }[] = [
    { id: "info", label: "Information", show: true },
    { id: "symbology", label: "Symbology", show: !isTable },
    { id: "labels", label: "Labels", show: !isRaster && !isTable },
  ];

  const bbox = layer.bbox_lonlat;

  return (
    <div
      class="modal-backdrop"
      onPointerDown={(e) => e.target === e.currentTarget && cancel()}
    >
      <div
        ref={dialogRef}
        class="modal properties-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="props-title"
        tabIndex={-1}
      >
        <header class="modal-header">
          <h2 id="props-title">
            <Swatch kind={kind} style={draft} legend={legend} />
            Layer Properties — {layer.name}
          </h2>
          <button
            type="button"
            class="icon-button"
            aria-label="Close"
            onClick={cancel}
          >
            <Icon name="close" />
          </button>
        </header>
        <div class="properties-body">
          <nav
            class="properties-tabs"
            role="tablist"
            aria-orientation="vertical"
          >
            {tabs
              .filter((t) => t.show)
              .map((t) => (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  id={`tab-${t.id}`}
                  aria-selected={tab === t.id}
                  aria-controls={`panel-${t.id}`}
                  class={tab === t.id ? "active" : ""}
                  onClick={() => setTab(t.id)}
                >
                  {t.label}
                </button>
              ))}
          </nav>
          <div
            class="properties-panel"
            role="tabpanel"
            id={`panel-${tab}`}
            aria-labelledby={`tab-${tab}`}
          >
            {tab === "info" && (
              <dl class="info-grid">
                <dt>Name</dt>
                <dd>{layer.name}</dd>
                <dt>Source file</dt>
                <dd>{layer.source ?? "—"}</dd>
                <dt>Type</dt>
                <dd>
                  {isRaster
                    ? "Raster (Cloud Optimized GeoTIFF)"
                    : isTable
                      ? "Table without geometry"
                      : `Vector — ${layer.geom_type ?? "unknown geometry"}`}
                </dd>
                {!isTable && (
                  <>
                    <dt>CRS</dt>
                    <dd>{layer.srid ? `EPSG:${layer.srid}` : "Custom"}</dd>
                    <dt>Extent (WGS 84)</dt>
                    <dd>
                      {bbox
                        ? `${fmt(bbox[0])}, ${fmt(bbox[1])} : ${fmt(bbox[2])}, ${fmt(bbox[3])}`
                        : "—"}
                    </dd>
                  </>
                )}
                {!isRaster && (
                  <>
                    <dt>Fields</dt>
                    <dd>
                      {isTable
                        ? tableFields
                        : fields.length
                          ? fields.join(", ")
                          : "Not loaded yet (pan over the layer)"}
                    </dd>
                  </>
                )}
                <dt>Added</dt>
                <dd>
                  {layer.created_at
                    ? new Date(layer.created_at).toLocaleString()
                    : "—"}
                </dd>
                <dt>Layer id</dt>
                <dd>
                  <code>{layer.id}</code>
                </dd>
              </dl>
            )}

            {tab === "symbology" && (
              <div class="form-grid">
                {isRaster ? (
                  <>
                    <label for="p-ramp">Colour ramp</label>
                    <select
                      id="p-ramp"
                      value={draft.colormap ?? ""}
                      disabled={
                        legend?.kind === "rgb" || legend?.kind === "palette"
                      }
                      onChange={(e) =>
                        set(
                          "colormap",
                          (e.currentTarget.value || null) as ColorRamp | null,
                        )
                      }
                    >
                      <option value="">
                        Default (grey / embedded palette)
                      </option>
                      {COLOR_RAMPS.map((r) => (
                        <option key={r} value={r}>
                          {r}
                        </option>
                      ))}
                    </select>
                    {(legend?.kind === "rgb" || legend?.kind === "palette") && (
                      <p class="hint form-span">
                        {legend.kind === "rgb"
                          ? "RGB rasters are drawn with their own colours."
                          : "This raster has an embedded colour table."}
                      </p>
                    )}
                    {legend && (
                      <div class="form-span legend-preview">
                        <RasterLegendRows legend={legend} />
                        {draft.colormap !== style.colormap && (
                          <p class="hint">
                            Press Apply to preview the new ramp.
                          </p>
                        )}
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    {kind !== "line" && (
                      <>
                        <label for="p-fill">Fill colour</label>
                        <input
                          id="p-fill"
                          type="color"
                          value={draft.fill}
                          onInput={(e) => set("fill", e.currentTarget.value)}
                        />
                      </>
                    )}
                    {kind === "polygon" && (
                      <>
                        <label for="p-fill-op">Fill opacity</label>
                        <Range
                          id="p-fill-op"
                          value={draft.fillOpacity}
                          onChange={(v) => set("fillOpacity", v)}
                        />
                      </>
                    )}
                    <label for="p-stroke">
                      {kind === "line" ? "Line colour" : "Stroke colour"}
                    </label>
                    <input
                      id="p-stroke"
                      type="color"
                      value={draft.stroke}
                      onInput={(e) => set("stroke", e.currentTarget.value)}
                    />
                    <label for="p-width">
                      {kind === "line" ? "Line width" : "Stroke width"}
                    </label>
                    <NumberInput
                      id="p-width"
                      value={draft.strokeWidth}
                      min={0}
                      max={20}
                      step={0.5}
                      unit="px"
                      onChange={(v) => set("strokeWidth", v)}
                    />
                    {kind === "point" && (
                      <>
                        <label for="p-size">Marker size</label>
                        <NumberInput
                          id="p-size"
                          value={draft.pointSize}
                          min={1}
                          max={30}
                          step={1}
                          unit="px"
                          onChange={(v) => set("pointSize", v)}
                        />
                      </>
                    )}
                  </>
                )}
                <label for="p-opacity">Layer opacity</label>
                <Range
                  id="p-opacity"
                  value={draft.opacity}
                  onChange={(v) => set("opacity", v)}
                />
              </div>
            )}

            {tab === "labels" && (
              <div class="form-grid">
                <label for="p-label">Label with</label>
                <select
                  id="p-label"
                  value={draft.labelField ?? ""}
                  onChange={(e) =>
                    set("labelField", e.currentTarget.value || null)
                  }
                >
                  <option value="">No labels</option>
                  {fields.map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                  {draft.labelField && !fields.includes(draft.labelField) && (
                    <option value={draft.labelField}>{draft.labelField}</option>
                  )}
                </select>
                {fields.length === 0 && (
                  <p class="hint form-span">
                    Attribute names appear once the layer's tiles have loaded on
                    the map.
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
        <footer class="modal-footer">
          <button type="button" class="button" onClick={cancel}>
            Cancel
          </button>
          {!isTable && (
            <button type="button" class="button" onClick={() => onApply(draft)}>
              Apply
            </button>
          )}
          <button
            type="button"
            class="button button-primary"
            onClick={() => {
              onApply(draft);
              onClose();
            }}
          >
            OK
          </button>
        </footer>
      </div>
    </div>
  );
}

type RangeProps = { id: string; value: number; onChange: (v: number) => void };

/** 0-100 % slider for a 0-1 value. */
function Range({ id, value, onChange }: RangeProps) {
  return (
    <div class="range">
      <input
        id={id}
        type="range"
        min={0}
        max={100}
        value={Math.round(value * 100)}
        onInput={(e) => onChange(Number(e.currentTarget.value) / 100)}
      />
      <output for={id}>{Math.round(value * 100)} %</output>
    </div>
  );
}

type NumberInputProps = {
  id: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  onChange: (v: number) => void;
};

function NumberInput({
  id,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: NumberInputProps) {
  return (
    <div class="number-input">
      <input
        id={id}
        type="number"
        min={min}
        max={max}
        step={step}
        value={value}
        onInput={(e) => {
          const v = Number(e.currentTarget.value);
          if (Number.isFinite(v)) {
            onChange(Math.min(max, Math.max(min, v)));
          }
        }}
      />
      <span>{unit}</span>
    </div>
  );
}
