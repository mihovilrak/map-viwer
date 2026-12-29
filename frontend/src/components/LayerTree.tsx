/**
 * Layers panel in the style of a desktop GIS (QGIS, ArcGIS Pro).
 *
 * - One row per layer: expander, visibility checkbox, symbology swatch, name
 * - Raster layers expand into legend rows (classes or a colour ramp)
 * - Drag rows to change the drawing order; the top row is drawn on top
 * - Right-click for a context menu, double-click for properties
 * - Keyboard: arrows select, Space toggles, Enter opens properties,
 *   Delete removes
 * - Tables without geometry have no symbol, checkbox or zoom; double-click
 *   and Enter open their rows
 * - A basemap group with one radio button per basemap
 *
 * @module
 */

import type { TargetedDragEvent, TargetedKeyboardEvent } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";

import type { LayerMetadata, RasterLegend } from "../api";
import { BASEMAPS } from "../map/basemaps";
import { geometryKind, type LayerStyle } from "../map/symbology";
import { Icon, type IconName } from "./Icons";
import { ToolButton } from "./ToolButton";
import { RasterLegendRows, Swatch } from "./Swatch";

/** Where a layer is moved to. */
export type MoveTarget = "top" | "bottom" | "up" | "down";

/** Props of {@link LayerTree}. */
export type LayerTreeProps = {
  /** Layers in tree order, top (drawn last) first. */
  layers: LayerMetadata[];
  styles: Record<string, LayerStyle>;
  legends: Record<string, RasterLegend | null | undefined>;
  expanded: ReadonlySet<string>;
  selectedId: string | null;
  basemap: string;
  onSelect: (id: string | null) => void;
  onToggleVisible: (id: string) => void;
  onToggleExpanded: (id: string) => void;
  onExpandAll: (expand: boolean) => void;
  /** Move `id` next to `targetId`. */
  onDrop: (id: string, targetId: string, after: boolean) => void;
  onMove: (id: string, to: MoveTarget) => void;
  onZoomTo: (id: string) => void;
  onProperties: (id: string) => void;
  /** Open the attribute table (vector layers). */
  onOpenTable: (id: string) => void;
  /** Layer whose geometry is being edited. */
  editingId: string | null;
  /** Start or stop editing the geometry of a vector layer. */
  onToggleEditing: (id: string) => void;
  onRemove: (id: string) => void;
  onBasemap: (id: string) => void;
  onAdd: () => void;
};

type Menu = { id: string; x: number; y: number };
type DropHint = { id: string; after: boolean };

const BASEMAP_GROUP = "__basemaps";

/** Short description of a layer for its tooltip. */
function describe(layer: LayerMetadata): string {
  const kind =
    layer.provider === "cog"
      ? "Raster"
      : layer.provider === "table"
        ? "Table"
        : (layer.geom_type ?? "Vector");
  return `${layer.name}\n${kind} · ${layer.source}`;
}

/** The layers panel. */
export function LayerTree(props: LayerTreeProps) {
  const {
    layers,
    styles,
    legends,
    expanded,
    selectedId,
    basemap,
    onSelect,
    onToggleVisible,
    onToggleExpanded,
    onExpandAll,
    onDrop,
    onMove,
    onZoomTo,
    onProperties,
    onOpenTable,
    editingId,
    onToggleEditing,
    onRemove,
    onBasemap,
    onAdd,
  } = props;
  const [menu, setMenu] = useState<Menu | null>(null);
  const [dragId, setDragId] = useState<string | null>(null);
  const [hint, setHint] = useState<DropHint | null>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const treeRef = useRef<HTMLUListElement>(null);

  useEffect(() => {
    if (!menu) {
      return undefined;
    }
    const close = (event: Event) => {
      if (
        event instanceof KeyboardEvent
          ? event.key === "Escape"
          : !menuRef.current?.contains(event.target as Node)
      ) {
        setMenu(null);
      }
    };
    const closeNow = () => setMenu(null);
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    window.addEventListener("resize", closeNow);
    window.addEventListener("blur", closeNow);
    menuRef.current?.querySelector("button")?.focus();
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
      window.removeEventListener("resize", closeNow);
      window.removeEventListener("blur", closeNow);
    };
  }, [menu]);

  /** Rows of a table, properties of other layers. */
  const openLayer = (layer: LayerMetadata) => {
    if (layer.provider === "table") {
      onOpenTable(layer.id);
    } else {
      onProperties(layer.id);
    }
  };

  const focusRow = (id: string) => {
    treeRef.current
      ?.querySelector<HTMLElement>(`[data-layer-id="${CSS.escape(id)}"]`)
      ?.focus();
  };

  const onRowKeyDown = (
    event: TargetedKeyboardEvent<HTMLElement>,
    layer: LayerMetadata,
    index: number,
  ) => {
    const select = (i: number) => {
      const next = layers[i];
      if (next) {
        onSelect(next.id);
        focusRow(next.id);
      }
    };
    switch (event.key) {
      case "ArrowDown":
        if (event.altKey) {
          onMove(layer.id, "down");
        } else {
          select(index + 1);
        }
        break;
      case "ArrowUp":
        if (event.altKey) {
          onMove(layer.id, "up");
        } else {
          select(index - 1);
        }
        break;
      case "ArrowRight":
        if (geometryKind(layer) === "raster" && !expanded.has(layer.id)) {
          onToggleExpanded(layer.id);
        }
        break;
      case "ArrowLeft":
        if (expanded.has(layer.id)) {
          onToggleExpanded(layer.id);
        }
        break;
      case " ":
        if (layer.provider !== "table") {
          onToggleVisible(layer.id);
        }
        break;
      case "Enter":
        openLayer(layer);
        break;
      case "Delete":
        onRemove(layer.id);
        break;
      case "ContextMenu": {
        const rect = event.currentTarget.getBoundingClientRect();
        setMenu({ id: layer.id, x: rect.left + 24, y: rect.bottom });
        break;
      }
      default:
        return;
    }
    event.preventDefault();
  };

  const onDragOver = (event: TargetedDragEvent<HTMLElement>, id: string) => {
    if (!dragId) {
      return;
    }
    event.preventDefault();
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = "move";
    }
    const rect = event.currentTarget.getBoundingClientRect();
    const after = event.clientY > rect.top + rect.height / 2;
    if (hint?.id !== id || hint.after !== after) {
      setHint({ id, after });
    }
  };

  const endDrag = () => {
    setDragId(null);
    setHint(null);
  };

  const menuLayer = menu ? layers.find((l) => l.id === menu.id) : undefined;
  const selectedLayer = layers.find((l) => l.id === selectedId);
  const menuIndex = menuLayer ? layers.indexOf(menuLayer) : -1;
  const runMenu = (action: () => void) => () => {
    setMenu(null);
    action();
  };
  const basemapOpen = expanded.has(BASEMAP_GROUP);
  const anyExpandable = layers.some((l) => geometryKind(l) === "raster");

  return (
    <section class="panel layers-panel" aria-labelledby="layers-title">
      <header class="panel-header">
        <h2 id="layers-title">
          <Icon name="layers" size={16} /> Layers
        </h2>
        <span class="panel-count">{layers.length}</span>
      </header>
      <div class="panel-toolbar" role="toolbar" aria-label="Layer tools">
        <ToolButton icon="addLayer" label="Add layer…" onClick={onAdd} />
        <span class="toolbar-separator" />
        <ToolButton
          icon="zoomLayer"
          label="Zoom to layer"
          disabled={!selectedLayer || selectedLayer.provider === "table"}
          onClick={() => selectedId && onZoomTo(selectedId)}
        />
        <ToolButton
          icon="properties"
          label="Layer properties…"
          disabled={!selectedId}
          onClick={() => selectedId && onProperties(selectedId)}
        />
        <ToolButton
          icon="table"
          label="Open attribute table (F6)"
          disabled={!selectedLayer || selectedLayer.provider === "cog"}
          onClick={() => selectedId && onOpenTable(selectedId)}
        />
        <span class="toolbar-separator" />
        <ToolButton
          icon="expand"
          label="Expand all"
          disabled={!anyExpandable}
          onClick={() => onExpandAll(true)}
        />
        <ToolButton
          icon="collapse"
          label="Collapse all"
          disabled={!anyExpandable}
          onClick={() => onExpandAll(false)}
        />
        <span class="toolbar-spacer" />
        <ToolButton
          icon="edit"
          label="Toggle editing"
          disabled={selectedLayer?.provider !== "postgis"}
          pressed={!!editingId && editingId === selectedId}
          onClick={() => selectedId && onToggleEditing(selectedId)}
        />
        <ToolButton
          icon="trash"
          label="Remove layer…"
          disabled={!selectedId || selectedId === editingId}
          onClick={() => selectedId && onRemove(selectedId)}
        />
      </div>

      <div
        class="tree-scroll"
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            onSelect(null);
          }
        }}
      >
        {layers.length === 0 ? (
          <div class="tree-empty">
            <p>No layers yet.</p>
            <button type="button" class="button button-primary" onClick={onAdd}>
              <Icon name="addLayer" size={16} /> Add layer
            </button>
            <p class="hint">
              GeoJSON, GeoPackage, zipped Shapefile, KML, GeoTIFF, CSV, Excel…
            </p>
          </div>
        ) : (
          <ul class="tree" role="tree" aria-label="Map layers" ref={treeRef}>
            {layers.map((layer, index) => {
              const style = styles[layer.id];
              if (!style) {
                return null;
              }
              const kind = geometryKind(layer);
              const legend = legends[layer.id];
              const isOpen = expanded.has(layer.id);
              const selected = layer.id === selectedId;
              const expandable = kind === "raster";
              const classes = [
                "tree-row",
                selected && "selected",
                !style.visible && kind !== "table" && "hidden-layer",
                dragId === layer.id && "dragging",
                hint?.id === layer.id &&
                  (hint.after ? "drop-after" : "drop-before"),
              ]
                .filter(Boolean)
                .join(" ");
              return (
                <li
                  key={layer.id}
                  role="treeitem"
                  aria-selected={selected}
                  aria-expanded={expandable ? isOpen : undefined}
                  aria-label={layer.name}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    onSelect(layer.id);
                    setMenu({ id: layer.id, x: e.clientX, y: e.clientY });
                  }}
                >
                  <div
                    class={classes}
                    data-layer-id={layer.id}
                    tabIndex={selected || (!selectedId && index === 0) ? 0 : -1}
                    title={describe(layer)}
                    draggable
                    onClick={() => onSelect(layer.id)}
                    onDblClick={() => openLayer(layer)}
                    onKeyDown={(e) => onRowKeyDown(e, layer, index)}
                    onDragStart={(e) => {
                      setDragId(layer.id);
                      e.dataTransfer?.setData("text/plain", layer.id);
                      if (e.dataTransfer) {
                        e.dataTransfer.effectAllowed = "move";
                      }
                    }}
                    onDragOver={(e) => onDragOver(e, layer.id)}
                    onDragLeave={(e) => {
                      if (!e.currentTarget.contains(e.relatedTarget as Node)) {
                        setHint(null);
                      }
                    }}
                    onDrop={(e) => {
                      e.preventDefault();
                      if (dragId && dragId !== layer.id && hint) {
                        onDrop(dragId, layer.id, hint.after);
                      }
                      endDrag();
                    }}
                    onDragEnd={endDrag}
                  >
                    {expandable ? (
                      <button
                        type="button"
                        class={`tree-caret${isOpen ? " open" : ""}`}
                        aria-label={
                          isOpen ? "Collapse legend" : "Expand legend"
                        }
                        tabIndex={-1}
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleExpanded(layer.id);
                        }}
                      >
                        <Icon name="caret" size={14} />
                      </button>
                    ) : (
                      <span class="tree-caret-spacer" />
                    )}
                    {kind === "table" ? (
                      <>
                        <span class="tree-check-spacer" />
                        <Icon name="table" size={16} class="tree-group-icon" />
                      </>
                    ) : (
                      <>
                        <input
                          type="checkbox"
                          class="tree-check"
                          checked={style.visible}
                          tabIndex={-1}
                          aria-label={`Show ${layer.name}`}
                          onClick={(e) => e.stopPropagation()}
                          onChange={() => onToggleVisible(layer.id)}
                        />
                        <Swatch kind={kind} style={style} legend={legend} />
                      </>
                    )}
                    <span class="tree-name">{layer.name}</span>
                    {layer.id === editingId && (
                      <span class="tree-editing" title="Being edited">
                        <Icon name="edit" size={14} />
                      </span>
                    )}
                  </div>
                  {expandable && isOpen && (
                    <div class="tree-legend">
                      {legend ? (
                        <RasterLegendRows legend={legend} />
                      ) : legend === null ? (
                        <span class="hint">No legend</span>
                      ) : (
                        <span class="hint">Loading legend…</span>
                      )}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}

        <ul class="tree tree-basemaps" role="tree" aria-label="Basemaps">
          <li role="treeitem" aria-expanded={basemapOpen} aria-selected={false}>
            <div
              class="tree-row tree-group"
              onClick={() => onToggleExpanded(BASEMAP_GROUP)}
            >
              <button
                type="button"
                class={`tree-caret${basemapOpen ? " open" : ""}`}
                aria-label={
                  basemapOpen ? "Collapse basemaps" : "Expand basemaps"
                }
              >
                <Icon name="caret" size={14} />
              </button>
              <Icon name="map" size={16} class="tree-group-icon" />
              <span class="tree-name">Basemap</span>
              <span class="tree-meta">
                {BASEMAPS.find((b) => b.id === basemap)?.title ?? ""}
              </span>
            </div>
            {basemapOpen && (
              <ul role="radiogroup" aria-label="Basemap" class="basemap-list">
                {BASEMAPS.map((b) => (
                  <li key={b.id}>
                    <label class="tree-row basemap-row">
                      <input
                        type="radio"
                        name="basemap"
                        value={b.id}
                        checked={basemap === b.id}
                        onChange={() => onBasemap(b.id)}
                      />
                      <span class="tree-name">{b.title}</span>
                    </label>
                  </li>
                ))}
              </ul>
            )}
          </li>
        </ul>
      </div>

      {menu && menuLayer && (
        <div
          ref={menuRef}
          class="context-menu"
          role="menu"
          aria-label={`${menuLayer.name} actions`}
          style={{
            left: `${Math.min(menu.x, window.innerWidth - 220)}px`,
            top: `${Math.min(menu.y, window.innerHeight - 300)}px`,
          }}
        >
          {menuLayer.provider !== "table" && (
            <MenuItem
              icon="zoomLayer"
              label="Zoom to Layer"
              onClick={runMenu(() => onZoomTo(menu.id))}
            />
          )}
          {menuLayer.provider !== "cog" && (
            <MenuItem
              icon="table"
              label="Open Attribute Table"
              onClick={runMenu(() => onOpenTable(menu.id))}
            />
          )}
          {menuLayer.provider === "postgis" && (
            <MenuItem
              icon="edit"
              label={menu.id === editingId ? "Stop Editing" : "Edit Geometry"}
              onClick={runMenu(() => onToggleEditing(menu.id))}
            />
          )}
          <MenuItem
            icon="properties"
            label="Properties…"
            onClick={runMenu(() => onProperties(menu.id))}
          />
          <hr />
          <MenuItem
            icon="moveTop"
            label="Move to Top"
            disabled={menuIndex === 0}
            onClick={runMenu(() => onMove(menu.id, "top"))}
          />
          <MenuItem
            icon="moveBottom"
            label="Move to Bottom"
            disabled={menuIndex === layers.length - 1}
            onClick={runMenu(() => onMove(menu.id, "bottom"))}
          />
          <hr />
          <MenuItem
            icon="trash"
            label="Remove Layer…"
            danger
            disabled={menu.id === editingId}
            onClick={runMenu(() => onRemove(menu.id))}
          />
        </div>
      )}
    </section>
  );
}

type MenuItemProps = {
  icon: IconName;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  danger?: boolean;
};

function MenuItem({ icon, label, onClick, disabled, danger }: MenuItemProps) {
  return (
    <button
      type="button"
      role="menuitem"
      class={danger ? "menu-item danger" : "menu-item"}
      disabled={disabled}
      onClick={onClick}
    >
      <Icon name={icon} size={16} />
      {label}
    </button>
  );
}
