/**
 * The Map Viewer application: a desktop-GIS style layout around an
 * OpenLayers map.
 *
 * - Header with the map toolbar (navigation, identify, measure)
 * - Left dock: QGIS-like layer tree with symbology swatches, legends,
 *   drag-and-drop ordering and a basemap switcher
 * - Right docks: tools and identify results
 * - Bottom dock: attribute table of a vector layer
 * - Bottom status bar: coordinates, editable scale, zoom, CRS
 *
 * Layer order, styles, the basemap and the view are kept in
 * `localStorage`.
 *
 * @module
 */

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "preact/hooks";

import {
  deleteLayer,
  errorMessage,
  getLegend,
  getPixelValues,
  listLayers,
  type LayerMetadata,
  type RasterLegend,
} from "./api";
import { AttributeTable } from "./components/AttributeTable";
import { ConstructionPanel } from "./components/ConstructionPanel";
import { EditDialogs } from "./components/EditDialogs";
import { EditToolbar } from "./components/EditToolbar";
import type { Rename } from "./components/FieldDialogs";
import { Icon } from "./components/Icons";
import { IdentifyPanel } from "./components/IdentifyPanel";
import { LayerProperties } from "./components/LayerProperties";
import { LayerTree, type MoveTarget } from "./components/LayerTree";
import { MapToolbar, TOOL_KEYS } from "./components/MapToolbar";
import { NewLayerDialog } from "./components/NewLayerDialog";
import { StatusBar } from "./components/StatusBar";
import { ToolDialog } from "./components/ToolDialog";
import { ToolsPanel } from "./components/ToolsPanel";
import { UploadDialog } from "./components/UploadDialog";
import { useEditing } from "./edit/useEditing";
import {
  MapController,
  type IdentifyResult,
  type Tool,
  type ViewInfo,
} from "./map/MapController";
import {
  defaultStyle,
  geometryKind,
  loadState,
  saveState,
  type LayerStyle,
  type SavedState,
} from "./map/symbology";
import { failedItems, startDownload } from "./tools/runs";
import { type RunRecord, useTools } from "./tools/useTools";
import { runFileUrl } from "./toolsApi";
import { toast } from "./toast";

export type { LayerMetadata } from "./api";

/** Tree id of the basemap group (expanded by default). */
const BASEMAP_GROUP = "__basemaps";

/** Selection of layers without selected features. */
const NO_FEATURES: ReadonlySet<number> = new Set();

type Identify = { results: IdentifyResult[]; lonLat: [number, number] };

/**
 * New tree order: kept ids stay where they were, new layers go on top
 * (newest first, as layers are listed oldest first).
 *
 * @param current - Current order, top first.
 * @param layers - Layers from the backend, oldest first.
 */
export function reconcileOrder(
  current: string[],
  layers: LayerMetadata[],
): string[] {
  const ids = new Set(layers.map((l) => l.id));
  const kept = current.filter((id) => ids.has(id));
  const keptSet = new Set(kept);
  const fresh = layers
    .filter((l) => !keptSet.has(l.id))
    .map((l) => l.id)
    .reverse();
  return [...fresh, ...kept];
}

/**
 * Move `id` within `order`.
 *
 * @param order - Layer ids, top first.
 * @param id - Layer to move.
 * @param to - Where to.
 */
export function moveInOrder(
  order: string[],
  id: string,
  to: MoveTarget,
): string[] {
  const index = order.indexOf(id);
  if (index < 0) {
    return order;
  }
  const rest = order.filter((x) => x !== id);
  const target =
    to === "top"
      ? 0
      : to === "bottom"
        ? rest.length
        : to === "up"
          ? Math.max(0, index - 1)
          : Math.min(rest.length, index + 1);
  rest.splice(target, 0, id);
  return rest;
}

/**
 * Put `id` before or after `targetId`.
 *
 * @param order - Layer ids, top first.
 * @param id - Dragged layer.
 * @param targetId - Layer it was dropped on.
 * @param after - Drop below the target instead of above.
 */
export function dropInOrder(
  order: string[],
  id: string,
  targetId: string,
  after: boolean,
): string[] {
  if (id === targetId || !order.includes(id)) {
    return order;
  }
  const rest = order.filter((x) => x !== id);
  const index = rest.indexOf(targetId);
  if (index < 0) {
    return order;
  }
  rest.splice(after ? index + 1 : index, 0, id);
  return rest;
}

/**
 * Union of the layers' EPSG:3857 extents, or `null` when none has one.
 *
 * @param layers - Layers to cover.
 */
export function unionExtent(layers: LayerMetadata[]): number[] | null {
  const boxes = layers.map((l) => l.bbox).filter((b) => !!b);
  if (boxes.length === 0) {
    return null;
  }
  return [
    Math.min(...boxes.map((b) => b[0])),
    Math.min(...boxes.map((b) => b[1])),
    Math.max(...boxes.map((b) => b[2])),
    Math.max(...boxes.map((b) => b[3])),
  ];
}

/**
 * Identify results for the visible raster layers under a point, top first.
 * Layers whose request fails, or that have no pixel there, are left out.
 *
 * @param layers - Rasters to query, in tree order.
 * @param lonLat - The clicked point in WGS84.
 */
export async function identifyRasters(
  layers: LayerMetadata[],
  [lon, lat]: [number, number],
): Promise<IdentifyResult[]> {
  const hits = layers.filter((l) => {
    const b = l.bbox_lonlat;
    return (
      l.provider === "cog" &&
      (!b || (lon >= b[0] && lon <= b[2] && lat >= b[1] && lat <= b[3]))
    );
  });
  const settled = await Promise.allSettled(
    hits.map((l) => getPixelValues(l.id, lon, lat)),
  );
  return hits.flatMap((layer, i) => {
    const outcome = settled[i];
    if (outcome?.status !== "fulfilled" || outcome.value.length === 0) {
      return [];
    }
    const values = outcome.value;
    const properties: Record<string, unknown> = {};
    for (const v of values) {
      const field = values.length > 1 ? `Band ${v.band}` : "Value";
      properties[field] = v.value;
      if (v.label) {
        properties[values.length > 1 ? `${field} class` : "Class"] = v.label;
      }
    }
    return [
      {
        layerId: layer.id,
        layerName: layer.name,
        geometryType: "Raster",
        properties,
      },
    ];
  });
}

const isTyping = (target: EventTarget | null): boolean =>
  target instanceof HTMLElement &&
  (target.isContentEditable ||
    ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName));

/**
 * Main application component.
 *
 * @public
 */
function App() {
  const [saved] = useState<SavedState>(loadState);
  const mapElRef = useRef<HTMLDivElement>(null);
  const controllerRef = useRef<MapController | null>(null);

  const [layers, setLayers] = useState<LayerMetadata[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [order, setOrder] = useState<string[]>(saved.order);
  const [styles, setStyles] = useState<Record<string, LayerStyle>>(
    saved.styles,
  );
  const [legends, setLegends] = useState<Record<string, RasterLegend | null>>(
    {},
  );
  const [fields, setFields] = useState<Record<string, string[]>>({});
  const [expanded, setExpanded] = useState<Set<string>>(
    () => new Set([BASEMAP_GROUP]),
  );
  const [selected, setSelected] = useState<string | null>(null);
  const [basemap, setBasemap] = useState(saved.basemap);
  const [tool, setTool] = useState<Tool>("pan");
  const [view, setView] = useState<ViewInfo>({
    zoom: saved.view?.zoom ?? 5,
    scale: 0,
    canBack: false,
    canForward: false,
  });
  const [pointer, setPointer] = useState<[number, number] | null>(null);
  const [identify, setIdentify] = useState<Identify | null>(null);
  const [measurement, setMeasurement] = useState<string | null>(null);
  const [propertiesId, setPropertiesId] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [newLayerOpen, setNewLayerOpen] = useState(false);
  const [snapping, setSnapping] = useState(saved.snapping);
  const [tableId, setTableId] = useState<string | null>(null);
  const [tableHeight, setTableHeight] = useState(280);
  // Selected features (fids) by layer id.
  const [selections, setSelections] = useState<
    Record<string, ReadonlySet<number>>
  >({});

  // Latest persisted state, for saving the view from map callbacks.
  const persistedRef = useRef({ styles, order, basemap, snapping });
  // Colour ramp each raster legend was fetched for.
  const legendKeysRef = useRef<Record<string, string>>({});
  // Layers and their state, for map callbacks.
  const layerStateRef = useRef({ layers, order, styles });
  // Number of the latest identify click; older raster answers are dropped.
  const identifySeqRef = useRef(0);
  // Raster layers already seen (their legend starts expanded once).
  const seenRastersRef = useRef(new Set<string>());

  /** Take over a layer whose fields or values were changed. */
  const onDataChanged = (
    layer: LayerMetadata,
    deleted: string[],
    renamed?: Rename,
  ) => {
    const { id } = layer;
    setLayers((cur) => cur.map((l) => (l.id === id ? layer : l)));
    // Read again from the new tiles.
    setFields((cur) => {
      const next = { ...cur };
      delete next[id];
      return next;
    });
    setStyles((cur) => {
      const style = cur[id];
      if (!style?.labelField) {
        return cur;
      }
      if (deleted.includes(style.labelField)) {
        return { ...cur, [id]: { ...style, labelField: null } };
      }
      return renamed?.from === style.labelField
        ? { ...cur, [id]: { ...style, labelField: renamed.to } }
        : cur;
    });
    // Identify results show the old values.
    if (identify?.results.some((r) => r.layerId === id)) {
      identifySeqRef.current++;
      setIdentify(null);
      controllerRef.current?.clearHighlight();
    }
  };

  const snapLayers = useMemo(
    () =>
      layers.filter((l) => l.provider === "postgis" && !!styles[l.id]?.visible),
    [layers, styles],
  );
  const edit = useEditing({
    controller: controllerRef,
    snapLayers,
    snapping,
    onSnapping: setSnapping,
    tool,
    onTool: setTool,
    selections,
    onSelection: (id, ids) => setSelections((cur) => ({ ...cur, [id]: ids })),
    onSaved: (layer) => onDataChanged(layer, []),
  });
  const { callbacks: editCallbacks } = edit;
  const editedId = edit.state?.layerId ?? null;

  // ------------------------------------------------------------------ map

  useEffect(() => {
    if (!mapElRef.current) {
      return undefined;
    }
    const map = new MapController(
      mapElRef.current,
      {
        onPointer: setPointer,
        onView: (info) => {
          setView(info);
          saveState({ ...persistedRef.current, view: map.getView() });
        },
        onIdentify: (results, lonLat) => {
          setIdentify({ results, lonLat });
          const seq = ++identifySeqRef.current;
          const { layers: all, order: ids, styles: st } = layerStateRef.current;
          const byId = new Map(all.map((l) => [l.id, l]));
          const visible = ids
            .map((id) => byId.get(id))
            .filter((l): l is LayerMetadata => !!l && !!st[l.id]?.visible);
          void identifyRasters(visible, lonLat).then((rasters) => {
            if (rasters.length > 0 && seq === identifySeqRef.current) {
              setIdentify((cur) =>
                cur ? { ...cur, results: [...cur.results, ...rasters] } : cur,
              );
            }
          });
        },
        onMeasure: setMeasurement,
        onFields: (id, names) => setFields((cur) => ({ ...cur, [id]: names })),
        edit: editCallbacks,
      },
      saved.view,
    );
    controllerRef.current = map;
    return () => {
      map.dispose();
      controllerRef.current = null;
    };
  }, [saved, editCallbacks]);

  useEffect(() => {
    controllerRef.current?.setBasemap(basemap);
  }, [basemap]);

  useEffect(() => {
    controllerRef.current?.setTool(tool);
  }, [tool]);

  useEffect(() => {
    controllerRef.current?.sync(layers, order, styles);
  }, [layers, order, styles]);

  useEffect(() => {
    for (const layer of layers) {
      controllerRef.current?.setSelection(
        layer.id,
        selections[layer.id] ?? NO_FEATURES,
      );
    }
  }, [layers, selections]);

  useLayoutEffect(() => {
    layerStateRef.current = { layers, order, styles };
  }, [layers, order, styles]);

  useEffect(() => {
    persistedRef.current = { styles, order, basemap, snapping };
    if (loaded) {
      saveState({
        styles,
        order,
        basemap,
        snapping,
        view: controllerRef.current?.getView() ?? saved.view,
      });
    }
  }, [styles, order, basemap, snapping, loaded, saved]);

  // Legends of raster layers; refetched when the colour ramp changes.
  useEffect(() => {
    for (const layer of layers) {
      if (geometryKind(layer) !== "raster") {
        continue;
      }
      const ramp = styles[layer.id]?.colormap ?? null;
      const key = `${ramp ?? ""} ${layer.data_version}`;
      if (legendKeysRef.current[layer.id] === key) {
        continue;
      }
      legendKeysRef.current[layer.id] = key;
      getLegend(layer.id, ramp ?? undefined)
        .then((legend) => setLegends((cur) => ({ ...cur, [layer.id]: legend })))
        .catch(() => setLegends((cur) => ({ ...cur, [layer.id]: null })));
    }
  }, [layers, styles]);

  // ---------------------------------------------------------------- layers

  const refresh = useCallback(async (): Promise<LayerMetadata[] | null> => {
    try {
      const data = await listLayers();
      const newRasters = data.filter(
        (l) =>
          geometryKind(l) === "raster" && !seenRastersRef.current.has(l.id),
      );
      for (const layer of newRasters) {
        seenRastersRef.current.add(layer.id);
      }
      setLayers(data);
      setOrder((cur) => reconcileOrder(cur, data));
      setStyles((cur) => {
        const next: Record<string, LayerStyle> = {};
        data.forEach((layer, index) => {
          next[layer.id] = { ...defaultStyle(layer, index), ...cur[layer.id] };
        });
        return next;
      });
      if (newRasters.length > 0) {
        setExpanded((cur) => new Set([...cur, ...newRasters.map((l) => l.id)]));
      }
      setError(null);
      setLoaded(true);
      return data;
    } catch (err: unknown) {
      setError(errorMessage(err));
      return null;
    }
  }, []);

  useEffect(() => {
    void refresh().then((data) => {
      if (data && !saved.view) {
        const extent = unionExtent(data);
        if (extent) {
          controllerRef.current?.zoomToExtent(extent);
        }
      }
    });
  }, [refresh, saved]);

  const layerById = (id: string) => layers.find((l) => l.id === id);
  const treeLayers = order
    .map(layerById)
    .filter((l): l is LayerMetadata => !!l);

  const zoomTo = (id: string) => {
    const layer = layerById(id);
    if (layer) {
      controllerRef.current?.zoomToLayer(layer);
    }
  };

  const remove = async (id: string) => {
    const layer = layerById(id);
    if (
      !layer ||
      id === editedId ||
      !window.confirm(
        `Remove layer "${layer.name}"?\n\nThis deletes it from the server and cannot be undone.`,
      )
    ) {
      return;
    }
    try {
      await deleteLayer(id);
      setLayers((cur) => cur.filter((l) => l.id !== id));
      setOrder((cur) => cur.filter((x) => x !== id));
      setStyles((cur) => {
        const next = { ...cur };
        delete next[id];
        return next;
      });
      setSelected((cur) => (cur === id ? null : cur));
      setTableId((cur) => (cur === id ? null : cur));
      setSelections((cur) => {
        const next = { ...cur };
        delete next[id];
        return next;
      });
      setIdentify((cur) =>
        cur
          ? { ...cur, results: cur.results.filter((r) => r.layerId !== id) }
          : cur,
      );
      delete legendKeysRef.current[id];
      toast.success(`Removed "${layer.name}"`);
    } catch (err: unknown) {
      toast.error(`Remove failed: ${errorMessage(err)}`);
    }
  };

  const onUploaded = (layer?: LayerMetadata | null) => {
    void refresh().then(() => {
      if (layer) {
        setSelected(layer.id);
        controllerRef.current?.zoomToLayer(layer);
      }
    });
  };

  /** Draw in a new, empty layer. */
  const onCreated = (layer: LayerMetadata) => {
    void refresh().then(() => {
      setSelected(layer.id);
      edit.start(layer, "add");
    });
  };

  const toggleEditing = (id: string) => {
    const layer = layerById(id);
    if (id === editedId) {
      edit.stop();
    } else if (layer) {
      setSelected(id);
      updateStyle(id, { visible: true });
      edit.start(layer);
    }
  };

  const updateStyle = (id: string, patch: Partial<LayerStyle>) =>
    setStyles((cur) => {
      const style = cur[id];
      return style ? { ...cur, [id]: { ...style, ...patch } } : cur;
    });

  const clear = () => {
    controllerRef.current?.clearGraphics();
    setMeasurement(null);
    setIdentify(null);
    setSelections({});
  };

  const fullExtent = () => {
    const extent = unionExtent(layers.filter((l) => styles[l.id]?.visible));
    if (extent) {
      controllerRef.current?.zoomToExtent(extent);
    } else {
      controllerRef.current?.zoomFull();
    }
  };

  // ----------------------------------------------------------------- tools

  /** Take over the results of a tool. */
  const onToolFinished = ({ run, tool: ran }: RunRecord, shown: boolean) => {
    const known = new Set(layers.map((l) => l.id));
    const changed = run.layers.filter((l) => known.has(l.id));
    const added = run.layers.find((l) => !known.has(l.id));
    for (const layer of changed) {
      onDataChanged(layer, []);
    }
    setSelections((cur) => ({
      ...cur,
      // The features of changed layers can be other ones now.
      ...Object.fromEntries(changed.map((l) => [l.id, NO_FEATURES])),
      ...Object.fromEntries(
        run.selections.map((s) => [s.layer_id, new Set(s.fids)]),
      ),
    }));
    if (run.layers.length > 0) {
      void refresh().then(() => {
        if (shown && added) {
          setSelected(added.id);
        }
      });
    }
    for (const file of run.files) {
      startDownload(runFileUrl(run.id, file.name), file.name);
    }
    if (shown) {
      return;
    }
    const failed = failedItems(run);
    if (run.status === "failed") {
      toast.error(`${ran.name} failed: ${run.error ?? "unknown error"}`);
    } else if (failed > 0) {
      toast.error(`${ran.name}: ${failed} of ${run.items.length} failed`);
    } else if (run.status === "cancelled") {
      toast.info(`${ran.name} was cancelled`);
    } else {
      toast.success(`${ran.name} is done`);
    }
  };
  const tools = useTools(onToolFinished);
  const {
    panelOpen: toolsOpen,
    showPanel: showTools,
    dialog: toolDialog,
  } = tools;

  // -------------------------------------------------------------- keyboard

  const modalOpen = uploadOpen || newLayerOpen || propertiesId !== null;
  const selectedVector =
    layers.find((l) => l.id === selected && l.provider !== "cog")?.id ?? null;
  const { handleKey: editKey } = edit;
  useLayoutEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (modalOpen || document.querySelector('[aria-modal="true"]')) {
        return;
      }
      if (editKey(e, isTyping(e.target))) {
        e.preventDefault();
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) {
        return;
      }
      if (e.key === "F6") {
        if (selectedVector || tableId) {
          e.preventDefault();
          setTableId(selectedVector === tableId ? null : selectedVector);
        }
        return;
      }
      if (isTyping(e.target)) {
        return;
      }
      if (e.key.toLowerCase() === "t") {
        // Not a letter for the search field that gets the focus.
        e.preventDefault();
        showTools(!toolsOpen);
        return;
      }
      if (e.key === "Escape") {
        setTool("pan");
        return;
      }
      const next =
        TOOL_KEYS[e.key.toLowerCase()] ??
        (e.key === "=" ? "zoomIn" : undefined);
      if (next) {
        setTool(next);
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [modalOpen, selectedVector, tableId, editKey, toolsOpen, showTools]);

  const propertiesLayer = propertiesId ? layerById(propertiesId) : undefined;
  const tableLayer = tableId ? layerById(tableId) : undefined;
  const tableSelected =
    (tableLayer && selections[tableLayer.id]) ?? NO_FEATURES;
  // Features that were not saved yet have no row in the table.
  const tableSelection = useMemo(
    () => new Set([...tableSelected].filter((fid) => fid > 0)),
    [tableSelected],
  );
  const editedLayer = editedId ? layerById(editedId) : undefined;
  const propertiesStyle = propertiesId ? styles[propertiesId] : undefined;

  return (
    <div class="app">
      <header class="app-header">
        <div class="brand">
          <Icon name="map" size={22} />
          <h1>Map Viewer</h1>
        </div>
        <MapToolbar
          tool={tool}
          canBack={view.canBack}
          canForward={view.canForward}
          onTool={setTool}
          onFullExtent={fullExtent}
          onBack={() => controllerRef.current?.back()}
          onForward={() => controllerRef.current?.forward()}
          onClear={clear}
        />
        <span class="header-spacer" />
        <button
          type="button"
          class="button"
          title="Tools (T)"
          aria-pressed={toolsOpen}
          onClick={() => showTools(!toolsOpen)}
        >
          <Icon name="tools" size={16} />{" "}
          <span class="button-label">Tools</span>
        </button>
        <button
          type="button"
          class="button"
          title="New Layer"
          onClick={() => setNewLayerOpen(true)}
        >
          <Icon name="newLayer" size={16} />{" "}
          <span class="button-label">New Layer</span>
        </button>
        <button
          type="button"
          class="button button-primary"
          title="Add Layer"
          onClick={() => setUploadOpen(true)}
        >
          <Icon name="add" size={16} />{" "}
          <span class="button-label">Add Layer</span>
        </button>
      </header>

      <div class="workspace">
        <LayerTree
          layers={treeLayers}
          styles={styles}
          legends={legends}
          expanded={expanded}
          selectedId={selected}
          basemap={basemap}
          onSelect={setSelected}
          onToggleVisible={(id) =>
            updateStyle(id, { visible: !styles[id]?.visible })
          }
          onToggleExpanded={(id) =>
            setExpanded((cur) => {
              const next = new Set(cur);
              if (!next.delete(id)) {
                next.add(id);
              }
              return next;
            })
          }
          onExpandAll={(expand) =>
            setExpanded((cur) => {
              const next = new Set(cur);
              for (const layer of layers) {
                if (geometryKind(layer) !== "raster") {
                  continue;
                }
                if (expand) {
                  next.add(layer.id);
                } else {
                  next.delete(layer.id);
                }
              }
              return next;
            })
          }
          onDrop={(id, target, after) =>
            setOrder((cur) => dropInOrder(cur, id, target, after))
          }
          onMove={(id, to) => setOrder((cur) => moveInOrder(cur, id, to))}
          onZoomTo={zoomTo}
          onProperties={setPropertiesId}
          onOpenTable={setTableId}
          editingId={editedId}
          onToggleEditing={toggleEditing}
          onRemove={(id) => void remove(id)}
          onBasemap={setBasemap}
          onAdd={() => setUploadOpen(true)}
        />

        <div class="map-column">
          {editedLayer && (
            <EditToolbar
              layer={editedLayer}
              edit={edit}
              tool={tool}
              onTool={setTool}
              snapping={snapping}
              onSnapping={setSnapping}
            />
          )}
          <main class="map-area">
            <div ref={mapElRef} class={`map tool-${tool}`} aria-label="Map" />
            {editedLayer && <ConstructionPanel edit={edit} tool={tool} />}
            {error && (
              <div class="map-banner" role="alert">
                <span>Could not load layers: {error}</span>
                <button
                  type="button"
                  class="button"
                  onClick={() => void refresh()}
                >
                  Retry
                </button>
              </div>
            )}
          </main>
          {tableLayer && (
            <AttributeTable
              key={tableLayer.id}
              layer={tableLayer}
              selection={tableSelection}
              fieldsLocked={tableLayer.id === editedId}
              height={tableHeight}
              onHeight={setTableHeight}
              onSelection={(next) =>
                setSelections((cur) => ({ ...cur, [tableLayer.id]: next }))
              }
              onZoom={(extent) => controllerRef.current?.zoomToFeatures(extent)}
              onChanged={onDataChanged}
              onClose={() => setTableId(null)}
            />
          )}
        </div>

        {(toolsOpen || identify) && (
          <div class="right-docks">
            {toolsOpen && (
              <ToolsPanel
                layers={layers}
                tools={tools.list}
                error={tools.listError}
                prefs={tools.prefs}
                records={tools.records}
                onPrefs={tools.changePrefs}
                onRetry={() => void tools.reload()}
                onOpen={tools.openTool}
                onOpenRun={tools.openRun}
                onClose={() => showTools(false)}
              />
            )}
            {identify && (
              <IdentifyPanel
                results={identify.results}
                lonLat={identify.lonLat}
                onClose={() => {
                  setIdentify(null);
                  controllerRef.current?.clearGraphics();
                }}
              />
            )}
          </div>
        )}
      </div>

      <StatusBar
        pointer={pointer}
        scale={view.scale}
        zoom={view.zoom}
        measurement={measurement}
        onScale={(scale) => controllerRef.current?.setScale(scale)}
      />

      {propertiesLayer && propertiesStyle && (
        <LayerProperties
          layer={propertiesLayer}
          style={propertiesStyle}
          legend={legends[propertiesLayer.id]}
          fields={fields[propertiesLayer.id] ?? []}
          onApply={(style) => updateStyle(propertiesLayer.id, style)}
          onClose={() => setPropertiesId(null)}
        />
      )}

      {editedLayer && (
        <EditDialogs
          edit={edit}
          layer={editedLayer}
          vectorLayers={snapLayers}
          snapping={snapping}
          onSnapping={setSnapping}
        />
      )}

      {toolDialog && (
        <ToolDialog
          key={toolDialog.key}
          id={toolDialog.id}
          name={toolDialog.name}
          layers={treeLayers}
          selectedId={selected}
          editingId={editedId}
          selections={selections}
          mapExtent={() => controllerRef.current?.getExtent() ?? null}
          record={tools.record}
          onRun={(...args) => tools.start(toolDialog.key, ...args)}
          onCancel={tools.cancel}
          onClose={tools.closeDialog}
        />
      )}

      {newLayerOpen && (
        <NewLayerDialog
          onCreated={onCreated}
          onClose={() => setNewLayerOpen(false)}
        />
      )}

      <UploadDialog
        isOpen={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onSuccess={onUploaded}
      />
    </div>
  );
}

export default App;
