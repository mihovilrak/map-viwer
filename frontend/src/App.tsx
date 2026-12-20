import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import * as maplibregl from "maplibre-gl";
import type { Map, StyleSpecification } from "maplibre-gl";
import {
  MVT_SOURCE_LAYER,
  deleteLayer,
  errorMessage,
  listLayers,
  rasterTileUrl,
  vectorTileUrl,
  type LayerMetadata,
} from "./api";
import { UploadDialog } from "./components/UploadDialog";

export type { LayerMetadata } from "./api";

/** OpenStreetMap raster basemap. */
export const BASE_STYLE: StyleSpecification = {
  version: 8,
  sources: {
    osm: {
      type: "raster",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 19,
      attribution:
        '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    },
  },
  layers: [{ id: "osm-base", type: "raster", source: "osm" }],
};

const VECTOR_COLOR = "#2563eb";

/** Map layer ids created for an app layer (removed together). */
const mapLayerIds = (layer: LayerMetadata): string[] =>
  layer.provider === "postgis"
    ? [`${layer.id}-fill`, `${layer.id}-line`, `${layer.id}-point`]
    : [`${layer.id}-raster`];

const sourceId = (layer: LayerMetadata): string => `src-${layer.id}`;

/**
 * Add a layer's tile source and style layers to the map (idempotent).
 *
 * Vector tiles contain one MVT layer named `layer`; fill/line/circle styles
 * are filtered by feature type so any geometry type renders sensibly.
 */
export function addLayerToMap(map: Map, layer: LayerMetadata): void {
  const src = sourceId(layer);
  if (map.getSource(src)) {
    return;
  }
  if (layer.provider === "postgis") {
    map.addSource(src, {
      type: "vector",
      tiles: [vectorTileUrl(layer.id)],
      bounds: layer.bbox_lonlat ?? undefined,
    });
    const common = { source: src, "source-layer": MVT_SOURCE_LAYER };
    const [fill, line, point] = mapLayerIds(layer);
    map.addLayer({
      ...common,
      id: fill,
      type: "fill",
      filter: ["==", "$type", "Polygon"],
      paint: { "fill-color": VECTOR_COLOR, "fill-opacity": 0.35 },
    });
    map.addLayer({
      ...common,
      id: line,
      type: "line",
      filter: ["in", "$type", "LineString", "Polygon"],
      paint: { "line-color": VECTOR_COLOR, "line-width": 2 },
    });
    map.addLayer({
      ...common,
      id: point,
      type: "circle",
      filter: ["==", "$type", "Point"],
      paint: {
        "circle-color": VECTOR_COLOR,
        "circle-radius": 5,
        "circle-stroke-color": "#fff",
        "circle-stroke-width": 1,
      },
    });
  } else {
    map.addSource(src, {
      type: "raster",
      tiles: [rasterTileUrl(layer.id)],
      tileSize: 256,
      bounds: layer.bbox_lonlat ?? undefined,
    });
    map.addLayer({
      id: mapLayerIds(layer)[0],
      type: "raster",
      source: src,
      paint: { "raster-opacity": 0.85 },
    });
  }
}

/** Remove a layer's style layers and source from the map, if present. */
export function removeLayerFromMap(map: Map, layer: LayerMetadata): void {
  for (const id of mapLayerIds(layer)) {
    if (map.getLayer(id)) {
      map.removeLayer(id);
    }
  }
  if (map.getSource(sourceId(layer))) {
    map.removeSource(sourceId(layer));
  }
}

/**
 * Main application: layer list sidebar plus a MapLibre map.
 *
 * - Lists layers from `GET /api/layers`
 * - "View" adds the layer (MVT for `postgis`, PNG for `cog`) and zooms to it
 * - "Delete" removes the layer from the backend and the map
 * - "Upload Data" opens the {@link UploadDialog}
 *
 * @public
 */
function App() {
  const mapRef = useRef<Map | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [layers, setLayers] = useState<LayerMetadata[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploadDialogOpen, setUploadDialogOpen] = useState(false);

  useEffect(() => {
    if (!containerRef.current) {
      return undefined;
    }
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: BASE_STYLE,
      center: [0, 20],
      zoom: 1.5,
    });
    map.addControl(new maplibregl.NavigationControl());
    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  const fetchLayers = useCallback(() => {
    listLayers()
      .then((data) => {
        setLayers(data);
        setError(null);
      })
      .catch((err: unknown) => setError(errorMessage(err)));
  }, []);

  useEffect(() => {
    fetchLayers();
  }, [fetchLayers]);

  const focusLayer = (layer: LayerMetadata) => {
    setSelected(layer.id);
    const map = mapRef.current;
    if (!map) {
      return;
    }
    addLayerToMap(map, layer);
    const bbox = layer.bbox_lonlat;
    if (bbox) {
      map.fitBounds(
        [
          [bbox[0], bbox[1]],
          [bbox[2], bbox[3]],
        ],
        { padding: 32, maxZoom: 16 },
      );
    }
  };

  const handleDelete = async (layer: LayerMetadata) => {
    if (
      !window.confirm(`Delete layer "${layer.name}"? This cannot be undone.`)
    ) {
      return;
    }
    try {
      await deleteLayer(layer.id);
      if (mapRef.current) {
        removeLayerFromMap(mapRef.current, layer);
      }
      setSelected((cur) => (cur === layer.id ? null : cur));
      setLayers((cur) => cur.filter((l) => l.id !== layer.id));
    } catch (err: unknown) {
      setError(`Delete failed: ${errorMessage(err)}`);
    }
  };

  return (
    <div class="app">
      <aside class="sidebar">
        <div class="sidebar-header">
          <h1>Map Viewer</h1>
          <button
            type="button"
            class="upload-button"
            onClick={() => setUploadDialogOpen(true)}
          >
            Upload Data
          </button>
        </div>
        {error && (
          <p class="error" role="alert">
            {error}
          </p>
        )}
        {!error && layers.length === 0 && (
          <p class="empty">No layers yet. Upload a file to get started.</p>
        )}
        <ul>
          {layers.map((layer) => (
            <li key={layer.id} class={layer.id === selected ? "selected" : ""}>
              <div>
                <strong>{layer.name}</strong>{" "}
                <small>
                  (
                  {layer.provider === "cog"
                    ? "raster"
                    : (layer.geom_type ?? "vector")}
                  )
                </small>
              </div>
              <div class="layer-actions">
                <button type="button" onClick={() => focusLayer(layer)}>
                  View
                </button>
                <button
                  type="button"
                  class="danger"
                  aria-label={`Delete ${layer.name}`}
                  onClick={() => void handleDelete(layer)}
                >
                  Delete
                </button>
              </div>
            </li>
          ))}
        </ul>
      </aside>
      <main ref={containerRef} class="map" />
      <UploadDialog
        isOpen={uploadDialogOpen}
        onClose={() => setUploadDialogOpen(false)}
        onSuccess={fetchLayers}
      />
    </div>
  );
}

export default App;
