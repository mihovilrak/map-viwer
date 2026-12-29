/**
 * Imperative wrapper around the OpenLayers map.
 *
 * Preact components own the state (layers, order, styles, active tool); this
 * class turns that state into OpenLayers layers and interactions and reports
 * map events back through {@link MapCallbacks}.
 *
 * @module
 */

import OlMap from "ol/Map";
import Overlay from "ol/Overlay";
import View from "ol/View";
import Attribution from "ol/control/Attribution";
import OverviewMap from "ol/control/OverviewMap";
import ScaleLine from "ol/control/ScaleLine";
import Zoom from "ol/control/Zoom";
import ZoomToExtent from "ol/control/ZoomToExtent";
import { always } from "ol/events/condition";
import { buffer, type Extent, isEmpty } from "ol/extent";
import type Geometry from "ol/geom/Geometry";
import LineString from "ol/geom/LineString";
import Polygon from "ol/geom/Polygon";
import DoubleClickZoom from "ol/interaction/DoubleClickZoom";
import DragPan from "ol/interaction/DragPan";
import DragZoom from "ol/interaction/DragZoom";
import Draw from "ol/interaction/Draw";
import { defaults as defaultInteractions } from "ol/interaction/defaults";
import type BaseLayer from "ol/layer/Base";
import TileLayer from "ol/layer/Tile";
import VectorLayer from "ol/layer/Vector";
import VectorTileLayer from "ol/layer/VectorTile";
import { unByKey } from "ol/Observable";
import type { EventsKey } from "ol/events";
import MVT from "ol/format/MVT";
import { getPointResolution, toLonLat } from "ol/proj";
import RenderFeature, { toFeature } from "ol/render/Feature";
import OSM from "ol/source/OSM";
import VectorSource from "ol/source/Vector";
import VectorTileSource from "ol/source/VectorTile";
import XYZ from "ol/source/XYZ";
import { getArea, getLength } from "ol/sphere";
import CircleStyle from "ol/style/Circle";
import Fill from "ol/style/Fill";
import Stroke from "ol/style/Stroke";
import Style from "ol/style/Style";
import type VectorTile from "ol/VectorTile";

import {
  type BBox,
  type LayerMetadata,
  MVT_SOURCE_LAYER,
  rasterTileUrl,
  vectorTileUrl,
} from "../api";
import { type EditCallbacks, EditController } from "../edit/EditController";
import { type EditTool, isEditTool } from "../edit/tools";
import { basemapById } from "./basemaps";
import {
  formatArea,
  formatLength,
  resolutionFromScale,
  scaleFromResolution,
} from "./measure";
import type { LayerStyle, SavedView } from "./symbology";
import { createStyleFunction } from "./vectorStyle";

/** Map tools offered by the toolbar. */
export type Tool =
  | "pan"
  | "zoomIn"
  | "zoomOut"
  | "identify"
  | "measureLine"
  | "measureArea"
  | EditTool;

/** Attributes of one feature found by the identify tool. */
export type IdentifyResult = {
  layerId: string;
  layerName: string;
  geometryType: string;
  properties: Record<string, unknown>;
};

/** View state reported after every move. */
export type ViewInfo = {
  zoom: number;
  /** Scale denominator at the view centre. */
  scale: number;
  canBack: boolean;
  canForward: boolean;
};

/** Events the map reports to the UI. */
export type MapCallbacks = {
  /** Pointer position in lon/lat, or `null` when it leaves the map. */
  onPointer?: (lonLat: [number, number] | null) => void;
  /** View changed (after panning or zooming). */
  onView?: (info: ViewInfo) => void;
  /** Identify click finished. */
  onIdentify?: (results: IdentifyResult[], lonLat: [number, number]) => void;
  /** A finished measurement, already formatted. */
  onMeasure?: (text: string) => void;
  /** New attribute names were seen in a vector layer's tiles. */
  onFields?: (layerId: string, fields: string[]) => void;
  /** Events of the geometry editor. */
  edit?: EditCallbacks;
};

/** The EPSG:3857 world square; the view cannot leave it. */
export const WORLD_EXTENT: Extent = [
  -20_037_508.342789244, -20_037_508.342789244, 20_037_508.342789244,
  20_037_508.342789244,
];

const MVT_LAYER_ATTRIBUTE = "__mvt_layer";
const MAX_HISTORY = 50;
const IDENTIFY_TOLERANCE = 4;

type ManagedLayer = {
  meta: LayerMetadata;
  layer: VectorTileLayer | TileLayer<XYZ>;
  style: LayerStyle | null;
  fields: Set<string>;
  /** Ids of the selected features (vector layers). */
  selection: ReadonlySet<number>;
  /** Features that the geometry editor draws instead of the tiles. */
  hidden: ReadonlySet<number>;
  key: EventsKey | null;
};

const NO_SELECTION: ReadonlySet<number> = new Set();
/** Smallest extent (metres in EPSG:3857) to zoom to, so points work too. */
const MIN_ZOOM_EXTENT = 200;
/** Pixels around the extent of a vector layer, for the symbols at its edge. */
const SYMBOL_MARGIN = 48;

type HistoryEntry = { center: number[]; resolution: number };

const HIGHLIGHT_STYLE = [
  new Style({
    stroke: new Stroke({ color: "rgba(255, 255, 255, 0.9)", width: 6 }),
    fill: new Fill({ color: "rgba(0, 229, 255, 0.15)" }),
    image: new CircleStyle({
      radius: 10,
      stroke: new Stroke({ color: "#ffffff", width: 5 }),
    }),
  }),
  new Style({
    stroke: new Stroke({ color: "#00b8d4", width: 3 }),
    image: new CircleStyle({
      radius: 10,
      stroke: new Stroke({ color: "#00b8d4", width: 2.5 }),
    }),
  }),
];

const MEASURE_STYLE = new Style({
  fill: new Fill({ color: "rgba(255, 170, 0, 0.15)" }),
  stroke: new Stroke({ color: "#e8590c", width: 2.5, lineDash: [8, 6] }),
  image: new CircleStyle({
    radius: 4,
    fill: new Fill({ color: "#e8590c" }),
    stroke: new Stroke({ color: "#ffffff", width: 1.5 }),
  }),
});

/**
 * Format the size of a measurement geometry.
 *
 * @param geometry - Line or polygon in EPSG:3857.
 */
export function measureText(geometry: Geometry): string {
  if (geometry instanceof Polygon) {
    const ring = new LineString(
      geometry.getLinearRing(0)?.getCoordinates() ?? [],
    );
    return `${formatArea(getArea(geometry))} · perimeter ${formatLength(getLength(ring))}`;
  }
  return formatLength(getLength(geometry));
}

/** Extent of a layer; `undefined` when it is empty or a single point. */
const layerExtent = ({ bbox }: LayerMetadata): Extent | undefined =>
  bbox && !isEmpty(bbox) ? bbox : undefined;

/** OpenLayers map with the app's layers, tools and history. */
export class MapController {
  /** The OpenLayers map. */
  readonly map: OlMap;
  /** Edits the geometries of one layer. */
  readonly editor: EditController;
  /** Layer to edit once it is on the map. */
  private waitingToEdit: LayerMetadata | null = null;

  private readonly callbacks: MapCallbacks;
  private readonly target: HTMLElement;
  private readonly basemapLayer: TileLayer<XYZ | OSM>;
  private readonly highlightSource = new VectorSource();
  private readonly measureSource = new VectorSource();
  private readonly layers = new Map<string, ManagedLayer>();
  private readonly dragPan: DragPan | undefined;
  private readonly doubleClickZoom: DoubleClickZoom | undefined;
  private readonly zoomInBox = new DragZoom({ condition: always });
  private readonly zoomOutBox = new DragZoom({ condition: always, out: true });
  private draw: Draw | null = null;
  private drawTooltip: Overlay | null = null;
  private drawKey: EventsKey | null = null;
  private readonly measureOverlays: Overlay[] = [];
  private tool: Tool = "pan";
  private history: HistoryEntry[] = [];
  private historyIndex = -1;
  private navigating = false;
  private readonly keys: EventsKey[] = [];

  /**
   * @param target - Element to draw the map into.
   * @param callbacks - Event handlers.
   * @param view - Saved view to start from; defaults to Europe.
   */
  constructor(
    target: HTMLElement,
    callbacks: MapCallbacks = {},
    view: SavedView | null = null,
  ) {
    this.callbacks = callbacks;
    this.target = target;
    this.basemapLayer = new TileLayer({ zIndex: -1 });
    this.basemapLayer.set("basemap", true);

    const interactions = defaultInteractions({
      altShiftDragRotate: false,
      pinchRotate: false,
    });
    this.dragPan = interactions
      .getArray()
      .find((i): i is DragPan => i instanceof DragPan);
    this.doubleClickZoom = interactions
      .getArray()
      .find((i): i is DoubleClickZoom => i instanceof DoubleClickZoom);
    this.zoomInBox.setActive(false);
    this.zoomOutBox.setActive(false);
    interactions.extend([this.zoomInBox, this.zoomOutBox]);

    this.map = new OlMap({
      target,
      layers: [
        this.basemapLayer,
        new VectorLayer({
          source: this.measureSource,
          style: MEASURE_STYLE,
          zIndex: 10_000,
        }),
        new VectorLayer({
          source: this.highlightSource,
          style: HIGHLIGHT_STYLE,
          zIndex: 10_001,
        }),
      ],
      controls: [
        new Zoom({ zoomInTipLabel: "Zoom in", zoomOutTipLabel: "Zoom out" }),
        new ZoomToExtent({
          extent: WORLD_EXTENT,
          label: "⤢",
          tipLabel: "Zoom to full extent",
        }),
        new ScaleLine({ bar: true, steps: 4, text: false, minWidth: 120 }),
        new Attribution({ collapsible: true, collapsed: true }),
        new OverviewMap({
          collapsed: true,
          tipLabel: "Overview map",
          layers: [new TileLayer({ source: new OSM({ wrapX: false }) })],
        }),
      ],
      interactions,
      view: new View({
        center: view?.center ?? [1_750_000, 5_500_000],
        zoom: view?.zoom ?? 5,
        extent: WORLD_EXTENT,
        constrainOnlyCenter: false,
        showFullExtent: true,
        enableRotation: false,
        minZoom: 1,
        maxZoom: 22,
      }),
    });

    this.keys.push(
      this.map.on("pointermove", (event) => {
        if (event.dragging) {
          return;
        }
        const [lon, lat] = toLonLat(event.coordinate);
        this.callbacks.onPointer?.([lon, lat]);
        if (this.tool === "identify") {
          const hit = this.map.hasFeatureAtPixel(event.pixel, {
            hitTolerance: IDENTIFY_TOLERANCE,
            layerFilter: (l) => this.isDataLayer(l),
          });
          this.target.style.cursor = hit ? "pointer" : "help";
        }
      }),
      this.map.on("moveend", () => this.onMoveEnd()),
      this.map.getView().on("change:resolution", () => {
        for (const managed of this.layers.values()) {
          this.updateExtent(managed);
        }
      }),
      this.map.on("singleclick", (event) => {
        if (this.tool === "identify") {
          this.identify(event.pixel, event.coordinate);
        } else if (this.tool === "zoomIn" || this.tool === "zoomOut") {
          this.animateZoom(this.tool === "zoomIn" ? 1 : -1, event.coordinate);
        }
      }),
    );
    target.addEventListener("pointerleave", this.onPointerLeave);
    // Last, so that it sees every event before the other interactions.
    this.editor = new EditController(
      this.map,
      callbacks.edit ?? {},
      (id, ids) => this.setHidden(id, ids),
    );
  }

  private readonly onPointerLeave = (): void => {
    this.callbacks.onPointer?.(null);
  };

  /** Release the map and its listeners. */
  dispose(): void {
    this.editor.dispose();
    unByKey(this.keys);
    this.stopDraw();
    this.target.removeEventListener("pointerleave", this.onPointerLeave);
    this.map.setTarget(undefined);
  }

  // ---------------------------------------------------------------- basemap

  /**
   * Show a basemap.
   *
   * @param id - Basemap id from {@link BASEMAPS}.
   */
  setBasemap(id: string): void {
    const basemap = basemapById(id);
    if (!basemap.url) {
      this.basemapLayer.setSource(null);
      return;
    }
    this.basemapLayer.setSource(
      new XYZ({
        url: basemap.url,
        attributions: basemap.attributions,
        maxZoom: basemap.maxZoom,
        wrapX: false,
        crossOrigin: "anonymous",
        transition: 150,
      }),
    );
  }

  // ----------------------------------------------------------------- layers

  /**
   * Bring the map in line with the app state. Tables have nothing to draw
   * and are skipped.
   *
   * @param layers - All layers.
   * @param order - Layer ids, top first.
   * @param styles - Style per layer id.
   */
  sync(
    layers: LayerMetadata[],
    order: string[],
    styles: Record<string, LayerStyle>,
  ): void {
    const drawn = layers.filter((l) => l.provider !== "table");
    const wanted = new Set(drawn.map((l) => l.id));
    for (const [id, managed] of this.layers) {
      if (!wanted.has(id)) {
        this.removeLayer(id, managed);
      }
    }
    for (const meta of drawn) {
      const style = styles[meta.id];
      if (!style) {
        continue;
      }
      let managed = this.layers.get(meta.id);
      if (!managed) {
        managed = this.createLayer(meta);
        this.layers.set(meta.id, managed);
        this.map.addLayer(managed.layer);
      }
      this.updateData(managed, meta);
      this.applyStyle(managed, style);
      const position = order.indexOf(meta.id);
      const zIndex = position === -1 ? 0 : order.length - position;
      managed.layer.setZIndex(zIndex);
      if (meta.id === this.editor.layerId) {
        this.editor.setAppearance(style, zIndex + 0.5);
      }
    }
    if (this.waitingToEdit && this.layers.has(this.waitingToEdit.id)) {
      this.startEditing(this.waitingToEdit);
    }
  }

  /**
   * Highlight the selected features of a vector layer.
   *
   * @param layerId - Layer id.
   * @param fids - Selected feature ids.
   */
  setSelection(layerId: string, fids: ReadonlySet<number>): void {
    const managed = this.layers.get(layerId);
    if (!managed || managed.selection === fids) {
      return;
    }
    managed.selection = fids;
    this.restyle(managed);
    if (layerId === this.editor.layerId) {
      this.editor.setSelection(fids);
    }
  }

  /**
   * Start editing the geometries of a vector layer.
   *
   * @param meta - Layer to edit. If it is not on the map yet, editing starts
   *   as soon as {@link MapController.sync} adds it.
   */
  startEditing(meta: LayerMetadata): void {
    const managed = this.layers.get(meta.id);
    this.waitingToEdit = managed?.style ? null : meta;
    if (!managed?.style) {
      return;
    }
    this.editor.start(meta);
    const zIndex = managed.layer.getZIndex() ?? 0;
    this.editor.setAppearance(managed.style, zIndex + 0.5);
    this.editor.setSelection(managed.selection);
  }

  private setHidden(layerId: string, ids: ReadonlySet<number>): void {
    const managed = this.layers.get(layerId);
    if (managed) {
      managed.hidden = ids;
      this.restyle(managed);
    }
  }

  private restyle({ layer, style, selection, hidden }: ManagedLayer): void {
    if (style && layer instanceof VectorTileLayer) {
      layer.setStyle(createStyleFunction(style, selection, hidden));
    }
  }

  /**
   * Limit a layer to its data, which saves requests for empty tiles. Symbols are
   * larger than their points, so vector layers get a margin.
   */
  private updateExtent({ layer, meta }: ManagedLayer): void {
    const extent = layerExtent(meta);
    const resolution = this.map.getView().getResolution() ?? 0;
    layer.setExtent(
      extent && layer instanceof VectorTileLayer
        ? buffer(extent, SYMBOL_MARGIN * resolution)
        : extent,
    );
  }

  /** Load fresh tiles when the layer's data has changed. */
  private updateData(managed: ManagedLayer, meta: LayerMetadata): void {
    const changed = managed.meta.data_version !== meta.data_version;
    managed.meta = meta;
    if (!changed) {
      return;
    }
    // Changed data can be outside the old extent.
    this.updateExtent(managed);
    if (managed.layer instanceof VectorTileLayer) {
      managed.fields.clear();
      managed.layer
        .getSource()
        ?.setUrl(vectorTileUrl(meta.id, meta.data_version));
    } else {
      managed.layer
        .getSource()
        ?.setUrl(
          rasterTileUrl(meta.id, managed.style?.colormap, meta.data_version),
        );
    }
  }

  private createLayer(meta: LayerMetadata): ManagedLayer {
    const extent = layerExtent(meta);
    if (meta.provider === "cog") {
      const layer = new TileLayer({
        extent,
        source: new XYZ({
          url: rasterTileUrl(meta.id, null, meta.data_version),
          maxZoom: 22,
          wrapX: false,
          transition: 0,
        }),
      });
      layer.set("layerId", meta.id);
      return {
        meta,
        layer,
        style: null,
        fields: new Set(),
        selection: NO_SELECTION,
        hidden: NO_SELECTION,
        key: null,
      };
    }
    const source = new VectorTileSource({
      format: new MVT({
        layers: [MVT_SOURCE_LAYER],
        layerName: MVT_LAYER_ATTRIBUTE,
      }),
      url: vectorTileUrl(meta.id, meta.data_version),
      maxZoom: 16,
      wrapX: false,
    });
    const layer = new VectorTileLayer({
      source,
      declutter: true,
      renderBuffer: 64,
    });
    layer.set("layerId", meta.id);
    const managed: ManagedLayer = {
      meta,
      layer,
      style: null,
      fields: new Set(),
      selection: NO_SELECTION,
      hidden: NO_SELECTION,
      key: null,
    };
    this.updateExtent(managed);
    managed.key = source.on("tileloadend", (event) => {
      const tile = event.tile as unknown as VectorTile<RenderFeature>;
      const features = tile.getFeatures?.() ?? [];
      const before = managed.fields.size;
      for (const feature of features.slice(0, 50)) {
        for (const name of Object.keys(feature.getProperties())) {
          if (name !== MVT_LAYER_ATTRIBUTE) {
            managed.fields.add(name);
          }
        }
      }
      if (managed.fields.size !== before) {
        this.callbacks.onFields?.(meta.id, [...managed.fields].sort());
      }
    });
    return managed;
  }

  private removeLayer(id: string, managed: ManagedLayer): void {
    if (managed.key) {
      unByKey(managed.key);
    }
    if (id === this.editor.layerId) {
      this.editor.stop();
    }
    this.map.removeLayer(managed.layer);
    this.layers.delete(id);
    this.highlightSource.clear();
  }

  private applyStyle(managed: ManagedLayer, style: LayerStyle): void {
    const previous = managed.style;
    managed.style = style;
    const { layer } = managed;
    layer.setVisible(style.visible);
    layer.setOpacity(style.opacity);
    if (layer instanceof VectorTileLayer) {
      if (
        !previous ||
        previous.fill !== style.fill ||
        previous.fillOpacity !== style.fillOpacity ||
        previous.stroke !== style.stroke ||
        previous.strokeWidth !== style.strokeWidth ||
        previous.pointSize !== style.pointSize ||
        previous.labelField !== style.labelField
      ) {
        this.restyle(managed);
      }
    } else if (!previous || previous.colormap !== style.colormap) {
      (layer.getSource() as XYZ).setUrl(
        rasterTileUrl(
          managed.meta.id,
          style.colormap,
          managed.meta.data_version,
        ),
      );
    }
  }

  private isDataLayer(layer: BaseLayer): boolean {
    return typeof layer.get("layerId") === "string";
  }

  // ------------------------------------------------------------- navigation

  /**
   * Zoom to an extent in EPSG:3857.
   *
   * @param extent - Target extent.
   * @param maxZoom - Do not zoom in further than this (points, tiny layers).
   */
  zoomToExtent(extent: Extent, maxZoom = 16): void {
    if (!extent.every(Number.isFinite) || isEmpty(extent)) {
      return;
    }
    this.map.getView().fit(extent, {
      padding: [40, 40, 40, 40],
      maxZoom,
      duration: 300,
    });
  }

  /**
   * Zoom to a layer's bounding box.
   *
   * @param layer - Layer metadata.
   */
  zoomToLayer(layer: LayerMetadata): void {
    if (layer.bbox) {
      this.zoomToExtent(layer.bbox as Extent);
    }
  }

  /**
   * Zoom to features; single points get some space around them.
   *
   * @param extent - Extent of the features in EPSG:3857.
   */
  zoomToFeatures([minX, minY, maxX, maxY]: Extent): void {
    const padX = Math.max(0, (MIN_ZOOM_EXTENT - (maxX - minX)) / 2);
    const padY = Math.max(0, (MIN_ZOOM_EXTENT - (maxY - minY)) / 2);
    this.zoomToExtent([minX - padX, minY - padY, maxX + padX, maxY + padY]);
  }

  /** Extent of the current view in EPSG:3857. */
  getExtent(): BBox {
    return this.map
      .getView()
      .calculateExtent(this.map.getSize() ?? [1, 1]) as BBox;
  }

  /** Zoom out to the whole world. */
  zoomFull(): void {
    this.map.getView().fit(WORLD_EXTENT, { duration: 300 });
  }

  /**
   * Zoom by whole levels.
   *
   * @param delta - Levels to zoom in (positive) or out (negative).
   * @param anchor - Point to keep fixed, defaults to the centre.
   */
  animateZoom(delta: number, anchor?: number[]): void {
    const view = this.map.getView();
    const zoom = view.getZoom();
    if (zoom === undefined) {
      return;
    }
    view.animate({
      zoom: view.getConstrainedZoom(zoom + delta),
      anchor,
      duration: 250,
    });
  }

  /**
   * Set the map scale at the view centre.
   *
   * @param scale - Scale denominator (the `x` in 1:x).
   */
  setScale(scale: number): void {
    const view = this.map.getView();
    const center = view.getCenter();
    if (!center) {
      return;
    }
    // Scale is true at the centre; convert ground to projected resolution.
    const pointRes = getPointResolution("EPSG:3857", 1, center);
    view.animate({
      resolution: resolutionFromScale(scale) / pointRes,
      duration: 250,
    });
  }

  /** Current centre and zoom, for saving. */
  getView(): SavedView {
    const view = this.map.getView();
    const [x, y] = view.getCenter() ?? [0, 0];
    return { center: [x, y], zoom: view.getZoom() ?? 2 };
  }

  /** Go back to the previous extent. */
  back(): void {
    this.goToHistory(this.historyIndex - 1);
  }

  /** Go forward to the next extent. */
  forward(): void {
    this.goToHistory(this.historyIndex + 1);
  }

  private goToHistory(index: number): void {
    const entry = this.history[index];
    if (!entry) {
      return;
    }
    this.historyIndex = index;
    this.navigating = true;
    this.map.getView().animate({
      center: entry.center,
      resolution: entry.resolution,
      duration: 250,
    });
  }

  private onMoveEnd(): void {
    const view = this.map.getView();
    const center = view.getCenter();
    const resolution = view.getResolution();
    if (!center || resolution === undefined) {
      return;
    }
    if (this.navigating) {
      this.navigating = false;
    } else {
      const last = this.history[this.historyIndex];
      if (
        !last ||
        last.resolution !== resolution ||
        last.center[0] !== center[0] ||
        last.center[1] !== center[1]
      ) {
        this.history = this.history.slice(0, this.historyIndex + 1);
        this.history.push({ center: [...center], resolution });
        if (this.history.length > MAX_HISTORY) {
          this.history.shift();
        }
        this.historyIndex = this.history.length - 1;
      }
    }
    const groundRes = getPointResolution("EPSG:3857", resolution, center);
    this.callbacks.onView?.({
      zoom: view.getZoom() ?? 0,
      scale: scaleFromResolution(groundRes),
      canBack: this.historyIndex > 0,
      canForward: this.historyIndex < this.history.length - 1,
    });
  }

  // ------------------------------------------------------------------ tools

  /**
   * Activate a map tool.
   *
   * @param tool - Tool to activate.
   */
  setTool(tool: Tool): void {
    this.tool = tool;
    this.stopDraw();
    this.zoomInBox.setActive(tool === "zoomIn");
    this.zoomOutBox.setActive(tool === "zoomOut");
    this.dragPan?.setActive(tool !== "zoomIn" && tool !== "zoomOut");
    const editTool = isEditTool(tool) ? tool : null;
    this.editor.setTool(editTool);
    this.doubleClickZoom?.setActive(!editTool);
    const cursor: Partial<Record<Tool, string>> = {
      pan: "",
      zoomIn: "zoom-in",
      zoomOut: "zoom-out",
      identify: "help",
      measureLine: "crosshair",
      measureArea: "crosshair",
      select: "default",
    };
    this.target.style.cursor = cursor[tool] ?? "crosshair";
    if (tool === "measureLine" || tool === "measureArea") {
      this.startDraw(tool === "measureLine" ? "LineString" : "Polygon");
    }
  }

  /** Remove the identify highlight only. */
  clearHighlight(): void {
    this.highlightSource.clear();
  }

  /** Remove measurements and the identify highlight. */
  clearGraphics(): void {
    this.measureSource.clear();
    this.highlightSource.clear();
    for (const overlay of this.measureOverlays) {
      this.map.removeOverlay(overlay);
    }
    this.measureOverlays.length = 0;
  }

  private identify(pixel: number[], coordinate: number[]): void {
    const results: IdentifyResult[] = [];
    this.highlightSource.clear();
    this.map.forEachFeatureAtPixel(
      pixel,
      (feature, layer) => {
        const id = layer?.get("layerId") as string | undefined;
        const managed = id ? this.layers.get(id) : undefined;
        if (!managed) {
          return undefined;
        }
        const properties = { ...feature.getProperties() };
        delete properties[MVT_LAYER_ATTRIBUTE];
        delete properties["geometry"];
        const geometry = feature.getGeometry();
        results.push({
          layerId: managed.meta.id,
          layerName: managed.meta.name,
          geometryType: geometry?.getType() ?? "",
          properties,
        });
        if (feature instanceof RenderFeature) {
          this.highlightSource.addFeature(toFeature(feature));
        }
        return results.length >= 25 ? true : undefined;
      },
      {
        hitTolerance: IDENTIFY_TOLERANCE,
        layerFilter: (l) => this.isDataLayer(l) && l.getVisible(),
      },
    );
    const [lon, lat] = toLonLat(coordinate);
    this.callbacks.onIdentify?.(results, [lon, lat]);
  }

  private startDraw(type: "LineString" | "Polygon"): void {
    const draw = new Draw({
      source: this.measureSource,
      type,
      style: MEASURE_STYLE,
    });
    const element = document.createElement("div");
    element.className = "ol-measure-tooltip ol-measure-tooltip-active";
    const tooltip = new Overlay({
      element,
      offset: [0, -14],
      positioning: "bottom-center",
      stopEvent: false,
    });
    this.map.addOverlay(tooltip);
    this.measureOverlays.push(tooltip);

    draw.on("drawstart", (event) => {
      const geometry = event.feature.getGeometry();
      if (!geometry) {
        return;
      }
      this.drawKey = geometry.on("change", () => {
        element.textContent = measureText(geometry);
        const position =
          geometry instanceof Polygon
            ? geometry.getInteriorPoint().getCoordinates()
            : (geometry as LineString).getLastCoordinate();
        tooltip.setPosition(position);
      });
    });
    draw.on("drawend", (event) => {
      const geometry = event.feature.getGeometry();
      element.className = "ol-measure-tooltip ol-measure-tooltip-static";
      if (geometry) {
        const text = measureText(geometry);
        element.textContent = text;
        this.callbacks.onMeasure?.(text);
      }
      if (this.drawKey) {
        unByKey(this.drawKey);
        this.drawKey = null;
      }
      // A fresh tooltip for the next measurement.
      this.stopDraw(false);
      this.startDraw(type);
    });
    this.draw = draw;
    this.drawTooltip = tooltip;
    this.map.addInteraction(draw);
  }

  private stopDraw(removeTooltip = true): void {
    if (this.drawKey) {
      unByKey(this.drawKey);
      this.drawKey = null;
    }
    if (this.draw) {
      this.map.removeInteraction(this.draw);
      this.draw = null;
    }
    if (removeTooltip && this.drawTooltip) {
      // The unfinished measurement's tooltip; finished ones stay.
      this.map.removeOverlay(this.drawTooltip);
      this.measureOverlays.splice(
        this.measureOverlays.indexOf(this.drawTooltip),
        1,
      );
    }
    this.drawTooltip = null;
  }
}
