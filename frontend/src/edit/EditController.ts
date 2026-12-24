/**
 * Editing on the map: turns pointer events into changes of an
 * {@link EditSession}.
 *
 * One OpenLayers interaction handles all tools, because each of them needs the
 * same steps: pointer, then snapping, then the locks of the construction panel.
 *
 * @module
 */
import type Feature from "ol/Feature";
import FeatureOl from "ol/Feature";
import type MapBrowserEvent from "ol/MapBrowserEvent";
import type OlMap from "ol/Map";
import { unByKey } from "ol/Observable";
import type { EventsKey } from "ol/events";
import MultiPoint from "ol/geom/MultiPoint";
import { fromExtent } from "ol/geom/Polygon";
import Interaction from "ol/interaction/Interaction";
import VectorLayer from "ol/layer/Vector";
import VectorSource from "ol/source/Vector";

import {
  type EditGeometry,
  type LayerMetadata,
  type OffsetJoin,
  type Position,
  offsetGeometry,
  saveFeatures,
} from "../api";
import type { LayerStyle } from "../map/symbology";
import { createStyleFunction } from "../map/vectorStyle";
import {
  type Base,
  type Locks,
  NO_LOCKS,
  type Reading,
  angleOf,
  constrain,
  directionAt,
  isDefined,
  read,
  toMapUnits,
} from "./construction";
import { FeatureLoader, type LoadStatus } from "./FeatureLoader";
import {
  type Family,
  at,
  closeRing,
  distance,
  distanceTo,
  distanceToPath,
  familyOf,
  forEachSegment,
  fromParts,
  isMulti,
  mapPositions,
  nearestOnSegment,
  pathsOf,
  samePlace,
  x,
  y,
} from "./geometryOps";
import { markerFeature, previewFeature, toOl } from "./overlay";
import { merge, split } from "./overlayOps";
import { type Edit, EditSession, type FeatureState } from "./session";
import {
  addPart,
  addRing,
  deletePart,
  deleteRing,
  holeAt,
  reshape,
  simplify,
} from "./shapeOps";
import { SnapLayers } from "./SnapLayers";
import {
  DEFAULT_SNAPPING,
  type Snap,
  type SnapSettings,
  type SnapSource,
  findSnap,
  ruleFor,
} from "./snapping";
import {
  type EditTool,
  type GrabTool,
  isGrabTool,
  isSketchTool,
  layerFamily,
} from "./tools";
import {
  type Box,
  boxOf,
  joinNeighbours,
  moveShared,
  newVertices,
  removeShared,
} from "./topology";
import { isValid } from "./validity";

/** What the UI shows about the edit session. */
export type EditState = {
  /** Layer being edited. */
  layerId: string;
  /** Kind of geometry in the layer. */
  family: Family | null;
  /** Whether there is something to save. */
  dirty: boolean;
  /** Whether a save is under way. */
  busy: boolean;
  undoLabel: string | null;
  redoLabel: string | null;
  /** Loading of the features in view. */
  status: LoadStatus;
  /** Why loading failed. */
  error: string;
  /** Number of points drawn so far. */
  sketched: number;
  /** Whether something was picked up and waits for its new place. */
  holding: boolean;
  /** Whether the next click picks a line to follow. */
  picking: "parallel" | "perpendicular" | null;
  locks: Locks;
  /** Layers with too many features in view to snap to. */
  snapTooMany: string[];
};

/** Kind of a message to the user. */
export type MessageKind = "info" | "error";

/** Events of the editor. */
export type EditCallbacks = {
  /** The session, the sketch or the locks changed. `null` after stopping. */
  onState?: (state: EditState | null) => void;
  /** Distance, angle and coordinates at the pointer. */
  onReading?: (reading: Reading | null) => void;
  /** The user selected features. */
  onSelection?: (ids: Set<number>) => void;
  /** A new feature was drawn and waits for {@link EditController.addDrawn}. */
  onDrawn?: (geometry: EditGeometry) => void;
  /** Something the user should know. */
  onMessage?: (text: string, kind: MessageKind) => void;
};

type Grab = {
  tool: GrabTool;
  label: string;
  /** Features drawn in the preview instead of at their old place. */
  ids: ReadonlySet<number>;
  /** Where the pointer took hold. */
  start: Position;
  /** Centre of a rotation or scaling. */
  centre?: Position;
  /** Vertex being moved. */
  vertex?: Position;
  /** Whether the vertex is new, so that putting it back is a change too. */
  isNew?: boolean;
  /** The change when it is put down at a place. */
  edits: (to: Position) => Edit[];
  dragged: boolean;
  /** Picked up with a click: the next click puts it down. */
  hanging: boolean;
};

/** Pixels around the pointer in which a feature or vertex is found. */
const REACH = 10;
/** A second click this close and this soon is part of a double click. */
const REPEAT_PIXELS = 6;
const REPEAT_MS = 400;
const LOAD_DELAY = 250;
/** Vertex marks are left out beyond this number, they would cover the map. */
const MAX_MARKS = 3000;
/** Shapes are only checked at once when few of them changed. */
const MAX_CHECKED = 20;

const shift = (geometry: EditGeometry, dx: number, dy: number) =>
  mapPositions(geometry, (p) => [x(p) + dx, y(p) + dy]);

/** Turn a geometry counter-clockwise around a centre. */
function rotate(geometry: EditGeometry, centre: Position, degrees: number) {
  const cos = Math.cos((degrees * Math.PI) / 180);
  const sin = Math.sin((degrees * Math.PI) / 180);
  return mapPositions(geometry, (p) => {
    const dx = x(p) - x(centre);
    const dy = y(p) - y(centre);
    return [x(centre) + dx * cos - dy * sin, y(centre) + dx * sin + dy * cos];
  });
}

const scale = (geometry: EditGeometry, centre: Position, factor: number) =>
  mapPositions(geometry, (p) => [
    x(centre) + (x(p) - x(centre)) * factor,
    y(centre) + (y(p) - y(centre)) * factor,
  ]);

/** Edits one layer at a time. Owned by `MapController`. */
export class EditController {
  private readonly interaction: Interaction;
  private readonly viewport: HTMLElement;
  private readonly source = new VectorSource({ wrapX: false });
  private readonly layer = new VectorLayer({
    source: this.source,
    updateWhileInteracting: true,
    updateWhileAnimating: true,
    visible: false,
  });
  private readonly preview = new VectorSource({ wrapX: false });
  private readonly previewLayer = new VectorLayer({
    source: this.preview,
    updateWhileInteracting: true,
    updateWhileAnimating: true,
    zIndex: 10_002,
  });
  private readonly snapLayers = new SnapLayers(() => this.emit());
  private readonly keys: EventsKey[] = [];

  private meta: LayerMetadata | null = null;
  private session = new EditSession();
  private loader: FeatureLoader | null = null;
  private loadTimer: ReturnType<typeof setTimeout> | undefined;
  private hiddenIds: ReadonlySet<number> = new Set();
  private shown = new Map<number, { state: FeatureState; feature: Feature }>();
  private style: LayerStyle | null = null;
  private selection: ReadonlySet<number> = new Set();
  private busy = false;

  private tool: EditTool | null = null;
  private pointer: Position | null = null;
  private snap: Snap | null = null;
  private sketch: Position[] = [];
  private grab: Grab | null = null;
  private box: { from: Position; to: Position; dragged: boolean } | null = null;
  private drawn: EditGeometry | null = null;
  private trial: EditGeometry[] = [];
  private skipClick = false;
  private lastClick: { pixel: number[]; time: number } | null = null;
  private repeated = false;

  private locks: Locks = NO_LOCKS;
  private picking: EditState["picking"] = null;
  private snapping: SnapSettings = DEFAULT_SNAPPING;
  private snapCandidates: LayerMetadata[] = [];

  /**
   * @param map - Map to edit on.
   * @param callbacks - Event handlers.
   * @param onHidden - Called with the ids that the tiles must not draw,
   *   because the editor draws them.
   */
  constructor(
    private readonly map: OlMap,
    private readonly callbacks: EditCallbacks,
    private readonly onHidden: (
      layerId: string,
      ids: ReadonlySet<number>,
    ) => void,
  ) {
    this.interaction = new Interaction({
      handleEvent: (event) => this.handle(event),
    });
    map.addLayer(this.layer);
    map.addLayer(this.previewLayer);
    map.addInteraction(this.interaction);
    this.keys.push(
      map.on("moveend", () => {
        this.scheduleLoad();
        this.drawPreview();
      }),
    );
    this.viewport = map.getViewport() as HTMLElement;
    this.viewport.addEventListener("contextmenu", this.onContextMenu);
  }

  /** Release the listeners. */
  dispose(): void {
    clearTimeout(this.loadTimer);
    this.loader?.reset();
    this.snapLayers.sync([]);
    unByKey(this.keys);
    this.viewport.removeEventListener("contextmenu", this.onContextMenu);
  }

  // ---------------------------------------------------------------- session

  /** Id of the layer being edited. */
  get layerId(): string | null {
    return this.meta?.id ?? null;
  }

  /** Features of the session by id, with the changes so far. */
  get features(): ReadonlyMap<number, FeatureState> {
    return this.session.features;
  }

  /** Start editing a layer. */
  start(meta: LayerMetadata): void {
    this.stop();
    this.meta = meta;
    this.session = new EditSession();
    this.loader = new FeatureLoader(meta.id, (features) => {
      if (features) {
        const keep = new Set([...this.selection, ...(this.grab?.ids ?? [])]);
        this.session.load(features, keep);
        this.refresh();
      }
      this.emit();
    });
    this.syncSnapLayers();
    this.emit();
    this.loadView();
  }

  /** Stop editing. Changes that are not saved are lost. */
  stop(): void {
    if (!this.meta) return;
    const { id } = this.meta;
    clearTimeout(this.loadTimer);
    this.loader?.reset();
    this.loader = null;
    this.reset();
    this.meta = null;
    this.selection = new Set();
    this.busy = false;
    this.session = new EditSession();
    this.shown.clear();
    this.source.clear(true);
    this.hiddenIds = new Set();
    this.onHidden(id, this.hiddenIds);
    this.syncSnapLayers();
    this.update();
    this.callbacks.onState?.(null);
  }

  /** Follow the position and style of the edited layer. */
  setAppearance(style: LayerStyle, zIndex: number): void {
    this.layer.setZIndex(zIndex);
    this.layer.setVisible(style.visible);
    this.layer.setOpacity(style.opacity);
    if (this.style === style) return;
    this.style = style;
    this.restyle();
  }

  /** Show which features are selected. */
  setSelection(ids: ReadonlySet<number>): void {
    if (ids === this.selection) return;
    this.selection = ids;
    this.trial = [];
    this.restyle();
    this.drawPreview();
  }

  /**
   * Store the changes.
   *
   * @returns The changed layer, or `null` if there was nothing to save.
   * @throws The request error, see `saveProblem` in `api.ts`.
   */
  async save(
    options: { overwrite?: boolean; allowInvalid?: boolean } = {},
  ): Promise<LayerMetadata | null> {
    const { meta, session } = this;
    if (!meta || this.busy || !session.isDirty) return null;
    this.reset();
    this.busy = true;
    // A load that began before the save would bring the old state back.
    this.loader?.reset();
    this.emit();
    try {
      const result = await saveFeatures(meta.id, {
        ...session.payload(),
        overwrite: options.overwrite ?? false,
        allow_invalid: options.allowInvalid ?? false,
      });
      if (this.session !== session) return result.layer;
      this.meta = result.layer;
      session.saved(result);
      const ids = new Map(result.saved.map(({ id, fid }) => [id, fid]));
      this.select([...this.selection].map((id) => ids.get(id) ?? id));
      this.refresh();
      return result.layer;
    } finally {
      if (this.session === session) {
        this.busy = false;
        this.emit();
        this.loadView();
      }
    }
  }

  /** Drop all changes since the last save. */
  discard(): void {
    if (this.busy) return;
    this.reset();
    this.session.discard();
    this.afterChange();
  }

  /** Remove the last point of the sketch, or revert the last change. */
  undo(): void {
    if (this.busy || this.drawn) return;
    if (this.grab) this.cancel();
    else if (this.sketch.length > 0) {
      this.sketch.pop();
      this.update();
    } else {
      this.session.undo();
      this.afterChange();
    }
  }

  /** Repeat the last reverted change. */
  redo(): void {
    if (this.busy || this.drawn || this.grab || this.sketch.length > 0) return;
    this.session.redo();
    this.afterChange();
  }

  // ------------------------------------------------------------------ tools

  /** Switch to a tool. `null` leaves the map to the other tools. */
  setTool(tool: EditTool | null): void {
    if (tool === this.tool) return;
    this.reset();
    this.tool = tool;
    this.pointer = null;
    this.update();
  }

  /** Change what the pointer snaps to. */
  setSnapping(settings: SnapSettings, layers: LayerMetadata[]): void {
    this.snapping = settings;
    this.snapCandidates = layers;
    this.syncSnapLayers();
  }

  /** Lock or free construction values. */
  setLocks(locks: Partial<Locks>): void {
    this.locks = { ...this.locks, ...locks };
    this.update();
  }

  /** Let the next click pick a line that the segment follows. */
  pickDirection(mode: EditState["picking"]): void {
    this.picking = mode;
    this.update();
  }

  /**
   * Give up what is going on, one thing at a time.
   *
   * @returns Whether there was something to give up.
   */
  cancel(): boolean {
    if (this.picking) this.picking = null;
    else if (this.grab || this.box || this.sketch.length > 0 || this.drawn) {
      this.reset();
    } else if (this.locks !== NO_LOCKS) this.locks = NO_LOCKS;
    else return false;
    this.update();
    return true;
  }

  /** Enter: place the point if the locks define it, otherwise finish. */
  enter(): void {
    if (this.busy || this.drawn || this.placeLocked()) return;
    if (this.sketch.length > 0) this.finish();
  }

  /**
   * Place the point if the locks leave only one possible place.
   *
   * @returns Whether it was placed.
   */
  placeLocked(): boolean {
    if (this.busy || this.drawn) return false;
    const base = this.base();
    if (!isDefined(base, this.locks) || !(this.grab || this.isSketching())) {
      return false;
    }
    const near = this.pointer ?? base?.point ?? [0, 0];
    const point = constrain(near, base, this.locks);
    if (this.grab) this.putDown(point);
    else this.addPoint(point);
    return true;
  }

  // ---------------------------------------------------------------- actions

  /** Add the feature that was drawn, with its attribute values. */
  addDrawn(values: Record<string, string | null>): void {
    const geometry = this.drawn;
    if (!geometry) return;
    this.drawn = null;
    const id = this.session.newId();
    this.commit("Add feature", [{ id, after: { geometry, values } }]);
    this.select([id]);
  }

  /** Forget the feature that was drawn. */
  dropDrawn(): void {
    this.drawn = null;
    this.update();
  }

  /** Delete the vertex under the pointer, or else the selected features. */
  deleteSelected(): void {
    if (this.busy || this.drawn || this.sketch.length > 0) return;
    if (this.tool === "vertex") {
      const vertex =
        this.grab?.vertex ??
        (this.pointer && this.vertexAt(this.pointer)?.place);
      const isNew = this.grab?.isNew;
      const ids = this.grab?.ids;
      if (vertex) {
        this.reset();
        if (!isNew) this.deleteVertex(vertex, ids);
        this.update();
        return;
      }
    }
    const ids = this.selected().map(([id]) => id);
    if (ids.length === 0) {
      this.say("Select the features to delete first.");
      return;
    }
    this.reset();
    this.commit(
      ids.length === 1 ? "Delete feature" : `Delete ${ids.length} features`,
      ids.map((id) => ({ id, after: null })),
    );
    this.select([]);
  }

  /** Join the selected features. `keep` is the one whose attributes stay. */
  mergeSelected(keep: number): void {
    const chosen = this.selected();
    const kept = this.session.features.get(keep);
    if (this.busy || !kept || chosen.length < 2) return;
    const geometry = merge(chosen.map(([, state]) => state.geometry));
    if (!geometry) {
      this.say("These features cannot be merged.", "error");
      return;
    }
    this.commit("Merge features", [
      { id: keep, after: { ...kept, geometry } },
      ...chosen
        .filter(([id]) => id !== keep)
        .map(([id]) => ({ id, after: null })),
    ]);
    this.select([keep]);
  }

  /** Turn the selected features clockwise around their common centre. */
  rotateSelected(degrees: number): void {
    this.transform("Rotate", (geometry, centre) =>
      rotate(geometry, centre, -degrees),
    );
  }

  /** Resize the selected features from their common centre. */
  scaleSelected(factor: number): void {
    this.transform("Scale", (geometry, centre) =>
      scale(geometry, centre, factor),
    );
  }

  /** Show what {@link EditController.simplifySelected} would do. */
  previewSimplify(metres: number | null): void {
    this.trial =
      metres === null
        ? []
        : this.selected().map(([, { geometry }]) =>
            simplify(geometry, this.mapUnits(metres, geometry)),
          );
    this.drawPreview();
  }

  /** Remove vertices that change the shape by less than a distance. */
  simplifySelected(metres: number): void {
    this.trial = [];
    this.transform("Simplify", (geometry) =>
      simplify(geometry, this.mapUnits(metres, geometry)),
    );
  }

  /**
   * Offset the selected lines or polygons.
   *
   * @param metres - Distance on the ground. Lines move to the left of their
   *   direction, polygons grow; negative values do the opposite.
   * @param options - Corner style, and whether to change the features or to
   *   add new ones.
   */
  async offsetSelected(
    metres: number,
    options: { join: OffsetJoin; replace: boolean },
  ): Promise<void> {
    const chosen = this.selected();
    if (this.busy || !this.needSelection(chosen)) return;
    const { session } = this;
    this.busy = true;
    this.emit();
    let edits: Edit[];
    try {
      const shapes = await Promise.all(
        chosen.map(([, { geometry }]) =>
          offsetGeometry(
            geometry,
            Math.sign(metres) * this.mapUnits(Math.abs(metres), geometry),
            options.join,
          ),
        ),
      );
      edits = chosen.map(([id, state], i) => {
        const geometry = this.likeLayer(at(shapes, i));
        return options.replace
          ? { id, after: { ...state, geometry } }
          : { id: session.newId(), after: this.copyOf(id, state, geometry) };
      });
    } finally {
      if (this.session === session) {
        this.busy = false;
        this.emit();
      }
    }
    if (this.session !== session) return;
    this.commit("Offset", edits);
    this.select(edits.map((edit) => edit.id));
  }

  // ----------------------------------------------------------------- events

  private handle(event: MapBrowserEvent): boolean {
    if (!this.tool || !this.meta || this.busy || this.drawn) return true;
    const { originalEvent } = event;
    const place = event.coordinate as Position;
    switch (event.type as string) {
      case "pointermove":
        this.pointer = place;
        this.track();
        return true;
      case "pointerdown": {
        this.skipClick = false;
        if ((event.activePointers?.length ?? 1) > 1) {
          // A second finger means pinch zoom.
          if (this.grab && !this.grab.hanging) this.grab = null;
          this.box = null;
          this.update();
          return true;
        }
        const { button, shiftKey } = originalEvent as PointerEvent;
        if (button !== 0 || this.picking) return true;
        this.pointer = place;
        if (this.tool === "select" && shiftKey) {
          this.box = { from: place, to: place, dragged: false };
          return false;
        }
        if (!isGrabTool(this.tool) || this.grab) return true;
        this.grab = this.pickUp(this.tool, place);
        this.update();
        return !this.grab;
      }
      case "pointerdrag":
        if (this.box) this.box = { ...this.box, to: place, dragged: true };
        else if (this.grab && !this.grab.hanging) this.grab.dragged = true;
        else return true;
        this.pointer = place;
        this.track();
        return false;
      case "pointerup":
        if (this.box) {
          if (this.box.dragged) this.selectBox(this.box.from, this.box.to);
          this.box = null;
          this.drawPreview();
          return false;
        }
        if (!this.grab || this.grab.hanging) return true;
        this.pointer = place;
        if (this.grab.dragged) this.putDown(this.locate(place));
        else {
          this.grab.hanging = true;
          this.skipClick = true;
          this.emit();
        }
        return false;
      case "click":
        this.onClick(event);
        return false;
      case "singleclick":
        return false;
      case "dblclick":
        // OpenLayers reports two fast clicks anywhere as a double click.
        if (this.repeated && this.sketch.length > 0) this.finish();
        return false;
      default:
        return true;
    }
  }

  private onClick(event: MapBrowserEvent): void {
    const place = event.coordinate as Position;
    const { pixel } = event;
    const now = performance.now();
    const last = this.lastClick;
    this.repeated =
      last !== null &&
      now - last.time < REPEAT_MS &&
      distance(last.pixel, pixel) <= REPEAT_PIXELS;
    this.lastClick = { pixel, time: now };
    this.pointer = place;
    if (this.skipClick) {
      this.skipClick = false;
      return;
    }
    if (this.picking) {
      this.pickLine(place);
      return;
    }
    if (this.grab) {
      // The second click of a double click is not meant to put it down.
      if (!this.repeated) this.putDown(this.locate(place));
      return;
    }
    if (this.isSketching()) {
      if (!this.repeated || this.sketch.length === 0) {
        this.addPoint(this.locate(place));
      }
      return;
    }
    switch (this.tool) {
      case "fillRing":
      case "deleteRing":
      case "deletePart":
        this.changePartAt(place);
        return;
      case "vertex":
        this.callbacks.onSelection?.(new Set(this.idAt(place)));
        return;
      default: {
        const { shiftKey, ctrlKey, metaKey } =
          event.originalEvent as PointerEvent;
        this.selectAt(place, shiftKey || ctrlKey || metaKey);
      }
    }
  }

  private readonly onContextMenu = (event: Event): void => {
    if (!this.tool || !this.meta) return;
    event.preventDefault();
    if (this.busy || this.drawn) return;
    if (this.sketch.length > 0 && !this.picking) this.finish();
    else this.cancel();
  };

  // -------------------------------------------------------------- selecting

  /** Features touching a box, with their states. */
  private inBox(box: Box): Map<number, FeatureState> {
    const found = new Map<number, FeatureState>();
    for (const feature of this.source.getFeaturesInExtent(box)) {
      const id = Number(feature.getId());
      const state = this.session.features.get(id);
      if (state) found.set(id, state);
    }
    return found;
  }

  private around(place: Position, radius: number): Box {
    return [
      x(place) - radius,
      y(place) - radius,
      x(place) + radius,
      y(place) + radius,
    ];
  }

  private get resolution(): number {
    return this.map.getView().getResolution() ?? 1;
  }

  /** The selected features that still exist. */
  private selected(): [number, FeatureState][] {
    return [...this.selection].flatMap((id) => {
      const state = this.session.features.get(id);
      return state ? [[id, state] as [number, FeatureState]] : [];
    });
  }

  /** The feature at a place, as a list of none or one. */
  private idAt(place: Position): number[] {
    const reach = REACH * this.resolution;
    let best: { id: number; score: number } | null = null;
    for (const [id, { geometry }] of this.inBox(this.around(place, reach))) {
      const off = distanceTo(place, geometry);
      if (off > reach) continue;
      // A selected feature wins, so that it stays selected when picked up.
      const score = this.selection.has(id) ? off - 2 * reach : off;
      if (!best || score <= best.score) best = { id, score };
    }
    return best ? [best.id] : [];
  }

  private select(ids: number[]): void {
    const next = new Set(ids);
    this.setSelection(next);
    this.callbacks.onSelection?.(next);
  }

  private selectAt(place: Position, toggle: boolean): void {
    const hits = this.idAt(place);
    if (!toggle) {
      this.select(hits);
      return;
    }
    const next = new Set(this.selection);
    for (const id of hits) if (!next.delete(id)) next.add(id);
    this.select([...next]);
  }

  private selectBox(from: Position, to: Position): void {
    const box = boxOf([from, to]);
    const ids = this.source
      .getFeaturesInExtent(box)
      .filter((feature) => feature.getGeometry()?.intersectsExtent(box))
      .map((feature) => Number(feature.getId()));
    this.select([...new Set([...this.selection, ...ids])]);
  }

  private needSelection(chosen: unknown[]): boolean {
    if (chosen.length > 0) return true;
    this.say("Select one or more features first.");
    return false;
  }

  // ------------------------------------------------------ snapping and locks

  private syncSnapLayers(): void {
    const { meta, snapping } = this;
    this.snapLayers.sync(
      meta && snapping.enabled
        ? this.snapCandidates.filter(
            ({ id }) => id !== meta.id && ruleFor(snapping, id),
          )
        : [],
    );
    if (!meta) return;
    this.scheduleLoad();
    this.emit();
  }

  private snapSources(place: Position): SnapSource[] {
    const { meta, snapping, grab } = this;
    if (!meta || !snapping.enabled) return [];
    return [meta.id, ...this.snapLayers.ids()].flatMap((id) => {
      const rule = ruleFor(snapping, id);
      if (!rule) return [];
      const tolerance =
        rule.unit === "px"
          ? rule.tolerance * this.resolution
          : toMapUnits(rule.tolerance, place);
      const box = this.around(place, tolerance);
      if (id !== meta.id) {
        const targets = this.snapLayers
          .near(id, box)
          .map((geometry) => ({ geometry }));
        return [{ targets, types: rule.types, tolerance }];
      }
      const targets = [...this.inBox(box)].flatMap(([fid, { geometry }]) => {
        if (!grab?.ids.has(fid) || grab.tool === "copy") return [{ geometry }];
        if (!grab.vertex) return [];
        const [edit] = moveShared(
          new Map([[fid, { geometry, values: {} }]]),
          grab.vertex,
          grab.vertex,
        );
        return edit?.after
          ? [{ geometry: edit.after.geometry, moving: grab.vertex }]
          : [];
      });
      return [{ targets, types: rule.types, tolerance }];
    });
  }

  private base(): Base | null {
    if (this.grab) return { point: this.grab.start, previousAngle: null };
    const point = this.sketch.at(-1);
    const before = this.sketch.at(-2);
    return point
      ? { point, previousAngle: before ? angleOf(before, point) : null }
      : null;
  }

  /** The place that the pointer stands for, after snapping and locks. */
  private locate(place: Position): Position {
    this.snap = null;
    if (this.grab?.centre) return place;
    const snap = findSnap(place, this.snapSources(place));
    const point = constrain(snap?.point ?? place, this.base(), this.locks);
    if (snap && samePlace(snap.point, point)) this.snap = snap;
    return point;
  }

  private pickLine(place: Position): void {
    const reach = REACH * this.resolution;
    const box = this.around(place, reach);
    const paths = [
      ...[...this.inBox(box).values()].map((state) => state.geometry),
      ...this.snapLayers.ids().flatMap((id) => this.snapLayers.near(id, box)),
    ]
      .flatMap(pathsOf)
      .filter(
        (path) => path.length > 1 && distanceToPath(place, path) <= reach,
      );
    if (paths.length === 0) {
      this.say("Click on a line or an edge.");
      return;
    }
    const turn = this.picking === "perpendicular" ? 90 : 0;
    this.picking = null;
    this.setLocks({ direction: directionAt(place, paths) + turn, angle: null });
  }

  // --------------------------------------------------------------- sketching

  private isSketching(): boolean {
    return this.tool !== null && isSketchTool(this.tool);
  }

  private sketchFamily(): Family | null {
    if (this.tool === "add") return layerFamily(this.meta?.geom_type ?? null);
    if (this.tool === "addRing") return "polygon";
    if (this.tool !== "addPart") return "line";
    const [target, ...others] = this.selected();
    return target && others.length === 0
      ? familyOf(target[1].geometry.type)
      : null;
  }

  private addPoint(point: Position): void {
    const family = this.sketchFamily();
    if (!family) {
      this.say(
        this.tool === "add"
          ? "New features cannot be drawn in a layer of mixed geometry types."
          : "Select the one feature that gets the new part first.",
      );
      return;
    }
    const last = this.sketch.at(-1);
    if (last && samePlace(last, point)) return;
    this.sketch.push(point);
    this.locks = { ...NO_LOCKS, relative: this.locks.relative };
    if (family === "point") this.finish();
    else this.update();
  }

  private finish(): void {
    const family = this.sketchFamily();
    const path = this.sketch;
    const shape = family === "polygon" ? closeRing(path) : path;
    if (!family || !shape || (family === "line" && path.length < 2)) {
      this.say(
        family === "polygon"
          ? "A polygon needs at least three points."
          : "A line needs at least two points.",
      );
      return;
    }
    this.reset();
    const geometry = fromParts(family, [[shape]], false);
    switch (this.tool) {
      case "add":
        this.offerDrawn(this.likeLayer(geometry));
        break;
      case "split":
        this.splitAlong(path);
        break;
      case "reshape":
        this.reshapeAlong(path);
        break;
      case "addRing":
        if (
          !this.changeFirst("Add ring", boxOf(shape), (g) =>
            familyOf(g.type) === "polygon" ? addRing(g, shape) : null,
          )
        ) {
          this.say("The hole must lie inside one polygon.", "error");
        }
        break;
      case "addPart":
        if (!this.changeFirst("Add part", null, (g) => addPart(g, geometry))) {
          this.say(
            "The new part must not overlap the feature or share an edge with it.",
            "error",
          );
        }
        break;
    }
    this.update();
  }

  private offerDrawn(geometry: EditGeometry): void {
    this.drawn = geometry;
    this.update();
    this.callbacks.onDrawn?.(geometry);
  }

  /** Make a geometry multi-part if the layer or the geometry needs it. */
  private likeLayer(geometry: EditGeometry): EditGeometry {
    if (isMulti(geometry) || !this.meta?.geom_type?.startsWith("Multi")) {
      return geometry;
    }
    const family = familyOf(geometry.type);
    const paths = pathsOf(geometry);
    return fromParts(family, [paths], true);
  }

  /** The features to cut: the selected ones, or all in a box. */
  private targets(box: Box): Map<number, FeatureState> {
    const chosen = this.selected();
    return chosen.length > 0 ? new Map(chosen) : this.inBox(box);
  }

  private copyOf(
    id: number,
    state: FeatureState,
    geometry: EditGeometry,
  ): FeatureState {
    return id < 0
      ? { ...state, geometry }
      : { geometry, values: {}, copyFrom: id };
  }

  private splitAlong(blade: Position[]): void {
    const edits: Edit[] = [];
    let count = 0;
    for (const [id, state] of this.targets(boxOf(blade))) {
      const result = split(state.geometry, blade);
      if (!result) continue;
      count += 1;
      edits.push({ id, after: { ...state, geometry: result.kept } });
      for (const piece of result.pieces) {
        edits.push({
          id: this.session.newId(),
          after: this.copyOf(id, state, piece),
        });
      }
    }
    if (count === 0) {
      this.say("The line does not cut any feature in two.", "error");
      return;
    }
    this.commit(count === 1 ? "Split feature" : "Split features", edits);
  }

  private reshapeAlong(line: Position[]): void {
    const edits: Edit[] = [];
    for (const [id, state] of this.targets(boxOf(line))) {
      const geometry = reshape(state.geometry, line);
      if (geometry) edits.push({ id, after: { ...state, geometry } });
    }
    if (edits.length === 0) {
      this.say(
        "The line must cross the edge of a feature twice, or start at the end of a line.",
        "error",
      );
      return;
    }
    this.commit("Reshape", edits);
  }

  /** Change the first feature that a function accepts. */
  private changeFirst(
    label: string,
    box: Box | null,
    change: (geometry: EditGeometry) => EditGeometry | null,
  ): boolean {
    const candidates = box ? this.targets(box) : new Map(this.selected());
    for (const [id, state] of candidates) {
      const geometry = change(state.geometry);
      if (!geometry) continue;
      this.commit(label, [{ id, after: { ...state, geometry } }]);
      return true;
    }
    return false;
  }

  private changePartAt(place: Position): void {
    const reach = REACH * this.resolution;
    if (this.tool === "deletePart") {
      const [id] = this.idAt(place);
      const state = id === undefined ? null : this.session.features.get(id);
      if (id === undefined || !state) return;
      const geometry = deletePart(state.geometry, place);
      if (geometry) {
        this.commit("Delete part", [{ id, after: { ...state, geometry } }]);
      } else this.say("This feature has only one part.");
      return;
    }
    for (const [id, state] of this.inBox(this.around(place, reach))) {
      if (familyOf(state.geometry.type) !== "polygon") continue;
      const hole = holeAt(state.geometry, place);
      if (!hole) continue;
      if (this.tool === "fillRing") {
        this.offerDrawn(this.likeLayer(fromParts("polygon", [[hole]], false)));
        return;
      }
      const geometry = deleteRing(state.geometry, place);
      if (!geometry) continue;
      this.commit("Delete ring", [{ id, after: { ...state, geometry } }]);
      return;
    }
    this.say("There is no hole here.");
  }

  // ----------------------------------------------------------------- moving

  /** The vertex near a place, or else the nearest place on an edge. */
  private vertexAt(
    place: Position,
  ): { id: number; place: Position; isNew: boolean } | null {
    const reach = REACH * this.resolution;
    type Hit = { id: number; place: Position; off: number };
    const vertices: Hit[] = [];
    const edges: Hit[] = [];
    for (const [id, { geometry }] of this.inBox(this.around(place, reach))) {
      // Selected features win where several share a vertex.
      const bonus = this.selection.has(id) ? reach / 1000 : 0;
      const add = (hits: Hit[], point: Position) => {
        const off = distance(point, place) - bonus;
        if (off <= reach) hits.push({ id, place: point.slice(0, 2), off });
      };
      for (const path of pathsOf(geometry)) {
        for (const p of path) add(vertices, p);
        forEachSegment(path, (a, b) =>
          add(edges, nearestOnSegment(place, a, b).point),
        );
      }
    }
    const nearest = (hits: Hit[]) =>
      hits.reduce<Hit | null>(
        (best, hit) => (best && best.off <= hit.off ? best : hit),
        null,
      );
    const vertex = nearest(vertices);
    const found = vertex ?? nearest(edges);
    return found && { id: found.id, place: found.place, isNew: !vertex };
  }

  private pickUp(tool: GrabTool, place: Position): Grab | null {
    const common = { tool, dragged: false, hanging: false };
    if (tool === "vertex") {
      const found = this.vertexAt(place);
      if (!found) return null;
      const state = this.session.features.get(found.id);
      if (!state) return null;
      const features = this.snapping.topological
        ? this.inBox(this.around(found.place, this.resolution))
        : new Map([[found.id, state]]);
      const edits = (to: Position) => moveShared(features, found.place, to);
      return {
        ...common,
        label: found.isNew ? "Add vertex" : "Move vertex",
        ids: new Set(edits(found.place).map((edit) => edit.id)),
        start: found.place,
        vertex: found.place,
        isNew: found.isNew,
        edits,
      };
    }

    const [hit] = this.idAt(place);
    if (hit === undefined) return null;
    if (!this.selection.has(hit)) this.select([hit]);
    const chosen = this.selected();
    const ids = new Set(chosen.map(([id]) => id));
    const each = (change: (geometry: EditGeometry) => EditGeometry): Edit[] =>
      chosen.map(([id, state]) => ({
        id,
        after: { ...state, geometry: change(state.geometry) },
      }));
    const many = chosen.length === 1 ? "feature" : `${chosen.length} features`;

    if (tool === "move" || tool === "copy") {
      // Taking hold of a corner lets the corner snap to its new place.
      const start =
        findSnap(place, this.snapSources(place))?.point ?? place.slice(0, 2);
      const move = (to: Position) => (geometry: EditGeometry) =>
        shift(geometry, x(to) - x(start), y(to) - y(start));
      const copies = chosen.map(() => this.session.newId());
      return {
        ...common,
        label: `${tool === "move" ? "Move" : "Copy"} ${many}`,
        ids,
        start,
        edits: (to) =>
          tool === "move"
            ? each(move(to))
            : chosen.map(([id, state], i) => ({
                id: at(copies, i),
                after: this.copyOf(id, state, move(to)(state.geometry)),
              })),
      };
    }

    const centre = this.centreOf(chosen);
    // Too close to the centre, the smallest move would turn it around.
    const start =
      distance(centre, place) < 5 * this.resolution
        ? [x(centre) + 50 * this.resolution, y(centre)]
        : place.slice(0, 2);
    return {
      ...common,
      label: `${tool === "rotate" ? "Rotate" : "Scale"} ${many}`,
      ids,
      start,
      centre,
      edits: (to) =>
        each((geometry) =>
          tool === "rotate"
            ? rotate(
                geometry,
                centre,
                angleOf(centre, to) - angleOf(centre, start),
              )
            : scale(
                geometry,
                centre,
                Math.max(0.001, distance(centre, to) / distance(centre, start)),
              ),
        ),
    };
  }

  private putDown(point: Position): void {
    const { grab } = this;
    if (!grab) return;
    const edits = grab.edits(point);
    this.reset();
    if (samePlace(point, grab.start) && !grab.isNew) {
      this.update();
      return;
    }
    this.commit(grab.label, edits);
    if (grab.tool === "copy") this.select(edits.map((edit) => edit.id));
  }

  private deleteVertex(place: Position, ids?: ReadonlySet<number>): void {
    const near = this.inBox(this.around(place, this.resolution));
    const only = ids ? [...ids] : [this.vertexAt(place)?.id];
    const features = this.snapping.topological
      ? near
      : new Map([...near].filter(([id]) => only.includes(id)));
    const edits = removeShared(features, place);
    if (edits) this.commit("Delete vertex", edits);
    else {
      this.say(
        "The shape needs this vertex. Delete the whole feature instead.",
        "error",
      );
    }
  }

  private centreOf(chosen: [number, FeatureState][]): Position {
    const [x1, y1, x2, y2] = boxOf(
      chosen.flatMap(([, { geometry }]) => pathsOf(geometry).flat()),
    );
    return [(x1 + x2) / 2, (y1 + y2) / 2];
  }

  private mapUnits(metres: number, geometry: EditGeometry): number {
    const [x1, y1, x2, y2] = boxOf(pathsOf(geometry).flat());
    return toMapUnits(metres, [(x1 + x2) / 2, (y1 + y2) / 2]);
  }

  private transform(
    label: string,
    change: (geometry: EditGeometry, centre: Position) => EditGeometry,
  ): void {
    const chosen = this.selected();
    if (this.busy || !this.needSelection(chosen)) return;
    this.reset();
    const centre = this.centreOf(chosen);
    this.commit(
      `${label} ${chosen.length === 1 ? "feature" : `${chosen.length} features`}`,
      chosen.map(([id, state]) => ({
        id,
        after: { ...state, geometry: change(state.geometry, centre) },
      })),
    );
  }

  // ----------------------------------------------------- state and drawing

  /** Store a change as one undo step, and check the new shapes. */
  private commit(label: string, edits: Edit[]): void {
    const shapes = edits.flatMap(({ after }) =>
      after ? [after.geometry] : [],
    );
    let joined = edits;
    if (this.snapping.topological && shapes.length > 0) {
      const before = edits.flatMap(({ id }) => {
        const state = this.session.features.get(id);
        return state ? [state.geometry] : [];
      });
      const near = this.inBox(boxOf(shapes.flatMap(pathsOf).flat()));
      for (const { id } of edits) near.delete(id);
      joined = joinNeighbours(near, edits, newVertices(before, shapes));
    }
    this.session.apply(label, joined);
    if (
      shapes.length <= MAX_CHECKED &&
      shapes.some((shape) => !isValid(shape))
    ) {
      this.say("The border of this shape crosses itself.", "error");
    }
    this.afterChange();
  }

  private say(text: string, kind: MessageKind = "info"): void {
    this.callbacks.onMessage?.(text, kind);
  }

  /** Drop everything that is unfinished. */
  private reset(): void {
    this.sketch = [];
    this.grab = null;
    this.box = null;
    this.drawn = null;
    this.trial = [];
    this.snap = null;
    this.picking = null;
    this.locks = NO_LOCKS;
  }

  private afterChange(): void {
    const left = [...this.selection].filter((id) =>
      this.session.features.has(id),
    );
    if (left.length < this.selection.size) this.select(left);
    this.refresh();
    this.update();
  }

  /** After a change of the tool state: tell the UI and draw. */
  private update(): void {
    this.emit();
    this.track();
  }

  private emit(): void {
    if (!this.meta) return;
    this.callbacks.onState?.({
      layerId: this.meta.id,
      family: layerFamily(this.meta.geom_type ?? null),
      dirty: this.session.isDirty,
      busy: this.busy,
      undoLabel: this.session.undoLabel,
      redoLabel: this.session.redoLabel,
      status: this.loader?.status ?? "loading",
      error: this.loader?.error ?? "",
      sketched: this.sketch.length,
      holding: this.grab !== null,
      picking: this.picking,
      locks: this.locks,
      snapTooMany: this.snapLayers.tooMany,
    });
  }

  private scheduleLoad(): void {
    clearTimeout(this.loadTimer);
    if (!this.meta) return;
    this.loadTimer = setTimeout(() => this.loadView(), LOAD_DELAY);
  }

  private loadView(): void {
    if (!this.meta || this.busy || !this.map.getSize()) return;
    const view = this.map.getView().calculateExtent() as Box;
    void this.loader?.load(view);
    this.snapLayers.load(view);
  }

  private restyle(): void {
    if (!this.style) return;
    const ids = this.grab?.tool === "copy" ? undefined : this.grab?.ids;
    this.layer.setStyle(
      createStyleFunction(
        { ...this.style, labelField: null },
        this.selection,
        ids,
      ),
    );
  }

  /** Bring the drawn features in line with the session. */
  private refresh(): void {
    const { features } = this.session;
    for (const [id, { feature }] of this.shown) {
      if (features.has(id)) continue;
      this.source.removeFeature(feature);
      this.shown.delete(id);
    }
    const added: Feature[] = [];
    for (const [id, state] of features) {
      const entry = this.shown.get(id);
      if (entry) {
        if (entry.state.geometry !== state.geometry) {
          entry.feature.setGeometry(toOl(state.geometry));
        }
        entry.state = state;
        continue;
      }
      const feature = new FeatureOl(toOl(state.geometry));
      feature.setId(id);
      added.push(feature);
      this.shown.set(id, { state, feature });
    }
    this.source.addFeatures(added);

    const hidden = this.session.storedIds();
    const old = this.hiddenIds;
    if (hidden.size === old.size && [...hidden].every((id) => old.has(id))) {
      return;
    }
    this.hiddenIds = hidden;
    if (this.meta) this.onHidden(this.meta.id, hidden);
  }

  private hiddenByGrab: ReadonlySet<number> | undefined;

  /** Follow the pointer: preview, snap marker and readings. */
  private track(): void {
    if (this.grab?.ids !== this.hiddenByGrab) {
      this.hiddenByGrab = this.grab?.ids;
      this.restyle();
    }
    const places = this.isSketching() || (this.grab && !this.grab.centre);
    let point: Position | null = null;
    if (this.pointer && this.tool && this.meta && !this.drawn) {
      if (this.picking) this.snap = null;
      else if (places || this.grab) point = this.locate(this.pointer);
    }
    if (!point) this.snap = null;
    this.callbacks.onReading?.(
      point && places ? read(point, this.base(), this.locks.relative) : null,
    );
    this.drawPreview(point);
  }

  private drawPreview(point: Position | null = null): void {
    const shapes: Feature[] = [];
    if (this.meta) {
      const geometries = [...this.trial];
      if (this.drawn) geometries.push(this.drawn);
      if (this.grab) {
        for (const { after } of this.grab.edits(point ?? this.grab.start)) {
          if (after) geometries.push(after.geometry);
        }
        if (this.grab.centre) {
          shapes.push(markerFeature("centre", this.grab.centre));
        }
      }
      const path = point ? [...this.sketch, point] : this.sketch;
      if (this.isSketching() && this.sketch.length > 0) {
        const ring = this.sketchFamily() === "polygon" ? closeRing(path) : null;
        if (ring) geometries.push(fromParts("polygon", [[ring]], false));
        else if (path.length > 1) {
          geometries.push(fromParts("line", [[path]], false));
        }
        shapes.push(previewFeature("vertices", new MultiPoint(this.sketch)));
      }
      shapes.unshift(
        ...geometries.map((shape) => previewFeature("sketch", toOl(shape))),
      );
      if (this.box?.dragged) {
        const box = boxOf([this.box.from, this.box.to]);
        shapes.push(previewFeature("box", fromExtent(box)));
      }
      if (this.tool === "vertex" && !this.grab) shapes.push(...this.marks());
      if (this.snap)
        shapes.push(markerFeature(this.snap.type, this.snap.point));
    }
    this.preview.clear(true);
    this.preview.addFeatures(shapes);
  }

  /** Vertices of the selected features and of the one under the pointer. */
  private marks(): Feature[] {
    const states = new Map(this.selected());
    const found = this.pointer && this.vertexAt(this.pointer);
    for (const id of this.pointer ? this.idAt(this.pointer) : []) {
      const state = this.session.features.get(id);
      if (state) states.set(id, state);
    }
    const vertices = [...states.values()].flatMap(({ geometry }) =>
      pathsOf(geometry).flat(),
    );
    const marks =
      vertices.length > 0 && vertices.length <= MAX_MARKS
        ? [
            previewFeature(
              "vertices",
              new MultiPoint(vertices.map((p) => p.slice(0, 2))),
            ),
          ]
        : [];
    if (found) {
      marks.push(
        markerFeature(found.isNew ? "vertices" : "picked", found.place),
      );
    }
    return marks;
  }
}
