/**
 * The edit session: loaded features, local changes, undo and redo.
 *
 * Nothing here knows about the map or the server. Every tool commits through
 * {@link EditSession.apply}, so undo, redo and the save request all follow
 * from the same list of changes.
 */
import type {
  EditGeometry,
  SaveRequest,
  SaveResult,
  StoredFeature,
} from "../api";
import { normalizeZ } from "./geometryOps";

/** A feature as it is now in the session. */
export type FeatureState = {
  geometry: EditGeometry;
  /** Attribute values of a new feature. Stored features have none here. */
  values: Record<string, string | null>;
  /** Stored feature whose attributes a new feature takes over. */
  copyFrom?: number;
};

/** The new state of a feature. `null` deletes it. */
export type Edit = { id: number; after: FeatureState | null };

type Change = Edit & { before: FeatureState | null };
type Step = { label: string; changes: Change[] };

/** Local changes to one layer since the last save. */
export class EditSession {
  private readonly originals = new Map<number, StoredFeature>();
  private readonly current = new Map<number, FeatureState>();
  private undoStack: Step[] = [];
  private redoStack: Step[] = [];
  private lastId = 0;

  /** Current features by id. Ids of features not saved yet are negative. */
  get features(): ReadonlyMap<number, FeatureState> {
    return this.current;
  }

  /** Label of the step that undo would revert. */
  get undoLabel(): string | null {
    return this.undoStack.at(-1)?.label ?? null;
  }

  /** Label of the step that redo would repeat. */
  get redoLabel(): string | null {
    return this.redoStack.at(-1)?.label ?? null;
  }

  /** Whether there is anything to save. */
  get isDirty(): boolean {
    const { added, updated, deleted } = this.payload();
    return added.length + updated.length + deleted.length > 0;
  }

  /** Id for a new feature. */
  newId(): number {
    this.lastId -= 1;
    return this.lastId;
  }

  /** Ids of the stored features drawn, or deleted, by the session. */
  storedIds(): Set<number> {
    return new Set(this.originals.keys());
  }

  /**
   * Take over the features of the current view.
   *
   * Features with changes keep them. Unchanged features that are neither
   * loaded now nor in `keep` are dropped.
   */
  load(features: StoredFeature[], keep: ReadonlySet<number>): void {
    const touched = this.touchedIds();
    const loaded = new Set(features.map((feature) => feature.fid));
    for (const id of this.originals.keys()) {
      if (!loaded.has(id) && !touched.has(id) && !keep.has(id)) {
        this.originals.delete(id);
        this.current.delete(id);
      }
    }
    for (const feature of features) {
      const { fid, hash, geometry } = feature;
      if (touched.has(fid) || this.originals.get(fid)?.hash === hash) continue;
      this.originals.set(fid, feature);
      this.current.set(fid, { geometry, values: {} });
    }
  }

  /** Make a change as one undo step. */
  apply(label: string, edits: Edit[]): void {
    const changes = edits.map(({ id, after }) => ({
      id,
      before: this.current.get(id) ?? null,
      after: after && { ...after, geometry: normalizeZ(after.geometry) },
    }));
    if (changes.length === 0) return;
    this.undoStack.push({ label, changes });
    this.redoStack = [];
    for (const { id, after } of changes) this.set(id, after);
  }

  /** Revert the last step. Returns the ids it changed. */
  undo(): number[] {
    const step = this.undoStack.pop();
    if (!step) return [];
    this.redoStack.push(step);
    for (const { id, before } of step.changes.toReversed()) {
      this.set(id, before);
    }
    return step.changes.map((change) => change.id);
  }

  /** Repeat the last reverted step. Returns the ids it changed. */
  redo(): number[] {
    const step = this.redoStack.pop();
    if (!step) return [];
    this.undoStack.push(step);
    for (const { id, after } of step.changes) this.set(id, after);
    return step.changes.map((change) => change.id);
  }

  /** The request that stores the changes. */
  payload(): Pick<SaveRequest, "added" | "updated" | "deleted"> {
    const result: ReturnType<EditSession["payload"]> = {
      added: [],
      updated: [],
      deleted: [],
    };
    for (const id of new Set(
      this.undoStack.flatMap((step) => step.changes.map((c) => c.id)),
    )) {
      const now = this.current.get(id);
      const original = this.originals.get(id);
      if (!original) {
        if (now) {
          result.added.push({
            id,
            geometry: now.geometry,
            values: now.values,
            ...(now.copyFrom !== undefined && { copy_from: now.copyFrom }),
          });
        }
      } else if (!now) {
        result.deleted.push({ fid: id, hash: original.hash });
      } else if (now.geometry !== original.geometry) {
        result.updated.push({
          fid: id,
          geometry: now.geometry,
          hash: original.hash,
        });
      }
    }
    return result;
  }

  /** Continue from the stored state after a save. Clears the history. */
  saved(result: Pick<SaveResult, "saved">): void {
    for (const id of this.originals.keys()) {
      if (!this.current.has(id)) this.originals.delete(id);
    }
    for (const { id, fid, hash } of result.saved) {
      const state = this.current.get(id);
      if (!state) continue;
      this.current.delete(id);
      this.originals.set(fid, { fid, hash, geometry: state.geometry });
      this.current.set(fid, { geometry: state.geometry, values: {} });
    }
    this.clearHistory();
  }

  /** Drop all changes since the last save. */
  discard(): void {
    for (const id of this.current.keys()) {
      if (!this.originals.has(id)) this.current.delete(id);
    }
    for (const [id, { geometry }] of this.originals) {
      if (this.current.get(id)?.geometry !== geometry) {
        this.current.set(id, { geometry, values: {} });
      }
    }
    this.clearHistory();
  }

  private clearHistory(): void {
    this.undoStack = [];
    this.redoStack = [];
  }

  private touchedIds(): Set<number> {
    return new Set(
      [...this.undoStack, ...this.redoStack].flatMap((step) =>
        step.changes.map((change) => change.id),
      ),
    );
  }

  private set(id: number, state: FeatureState | null): void {
    if (state) this.current.set(id, state);
    else this.current.delete(id);
  }
}
