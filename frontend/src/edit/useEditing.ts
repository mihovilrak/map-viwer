/**
 * Connects the geometry editor of the map with the user interface: the
 * session state, what the open dialog asks, and saving.
 */
import type { RefObject } from "preact";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "preact/hooks";

import {
  errorMessage,
  type LayerField,
  type LayerMetadata,
  listFields,
  saveProblem,
  type SaveProblem,
} from "../api";
import type { MapController, Tool } from "../map/MapController";
import { toast } from "../toast";
import type { Reading } from "./construction";
import type {
  EditCallbacks,
  EditController,
  EditState,
} from "./EditController";
import { pathsOf } from "./geometryOps";
import type { SnapSettings } from "./snapping";
import { type EditTool, isEditTool, isSketchTool } from "./tools";
import { boxOf } from "./topology";

/** Ways to save although something is wrong. */
export type SaveOptions = { overwrite?: boolean; allowInvalid?: boolean };

/** What the editor asks the user. */
export type EditDialog =
  /** Unsaved changes: save or discard before stopping? */
  | { kind: "stop"; next: (() => void) | null }
  | { kind: "discard" }
  /** Attribute values of a new feature. */
  | { kind: "drawn" }
  /** Which feature's attributes stay? */
  | { kind: "merge"; ids: number[] }
  | { kind: "snapping" }
  /** The server refused to save. */
  | {
      kind: "problem";
      problem: SaveProblem;
      options: SaveOptions;
      then: (() => void) | null;
    };

/** What {@link useEditing} needs from the application. */
export type EditingOptions = {
  controller: RefObject<MapController | null>;
  /** Visible vector layers, to snap to. */
  snapLayers: LayerMetadata[];
  snapping: SnapSettings;
  onSnapping: (settings: SnapSettings) => void;
  tool: Tool;
  onTool: (tool: Tool) => void;
  /** Selected features by layer id. */
  selections: Record<string, ReadonlySet<number>>;
  onSelection: (layerId: string, ids: ReadonlySet<number>) => void;
  /** A layer was saved. */
  onSaved: (layer: LayerMetadata) => void;
};

/** Id of the input in the construction panel for a shortcut key. */
export const constructionInputId = (key: string): string => `construct-${key}`;

const NONE: ReadonlySet<number> = new Set();

/** State and actions of the geometry editor. */
export function useEditing(options: EditingOptions) {
  const { controller, snapLayers, snapping, tool, selections } = options;
  const latestRef = useRef(options);
  useLayoutEffect(() => {
    latestRef.current = options;
  });

  const [state, setState] = useState<EditState | null>(null);
  const [reading, setReading] = useState<Reading | null>(null);
  const [dialog, setDialog] = useState<EditDialog | null>(null);
  const [panelOpen, setPanelOpen] = useState(true);
  const [fields, setFields] = useState<LayerField[] | null>(null);
  const fieldsRef = useRef(fields);
  // Whether the user asked to stop; otherwise the layer went away.
  const stoppingRef = useRef(false);

  const editor = (): EditController | undefined => controller.current?.editor;

  /** For the map controller; never changes. */
  const callbacks = useMemo<EditCallbacks>(
    () => ({
      onState: (next) => {
        setState(next);
        if (next) return;
        setReading(null);
        setDialog(null);
        if (isEditTool(latestRef.current.tool)) latestRef.current.onTool("pan");
        if (!stoppingRef.current) {
          toast.error("Editing stopped: the layer was removed.");
        }
      },
      onReading: setReading,
      onSelection: (ids) => {
        const id = controller.current?.editor.layerId;
        if (id) latestRef.current.onSelection(id, ids);
      },
      onDrawn: () => {
        // Without attributes there is nothing to ask.
        if (fieldsRef.current?.length === 0) {
          controller.current?.editor.addDrawn({});
        } else setDialog({ kind: "drawn" });
      },
      onMessage: (text, kind) =>
        kind === "error" ? toast.error(text) : toast.info(text),
    }),
    [controller],
  );

  const layerId = state?.layerId ?? null;
  const dirty = state?.dirty ?? false;
  const selection = (layerId && selections[layerId]) || NONE;

  useEffect(() => {
    fieldsRef.current = null;
    setFields(null);
    if (!layerId) return undefined;
    let current = true;
    const take = (list: LayerField[]) => {
      if (!current) return;
      fieldsRef.current = list;
      setFields(list);
    };
    listFields(layerId)
      .then(take)
      .catch((err: unknown) => {
        if (current) {
          toast.error(`Could not load the fields: ${errorMessage(err)}`);
        }
        take([]);
      });
    return () => {
      current = false;
    };
  }, [layerId]);

  useEffect(() => {
    controller.current?.editor.setSnapping(snapping, snapLayers);
  }, [controller, snapping, snapLayers]);

  useEffect(() => {
    if (!dirty) return undefined;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // ---------------------------------------------------------------- session

  const stopNow = () => {
    const id = editor()?.layerId;
    if (!id) return;
    stoppingRef.current = true;
    editor()?.stop();
    stoppingRef.current = false;
    // Features that were never saved are gone.
    const ids = latestRef.current.selections[id];
    if (ids && [...ids].some((fid) => fid < 0)) {
      latestRef.current.onSelection(id, new Set([...ids].filter((f) => f > 0)));
    }
  };

  /** Stop editing, asking first if something is not saved. */
  const stop = (next: (() => void) | null = null) => {
    if (state?.busy) return;
    if (dirty) {
      setDialog({ kind: "stop", next });
      return;
    }
    stopNow();
    next?.();
  };

  const begin = (layer: LayerMetadata, first: EditTool) => {
    const { onTool, snapping: settings, snapLayers: near } = latestRef.current;
    editor()?.setSnapping(settings, near);
    controller.current?.startEditing(layer);
    onTool(first);
  };

  /** Edit a layer; a layer that is being edited is closed first. */
  const start = (layer: LayerMetadata, first: EditTool = "select") => {
    if (layerId === layer.id) return;
    if (layerId) stop(() => begin(layer, first));
    else begin(layer, first);
  };

  /** Mark the features the server complained about, and go there. */
  const showFeatures = (ids: number[]) => {
    const edited = editor();
    if (!edited?.layerId || ids.length === 0) return;
    latestRef.current.onSelection(edited.layerId, new Set(ids));
    const points = ids.flatMap((id) => {
      const feature = edited.features.get(id);
      return feature ? pathsOf(feature.geometry).flat() : [];
    });
    if (points.length > 0) controller.current?.zoomToFeatures(boxOf(points));
  };

  const save = async (
    saveOptions: SaveOptions = {},
    then: (() => void) | null = null,
  ) => {
    setDialog(null);
    try {
      const layer = await editor()?.save(saveOptions);
      if (!layer) return;
      latestRef.current.onSaved(layer);
      toast.success(`Saved "${layer.name}"`);
      then?.();
    } catch (err: unknown) {
      const problem = saveProblem(err);
      if (problem) {
        setDialog({ kind: "problem", problem, options: saveOptions, then });
      } else toast.error(`Save failed: ${errorMessage(err)}`);
    }
  };

  /** Drop the changes without asking. */
  const discardNow = () => {
    setDialog(null);
    editor()?.discard();
  };

  const offset = async (
    metres: number,
    how: Parameters<EditController["offsetSelected"]>[1],
  ) => {
    try {
      await editor()?.offsetSelected(metres, how);
    } catch (err: unknown) {
      toast.error(`Offset failed: ${errorMessage(err)}`);
    }
  };

  const askMerge = () => {
    if (selection.size < 2) {
      toast.error("Select at least two features to merge.");
      return;
    }
    setDialog({ kind: "merge", ids: [...selection] });
  };

  const toggleSnapping = () =>
    options.onSnapping({ ...snapping, enabled: !snapping.enabled });

  // --------------------------------------------------------------- keyboard

  /** Focus an input of the construction panel, opening the panel first. */
  const focusConstruction = useCallback((key: string) => {
    setPanelOpen(true);
    // The panel may have to be drawn first.
    setTimeout(() => {
      const input = document.getElementById(constructionInputId(key));
      if (input instanceof HTMLInputElement) {
        input.focus();
        input.select();
      }
    });
  }, []);

  /**
   * Handle a shortcut.
   *
   * @param e - The key that was pressed.
   * @param typing - Whether the focus is in a text input.
   * @returns Whether the key was meant for the editor.
   */
  const handleKey = (e: KeyboardEvent, typing: boolean): boolean => {
    const active = editor();
    if (!state || !active || e.altKey) return false;
    const key = e.key.toLowerCase();
    if (e.ctrlKey || e.metaKey) {
      if (key === "s") void save();
      else if (typing) return false;
      else if (key === "z" && e.shiftKey) active.redo();
      else if (key === "z") active.undo();
      else if (key === "y") active.redo();
      else return false;
      return true;
    }
    if (typing) return false;
    const editTool = isEditTool(tool) ? tool : null;
    const constructing =
      editTool !== null && (isSketchTool(editTool) || state.holding);
    const { x, y } = state.locks;
    switch (key) {
      case "escape":
        // The first Escape gives up the sketch, the next one the tool.
        return active.cancel();
      case "enter":
        if (
          !state.holding &&
          state.sketched === 0 &&
          !(constructing && x !== null && y !== null)
        ) {
          return false;
        }
        active.enter();
        return true;
      case "delete":
        active.deleteSelected();
        return true;
      case "s":
        toggleSnapping();
        return true;
      case "d":
      case "a":
      case "x":
      case "y":
        if (!constructing) return false;
        focusConstruction(key);
        return true;
      default:
        return false;
    }
  };

  return {
    callbacks,
    state,
    reading,
    dialog,
    setDialog,
    fields,
    selection,
    panelOpen,
    setPanelOpen,
    editor,
    start,
    stop,
    stopNow,
    save,
    discardNow,
    offset,
    askMerge,
    showFeatures,
    toggleSnapping,
    handleKey,
  };
}

/** What {@link useEditing} returns. */
export type Editing = ReturnType<typeof useEditing>;
