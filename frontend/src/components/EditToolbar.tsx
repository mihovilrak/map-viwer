/**
 * Toolbar of the geometry editor, shown while a layer is edited.
 *
 * @module
 */

import type { LayerMetadata } from "../api";
import type { SnapSettings } from "../edit/snapping";
import { type EditTool, isEditTool, toolFits, toolHint } from "../edit/tools";
import type { Editing } from "../edit/useEditing";
import type { Tool } from "../map/MapController";
import { EditToolOptions } from "./EditToolOptions";
import type { IconName } from "./Icons";
import { ToolButton } from "./ToolButton";

/** Props of {@link EditToolbar}. */
export type EditToolbarProps = {
  /** Layer being edited. */
  layer: LayerMetadata;
  edit: Editing;
  tool: Tool;
  onTool: (tool: Tool) => void;
  snapping: SnapSettings;
  onSnapping: (settings: SnapSettings) => void;
};

type ToolInfo = { tool: EditTool; icon: IconName; label: string };

const GROUPS: ToolInfo[][] = [
  [
    { tool: "select", icon: "editSelect", label: "Select features" },
    { tool: "add", icon: "editAdd", label: "Add feature" },
    { tool: "vertex", icon: "editVertex", label: "Edit vertices" },
  ],
  [
    { tool: "move", icon: "editMove", label: "Move features" },
    { tool: "copy", icon: "editCopy", label: "Copy and move features" },
    { tool: "rotate", icon: "editRotate", label: "Rotate features" },
    { tool: "scale", icon: "editScale", label: "Scale features" },
  ],
  [
    { tool: "split", icon: "editSplit", label: "Split features" },
    { tool: "reshape", icon: "editReshape", label: "Reshape features" },
  ],
  [
    { tool: "addRing", icon: "editAddRing", label: "Add ring" },
    { tool: "fillRing", icon: "editFillRing", label: "Fill ring" },
    { tool: "deleteRing", icon: "editDeleteRing", label: "Delete ring" },
    { tool: "addPart", icon: "editAddPart", label: "Add part" },
    { tool: "deletePart", icon: "editDeletePart", label: "Delete part" },
  ],
  [
    { tool: "offset", icon: "editOffset", label: "Offset features" },
    { tool: "simplify", icon: "editSimplify", label: "Simplify features" },
  ],
];

/** What the user can do now, or why they cannot. */
function statusText({ state }: Editing, tool: Tool): string {
  if (!state) return "";
  if (state.busy) return "Saving…";
  if (state.status === "error") {
    return `Could not load the features: ${state.error}`;
  }
  if (state.status === "tooMany") {
    return "Too many features in view. Zoom in to edit.";
  }
  if (state.picking) return `Click a line to be ${state.picking} to it.`;
  if (state.status === "loading") return "Loading features…";
  return isEditTool(tool)
    ? toolHint(tool, state.family)
    : "Choose an editing tool.";
}

/** Session buttons, editing tools, snapping switches and tool options. */
export function EditToolbar(props: EditToolbarProps) {
  const { layer, edit, tool, onTool, snapping, onSnapping } = props;
  const { state, selection } = edit;
  if (!state) return null;
  const { busy, dirty, undoLabel, redoLabel } = state;
  const problem = state.status === "error" || state.status === "tooMany";
  const toggle = (key: "enabled" | "topological") => () =>
    onSnapping({ ...snapping, [key]: !snapping[key] });

  return (
    <section class="edit-bar" aria-label={`Editing ${layer.name}`}>
      <div class="panel-toolbar" role="toolbar" aria-label="Editing tools">
        <ToolButton
          icon="save"
          label="Save changes (Ctrl+S)"
          disabled={!dirty || busy}
          onClick={() => void edit.save()}
        />
        <ToolButton
          icon="discard"
          label="Discard changes…"
          disabled={!dirty || busy}
          onClick={() => edit.setDialog({ kind: "discard" })}
        />
        <ToolButton
          icon="undo"
          label={undoLabel ? `Undo: ${undoLabel} (Ctrl+Z)` : "Undo (Ctrl+Z)"}
          disabled={(!undoLabel && state.sketched === 0) || busy}
          onClick={() => edit.editor()?.undo()}
        />
        <ToolButton
          icon="redo"
          label={redoLabel ? `Redo: ${redoLabel} (Ctrl+Y)` : "Redo (Ctrl+Y)"}
          disabled={!redoLabel || busy}
          onClick={() => edit.editor()?.redo()}
        />
        {GROUPS.map((group, i) => (
          <span class="toolbar-group" key={i}>
            <span class="toolbar-separator" />
            {group.map((t) => (
              <ToolButton
                key={t.tool}
                icon={t.icon}
                label={t.label}
                pressed={tool === t.tool}
                disabled={!toolFits(t.tool, state.family)}
                onClick={() => onTool(t.tool)}
              />
            ))}
          </span>
        ))}
        <span class="toolbar-separator" />
        <ToolButton
          icon="editMerge"
          label="Merge selected features…"
          disabled={selection.size < 2 || busy}
          onClick={edit.askMerge}
        />
        <ToolButton
          icon="trash"
          label="Delete selected features (Delete)"
          disabled={selection.size === 0 || busy}
          onClick={() => edit.editor()?.deleteSelected()}
        />
        <span class="toolbar-separator" />
        <ToolButton
          icon="magnet"
          label="Snapping (S)"
          pressed={snapping.enabled}
          onClick={toggle("enabled")}
        />
        <ToolButton
          icon="topology"
          label="Topological editing"
          pressed={snapping.topological}
          onClick={toggle("topological")}
        />
        <ToolButton
          icon="settings"
          label="Snapping settings…"
          onClick={() => edit.setDialog({ kind: "snapping" })}
        />
        <ToolButton
          icon="construct"
          label="Construction panel"
          pressed={edit.panelOpen}
          onClick={() => edit.setPanelOpen(!edit.panelOpen)}
        />
        <span class="toolbar-spacer" />
        <button
          type="button"
          class="button"
          disabled={busy}
          onClick={() => edit.stop()}
        >
          Stop Editing
        </button>
      </div>
      <div class="edit-status">
        <strong>
          {layer.name}
          {dirty && <span title="Unsaved changes"> *</span>}
        </strong>
        <span class={problem ? "form-error" : "hint"} role="status">
          {statusText(edit, tool)}
        </span>
        {isEditTool(tool) && <EditToolOptions edit={edit} tool={tool} />}
      </div>
    </section>
  );
}
