/**
 * Map navigation and analysis toolbar.
 *
 * @module
 */

import type { Tool } from "../map/MapController";
import { Icon, type IconName } from "./Icons";

/** Props of {@link MapToolbar}. */
export type MapToolbarProps = {
  tool: Tool;
  canBack: boolean;
  canForward: boolean;
  onTool: (tool: Tool) => void;
  onFullExtent: () => void;
  onBack: () => void;
  onForward: () => void;
  onClear: () => void;
};

const TOOLS: { tool: Tool; icon: IconName; label: string; key: string }[] = [
  { tool: "pan", icon: "pan", label: "Pan", key: "P" },
  {
    tool: "zoomIn",
    icon: "zoomIn",
    label: "Zoom in (click or drag a box)",
    key: "+",
  },
  {
    tool: "zoomOut",
    icon: "zoomOut",
    label: "Zoom out (click or drag a box)",
    key: "-",
  },
  { tool: "identify", icon: "identify", label: "Identify features", key: "I" },
  {
    tool: "measureLine",
    icon: "measureLine",
    label: "Measure distance",
    key: "M",
  },
  { tool: "measureArea", icon: "measureArea", label: "Measure area", key: "A" },
];

/** Tool shortcut keys, for the App's keyboard handler. */
export const TOOL_KEYS: Record<string, Tool> = Object.fromEntries(
  TOOLS.map((t) => [t.key.toLowerCase(), t.tool]),
);

type ActionProps = {
  icon: IconName;
  label: string;
  onClick: () => void;
  disabled?: boolean;
};

function Action({ icon, label, onClick, disabled }: ActionProps) {
  return (
    <button
      type="button"
      class="tool-button"
      title={label}
      aria-label={label}
      disabled={disabled}
      onClick={onClick}
    >
      <Icon name={icon} />
    </button>
  );
}

/** Toolbar with map tools (radio-like) and navigation actions. */
export function MapToolbar(props: MapToolbarProps) {
  const {
    tool,
    canBack,
    canForward,
    onTool,
    onFullExtent,
    onBack,
    onForward,
    onClear,
  } = props;
  const nav = TOOLS.slice(0, 3);
  const analysis = TOOLS.slice(3);
  const toolButton = (t: (typeof TOOLS)[number]) => (
    <button
      key={t.tool}
      type="button"
      class={`tool-button${tool === t.tool ? " active" : ""}`}
      title={`${t.label} (${t.key})`}
      aria-label={t.label}
      aria-pressed={tool === t.tool}
      onClick={() => onTool(t.tool)}
    >
      <Icon name={t.icon} />
    </button>
  );
  return (
    <div class="map-toolbar" role="toolbar" aria-label="Map tools">
      {nav.map(toolButton)}
      <span class="toolbar-separator" />
      <Action
        icon="fullExtent"
        label="Zoom to full extent"
        onClick={onFullExtent}
      />
      <Action
        icon="back"
        label="Previous extent"
        onClick={onBack}
        disabled={!canBack}
      />
      <Action
        icon="forward"
        label="Next extent"
        onClick={onForward}
        disabled={!canForward}
      />
      <span class="toolbar-separator" />
      {analysis.map(toolButton)}
      <Action
        icon="eraser"
        label="Clear measurements and selection"
        onClick={onClear}
      />
    </div>
  );
}
