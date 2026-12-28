/**
 * @packageDocumentation
 * Main entry point for the map viewer frontend.
 *
 * Exports the application component, its building blocks (map controller,
 * layer tree, dialogs), toast helpers and the typed backend client.
 */

export {
  default as App,
  dropInOrder,
  moveInOrder,
  reconcileOrder,
  unionExtent,
} from "./App";
export {
  UploadDialog,
  type UploadDialogProps,
} from "./components/UploadDialog";
export {
  LayerTree,
  type LayerTreeProps,
  type MoveTarget,
} from "./components/LayerTree";
export {
  LayerProperties,
  type LayerPropertiesProps,
} from "./components/LayerProperties";
export { MapToolbar, type MapToolbarProps } from "./components/MapToolbar";
export {
  IdentifyPanel,
  type IdentifyPanelProps,
} from "./components/IdentifyPanel";
export { StatusBar, type StatusBarProps } from "./components/StatusBar";
export {
  Swatch,
  RasterLegendRows,
  type SwatchProps,
  type RasterLegendRowsProps,
} from "./components/Swatch";
export {
  MapController,
  type IdentifyResult,
  type MapCallbacks,
  type Tool,
  type ViewInfo,
} from "./map/MapController";
export { BASEMAPS, basemapById, type Basemap } from "./map/basemaps";
export * from "./map/symbology";
export * from "./map/measure";
export * from "./api";
export * from "./toolsApi";
export { ToolsPanel, type ToolsPanelProps } from "./components/ToolsPanel";
export { ToolDialog, type ToolDialogProps } from "./components/ToolDialog";
export { type ToolPrefs } from "./tools/catalogue";
export { type ToolForm, type ToolRequest } from "./tools/form";
export { type RunRecord } from "./tools/useTools";
export { Toaster, toast, type ToastKind, type ToastOptions } from "./toast";
export {
  EditController,
  type EditCallbacks,
  type EditState,
  type MessageKind,
} from "./edit/EditController";
export { EditSession, type Edit, type FeatureState } from "./edit/session";
export { EDIT_TOOLS, type EditTool } from "./edit/tools";
export {
  SNAP_TYPES,
  type SnapRule,
  type SnapSettings,
  type SnapType,
} from "./edit/snapping";
export { type Locks, type Reading } from "./edit/construction";
export { type Family } from "./edit/geometryOps";
export { type LoadStatus } from "./edit/FeatureLoader";
