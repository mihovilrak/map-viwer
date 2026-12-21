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
export { Toaster, toast, type ToastKind, type ToastOptions } from "./toast";
