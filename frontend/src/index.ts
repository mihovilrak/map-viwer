/**
 * @packageDocumentation
 * Main entry point for the map viewer frontend.
 *
 * Exports the application component, the upload dialog, toast helpers and the typed
 * backend client.
 */

export { default as App, addLayerToMap, removeLayerFromMap } from "./App";
export {
  UploadDialog,
  type UploadDialogProps,
} from "./components/UploadDialog";
export * from "./api";
export { Toaster, toast, type ToastKind, type ToastOptions } from "./toast";
