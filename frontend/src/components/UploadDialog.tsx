/**
 * Upload dialog for vector and raster files and tables.
 *
 * - Drag & drop or file picker, with extension and size validation
 * - Optional layer name (the backend defaults to the filename)
 * - Upload progress, then polling of the background ingestion job
 * - Toast notifications for success/error
 *
 * @public
 */

import type { JSX, TargetedDragEvent } from "preact";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import {
  errorMessage,
  getJob,
  uploadLayer,
  type Job,
  type LayerMetadata,
} from "../api";
import {
  MAX_FILE_SIZE,
  RASTER_EXTENSIONS,
  TABLE_EXTENSIONS,
  VECTOR_EXTENSIONS,
} from "../fileTypes";
import { toast } from "../toast";
import { Icon } from "./Icons";
import "./UploadDialog.css";

export { MAX_FILE_SIZE };

/** Delay between job status polls. */
export const POLL_INTERVAL_MS = 2000;

/** Give up after this many consecutive failed polls. */
const MAX_POLL_FAILURES = 5;

/** Same rule as the backend's `validate_layer_name`. */
const LAYER_NAME_PATTERN = /^[\p{L}\p{N}_][\p{L}\p{N}_ .\-()]{0,99}$/u;

export interface UploadDialogProps {
  /** Whether the dialog is open. */
  isOpen: boolean;
  /** Called when the dialog should close. */
  onClose: () => void;
  /** Called after ingestion completes successfully, with the new layer. */
  onSuccess: (layer?: LayerMetadata | null) => void;
}

type Status = "idle" | "uploading" | "processing" | "completed" | "error";

/**
 * Classify a filename by extension.
 *
 * @param filename - Name of the file
 * @returns `"vector"`, `"raster"`, `"table"`, or `null` if unsupported
 */
export function validateFileType(
  filename: string,
): "vector" | "raster" | "table" | null {
  const lower = filename.toLowerCase();
  if (VECTOR_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    return "vector";
  }
  if (RASTER_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    return "raster";
  }
  if (TABLE_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    return "table";
  }
  return null;
}

/**
 * Validate an optional layer name.
 *
 * @returns An error message, or `null` if the name is acceptable.
 */
export function layerNameError(name: string): string | null {
  const trimmed = name.trim();
  if (!trimmed || LAYER_NAME_PATTERN.test(trimmed)) {
    return null;
  }
  return "Use up to 100 letters, digits, spaces, '_', '-', '.', '(' or ')'.";
}

/**
 * Modal dialog for uploading and ingesting a geospatial file.
 *
 * The dialog body is unmounted while closed, so every opening starts from a
 * clean state and any in-flight polling is cancelled.
 *
 * @param props - Component props
 * @returns Upload dialog element, or `null` when closed
 */
export function UploadDialog({
  isOpen,
  onClose,
  onSuccess,
}: UploadDialogProps): JSX.Element | null {
  if (!isOpen) {
    return null;
  }
  return <UploadDialogBody onClose={onClose} onSuccess={onSuccess} />;
}

function UploadDialogBody({
  onClose,
  onSuccess,
}: Omit<UploadDialogProps, "isOpen">): JSX.Element {
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [layerName, setLayerName] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const timerRef = useRef<number | null>(null);
  // Incremented whenever the dialog resets, so stale async work is ignored.
  const sessionRef = useRef(0);

  const stopTimer = () => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  };

  const reset = useCallback(() => {
    sessionRef.current += 1;
    stopTimer();
    setFile(null);
    setStatus("idle");
    setProgress(0);
    setError(null);
    setLayerName("");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }, []);

  // Stop polling on unmount.
  useEffect(
    () => () => {
      sessionRef.current += 1;
      stopTimer();
    },
    [],
  );

  const fail = useCallback((message: string) => {
    setStatus("error");
    setError(message);
    toast.error(message, { id: "upload" });
  }, []);

  const handleFileSelect = useCallback((selected: File) => {
    if (!validateFileType(selected.name)) {
      toast.error(
        `Unsupported file type: ${selected.name}. Use a vector file ` +
          "(.geojson, .gpkg, zipped Shapefile, ...), a raster (.tif, ...) or " +
          "a table (.csv, .xlsx, ...).",
      );
      return;
    }
    if (selected.size > MAX_FILE_SIZE) {
      toast.error(
        `File is larger than the ${MAX_FILE_SIZE / 1024 / 1024} MB limit.`,
      );
      return;
    }
    setFile(selected);
    setStatus("idle");
    setError(null);
  }, []);

  const handleDrag = useCallback((e: TargetedDragEvent<HTMLElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback(
    (e: TargetedDragEvent<HTMLElement>) => {
      e.preventDefault();
      e.stopPropagation();
      setDragActive(false);
      const dropped = e.dataTransfer?.files?.[0];
      if (dropped) {
        handleFileSelect(dropped);
      }
    },
    [handleFileSelect],
  );

  /** Poll the job until it finishes; one request in flight at a time. */
  const pollJob = useCallback(
    (jobId: string, session: number) => {
      const poll = (failures: number) => {
        getJob(jobId)
          .then((job: Job) => {
            if (session !== sessionRef.current) {
              return;
            }
            if (job.status === "completed") {
              setStatus("completed");
              toast.success(
                `Layer "${job.layer?.name ?? job.layer_name}" is ready`,
                { id: "upload" },
              );
              onSuccess(job.layer);
              timerRef.current = window.setTimeout(onClose, 1500);
            } else if (job.status === "failed") {
              fail(`Ingestion failed: ${job.error ?? "unknown error"}`);
            } else {
              setStatus("processing");
              timerRef.current = window.setTimeout(
                () => poll(0),
                POLL_INTERVAL_MS,
              );
            }
          })
          .catch((err: unknown) => {
            if (session !== sessionRef.current) {
              return;
            }
            if (failures + 1 >= MAX_POLL_FAILURES) {
              fail(`Could not get ingestion status: ${errorMessage(err)}`);
              return;
            }
            timerRef.current = window.setTimeout(
              () => poll(failures + 1),
              POLL_INTERVAL_MS,
            );
          });
      };
      poll(0);
    },
    [fail, onClose, onSuccess],
  );

  const handleUpload = useCallback(async () => {
    if (!file) {
      return;
    }
    const nameError = layerNameError(layerName);
    if (nameError) {
      toast.error(nameError);
      return;
    }
    const session = sessionRef.current;
    setStatus("uploading");
    setProgress(0);
    setError(null);
    toast.loading("Uploading...", { id: "upload" });
    try {
      const accepted = await uploadLayer(
        file,
        layerName.trim() || undefined,
        setProgress,
      );
      if (session !== sessionRef.current) {
        return;
      }
      setStatus("processing");
      toast.loading("Processing...", { id: "upload" });
      pollJob(accepted.job_id, session);
    } catch (err: unknown) {
      if (session === sessionRef.current) {
        fail(`Upload failed: ${errorMessage(err)}`);
      }
    }
  }, [file, layerName, pollJob, fail]);

  const busy = status === "uploading" || status === "processing";
  const nameError = layerNameError(layerName);

  const kind = file && validateFileType(file.name);
  const kindLabel =
    kind === "raster" ? "Raster" : kind === "table" ? "Table" : "Vector";

  return (
    <div
      class="modal-backdrop upload-dialog-overlay"
      onClick={busy ? undefined : onClose}
    >
      <div
        class={`modal upload-dialog${dragActive ? " drag-active" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby="upload-dialog-title"
        onClick={(e) => e.stopPropagation()}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
      >
        <header class="modal-header">
          <h2 id="upload-dialog-title">
            <Icon name="addLayer" size={16} /> Add Layer
          </h2>
          <button
            type="button"
            class="icon-button"
            onClick={onClose}
            aria-label="Close"
            disabled={busy}
          >
            <Icon name="close" />
          </button>
        </header>

        <div class="upload-body">
          {!file ? (
            <div class="upload-dropzone">
              <input
                ref={fileInputRef}
                type="file"
                id="file-input"
                class="upload-file-input"
                onChange={(e) => {
                  const picked = e.currentTarget.files?.[0];
                  if (picked) {
                    handleFileSelect(picked);
                  }
                }}
                accept={[
                  ...VECTOR_EXTENSIONS,
                  ...RASTER_EXTENSIONS,
                  ...TABLE_EXTENSIONS,
                ].join(",")}
              />
              <label for="file-input" class="upload-dropzone-label">
                <span class="upload-dropzone-icon">
                  <Icon name="upload" size={28} />
                </span>
                <strong>Drag &amp; drop a file here</strong>
                <span>
                  or <span class="upload-link">browse</span> your computer
                </span>
              </label>
              <dl class="upload-formats">
                <dt>Vector</dt>
                <dd>
                  GeoJSON, GeoPackage, FlatGeobuf, KML, GML, GPX, zipped
                  Shapefile
                </dd>
                <dt>Raster</dt>
                <dd>GeoTIFF / COG, Erdas IMG, JPEG 2000</dd>
                <dt>Table</dt>
                <dd>CSV, Excel (.xlsx), OpenDocument (.ods), dBase (.dbf)</dd>
                <dt>Limit</dt>
                <dd>
                  {MAX_FILE_SIZE / 1024 / 1024} MB; keeps its coordinate system
                </dd>
              </dl>
            </div>
          ) : (
            <div class="upload-file">
              <div class="upload-file-card">
                <Icon name="file" size={28} class="upload-file-icon" />
                <div class="upload-file-meta">
                  <strong class="upload-file-name" title={file.name}>
                    {file.name}
                  </strong>
                  <span class="upload-file-size">
                    {kindLabel} · {(file.size / 1024 / 1024).toFixed(2)} MB
                  </span>
                </div>
                <button
                  type="button"
                  class="button"
                  onClick={reset}
                  disabled={busy}
                >
                  Remove
                </button>
              </div>
              <div class="field">
                <label for="layer-name-input">Layer name (optional)</label>
                <input
                  id="layer-name-input"
                  type="text"
                  value={layerName}
                  maxLength={100}
                  onInput={(e) => setLayerName(e.currentTarget.value)}
                  placeholder={file.name.replace(/\.[^.]+$/, "")}
                  disabled={busy || status === "completed"}
                  aria-invalid={nameError !== null}
                />
                {nameError && <div class="upload-field-error">{nameError}</div>}
              </div>
              {status === "uploading" && (
                <div class="upload-progress">
                  <div
                    class="upload-progress-bar"
                    role="progressbar"
                    aria-valuenow={progress}
                    aria-valuemin={0}
                    aria-valuemax={100}
                  >
                    <div
                      class="upload-progress-fill"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                  <div class="upload-progress-text">Uploading… {progress}%</div>
                </div>
              )}
              {status === "processing" && (
                <div class="upload-status" role="status">
                  <span class="spinner" aria-hidden="true" />
                  Processing ingestion (converting and indexing)…
                </div>
              )}
              {status === "completed" && (
                <div class="upload-status success" role="status">
                  <Icon name="check" size={16} /> Ingestion completed
                </div>
              )}
              {status === "error" && error && (
                <div class="upload-status error" role="alert">
                  <Icon name="alert" size={16} /> {error}
                </div>
              )}
            </div>
          )}
        </div>

        <footer class="modal-footer">
          <button
            type="button"
            class="button"
            onClick={onClose}
            disabled={busy}
          >
            {status === "completed" ? "Done" : "Cancel"}
          </button>
          {file && (status === "idle" || status === "error") && (
            <button
              type="button"
              class="button button-primary"
              onClick={handleUpload}
              disabled={nameError !== null}
            >
              <Icon name="upload" size={16} />
              {status === "error" ? "Retry" : "Upload & Ingest"}
            </button>
          )}
        </footer>
      </div>
    </div>
  );
}
