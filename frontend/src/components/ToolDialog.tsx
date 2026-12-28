/**
 * Dialog of a tool, made from its description: inputs, settings and output,
 * the log and results of its run, and help. A run goes on when the dialog
 * is closed.
 *
 * @module
 */

import type { ComponentChildren } from "preact";
import { useEffect, useId, useRef, useState } from "preact/hooks";

import { type BBox, errorMessage, type LayerMetadata } from "../api";
import { MAX_FILE_SIZE } from "../fileTypes";
import {
  buildRequest,
  canBatch,
  type FileSource,
  type FormContext,
  type FormErrors,
  fieldsFor,
  fitsPort,
  fileSource,
  formatOf,
  formatsFor,
  initialForm,
  inPlaceProblem,
  outputModes,
  type OutputMode,
  placeError,
  pruneForm,
  type SourceDraft,
  sourceName,
  suggestName,
  takesList,
  type ToolForm,
  type ToolRequest,
} from "../tools/form";
import { isFinished } from "../tools/runs";
import { useFields } from "../tools/useFields";
import type { RunRecord } from "../tools/useTools";
import {
  getTool,
  type ToolDescription,
  type ToolPort,
  uploadToolFile,
} from "../toolsApi";
import { toast } from "../toast";
import { Icon } from "./Icons";
import { useModal } from "./Modal";
import { ToolHelp } from "./ToolHelp";
import { ToolInput } from "./ToolInputs";
import { ToolParamField } from "./ToolParams";
import { hasResults, RunLog, RunResults, RunState } from "./ToolRunView";

type Tab = "settings" | "results" | "log" | "help";

/** Props of {@link ToolDialog}. */
export type ToolDialogProps = {
  id: string;
  /** Title while the description is loading. */
  name: string;
  /** All layers, in the order of the tree. */
  layers: LayerMetadata[];
  /** The layer selected in the tree. */
  selectedId: string | null;
  /** The layer whose geometry is being edited. */
  editingId: string | null;
  /** Selected features by layer id. */
  selections: Record<string, ReadonlySet<number>>;
  /** Extent of the map view in EPSG:3857. */
  mapExtent: () => BBox | null;
  /** The run to show. */
  record: RunRecord | null;
  onRun: (
    tool: ToolDescription,
    form: ToolForm,
    request: ToolRequest,
  ) => Promise<void>;
  onCancel: (record: RunRecord) => Promise<void>;
  onClose: () => void;
};

/** Dialog of a tool. */
export function ToolDialog(props: ToolDialogProps) {
  const { id, name, record, onClose } = props;
  const titleId = useId();
  const dialogRef = useRef<HTMLDivElement>(null);
  const [loaded, setLoaded] = useState<ToolDescription | null>(null);
  const [error, setError] = useState<string | null>(null);
  useModal(dialogRef, onClose);

  const tool = record?.tool ?? loaded;
  const missing = !tool;
  useEffect(() => {
    if (!missing) {
      return undefined;
    }
    let current = true;
    getTool(id)
      .then((data) => {
        if (current) {
          setLoaded(data);
        }
      })
      .catch((err: unknown) => {
        if (current) {
          setError(errorMessage(err));
        }
      });
    return () => {
      current = false;
    };
  }, [id, missing]);

  return (
    <div
      class="modal-backdrop"
      onPointerDown={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={dialogRef}
        class="modal tool-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <header class="modal-header">
          <h2 id={titleId}>
            <Icon name="tools" size={16} />
            {tool?.name ?? name}
          </h2>
          <button
            type="button"
            class="icon-button"
            aria-label="Close"
            onClick={onClose}
          >
            <Icon name="close" size={16} />
          </button>
        </header>
        {tool ? (
          <ToolDialogBody {...props} tool={tool} />
        ) : (
          <div class="modal-body">
            {error ? (
              <p class="form-error" role="alert">
                Could not load the tool: {error}
              </p>
            ) : (
              <p class="hint">Loading…</p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

const MODE_LABELS: Record<Exclude<OutputMode, "auto">, string> = {
  new: "Save as a new layer",
  in_place: "Change the input layer",
  export: "Export to this computer",
};

function ToolDialogBody(props: ToolDialogProps & { tool: ToolDescription }) {
  const { tool, layers, selectedId, editingId, selections } = props;
  const { mapExtent, record, onRun, onCancel, onClose } = props;
  const id = useId();
  const bodyRef = useRef<HTMLDivElement>(null);
  const [form, setForm] = useState<ToolForm>(() =>
    record
      ? pruneForm(record.form, layers)
      : initialForm(tool, layers, selectedId),
  );
  const [errors, setErrors] = useState<FormErrors>({});
  // Counts refused forms, to move the focus to the first problem.
  const [refused, setRefused] = useState(0);
  // The tab chosen by the user; otherwise it follows the run.
  const [chosen, setChosen] = useState<Tab | null>(null);
  const [starting, setStarting] = useState(false);
  const [cancelling, setCancelling] = useState<string | null>(null);
  const uploadsRef = useRef(new Map<number, AbortController>());

  const used = new Set(
    Object.values(form.inputs)
      .flat()
      .flatMap((s) => (s.kind === "layer" ? [s.layerId] : [])),
  );
  const fields = useFields(layers.filter((l) => used.has(l.id)));
  const ctx: FormContext = { layers, selections, editingId, fields };

  const run = record?.run ?? null;
  const active = run !== null && !isFinished(run.status);
  const results = run !== null && hasResults(run);
  const tab: Tab =
    chosen ??
    (!run ? "settings" : results && isFinished(run.status) ? "results" : "log");

  // The form appears after the dialog, once the description is loaded.
  useEffect(() => {
    bodyRef.current
      ?.querySelector<HTMLElement>(".tool-grid :is(input, select, textarea)")
      ?.focus();
    const uploads = uploadsRef.current;
    return () => uploads.forEach((upload) => upload.abort());
  }, []);

  useEffect(() => {
    if (refused > 0) {
      bodyRef.current
        ?.querySelector<HTMLElement>('[aria-invalid="true"]')
        ?.focus();
    }
  }, [refused]);

  const clearErrors = (...places: string[]) =>
    setErrors((cur) =>
      Object.fromEntries(
        Object.entries(cur).filter(
          ([place]) => place !== "form" && !places.includes(place),
        ),
      ),
    );

  /** Change the form; `places` are the problems that this may solve. */
  const change = (patch: Partial<ToolForm>, ...places: string[]) => {
    setForm((cur) => ({ ...cur, ...patch }));
    clearErrors(...places);
  };

  const setSources = (port: ToolPort, sources: SourceDraft[]) => {
    for (const [key, upload] of uploadsRef.current) {
      const old = form.inputs[port.name]?.some(
        (s) => s.kind === "file" && s.key === key,
      );
      if (old && !sources.some((s) => s.kind === "file" && s.key === key)) {
        upload.abort();
        uploadsRef.current.delete(key);
      }
    }
    change(
      { inputs: { ...form.inputs, [port.name]: sources } },
      `input:${port.name}`,
      "output",
    );
  };

  const addFile = async (port: ToolPort, file: File) => {
    const source = fileSource(file.name);
    const patch = (next: Partial<FileSource>) =>
      setForm((cur) => ({
        ...cur,
        inputs: {
          ...cur.inputs,
          [port.name]: (cur.inputs[port.name] ?? []).map((s) =>
            s.kind === "file" && s.key === source.key ? { ...s, ...next } : s,
          ),
        },
      }));
    const upload = new AbortController();
    setSources(
      port,
      takesList(tool, form, port)
        ? [...(form.inputs[port.name] ?? []), source]
        : [source],
    );
    if (file.size > MAX_FILE_SIZE) {
      patch({
        error: `File is larger than the ${MAX_FILE_SIZE / 1024 / 1024} MB limit.`,
      });
      return;
    }
    uploadsRef.current.set(source.key, upload);
    try {
      const sent = await uploadToolFile(
        file,
        (progress) => patch({ progress }),
        upload.signal,
      );
      patch(
        fitsPort(port, sent.type)
          ? { upload: sent }
          : { error: `This is a ${sent.type} file, which does not fit here.` },
      );
      clearErrors(`input:${port.name}`);
    } catch (err: unknown) {
      if (!upload.signal.aborted) {
        patch({ error: `Upload failed: ${errorMessage(err)}` });
      }
    } finally {
      uploadsRef.current.delete(source.key);
    }
  };

  const refuse = (problems: FormErrors) => {
    setErrors(problems);
    setChosen("settings");
    setRefused((n) => n + 1);
  };

  const submit = async () => {
    const built = buildRequest(tool, form, ctx);
    if ("errors" in built) {
      refuse(built.errors);
      return;
    }
    if (form.mode === "in_place") {
      const names = (form.inputs[tool.inputs[0]?.name ?? ""] ?? [])
        .map((s) => `"${sourceName(s, layers)}"`)
        .join(", ");
      if (
        !window.confirm(
          `Replace the data of ${names}?\n\nThe result is saved on the server for everyone. The old data is lost, and this cannot be undone.`,
        )
      ) {
        return;
      }
    }
    setErrors({});
    setStarting(true);
    try {
      await onRun(tool, form, built.request);
      setChosen(null);
    } catch (err: unknown) {
      refuse(placeError(tool, errorMessage(err)));
    } finally {
      setStarting(false);
    }
  };

  const cancel = async () => {
    if (!record) {
      return;
    }
    setCancelling(record.run.id);
    try {
      await onCancel(record);
    } catch (err: unknown) {
      setCancelling(null);
      toast.error(`Could not cancel: ${errorMessage(err)}`);
    }
  };

  // --------------------------------------------------------------- settings

  const firstPort = tool.inputs[0];
  const firstLayer = tool.inputs
    .flatMap((p) => form.inputs[p.name] ?? [])
    .map((s) =>
      s.kind === "layer" ? layers.find((l) => l.id === s.layerId) : undefined,
    )
    .find((l) => !!l?.bbox);
  const modes = outputModes(tool);
  const inPlace = modes.includes("in_place")
    ? inPlaceProblem(tool, form, ctx)
    : null;

  const outputView = () => {
    const [first] = modes;
    const formats = formatsFor(tool, form, layers);
    if (modes.length === 1 && first === "auto") {
      return null;
    }
    return (
      <fieldset class="tool-output">
        <legend>Result</legend>
        <div class="radio-column">
          {modes.map((mode) => (
            <label key={mode} class="check-row">
              <input
                type="radio"
                name={`${id}-mode`}
                checked={form.mode === mode}
                disabled={
                  mode === "in_place" && !!inPlace && form.mode !== mode
                }
                aria-describedby={
                  mode === "in_place" && inPlace ? `${id}-inplace` : undefined
                }
                onChange={() => change({ mode }, "output", "name")}
              />
              {mode === "auto" ? "Show it here" : MODE_LABELS[mode]}
              {mode === "in_place" && inPlace && (
                <span id={`${id}-inplace`} class="hint">
                  {inPlace}
                </span>
              )}
            </label>
          ))}
        </div>
        {errors["output"] && (
          <p class="form-error" role="alert">
            {errors["output"]}
          </p>
        )}
        {form.mode === "new" && (
          <div class="form-grid">
            <label for={`${id}-name`}>Name</label>
            <div class="tool-control">
              <input
                id={`${id}-name`}
                type="text"
                autocomplete="off"
                maxLength={100}
                value={form.name ?? suggestName(tool, form, layers)}
                aria-invalid={!!errors["name"]}
                aria-describedby={
                  errors["name"]
                    ? `${id}-name-error`
                    : form.batch
                      ? `${id}-name-help`
                      : undefined
                }
                onInput={(e) => change({ name: e.currentTarget.value }, "name")}
              />
              {errors["name"] && (
                <p id={`${id}-name-error`} class="form-error" role="alert">
                  {errors["name"]}
                </p>
              )}
              {form.batch && (
                <p id={`${id}-name-help`} class="hint">
                  The name of its input is added to each result.
                </p>
              )}
            </div>
          </div>
        )}
        {form.mode === "in_place" && (
          <p class="hint">
            Replaces the data on the server for everyone. This cannot be undone.
          </p>
        )}
        {form.mode === "export" && formats.length > 0 && (
          <div class="form-grid">
            <label for={`${id}-format`}>Format</label>
            <select
              id={`${id}-format`}
              value={formatOf(tool, form, layers)?.id ?? ""}
              onChange={(e) => change({ format: e.currentTarget.value })}
            >
              {formats.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.name}
                </option>
              ))}
            </select>
          </div>
        )}
      </fieldset>
    );
  };

  const settings = () => (
    <>
      {tool.description && <p class="hint">{tool.description}</p>}
      {errors["form"] && (
        <p class="form-error" role="alert">
          {errors["form"]}
        </p>
      )}
      {canBatch(tool) && firstPort && (
        <label class="check-row">
          <input
            type="checkbox"
            checked={form.batch}
            onChange={(e) => {
              const batch = e.currentTarget.checked;
              const sources = form.inputs[firstPort.name] ?? [];
              change(
                {
                  batch,
                  inputs: {
                    ...form.inputs,
                    [firstPort.name]: batch ? sources : sources.slice(0, 1),
                  },
                },
                `input:${firstPort.name}`,
                "output",
              );
            }}
          />
          Run as batch, for several layers or files
        </label>
      )}
      {tool.inputs.length + tool.params.length > 0 && (
        <div class="form-grid tool-grid">
          {tool.inputs.map((port) => (
            <ToolInput
              key={port.name}
              port={port}
              sources={form.inputs[port.name] ?? []}
              list={takesList(tool, form, port)}
              batch={form.batch && port === firstPort}
              ctx={ctx}
              error={errors[`input:${port.name}`]}
              onChange={(sources) => setSources(port, sources)}
              onFile={(file) => void addFile(port, file)}
            />
          ))}
          {tool.params.map((param) => (
            <ToolParamField
              key={param.name}
              param={param}
              value={form.params[param.name] ?? ""}
              choice={fieldsFor(tool, form, param, ctx)}
              error={errors[`param:${param.name}`]}
              mapExtent={mapExtent}
              layerExtent={firstLayer?.bbox ?? null}
              onChange={(value) =>
                change(
                  { params: { ...form.params, [param.name]: value } },
                  `param:${param.name}`,
                )
              }
            />
          ))}
        </div>
      )}
      {outputView()}
    </>
  );

  // ----------------------------------------------------------------- render

  const tabs: { id: Tab; label: string }[] = [
    { id: "settings", label: "Settings" },
    ...(results ? [{ id: "results" as const, label: "Results" }] : []),
    { id: "log", label: "Log" },
    { id: "help", label: "Help" },
  ];

  const content: Record<Tab, () => ComponentChildren> = {
    settings,
    results: () => record && <RunResults record={record} layers={layers} />,
    log: () =>
      run ? (
        <RunLog log={run.log} />
      ) : (
        <p class="hint">The log appears here when the tool runs.</p>
      ),
    help: () => <ToolHelp tool={tool} />,
  };

  return (
    <form
      noValidate
      onSubmit={(e) => {
        e.preventDefault();
        if (!active && !starting) {
          void submit();
        }
      }}
    >
      <div class="tool-tabs" role="tablist" aria-label="Sections">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            id={`${id}-tab-${t.id}`}
            aria-selected={tab === t.id}
            aria-controls={`${id}-panel`}
            class={tab === t.id ? "active" : ""}
            onClick={() => setChosen(t.id === "log" && active ? null : t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>
      {run && <RunState run={run} />}
      <div
        ref={bodyRef}
        class="modal-body"
        role="tabpanel"
        id={`${id}-panel`}
        aria-labelledby={`${id}-tab-${tab}`}
      >
        {content[tab]()}
      </div>
      <footer class="modal-footer">
        {active && (
          <button
            type="button"
            class="button button-danger"
            disabled={cancelling === run.id}
            onClick={() => void cancel()}
          >
            {cancelling === run.id ? "Cancelling…" : "Cancel run"}
          </button>
        )}
        <button type="button" class="button" onClick={onClose}>
          {run ? "Close" : "Cancel"}
        </button>
        <button
          type="submit"
          class="button button-primary"
          disabled={active || starting}
        >
          {run ? "Run again" : "Run"}
        </button>
      </footer>
    </form>
  );
}
