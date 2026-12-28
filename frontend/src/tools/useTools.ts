/**
 * State of the tools for the application: the panel, the open dialog, and
 * runs, which go on when their dialog is closed.
 *
 * @module
 */

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "preact/hooks";

import { errorMessage } from "../api";
import {
  cancelRun,
  listTools,
  runTool,
  runToolBatch,
  type ToolDescription,
  type ToolRun,
  type ToolSummary,
} from "../toolsApi";
import {
  loadToolPrefs,
  saveToolPrefs,
  type ToolPrefs,
  withRecent,
} from "./catalogue";
import type { ToolForm, ToolRequest } from "./form";
import { isFinished, watchRun } from "./runs";

/** Finished runs that are kept for the list in the panel. */
const MAX_RUNS = 20;

/** A run, with what it was started with. */
export type RunRecord = { tool: ToolDescription; form: ToolForm; run: ToolRun };

/** The open dialog. */
export type OpenTool = {
  /** Changes with every opening. */
  key: number;
  id: string;
  name: string;
  /** The run it shows. */
  runId: string | null;
};

/**
 * State and actions of the tools.
 *
 * @param onFinished - A run ended; `shown` tells if its dialog is open.
 */
export function useTools(
  onFinished: (record: RunRecord, shown: boolean) => void,
) {
  const [panelOpen, setPanelOpen] = useState(false);
  const [list, setList] = useState<ToolSummary[] | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [prefs, setPrefs] = useState<ToolPrefs>(loadToolPrefs);
  const [dialog, setDialog] = useState<OpenTool | null>(null);
  const [records, setRecords] = useState<RunRecord[]>([]);

  const latestRef = useRef({ onFinished, dialog });
  useLayoutEffect(() => {
    latestRef.current = { onFinished, dialog };
  });
  const loadingRef = useRef(false);
  const openedRef = useRef(0);
  const watchesRef = useRef(new Map<string, () => void>());

  useEffect(() => {
    const watches = watchesRef.current;
    return () => {
      watches.forEach((stop) => stop());
      watches.clear();
    };
  }, []);

  const load = async () => {
    if (loadingRef.current) {
      return;
    }
    loadingRef.current = true;
    setListError(null);
    try {
      setList(await listTools());
    } catch (err: unknown) {
      setListError(errorMessage(err));
    } finally {
      loadingRef.current = false;
    }
  };

  const showPanel = (open: boolean) => {
    setPanelOpen(open);
    if (open && !list) {
      void load();
    }
  };

  const changePrefs = (patch: Partial<ToolPrefs>) => {
    const next = { ...prefs, ...patch };
    setPrefs(next);
    saveToolPrefs(next);
  };

  const openTool = (tool: { id: string; name: string }) => {
    changePrefs({ recent: withRecent(prefs.recent, tool.id) });
    openedRef.current += 1;
    setDialog({
      key: openedRef.current,
      id: tool.id,
      name: tool.name,
      runId: null,
    });
  };

  const openRun = ({ tool, run }: RunRecord) => {
    openedRef.current += 1;
    setDialog({
      key: openedRef.current,
      id: tool.id,
      name: tool.name,
      runId: run.id,
    });
  };

  const update = useCallback((record: RunRecord) => {
    const { run } = record;
    setRecords((cur) =>
      cur.map((r) =>
        // An answer that comes late must not bring an ended run back.
        r.run.id === run.id && !isFinished(r.run.status) ? record : r,
      ),
    );
    if (isFinished(run.status) && watchesRef.current.has(run.id)) {
      watchesRef.current.get(run.id)?.();
      watchesRef.current.delete(run.id);
      const { onFinished: report, dialog: shown } = latestRef.current;
      report(record, shown?.runId === run.id);
    }
  }, []);

  /**
   * Start a tool, and show the run in the dialog that asked for it.
   *
   * @param key - {@link OpenTool.key} of the dialog.
   */
  const start = async (
    key: number,
    tool: ToolDescription,
    form: ToolForm,
    request: ToolRequest,
  ): Promise<void> => {
    const run =
      request.kind === "batch"
        ? await runToolBatch(tool.id, request.body)
        : await runTool(tool.id, request.body);
    const record: RunRecord = { tool, form, run };
    let last = run;
    setRecords((cur) => {
      const active = cur.filter((r) => !isFinished(r.run.status));
      const ended = cur.filter((r) => isFinished(r.run.status));
      const kept = new Set([...active, ...ended.slice(0, MAX_RUNS - 1)]);
      return [record, ...cur.filter((r) => kept.has(r))];
    });
    setDialog((cur) => (cur?.key === key ? { ...cur, runId: run.id } : cur));
    watchesRef.current.set(
      run.id,
      watchRun(
        run.id,
        (next) => {
          last = next;
          update({ ...record, run: next });
        },
        (message) =>
          update({
            ...record,
            run: {
              ...last,
              status: "failed",
              error: `Lost contact with the server, the tool may still be running: ${message}`,
            },
          }),
      ),
    );
  };

  /** Ask a run to stop. */
  const cancel = async (record: RunRecord): Promise<void> => {
    const run = await cancelRun(record.run.id);
    update({ ...record, run });
  };

  return {
    panelOpen,
    showPanel,
    list,
    listError,
    reload: load,
    prefs,
    changePrefs,
    dialog,
    record: records.find((r) => r.run.id === dialog?.runId) ?? null,
    openTool,
    openRun,
    closeDialog: () => setDialog(null),
    records,
    start,
    cancel,
  };
}

/** What {@link useTools} returns. */
export type Tools = ReturnType<typeof useTools>;
