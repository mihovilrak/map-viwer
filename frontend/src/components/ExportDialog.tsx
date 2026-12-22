/**
 * Dialog that downloads the attribute table as a CSV file.
 *
 * @module
 */

import { useId, useState } from "preact/hooks";

import {
  errorMessage,
  exportCsv,
  type LayerMetadata,
  type RowsQuery,
} from "../api";
import { Modal } from "./Modal";

/** Props of {@link ExportDialog}. */
export type ExportDialogProps = {
  layer: LayerMetadata;
  /** What the table shows. */
  query: RowsQuery;
  /** Number of rows the table shows. */
  matched: number;
  selection: ReadonlySet<number>;
  onClose: () => void;
};

const rowsLabel = (n: number): string =>
  `${n.toLocaleString("en")} ${n === 1 ? "row" : "rows"}`;

/** Let the browser save a file. */
function download(file: Blob, name: string): void {
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  // Some browsers start the download after the click returns.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

/** Choose the rows to export: those in the table, or the selected ones. */
export function ExportDialog(props: ExportDialogProps) {
  const { layer, query, matched, selection, onClose } = props;
  const id = useId();
  const [selectedOnly, setSelectedOnly] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    setBusy(true);
    try {
      const file = await exportCsv(
        layer.id,
        selectedOnly
          ? {
              sort: query.sort,
              descending: query.descending,
              selected: [...selection],
              only_selected: true,
            }
          : query,
      );
      download(file, `${layer.name}.csv`);
      onClose();
    } catch (err: unknown) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  const choice = (value: boolean, label: string, disabled: boolean) => (
    <label>
      <input
        type="radio"
        name={`${id}-rows`}
        checked={selectedOnly === value}
        disabled={disabled}
        onChange={() => {
          setSelectedOnly(value);
          setError(null);
        }}
      />{" "}
      {label}
    </label>
  );

  return (
    <Modal
      title="Export to CSV"
      icon="download"
      submitLabel="Export"
      busy={busy}
      onSubmit={() => void submit()}
      onClose={onClose}
    >
      <div class="radio-row" role="radiogroup" aria-label="Rows to export">
        {choice(false, `Rows in the table (${rowsLabel(matched)})`, false)}
        {choice(
          true,
          `Selected features (${rowsLabel(selection.size)})`,
          selection.size === 0,
        )}
      </div>
      {error && (
        <p class="form-error" role="alert">
          {error}
        </p>
      )}
      <p class="hint">
        The file has the feature id and all fields in the current sort order,
        without geometry. Rows hidden by a filter are only exported if you
        choose the selected features.
      </p>
    </Modal>
  );
}
