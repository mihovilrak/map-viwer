import "@testing-library/jest-dom/vitest";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/preact";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { toast } from "../toast";

import {
  MAX_FILE_SIZE,
  POLL_INTERVAL_MS,
  UploadDialog,
  layerNameError,
  validateFileType,
} from "./UploadDialog";
import { getJob, uploadLayer, type Job } from "../api";

vi.mock("../api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api")>()),
  uploadLayer: vi.fn(),
  getJob: vi.fn(),
}));

vi.mock("../toast", () => ({
  toast: { error: vi.fn(), success: vi.fn(), loading: vi.fn() },
}));

const mockedUpload = vi.mocked(uploadLayer);
const mockedGetJob = vi.mocked(getJob);

const accepted = {
  job_id: "j1",
  upload_id: "u1",
  filename: "roads.geojson",
  status: "pending",
};

function job(status: Job["status"], extra: Partial<Job> = {}): Job {
  return {
    job_id: "j1",
    status,
    filename: "roads.geojson",
    kind: "vector",
    layer_name: "roads",
    ...extra,
  };
}

function setup() {
  const onClose = vi.fn();
  const onSuccess = vi.fn();
  const utils = render(
    <UploadDialog isOpen onClose={onClose} onSuccess={onSuccess} />,
  );
  return { onClose, onSuccess, ...utils };
}

function pickFile(name = "roads.geojson", size = 10): File {
  const file = new File(["x".repeat(size)], name);
  const input = document.querySelector<HTMLInputElement>('input[type="file"]');
  if (!input) {
    throw new Error("file input not rendered");
  }
  fireEvent.change(input, { target: { files: [file] } });
  return file;
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  vi.clearAllMocks();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("validateFileType", () => {
  it.each([
    ["a.geojson", "vector"],
    ["A.GPKG", "vector"],
    ["shapes.zip", "vector"],
    ["b.fgb", "vector"],
    ["dem.tif", "raster"],
    ["dem.TIFF", "raster"],
    ["x.jp2", "raster"],
    ["people.csv", "table"],
    ["people.XLSX", "table"],
    ["photo.png", null],
    ["noext", null],
  ])("%s -> %s", (name, kind) => {
    expect(validateFileType(name)).toBe(kind);
  });
});

describe("layerNameError", () => {
  it.each(["", "   ", "roads", "općine", "Roads 2024 (v1.2)", "a-b_c"])(
    "accepts %j",
    (name) => {
      expect(layerNameError(name)).toBeNull();
    },
  );

  it.each(["-leading", "semi;colon", "x".repeat(101), "<script>"])(
    "rejects %j",
    (name) => {
      expect(layerNameError(name)).not.toBeNull();
    },
  );
});

describe("UploadDialog", () => {
  it("renders nothing when closed", () => {
    render(
      <UploadDialog isOpen={false} onClose={vi.fn()} onSuccess={vi.fn()} />,
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("renders the drop zone", () => {
    setup();
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText(/drag & drop/i)).toBeInTheDocument();
  });

  it("rejects unsupported and oversized files", () => {
    setup();
    pickFile("photo.png");
    expect(toast.error).toHaveBeenCalledWith(
      expect.stringContaining("Unsupported file type"),
    );

    const big = new File(["x"], "big.tif");
    Object.defineProperty(big, "size", { value: MAX_FILE_SIZE + 1 });
    fireEvent.change(document.querySelector('input[type="file"]')!, {
      target: { files: [big] },
    });
    expect(toast.error).toHaveBeenCalledWith(
      expect.stringContaining("MB limit"),
    );
    expect(screen.queryByText("Upload & Ingest")).not.toBeInTheDocument();
  });

  it("accepts a dropped file", () => {
    setup();
    const file = new File(["x"], "dem.tif");
    fireEvent.drop(screen.getByRole("dialog"), {
      dataTransfer: { files: [file] },
    });
    expect(screen.getByText("dem.tif")).toBeInTheDocument();
  });

  it("uploads, polls and completes", async () => {
    mockedUpload.mockResolvedValue(accepted);
    mockedGetJob
      .mockResolvedValueOnce(job("processing"))
      .mockResolvedValueOnce(
        job("completed", { layer: null, layer_name: "Roads" }),
      );
    const { onClose, onSuccess } = setup();
    const file = pickFile();

    fireEvent.input(screen.getByLabelText(/layer name/i), {
      target: { value: " Roads " },
    });
    fireEvent.click(screen.getByRole("button", { name: "Upload & Ingest" }));

    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent(/processing/i),
    );
    expect(mockedUpload).toHaveBeenCalledWith(
      file,
      "Roads",
      expect.any(Function),
    );
    expect(mockedGetJob).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    });
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent(/completed/i),
    );
    expect(onSuccess).toHaveBeenCalledTimes(1);
    expect(toast.success).toHaveBeenCalledWith('Layer "Roads" is ready', {
      id: "upload",
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1500);
    });
    expect(onClose).toHaveBeenCalled();
  });

  it("sends no layer name when left empty", async () => {
    mockedUpload.mockResolvedValue(accepted);
    mockedGetJob.mockResolvedValue(job("completed"));
    setup();
    pickFile();
    fireEvent.click(screen.getByRole("button", { name: "Upload & Ingest" }));
    await waitFor(() => expect(mockedUpload).toHaveBeenCalled());
    expect(mockedUpload.mock.calls[0][1]).toBeUndefined();
  });

  it("blocks an invalid layer name", () => {
    setup();
    pickFile();
    fireEvent.input(screen.getByLabelText(/layer name/i), {
      target: { value: "bad;name" },
    });
    expect(screen.getByLabelText(/layer name/i)).toHaveAttribute(
      "aria-invalid",
      "true",
    );
    expect(
      screen.getByRole("button", { name: "Upload & Ingest" }),
    ).toBeDisabled();
  });

  it("shows the ingestion error and offers a retry", async () => {
    mockedUpload.mockResolvedValue(accepted);
    mockedGetJob.mockResolvedValue(job("failed", { error: "No features" }));
    const { onSuccess } = setup();
    pickFile();
    fireEvent.click(screen.getByRole("button", { name: "Upload & Ingest" }));

    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Ingestion failed: No features",
      ),
    );
    expect(onSuccess).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });

  it("shows upload errors", async () => {
    mockedUpload.mockRejectedValue(new Error("Network Error"));
    setup();
    pickFile();
    fireEvent.click(screen.getByRole("button", { name: "Upload & Ingest" }));
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Upload failed: Network Error",
      ),
    );
    expect(mockedGetJob).not.toHaveBeenCalled();
  });

  it("gives up after repeated polling failures", async () => {
    mockedUpload.mockResolvedValue(accepted);
    mockedGetJob.mockRejectedValue(new Error("offline"));
    setup();
    pickFile();
    fireEvent.click(screen.getByRole("button", { name: "Upload & Ingest" }));
    await waitFor(() => expect(mockedGetJob).toHaveBeenCalledTimes(1));

    for (let i = 0; i < 4; i += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      });
    }
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Could not get ingestion status: offline",
      ),
    );
    expect(mockedGetJob).toHaveBeenCalledTimes(5);
  });

  it("stops polling when closed", async () => {
    mockedUpload.mockResolvedValue(accepted);
    mockedGetJob.mockResolvedValue(job("processing"));
    const { rerender } = setup();
    pickFile();
    fireEvent.click(screen.getByRole("button", { name: "Upload & Ingest" }));
    await waitFor(() => expect(mockedGetJob).toHaveBeenCalledTimes(1));

    rerender(
      <UploadDialog isOpen={false} onClose={vi.fn()} onSuccess={vi.fn()} />,
    );
    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 3);
    });
    expect(mockedGetJob).toHaveBeenCalledTimes(1);
  });

  it("does not close on overlay click while busy", async () => {
    mockedUpload.mockReturnValue(new Promise(() => {}));
    const { onClose, container } = setup();
    pickFile();
    fireEvent.click(screen.getByRole("button", { name: "Upload & Ingest" }));
    await waitFor(() =>
      expect(screen.getByRole("progressbar")).toBeInTheDocument(),
    );

    fireEvent.click(container.querySelector(".upload-dialog-overlay")!);
    expect(onClose).not.toHaveBeenCalled();
  });
});
