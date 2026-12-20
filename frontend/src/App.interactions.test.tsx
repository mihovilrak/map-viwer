import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/preact";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import {
  axiosError,
  axiosSpies,
  mapSpies,
  rasterLayer,
  resetMocks,
  vectorLayer,
} from "./test/mocks";

vi.mock(
  "maplibre-gl",
  async () => (await import("./test/mocks")).maplibreModule,
);
vi.mock("axios", async () => (await import("./test/mocks")).axiosModule);

describe("App delete and upload interactions", () => {
  beforeEach(() => {
    resetMocks();
    axiosSpies.get.mockResolvedValue({ data: [vectorLayer, rasterLayer] });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("deletes a layer after confirmation and removes it from the map", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(true);
    axiosSpies.delete.mockResolvedValue({ status: 204 });
    mapSpies.getLayer.mockReturnValue({});
    mapSpies.getSource.mockReturnValue({});
    render(<App />);
    await waitFor(() => screen.getByText("roads"));

    fireEvent.click(screen.getByRole("button", { name: "Delete roads" }));

    await waitFor(() =>
      expect(screen.queryByText("roads")).not.toBeInTheDocument(),
    );
    expect(axiosSpies.delete).toHaveBeenCalledWith(
      expect.stringMatching(/\/api\/layers\/v1$/),
    );
    expect(mapSpies.removeSource).toHaveBeenCalledWith("src-v1");
    expect(screen.getByText("dem")).toBeInTheDocument();
  });

  it("does nothing when the deletion is not confirmed", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<App />);
    await waitFor(() => screen.getByText("roads"));

    fireEvent.click(screen.getByRole("button", { name: "Delete roads" }));

    expect(axiosSpies.delete).not.toHaveBeenCalled();
    expect(screen.getByText("roads")).toBeInTheDocument();
  });

  it("shows the backend detail when the deletion fails", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(true);
    axiosSpies.delete.mockRejectedValue(axiosError("Layer not found", 404));
    render(<App />);
    await waitFor(() => screen.getByText("dem"));

    fireEvent.click(screen.getByRole("button", { name: "Delete dem" }));

    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Delete failed: Layer not found",
      ),
    );
  });

  it("opens and closes the upload dialog", async () => {
    render(<App />);
    await waitFor(() => screen.getByText("roads"));

    fireEvent.click(screen.getByRole("button", { name: "Upload Data" }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
