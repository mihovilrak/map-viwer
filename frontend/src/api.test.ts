import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  MVT_SOURCE_LAYER,
  addField,
  apiBase,
  calculateField,
  createLayer,
  deleteFields,
  deleteLayer,
  errorMessage,
  exportCsv,
  getJob,
  getLegend,
  getPixelValues,
  getRows,
  getSelectionBBox,
  listLayers,
  offsetGeometry,
  queryFeatures,
  rasterTileUrl,
  renameField,
  saveFeatures,
  saveProblem,
  selectFeatures,
  setCell,
  uploadLayer,
  vectorTileUrl,
} from "./api";
import { axiosError, axiosSpies, resetMocks, vectorLayer } from "./test/mocks";

vi.mock("axios", async () => (await import("./test/mocks")).axiosModule);

beforeEach(resetMocks);

describe("URLs", () => {
  it("has no trailing slash in the base URL", () => {
    expect(apiBase).not.toMatch(/\/$/);
  });

  it("builds tile URL templates and encodes ids", () => {
    expect(vectorTileUrl("a b", 3)).toBe(
      `${apiBase}/tiles/vector/a%20b/{z}/{x}/{y}.pbf?v=3`,
    );
    expect(rasterTileUrl("r1")).toBe(
      `${apiBase}/tiles/raster/r1/{z}/{x}/{y}.png`,
    );
    expect(rasterTileUrl("r1", "viridis")).toBe(
      `${apiBase}/tiles/raster/r1/{z}/{x}/{y}.png?colormap=viridis`,
    );
    // Tiles of a changed raster must not come from the cache.
    expect(rasterTileUrl("r1", "viridis", 2)).toMatch(
      /\?colormap=viridis&v=2$/,
    );
    expect(rasterTileUrl("r1", null, 2)).toMatch(/\.png\?v=2$/);
    expect(MVT_SOURCE_LAYER).toBe("layer");
  });
});

describe("requests", () => {
  it("lists layers", async () => {
    axiosSpies.get.mockResolvedValue({ data: [vectorLayer] });
    await expect(listLayers()).resolves.toEqual([vectorLayer]);
    expect(axiosSpies.get).toHaveBeenCalledWith(`${apiBase}/api/layers`);
  });

  it("deletes a layer", async () => {
    axiosSpies.delete.mockResolvedValue({ status: 204 });
    await deleteLayer("v1");
    expect(axiosSpies.delete).toHaveBeenCalledWith(`${apiBase}/api/layers/v1`);
  });

  it("fetches a legend with an optional colour ramp", async () => {
    const legend = { kind: "continuous", entries: [], min: 0, max: 1 };
    axiosSpies.get.mockResolvedValue({ data: legend });
    await expect(getLegend("r1")).resolves.toEqual(legend);
    expect(axiosSpies.get).toHaveBeenCalledWith(
      `${apiBase}/api/layers/r1/legend`,
      undefined,
    );
    await getLegend("r1", "magma");
    expect(axiosSpies.get).toHaveBeenLastCalledWith(
      `${apiBase}/api/layers/r1/legend`,
      { params: { colormap: "magma" } },
    );
  });

  it("fetches pixel values", async () => {
    const values = [{ band: 1, value: 5, label: "Urban" }];
    axiosSpies.get.mockResolvedValue({ data: { values } });
    await expect(getPixelValues("r 1", 15.9, 45.8)).resolves.toEqual(values);
    expect(axiosSpies.get).toHaveBeenCalledWith(
      `${apiBase}/api/layers/r%201/value`,
      { params: { lon: 15.9, lat: 45.8 } },
    );
  });

  it("fetches a job", async () => {
    axiosSpies.get.mockResolvedValue({
      data: { job_id: "j1", status: "pending" },
    });
    await expect(getJob("j1")).resolves.toMatchObject({ status: "pending" });
    expect(axiosSpies.get).toHaveBeenCalledWith(
      `${apiBase}/api/layers/jobs/j1`,
    );
  });

  it("uploads multipart data with an optional name and reports progress", async () => {
    const accepted = {
      job_id: "j1",
      upload_id: "u1",
      filename: "a.geojson",
      status: "pending",
    };
    axiosSpies.post.mockImplementation((_url, _form, config) => {
      config.onUploadProgress({ loaded: 50, total: 200 });
      config.onUploadProgress({ loaded: 10 }); // no total -> ignored
      return Promise.resolve({ data: accepted });
    });
    const onProgress = vi.fn();
    const file = new File(["{}"], "a.geojson");

    await expect(uploadLayer(file, "Roads", onProgress)).resolves.toEqual(
      accepted,
    );

    const [url, form] = axiosSpies.post.mock.calls[0];
    expect(url).toBe(`${apiBase}/api/layers/upload`);
    expect((form as FormData).get("file")).toBeInstanceOf(File);
    expect((form as FormData).get("layer_name")).toBe("Roads");
    expect(onProgress).toHaveBeenCalledTimes(1);
    expect(onProgress).toHaveBeenCalledWith(25);
  });

  it("omits layer_name when not given", async () => {
    axiosSpies.post.mockResolvedValue({ data: {} });
    await uploadLayer(new File(["x"], "a.tif"));
    expect(
      (axiosSpies.post.mock.calls[0][1] as FormData).has("layer_name"),
    ).toBe(false);
  });
});

describe("errorMessage", () => {
  it("uses a string detail", () => {
    expect(errorMessage(axiosError("Unsupported file type"))).toBe(
      "Unsupported file type",
    );
  });

  it("uses the first validation message", () => {
    expect(errorMessage(axiosError([{ msg: "Field required" }], 422))).toBe(
      "Field required",
    );
  });

  it("falls back to the error message", () => {
    expect(errorMessage(axiosError(undefined, 500))).toBe(
      "Request failed with status code 500",
    );
    expect(errorMessage(new Error("boom"))).toBe("boom");
    expect(errorMessage("plain")).toBe("plain");
  });
});

describe("attribute table requests", () => {
  const url = (path: string) => `${apiBase}/api/layers/a%20b/${path}`;

  it("posts queries and unwraps the answers", async () => {
    axiosSpies.post.mockResolvedValue({ data: { fids: [1, 2], bbox: null } });
    await expect(selectFeatures("a b", { invert: [3] })).resolves.toEqual([
      1, 2,
    ]);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(url("select"), {
      invert: [3],
    });
    await expect(getSelectionBBox("a b", [1])).resolves.toBeNull();
    expect(axiosSpies.post).toHaveBeenLastCalledWith(url("selection/bbox"), {
      fids: [1],
    });
    await getRows("a b", { limit: 5 });
    expect(axiosSpies.post).toHaveBeenLastCalledWith(url("rows"), { limit: 5 });
  });

  it("posts changes and returns the updated layer", async () => {
    axiosSpies.post.mockResolvedValue({ data: vectorLayer });
    await expect(addField("a b", "x", "text")).resolves.toEqual(vectorLayer);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(url("fields"), {
      name: "x",
      type: "text",
    });
    await deleteFields("a b", ["x"]);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(url("fields/delete"), {
      names: ["x"],
    });
    const request = { field: "x", expression: "1" };
    await calculateField("a b", request);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(url("calculate"), request);
    await renameField("a b", "x", "y");
    expect(axiosSpies.post).toHaveBeenLastCalledWith(url("fields/rename"), {
      name: "x",
      new_name: "y",
    });
    await setCell("a b", 3, "x", null);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(url("cell"), {
      fid: 3,
      field: "x",
      value: null,
    });
  });

  it("exports CSV and unpacks errors sent as a blob", async () => {
    const file = new Blob(["fid"]);
    axiosSpies.post.mockResolvedValueOnce({ data: file });
    await expect(exportCsv("a b", { filter: "x > 1" })).resolves.toBe(file);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(
      url("export"),
      { filter: "x > 1" },
      { responseType: "blob" },
    );
    for (const [body, message] of [
      ['{"detail":"Unknown field"}', "Unknown field"],
      ["<html>", "Request failed"],
    ]) {
      const error = Object.assign(axiosError(""), {
        message: "Request failed",
        response: { status: 400, data: new Blob([body]) },
      });
      axiosSpies.post.mockRejectedValueOnce(error);
      const caught: unknown = await exportCsv("a b", {}).catch(
        (err: unknown) => err,
      );
      expect(errorMessage(caught)).toBe(message);
    }
  });
});

describe("geometry requests", () => {
  const point = { type: "Point" as const, coordinates: [1, 2] };

  it("queries and saves features", async () => {
    const page = { features: [], truncated: false };
    axiosSpies.post.mockResolvedValue({ data: page });
    await expect(queryFeatures("a b", { fids: [1] })).resolves.toEqual(page);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(
      `${apiBase}/api/layers/a%20b/features/query`,
      { fids: [1] },
    );
    const changes = {
      added: [{ id: -1, geometry: point, values: {} }],
      updated: [],
      deleted: [],
    };
    axiosSpies.post.mockResolvedValue({
      data: { layer: vectorLayer, saved: [] },
    });
    const result = await saveFeatures("a b", changes);
    expect(result.layer).toEqual(vectorLayer);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(
      `${apiBase}/api/layers/a%20b/features/save`,
      changes,
    );
  });

  it("creates layers and offsets geometries", async () => {
    axiosSpies.post.mockResolvedValue({ data: vectorLayer });
    const layer = { name: "New", geometry_type: "Point" as const, fields: [] };
    await expect(createLayer(layer)).resolves.toEqual(vectorLayer);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(
      `${apiBase}/api/layers`,
      layer,
    );
    axiosSpies.post.mockResolvedValue({ data: point });
    await expect(offsetGeometry(point, 5, "round")).resolves.toEqual(point);
    expect(axiosSpies.post).toHaveBeenLastCalledWith(
      `${apiBase}/api/geometry/offset`,
      { geometry: point, distance: 5, join: "round" },
    );
  });

  it("recognises problems that the user can decide about", () => {
    const problem = { detail: "Changed", reason: "changed", ids: [4] };
    const error = Object.assign(axiosError("Changed", 409), {
      response: { status: 409, data: problem },
    });
    expect(saveProblem(error)).toEqual(problem);
    expect(saveProblem(axiosError("Other", 400))).toBeNull();
    expect(saveProblem(new Error("x"))).toBeNull();
  });
});
