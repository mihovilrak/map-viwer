import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, type Page, test } from "@playwright/test";

/**
 * The tools sidebar and dialog against a running stack: one tool for each kind
 * of input and of result, and what happens after a mistake.
 */

const here = path.dirname(fileURLToPath(import.meta.url));
const sample = (name: string) =>
  path.resolve(here, "../../backend/sample-data", name);

const layer = (page: Page, name: string) =>
  page
    .getByRole("tree", { name: "Map layers" })
    .getByRole("treeitem", { name, exact: true });

/** Upload a file and wait for its layer. */
async function upload(page: Page, file: string, name: string) {
  await page
    .getByRole("button", { name: /add layer/i })
    .first()
    .click();
  const dialog = page.getByRole("dialog");
  await dialog.locator("#file-input").setInputFiles(sample(file));
  await dialog.getByLabel(/layer name/i).fill(name);
  await dialog.getByRole("button", { name: "Upload & Ingest" }).click();
  await expect(dialog).toBeHidden({ timeout: 90_000 });
  await expect(layer(page, name)).toBeVisible();
}

async function remove(page: Page, name: string) {
  page.once("dialog", (d) => void d.accept());
  await layer(page, name).locator(".tree-name").click({ button: "right" });
  await page.getByRole("menuitem", { name: /remove layer/i }).click();
  await expect(layer(page, name)).toBeHidden();
}

/** Find a tool in the sidebar and open its dialog. */
async function openTool(page: Page, name: string) {
  const search = page.getByRole("searchbox", { name: "Search tools" });
  if (!(await search.isVisible())) {
    await page.keyboard.press("t");
  }
  await search.fill(name);
  await page
    .getByRole("tree", { name: "Tools" })
    .getByRole("treeitem", { name, exact: true })
    .click();
  const dialog = page.getByRole("dialog", { name });
  await expect(dialog.getByRole("button", { name: "Run" })).toBeVisible();
  return dialog;
}

test.describe("Tools", () => {
  test.beforeEach(async ({ baseURL, page }) => {
    test.skip(!baseURL, "baseURL not configured");
    test.setTimeout(120_000);
    await page.goto("/");
  });

  test("makes a new layer, after a mistake is corrected", async ({ page }) => {
    const name = `e2e_cities_${Date.now()}`;
    await upload(page, "points_wgs84.geojson", name);
    const dialog = await openTool(page, "Buffer");
    await dialog.getByLabel("Distance", { exact: true }).fill("far");
    await dialog.getByRole("button", { name: "Run" }).click();
    await expect(dialog.getByRole("alert").first()).toBeVisible();

    await dialog.getByLabel("Distance", { exact: true }).fill("5000");
    await dialog.getByLabel("Name", { exact: true }).fill(`${name} zones`);
    await dialog.getByRole("button", { name: "Run" }).click();
    await expect(dialog.getByRole("button", { name: "Run again" })).toBeEnabled(
      { timeout: 60_000 },
    );
    await dialog.getByRole("button", { name: "Close" }).last().click();
    await expect(layer(page, `${name} zones`)).toBeVisible();

    await remove(page, `${name} zones`);
    await remove(page, name);
  });

  test("shows a report without saving anything", async ({ page }) => {
    const name = `e2e_parks_${Date.now()}`;
    await upload(page, "polygons_3857.geojson", name);
    const dialog = await openTool(page, "Layer report");
    await dialog.getByRole("button", { name: "Run" }).click();
    await expect(dialog.getByRole("tab", { name: "Results" })).toHaveAttribute(
      "aria-selected",
      "true",
      { timeout: 60_000 },
    );
    await expect(dialog.getByRole("tabpanel")).toContainText("established");
    await dialog.getByRole("button", { name: "Close" }).last().click();
    await remove(page, name);
  });

  test("exports a file", async ({ page }) => {
    const name = `e2e_export_${Date.now()}`;
    await upload(page, "points_wgs84.geojson", name);
    const dialog = await openTool(page, "Export to CSV");
    await dialog.getByRole("button", { name: "Run" }).click();
    const link = dialog.getByRole("link", { name: /\.csv/ }).first();
    await expect(link).toBeVisible({ timeout: 60_000 });
    const downloading = page.waitForEvent("download");
    await link.click();
    const file = await downloading;
    expect(readFileSync(await file.path(), "utf8")).toContain("Zagreb");
    await dialog.getByRole("button", { name: "Close" }).last().click();
    await remove(page, name);
  });

  test("runs a raster tool", async ({ page }) => {
    const name = `e2e_raster_${Date.now()}`;
    await upload(page, "testdata/sample.tif", name);
    const dialog = await openTool(page, "Raster statistics");
    await dialog.getByRole("button", { name: "Run" }).click();
    await expect(dialog.getByRole("tab", { name: "Results" })).toHaveAttribute(
      "aria-selected",
      "true",
      { timeout: 60_000 },
    );
    await dialog.getByRole("button", { name: "Close" }).last().click();
    await remove(page, name);
  });

  test("reads a file and explains a failure", async ({ page }) => {
    const dialog = await openTool(page, "Import vector file");
    await dialog
      .locator('input[type="file"]')
      .setInputFiles(sample("testdata/sample.gpkg"));
    await dialog.getByLabel("Layer name", { exact: true }).fill("nothing");
    await dialog.getByRole("button", { name: "Run" }).click();
    // The message lists the layers of the file.
    await expect(dialog).toContainText(/airports/, { timeout: 60_000 });
    await expect(
      dialog.getByRole("button", { name: "Run again" }),
    ).toBeEnabled();
  });
});
