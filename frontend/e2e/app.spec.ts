import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

/**
 * End-to-end flow against a running stack (dev or prod):
 * upload the classified sample COG, check its legend, identify a pixel and
 * remove the layer again.
 */

const here = path.dirname(fileURLToPath(import.meta.url));
const SAMPLE_COG = path.resolve(
  here,
  "../../backend/sample-data/testdata/sample_cog.tif",
);

test.describe("Map Viewer", () => {
  test.beforeEach(({ baseURL }) => {
    test.skip(!baseURL, "baseURL not configured");
  });

  test("shows the layer panel, map tools and basemaps", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("tree", { name: "Map layers" })).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Identify features" }),
    ).toBeVisible();
    await expect(
      page.getByRole("radio", { name: "OpenStreetMap" }),
    ).toBeChecked();
  });

  test("uploads a raster, identifies a pixel and removes it", async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const name = `e2e_cog_${Date.now()}`;
    await page.goto("/");

    await page
      .getByRole("button", { name: /add layer/i })
      .first()
      .click();
    const dialog = page.getByRole("dialog");
    await dialog.locator("#file-input").setInputFiles(SAMPLE_COG);
    await dialog.getByLabel(/layer name/i).fill(name);
    await dialog.getByRole("button", { name: "Upload & Ingest" }).click();
    await expect(dialog).toBeHidden({ timeout: 90_000 });

    // The palette legend lists the raster's classes under the tree item.
    const item = page.getByRole("treeitem", { name, exact: true });
    await expect(item).toBeVisible();
    await expect(item.getByText("Urban")).toBeVisible();

    // A new layer is zoomed to; the map centre lies inside the sample raster.
    await page.getByRole("button", { name: "Identify features" }).click();
    const box = await page.locator(".map").boundingBox();
    if (!box) {
      throw new Error("map not rendered");
    }
    await page.waitForTimeout(1000);
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
    await expect(page.locator(".identify-panel")).toContainText(name);

    page.once("dialog", (d) => void d.accept());
    await item.locator(".tree-name").click({ button: "right" });
    await page.getByRole("menuitem", { name: /remove layer/i }).click();
    await expect(item).toBeHidden();
  });
});
