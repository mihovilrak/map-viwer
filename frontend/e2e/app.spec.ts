import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

/**
 * End-to-end flow against a running stack (dev or prod):
 * upload the classified sample COG, check its legend, identify a pixel and
 * remove the layer again; upload the sample cities and work with their
 * attribute table.
 */

const here = path.dirname(fileURLToPath(import.meta.url));
const SAMPLE_COG = path.resolve(
  here,
  "../../backend/sample-data/testdata/sample_cog.tif",
);

const SAMPLE_POINTS = path.resolve(
  here,
  "../../backend/sample-data/points_wgs84.geojson",
);

test.describe("Map Viewer", () => {
  test.beforeEach(({ baseURL }) => {
    test.skip(!baseURL, "baseURL not configured");
  });

  test("shows the layer panel, map tools and basemaps", async ({ page }) => {
    await page.goto("/");
    // Without layers, a hint takes the place of the tree.
    await expect(
      page
        .getByRole("tree", { name: "Map layers" })
        .or(page.locator(".tree-empty")),
    ).toBeVisible();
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

  test("selects, filters and calculates in the attribute table", async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const name = `e2e_points_${Date.now()}`;
    await page.goto("/");
    await page
      .getByRole("button", { name: /add layer/i })
      .first()
      .click();
    const upload = page.getByRole("dialog");
    await upload.locator("#file-input").setInputFiles(SAMPLE_POINTS);
    await upload.getByLabel(/layer name/i).fill(name);
    await upload.getByRole("button", { name: "Upload & Ingest" }).click();
    await expect(upload).toBeHidden({ timeout: 90_000 });

    const item = page.getByRole("treeitem", { name, exact: true });
    await item.locator(".tree-name").click({ button: "right" });
    await page.getByRole("menuitem", { name: "Open Attribute Table" }).click();
    const grid = page.getByRole("grid", { name: `Attributes of ${name}` });
    const rows = grid.locator("tbody tr[aria-selected]");
    const selected = grid.locator('tr[aria-selected="true"]');
    const row = (city: string) => rows.filter({ hasText: city });
    const tool = (label: string) =>
      page.getByRole("button", { name: label, exact: true });
    await expect(row("Split")).toBeVisible();
    const total = await rows.count();

    // Sort: the capital is the largest city.
    await grid.getByRole("button", { name: /^population/ }).click();
    await expect(rows.last()).toContainText("Zagreb");
    await grid.getByRole("button", { name: /^population/ }).click();
    await expect(rows.first()).toContainText("Zagreb");

    // A mistake is explained and selects nothing.
    await tool("Select by expression…").click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Expression", { exact: true }).fill("nothing > 1");
    await dialog.getByRole("button", { name: "Select", exact: true }).click();
    await expect(dialog.getByRole("alert")).toContainText("nothing");
    await dialog
      .getByLabel("Expression", { exact: true })
      .fill('"population" > 200000');
    await dialog.getByRole("button", { name: "Select", exact: true }).click();
    await expect(dialog).toBeHidden();
    await expect(selected).toHaveCount(1);
    await expect(selected).toContainText("Zagreb");

    await tool("Invert selection").click();
    await expect(selected).toHaveCount(total - 1);
    await tool("Invert selection").click();
    await expect(selected).toHaveCount(1);
    await tool("Show only selected").click();
    await expect(rows).toHaveCount(1);
    await tool("Show only selected").click();
    await expect(rows).toHaveCount(total);

    // Calculate a new field for the selected row only.
    await tool("Add field…").click();
    await dialog.getByLabel("Name").fill("thousands");
    await dialog.getByLabel("Type").selectOption("integer");
    await dialog.getByRole("button", { name: "Add", exact: true }).click();
    await expect(dialog).toBeHidden();
    await expect(row("Zagreb")).toContainText("NULL");
    await tool("Field calculator…").click();
    await dialog.getByLabel("Update an existing field").check();
    await dialog.getByLabel("Field", { exact: true }).selectOption("thousands");
    await dialog
      .getByLabel("Expression", { exact: true })
      .fill('round("population" / 1000)');
    page.once("dialog", (d) => void d.accept());
    await dialog.getByRole("button", { name: "Calculate" }).click();
    await expect(dialog).toBeHidden();
    await expect(row("Zagreb")).toContainText("767");
    await expect(row("Split")).toContainText("NULL");

    // Rename it, correct one cell and export the result.
    await tool("Rename field…").click();
    await dialog.getByLabel("Field", { exact: true }).selectOption("thousands");
    await dialog.getByLabel("New name").fill("in thousands");
    await dialog.getByRole("button", { name: "Rename", exact: true }).click();
    await expect(dialog).toBeHidden();
    await expect(
      grid.getByRole("button", { name: /^in thousands/ }),
    ).toBeVisible();
    await tool("Edit cells").click();
    await row("Split").locator("td").last().click();
    const cell = grid.getByRole("textbox", { name: /^in thousands of/ });
    await cell.fill("many");
    await cell.press("Enter");
    await expect(page.getByText(/"in thousands" was not saved/)).toBeVisible();
    await cell.fill("161");
    await cell.press("Enter");
    await expect(cell).toBeHidden();
    await expect(row("Split")).toContainText("161");
    await tool("Edit cells").click();
    await tool("Export to CSV…").click();
    const downloading = page.waitForEvent("download");
    await dialog.getByRole("button", { name: "Export", exact: true }).click();
    const file = await downloading;
    expect(file.suggestedFilename()).toBe(`${name}.csv`);
    const csv = readFileSync(await file.path(), "utf8");
    expect(csv.split(/\r?\n/)[0]).toMatch(/^\uFEFF?fid,.*,in thousands$/);
    expect(csv).toMatch(/Split.*,161\r?\n/);

    await tool("Delete fields…").click();
    await dialog.getByRole("checkbox", { name: /in thousands/ }).check();
    page.once("dialog", (d) => void d.accept());
    await dialog.getByRole("button", { name: "Delete", exact: true }).click();
    await expect(dialog).toBeHidden();
    await expect(
      grid.getByRole("button", { name: /^in thousands/ }),
    ).toBeHidden();

    page.once("dialog", (d) => void d.accept());
    await item.locator(".tree-name").click({ button: "right" });
    await page.getByRole("menuitem", { name: /remove layer/i }).click();
    await expect(item).toBeHidden();
    await expect(grid).toBeHidden();
  });

  test("draws, undoes, saves, splits and discards geometry", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    const name = `e2e_edit_${Date.now()}`;
    await page.goto("/");

    // A new empty layer opens for editing straight away.
    await page.getByRole("button", { name: "New Layer" }).first().click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Name", { exact: true }).fill(name);
    await dialog.getByLabel("Geometry").selectOption("Polygon");
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(dialog).toBeHidden();
    const tools = page.getByRole("toolbar", { name: "Editing tools" });
    await expect(tools).toBeVisible();

    const button = (label: string | RegExp) =>
      tools.getByRole("button", { name: label });
    const box = await page.locator(".map").boundingBox();
    if (!box) throw new Error("The map is not visible");
    const click = async (x: number, y: number) => {
      await page.mouse.click(box.x + x, box.y + y);
      // Two clicks in quick succession would be a double click.
      await page.waitForTimeout(300);
    };
    const draw = async (points: [number, number][], title: string) => {
      for (const [x, y] of points) await click(x, y);
      await page.keyboard.press("Enter");
      await dialog.getByLabel("name", { exact: true }).fill(title);
      await dialog.getByRole("button", { name: "Add", exact: true }).click();
      await expect(dialog).toBeHidden();
    };
    const save = async () => {
      await page.keyboard.press("Control+s");
      // The buttons are also disabled while saving; the mark goes afterwards.
      await expect(page.getByTitle("Unsaved changes")).toBeHidden();
      await expect(button(/^Save changes/)).toBeDisabled();
      await expect(button(/^Undo/)).toBeDisabled();
    };
    /** Outer rings of the saved features. */
    const saved = async (): Promise<number[][][]> => {
      const layers = (await (await page.request.get("/api/layers")).json()) as {
        id: string;
        name: string;
      }[];
      const id = layers.find((layer) => layer.name === name)?.id;
      const response = await page.request.post(
        `/api/layers/${id}/features/query`,
        { data: { bbox: [-2e7, -2e7, 2e7, 2e7] } },
      );
      const { features } = (await response.json()) as {
        features: { geometry: { coordinates: number[][][][] } }[];
      };
      return features.map((feature) => feature.geometry.coordinates[0][0]);
    };

    await button("Add feature").click();
    await draw(
      [
        [250, 150],
        [400, 150],
        [400, 300],
        [250, 300],
      ],
      "west",
    );
    // Clicks near the first polygon's corners snap to them.
    await draw(
      [
        [403, 152],
        [550, 150],
        [550, 300],
        [397, 302],
      ],
      "east",
    );

    await page.keyboard.press("Control+z");
    await expect(button(/^Redo: Add feature/)).toBeEnabled();
    await page.keyboard.press("Control+y");
    await expect(button(/^Redo/)).toBeDisabled();
    expect(await saved()).toHaveLength(0);
    await save();

    const [west, east] = await saved();
    const corners = new Set(west.map(String));
    expect(
      new Set(east.map(String).filter((corner) => corners.has(corner))).size,
    ).toBe(2);

    // Cut the first polygon in two.
    await button("Split features").click();
    await click(320, 120);
    await click(320, 330);
    await page.keyboard.press("Enter");
    await expect(button(/^Undo: Split/)).toBeEnabled();
    await save();
    expect(await saved()).toHaveLength(3);

    // Delete a feature, then change our mind.
    await button("Select features").click();
    await click(480, 230);
    await page.keyboard.press("Delete");
    await expect(button(/^Undo: Delete/)).toBeEnabled();
    await button("Stop Editing").click();
    await dialog.getByRole("button", { name: "Discard", exact: true }).click();
    await expect(tools).toBeHidden();

    await page.reload();
    const item = page.getByRole("treeitem", { name, exact: true });
    await expect(item).toBeVisible();
    expect(await saved()).toHaveLength(3);

    page.once("dialog", (d) => void d.accept());
    await item.locator(".tree-name").click({ button: "right" });
    await page.getByRole("menuitem", { name: /remove layer/i }).click();
    await expect(item).toBeHidden();
  });
});
