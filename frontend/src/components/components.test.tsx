import "@testing-library/jest-dom/vitest";
import {
  createEvent,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/preact";
import { describe, expect, it, vi } from "vitest";

import type { LayerMetadata, RasterLegend } from "../api";
import { defaultStyle } from "../map/symbology";
import { LayerTree, type LayerTreeProps } from "./LayerTree";
import { StatusBar } from "./StatusBar";
import { RasterLegendRows, Swatch, rampGradient } from "./Swatch";

const make = (
  id: string,
  provider: LayerMetadata["provider"],
  geom_type: string | null,
): LayerMetadata => ({
  id,
  name: id,
  source: `${id}.src`,
  provider,
  geom_type,
  srid: 3857,
  bbox: [0, 0, 1, 1],
  bbox_lonlat: null,
  created_at: "2026-01-01T00:00:00Z",
  data_version: 1,
});

const roads = make("roads", "postgis", "MULTILINESTRING");
const parks = make("parks", "postgis", "POLYGON");
const dem = make("dem", "cog", null);
const layers = [roads, parks, dem];

const continuous: RasterLegend = {
  kind: "continuous",
  min: 0,
  max: 1234.5,
  entries: [
    { value: 0, color: "#000000", label: "0" },
    { value: 1, color: "#ffffff", label: "1" },
  ],
};
const palette: RasterLegend = {
  kind: "palette",
  entries: [
    { value: 1, color: "#00ff00", label: "Forest" },
    { value: 2, color: "#0000ff", label: "Water" },
  ],
};

function renderTree(overrides: Partial<LayerTreeProps> = {}) {
  const props: LayerTreeProps = {
    layers,
    styles: Object.fromEntries(
      layers.map((l, i) => [l.id, defaultStyle(l, i)]),
    ),
    legends: {},
    expanded: new Set<string>(),
    selectedId: null,
    basemap: "osm",
    onSelect: vi.fn(),
    onToggleVisible: vi.fn(),
    onToggleExpanded: vi.fn(),
    onExpandAll: vi.fn(),
    onDrop: vi.fn(),
    onMove: vi.fn(),
    onZoomTo: vi.fn(),
    onProperties: vi.fn(),
    onOpenTable: vi.fn(),
    editingId: null,
    onToggleEditing: vi.fn(),
    onRemove: vi.fn(),
    onBasemap: vi.fn(),
    onAdd: vi.fn(),
    ...overrides,
  };
  const result = render(<LayerTree {...props} />);
  return { props, ...result };
}

/** jsdom has no DragEvent, so set clientY by hand. */
const dragOver = (el: HTMLElement, clientY: number) => {
  const event = createEvent.dragOver(el, { dataTransfer: {} });
  Object.defineProperty(event, "clientY", { value: clientY });
  fireEvent(el, event);
};

const row = (name: string) =>
  screen.getByRole("treeitem", { name }).firstElementChild as HTMLElement;

describe("LayerTree", () => {
  it("disables layer tools without a selection", () => {
    renderTree();
    expect(
      screen.getByRole("button", { name: "Zoom to layer" }),
    ).toBeDisabled();
    expect(
      screen.getByRole("button", { name: "Remove layer…" }),
    ).toBeDisabled();
    expect(screen.getByRole("button", { name: "Expand all" })).toBeEnabled();
  });

  it("runs toolbar actions on the selected layer", () => {
    const { props } = renderTree({ selectedId: "parks" });
    fireEvent.click(screen.getByRole("button", { name: "Zoom to layer" }));
    fireEvent.click(screen.getByRole("button", { name: "Layer properties…" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove layer…" }));
    fireEvent.click(screen.getByRole("button", { name: "Expand all" }));
    fireEvent.click(screen.getByRole("button", { name: "Collapse all" }));
    expect(props.onZoomTo).toHaveBeenCalledWith("parks");
    expect(props.onProperties).toHaveBeenCalledWith("parks");
    expect(props.onRemove).toHaveBeenCalledWith("parks");
    expect(props.onExpandAll).toHaveBeenNthCalledWith(1, true);
    expect(props.onExpandAll).toHaveBeenNthCalledWith(2, false);
  });

  it("disables expand tools when no layer has a legend", () => {
    renderTree({ layers: [roads] });
    expect(screen.getByRole("button", { name: "Expand all" })).toBeDisabled();
  });

  it("shows the empty state with an add button", () => {
    const { props } = renderTree({ layers: [] });
    fireEvent.click(screen.getByRole("button", { name: "Add layer" }));
    expect(props.onAdd).toHaveBeenCalled();
  });

  it("handles row clicks, double-clicks and the visibility box", () => {
    const { props } = renderTree();
    fireEvent.click(row("roads"));
    fireEvent.dblClick(row("parks"));
    fireEvent.click(screen.getByRole("checkbox", { name: "Show dem" }));
    expect(props.onSelect).toHaveBeenCalledWith("roads");
    expect(props.onProperties).toHaveBeenCalledWith("parks");
    expect(props.onToggleVisible).toHaveBeenCalledWith("dem");
    // The checkbox does not select the row.
    expect(props.onSelect).toHaveBeenCalledTimes(1);
  });

  it("clears the selection when clicking empty space", () => {
    const { props, container } = renderTree();
    fireEvent.click(container.querySelector(".tree-scroll") as HTMLElement);
    expect(props.onSelect).toHaveBeenCalledWith(null);
  });

  it("supports keyboard navigation and actions", () => {
    const { props } = renderTree({
      selectedId: "parks",
      expanded: new Set(["dem"]),
    });
    const parksRow = row("parks");
    fireEvent.keyDown(parksRow, { key: "ArrowDown" });
    fireEvent.keyDown(parksRow, { key: "ArrowUp" });
    fireEvent.keyDown(parksRow, { key: "ArrowDown", altKey: true });
    fireEvent.keyDown(parksRow, { key: "ArrowUp", altKey: true });
    fireEvent.keyDown(parksRow, { key: " " });
    fireEvent.keyDown(parksRow, { key: "Enter" });
    fireEvent.keyDown(parksRow, { key: "Delete" });
    fireEvent.keyDown(parksRow, { key: "x" });
    expect(props.onSelect).toHaveBeenNthCalledWith(1, "dem");
    expect(props.onSelect).toHaveBeenNthCalledWith(2, "roads");
    expect(props.onMove).toHaveBeenNthCalledWith(1, "parks", "down");
    expect(props.onMove).toHaveBeenNthCalledWith(2, "parks", "up");
    expect(props.onToggleVisible).toHaveBeenCalledWith("parks");
    expect(props.onProperties).toHaveBeenCalledWith("parks");
    expect(props.onRemove).toHaveBeenCalledWith("parks");

    // Arrow keys past the ends do nothing.
    fireEvent.keyDown(row("roads"), { key: "ArrowUp" });
    expect(props.onSelect).toHaveBeenCalledTimes(2);

    // Left collapses an open raster; right only expands closed ones.
    fireEvent.keyDown(row("dem"), { key: "ArrowLeft" });
    fireEvent.keyDown(row("dem"), { key: "ArrowRight" });
    fireEvent.keyDown(row("roads"), { key: "ArrowRight" });
    expect(props.onToggleExpanded).toHaveBeenCalledTimes(1);
    expect(props.onToggleExpanded).toHaveBeenCalledWith("dem");
  });

  it("expands closed rasters with the right arrow", () => {
    const { props } = renderTree();
    fireEvent.keyDown(row("dem"), { key: "ArrowRight" });
    fireEvent.keyDown(row("dem"), { key: "ArrowLeft" });
    expect(props.onToggleExpanded).toHaveBeenCalledTimes(1);
  });

  it("opens a context menu that runs actions and closes", () => {
    const { props } = renderTree();
    fireEvent.contextMenu(row("roads"), { clientX: 10, clientY: 20 });
    const menu = screen.getByRole("menu", { name: "roads actions" });
    expect(menu.style.left).toBe("10px");
    expect(menu.style.top).toBe("20px");
    expect(props.onSelect).toHaveBeenCalledWith("roads");
    expect(
      within(menu).getByRole("menuitem", { name: "Move to Top" }),
    ).toBeDisabled();
    fireEvent.click(
      within(menu).getByRole("menuitem", { name: "Move to Bottom" }),
    );
    expect(props.onMove).toHaveBeenCalledWith("roads", "bottom");
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();

    fireEvent.keyDown(row("dem"), { key: "ContextMenu" });
    const demMenu = screen.getByRole("menu", { name: "dem actions" });
    expect(
      within(demMenu).getByRole("menuitem", { name: "Move to Bottom" }),
    ).toBeDisabled();
    fireEvent.click(
      within(demMenu).getByRole("menuitem", { name: "Properties…" }),
    );
    fireEvent.contextMenu(row("dem"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Remove Layer…" }));
    fireEvent.contextMenu(row("dem"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Zoom to Layer" }));
    fireEvent.contextMenu(row("parks"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Move to Top" }));
    expect(props.onProperties).toHaveBeenCalledWith("dem");
    expect(props.onRemove).toHaveBeenCalledWith("dem");
    expect(props.onZoomTo).toHaveBeenCalledWith("dem");
    expect(props.onMove).toHaveBeenCalledWith("parks", "top");
  });

  it("starts and stops editing from the context menu", () => {
    const { props } = renderTree({ editingId: "roads" });
    fireEvent.contextMenu(row("parks"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Edit Geometry" }));
    expect(props.onToggleEditing).toHaveBeenCalledWith("parks");

    // The layer that is being edited cannot be removed.
    fireEvent.contextMenu(row("roads"));
    expect(
      screen.getByRole("menuitem", { name: "Remove Layer…" }),
    ).toBeDisabled();
    fireEvent.click(screen.getByRole("menuitem", { name: "Stop Editing" }));
    expect(props.onToggleEditing).toHaveBeenLastCalledWith("roads");

    fireEvent.contextMenu(row("dem"));
    expect(
      screen.queryByRole("menuitem", { name: "Edit Geometry" }),
    ).not.toBeInTheDocument();
  });

  it("closes the context menu on Escape, outside clicks and resize", () => {
    renderTree();
    fireEvent.contextMenu(row("roads"));
    const menu = screen.getByRole("menu");
    // Clicks inside the menu keep it open; other keys too.
    fireEvent.pointerDown(menu);
    fireEvent.keyDown(document, { key: "a" });
    expect(screen.getByRole("menu")).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();

    fireEvent.contextMenu(row("roads"));
    fireEvent.pointerDown(document.body);
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();

    fireEvent.contextMenu(row("roads"));
    fireEvent(window, new Event("resize"));
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });

  it("reorders layers by drag and drop", () => {
    const { props } = renderTree();
    const source = row("roads");
    const target = row("dem");
    target.getBoundingClientRect = () =>
      ({ top: 0, height: 20, bottom: 20, left: 0 }) as DOMRect;

    // Dragging over before a drag started is ignored.
    dragOver(target, 15);
    expect(target).not.toHaveClass("drop-after");

    fireEvent.dragStart(source, { dataTransfer: { setData: vi.fn() } });
    expect(source).toHaveClass("dragging");
    dragOver(target, 15);
    expect(target).toHaveClass("drop-after");
    dragOver(target, 5);
    expect(target).toHaveClass("drop-before");
    fireEvent.dragLeave(target, { relatedTarget: document.body });
    expect(target).not.toHaveClass("drop-before");
    dragOver(target, 15);
    fireEvent.drop(target);
    expect(props.onDrop).toHaveBeenCalledWith("roads", "dem", true);
    expect(source).not.toHaveClass("dragging");

    // Dropping a row on itself does nothing.
    fireEvent.dragStart(source, {});
    fireEvent.drop(source);
    fireEvent.dragEnd(source);
    expect(props.onDrop).toHaveBeenCalledTimes(1);
  });

  it("shows raster legends in their loading, missing and loaded states", () => {
    const { rerender, props } = renderTree({ expanded: new Set(["dem"]) });
    expect(screen.getByText("Loading legend…")).toBeInTheDocument();
    rerender(<LayerTree {...props} legends={{ dem: null }} />);
    expect(screen.getByText("No legend")).toBeInTheDocument();
    rerender(<LayerTree {...props} legends={{ dem: palette }} />);
    expect(screen.getByText("Forest")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Collapse legend" }));
    expect(props.onToggleExpanded).toHaveBeenCalledWith("dem");
    expect(props.onSelect).not.toHaveBeenCalled();
  });

  it("switches basemaps from the basemap group", () => {
    const { props, rerender } = renderTree({ basemap: "topo" });
    expect(screen.getByText("OpenTopoMap")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Expand basemaps" }));
    expect(props.onToggleExpanded).toHaveBeenCalledWith("__basemaps");
    rerender(
      <LayerTree
        {...props}
        expanded={new Set(["__basemaps"])}
        basemap="topo"
      />,
    );
    const group = screen.getByRole("radiogroup", { name: "Basemap" });
    expect(
      within(group).getByRole("radio", { name: "OpenTopoMap" }),
    ).toBeChecked();
    fireEvent.click(within(group).getByRole("radio", { name: "No basemap" }));
    expect(props.onBasemap).toHaveBeenCalledWith("none");
  });

  it("marks hidden layers and skips layers without a style", () => {
    const styles = {
      roads: { ...defaultStyle(roads, 0), visible: false },
      parks: defaultStyle(parks, 1),
    };
    renderTree({ styles });
    expect(row("roads")).toHaveClass("hidden-layer");
    expect(
      screen.queryByRole("treeitem", { name: "dem" }),
    ).not.toBeInTheDocument();
  });
});

describe("Swatch", () => {
  const style = defaultStyle(roads, 0);

  it("draws a symbol per geometry kind", () => {
    const { container, rerender } = render(
      <Swatch kind="point" style={style} />,
    );
    expect(container.querySelector("circle")).toHaveAttribute(
      "fill",
      style.fill,
    );
    rerender(<Swatch kind="line" style={style} />);
    expect(container.querySelector("path")).toHaveAttribute(
      "stroke",
      style.stroke,
    );
    rerender(<Swatch kind="polygon" style={style} size={20} />);
    expect(container.querySelector("svg")).toHaveAttribute("width", "20");
    expect(container.querySelector("rect")?.getAttribute("fill")).toMatch(
      /^rgba\(/,
    );
    rerender(<Swatch kind="unknown" style={style} />);
    expect(container.querySelector("rect")).toHaveAttribute(
      "stroke-dasharray",
      "2 2",
    );
  });

  it("draws raster swatches from their legend", () => {
    const { container, rerender } = render(
      <Swatch kind="raster" style={style} legend={continuous} />,
    );
    const swatch = () =>
      container.querySelector(".swatch-raster") as HTMLElement;
    expect(swatch().style.background).toContain("linear-gradient");
    // Preact 11 does not add "px" to numbers; a bare 16 would be dropped.
    expect(swatch().style.width).toBe("16px");
    expect(swatch().style.height).toBe("16px");
    rerender(<Swatch kind="raster" style={style} legend={palette} />);
    expect(swatch().style.background).toContain("conic-gradient");
    rerender(<Swatch kind="raster" style={style} legend={null} />);
    expect(swatch().style.background).toContain("135deg");
  });

  it("builds ramp gradients", () => {
    expect(rampGradient(continuous)).toBe(
      "linear-gradient(90deg, #000000, #ffffff)",
    );
    expect(rampGradient({ ...continuous, entries: [] })).toBe(
      "linear-gradient(90deg, #000, #fff)",
    );
    expect(rampGradient(continuous, "to top")).toBe(
      "linear-gradient(to top, #000000, #ffffff)",
    );
  });

  it("renders legend rows for ramps and classes", () => {
    const { rerender } = render(<RasterLegendRows legend={continuous} />);
    expect(screen.getByText("1,234.5")).toBeInTheDocument();
    rerender(
      <RasterLegendRows
        legend={{ ...continuous, min: null, max: undefined }}
      />,
    );
    expect(screen.queryByText("1,234.5")).not.toBeInTheDocument();
    rerender(<RasterLegendRows legend={palette} />);
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
  });
});

describe("StatusBar", () => {
  const renderBar = (onScale = vi.fn()) => {
    const utils = render(
      <StatusBar
        pointer={[15.5, 45.25]}
        scale={25_000}
        zoom={9.26}
        measurement="1.5 km"
        onScale={onScale}
      />,
    );
    return { onScale, ...utils };
  };

  it("shows pointer, measurement and zoom, and toggles DMS", () => {
    renderBar();
    expect(screen.getByText("1.5 km")).toBeInTheDocument();
    expect(screen.getByText("9.3")).toBeInTheDocument();
    const coords = screen.getByRole("button", { name: "15.50000°, 45.25000°" });
    fireEvent.click(coords);
    expect(coords).toHaveTextContent("45°15′00.0″N");
  });

  it("shows a dash without a pointer", () => {
    render(
      <StatusBar
        pointer={null}
        scale={1000}
        zoom={1}
        measurement={null}
        onScale={vi.fn()}
      />,
    );
    expect(screen.getByText("—")).toBeInTheDocument();
  });

  it("applies valid scales and reverts invalid or cancelled input", () => {
    const { onScale } = renderBar();
    const input = screen.getByRole("textbox", {
      name: "Map scale",
    }) as HTMLInputElement;
    expect(input.value).toBe("1:25,000");

    fireEvent.focus(input);
    fireEvent.input(input, { target: { value: "nonsense" } });
    fireEvent.blur(input);
    expect(onScale).not.toHaveBeenCalled();
    expect(input.value).toBe("1:25,000");

    fireEvent.focus(input);
    fireEvent.input(input, { target: { value: "1:5000" } });
    fireEvent.keyDown(input, { key: "Escape" });
    fireEvent.blur(input);
    expect(onScale).not.toHaveBeenCalled();

    fireEvent.focus(input);
    fireEvent.input(input, { target: { value: "1:5000" } });
    fireEvent.keyDown(input, { key: "Enter" });
    fireEvent.blur(input);
    expect(onScale).toHaveBeenCalledWith(5000);
  });
});

describe("LayerTree attribute table", () => {
  it("opens the table for vector layers only", () => {
    const { props, rerender } = renderTree({ selectedId: "roads" });
    const button = () =>
      screen.getByRole("button", { name: /open attribute table/i });
    fireEvent.click(button());
    expect(props.onOpenTable).toHaveBeenCalledWith("roads");
    rerender(<LayerTree {...props} selectedId="dem" />);
    expect(button()).toBeDisabled();
  });

  it("offers the table in the menu of vector layers", () => {
    const { props } = renderTree();
    fireEvent.contextMenu(screen.getByText("parks"));
    fireEvent.click(
      screen.getByRole("menuitem", { name: "Open Attribute Table" }),
    );
    expect(props.onOpenTable).toHaveBeenCalledWith("parks");
    fireEvent.contextMenu(screen.getByText("dem"));
    expect(
      screen.queryByRole("menuitem", { name: "Open Attribute Table" }),
    ).toBeNull();
  });
});

describe("LayerTree tables", () => {
  const table = { ...make("people", "table", null), srid: null, bbox: null };
  const tree = (overrides: Partial<LayerTreeProps> = {}) =>
    renderTree({
      layers: [table, roads],
      styles: { people: defaultStyle(table, 0), roads: defaultStyle(roads, 1) },
      ...overrides,
    });

  it("have no checkbox, zoom or geometry editing", () => {
    tree({ selectedId: "people" });
    expect(screen.queryByRole("checkbox", { name: "Show people" })).toBeNull();
    for (const name of ["Zoom to layer", "Toggle editing"]) {
      expect(screen.getByRole("button", { name })).toBeDisabled();
    }
    expect(
      screen.getByRole("button", { name: /open attribute table/i }),
    ).toBeEnabled();
    fireEvent.contextMenu(row("people"));
    const items = screen
      .getAllByRole("menuitem")
      .map((item) => item.textContent);
    expect(items).toContain("Open Attribute Table");
    expect(items).not.toContain("Zoom to Layer");
    expect(items).not.toContain("Edit Geometry");
  });

  it("open their rows instead of the properties", () => {
    const { props } = tree();
    fireEvent.dblClick(row("people"));
    fireEvent.keyDown(row("people"), { key: "Enter" });
    fireEvent.keyDown(row("people"), { key: " " });
    expect(props.onOpenTable).toHaveBeenCalledTimes(2);
    expect(props.onProperties).not.toHaveBeenCalled();
    expect(props.onToggleVisible).not.toHaveBeenCalled();
  });
});
