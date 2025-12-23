import type { Meta, StoryObj } from "@storybook/react";
import { http, HttpResponse } from "msw";
import { useEffect } from "react";
import axios from "axios";
import App from "./App";
import { handlers } from "./mocks/handlers";
import type { LayerMetadata } from "./App";

/**
 * Main application component for the map viewer.
 *
 * Displays a list of available layers and renders them on a MapLibre GL map.
 * Supports both vector (PostGIS) and raster (COG) layers.
 *
 * ## Features
 * - Fetches layer metadata from backend API (`/api/layers`)
 * - Displays layers in a sidebar with provider information
 * - Renders interactive MapLibre GL map with OpenStreetMap base layer
 * - Supports vector tile layers (PostGIS via Tegola)
 * - Supports raster tile layers (COG via rio-tiler)
 * - Click "View" button to zoom to layer extent and add to map
 *
 * ## Map Integration
 * - Vector layers: Added as vector tile sources with fill and line layers
 * - Raster layers: Added as raster tile sources
 * - Automatic zoom to layer bounding box when selected
 *
 * ## API Integration
 * The component fetches layer metadata from the backend API endpoint `/api/layers`.
 * The API base URL is configured via the `VITE_API_BASE_URL` environment variable,
 * or defaults to the current window origin or `http://localhost:8000`.
 *
 * @see {@link LayerMetadata} for the layer metadata type definition
 */
const meta: Meta<typeof App> = {
  title: "Components/App",
  component: App,
  parameters: {
    layout: "fullscreen",
    msw: {
      handlers,
    },
    docs: {
      description: {
        component:
          "The main application component that provides a map viewer interface with layer management. " +
          "It displays available geospatial layers in a sidebar and renders them on an interactive MapLibre GL map. " +
          "Supports both vector (PostGIS) and raster (COG) layer types.",
      },
    },
  },
  tags: ["autodocs"],
  argTypes: {
    // App component doesn't accept props, so controls are not applicable
  },
};

export default meta;
type Story = StoryObj<typeof App>;

/**
 * Default state of the App component with mock API data.
 *
 * This story uses MSW (Mock Service Worker) to intercept API calls and return
 * mock layer data. The component will display:
 * - A sidebar with available layers
 * - An interactive MapLibre GL map
 * - Layer selection and viewing functionality
 *
 * The mock data includes:
 * - Vector layers (PostGIS provider)
 * - Raster layers (COG provider)
 * - Layers with and without bounding boxes
 */
export const Default: Story = {
  decorators: [
    (Story) => {
      useEffect(() => {
        const mockLayers: LayerMetadata[] = [
          {
            id: "1",
            name: "sample_vector_layer",
            provider: "postgis",
            bbox: [-180, -85, 180, 85],
          },
          {
            id: "2",
            name: "sample_raster_layer",
            provider: "cog",
            bbox: [-100, 30, -80, 50],
          },
          {
            id: "3",
            name: "sample_layer_no_bbox",
            provider: "geopackage",
          },
        ];

        const originalGet = axios.get;

        (axios.get as unknown) = async (url: string) => {
          if (url.includes("/api/layers")) {
            try {
              const response = await originalGet(url);
              if (response.status === 200 && response.data) {
                return response;
              }
            } catch {
              console.log(
                "[Storybook] Using fallback mock data for /api/layers",
              );
            }
            return Promise.resolve({
              data: mockLayers,
              status: 200,
              statusText: "OK",
              headers: { "Content-Type": "application/json" },
              config: { url },
            });
          }
          return originalGet(url);
        };

        return () => {
          axios.get = originalGet;
        };
      }, []);

      return <Story />;
    },
  ],
  parameters: {
    msw: {
      handlers: [],
    },
    docs: {
      description: {
        story:
          "The default state of the application with mock layer data. " +
          "In production, layers are fetched from the backend API configured via `VITE_API_BASE_URL` environment variable.",
      },
    },
  },
};

/**
 * App component demonstrating error state.
 *
 * This story shows how the component handles API errors.
 * When the API request fails, an error message is displayed in the sidebar.
 */
export const WithError: Story = {
  parameters: {
    msw: {
      handlers: [
        http.get(/.*\/api\/layers$/, () => {
          return HttpResponse.json(
            { error: "Internal Server Error" },
            { status: 500 },
          );
        }),
      ],
    },
    docs: {
      description: {
        story:
          "Demonstrates the error state when the API request fails. " +
          "An error message will be displayed in the sidebar.",
      },
    },
  },
};
