import { useEffect } from "react";
import axios, { type AxiosRequestConfig } from "axios";
import App from "./App";
import type { LayerMetadata } from "./App";
import "./styles.css";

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

const mockLayers: LayerMetadata[] = [
  {
    id: "1",
    name: "sample_vector_layer",
    provider: "postgis",
    bbox: [-122.6, 37.4, -122.0, 38.0],
  },
  {
    id: "2",
    name: "sample_raster_layer",
    provider: "cog",
    bbox: [-74.05, 40.70, -73.90, 40.80],
  },
  {
    id: "3",
    name: "sample_layer_no_bbox",
    provider: "geopackage",
    bbox: [-73.98, 40.76, -73.94, 40.80],
  },
];

const originalGet = axios.get.bind(axios);

const mockGet = function (
  url: string,
  config?: AxiosRequestConfig,
): Promise<{
  data: LayerMetadata[];
  status: number;
  statusText: string;
  headers: Record<string, string>;
  config: { url: string };
}> {
  if (url.includes("/api/layers")) {
    console.log("[Ladle Mock] Returning mock layers for:", url);
    return Promise.resolve({
      data: mockLayers,
      status: 200,
      statusText: "OK",
      headers: { "Content-Type": "application/json" },
      config: { url },
    });
  }
  return originalGet(url, config) as Promise<{
    data: LayerMetadata[];
    status: number;
    statusText: string;
    headers: Record<string, string>;
    config: { url: string };
  }>;
};

Object.defineProperty(axios, "get", {
  value: mockGet,
  writable: true,
  configurable: true,
});

/**
 * Default state of the App component with mock API data.
 *
 * This story mocks axios to return mock layer data. The component will display:
 * - A sidebar with available layers
 * - An interactive MapLibre GL map
 * - Layer selection and viewing functionality
 *
 * The mock data includes:
 * - Vector layer (PostGIS): San Francisco Bay Area
 * - Raster layer (COG): Manhattan, New York
 * - GeoPackage layer: Central Park, New York
 */
export const Default = () => {
  return <App />;
};

Default.meta = {
  title: "Components/App",
};

/**
 * App component demonstrating error state.
 *
 * This story shows how the component handles API errors.
 * When the API request fails, an error message is displayed in the sidebar.
 */
export const WithError = () => {
  useEffect(() => {
    const originalGet = axios.get.bind(axios);

    const errorMockGet = function (
      url: string,
      config?: AxiosRequestConfig,
    ): Promise<{
      data: LayerMetadata[];
      status: number;
      statusText: string;
      headers: Record<string, string>;
      config: { url: string };
    } | never> {
      if (url.includes("/api/layers")) {
        return Promise.reject(new Error("Internal Server Error"));
      }
      return originalGet(url, config) as Promise<{
        data: LayerMetadata[];
        status: number;
        statusText: string;
        headers: Record<string, string>;
        config: { url: string };
      }>;
    };
    
    Object.defineProperty(axios, "get", {
      value: errorMockGet,
      writable: true,
      configurable: true,
    });

    return () => {
      Object.defineProperty(axios, "get", {
        value: originalGet,
        writable: true,
        configurable: true,
      });
    };
  }, []);

  return <App />;
};

WithError.meta = {
  title: "Components/App/WithError",
};
