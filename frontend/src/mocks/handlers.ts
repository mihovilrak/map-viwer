import { http, HttpResponse, HttpHandler } from "msw";
import type { LayerMetadata } from "../App";

/**
 * Mock API handlers for Storybook.
 *
 * These handlers intercept API requests and return mock data,
 * allowing components to be developed and documented in isolation.
 */
export const handlers: HttpHandler[] = [
  http.get(/.*\/api\/layers$/, () => {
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

    return HttpResponse.json(mockLayers);
  }),
];
