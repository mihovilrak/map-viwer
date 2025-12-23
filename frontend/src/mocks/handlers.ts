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

    return HttpResponse.json(mockLayers);
  }),
];
