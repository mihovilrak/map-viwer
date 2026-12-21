import { defineConfig } from "vite";
import preact from "@preact/preset-vite";

// Dev-server proxy target. Kept separate from VITE_API_BASE_URL (which is
// baked into the bundle) so the browser can use relative URLs in dev.
const backend = process.env.BACKEND_URL ?? "http://localhost:8000";
const proxied = [
  "/api",
  "/tiles",
  "/docs",
  "/redoc",
  "/openapi.json",
  "/health",
];

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [preact()],
  build: {
    rolldownOptions: {
      output: {
        // Keep OpenLayers in its own long-lived chunk so app changes
        // don't invalidate it in browser and nginx caches.
        codeSplitting: {
          groups: [
            {
              name: "ol",
              test: /node_modules[\\/](ol|rbush|quickselect|earcut|pbf|color-[a-z]+)[\\/]/,
            },
          ],
        },
      },
    },
    // OpenLayers alone is larger than the default 500 kB warning limit.
    chunkSizeWarningLimit: 1200,
  },
  server: {
    proxy: Object.fromEntries(
      proxied.map((p) => [p, { target: backend, changeOrigin: true }]),
    ),
  },
});
