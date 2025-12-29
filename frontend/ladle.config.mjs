/** @type {import('ladle').UserConfig} */
export default {
  stories: ["src/**/*.stories.tsx", "src/**/*.stories.mdx"],
  addons: {
    a11y: {
      enabled: true,
    },
    controls: {
      enabled: true,
    },
    actions: {
      enabled: true,
    },
  },
  theme: "auto",
  viteConfig: {
    resolve: {
      alias: {
        "@": "./src",
      },
      conditions: ["import", "module", "browser", "default"],
    },
    optimizeDeps: {
      exclude: ["msw", "msw/browser"],
    },
    ssr: {
      noExternal: ["msw"],
    },
  },
};

