/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The development server proxies to a gmx-control running on this machine, so that the
// front end is developed against the real API and never against a second implementation.
const control = process.env.GMX_CONTROL ?? "http://127.0.0.1:8790";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    sourcemap: true,
    chunkSizeWarningLimit: 4096,
    rollupOptions: {
      output: {
        manualChunks: (id) => {
          if (id.includes("node_modules/molstar")) return "viewer";
          if (id.includes("node_modules/@nivo") || id.includes("node_modules/d3")) return "charts";
          return undefined;
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/v1": { target: control, changeOrigin: false },
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./test/setup.ts"],
    include: ["src/**/*.test.ts", "src/**/*.test.tsx", "test/**/*.test.ts", "test/**/*.test.tsx"],
  },
});
