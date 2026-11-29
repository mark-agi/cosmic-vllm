import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "./",
  server: {
    port: 5185,
    strictPort: true,
    proxy: {
      "/api": "http://127.0.0.1:1234",
      "/v1": "http://127.0.0.1:1234",
    },
  },
  build: {
    outDir: "dist/renderer",
    emptyOutDir: true,
    target: "esnext",
  },
});
