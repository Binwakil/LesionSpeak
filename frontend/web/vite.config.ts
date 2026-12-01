import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` (port 5173) proxies API calls to `python frontend/server.py` on port 7861.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173, proxy: { "/api": "http://127.0.0.1:7861" } },
  build: { outDir: "dist", chunkSizeWarningLimit: 2500 },
});
