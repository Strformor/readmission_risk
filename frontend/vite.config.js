import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API base is configurable (VITE_API_BASE) so the same build works against
// a local uvicorn (default) or the docker-compose `api` service. In dev we also
// proxy /api -> the backend to avoid any CORS friction.
const API_TARGET = process.env.VITE_API_TARGET || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: API_TARGET, changeOrigin: true,
                rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
});
