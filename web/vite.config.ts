import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Demo host page: npm run dev -> http://localhost:5173
export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
});
