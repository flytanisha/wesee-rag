import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Single-file embed script: dist-widget/doc-chat.js (React bundled in, CSS inside a shadow root)
export default defineConfig({
  plugins: [react()],
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
  build: {
    outDir: "dist-widget",
    lib: { entry: "src/embed.tsx", name: "DocChat", formats: ["iife"], fileName: () => "doc-chat.js" },
  },
});
