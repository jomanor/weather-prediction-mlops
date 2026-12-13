/// <reference types="vitest/config" />
import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Dev and preview both forward /api so the app keeps the relative base URL it
// uses in production. `vite preview` runs the production bundle, which is the
// only way to check a build without spending a Netlify deploy.
// The deployed commit, stamped into the footer. Netlify exports COMMIT_REF for
// the build; anything else (dev, preview) shows `dev`. It is the fastest way to
// tell a stale cached bundle from a deploy that never happened.
const BUILD = (process.env.COMMIT_REF ?? '').slice(0, 7) || 'dev'

const API_PROXY = {
  '/api': {
    target: process.env.VITE_API_PROXY ?? 'http://localhost:8000',
    changeOrigin: true,
  },
}

export default defineConfig({
  plugins: [react(), tailwindcss()],
  define: { __BUILD__: JSON.stringify(BUILD) },
  resolve: {
    alias: { '@': path.resolve(import.meta.dirname, 'src') },
  },
  server: { port: 5173, proxy: API_PROXY },
  preview: { port: 4319, proxy: API_PROXY },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        // Only chunks that the entry genuinely needs are listed here. Naming a
        // library that a lazy route uses (recharts was one) makes Vite emit a
        // ``modulepreload`` for it from ``index.html``, so every visitor paid
        // ~110 kB gzip for charts on the landing page. Rollup already shares a
        // dynamically-imported module between the routes that use it, so
        // ``recharts`` needs no entry here.
        //
        // ``maplibre`` is different: the map is ~350 kB gzip and changes far less
        // often than the app, so it gets its own stable vendor chunk (still
        // fetched only when a map route renders).
        manualChunks: {
          react: ['react', 'react-dom', 'react-router-dom'],
          data: ['@tanstack/react-query', 'zod'],
          maplibre: ['maplibre-gl'],
        },
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
  },
})
