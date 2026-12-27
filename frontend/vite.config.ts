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
    // `maplibre-gl` is an isolated, lazy-loaded WebGL map engine (~1.05 MB raw);
    // the real entry payload budget (<= 320 kB on `index-*.js`) is enforced in CI.
    chunkSizeWarningLimit: 1100,
    rollupOptions: {
      output: {
        // Only chunks that the entry genuinely needs are listed here. Naming a
        // library that a lazy route uses (recharts was one) makes Vite emit a
        // ``modulepreload`` for it from ``index.html``, so every visitor paid
        // ~110 kB gzip for charts on the landing page. Rollup already shares a
        // dynamically-imported module between the routes that use it, so
        // ``recharts`` needs no entry here.
        //
        // Use a path-matching function so deep subpath imports like
        // ``react-dom/client`` and ``scheduler`` land in the stable ``react``
        // vendor chunk (not ``index.js`` or ``data.js``), while keeping any
        // server-only subpath out of the initial entry preload.
        //
        // ``maplibre`` is different: the map is ~285 kB gzip and changes far less
        // often than the app, so it gets its own stable vendor chunk (still
        // fetched only when a map route renders).
        manualChunks(id) {
          const normalized = id.replace(/\\/g, '/')
          if (!normalized.includes('/node_modules/')) return undefined
          if (normalized.includes('/node_modules/maplibre-gl/')) return 'maplibre'
          if (
            /\/node_modules\/(react|scheduler|react-router|react-router-dom)\//.test(normalized) ||
            (normalized.includes('/node_modules/react-dom/') && !normalized.includes('server'))
          ) {
            return 'react'
          }
          if (/\/node_modules\/(@tanstack\/|zod)\//.test(normalized)) return 'data'
          return undefined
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
