import { defineConfig } from 'vitest/config'

// `GENESIS_SERVER` points the dev and preview servers at a running world-server.
const server = process.env.GENESIS_SERVER ?? 'http://127.0.0.1:8080'
const proxy = {
  '/api': { target: server, changeOrigin: true },
  '/ws': { target: server, ws: true, changeOrigin: true },
}

export default defineConfig({
  base: './',
  server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
  preview: { host: '127.0.0.1', port: 4173, strictPort: true, proxy },
  build: { target: 'es2022', sourcemap: false, assetsInlineLimit: 0 },
  worker: { format: 'es' },
  test: { include: ['test/**/*.test.ts'] },
})
