// vite.config.ts
import { defineConfig } from 'vite'
import { resolve } from 'node:path'

export default defineConfig({
  base: '/InterDEM-Mobile/',     //  required for GitHub Pages
  server: {
    host: true,                  // optional for LAN access
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  build: {
    target: 'es2020',            // optional; fine
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        manual: resolve(__dirname, 'manual.html'),
      },
      output: {
        manualChunks(id) {
          if (id.includes('/src/sim.ts') || id.includes('/src/grid.ts')) return 'sim';
          if (id.includes('/src/ui.ts')) return 'ui';
          if (id.includes('/src/renderer.ts') || id.includes('/src/shaders.ts')) return 'render';
          if (id.includes('/src/parallel-sim.ts')) return 'parallel';
        },
      },
    },
  }
})
