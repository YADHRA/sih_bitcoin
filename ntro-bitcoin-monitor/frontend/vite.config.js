import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev server proxies /api/* -> FastAPI backend on :8000 (Contract D endpoints),
// stripping the /api prefix. The frontend never talks to :8000 directly, so a
// production build can be served behind any reverse proxy that maps /api the
// same way.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: process.env.VITE_PROXY_TARGET || 'http://localhost:8000',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ''),
      },
    },
  },
});
