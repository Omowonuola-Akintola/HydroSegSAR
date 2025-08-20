// frontend/vite.config.js
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default ({ mode }) => {
  // load .env files and process env
  const env = loadEnv(mode, process.cwd(), '')
  // default to local if not provided
  const target = env.VITE_API_TARGET || 'http://localhost:8000'

  return defineConfig({
    plugins: [react()],
    server: {
      host: true,
      port: 5173,
      proxy: {
        '/api':   { target, changeOrigin: true },
        '/static':{ target, changeOrigin: true },
      },
    },
  })
}
