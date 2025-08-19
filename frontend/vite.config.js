import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,        // important
    port: 5173,        // optional, but explicit
    proxy: { 
  '/api': 'http://localhost:8000',
  '/static': 'http://localhost:8000' }
}
})

