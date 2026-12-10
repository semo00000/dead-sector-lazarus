import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

export default defineConfig(({ mode }) => {
  const isSingle = process.env.SINGLEFILE === '1';
  return {
    base: './',
    plugins: isSingle ? [viteSingleFile()] : [],
    build: {
      target: 'es2022',
      sourcemap: !isSingle,
      chunkSizeWarningLimit: 1200,
    },
    server: {
      host: '127.0.0.1',
      port: 5173,
    },
    preview: {
      host: '127.0.0.1',
      port: 4173,
    },
  };
});
