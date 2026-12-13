// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import fs from 'fs';
import {createRequire} from 'module';
import path from 'path';
import {fileURLToPath} from 'url';
import {defineConfig} from 'vite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Vite requires the config to be the default export.
// tslint:disable-next-line:no-default-export
export default defineConfig(({command, mode}) => ({
  base: command === 'build' ? './' : '/',
  build: {
    emptyOutDir: true,
    sourcemap: false,
  },
  server: {
    port: 5173,
    allowedHosts: true,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
    fs: {
      allow: [__dirname, path.resolve(__dirname, '../..')],
    },
    proxy: {
      '/api/native-litert': {
        target: 'http://127.0.0.1:9381',
        changeOrigin: true,
      },
    },
  },
  optimizeDeps: {
    exclude: ['@litert-lm/core'],
  },
  preview: {
    allowedHosts: true,
    proxy: {
      '/api/native-litert': {
        target: 'http://127.0.0.1:9381',
        changeOrigin: true,
      },
    },
  },
  plugins: [
    {
      name: 'dev-hooks-entrypoint',
      transformIndexHtml: {
        order: 'pre',
        handler(html) {
          if (command !== 'serve') return html;
          return html.replace(
              'src="/src/index.ts"', 'src="/src/dev/dev_main.ts"');
        },
      },
    },
    {
      name: 'copy-assets-on-build',
      closeBundle() {
        const outDir = path.resolve(__dirname, 'dist');
        if (!fs.existsSync(outDir)) return;

        if (mode === 'selfcontained') {
          const require = createRequire(import.meta.url);
          const coreDir =
              path.dirname(require.resolve('@litert-lm/core/package.json'));
          const wasmSrcDir = path.resolve(coreDir, 'wasm');
          if (!fs.existsSync(wasmSrcDir)) {
            throw new Error(
                `Self-contained build needs the WASM runtime in ${wasmSrcDir}`);
          }
          fs.cpSync(wasmSrcDir, path.resolve(outDir, 'wasm'), {recursive: true});
        }

        // Symlink all model files from models/ to dist/models/ to save disk space during local builds
        const modelSrcDir = path.resolve(__dirname, 'models');
        const modelDstDir = path.resolve(outDir, 'models');
        if (fs.existsSync(modelSrcDir)) {
          if (!fs.existsSync(modelDstDir)) {
            fs.mkdirSync(modelDstDir, { recursive: true });
          }
          const files = fs.readdirSync(modelSrcDir);
          for (const file of files) {
            if (file.endsWith('.litertlm')) {
              const srcPath = path.resolve(modelSrcDir, file);
              const dstPath = path.resolve(modelDstDir, file);
              
              // Remove existing file or symlink if present to avoid EEXIST conflicts
              try {
                fs.unlinkSync(dstPath);
              } catch (e: unknown) {
                if ((e as {code?: string}).code !== 'ENOENT') throw e;
              }
              
              console.log(`[Vite] Creating symlink for model ${file} in dist/models/`);
              fs.symlinkSync(srcPath, dstPath, 'file');
            }
          }
          console.log('[Vite] Symlinked all .litertlm models to dist/models/');
        }
      }
    },
    {
      name: 'serve-static-assets-in-place',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          const url = req.url ? req.url.split('?')[0] : '';

          // Ensure any previously registered ServiceWorker on localhost:5173
          // unregisters itself cleanly during Vite HMR development.
          if (url === '/sw.js') {
            res.writeHead(200, {
              'Content-Type': 'application/javascript; charset=utf-8',
              'Cache-Control': 'no-store',
            });
            res.end(
                `self.addEventListener('install', () => self.skipWaiting());` +
                `self.addEventListener('activate', (e) => {` +
                `  e.waitUntil(caches.keys().then((ks) => Promise.all(` +
                `    ks.filter((k) => k.startsWith('litertlm-chat-shell-')).map((k) => caches.delete(k))` +
                `  )).then(() => self.registration.unregister()));` +
                `});`);
            return;
          }
          
          // Serve any .litertlm model file in-place from the workspace (root or subdirs)
          if (url.endsWith('.litertlm')) {
            const filePath = path.resolve(__dirname, decodeURIComponent(url.slice(1)));
            const relativeToRoot = path.relative(__dirname, filePath);
            if (!relativeToRoot.startsWith('..') &&
                !path.isAbsolute(relativeToRoot) &&
                fs.existsSync(filePath)) {
              const stat = fs.statSync(filePath);
              const baseHeaders: Record<string, string|number> = {
                'Content-Type': 'application/octet-stream',
                'Accept-Ranges': 'bytes',
                'Cross-Origin-Resource-Policy': 'cross-origin',
              };
              if (req.method === 'HEAD') {
                res.writeHead(200, {
                  ...baseHeaders,
                  'Content-Length': stat.size,
                });
                res.end();
                return;
              }
              const range = req.headers.range;
              if (range) {
                const match = /^bytes=(\d*)-(\d*)$/.exec(range);
                if (match) {
                  const start = match[1] ? Number(match[1]) : 0;
                  const end = match[2] ?
                      Math.min(Number(match[2]), stat.size - 1) :
                      stat.size - 1;
                  if (start >= 0 && start <= end && start < stat.size) {
                    res.writeHead(206, {
                      ...baseHeaders,
                      'Content-Range': `bytes ${start}-${end}/${stat.size}`,
                      'Content-Length': end - start + 1,
                    });
                    fs.createReadStream(filePath, {start, end}).pipe(res);
                    return;
                  }
                }
              }
              res.writeHead(200, {
                ...baseHeaders,
                'Content-Length': stat.size,
              });
              fs.createReadStream(filePath).pipe(res);
              return;
            }
            console.warn(`[Vite Middleware] Model file not found at ${filePath}`);
            res.writeHead(404, {'Content-Type': 'text/plain; charset=utf-8'});
            res.end(`Model file not found: ${url}`);
            return;
          }

          // Serve the WASM files from node_modules/@litert-lm/core/wasm/
          if (url.startsWith('/wasm/')) {
            const filename = decodeURIComponent(url.substring(6)); // remove '/wasm/'
            const require = createRequire(import.meta.url);
            const coreDir = path.dirname(require.resolve('@litert-lm/core/package.json'));
            const wasmDir = path.resolve(coreDir, 'wasm');
            const filePath = path.resolve(wasmDir, filename);
            const relativeToWasm = path.relative(wasmDir, filePath);
            if (!relativeToWasm.startsWith('..') &&
                !path.isAbsolute(relativeToWasm) &&
                fs.existsSync(filePath)) {
              const stat = fs.statSync(filePath);
              let contentType = 'application/octet-stream';
              if (filename.endsWith('.js')) {
                contentType = 'application/javascript';
              } else if (filename.endsWith('.wasm')) {
                contentType = 'application/wasm';
              }
              res.writeHead(200, {
                'Content-Type': contentType,
                'Content-Length': stat.size,
                'Cache-Control': 'no-store',
                'Cross-Origin-Resource-Policy': 'cross-origin',
              });
              if (req.method === 'HEAD') {
                res.end();
                return;
              }
              fs.createReadStream(filePath).pipe(res);
              return;
            }
            res.writeHead(404, {'Content-Type': 'text/plain; charset=utf-8'});
            res.end(`WASM asset not found: ${filename}`);
            return;
          }

          next();
        });
      }
    }
  ]
}));
