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
import https from 'https';
import path from 'path';
import {fileURLToPath} from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

if (process.env.SKIP_WASM_DOWNLOAD) {
  console.log('[Prebuild] SKIP_WASM_DOWNLOAD is set, skipping download.');
  process.exit(0);
}

const packageJsonPath = path.resolve(__dirname, '../package.json');
if (!fs.existsSync(packageJsonPath)) {
  console.error('[Prebuild] Could not find package.json');
  process.exit(1);
}

const packageJson = JSON.parse(fs.readFileSync(packageJsonPath, 'utf8'));
const rawVersion = packageJson.version;

// Unstamped local development checkouts carry placeholder version 0.12.1; fetch
// the verified 0.21.0-nightly.20261209 WASM runtime so Gemma 4, MedGemma 2, and
// EmbeddingEngine work out of the box after `npm install && npm run build`.
const DEFAULT_DEV_WASM_VERSION = '0.21.0-nightly.20261209';
const version = process.env.LITERTLM_WASM_VERSION ||
    (rawVersion === '0.12.1' ? DEFAULT_DEV_WASM_VERSION : rawVersion);
const cdnBaseUrl =
    `https://cdn.jsdelivr.net/npm/@litert-lm/core@${version}/wasm`;

const files = [
  'litertlm_wasm_internal.js',
  'litertlm_wasm_internal.wasm',
  'litertlm_wasm_compat_internal.js',
  'litertlm_wasm_compat_internal.wasm',
  'litertlm_wasm_asyncify_internal.js',
  'litertlm_wasm_asyncify_internal.wasm',
  'litertlm_wasm_compat_asyncify_internal.js',
  'litertlm_wasm_compat_asyncify_internal.wasm',
];

const destDir = path.resolve(__dirname, '../wasm');
const versionStampPath = path.resolve(destDir, '.wasm-version');

// The model cache's Wasm module is imported by the TypeScript sources, so it
// goes next to its type declarations rather than in wasm/.
const modelCacheWasmFile = 'model_cache_wasm.js';
const modelCacheWasmUrl = `https://cdn.jsdelivr.net/npm/@litert-lm/core@` +
    `${version}/dist/model_cache/cpp/${modelCacheWasmFile}`;
const modelCacheWasmDestDir =
    path.resolve(__dirname, '../src/model_cache/cpp');

fs.mkdirSync(destDir, {recursive: true});
fs.mkdirSync(modelCacheWasmDestDir, {recursive: true});

const MIN_JS_BYTES = 50 * 1024;
const MIN_WASM_BYTES = 5 * 1024 * 1024;
const REDIRECT_CODES = new Set([301, 302, 303, 307, 308]);

function hasValidCachedWasm() {
  if (process.env.FORCE_WASM_DOWNLOAD) return false;
  if (!fs.existsSync(versionStampPath)) return false;
  const stamped = fs.readFileSync(versionStampPath, 'utf8').trim();
  if (stamped !== version) return false;

  for (const file of files) {
    const filePath = path.resolve(destDir, file);
    if (!fs.existsSync(filePath)) return false;
    const minBytes = file.endsWith('.wasm') ? MIN_WASM_BYTES : MIN_JS_BYTES;
    if (fs.statSync(filePath).size < minBytes) return false;
  }
  return true;
}

function headStatus(url, redirectCount = 0) {
  return new Promise((resolve, reject) => {
    if (redirectCount > 5) {
      reject(new Error(`Too many redirects checking ${url}`));
      return;
    }
    const req = https.request(url, {method: 'HEAD'}, (res) => {
      res.resume();
      if (REDIRECT_CODES.has(res.statusCode) && res.headers.location) {
        const nextUrl = new URL(res.headers.location, url).href;
        resolve(headStatus(nextUrl, redirectCount + 1));
        return;
      }
      resolve(res.statusCode ?? 0);
    });
    req.on('error', reject);
    req.end();
  });
}

function downloadFile(
    url, destPath, filename, {optional = false} = {}, redirectCount = 0) {
  return new Promise((resolve, reject) => {
    if (redirectCount > 5) {
      reject(new Error(`Too many redirects for ${filename}`));
      return;
    }

    https
        .get(url, (response) => {
          if (REDIRECT_CODES.has(response.statusCode) &&
              response.headers.location) {
            response.resume();
            const nextUrl = new URL(response.headers.location, url).href;
            resolve(downloadFile(
                nextUrl, destPath, filename, {optional}, redirectCount + 1));
            return;
          }

          if (response.statusCode !== 200) {
            response.resume();
            if (optional && response.statusCode === 404) {
              resolve(false);
              return;
            }
            reject(new Error(
                `Failed to download ${filename}: HTTP ${response.statusCode}`));
            return;
          }

          const tmpPath = `${destPath}.tmp.${process.pid}`;
          const fileStream = fs.createWriteStream(tmpPath);
          let settled = false;

          const cleanupTmp = () => {
            try {
              if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
            } catch {}
          };

          response.on('error', (err) => {
            if (settled) return;
            settled = true;
            fileStream.destroy();
            cleanupTmp();
            reject(err);
          });

          fileStream.on('error', (err) => {
            if (settled) return;
            settled = true;
            cleanupTmp();
            reject(err);
          });

          fileStream.on('finish', () => {
            fileStream.close(() => {
              if (settled) return;
              settled = true;
              try {
                const expectedMin =
                    filename.endsWith('.wasm') ? MIN_WASM_BYTES : 128;
                const actualSize = fs.statSync(tmpPath).size;
                if (actualSize < expectedMin) {
                  cleanupTmp();
                  reject(new Error(
                      `Downloaded ${filename} appears truncated (${actualSize} bytes)`));
                  return;
                }
                fs.renameSync(tmpPath, destPath);
                console.log(`[Prebuild] Downloaded ${filename} (${
                    (actualSize / (1024 * 1024)).toFixed(2)} MiB)`);
                resolve(true);
              } catch (err) {
                cleanupTmp();
                reject(err);
              }
            });
          });

          response.pipe(fileStream);
        })
        .on('error', (err) => {
          reject(err);
        });
  });
}

async function main() {
  if (hasValidCachedWasm()) {
    console.log(
        `[Prebuild] WASM runtime (${version}) already cached in wasm/, skipping download.`);
    return;
  }

  const checkUrl = `${cdnBaseUrl}/${files[0]}`;
  let status = 0;
  try {
    status = await headStatus(checkUrl);
  } catch (err) {
    if (files.every((f) => fs.existsSync(path.resolve(destDir, f)))) {
      console.warn(
          `[Prebuild] Network unavailable (${err.message}); using existing files in wasm/.`);
      return;
    }
    throw err;
  }

  if (status === 404) {
    console.log(
        `[Prebuild] Version ${version} not available on CDN yet, skipping download.`);
    return;
  }

  console.log(`[Prebuild] Fetching LiteRT-LM WASM runtime (${version})...`);
  await Promise.all(files.map((file) => {
    const url = `${cdnBaseUrl}/${file}`;
    const destPath = path.resolve(destDir, file);
    return downloadFile(url, destPath, file);
  }));

  await downloadFile(
      modelCacheWasmUrl,
      path.resolve(modelCacheWasmDestDir, modelCacheWasmFile),
      modelCacheWasmFile,
      {optional: true});

  fs.writeFileSync(versionStampPath, `${version}\n`, 'utf8');
}

main().catch((err) => {
  console.error('[Prebuild] Error downloading WASM assets:', err);
  process.exit(1);
});
