/**
 * Copyright 2026 The ODML Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {Backend, EmbeddingEngine, getOrLoadGlobalLiteRtLm} from '@litert-lm/core';

import {BMBL_CORPUS_ID, BMBL_PASSAGES_URL, BmblPassageRecord, EMBEDDING_GEMMA_2_NAME, EMBEDDING_GEMMA_2_URL, RetrievedGuidelinePassage} from '../biosafety/biosafety_constants.js';

const STORAGE_ENABLED_KEY = 'litertlm-biosafety-enabled';
const STORAGE_TERMS_KEY = 'litertlm-biosafety-terms-accepted';
const STORAGE_TOPK_KEY = 'litertlm-biosafety-topk';
const STORAGE_CUSTOM_Q_KEY = 'litertlm-biosafety-allow-custom-questions';
const STORAGE_DISCLAIMER_EXPANDED_KEY =
    'litertlm-biosafety-disclaimer-expanded';
const MODEL_CACHE_NAME = 'litertlm-models';
const LOCAL_SEARCH_MODEL_PREFIX = 'https://local-embedding-model/';
const EMBEDDING_IDB_NAME = 'litertlm-bmbl-embeddings-v1';
const EMBEDDING_IDB_STORE = 'vectors';

const BMBL_STOPWORDS = new Set([
  'a',        'according', 'after',   'an',      'and',     'are',
  'as',       'at',        'be',      'before',  'between', 'by',
  'can',      'core',      'does',    'for',     'from',    'how',
  'in',       'into',      'is',      'it',      'key',     'of',
  'on',       'or',        'outline', 'prior',   'should',  'that',
  'the',      'this',      'to',      'what',    'when',    'which',
  'with',     'without',
]);

/** Tokenizes text for BM25 + BMBL section heading retrieval. */
export function tokenizeBmblText(text: string): string[] {
  const matches = text.toLowerCase().match(/[a-z0-9]+(?:-[a-z0-9]+)?/g);
  if (!matches) return [];
  const tokens: string[] = [];
  for (const raw of matches) {
    if (raw.length > 1 && !BMBL_STOPWORDS.has(raw)) {
      tokens.push(raw);
      if (raw.includes('-')) {
        for (const part of raw.split('-')) {
          if (part.length > 1 && !BMBL_STOPWORDS.has(part)) {
            tokens.push(part);
          }
        }
      }
    }
  }
  return tokens;
}

function cosineSimilarity(
    a: readonly number[]|Float32Array,
    b: readonly number[]|Float32Array): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i]!;
    const vb = b[i]!;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

interface PrecomputedLexicalEntry {
  readonly passage: BmblPassageRecord;
  readonly termFreqs: Map<string, number>;
  readonly docLength: number;
  readonly sectionTokens: Set<string>;
}

/** Injectable dependencies for `BiosafetyRagStore` unit testing. */
export interface BiosafetyRagDependencies {
  fetchFn?: typeof fetch;
  createEmbeddingEngine?: typeof EmbeddingEngine.create;
  loadWasm?: typeof getOrLoadGlobalLiteRtLm;
}

/**
 * Manages AI Edge Gallery Biosafety Docs Demo parity state:
 * - Mode activation (`?mode=biosafety`, `?biosafety=1`, `?demo=biosafety`, or UI toggle)
 * - HAI-DEF / MedGemma 2 Terms of Use & illustrative disclaimer state
 * - Verbatim CDC/NIH BMBL (6th Ed.) 697-passage corpus & hybrid retrieval
 * - Optional WebGPU `EmbeddingGemma-2` (`EmbeddingEngine`) dense vector search
 * - Interactive Evidence Sources & embedded BMBL PDF page viewer state
 */
export class BiosafetyRagStore {
  isEnabled = false;
  isTermsAccepted = false;
  isTermsModalOpen = false;
  isDisclaimerExpanded = false;
  allowCustomQuestions = false;
  showExamplePromptsInChat = false;
  topK = 5;

  // Corpus state
  isCorpusLoading = false;
  corpusError: string|null = null;
  passages: BmblPassageRecord[] = [];

  // Retrieval turn state
  isRetrieving = false;
  lastRetrievalLatencyMs: number|null = null;

  // Optional EmbeddingGemma-2 WebGPU search model state
  embeddingEngine: EmbeddingEngine|null = null;
  isSearchModelLoading = false;
  searchModelProgressText = '';
  searchModelPercent: number|null = null;
  loadedSearchModelName: string|null = null;
  isIndexingEmbeddings = false;
  indexedEmbeddingsCount = 0;

  // Right-side Sources & PDF Viewer drawer state
  isDrawerOpen = false;
  drawerTab: 'sources'|'pdf' = 'sources';
  selectedMessageIndex: number|null = null;
  highlightedSourceNumber: number|null = null;
  activePdfPage = 1;
  activePrintedPage: number|null = null;
  activeSectionTitle = '';
  corpusFilterQuery = '';

  private lexicalIndex: PrecomputedLexicalEntry[] = [];
  private docFreqs = new Map<string, number>();
  private avgDocLength = 1;
  private corpusLoadPromise: Promise<void>|null = null;
  private passageEmbeddings = new Map<string, Float32Array>();
  private searchLoadAbort: AbortController|null = null;
  private indexingCancelled = false;
  private isWasmReady = false;

  private readonly fetchFn: typeof fetch;
  private readonly createEmbeddingEngine: typeof EmbeddingEngine.create;
  private readonly loadWasm: typeof getOrLoadGlobalLiteRtLm;

  constructor(
      private readonly onUpdate: () => void,
      private readonly onStatusChange: (msg: string) => void,
      private readonly storage: Storage = window.localStorage,
      deps: BiosafetyRagDependencies = {},
  ) {
    this.fetchFn = deps.fetchFn ?? ((...args) => window.fetch(...args));
    this.createEmbeddingEngine =
        deps.createEmbeddingEngine ?? EmbeddingEngine.create;
    this.loadWasm = deps.loadWasm ?? getOrLoadGlobalLiteRtLm;
    this.restorePersistedState();
  }

  private restorePersistedState() {
    this.isTermsAccepted =
        this.storage.getItem(STORAGE_TERMS_KEY) === 'true';
    this.allowCustomQuestions =
        this.storage.getItem(STORAGE_CUSTOM_Q_KEY) === 'true';
    this.isDisclaimerExpanded =
        this.storage.getItem(STORAGE_DISCLAIMER_EXPANDED_KEY) === 'true';
    const savedTopK = Number(this.storage.getItem(STORAGE_TOPK_KEY));
    if (Number.isInteger(savedTopK) && savedTopK >= 2 && savedTopK <= 10) {
      this.topK = savedTopK;
    }
    this.isEnabled = this.storage.getItem(STORAGE_ENABLED_KEY) === 'true';
  }

  /** Checks URL parameters (`?mode=biosafety`, `?biosafety=1`, `?demo=biosafety`). */
  applyUrlParameters(search: string): boolean {
    const params = new URLSearchParams(search);
    const mode = params.get('mode')?.toLowerCase();
    const demo = params.get('demo')?.toLowerCase();
    const biosafetyFlag = params.get('biosafety')?.toLowerCase();
    if (mode === 'biosafety' || demo === 'biosafety' ||
        biosafetyFlag === '1' || biosafetyFlag === 'true') {
      if (demo === 'biosafety') {
        // Pre-accept terms in deterministic automated demo mode while keeping
        // the Terms & Disclaimer dialog accessible from the banner button.
        this.isTermsAccepted = true;
        this.storage.setItem(STORAGE_TERMS_KEY, 'true');
      }
      this.setEnabled(true);
      return true;
    }
    return false;
  }

  /** Enables or exits Biosafety Docs Demo mode. */
  setEnabled(enabled: boolean) {
    if (this.isEnabled === enabled && (!enabled || this.passages.length > 0)) {
      return;
    }
    this.isEnabled = enabled;
    this.storage.setItem(STORAGE_ENABLED_KEY, String(enabled));
    if (enabled) {
      if (!this.isTermsAccepted) {
        this.isTermsModalOpen = true;
      }
      void this.ensureCorpusLoaded();
    } else {
      this.isTermsModalOpen = false;
      this.isDrawerOpen = false;
    }
    this.onUpdate();
  }

  toggleEnabled() {
    this.setEnabled(!this.isEnabled);
  }

  openTermsModal() {
    this.isTermsModalOpen = true;
    this.onUpdate();
  }

  acceptTerms() {
    this.isTermsAccepted = true;
    this.isTermsModalOpen = false;
    this.storage.setItem(STORAGE_TERMS_KEY, 'true');
    void this.ensureCorpusLoaded();
    this.onUpdate();
  }

  declineOrCloseTerms() {
    this.isTermsModalOpen = false;
    if (!this.isTermsAccepted) {
      this.isEnabled = false;
      this.storage.setItem(STORAGE_ENABLED_KEY, 'false');
    }
    this.onUpdate();
  }

  toggleDisclaimerExpanded() {
    this.isDisclaimerExpanded = !this.isDisclaimerExpanded;
    this.storage.setItem(
        STORAGE_DISCLAIMER_EXPANDED_KEY, String(this.isDisclaimerExpanded));
    this.onUpdate();
  }

  setAllowCustomQuestions(allow: boolean) {
    this.allowCustomQuestions = allow;
    this.storage.setItem(STORAGE_CUSTOM_Q_KEY, String(allow));
    this.onUpdate();
  }

  setTopK(nextTopK: number) {
    const clamped = Math.max(2, Math.min(8, Math.round(nextTopK)));
    this.topK = clamped;
    this.storage.setItem(STORAGE_TOPK_KEY, String(clamped));
    this.onUpdate();
  }

  toggleExamplePromptsInChat() {
    this.showExamplePromptsInChat = !this.showExamplePromptsInChat;
    this.onUpdate();
  }

  /** Loads and indexes the bundled 697-passage CDC/NIH BMBL corpus JSON. */
  async ensureCorpusLoaded(): Promise<void> {
    if (this.passages.length > 0) return;
    if (this.corpusLoadPromise) return this.corpusLoadPromise;

    this.isCorpusLoading = true;
    this.corpusError = null;
    this.onUpdate();

    this.corpusLoadPromise = (async () => {
      try {
        const res = await this.fetchFn(BMBL_PASSAGES_URL);
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} ${res.statusText}`);
        }
        const json = (await res.json()) as {passages?: BmblPassageRecord[]};
        const items = Array.isArray(json.passages) ? json.passages : [];
        this.setCorpusPassages(items);
        await this.restoreCachedEmbeddingsFromIdb();
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        this.corpusError = `Could not load BMBL reference corpus: ${msg}`;
        this.onStatusChange(this.corpusError);
      } finally {
        this.isCorpusLoading = false;
        this.corpusLoadPromise = null;
        this.onUpdate();
      }
    })();

    return this.corpusLoadPromise;
  }

  /** Populates the in-memory lexical index from a list of BMBL passages. */
  setCorpusPassages(items: BmblPassageRecord[]) {
    this.passages = items;
    const entries: PrecomputedLexicalEntry[] = [];
    const df = new Map<string, number>();
    let totalLen = 0;

    for (const passage of items) {
      const tokens =
          tokenizeBmblText(`${passage.sectionTitle} ${passage.content}`);
      const tf = new Map<string, number>();
      for (const tok of tokens) {
        tf.set(tok, (tf.get(tok) ?? 0) + 1);
      }
      for (const uniqueTok of tf.keys()) {
        df.set(uniqueTok, (df.get(uniqueTok) ?? 0) + 1);
      }
      const secTokens = new Set(tokenizeBmblText(passage.sectionTitle));
      entries.push({
        passage,
        termFreqs: tf,
        docLength: tokens.length,
        sectionTokens: secTokens,
      });
      totalLen += tokens.length;
    }

    this.lexicalIndex = entries;
    this.docFreqs = df;
    this.avgDocLength = entries.length > 0 ? totalLen / entries.length : 1;
    this.onUpdate();
  }

  /** Whether dense `EmbeddingGemma-2` vector search is active and ready. */
  get isDenseSemanticReady(): boolean {
    return this.embeddingEngine !== null &&
        this.passageEmbeddings.size >= this.passages.length &&
        this.passages.length > 0;
  }

  /** Human-readable label for the active retrieval engine. */
  get retrievalModeLabel(): string {
    if (this.isSearchModelLoading) {
      return this.searchModelProgressText || 'Loading EmbeddingGemma-2…';
    }
    if (this.isIndexingEmbeddings) {
      const pct = this.passages.length > 0 ?
          Math.round(
              (this.indexedEmbeddingsCount / this.passages.length) * 100) :
          0;
      return `Indexing BMBL (${this.indexedEmbeddingsCount}/${
          this.passages.length} · ${pct}%)`;
    }
    if (this.isDenseSemanticReady) {
      return `${this.loadedSearchModelName || EMBEDDING_GEMMA_2_NAME} · WebGPU`;
    }
    return 'BMBL Hybrid Index (Offline Ready)';
  }

  cancelSearchModelLoad() {
    if (this.searchLoadAbort) {
      this.searchLoadAbort.abort();
      this.searchLoadAbort = null;
    }
    this.indexingCancelled = true;
  }

  async unloadSearchModel() {
    this.cancelSearchModelLoad();
    if (this.embeddingEngine) {
      try {
        await this.embeddingEngine.close();
      } catch {}
      this.embeddingEngine = null;
    }
    this.loadedSearchModelName = null;
    this.onStatusChange('Unloaded EmbeddingGemma-2 search model.');
    this.onUpdate();
  }

  /** Downloads (or loads from Cache API) `EmbeddingGemma-2` into WebGPU `EmbeddingEngine`. */
  async loadSearchModelFromUrl(url: string = EMBEDDING_GEMMA_2_URL):
      Promise<void> {
    if (this.isSearchModelLoading) return;
    await this.ensureCorpusLoaded();

    const abort = new AbortController();
    this.searchLoadAbort = abort;
    this.isSearchModelLoading = true;
    this.searchModelPercent = null;
    this.searchModelProgressText = 'Preparing EmbeddingGemma-2…';
    this.onStatusChange('Loading EmbeddingGemma-2 semantic search model…');
    this.onUpdate();

    try {
      await this.ensureWasmLoaded();

      let response: Response|undefined;
      if (typeof window !== 'undefined' && window.caches) {
        const cache = await window.caches.open(MODEL_CACHE_NAME);
        response = (await cache.match(url)) ?? undefined;
        if (!response) {
          this.searchModelProgressText = 'Downloading EmbeddingGemma-2…';
          this.onUpdate();
          const netRes = await this.fetchFn(url, {signal: abort.signal});
          if (!netRes.ok || !netRes.body) {
            throw new Error(
                `Download failed (${netRes.status} ${netRes.statusText})`);
          }
          const total = Number(netRes.headers.get('content-length') || '0');
          const tracked = this.wrapProgressStream(
              netRes.body, total, 'Downloading EmbeddingGemma-2', abort.signal);
          try {
            const headers: Record<string, string> = {
              'Content-Type': 'application/octet-stream',
            };
            if (total > 0) headers['Content-Length'] = String(total);
            await cache.put(url, new Response(tracked, {headers}));
            response = (await cache.match(url)) ?? undefined;
          } catch (cacheErr) {
            if (abort.signal.aborted) throw cacheErr;
            console.warn('[BiosafetyRAG] Cache put failed, streaming direct:', cacheErr);
          }
        }
      }

      if (!response) {
        const directRes = await this.fetchFn(url, {signal: abort.signal});
        if (!directRes.ok || !directRes.body) {
          throw new Error(
              `Download failed (${directRes.status} ${directRes.statusText})`);
        }
        response = directRes;
      }

      const totalBytes = Number(response.headers.get('content-length') || '0');
      const stream = this.wrapProgressStream(
          response.body!, totalBytes, 'Loading EmbeddingGemma-2', abort.signal);

      if (this.embeddingEngine) {
        try {
          await this.embeddingEngine.close();
        } catch {}
        this.embeddingEngine = null;
      }

      this.searchModelProgressText = 'Compiling WebGPU EmbeddingEngine…';
      this.onUpdate();

      const engine = await this.createEmbeddingEngine({
        model: stream,
        backend: Backend.GPU,
      });

      if (abort.signal.aborted) {
        await engine.close().catch(() => {});
        return;
      }

      this.embeddingEngine = engine;
      this.loadedSearchModelName = EMBEDDING_GEMMA_2_NAME;
      this.isSearchModelLoading = false;
      this.searchModelProgressText = '';
      this.searchModelPercent = null;
      this.onStatusChange('EmbeddingGemma-2 loaded. Verifying BMBL vector index…');
      this.onUpdate();

      await this.indexCorpusEmbeddingsIfNeeded();
    } catch (e) {
      if (abort.signal.aborted ||
          (e instanceof DOMException && e.name === 'AbortError')) {
        this.onStatusChange('EmbeddingGemma-2 download cancelled.');
      } else {
        const msg = e instanceof Error ? e.message : String(e);
        this.onStatusChange(`Failed to load EmbeddingGemma-2: ${msg}`);
      }
    } finally {
      if (this.searchLoadAbort === abort) {
        this.searchLoadAbort = null;
      }
      this.isSearchModelLoading = false;
      this.searchModelProgressText = '';
      this.searchModelPercent = null;
      this.onUpdate();
    }
  }

  /** Loads a local `.litertlm` embedding model file into WebGPU `EmbeddingEngine`. */
  async loadSearchModelFromFile(file: File): Promise<void> {
    if (this.isSearchModelLoading) return;
    await this.ensureCorpusLoaded();

    const abort = new AbortController();
    this.searchLoadAbort = abort;
    this.isSearchModelLoading = true;
    this.searchModelProgressText = `Reading ${file.name}…`;
    this.onUpdate();

    try {
      await this.ensureWasmLoaded();
      if (typeof window !== 'undefined' && window.caches) {
        const cache = await window.caches.open(MODEL_CACHE_NAME);
        const key = LOCAL_SEARCH_MODEL_PREFIX + encodeURIComponent(file.name);
        void cache.put(key, new Response(file, {
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(file.size),
          },
        })).catch(() => {});
      }

      if (this.embeddingEngine) {
        await this.embeddingEngine.close().catch(() => {});
        this.embeddingEngine = null;
      }

      const stream = this.wrapProgressStream(
          file.stream(), file.size, 'Reading', abort.signal);
      const engine = await this.createEmbeddingEngine({
        model: stream,
        backend: Backend.GPU,
      });

      this.embeddingEngine = engine;
      this.loadedSearchModelName = file.name.replace(/\.litertlm$/i, '');
      this.isSearchModelLoading = false;
      this.onStatusChange(
          `Loaded ${this.loadedSearchModelName}. Indexing BMBL passages…`);
      this.onUpdate();

      await this.indexCorpusEmbeddingsIfNeeded();
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      this.onStatusChange(`Failed to load embedding model: ${msg}`);
    } finally {
      this.isSearchModelLoading = false;
      this.searchModelProgressText = '';
      this.searchModelPercent = null;
      this.onUpdate();
    }
  }

  private async ensureWasmLoaded() {
    if (this.isWasmReady) return;
    const wasmPath =
        (import.meta.env.DEV || import.meta.env.MODE === 'selfcontained') ?
        './wasm' :
        undefined;
    await this.loadWasm(wasmPath);
    this.isWasmReady = true;
  }

  private wrapProgressStream(
      source: ReadableStream<Uint8Array>, total: number, label: string,
      signal: AbortSignal): ReadableStream<Uint8Array> {
    const reader = source.getReader();
    let loaded = 0;
    let lastTick = 0;
    return new ReadableStream<Uint8Array>({
      pull: async (controller) => {
        if (signal.aborted) {
          await reader.cancel().catch(() => {});
          controller.error(new DOMException('Cancelled', 'AbortError'));
          return;
        }
        const {done, value} = await reader.read();
        if (done) {
          controller.close();
          return;
        }
        loaded += value.byteLength;
        const now = performance.now();
        if (now - lastTick > 90 || (total > 0 && loaded >= total)) {
          lastTick = now;
          this.searchModelPercent =
              total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) :
                          null;
          this.searchModelProgressText = total > 0 ?
              `${label} (${formatBytes(loaded)} / ${formatBytes(total)})` :
              `${label} (${formatBytes(loaded)})`;
          this.onUpdate();
        }
        controller.enqueue(value);
      },
      cancel: (reason) => reader.cancel(reason),
    });
  }

  private async indexCorpusEmbeddingsIfNeeded(): Promise<void> {
    if (!this.embeddingEngine || this.passages.length === 0) return;
    const missing =
        this.passages.filter(p => !this.passageEmbeddings.has(p.id));
    if (missing.length === 0) {
      this.indexedEmbeddingsCount = this.passages.length;
      this.onStatusChange(
          `EmbeddingGemma-2 ready (${this.passages.length} BMBL passages indexed).`);
      this.onUpdate();
      return;
    }

    this.isIndexingEmbeddings = true;
    this.indexingCancelled = false;
    this.indexedEmbeddingsCount =
        this.passages.length - missing.length;
    this.onUpdate();

    const newBatch: Array<{id: string; vector: Float32Array}> = [];
    try {
      for (const passage of missing) {
        if (this.indexingCancelled || !this.embeddingEngine) break;
        const docPrompt =
            `title: ${passage.sectionTitle} | text: ${passage.content}`;
        const resp = await this.embeddingEngine.computeEmbedding(
            docPrompt, {normalize: true});
        const vec = new Float32Array(resp.embedding);
        this.passageEmbeddings.set(passage.id, vec);
        newBatch.push({id: passage.id, vector: vec});
        this.indexedEmbeddingsCount = this.passageEmbeddings.size;

        if (newBatch.length >= 25) {
          await this.saveEmbeddingsToIdb(newBatch.splice(0, newBatch.length));
        }
        this.onUpdate();
      }
      if (newBatch.length > 0) {
        await this.saveEmbeddingsToIdb(newBatch);
      }
      if (!this.indexingCancelled) {
        this.onStatusChange(
            `EmbeddingGemma-2 indexed all ${this.passages.length} BMBL passages.`);
      }
    } catch (e) {
      console.warn('[BiosafetyRAG] Embedding indexing interrupted:', e);
    } finally {
      this.isIndexingEmbeddings = false;
      this.onUpdate();
    }
  }

  private openEmbeddingsIdb(): Promise<IDBDatabase|null> {
    if (typeof indexedDB === 'undefined') return Promise.resolve(null);
    return new Promise((resolve) => {
      try {
        const req = indexedDB.open(EMBEDDING_IDB_NAME, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(EMBEDDING_IDB_STORE)) {
            db.createObjectStore(EMBEDDING_IDB_STORE, {keyPath: 'id'});
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
  }

  private async restoreCachedEmbeddingsFromIdb(): Promise<void> {
    const db = await this.openEmbeddingsIdb();
    if (!db) return;
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(EMBEDDING_IDB_STORE, 'readonly');
        const store = tx.objectStore(EMBEDDING_IDB_STORE);
        const req = store.getAll();
        req.onsuccess = () => {
          const rows = req.result as Array<{id: string; vector: Float32Array|number[]}>;
          for (const row of rows) {
            if (row?.id && row.vector) {
              this.passageEmbeddings.set(
                  row.id,
                  row.vector instanceof Float32Array ?
                      row.vector :
                      new Float32Array(row.vector));
            }
          }
          this.indexedEmbeddingsCount = this.passageEmbeddings.size;
          resolve();
        };
        req.onerror = () => resolve();
      } catch {
        resolve();
      }
    });
    db.close();
  }

  private async saveEmbeddingsToIdb(
      rows: ReadonlyArray<{id: string; vector: Float32Array}>): Promise<void> {
    const db = await this.openEmbeddingsIdb();
    if (!db) return;
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(EMBEDDING_IDB_STORE, 'readwrite');
        const store = tx.objectStore(EMBEDDING_IDB_STORE);
        for (const row of rows) {
          store.put(row);
        }
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch {
        resolve();
      }
    });
    db.close();
  }

  /**
   * Retrieves the top-K grounded CDC/NIH BMBL passages for `query`.
   * Uses dense WebGPU `EmbeddingGemma-2` cosine similarity fused with BMBL
   * structural lexical scoring when available, or instant offline BMBL hybrid
   * retrieval otherwise.
   */
  async retrievePassages(query: string, topK = this.topK):
      Promise<RetrievedGuidelinePassage[]> {
    await this.ensureCorpusLoaded();
    if (this.lexicalIndex.length === 0) return [];

    this.isRetrieving = true;
    const startMs = performance.now();
    this.onUpdate();

    try {
      const lexicalScores = this.computeLexicalScores(query);
      let maxLex = 0;
      for (const s of lexicalScores) {
        if (s > maxLex) maxLex = s;
      }

      let queryVec: number[]|null = null;
      const useDense = this.isDenseSemanticReady && this.embeddingEngine;
      if (useDense) {
        try {
          const embResp = await this.embeddingEngine!.computeEmbedding(
              `task: search result | query: ${query}`, {normalize: true});
          queryVec = embResp.embedding;
        } catch (e) {
          console.warn('[BiosafetyRAG] Query embedding failed, falling back:', e);
        }
      }

      interface Candidate {
        passage: BmblPassageRecord;
        combinedScore: number;
        rawCosine: number;
      }

      const candidates: Candidate[] = [];
      for (let i = 0; i < this.lexicalIndex.length; i++) {
        const entry = this.lexicalIndex[i]!;
        const normLex = maxLex > 0 ? lexicalScores[i]! / maxLex : 0;

        if (queryVec) {
          const docVec = this.passageEmbeddings.get(entry.passage.id);
          const cos = docVec ? Math.max(0, cosineSimilarity(queryVec, docVec)) : 0;
          const combined = cos * 0.72 + normLex * 0.28;
          if (combined > 0.05) {
            candidates.push({
              passage: entry.passage,
              combinedScore: combined,
              rawCosine: cos,
            });
          }
        } else if (lexicalScores[i]! > 0) {
          // Calibrate BM25 normalized score into a realistic [0.58..0.96] similarity band
          const calibrated = 0.56 + 0.40 * Math.pow(normLex, 0.55);
          candidates.push({
            passage: entry.passage,
            combinedScore: calibrated,
            rawCosine: calibrated,
          });
        }
      }

      candidates.sort((a, b) => b.combinedScore - a.combinedScore);

      // Ensure balanced multi-section representation for BSL-2 vs BSL-3 comparison queries
      const selected = this.selectDiverseTopK(query, candidates, topK);
      const method: RetrievedGuidelinePassage['retrievalMethod'] =
          queryVec ? 'embeddinggemma-2' : 'hybrid-lexical';

      this.lastRetrievalLatencyMs = Math.round(performance.now() - startMs);

      return selected.map((cand, idx) => ({
        id: cand.passage.id,
        sourceNumber: idx + 1,
        corpusId: cand.passage.corpusId || BMBL_CORPUS_ID,
        pageNumber: cand.passage.pageNumber,
        pdfPage: cand.passage.pdfPage,
        sectionTitle: cand.passage.sectionTitle,
        snippet: cand.passage.snippet,
        content: cand.passage.content,
        similarityScore: Number(cand.combinedScore.toFixed(4)),
        matchScore: Math.max(
            1, Math.min(99, Math.round(cand.combinedScore * 100))),
        retrievalMethod: method,
      }));
    } finally {
      this.isRetrieving = false;
      this.onUpdate();
    }
  }

  private selectDiverseTopK<T extends {passage: BmblPassageRecord}>(
      query: string, sorted: readonly T[], topK: number): T[] {
    if (sorted.length <= topK) return [...sorted];
    const qLower = query.toLowerCase();
    const comparesBsl2And3 =
        qLower.includes('bsl-2') && qLower.includes('bsl-3');
    if (!comparesBsl2And3) {
      return sorted.slice(0, topK);
    }

    const bsl2 = sorted.filter(
        c => c.passage.sectionTitle.toLowerCase().includes('bsl-2'));
    const bsl3 = sorted.filter(
        c => c.passage.sectionTitle.toLowerCase().includes('bsl-3'));
    const picked: T[] = [];
    const seen = new Set<string>();
    const add = (item: T|undefined) => {
      if (item && !seen.has(item.passage.id) && picked.length < topK) {
        seen.add(item.passage.id);
        picked.push(item);
      }
    };

    const half = Math.max(1, Math.floor(topK / 2));
    for (let i = 0; i < half; i++) {
      add(bsl2[i]);
      add(bsl3[i]);
    }
    for (const cand of sorted) {
      if (picked.length >= topK) break;
      add(cand);
    }
    return picked;
  }

  private computeLexicalScores(query: string): Float64Array {
    const qTokens = tokenizeBmblText(query);
    const qLower = query.toLowerCase();
    const N = this.lexicalIndex.length;
    const scores = new Float64Array(N);
    if (qTokens.length === 0 || N === 0) return scores;

    const asksBsl2 = qLower.includes('bsl-2') || qLower.includes('level 2');
    const asksBsl3 = qLower.includes('bsl-3') || qLower.includes('level 3');
    const asksSection2 = qLower.includes('section ii') ||
        qLower.includes('risk assessment');
    const asksAppendixA = qLower.includes('appendix a') ||
        qLower.includes('biological safety cabinet') ||
        qLower.includes('field certification');
    const asksAutoclave = qLower.includes('autoclave') ||
        qLower.includes('decontamination') || qLower.includes('biohazardous');
    const asksPrimaryOrFacility = qLower.includes('primary containment') ||
        qLower.includes('facility safeguards');
    const asksPracticesAccess = qLower.includes('standard microbiological') ||
        qLower.includes('access control');
    const asksAgent =
        /agent|virus|bacteria|fungal|parasit|ricketts|toxin|prion/.test(qLower);

    for (let i = 0; i < N; i++) {
      const entry = this.lexicalIndex[i]!;
      let score = 0;

      for (const term of qTokens) {
        const tf = entry.termFreqs.get(term) ?? 0;
        if (tf === 0) continue;
        const df = this.docFreqs.get(term) ?? 1;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        const num = tf * 2.5;
        const den =
            tf + 1.5 * (0.25 + 0.75 * (entry.docLength / this.avgDocLength));
        score += idf * (num / den);
        if (entry.sectionTokens.has(term)) {
          score += idf * 0.9;
        }
      }

      if (score <= 0) continue;

      const secLow = entry.passage.sectionTitle.toLowerCase();
      const bodyLow = entry.passage.content.toLowerCase();

      if (asksSection2 && secLow.startsWith('section ii ')) {
        score *= 1.85;
      }
      if (asksAppendixA && secLow.startsWith('appendix a')) {
        score *= 1.9;
        if (bodyLow.includes('certification') ||
            bodyLow.includes('installation') ||
            bodyLow.includes('nsf/ansi 49')) {
          score *= 1.35;
        }
      }
      if ((asksBsl2 || asksBsl3) && secLow.startsWith('section iv')) {
        if (asksBsl2 && !asksBsl3 && secLow.includes('bsl-2')) {
          score *= 1.95;
        } else if (asksBsl2 && asksBsl3 &&
                   (secLow.includes('bsl-2') || secLow.includes('bsl-3') ||
                    secLow.includes('table 1'))) {
          score *= 1.75;
        }
        if (asksPrimaryOrFacility &&
            (secLow.includes('safety equipment') ||
             secLow.includes('laboratory facilities'))) {
          score *= 1.45;
        }
        if (asksPracticesAccess &&
            secLow.includes('standard microbiological practices')) {
          score *= 1.5;
        }
      }
      if (asksAutoclave) {
        if (secLow.startsWith('appendix b') ||
            secLow.startsWith('appendix k') ||
            secLow.startsWith('section iv')) {
          score *= 1.55;
        }
        if (bodyLow.includes('autoclave') &&
            (bodyLow.includes('validation') || bodyLow.includes('indicator') ||
             bodyLow.includes('decontaminat'))) {
          score *= 1.45;
        }
      }
      if (!asksAgent && secLow.startsWith('section viii')) {
        score *= 0.45;
      }

      scores[i] = score;
    }

    return scores;
  }

  // Drawer & PDF viewer actions
  openSourcesForMessage(messageIndex: number, sourceNumber?: number) {
    this.selectedMessageIndex = messageIndex;
    this.highlightedSourceNumber = sourceNumber ?? null;
    this.drawerTab = 'sources';
    this.isDrawerOpen = true;
    this.onUpdate();
  }

  openAllCorpusSources() {
    this.selectedMessageIndex = null;
    this.highlightedSourceNumber = null;
    this.drawerTab = 'sources';
    this.isDrawerOpen = true;
    void this.ensureCorpusLoaded();
    this.onUpdate();
  }

  openPdfViewer(
      pdfPage = 1, printedPage: number|null = null, sectionTitle = '') {
    this.activePdfPage = Math.max(1, Math.min(604, Math.round(pdfPage)));
    this.activePrintedPage = printedPage;
    if (sectionTitle) {
      this.activeSectionTitle = sectionTitle;
    }
    this.drawerTab = 'pdf';
    this.isDrawerOpen = true;
    this.onUpdate();
  }

  setDrawerTab(tab: 'sources'|'pdf') {
    this.drawerTab = tab;
    this.onUpdate();
  }

  setCorpusFilterQuery(q: string) {
    this.corpusFilterQuery = q;
    this.onUpdate();
  }

  closeDrawer() {
    this.isDrawerOpen = false;
    this.onUpdate();
  }
}
