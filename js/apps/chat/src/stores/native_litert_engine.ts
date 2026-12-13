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

import {ActivationDataType, Backend, type Conversation, type ConversationConfig, type Engine, KvCacheType, type Message, type MessageLike, SpeculativeDecodingMode, type Wasm} from '@litert-lm/core';

import {NATIVE_LITERT_API_BASE} from '../biosafety/biosafety_constants.js';

type BenchmarkInfo = Wasm.BenchmarkInfo;

/** Health payload returned by `GET /api/native-litert/health`. */
export interface NativeLitertHealth {
  ok: boolean;
  model_name?: string;
  model_path?: string;
  backend?: string;
  size_bytes?: number;
}

async function blobToBase64DataUrl(blob: Blob): Promise<string> {
  const buf = await blob.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  const mime = blob.type || 'application/octet-stream';
  return `data:${mime};base64,${btoa(binary)}`;
}

async function serializeMessageLike(msg: MessageLike): Promise<unknown> {
  if (typeof msg === 'string') {
    return {role: 'user', content: msg};
  }
  if (Array.isArray(msg)) {
    const parts = await Promise.all(msg.map(async (part) => {
      if (typeof part === 'string') return {type: 'text', text: part};
      if (part.type === 'text') return part;
      if ('data' in part && part.data instanceof Blob) {
        return {
          type: part.type,
          data_url: await blobToBase64DataUrl(part.data),
        };
      }
      return part;
    }));
    return {role: 'user', content: parts};
  }
  if (msg && typeof msg === 'object' && 'content' in msg &&
      Array.isArray(msg.content)) {
    const parts = await Promise.all(msg.content.map(async (part) => {
      if (typeof part === 'string') return {type: 'text', text: part};
      if (part.type === 'text') return part;
      if ('data' in part && part.data instanceof Blob) {
        return {
          type: part.type,
          data_url: await blobToBase64DataUrl(part.data),
        };
      }
      return part;
    }));
    return {...msg, content: parts};
  }
  return msg;
}

function extractSystemPrompt(config?: ConversationConfig): string {
  if (!config) return '';
  if (typeof config.systemMessage === 'string') return config.systemMessage;
  if (config.systemMessage && typeof config.systemMessage === 'object' &&
      'content' in config.systemMessage &&
      typeof config.systemMessage.content === 'string') {
    return config.systemMessage.content;
  }
  const msgs = config.initialMessages ?? config.preface?.messages ?? [];
  for (const m of msgs) {
    if (m && typeof m === 'object' && 'role' in m && m.role === 'system' &&
        typeof m.content === 'string') {
      return m.content;
    }
  }
  return '';
}

class NativeLitertConversation {
  private history: Message[] = [];
  private activeAbort: AbortController|null = null;
  private isClosed = false;
  private lastBenchmark: BenchmarkInfo = {
    initTimeInSecond: 0,
    timeToFirstTokenInSecond: 0,
    initToFirstTokenTimeInSecond: 0,
    lastPrefillTokenCount: 0,
    lastPrefillTokensPerSecond: 0,
    lastDecodeTokenCount: 0,
    lastDecodeTokensPerSecond: 0,
    maxNumTokens: 4096,
    mtpRounds: 0,
    mtpDraftedTokens: 0,
    mtpAcceptedTokens: 0,
    mtpEmittedTokens: 0,
    plainDecodeSteps: 0,
  };

  constructor(
      private readonly baseUrl: string,
      private readonly config: ConversationConfig|undefined,
      private readonly fetchFn: typeof fetch,
  ) {
    const initial =
        config?.initialMessages ?? config?.preface?.messages ?? [];
    for (const m of initial) {
      if (m && typeof m === 'object' && 'role' in m && m.role !== 'system') {
        this.history.push(m as Message);
      }
    }
  }

  sendMessageStream(message: MessageLike): ReadableStream<Message> {
    if (this.isClosed) {
      throw new Error('Conversation is closed.');
    }
    const abort = new AbortController();
    this.activeAbort = abort;

    return new ReadableStream<Message>({
      start: (controller) => {
        void (async () => {
          try {
            const serialized = await serializeMessageLike(message);
            const systemPrompt = extractSystemPrompt(this.config);
            const maxOutputTokens =
                this.config?.sessionConfig?.maxOutputTokens ?? 2048;
            const enableThinking = Boolean(
                this.config?.preface?.extra_context?.['enable_thinking'] ??
                false);
            const samplerParams = this.config?.samplerConfig ??
                this.config?.sessionConfig?.samplerParams;

            const res = await this.fetchFn(`${this.baseUrl}/stream`, {
              method: 'POST',
              headers: {'Content-Type': 'application/json'},
              signal: abort.signal,
              body: JSON.stringify({
                system_prompt: systemPrompt,
                history: this.history,
                message: serialized,
                max_output_tokens: maxOutputTokens,
                enable_thinking: enableThinking,
                sampler: samplerParams ?? null,
              }),
            });

            if (!res.ok || !res.body) {
              const errText = await res.text().catch(() => '');
              throw new Error(
                  errText ||
                  `Native LiteRT-LM server returned HTTP ${res.status}`);
            }

            this.history.push(serialized as Message);

            const reader = res.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            let assistantText = '';

            const processLine = (rawLine: string) => {
              const line = rawLine.trim();
              if (!line) return;
              const evt = JSON.parse(line) as {
                type?: string;
                chunk?: Message;
                benchmark?: Partial<BenchmarkInfo>;
                error?: string;
              };
              if (evt.error) {
                throw new Error(evt.error);
              }
              if (evt.benchmark) {
                this.lastBenchmark = {
                  ...this.lastBenchmark,
                  ...evt.benchmark,
                };
              }
              if (evt.chunk) {
                if (typeof evt.chunk.content === 'string') {
                  assistantText += evt.chunk.content;
                }
                controller.enqueue(evt.chunk);
              }
            };

            while (true) {
              const {done, value} = await reader.read();
              if (done) break;
              buffer += decoder.decode(value, {stream: true});
              let nl = buffer.indexOf('\n');
              while (nl >= 0) {
                const line = buffer.slice(0, nl);
                buffer = buffer.slice(nl + 1);
                processLine(line);
                nl = buffer.indexOf('\n');
              }
            }
            buffer += decoder.decode();
            if (buffer.trim()) {
              processLine(buffer);
            }

            if (assistantText) {
              this.history.push({role: 'assistant', content: assistantText});
            }
            controller.close();
          } catch (err) {
            if (abort.signal.aborted) {
              try {
                controller.close();
              } catch {}
              return;
            }
            controller.error(err);
          } finally {
            if (this.activeAbort === abort) {
              this.activeAbort = null;
            }
          }
        })();
      },
      cancel: () => {
        this.cancel();
      },
    });
  }

  sendMessageStreaming(message: MessageLike): ReadableStream<Message> {
    return this.sendMessageStream(message);
  }

  async sendMessage(message: MessageLike): Promise<Message> {
    const reader = this.sendMessageStream(message).getReader();
    let text = '';
    let last: Message = {role: 'assistant', content: ''};
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      if (typeof value.content === 'string') {
        text += value.content;
      }
      last = value;
    }
    return {...last, role: 'assistant', content: text};
  }

  cancel() {
    if (this.activeAbort) {
      this.activeAbort.abort();
      this.activeAbort = null;
    }
    void this.fetchFn(`${this.baseUrl}/cancel`, {method: 'POST'}).catch(() => {});
  }

  async getHistory(): Promise<Message[]> {
    return [...this.history];
  }

  async getBenchmarkInfo(): Promise<BenchmarkInfo> {
    return this.lastBenchmark;
  }

  async close(): Promise<void> {
    this.isClosed = true;
    this.cancel();
  }
}

/** Probes whether the 64-bit native Mac LiteRT-LM sidecar is reachable. */
export async function checkNativeLitertHealth(
    baseUrl = NATIVE_LITERT_API_BASE,
    fetchFn: typeof fetch = (...args) => window.fetch(...args),
): Promise<NativeLitertHealth|null> {
  try {
    const res = await fetchFn(`${baseUrl}/health`, {cache: 'no-store'});
    if (!res.ok) return null;
    const contentType = res.headers.get('content-type') ?? '';
    if (!contentType.includes('application/json')) return null;
    const data = (await res.json()) as NativeLitertHealth;
    return data?.ok ? data : null;
  } catch {
    return null;
  }
}

/**
 * Creates an `Engine`-compatible client backed by the local 64-bit native
 * `serve_medgemma2_mac.py` sidecar, bypassing Chrome's 4.00 GiB `wasm32` cap.
 */
export async function createNativeLitertEngine(
    modelUri: string,
    maxNumTokens = 4096,
    baseUrl = NATIVE_LITERT_API_BASE,
    fetchFn: typeof fetch = (...args) => window.fetch(...args),
): Promise<Engine> {
  const health = await checkNativeLitertHealth(baseUrl, fetchFn);
  if (!health) {
    throw new Error(
        'Native 64-bit LiteRT-LM sidecar is not running. Start it on your Mac with: ' +
        'bash js/apps/chat/scripts/run_mac_demo.sh --native-medgemma2');
  }

  const fakeEngine = {
    settings: {
      model: modelUri,
      backend: Backend.GPU,
      maxNumTokens,
      maxNumImages: 8,
      activationDataType: ActivationDataType.FLOAT16,
      samplerBackend: Backend.GPU,
      backendConfig: {
        num_output_candidates: 1,
        wait_for_weight_uploads: false,
        num_decode_steps_per_sync: 3,
        sequence_batch_size: 0,
        supported_lora_ranks: [],
        max_top_k: 64,
        enable_decode_logits: false,
        enable_external_embeddings: false,
        use_submodel: false,
        use_autosized_ringbuffers: true,
        head_chunked_attention_mib: 0,
        kv_cache_type: KvCacheType.DEFAULT,
      },
      advancedSettings: {},
      benchmarkEnabled: true,
      speculativeDecodingConfig: {
        mode: SpeculativeDecodingMode.OFF,
      },
    },
    async createConversation(config?: ConversationConfig): Promise<Conversation> {
      return new NativeLitertConversation(baseUrl, config, fetchFn) as unknown as
          Conversation;
    },
    async close(): Promise<void> {},
  };

  return fakeEngine as unknown as Engine;
}
