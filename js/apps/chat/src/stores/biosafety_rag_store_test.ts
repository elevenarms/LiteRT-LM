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

import '../components/biosafety_drawer';
import '../components/chat_bubble';
import '../components/chat_window';

import {EmbeddingEngine, Engine} from '@litert-lm/core';

import {BIOSAFETY_EXAMPLE_PROMPTS, BIOSAFETY_SYSTEM_PROMPT, BMBL_CORPUS_ID, BmblPassageRecord, buildBiosafetyGroundedPrompt, extractCitedSourceNumbers, normalizeBiosafetyMarkdown, RetrievedGuidelinePassage} from '../biosafety/biosafety_constants.js';
import {LitertBiosafetyDrawer} from '../components/biosafety_drawer.js';
import {LitertChatBubble} from '../components/chat_bubble.js';
import {LitertChatWindow} from '../components/chat_window.js';
import {MemoryStorage} from '../dev/memory_storage.js';
import {LlmChatStateController} from '../state_controller.js';
import {BiosafetyRagStore} from './biosafety_rag_store.js';
import {ChatSessionStore} from './chat_session_store.js';
import {ModelLoaderService} from './model_loader_service.js';
import {SettingsStore} from './settings_store.js';

const SAMPLE_BMBL_PASSAGES: BmblPassageRecord[] = [
  {
    id: 'bmbl_p9_1',
    corpusId: BMBL_CORPUS_ID,
    pageNumber: 9,
    pdfPage: 29,
    sectionTitle: 'Section II — Biological Risk Assessment',
    snippet: 'A biological risk assessment is a process used to identify the hazardous characteristics of a known infectious agent...',
    content:
        'A biological risk assessment is a process used to identify the hazardous characteristics of a known infectious agent or potentially infectious material, the activities that can result in a person\'s exposure to an agent, the likelihood that such exposure will cause a LAI, and the probable consequences of such an infection. Protocol-driven risk assessments evaluate procedure hazards, aerosol potential, and personnel proficiency.',
  },
  {
    id: 'bmbl_p37_1',
    corpusId: BMBL_CORPUS_ID,
    pageNumber: 37,
    pdfPage: 57,
    sectionTitle:
        'Section IV — Biosafety Level 2 (BSL-2) · A. Standard Microbiological Practices',
    snippet: '1. Access to the laboratory is subtle and restricted when work is being conducted...',
    content:
        '1. Access to the laboratory is restricted when work is being conducted. The laboratory supervisor has the final responsibility for assessing each circumstance and determining who may enter or work in the laboratory. Standard microbiological practices include handwashing, prohibiting eating and drinking, and decontaminating work surfaces after completion of work.',
  },
  {
    id: 'bmbl_p39_1',
    corpusId: BMBL_CORPUS_ID,
    pageNumber: 39,
    pdfPage: 59,
    sectionTitle:
        'Section IV — Biosafety Level 2 (BSL-2) · C. Safety Equipment (Primary Barriers and PPE)',
    snippet: '1. Properly maintained BSCs, other appropriate personal protective equipment, or other physical containment devices are used...',
    content:
        '1. Properly maintained BSCs, other appropriate personal protective equipment, or other physical containment devices are used whenever procedures with a potential for creating infectious aerosols or splashes are conducted. Facility safeguards at BSL-2 include self-closing lockable doors, a sink for handwashing, and an eyewash station.',
  },
  {
    id: 'bmbl_p46_1',
    corpusId: BMBL_CORPUS_ID,
    pageNumber: 46,
    pdfPage: 66,
    sectionTitle:
        'Section IV — Biosafety Level 3 (BSL-3) · C. Safety Equipment & D. Laboratory Facilities (Secondary Barriers)',
    snippet: 'All procedures involving the manipulation of infectious materials are conducted within a BSC or other physical containment devices...',
    content:
        'All procedures involving the manipulation of infectious materials are conducted within a BSC or other physical containment devices. BSL-3 facility safeguards require controlled double-door access, directional inward airflow, and HEPA filtration where exhaust air is recirculated.',
  },
  {
    id: 'bmbl_p340_1',
    corpusId: BMBL_CORPUS_ID,
    pageNumber: 340,
    pdfPage: 360,
    sectionTitle:
        'Appendix A — Primary Containment for Biohazards: Biological Safety Cabinets',
    snippet: 'Each BSC must be field-certified upon installation, annually thereafter, and whenever moved...',
    content:
        'Each Biological Safety Cabinet (BSC) must be field-certified in accordance with NSF/ANSI 49 upon installation, annually thereafter, and whenever the cabinet is moved or serviced. Installation considerations include locating cabinets away from doors, room supply air diffusers, and high-traffic laboratory aisles.',
  },
  {
    id: 'bmbl_p362_1',
    corpusId: BMBL_CORPUS_ID,
    pageNumber: 362,
    pdfPage: 382,
    sectionTitle: 'Appendix B — Decontamination and Disinfection',
    snippet: 'Autoclave validation using biological indicators (Geobacillus stearothermophilus) verifies biohazardous waste decontamination...',
    content:
        'Autoclave validation and routine monitoring using biological indicators such as Geobacillus stearothermophilus spores verify effective steam penetration and sterilization parameters for biohazardous waste decontamination prior to disposal.',
  },
];

describe('Biosafety Docs Demo Parity', () => {
  describe('biosafety_constants helpers', () => {
    it('defines the 5 fixed BMBL example prompts matching AI Edge Gallery', () => {
      expect(BIOSAFETY_EXAMPLE_PROMPTS.map(p => p.id)).toEqual([
        'bmbl_bsl2_vs_bsl3_containment',
        'bmbl_biological_risk_assessment',
        'bmbl_autoclave_waste_decon',
        'bmbl_bsl2_practices_access',
        'bmbl_appendix_a_bsc_certification',
      ]);
    });

    it('builds grounded prompt with Evidence Sources and Question sections', () => {
      const passages: RetrievedGuidelinePassage[] = [
        {
          id: 'bmbl_p37_1',
          sourceNumber: 1,
          corpusId: BMBL_CORPUS_ID,
          pageNumber: 37,
          pdfPage: 57,
          sectionTitle: 'Section IV — Biosafety Level 2 (BSL-2)',
          snippet: 'Access to the laboratory is restricted...',
          content: 'Access to the laboratory is restricted when work is being conducted.',
          similarityScore: 0.91,
          matchScore: 91,
          retrievalMethod: 'hybrid-lexical',
        },
      ];
      const prompt = buildBiosafetyGroundedPrompt(
          'What access controls apply to BSL-2?', passages);
      expect(prompt).toContain('Strict Grounding Rules:');
      expect(prompt).toContain(
          '[1] Source 1: Section IV — Biosafety Level 2 (BSL-2), Page 37');
      expect(prompt).toContain('Question: What access controls apply to BSL-2?');
      expect(prompt.endsWith('Grounded Evidence Response:')).toBeTrue();
    });

    it('normalizes stray LaTeX operators to plain Unicode', () => {
      const raw =
          'Maintain 121\\degree C \\pm 1\\circ C for \\geq 30 min (100\\% steam \\rightarrow sterile).';
      expect(normalizeBiosafetyMarkdown(raw))
          .toBe('Maintain 121° C ± 1° C for ≥ 30 min (100% steam → sterile).');
    });

    it('extracts in-range cited source numbers while ignoring code blocks', () => {
      const md =
          'Quoted from [1] and [2, 4] plus [Source 3], ignoring [9] and `[5]`.';
      const cited = extractCitedSourceNumbers(md, 4);
      expect(Array.from(cited).sort()).toEqual([1, 2, 3, 4]);
    });
  });

  describe('BiosafetyRagStore retrieval and lifecycle', () => {
    let storage: MemoryStorage;
    let statuses: string[];
    let updates: number;
    let store: BiosafetyRagStore;

    beforeEach(() => {
      storage = new MemoryStorage();
      statuses = [];
      updates = 0;
      store = new BiosafetyRagStore(
          () => {
            updates++;
          },
          msg => {
            statuses.push(msg);
          },
          storage,
          {
            fetchFn: async () => new Response(
                JSON.stringify({passages: SAMPLE_BMBL_PASSAGES}),
                {status: 200, headers: {'Content-Type': 'application/json'}}),
            loadWasm: async () => ({}) as never,
          },
      );
    });

    it('opens Terms & Disclaimer modal on first activation and disables if declined', () => {
      expect(store.isEnabled).toBeFalse();
      store.setEnabled(true);
      expect(store.isEnabled).toBeTrue();
      expect(store.isTermsModalOpen).toBeTrue();

      store.declineOrCloseTerms();
      expect(store.isTermsModalOpen).toBeFalse();
      expect(store.isEnabled).toBeFalse();

      store.setEnabled(true);
      store.acceptTerms();
      expect(store.isTermsAccepted).toBeTrue();
      expect(store.isTermsModalOpen).toBeFalse();
      expect(store.isEnabled).toBeTrue();
      expect(updates).toBeGreaterThan(0);
    });

    it('activates via ?mode=biosafety and ?demo=biosafety URL parameters', () => {
      expect(store.applyUrlParameters('?mode=biosafety')).toBeTrue();
      expect(store.isEnabled).toBeTrue();
      expect(store.isTermsModalOpen).toBeTrue();

      const demoStore = new BiosafetyRagStore(
          () => {}, () => {}, new MemoryStorage(), {
            fetchFn: async () => new Response(
                JSON.stringify({passages: SAMPLE_BMBL_PASSAGES}), {status: 200}),
          });
      expect(demoStore.applyUrlParameters('?demo=biosafety')).toBeTrue();
      expect(demoStore.isEnabled).toBeTrue();
      expect(demoStore.isTermsAccepted).toBeTrue();
      expect(demoStore.isTermsModalOpen).toBeFalse();
    });

    it('retrieves accurate section-matched passages for all 5 fixed BMBL questions', async () => {
      const r1 = await store.retrievePassages(
          BIOSAFETY_EXAMPLE_PROMPTS[0]!.prompt, 4);
      expect(r1.some(p => p.sectionTitle.includes('BSL-2'))).toBeTrue();
      expect(r1.some(p => p.sectionTitle.includes('BSL-3'))).toBeTrue();

      const r2 = await store.retrievePassages(
          BIOSAFETY_EXAMPLE_PROMPTS[1]!.prompt, 3);
      expect(r2[0]!.sectionTitle).toContain('Section II');
      expect(r2[0]!.pageNumber).toBe(9);

      const r3 = await store.retrievePassages(
          BIOSAFETY_EXAMPLE_PROMPTS[2]!.prompt, 3);
      expect(r3[0]!.sectionTitle).toContain('Appendix B');
      expect(r3[0]!.pageNumber).toBe(362);

      const r4 = await store.retrievePassages(
          BIOSAFETY_EXAMPLE_PROMPTS[3]!.prompt, 3);
      expect(r4[0]!.sectionTitle).toContain('Standard Microbiological Practices');
      expect(r4[0]!.pageNumber).toBe(37);

      const r5 = await store.retrievePassages(
          BIOSAFETY_EXAMPLE_PROMPTS[4]!.prompt, 3);
      expect(r5[0]!.sectionTitle).toContain('Appendix A');
      expect(r5[0]!.pageNumber).toBe(340);
    });

    it('fuses WebGPU EmbeddingGemma-2 dense vectors when EmbeddingEngine is loaded', async () => {
      const fakeEmbedder = {
        computeEmbedding:
            jasmine.createSpy('computeEmbedding')
                .and.callFake(async (text: string) => {
                  const isAppendixA = text.toLowerCase().includes('nsf/ansi 49') ||
                      text.toLowerCase().includes('cabinet');
                  return {embedding: isAppendixA ? [1, 0, 0] : [0, 1, 0]};
                }),
        close: jasmine.createSpy('close').and.resolveTo(),
      } as unknown as EmbeddingEngine;

      const denseStore = new BiosafetyRagStore(
          () => {},
          msg => statuses.push(msg),
          new MemoryStorage(),
          {
            fetchFn: async () => new Response(
                new Uint8Array([1, 2, 3, 4]),
                {status: 200, headers: {'Content-Length': '4'}}),
            loadWasm: async () => ({}) as never,
            createEmbeddingEngine: async () => fakeEmbedder,
          },
      );
      denseStore.setCorpusPassages(SAMPLE_BMBL_PASSAGES);
      await denseStore.loadSearchModelFromUrl('https://example.com/embed.litertlm');

      expect(denseStore.isDenseSemanticReady).toBeTrue();
      const results = await denseStore.retrievePassages(
          'Biological Safety Cabinet field certification', 3);
      expect(results[0]!.retrievalMethod).toBe('embeddinggemma-2');
      expect(results[0]!.pageNumber).toBe(340);

      await denseStore.unloadSearchModel();
      expect(fakeEmbedder.close).toHaveBeenCalled();
      expect(denseStore.isDenseSemanticReady).toBeFalse();
    });
  });

  describe('ChatSessionStore grounded Biosafety RAG turn', () => {
    it('keeps user bubble text clean while sending grounded Evidence Sources to LLM', async () => {
      const memStorage = new MemoryStorage();
      const settings = new SettingsStore(() => {}, memStorage);
      const biosafety = new BiosafetyRagStore(
          () => {}, () => {}, memStorage, {
            fetchFn: async () => new Response(
                JSON.stringify({passages: SAMPLE_BMBL_PASSAGES}), {status: 200}),
          });
      biosafety.acceptTerms();
      biosafety.setEnabled(true);
      biosafety.setCorpusPassages(SAMPLE_BMBL_PASSAGES);

      let capturedConvConfig: unknown = null;
      let capturedStreamInput: unknown = null;

      const fakeConversation = {
        sendMessageStream: (msg: unknown) => {
          capturedStreamInput = msg;
          return new ReadableStream({
            start(ctrl) {
              ctrl.enqueue({
                role: 'assistant',
                content:
                    '"Access to the laboratory is restricted" [1] (Page 37) at 22\\degree C.',
              });
              ctrl.close();
            },
          });
        },
        cancelProcess: () => {},
        close: () => {},
        getBenchmarkInfo: () => ({
          totalPrefillTurnCount: 1,
          lastPrefillTokenCount: 120,
          lastPrefillTokensPerSec: 500,
          totalDecodeTurnCount: 1,
          lastDecodeTokenCount: 24,
          lastDecodeTokensPerSec: 48,
        }),
      };

      const fakeEngine = {
        createConversation: (cfg: unknown) => {
          capturedConvConfig = cfg;
          return fakeConversation;
        },
        close: async () => {},
      } as unknown as Engine;

      const fakeLoader = {
        engine: fakeEngine,
        isModelLoading: false,
        needsModelReload: () => false,
        loadModelWeights: async () => {},
        cachedModels: new Map(),
        downloadProgresses: new Map(),
        downloadSpeeds: new Map(),
        downloadAbortController: null,
      } as unknown as ModelLoaderService;

      const chatSession = new ChatSessionStore(
          () => {}, settings, fakeLoader, () => {}, memStorage, biosafety);

      const question = BIOSAFETY_EXAMPLE_PROMPTS[3]!.prompt;
      await chatSession.sendMessage(question);

      expect(chatSession.messages.length).toBe(2);
      expect(chatSession.messages[0]!.text).toBe(question);
      expect(String(capturedStreamInput)).toContain('Evidence Sources:');
      expect(String(capturedStreamInput)).toContain(`Question: ${question}`);
      expect(JSON.stringify(capturedConvConfig)).toContain(BIOSAFETY_SYSTEM_PROMPT);
      expect(JSON.stringify(capturedConvConfig)).not.toContain('run_javascript');

      const assistantMsg = chatSession.messages[1]!;
      expect(assistantMsg.text).toContain('22° C');
      expect(assistantMsg.biosafetySources?.length).toBeGreaterThan(0);
    });
  });

  describe('Biosafety UI components (citations, drawer, and fixed prompts)', () => {
    let container: HTMLDivElement;

    beforeEach(() => {
      container = document.createElement('div');
      document.body.appendChild(container);
    });

    afterEach(() => {
      container.remove();
    });

    it('renders clickable inline [1] citation badges and opens Evidence Sources & PDF viewer', async () => {
      const memStorage = new MemoryStorage();
      const fakeController = new LlmChatStateController({
        addController: () => {},
        removeController: () => {},
        requestUpdate: () => {},
        updateComplete: Promise.resolve(true),
      });
      // Replace storage-backed biosafety passages in-memory
      fakeController.biosafety.acceptTerms();
      fakeController.biosafety.setEnabled(true);
      fakeController.biosafety.setCorpusPassages(SAMPLE_BMBL_PASSAGES);

      const sources = await fakeController.biosafety.retrievePassages(
          BIOSAFETY_EXAMPLE_PROMPTS[4]!.prompt, 2);
      fakeController.chatSession.messages = [
        {
          role: 'user',
          text: BIOSAFETY_EXAMPLE_PROMPTS[4]!.prompt,
          senderName: 'User',
        },
        {
          role: 'assistant',
          text:
              '"Each Biological Safety Cabinet (BSC) must be field-certified in accordance with NSF/ANSI 49" [1] (Page 340).',
          senderName: 'MedGemma 2 E4B',
          biosafetySources: sources,
        },
      ];

      const bubble = document.createElement('litert-chat-bubble') as LitertChatBubble;
      bubble.state = fakeController;
      bubble.index = 1;
      bubble.message = fakeController.chatSession.messages[1]!;
      container.appendChild(bubble);
      await bubble.updateComplete;

      const badge = bubble.shadowRoot?.querySelector<HTMLButtonElement>(
          '.citation-inline-badge[data-source-num="1"]');
      expect(badge).not.toBeNull();
      expect(badge!.textContent).toBe('[1]');

      const sourcesBtn = bubble.shadowRoot?.querySelector<HTMLButtonElement>(
          '.btn-biosafety-sources');
      expect(sourcesBtn?.textContent).toContain('1 cited');

      badge!.click();
      expect(fakeController.biosafety.isDrawerOpen).toBeTrue();
      expect(fakeController.biosafety.selectedMessageIndex).toBe(1);
      expect(fakeController.biosafety.highlightedSourceNumber).toBe(1);

      const drawer =
          document.createElement('litert-biosafety-drawer') as LitertBiosafetyDrawer;
      drawer.state = fakeController;
      container.appendChild(drawer);
      await drawer.updateComplete;

      const drawerText = drawer.shadowRoot?.textContent ?? '';
      expect(drawerText).toContain('Cited in answer');
      expect(drawerText).toContain('% match');

      const viewPdfBtn = drawer.shadowRoot?.querySelector<HTMLButtonElement>(
          '.btn-view-pdf');
      expect(viewPdfBtn).not.toBeNull();
      viewPdfBtn!.click();
      await drawer.updateComplete;

      expect(fakeController.biosafety.drawerTab).toBe('pdf');
      const frameWrap =
          drawer.shadowRoot?.querySelector<HTMLElement>('.pdf-frame-wrap');
      expect(frameWrap?.dataset['pdfSrc']).toContain('#page=360');
      const pdfLink = drawer.shadowRoot?.querySelector<HTMLAnchorElement>(
          '.pdf-external-link');
      expect(pdfLink?.getAttribute('href')).toContain('#page=360');
      void memStorage;
    });

    it('renders 5 fixed BMBL example cards and locked composer toggle in litert-chat-window', async () => {
      const fakeController = new LlmChatStateController({
        addController: () => {},
        removeController: () => {},
        requestUpdate: () => {},
        updateComplete: Promise.resolve(true),
      });
      fakeController.biosafety.acceptTerms();
      fakeController.biosafety.setEnabled(true);
      fakeController.biosafety.setCorpusPassages(SAMPLE_BMBL_PASSAGES);
      fakeController.biosafety.setAllowCustomQuestions(false);

      const win = document.createElement('litert-chat-window') as LitertChatWindow;
      win.state = fakeController;
      container.appendChild(win);
      await win.updateComplete;

      const starterBtns =
          win.shadowRoot?.querySelectorAll('.btn-biosafety-starter') ?? [];
      expect(starterBtns.length).toBe(5);

      const lockedNotice =
          win.shadowRoot?.querySelector('#biosafety-locked-notice');
      expect(lockedNotice).not.toBeNull();

      const unlockBtn = win.shadowRoot?.querySelector<HTMLButtonElement>(
          '#btn-unlock-custom-questions');
      expect(unlockBtn).not.toBeNull();
      unlockBtn!.click();
      await win.updateComplete;

      expect(fakeController.biosafety.allowCustomQuestions).toBeTrue();
      expect(win.shadowRoot?.querySelector('#biosafety-locked-notice'))
          .toBeNull();
    });
  });
});
