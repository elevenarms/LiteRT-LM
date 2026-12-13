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

import {z} from 'zod';

/** Corpus identifier matching AI Edge Gallery's Biosafety Docs Demo. */
export const BMBL_CORPUS_ID = 'cdc_bmbl_6th_2020';

/** Full title of the bundled public-domain CDC/NIH reference manual. */
export const BMBL_CORPUS_TITLE =
    'CDC/NIH Biosafety in Microbiological and Biomedical Laboratories (BMBL), 6th Edition (2020)';

/** Short label for badges and compact UI headers. */
export const BMBL_SHORT_TITLE = 'CDC/NIH BMBL (6th Ed.)';

/** Relative URL of the pre-chunked verbatim BMBL passage corpus JSON. */
export const BMBL_PASSAGES_URL = './assets/bmbl/bmbl_passages.json';

/** Relative URL of the unmodified public-domain BMBL 6th Edition PDF. */
export const BMBL_PDF_URL = './assets/bmbl/cdc_97733_DS1.pdf';

/** Official CDC BMBL publication page. */
export const BMBL_CDC_WEBSITE_URL = 'https://www.cdc.gov/labs/bmbl/index.html';

/** Health AI Developer Foundations (HAI-DEF) Terms of Use URL. */
export const HAI_DEF_TERMS_URL =
    'https://developers.google.com/health-ai-developer-foundations/terms';

/** Pre-converted MedGemma 2 E4B LiteRT-LM Hugging Face repository. */
export const MEDGEMMA_2_HF_REPO =
    'litert-community/medgemma-2-e4b-it-litert-lm';

/** Built-in preset metadata for MedGemma 2 E4B. */
export const MEDGEMMA_2_MODEL = {
  name: 'MedGemma 2 E4B',
  filename: 'medgemma-2-e4b-it.litertlm',
  path: `hf://${MEDGEMMA_2_HF_REPO}`,
  size: '4.7 GB',
} as const;

/** Relative path served by Vite when `scripts/prepare_medgemma2_web.py` has been run. */
export const MEDGEMMA_2_LOCAL_WEB_PATH =
    './models/medgemma-2-e4b-it-web.litertlm';

/** Local `<4.00 GiB` web-ready MedGemma 2 E4B bundle metadata. */
export const MEDGEMMA_2_LOCAL_WEB_MODEL = {
  name: 'MedGemma 2 E4B (Web)',
  filename: 'medgemma-2-e4b-it-web.litertlm',
  path: MEDGEMMA_2_LOCAL_WEB_PATH,
  size: '3.0 GB',
} as const;

/** Same-origin Vite proxy prefix for the 64-bit native Mac LiteRT-LM sidecar. */
export const NATIVE_LITERT_API_BASE = '/api/native-litert';

/** Virtual model URI for the 64-bit native Mac LiteRT-LM sidecar (bypasses 4 GiB wasm32 limit). */
export const MEDGEMMA_2_NATIVE_MODEL = {
  name: 'MedGemma 2 E4B (64-bit Native)',
  filename: 'medgemma-2-e4b-it.litertlm',
  path: 'native://medgemma-2-e4b-it',
  size: '4.7 GB · Native',
} as const;

/** Public EmbeddingGemma-2 740M `.litertlm` model URL for WebGPU retrieval. */
export const EMBEDDING_GEMMA_2_URL =
    'https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/resolve/main/embeddinggemma-2-740m.litertlm';

/** Display label for the on-device semantic search model. */
export const EMBEDDING_GEMMA_2_NAME = 'EmbeddingGemma-2 (740M)';

/** Public-domain attribution and non-endorsement notice (17 U.S.C. § 105). */
export const BMBL_PUBLISHER_NOTICE =
    'Source: Centers for Disease Control and Prevention (CDC) and National ' +
    'Institutes of Health (NIH), Biosafety in Microbiological and Biomedical ' +
    'Laboratories (BMBL), 6th Edition (2020) — Public domain (17 U.S.C. ' +
    '§ 105). The substantive content of this document is unmodified. This ' +
    'material is otherwise available on the CDC website ' +
    '(https://www.cdc.gov/labs/BMBL.html) for no charge. Reference to or use ' +
    'of CDC, ATSDR, HHS, or NIH materials and links does not imply ' +
    'endorsement by CDC, ATSDR, HHS, NIH, or the U.S. Government of Google, ' +
    'this app, or any product or service.';

/** Short illustrative non-clinical disclaimer shown in the Biosafety banner. */
export const BIOSAFETY_SHORT_DISCLAIMER =
    'This demonstration is for illustrative purposes of MedGemma\'s baseline ' +
    'capabilities only. It does not represent a finished or approved ' +
    'product, is not intended to diagnose or suggest treatment of any ' +
    'disease or condition, and should not be used for medical advice.';

/** Expanded disclaimer shown in the Terms & Disclaimer dialog and disclosure. */
export const BIOSAFETY_FULL_DISCLAIMER =
    'This demonstration is for illustrative purposes only and does not ' +
    'represent a finished or approved product. It is not representative of ' +
    'compliance to any regulations or standards for quality, safety or ' +
    'efficacy. Any real-world application would require additional ' +
    'development, training, and adaptation. The experience highlighted in ' +
    'this demo shows baseline on-device retrieval-augmented generation (RAG) ' +
    'capability over a public-domain reference manual and is intended to ' +
    'help developers and users explore possible offline applications and ' +
    'inspire further development.';

/** Fixed example prompt definition matching AI Edge Gallery's Biosafety Docs Demo. */
export interface BiosafetyExamplePrompt {
  readonly id: string;
  readonly title: string;
  readonly sectionHint: string;
  readonly prompt: string;
}

/**
 * The five fixed example questions in AI Edge Gallery's Biosafety Docs Demo
 * (`llm_medgemma_studio`).
 */
export const BIOSAFETY_EXAMPLE_PROMPTS: readonly BiosafetyExamplePrompt[] = [
  {
    id: 'bmbl_bsl2_vs_bsl3_containment',
    title: 'BSL-2 vs. BSL-3 Containment',
    sectionHint: 'Section IV · Primary & Facility Safeguards',
    prompt:
        'What are the core differences in primary containment and facility safeguards between Biosafety Level 2 (BSL-2) and Biosafety Level 3 (BSL-3) laboratories?',
  },
  {
    id: 'bmbl_biological_risk_assessment',
    title: 'Biological Risk Assessment',
    sectionHint: 'Section II · Protocol-Driven Evaluation',
    prompt:
        'According to Section II, what key factors should be evaluated when conducting a protocol-driven biological risk assessment?',
  },
  {
    id: 'bmbl_autoclave_waste_decon',
    title: 'Autoclave & Waste Decontamination',
    sectionHint: 'Section IV & Appendix B · Validation & Disposal',
    prompt:
        'What are the key requirements for autoclave validation and biohazardous waste decontamination prior to disposal?',
  },
  {
    id: 'bmbl_bsl2_practices_access',
    title: 'BSL-2 Practices & Access',
    sectionHint: 'Section IV · Standard Practices & Access Controls',
    prompt:
        'What standard microbiological practices and access controls are required for operating a BSL-2 laboratory?',
  },
  {
    id: 'bmbl_appendix_a_bsc_certification',
    title: 'BSC Certification (Appendix A)',
    sectionHint: 'Appendix A · Installation & Field Certification',
    prompt:
        'What field certification and installation considerations does Appendix A outline for Biological Safety Cabinets?',
  },
];

/** Raw passage entry stored in `bmbl_passages.json`. */
export interface BmblPassageRecord {
  readonly id: string;
  readonly corpusId: string;
  readonly pageNumber: number;
  readonly pdfPage: number;
  readonly sectionTitle: string;
  readonly snippet: string;
  readonly content: string;
}

/** Schema for a retrieved BMBL passage persisted on an assistant turn. */
export const RetrievedGuidelinePassageSchema = z.object({
  id: z.string(),
  sourceNumber: z.number().int().positive(),
  corpusId: z.string(),
  pageNumber: z.number().int().nonnegative(),
  pdfPage: z.number().int().positive(),
  sectionTitle: z.string(),
  snippet: z.string(),
  content: z.string(),
  similarityScore: z.number(),
  matchScore: z.number().int().min(0).max(100),
  retrievalMethod: z.enum(['embeddinggemma-2', 'hybrid-lexical']),
});

/** Retrieved BMBL passage attached to a grounded assistant message. */
export type RetrievedGuidelinePassage =
    z.infer<typeof RetrievedGuidelinePassageSchema>;

/** System prompt matching AI Edge Gallery's Biosafety Docs Demo (`MedGemmaStudio`). */
export const BIOSAFETY_SYSTEM_PROMPT =
    'You are a technical document retrieval assistant grounded exclusively ' +
    'in the provided reference excerpts from CDC/NIH Biosafety in ' +
    'Microbiological and Biomedical Laboratories (BMBL), 6th Edition ' +
    '(2020). Quote the relevant source material directly using quotation ' +
    'marks rather than paraphrasing or compiling interpretive summaries: ' +
    'present ~3-6 directly quoted excerpts from the retrieved passages ' +
    '(~150-250 words total), each with its inline bracketed source number ' +
    'and printed page number, avoiding unrelated sections.';

/** Grounding instruction header prepended before `Evidence Sources:`. */
export const BIOSAFETY_GROUNDING_INSTRUCTIONS =
    'Answer the question below using ONLY the provided Evidence Sources from ' +
    'CDC/NIH Biosafety in Microbiological and Biomedical Laboratories ' +
    '(BMBL), 6th Edition (2020).\n\n' +
    'Strict Grounding Rules:\n' +
    '1. Quote the relevant passages directly from the provided Evidence ' +
    'Sources ([1], [2], etc.) rather than paraphrasing or interpreting. Do ' +
    'not extrapolate beyond the quoted text. Only include sources directly ' +
    'relevant to the question.\n' +
    '2. Cite sources inline using strict bracketed numbers like [1] or [2] ' +
    'and printed page numbers (e.g., (Page 42)).\n' +
    '3. Use clean Markdown (headings, bold text, and bullet points) and ' +
    'plain text for numbers/units (no LaTeX).\n' +
    '4. If the provided Evidence Sources do not contain sufficient ' +
    'information, state clearly what is missing.';

/**
 * Builds the augmented RAG prompt sent to the LLM, matching AI Edge Gallery's
 * `Evidence Sources:` + `Question:` + `Grounded Evidence Response:` template.
 */
export function buildBiosafetyGroundedPrompt(
    question: string,
    passages: readonly RetrievedGuidelinePassage[]): string {
  if (passages.length === 0) {
    return question.trim();
  }
  const formattedSources = passages
                               .map((p, i) => {
                                 const num = p.sourceNumber || i + 1;
                                 return `[${num}] Source ${num}: ${
                                     p.sectionTitle}, Page ${p.pageNumber}\n${
                                     p.content}`;
                               })
                               .join('\n\n');
  return `${BIOSAFETY_GROUNDING_INSTRUCTIONS}\n\nEvidence Sources:\n${
      formattedSources}\n\nQuestion: ${
      question.trim()}\n\nGrounded Evidence Response:`;
}

const LATEX_SYMBOL_REPLACEMENTS: ReadonlyArray<readonly [RegExp, string]> = [
  [/\\rightarrow\b/g, '→'],
  [/\\to\b/g, '→'],
  [/\\pm\b/g, '±'],
  [/\\times\b/g, '×'],
  [/\\div\b/g, '÷'],
  [/\\approx\b/g, '≈'],
  [/\\neq\b|\\ne\b/g, '≠'],
  [/\\leq\b|\\le\b/g, '≤'],
  [/\\geq\b|\\ge\b/g, '≥'],
  [/\\lt\b/g, '<'],
  [/\\gt\b/g, '>'],
  [/\\degree\b|\\circ\b/g, '°'],
  [/\\cdot\b/g, '·'],
  [/\\mu\b/g, 'μ'],
  [/\\%/g, '%'],
];

/**
 * Normalizes stray LaTeX symbol commands in Biosafety responses to plain
 * Unicode characters, matching Gallery's post-processing rules.
 */
export function normalizeBiosafetyMarkdown(text: string): string {
  if (!text) return text;
  let result = text;
  for (const [pattern, replacement] of LATEX_SYMBOL_REPLACEMENTS) {
    result = result.replace(pattern, replacement);
  }
  // Unwrap trivial inline math around plain numbers/units such as `$121°C$`.
  result = result.replace(
      /\$([0-9.,+\-–—±×÷≤≥<>°μ%\sA-Za-z/]+)\$/g,
      (_, inner: string) => inner);
  return result;
}

/**
 * Extracts distinct 1-based source numbers (`1..maxSources`) cited via
 * bracketed references such as `[1]`, `[2]`, `[1, 3]`, or `[Source 2]`.
 */
export function extractCitedSourceNumbers(
    text: string, maxSources: number): Set<number> {
  const cited = new Set<number>();
  if (!text || maxSources <= 0) return cited;

  const bracketRe = /\[(?:Source\s+)?(\d+(?:\s*[,;]\s*(?:Source\s+)?\d+)*)\]/gi;
  let match: RegExpExecArray|null;
  while ((match = bracketRe.exec(text)) !== null) {
    const nums = match[1]!.match(/\d+/g);
    if (!nums) continue;
    for (const raw of nums) {
      const n = Number(raw);
      if (Number.isInteger(n) && n >= 1 && n <= maxSources) {
        cited.add(n);
      }
    }
  }
  return cited;
}
