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

import {css, html, LitElement, nothing, PropertyValues} from 'lit';
import {customElement, property, state} from 'lit/decorators.js';

import {BMBL_CDC_WEBSITE_URL, BMBL_PDF_URL, BMBL_PUBLISHER_NOTICE, BMBL_SHORT_TITLE, BmblPassageRecord, extractCitedSourceNumbers, RetrievedGuidelinePassage} from '../biosafety/biosafety_constants.js';
import {LlmChatStateController} from '../state_controller.js';
import {sharedStyles} from '../styles/shared_styles.js';

/* tslint:disable:no-new-decorators */

const BMBL_PAGES_URL = './assets/bmbl/bmbl_pages.json';

function supportsInlinePdfIframe(): boolean {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') {
    return false;
  }
  // Chromium's OOP PDF viewer extension cannot embed inside crossOriginIsolated
  // frames (COOP + COEP), so default to the verbatim BMBL Page Sheet there.
  if (window.crossOriginIsolated) {
    return false;
  }
  return navigator.pdfViewerEnabled === true;
}

/**
 * Right-side drawer displaying retrieved CDC/NIH BMBL Evidence Sources (with
 * match scores and "Cited in answer" tags) and an embedded BMBL 6th Edition
 * PDF page viewer.
 */
@customElement('litert-biosafety-drawer')
export class LitertBiosafetyDrawer extends LitElement {
  @property({type: Object}) state!: LlmChatStateController;

  @state() private bmblPages: string[]|null = null;
  @state() private isLoadingPages = false;
  @state() private useNativePdfEmbed = supportsInlinePdfIframe();

  private pagesLoadPromise: Promise<void>|null = null;
  private lastScrolledHighlightKey = '';

  static override styles = [
    sharedStyles,
    css`
      :host {
        display: flex;
        flex-direction: column;
        flex: 1;
        min-height: 0;
        width: 100%;
        height: 100%;
        overflow: hidden;
        color: var(--text, #f1f5f9);
      }

      .drawer-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        padding-bottom: 12px;
        border-bottom: 1px solid var(--border-subtle, rgba(255, 255, 255, 0.08));
        flex-shrink: 0;
      }

      .drawer-title-group {
        display: flex;
        flex-direction: column;
        gap: 2px;
        min-width: 0;
      }

      .section-title {
        font-size: 0.94rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: var(--text, #f1f5f9);
        margin: 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }

      .drawer-subtitle {
        font-size: 0.73rem;
        color: var(--text-muted, #94a3b8);
      }

      .btn-dismiss {
        background-color: var(--bg-card, #171c26);
        border: 1px solid var(--border, #262f40);
        color: var(--text, #f1f5f9);
        border-radius: 7px;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 5px 12px;
        cursor: pointer;
        font-family: inherit;
        flex-shrink: 0;
        transition: background-color 0.15s ease, border-color 0.15s ease;
      }

      .btn-dismiss:hover {
        background-color: var(--bg-elevated, #1e2432);
        border-color: var(--border-strong, #364156);
      }

      .tab-bar {
        display: flex;
        gap: 6px;
        padding: 10px 0;
        border-bottom: 1px solid var(--border-subtle, rgba(255, 255, 255, 0.08));
        flex-shrink: 0;
      }

      .tab-btn {
        flex: 1;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        padding: 7px 10px;
        border-radius: 8px;
        border: 1px solid var(--border, #262f40);
        background-color: var(--bg-card, #171c26);
        color: var(--text-secondary, #cbd5e1);
        font-family: inherit;
        font-size: 0.78rem;
        font-weight: 600;
        cursor: pointer;
        transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
      }

      .tab-btn:hover {
        background-color: var(--bg-elevated, #1e2432);
        color: var(--text, #f1f5f9);
      }

      .tab-btn.active {
        background-color: var(--teal-subtle, rgba(20, 212, 170, 0.14));
        border-color: var(--teal, #14d4aa);
        color: var(--text, #f1f5f9);
      }

      .drawer-body {
        flex: 1;
        min-height: 0;
        overflow-y: auto;
        overflow-x: hidden;
        padding: 12px 2px 14px 0;
        display: flex;
        flex-direction: column;
        gap: 12px;
        overscroll-behavior: contain;
      }

      .context-bar {
        display: flex;
        flex-direction: column;
        gap: 6px;
        padding: 10px 12px;
        border-radius: 10px;
        background-color: var(--bg-card, #171c26);
        border: 1px solid var(--border, #262f40);
      }

      .context-bar-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
      }

      .engine-tag {
        font-size: 0.7rem;
        font-weight: 600;
        color: var(--teal, #14d4aa);
      }

      .btn-link-inline {
        background: none;
        border: none;
        padding: 0;
        color: var(--text-secondary, #cbd5e1);
        font-family: inherit;
        font-size: 0.72rem;
        font-weight: 600;
        text-decoration: underline;
        text-underline-offset: 2px;
        cursor: pointer;
      }

      .btn-link-inline:hover {
        color: var(--teal, #14d4aa);
      }

      .context-question {
        font-size: 0.79rem;
        line-height: 1.45;
        color: var(--text, #f1f5f9);
        font-weight: 500;
      }

      .corpus-search-box {
        display: flex;
        flex-direction: column;
        gap: 6px;
      }

      .corpus-search-input {
        width: 100%;
      }

      .corpus-count-note {
        font-size: 0.72rem;
        color: var(--text-muted, #94a3b8);
      }

      .source-card {
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding: 12px;
        border-radius: 11px;
        background-color: var(--bg-card, #171c26);
        border: 1px solid var(--border, #262f40);
        transition: border-color 0.16s ease, box-shadow 0.16s ease;
      }

      .source-card.highlighted {
        border-color: var(--teal, #14d4aa);
        box-shadow: 0 0 0 1px var(--teal, #14d4aa);
      }

      .source-card-header {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 8px;
      }

      .source-title-wrap {
        display: flex;
        align-items: flex-start;
        gap: 8px;
        min-width: 0;
        flex: 1;
      }

      .source-num-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 24px;
        height: 22px;
        padding: 0 6px;
        border-radius: 6px;
        background-color: var(--bg-elevated, #1e2432);
        border: 1px solid var(--border-strong, #364156);
        color: var(--text, #f1f5f9);
        font-size: 0.73rem;
        font-weight: 700;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        flex-shrink: 0;
      }

      .source-heading-text {
        display: flex;
        flex-direction: column;
        gap: 2px;
        min-width: 0;
      }

      .source-section-title {
        font-size: 0.8rem;
        font-weight: 700;
        line-height: 1.35;
        color: var(--text, #f1f5f9);
      }

      .source-page-meta {
        font-size: 0.72rem;
        color: var(--text-muted, #94a3b8);
      }

      .source-tags-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
      }

      .tag-cited {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 2px 8px;
        border-radius: 999px;
        background-color: var(--teal-subtle, rgba(20, 212, 170, 0.14));
        border: 1px solid var(--teal, #14d4aa);
        color: var(--text, #f1f5f9);
        font-size: 0.69rem;
        font-weight: 700;
      }

      .tag-score {
        display: inline-flex;
        align-items: center;
        padding: 2px 8px;
        border-radius: 999px;
        background-color: var(--bg-elevated, #1e2432);
        border: 1px solid var(--border, #262f40);
        color: var(--text-secondary, #cbd5e1);
        font-size: 0.69rem;
        font-weight: 600;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      }

      .source-excerpt {
        font-size: 0.8rem;
        line-height: 1.56;
        color: var(--text-secondary, #cbd5e1);
        white-space: pre-line;
        max-height: 220px;
        overflow-y: auto;
        padding: 8px 10px;
        border-radius: 8px;
        background-color: var(--bg-input, #10141c);
        border: 1px solid var(--border-subtle, rgba(255, 255, 255, 0.08));
      }

      .source-actions {
        display: flex;
        justify-content: flex-end;
        align-items: center;
        gap: 8px;
      }

      .btn-view-pdf {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 5px 10px;
        border-radius: 7px;
        border: 1px solid var(--border, #262f40);
        background-color: var(--bg-elevated, #1e2432);
        color: var(--text, #f1f5f9);
        font-family: inherit;
        font-size: 0.74rem;
        font-weight: 600;
        cursor: pointer;
        transition: background-color 0.14s ease, border-color 0.14s ease;
      }

      .btn-view-pdf:hover {
        border-color: var(--teal, #14d4aa);
      }

      /* Embedded PDF Viewer */
      .pdf-pane {
        flex: 1;
        min-height: 0;
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding-top: 10px;
      }

      .pdf-toolbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        flex-wrap: wrap;
        padding: 8px 10px;
        border-radius: 9px;
        background-color: var(--bg-card, #171c26);
        border: 1px solid var(--border, #262f40);
        flex-shrink: 0;
      }

      .pdf-nav-group {
        display: inline-flex;
        align-items: center;
        gap: 6px;
      }

      .btn-pdf-nav {
        padding: 4px 9px;
        border-radius: 6px;
        border: 1px solid var(--border, #262f40);
        background-color: var(--bg-elevated, #1e2432);
        color: var(--text, #f1f5f9);
        font-family: inherit;
        font-size: 0.74rem;
        font-weight: 600;
        cursor: pointer;
      }

      .btn-pdf-nav:disabled {
        opacity: 0.45;
        cursor: not-allowed;
      }

      .pdf-page-input {
        width: 58px;
        padding: 4px 6px;
        text-align: center;
        font-size: 0.75rem;
      }

      .pdf-page-caption {
        font-size: 0.74rem;
        color: var(--text-secondary, #cbd5e1);
        font-weight: 600;
      }

      .pdf-external-link {
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--teal, #14d4aa);
        text-decoration: none;
      }

      .pdf-external-link:hover {
        text-decoration: underline;
      }

      .pdf-passage-callout {
        padding: 8px 10px;
        border-radius: 8px;
        background-color: var(--bg-card, #171c26);
        border: 1px solid var(--teal, #14d4aa);
        font-size: 0.75rem;
        line-height: 1.45;
        color: var(--text-secondary, #cbd5e1);
        max-height: 88px;
        overflow-y: auto;
        flex-shrink: 0;
      }

      .pdf-passage-callout strong {
        color: var(--text, #f1f5f9);
      }

      .pdf-frame-wrap {
        flex: 1;
        min-height: 280px;
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid var(--border, #262f40);
        background-color: var(--bg-input, #10141c);
        display: flex;
        flex-direction: column;
      }

      .bmbl-pdf-frame {
        width: 100%;
        height: 100%;
        flex: 1;
        border: 0;
        display: block;
      }

      .bmbl-page-sheet {
        flex: 1;
        overflow-y: auto;
        padding: 18px 20px;
        display: flex;
        flex-direction: column;
        gap: 12px;
        background-color: var(--bg-input, #10141c);
      }

      .bmbl-page-sheet-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        padding-bottom: 10px;
        border-bottom: 1px solid var(--border, #262f40);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        color: var(--text-muted, #94a3b8);
        text-transform: uppercase;
      }

      .bmbl-page-sheet-body {
        margin: 0;
        white-space: pre-wrap;
        word-break: break-word;
        font-family: ui-serif, Georgia, Cambria, "Times New Roman", Times, serif;
        font-size: 0.84rem;
        line-height: 1.62;
        color: var(--text, #f1f5f9);
      }

      .bmbl-page-highlight {
        background-color: var(--teal-subtle, rgba(20, 212, 170, 0.18));
        border-bottom: 2px solid var(--teal, #14d4aa);
        color: var(--text, #f1f5f9);
        padding: 1px 2px;
        border-radius: 3px;
      }

      .publisher-footer {
        border-top: 1px solid var(--border-subtle, rgba(255, 255, 255, 0.08));
        padding-top: 10px;
        font-size: 0.69rem;
        line-height: 1.45;
        color: var(--text-muted, #94a3b8);
        flex-shrink: 0;
      }

      .publisher-footer a {
        color: var(--teal, #14d4aa);
        font-weight: 600;
        text-decoration: underline;
        text-underline-offset: 2px;
      }
    `,
  ];

  override connectedCallback() {
    super.connectedCallback();
    this.state?.addHost?.(this);
  }

  override disconnectedCallback() {
    this.state?.removeHost?.(this);
    super.disconnectedCallback();
  }

  private ensurePagesLoaded() {
    if (this.bmblPages || this.pagesLoadPromise ||
        typeof window === 'undefined' || typeof window.fetch !== 'function') {
      return;
    }
    this.isLoadingPages = true;
    this.pagesLoadPromise = window
                                .fetch(BMBL_PAGES_URL, {cache: 'no-cache'})
                                .then(async res => {
                                  if (!res.ok) return;
                                  const json = (await res.json()) as {
                                    pages?: string[];
                                  };
                                  if (Array.isArray(json.pages)) {
                                    this.bmblPages = json.pages;
                                  }
                                })
                                .catch(() => {})
                                .finally(() => {
                                  this.isLoadingPages = false;
                                  this.pagesLoadPromise = null;
                                });
  }

  protected override updated(_changed: PropertyValues<this>) {
    const biosafety = this.state?.biosafety;
    if (biosafety?.isDrawerOpen && biosafety.drawerTab === 'pdf' &&
        !this.useNativePdfEmbed) {
      this.ensurePagesLoaded();
    }
    if (!biosafety?.isDrawerOpen || biosafety.drawerTab !== 'sources' ||
        !biosafety.highlightedSourceNumber) {
      this.lastScrolledHighlightKey = '';
      return;
    }
    const key =
        `${biosafety.selectedMessageIndex}:${biosafety.highlightedSourceNumber}`;
    if (key === this.lastScrolledHighlightKey) return;
    this.lastScrolledHighlightKey = key;

    const card = this.renderRoot.querySelector(
                     `[data-source-card="${biosafety.highlightedSourceNumber}"]`) as
        HTMLElement | null;
    card?.scrollIntoView?.({behavior: 'smooth', block: 'nearest'});
  }

  private handleClose() {
    this.dispatchEvent(
        new CustomEvent('close', {bubbles: true, composed: true}));
  }

  private getSelectedTurnContext(): {
    question: string;
    answerText: string;
    sources: RetrievedGuidelinePassage[];
  }|null {
    const biosafety = this.state?.biosafety;
    const messages = this.state?.chatSession?.messages ?? [];
    const idx = biosafety?.selectedMessageIndex;
    if (idx === null || idx === undefined || idx < 0 || idx >= messages.length) {
      return null;
    }
    const msg = messages[idx];
    if (!msg || !msg.biosafetySources?.length) return null;
    const prevUser = idx > 0 && messages[idx - 1]?.role === 'user' ?
        messages[idx - 1]!.text :
        '';
    return {
      question: prevUser,
      answerText: msg.text,
      sources: msg.biosafetySources,
    };
  }

  private filterCorpusPassages(
      passages: readonly BmblPassageRecord[], query: string):
      BmblPassageRecord[] {
    const trimmed = query.trim().toLowerCase();
    if (!trimmed) return passages.slice(0, 30);
    const terms = trimmed.split(/\s+/).filter(Boolean);
    const matched: BmblPassageRecord[] = [];
    for (const p of passages) {
      const hay =
          `${p.sectionTitle} p.${p.pageNumber} page ${p.pageNumber} ${p.content}`
              .toLowerCase();
      if (terms.every(t => hay.includes(t))) {
        matched.push(p);
        if (matched.length >= 40) break;
      }
    }
    return matched;
  }

  private renderSourcesTab() {
    const biosafety = this.state?.biosafety;
    if (!biosafety) return nothing;

    const turnCtx = this.getSelectedTurnContext();
    if (turnCtx) {
      const cited = extractCitedSourceNumbers(
          turnCtx.answerText, turnCtx.sources.length);
      return html`
        <div class="drawer-body">
          <div class="context-bar">
            <div class="context-bar-top">
              <span class="engine-tag">${biosafety.retrievalModeLabel}</span>
              <button
                type="button"
                class="btn-link-inline"
                @click=${() => biosafety.openAllCorpusSources()}
              >Browse all ${biosafety.passages.length || 697} BMBL passages</button>
            </div>
            ${turnCtx.question ? html`
              <div class="context-question">${turnCtx.question}</div>
            ` : nothing}
          </div>

          ${turnCtx.sources.map((src) => {
            const isCited = cited.has(src.sourceNumber);
            const isHighlighted =
                biosafety.highlightedSourceNumber === src.sourceNumber;
            return html`
              <article
                class="source-card ${isHighlighted ? 'highlighted' : ''}"
                data-source-card=${src.sourceNumber}
              >
                <div class="source-card-header">
                  <div class="source-title-wrap">
                    <span class="source-num-badge">[${src.sourceNumber}]</span>
                    <div class="source-heading-text">
                      <span class="source-section-title">${src.sectionTitle}</span>
                      <span class="source-page-meta">
                        Printed Page ${src.pageNumber} · PDF Page ${src.pdfPage}
                      </span>
                    </div>
                  </div>
                </div>

                <div class="source-tags-row">
                  ${isCited ? html`
                    <span class="tag-cited">✓ Cited in answer</span>
                  ` : nothing}
                  <span class="tag-score">${src.matchScore}% match</span>
                </div>

                <div class="source-excerpt">${src.content}</div>

                <div class="source-actions">
                  <button
                    type="button"
                    class="btn-view-pdf"
                    @click=${() => {
                      biosafety.highlightedSourceNumber = src.sourceNumber;
                      biosafety.openPdfViewer(
                          src.pdfPage, src.pageNumber, src.sectionTitle);
                    }}
                  >
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                      <polyline points="14 2 14 8 20 8"></polyline>
                    </svg>
                    <span>View in PDF (Page ${src.pageNumber})</span>
                  </button>
                </div>
              </article>
            `;
          })}
        </div>
      `;
    }

    const filtered =
        this.filterCorpusPassages(biosafety.passages, biosafety.corpusFilterQuery);
    return html`
      <div class="drawer-body">
        <div class="corpus-search-box">
          <input
            id="bmbl-corpus-filter-input"
            type="text"
            class="corpus-search-input"
            placeholder="Search BMBL passages by section, page (e.g. page 37), or keyword…"
            aria-label="Filter CDC/NIH BMBL passages"
            .value=${biosafety.corpusFilterQuery}
            @input=${(e: Event) => {
              biosafety.setCorpusFilterQuery(
                  (e.target as HTMLInputElement).value);
            }}
          />
          <span class="corpus-count-note">
            ${biosafety.isCorpusLoading ?
                'Loading CDC/NIH BMBL 6th Edition passages…' :
                `Showing ${filtered.length} of ${biosafety.passages.length} indexed passages`}
          </span>
        </div>

        ${filtered.map(p => html`
          <article class="source-card">
            <div class="source-card-header">
              <div class="source-title-wrap">
                <span class="source-num-badge">p.${p.pageNumber}</span>
                <div class="source-heading-text">
                  <span class="source-section-title">${p.sectionTitle}</span>
                  <span class="source-page-meta">
                    Printed Page ${p.pageNumber} · PDF Page ${p.pdfPage}
                  </span>
                </div>
              </div>
            </div>
            <div class="source-excerpt">${p.content}</div>
            <div class="source-actions">
              <button
                type="button"
                class="btn-view-pdf"
                @click=${() => biosafety.openPdfViewer(
                    p.pdfPage, p.pageNumber, p.sectionTitle)}
              >View in PDF (Page ${p.pageNumber})</button>
            </div>
          </article>
        `)}
      </div>
    `;
  }

  private renderPageSheetContent(
      pdfPage: number, matchingPassage: RetrievedGuidelinePassage|null) {
    const rawPageText = this.bmblPages?.[pdfPage - 1];
    const fallbackPassages =
        this.state?.biosafety?.passages.filter(p => p.pdfPage === pdfPage) ??
        [];
    const text = rawPageText ??
        (fallbackPassages.length > 0 ?
             fallbackPassages.map(p => p.content).join('\n\n') :
             (this.isLoadingPages ? 'Loading BMBL page text…' :
                                    'Verbatim page text unavailable — click "Open PDF ↗" above to view the original PDF file.'));

    if (!matchingPassage) {
      return text;
    }

    const probe = matchingPassage.content.slice(0, 96).trim();
    const idx = probe.length >= 20 ? text.indexOf(probe) : -1;
    if (idx === -1) {
      return text;
    }
    const endIdx = Math.min(text.length, idx + matchingPassage.content.length);
    return html`${text.slice(0, idx)}<mark class="bmbl-page-highlight">${
        text.slice(idx, endIdx)}</mark>${text.slice(endIdx)}`;
  }

  private renderPdfTab() {
    const biosafety = this.state?.biosafety;
    if (!biosafety) return nothing;

    const pdfPage = biosafety.activePdfPage;
    const inferredPrinted =
        biosafety.activePrintedPage ?? (pdfPage >= 29 ? pdfPage - 28 : null);
    const pdfSrc = `${BMBL_PDF_URL}#page=${pdfPage}&view=FitH`;

    const turnCtx = this.getSelectedTurnContext();
    const matchingPassage =
        turnCtx?.sources.find(s => s.pdfPage === pdfPage) ?? null;
    const pageCaption =
        inferredPrinted && inferredPrinted > 0 && inferredPrinted <= 576 ?
        `BMBL Page ${inferredPrinted} (PDF ${pdfPage}/604)` :
        `PDF Page ${pdfPage} / 604`;

    return html`
      <div class="pdf-pane">
        <div class="pdf-toolbar">
          <div class="pdf-nav-group">
            <button
              type="button"
              class="btn-pdf-nav"
              ?disabled=${pdfPage <= 1}
              aria-label="Previous PDF page"
              @click=${() => biosafety.openPdfViewer(pdfPage - 1)}
            >← Prev</button>
            <input
              id="bmbl-pdf-page-input"
              type="number"
              min="1"
              max="604"
              class="pdf-page-input"
              aria-label="PDF page number"
              .value=${String(pdfPage)}
              @change=${(e: Event) => {
                const val = Number((e.target as HTMLInputElement).value);
                if (Number.isFinite(val)) {
                  biosafety.openPdfViewer(val);
                }
              }}
            />
            <button
              type="button"
              class="btn-pdf-nav"
              ?disabled=${pdfPage >= 604}
              aria-label="Next PDF page"
              @click=${() => biosafety.openPdfViewer(pdfPage + 1)}
            >Next →</button>
          </div>

          <span class="pdf-page-caption">${pageCaption}</span>

          <div class="pdf-nav-group">
            ${supportsInlinePdfIframe() ? html`
              <button
                type="button"
                class="btn-pdf-nav"
                @click=${() => {
                  this.useNativePdfEmbed = !this.useNativePdfEmbed;
                  if (!this.useNativePdfEmbed) this.ensurePagesLoaded();
                }}
              >${this.useNativePdfEmbed ? 'Text Sheet' : 'Embed PDF'}</button>
            ` : nothing}
            <a
              class="pdf-external-link"
              href=${pdfSrc}
              target="_blank"
              rel="noopener noreferrer"
            >Open PDF ↗</a>
          </div>
        </div>

        ${matchingPassage ? html`
          <div class="pdf-passage-callout">
            <strong>[${matchingPassage.sourceNumber}] ${matchingPassage.sectionTitle} (Page ${matchingPassage.pageNumber}):</strong>
            “${matchingPassage.snippet}”
          </div>
        ` : nothing}

        <div class="pdf-frame-wrap" data-pdf-src=${pdfSrc}>
          ${this.useNativePdfEmbed ? html`
            <iframe
              key=${`pdf-${pdfPage}`}
              class="bmbl-pdf-frame"
              src=${pdfSrc}
              title="CDC/NIH Biosafety in Microbiological and Biomedical Laboratories (6th Edition) PDF"
            ></iframe>
          ` : html`
            <div class="bmbl-page-sheet" role="document" aria-label="Verbatim CDC/NIH BMBL page text">
              <div class="bmbl-page-sheet-header">
                <span>CDC/NIH BMBL · 6th Edition (2020)</span>
                <span>${pageCaption}</span>
              </div>
              <pre class="bmbl-page-sheet-body">${
                  this.renderPageSheetContent(pdfPage, matchingPassage)}</pre>
            </div>
          `}
        </div>
      </div>
    `;
  }

  override render() {
    const biosafety = this.state?.biosafety;
    const activeTab = biosafety?.drawerTab ?? 'sources';
    const turnCtx = this.getSelectedTurnContext();
    const sourceCountLabel = turnCtx ?
        ` (${turnCtx.sources.length})` :
        (biosafety?.passages.length ? ` (${biosafety.passages.length})` : '');

    return html`
      <div class="drawer-header">
        <div class="drawer-title-group">
          <h2 class="section-title">${BMBL_SHORT_TITLE} Reference</h2>
          <span class="drawer-subtitle">100% offline reference verification</span>
        </div>
        <button
          id="btn-close-biosafety-drawer"
          type="button"
          class="btn-dismiss"
          @click=${this.handleClose}
        >Done</button>
      </div>

      <div class="tab-bar" role="tablist" aria-label="Reference verification views">
        <button
          id="tab-biosafety-sources"
          type="button"
          role="tab"
          aria-selected=${activeTab === 'sources' ? 'true' : 'false'}
          class="tab-btn ${activeTab === 'sources' ? 'active' : ''}"
          @click=${() => biosafety?.setDrawerTab('sources')}
        >Evidence Sources${sourceCountLabel}</button>
        <button
          id="tab-biosafety-pdf"
          type="button"
          role="tab"
          aria-selected=${activeTab === 'pdf' ? 'true' : 'false'}
          class="tab-btn ${activeTab === 'pdf' ? 'active' : ''}"
          @click=${() => biosafety?.setDrawerTab('pdf')}
        >BMBL PDF Viewer</button>
      </div>

      ${activeTab === 'pdf' ? this.renderPdfTab() : this.renderSourcesTab()}

      <div class="publisher-footer">
        ${BMBL_PUBLISHER_NOTICE}
        <a href=${BMBL_CDC_WEBSITE_URL} target="_blank" rel="noopener noreferrer">CDC BMBL Portal</a>
      </div>
    `;
  }
}

declare global {
  interface HTMLElementTagNameMap {
    'litert-biosafety-drawer': LitertBiosafetyDrawer;
  }
}
