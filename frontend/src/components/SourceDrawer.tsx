"use client";

import { useState } from "react";
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileText,
  Image as ImageIcon,
  Loader2,
  RotateCcw,
  Sigma,
  Table2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { getPdfPageUrl, resolveBackendAssetUrl } from "@/lib/api";
import type { RichSourceCitation } from "@/lib/types";
import { getSourceKey } from "./MessageBubble";

export type InspectorTab = "visual" | "text" | "pdf";

interface SourceDrawerProps {
  open: boolean;
  sources: RichSourceCitation[];
  selectedSource: RichSourceCitation | null;
  activeTab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  onSelectSource: (source: RichSourceCitation) => void;
  onClose: () => void;
}

const ZOOM_STEPS = [0.75, 1, 1.25, 1.5, 2];

function ModalityBadge({ type }: { type: RichSourceCitation["type"] }) {
  const styles: Record<RichSourceCitation["type"], string> = {
    figure: "bg-[var(--accent-amber-soft)] text-[var(--accent-amber)]",
    table: "bg-[var(--accent-blue-soft)] text-[var(--accent-blue)]",
    formula: "bg-[var(--accent-emerald-soft)] text-[var(--accent-emerald)]",
    text: "bg-[var(--surface-elevated)] text-[var(--ink-secondary)]",
  };
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wide ${styles[type]}`}
    >
      {type}
    </span>
  );
}

export function SourceDrawer({
  open,
  sources,
  selectedSource,
  activeTab,
  onTabChange,
  onSelectSource,
  onClose,
}: SourceDrawerProps) {
  const activeKey = selectedSource ? getSourceKey(selectedSource) : "none";

  const [pageState, setPageState] = useState<{ key: string; page: number }>({
    key: activeKey,
    page: selectedSource?.page || 1,
  });
  const [zoomState, setZoomState] = useState<{ key: string; idx: number }>({
    key: activeKey,
    idx: 1,
  });
  const [assetStatus, setAssetStatus] = useState<{
    url: string;
    state: "loaded" | "error";
  } | null>(null);
  const [pdfStatus, setPdfStatus] = useState<{
    url: string;
    state: "loaded" | "error";
  } | null>(null);
  const [pdfRetryNonce, setPdfRetryNonce] = useState(0);

  const pdfPage =
    pageState.key === activeKey
      ? pageState.page
      : selectedSource?.page || 1;

  const zoomIdx = zoomState.key === activeKey ? zoomState.idx : 1;

  const setPdfPage = (updater: number | ((prev: number) => number)) => {
    setPageState((prev) => {
      const current =
        prev.key === activeKey ? prev.page : selectedSource?.page || 1;
      const next = typeof updater === "function" ? updater(current) : updater;
      return { key: activeKey, page: Math.max(1, Math.min(48, next)) };
    });
  };

  const setZoomIdx = (updater: number | ((prev: number) => number)) => {
    setZoomState((prev) => {
      const current = prev.key === activeKey ? prev.idx : 1;
      const next = typeof updater === "function" ? updater(current) : updater;
      return {
        key: activeKey,
        idx: Math.max(0, Math.min(ZOOM_STEPS.length - 1, next)),
      };
    });
  };

  const assetUrl = resolveBackendAssetUrl(selectedSource?.asset_url);
  const zoom = ZOOM_STEPS[zoomIdx] ?? 1;
  const pdfDpi = zoom >= 1.5 ? 200 : 150;
  const pdfImageUrl = `${getPdfPageUrl(pdfPage, pdfDpi)}${
    pdfRetryNonce > 0 ? `&r=${pdfRetryNonce}` : ""
  }`;

  const assetLoading = Boolean(assetUrl && assetStatus?.url !== assetUrl);
  const assetError = Boolean(
    assetUrl && assetStatus?.url === assetUrl && assetStatus.state === "error"
  );
  const pdfLoading = pdfStatus?.url !== pdfImageUrl;
  const pdfError =
    pdfStatus?.url === pdfImageUrl && pdfStatus.state === "error";

  const zoomOut = () => setZoomIdx((i) => Math.max(0, i - 1));
  const zoomIn = () =>
    setZoomIdx((i) => Math.min(ZOOM_STEPS.length - 1, i + 1));
  const resetZoom = () => setZoomIdx(1);

  const renderDrawerInner = (variant: "desktop" | "mobile") => (
    <aside
      aria-label="Visual source inspector"
      className="flex h-full w-full max-w-[440px] shrink-0 flex-col border-l border-[var(--border-subtle)] bg-[var(--surface-sidebar)] lg:w-[400px] xl:w-[440px]"
    >
      {/* Inspector Header */}
      <div className="flex items-start justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="truncate font-serif text-base font-semibold text-[var(--ink-primary)]">
              {selectedSource
                ? selectedSource.label || selectedSource.section || "Source Evidence"
                : "Visual Source Inspector"}
            </h2>
            {selectedSource && <ModalityBadge type={selectedSource.type} />}
          </div>
          <p className="mt-0.5 truncate text-xs text-[var(--ink-muted)]">
            {selectedSource
              ? `${selectedSource.section} · PDF page ${selectedSource.page} of 48`
              : "Browse cropped figures, tables, or any PDF page (1–48)"}
          </p>
        </div>

        <button
          type="button"
          onClick={onClose}
          title="Close inspector"
          aria-label="Close visual source inspector"
          className="rounded-lg p-1.5 text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-elevated)] hover:text-[var(--ink-primary)]"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Cited Sources Switcher (when multiple citations exist) */}
      {sources.length > 1 && (
        <div className="flex items-center gap-1.5 overflow-x-auto border-b border-[var(--border-subtle)] bg-[var(--surface-page)]/60 px-3.5 py-2">
          {sources.map((src, idx) => {
            const key = getSourceKey(src);
            const selected = key === activeKey;
            const chipLabel = src.label || `p. ${src.page}`;
            return (
              <button
                key={`${key}-${idx}`}
                type="button"
                onClick={() => onSelectSource(src)}
                className={`inline-flex shrink-0 items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                  selected
                    ? "border-[var(--accent-amber)] bg-[var(--accent-amber-soft)] text-[var(--ink-primary)]"
                    : "border-[var(--border-subtle)] bg-[var(--surface-card)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)]"
                }`}
              >
                {src.type === "table" ? (
                  <Table2 className="h-3 w-3 text-[var(--accent-blue)]" />
                ) : src.type === "figure" ? (
                  <ImageIcon className="h-3 w-3 text-[var(--accent-amber)]" />
                ) : src.type === "formula" ? (
                  <Sigma className="h-3 w-3 text-[var(--accent-emerald)]" />
                ) : (
                  <FileText className="h-3 w-3 text-[var(--ink-muted)]" />
                )}
                <span>{chipLabel}</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Three Clean Tabs */}
      <div
        role="tablist"
        aria-label="Inspector views"
        className="grid grid-cols-3 gap-1 border-b border-[var(--border-subtle)] px-3.5 py-2"
      >
        {(
          [
            { id: "visual", label: "Visual Asset" },
            { id: "text", label: "Source Text" },
            { id: "pdf", label: `PDF Page (${pdfPage})` },
          ] as Array<{ id: InspectorTab; label: string }>
        ).map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              onClick={() => onTabChange(tab.id)}
              className={`rounded-lg px-2 py-1.5 text-xs font-medium transition-colors ${
                isActive
                  ? "border border-[var(--border-strong)] bg-[var(--surface-card)] text-[var(--ink-primary)] shadow-2xs"
                  : "border border-transparent text-[var(--ink-secondary)] hover:bg-[var(--surface-elevated)] hover:text-[var(--ink-primary)]"
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab Body */}
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
        {/* TAB 1: Visual Asset (300-DPI Cropped Figure / Table PNG) */}
        {activeTab === "visual" && (
          <div className="flex min-h-0 flex-1 flex-col">
            {assetUrl ? (
              <>
                <div className="flex items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--surface-page)]/50 px-3.5 py-2 text-xs">
                  <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                    300-DPI Crop · {Math.round(zoom * 100)}%
                  </span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={zoomOut}
                      disabled={zoomIdx === 0}
                      aria-label="Zoom out"
                      className="rounded-md border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-40"
                    >
                      <ZoomOut className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={resetZoom}
                      aria-label="Reset zoom"
                      className="rounded-md border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={zoomIn}
                      disabled={zoomIdx === ZOOM_STEPS.length - 1}
                      aria-label="Zoom in"
                      className="rounded-md border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-40"
                    >
                      <ZoomIn className="h-3.5 w-3.5" />
                    </button>
                    <a
                      href={assetUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      title="Open PNG in new tab"
                      aria-label="Open visual asset in new tab"
                      className="ml-1 rounded-md border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  </div>
                </div>

                <div className="flex-1 overflow-auto p-4">
                  {/* Always render cropped textbook PNG on crisp white paper mat for legibility */}
                  <div className="relative mx-auto w-fit min-w-full rounded-xl border border-[var(--border-strong)] bg-white p-3 shadow-xs">
                    {assetLoading && !assetError && (
                      <div className="flex h-48 items-center justify-center gap-2 text-xs text-neutral-500">
                        <Loader2 className="h-4 w-4 animate-spin" />
                        <span>Loading 300-DPI asset...</span>
                      </div>
                    )}
                    {assetError ? (
                      <div className="py-10 text-center text-xs text-neutral-600">
                        <p>Could not load visual crop.</p>
                        <button
                          type="button"
                          onClick={() => onTabChange("pdf")}
                          className="mt-2 rounded-lg border border-neutral-300 px-2.5 py-1 font-medium text-neutral-800 hover:bg-neutral-100"
                        >
                          View Full PDF Page {pdfPage}
                        </button>
                      </div>
                    ) : (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={assetUrl}
                        alt={
                          selectedSource?.label
                            ? `${selectedSource.label} from Machine Learning Essentials (PDF page ${selectedSource.page})`
                            : "Cropped textbook figure or table"
                        }
                        onLoad={() =>
                          setAssetStatus({ url: assetUrl, state: "loaded" })
                        }
                        onError={() =>
                          setAssetStatus({ url: assetUrl, state: "error" })
                        }
                        style={{
                          width: `${Math.round(zoom * 100)}%`,
                          maxWidth: "none",
                        }}
                        className={`block h-auto rounded transition-opacity ${
                          assetLoading ? "h-0 overflow-hidden opacity-0" : "opacity-100"
                        }`}
                      />
                    )}
                  </div>

                  {selectedSource?.snippet && (
                    <div className="mt-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3 text-xs leading-relaxed text-[var(--ink-secondary)]">
                      <p className="mb-1 font-medium text-[var(--ink-primary)]">
                        Indexed Visual Context
                      </p>
                      <p>{selectedSource.snippet}</p>
                    </div>
                  )}
                </div>
              </>
            ) : (
              <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
                <BookOpen className="h-7 w-7 text-[var(--ink-muted)] opacity-60" />
                <p className="mt-3 text-sm font-medium text-[var(--ink-primary)]">
                  {selectedSource
                    ? "Text / Formula Citation"
                    : "No Figure or Table Selected Yet"}
                </p>
                <p className="mt-1 max-w-xs text-xs leading-relaxed text-[var(--ink-secondary)]">
                  {selectedSource
                    ? "This citation comes from textbook prose or equations rather than a cropped figure/table. You can inspect its verbatim text or full PDF page."
                    : "Ask a question referencing any of the 15 tables or 18 vector figures, and the cropped 300-DPI asset will open here automatically."}
                </p>
                <div className="mt-4 flex items-center gap-2">
                  {selectedSource && (
                    <button
                      type="button"
                      onClick={() => onTabChange("text")}
                      className="rounded-lg border border-[var(--border-strong)] bg-[var(--surface-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--surface-page)]"
                    >
                      Read Source Text
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => onTabChange("pdf")}
                    className="rounded-lg border border-[var(--accent-amber)]/60 bg-[var(--accent-amber-soft)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:opacity-90"
                  >
                    Open PDF Page {pdfPage}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 2: Source Text (Verbatim Chunk + Metadata) */}
        {activeTab === "text" && (
          <div className="flex-1 overflow-y-auto p-4">
            {selectedSource ? (
              <div className="space-y-3">
                <dl className="grid grid-cols-2 gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3 text-xs">
                  <div>
                    <dt className="text-[11px] text-[var(--ink-muted)]">Section</dt>
                    <dd className="mt-0.5 font-medium text-[var(--ink-primary)]">
                      {selectedSource.section || "—"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[11px] text-[var(--ink-muted)]">PDF Page</dt>
                    <dd className="mt-0.5 font-mono font-medium text-[var(--ink-primary)]">
                      {selectedSource.page} / 48
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[11px] text-[var(--ink-muted)]">Label</dt>
                    <dd className="mt-0.5 font-mono text-[var(--ink-primary)]">
                      {selectedSource.label || "(prose)"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[11px] text-[var(--ink-muted)]">
                      Rerank Score
                    </dt>
                    <dd className="mt-0.5 font-mono text-[var(--ink-primary)]">
                      {typeof selectedSource.rerank_score === "number"
                        ? selectedSource.rerank_score.toFixed(3)
                        : "—"}
                    </dd>
                  </div>
                </dl>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-4">
                  <div className="mb-2 flex items-center justify-between text-[11px] text-[var(--ink-muted)]">
                    <span className="font-medium text-[var(--ink-secondary)]">
                      Verbatim Retrieved Excerpt
                    </span>
                    {selectedSource.chunk_id && (
                      <span className="font-mono">{selectedSource.chunk_id}</span>
                    )}
                  </div>
                  <p className="whitespace-pre-wrap text-sm leading-relaxed text-[var(--ink-primary)]">
                    {selectedSource.snippet ||
                      "No excerpt snippet stored for this citation. Switch to the Full PDF Page tab to inspect the original page."}
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => onTabChange("pdf")}
                  className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--surface-card)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] transition-colors hover:bg-[var(--surface-page)]"
                >
                  <BookOpen className="h-3.5 w-3.5 text-[var(--accent-amber)]" />
                  <span>Inspect Full PDF Page {selectedSource.page}</span>
                </button>
              </div>
            ) : (
              <div className="py-12 text-center text-xs text-[var(--ink-muted)]">
                Select any citation chip in an answer to inspect its retrieved
                text and relevance score.
              </div>
            )}
          </div>
        )}

        {/* TAB 3: Full PDF Page (1..48) with Navigation & Zoom */}
        {activeTab === "pdf" && (
          <div className="flex min-h-0 flex-1 flex-col">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--surface-page)]/50 px-3.5 py-2 text-xs">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setPdfPage((p) => Math.max(1, p - 1))}
                  disabled={pdfPage <= 1}
                  aria-label="Previous PDF page"
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <div className="flex items-center gap-1 px-1 font-mono text-[11px]">
                  <span className="text-[var(--ink-muted)]">p.</span>
                  <input
                    id={`pdf-page-number-${variant}`}
                    name="pdfPage"
                    type="number"
                    min={1}
                    max={48}
                    value={pdfPage}
                    onChange={(e) => {
                      const val = Number.parseInt(e.target.value, 10);
                      if (!Number.isNaN(val)) {
                        setPdfPage(Math.max(1, Math.min(48, val)));
                      }
                    }}
                    aria-label="PDF page number"
                    className="w-11 rounded border border-[var(--border-subtle)] bg-[var(--surface-card)] px-1 py-0.5 text-center text-[var(--ink-primary)] focus:border-[var(--accent-amber)] focus:outline-none"
                  />
                  <span className="text-[var(--ink-muted)]">/ 48</span>
                </div>
                <button
                  type="button"
                  onClick={() => setPdfPage((p) => Math.min(48, p + 1))}
                  disabled={pdfPage >= 48}
                  aria-label="Next PDF page"
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-40"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>

              <div className="flex items-center gap-1">
                {selectedSource && selectedSource.page !== pdfPage && (
                  <button
                    type="button"
                    onClick={() => setPdfPage(selectedSource.page)}
                    className="mr-1 rounded-md border border-[var(--accent-amber)]/50 bg-[var(--accent-amber-soft)] px-2 py-0.5 font-mono text-[10px] text-[var(--ink-primary)]"
                  >
                    Cited p.{selectedSource.page}
                  </button>
                )}
                <button
                  type="button"
                  onClick={zoomOut}
                  disabled={zoomIdx === 0}
                  aria-label="Zoom out PDF page"
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-40"
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <span className="w-10 text-center font-mono text-[10px] text-[var(--ink-muted)]">
                  {Math.round(zoom * 100)}%
                </span>
                <button
                  type="button"
                  onClick={zoomIn}
                  disabled={zoomIdx === ZOOM_STEPS.length - 1}
                  aria-label="Zoom in PDF page"
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-40"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-auto p-4">
              <div className="relative mx-auto w-fit min-w-full rounded-xl border border-[var(--border-strong)] bg-white p-2 shadow-sm">
                {pdfLoading && !pdfError && (
                  <div className="flex h-80 items-center justify-center gap-2 text-xs text-neutral-500">
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Rendering PDF page {pdfPage}...</span>
                  </div>
                )}
                {pdfError ? (
                  <div className="py-12 text-center text-xs text-neutral-600">
                    <p>Unable to render PDF page {pdfPage}.</p>
                    <button
                      type="button"
                      onClick={() => {
                        setPdfStatus(null);
                        setPdfRetryNonce((n) => n + 1);
                      }}
                      className="mt-2 rounded-lg border border-neutral-300 px-2.5 py-1 font-medium text-neutral-800 hover:bg-neutral-100"
                    >
                      Retry
                    </button>
                  </div>
                ) : (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={pdfImageUrl}
                    alt={`Machine Learning Essentials — PDF page ${pdfPage} of 48`}
                    onLoad={() =>
                      setPdfStatus({ url: pdfImageUrl, state: "loaded" })
                    }
                    onError={() =>
                      setPdfStatus({ url: pdfImageUrl, state: "error" })
                    }
                    style={{
                      width: `${Math.round(zoom * 100)}%`,
                      maxWidth: "none",
                    }}
                    className={`block h-auto rounded transition-opacity ${
                      pdfLoading ? "h-0 overflow-hidden opacity-0" : "opacity-100"
                    }`}
                  />
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop right pane */}
      {open && <div className="hidden h-full lg:flex">{renderDrawerInner("desktop")}</div>}

      {/* Mobile / tablet slide-over */}
      {open && (
        <div
          className="fixed inset-0 z-40 flex justify-end lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Visual source inspector"
        >
          <div
            className="fixed inset-0 bg-black/40 backdrop-blur-[1px]"
            onClick={onClose}
          />
          <div className="relative z-10 flex h-full w-full justify-end">
            {renderDrawerInner("mobile")}
          </div>
        </div>
      )}
    </>
  );
}
