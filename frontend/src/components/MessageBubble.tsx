"use client";

import { useState } from "react";
import {
  AlertTriangle,
  Calculator,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  FileText,
  Image as ImageIcon,
  Loader2,
  Sigma,
  Table2,
  Terminal,
} from "lucide-react";
import type { ChatMessageUI, RichSourceCitation } from "@/lib/types";
import { BrandIcon } from "./BrandIcon";
import { MarkdownRenderer } from "./MarkdownRenderer";

interface MessageBubbleProps {
  message: ChatMessageUI;
  activeSourceKey: string | null;
  onSelectSource: (source: RichSourceCitation, allSources: RichSourceCitation[]) => void;
}

export function getSourceKey(source: RichSourceCitation): string {
  return `${source.type}:${source.page}:${source.label || source.section}:${source.chunk_id || ""}`;
}

function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "0ms";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

function SourceIcon({ type }: { type: RichSourceCitation["type"] }) {
  switch (type) {
    case "table":
      return <Table2 className="h-3.5 w-3.5 text-[var(--accent-blue)]" />;
    case "figure":
      return <ImageIcon className="h-3.5 w-3.5 text-[var(--accent-amber)]" />;
    case "formula":
      return <Sigma className="h-3.5 w-3.5 text-[var(--accent-emerald)]" />;
    default:
      return <FileText className="h-3.5 w-3.5 text-[var(--ink-muted)]" />;
  }
}

export function MessageBubble({
  message,
  activeSourceKey,
  onSelectSource,
}: MessageBubbleProps) {
  const [workingOpen, setWorkingOpen] = useState(
    () => message.math_trace.length > 0
  );
  const [copied, setCopied] = useState(false);

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm border border-[var(--border-subtle)] bg-[var(--surface-user-bubble)] px-4 py-2.5 text-[15px] leading-relaxed text-[var(--ink-primary)] sm:max-w-[75%]">
          <p className="whitespace-pre-wrap">{message.content}</p>
        </div>
      </div>
    );
  }

  const hasMath = message.math_trace.length > 0;
  const hasWorkingDetails =
    hasMath ||
    message.sources.length > 0 ||
    (message.metrics !== null && message.metrics.retrieval_ms > 0);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <article className="w-full space-y-3">
      {/* Assistant Header Row */}
      <div className="flex items-center gap-2.5 text-xs text-[var(--ink-muted)]">
        <span className="flex h-6 w-6 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] text-[var(--accent-amber)]">
          <BrandIcon variant="mark" className="h-4 w-4" />
        </span>
        <span className="font-medium text-[var(--ink-secondary)]">
          NidusLab · ML Essentials
        </span>
        {message.isStreaming && message.statusMessage && (
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] px-2.5 py-0.5 text-[11px] text-[var(--ink-secondary)]">
            <Loader2 className="h-3 w-3 animate-spin text-[var(--accent-amber)]" />
            <span>{message.statusMessage}</span>
          </span>
        )}
      </div>

      {/* Collapsible "Python Math & Retrieval" Working Pill */}
      {hasWorkingDetails && (
        <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)]">
          <button
            type="button"
            onClick={() => setWorkingOpen((prev) => !prev)}
            aria-expanded={workingOpen}
            className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs transition-colors hover:bg-[var(--surface-page)]"
          >
            <span className="flex min-w-0 items-center gap-2">
              {hasMath ? (
                <Calculator className="h-3.5 w-3.5 shrink-0 text-[var(--accent-emerald)]" />
              ) : (
                <Terminal className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
              )}
              <span className="font-medium text-[var(--ink-primary)]">
                Python Math &amp; Retrieval
              </span>
              <span className="truncate font-mono text-[11px] text-[var(--ink-muted)]">
                {hasMath
                  ? message.math_trace.length === 1
                    ? `${message.math_trace[0].expression} = ${
                        message.math_trace[0].formatted_result ||
                        String(message.math_trace[0].result ?? "")
                      }`
                    : `${message.math_trace.length} verified calculations`
                  : `${message.sources.length} ${
                      message.sources.length === 1 ? "source" : "sources"
                    }`}
                {message.metrics && message.metrics.retrieval_ms > 0
                  ? ` · ${Math.round(message.metrics.retrieval_ms)}ms retrieval`
                  : ""}
              </span>
            </span>
            {workingOpen ? (
              <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
            )}
          </button>

          {workingOpen && (
            <div className="space-y-2.5 border-t border-[var(--border-subtle)] bg-[var(--surface-code)] px-3.5 py-3 text-xs">
              {hasMath ? (
                <div className="space-y-2">
                  {message.math_trace.map((entry, idx) => (
                    <div
                      key={`${entry.expression}-${idx}`}
                      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] p-2.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono text-[11px] font-medium text-[var(--accent-emerald)]">
                          calculate_python #{idx + 1}
                        </span>
                        <span
                          className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-medium ${
                            entry.ok
                              ? "bg-[var(--accent-emerald-soft)] text-[var(--accent-emerald)]"
                              : "bg-[var(--accent-danger-soft)] text-[var(--accent-danger)]"
                          }`}
                        >
                          {entry.ok ? "Deterministic OK" : "Eval Error"}
                        </span>
                      </div>

                      <div className="mt-1.5 overflow-x-auto rounded bg-[var(--surface-code)] px-2.5 py-1.5 font-mono text-[12px] text-[var(--ink-primary)]">
                        <code>
                          {entry.expression} = {entry.formatted_result || String(entry.result ?? "")}
                        </code>
                      </div>

                      {entry.working && (
                        <p className="mt-1.5 font-mono text-[11px] leading-relaxed text-[var(--ink-secondary)]">
                          {entry.working}
                        </p>
                      )}

                      {entry.unit_note && (
                        <p className="mt-1 text-[11px] text-[var(--ink-muted)]">
                          Unit note: {entry.unit_note}
                        </p>
                      )}

                      {entry.error && (
                        <p className="mt-1 text-[11px] text-[var(--accent-danger)]">
                          {entry.error}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-[11px] text-[var(--ink-secondary)]">
                  No arithmetic tool call needed. Grounded strictly via hybrid FAISS + BM25 retrieval and cross-encoder reranking.
                </p>
              )}

              {message.sources.length > 0 && (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-[var(--border-subtle)] pt-2 font-mono text-[11px] text-[var(--ink-muted)]">
                  <span>Cited evidence: {message.sources.length}</span>
                  {message.metrics && message.metrics.retrieval_ms > 0 && (
                    <span>Hybrid + rerank: {Math.round(message.metrics.retrieval_ms)}ms</span>
                  )}
                  {message.metrics?.model && (
                    <span>Model: {message.metrics.model}</span>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Answer Content */}
      <div className="pl-0.5">
        {message.errorMessage ? (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-xl border border-[var(--accent-danger)]/35 bg-[var(--accent-danger-soft)] px-3.5 py-3 text-sm text-[var(--accent-danger)]"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <p className="font-medium">Unable to complete response</p>
              <p className="mt-0.5 text-xs opacity-90">{message.errorMessage}</p>
            </div>
          </div>
        ) : message.content ? (
          <MarkdownRenderer
            content={message.content}
            isStreaming={Boolean(message.isStreaming)}
          />
        ) : message.isStreaming ? (
          <div className="flex items-center gap-2 py-2 text-sm text-[var(--ink-muted)]">
            <Loader2 className="h-4 w-4 animate-spin text-[var(--accent-amber)]" />
            <span>{message.statusMessage || "Reading textbook passages..."}</span>
          </div>
        ) : null}
      </div>

      {/* Clickable Citation Chips */}
      {!message.isStreaming && message.sources.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          {message.sources.map((src, idx) => {
            const key = getSourceKey(src);
            const isSelected = activeSourceKey === key;
            const title = src.label || src.section || `Page ${src.page}`;
            const hasVisual = src.type === "figure" || src.type === "table";

            return (
              <button
                key={`${key}-${idx}`}
                type="button"
                onClick={() => onSelectSource(src, message.sources)}
                title={`Inspect ${title} (PDF page ${src.page})`}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
                  isSelected
                    ? "border-[var(--accent-amber)] bg-[var(--accent-amber-soft)] text-[var(--ink-primary)]"
                    : hasVisual
                    ? "border-[var(--border-strong)] bg-[var(--surface-card)] text-[var(--ink-primary)] hover:border-[var(--accent-amber)]/70 hover:bg-[var(--surface-sidebar)]"
                    : "border-[var(--border-subtle)] bg-[var(--surface-card)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <SourceIcon type={src.type} />
                <span className="max-w-[200px] truncate">{title}</span>
                <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                  · p. {src.page}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Out-of-book / Empty Citations Badge */}
      {!message.isStreaming &&
        !message.errorMessage &&
        message.content &&
        message.sources.length === 0 && (
          <p className="text-[11px] text-[var(--ink-muted)]">
            No textbook citations attached (out of book scope).
          </p>
        )}

      {/* Latency / Token / $0.00 Telemetry Footer + Copy */}
      {!message.isStreaming && !message.errorMessage && message.content && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)]/70 pt-2 text-[11px] text-[var(--ink-muted)]">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono">
            {message.metrics ? (
              <>
                <span>Retrieval {Math.round(message.metrics.retrieval_ms)}ms</span>
                <span aria-hidden="true">·</span>
                <span>Total {formatDuration(message.metrics.latency_ms)}</span>
                <span aria-hidden="true">·</span>
                <span>
                  {message.metrics.total_tokens.toLocaleString()} tokens
                </span>
                <span aria-hidden="true">·</span>
                <span className="text-[var(--accent-emerald)]">
                  ${(message.metrics.cost_usd ?? 0).toFixed(2)} (Gemini Free Tier)
                </span>
                {message.metrics.model && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>{message.metrics.model}</span>
                  </>
                )}
              </>
            ) : (
              <span>Grounded in Machine_Learning_Essentials.pdf</span>
            )}
          </div>

          <button
            type="button"
            onClick={() => void handleCopy()}
            title="Copy answer"
            aria-label="Copy answer to clipboard"
            className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-elevated)] hover:text-[var(--ink-primary)]"
          >
            {copied ? (
              <>
                <Check className="h-3 w-3 text-[var(--accent-emerald)]" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3 w-3" />
                <span>Copy</span>
              </>
            )}
          </button>
        </div>
      )}
    </article>
  );
}
