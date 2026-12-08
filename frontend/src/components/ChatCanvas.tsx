"use client";

import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  BookOpen,
  PanelLeftOpen,
  PanelRightOpen,
  Square,
} from "lucide-react";
import { BOOK_META, STARTER_PROMPTS } from "@/lib/starters";
import type {
  ChatMessageUI,
  HealthResponse,
  RichSourceCitation,
  StarterPrompt,
} from "@/lib/types";
import { MessageBubble } from "./MessageBubble";
import { ThemeToggle } from "./ThemeToggle";

interface ChatCanvasProps {
  sessionTitle: string | null;
  messages: ChatMessageUI[];
  isStreaming: boolean;
  sidebarOpen: boolean;
  inspectorOpen: boolean;
  inspectorBadgeCount: number;
  activeSourceKey: string | null;
  health: HealthResponse | null;
  onOpenSidebar: () => void;
  onOpenMobileSidebar: () => void;
  onToggleInspector: () => void;
  onSendMessage: (question: string) => void;
  onStopStreaming: () => void;
  onSelectSource: (
    source: RichSourceCitation,
    allSources: RichSourceCitation[]
  ) => void;
}

const MAX_QUESTION_LEN = 2000;

function categoryPillClass(category: StarterPrompt["category"]): string {
  switch (category) {
    case "Table":
      return "bg-[var(--accent-blue-soft)] text-[var(--accent-blue)]";
    case "Figure":
      return "bg-[var(--accent-amber-soft)] text-[var(--accent-amber)]";
    case "Calculation":
      return "bg-[var(--accent-emerald-soft)] text-[var(--accent-emerald)]";
    case "False Premise":
      return "bg-[var(--accent-danger-soft)] text-[var(--accent-danger)]";
    default:
      return "bg-[var(--surface-elevated)] text-[var(--ink-secondary)]";
  }
}

export function ChatCanvas({
  sessionTitle,
  messages,
  isStreaming,
  sidebarOpen,
  inspectorOpen,
  inspectorBadgeCount,
  activeSourceKey,
  health,
  onOpenSidebar,
  onOpenMobileSidebar,
  onToggleInspector,
  onSendMessage,
  onStopStreaming,
  onSelectSource,
}: ChatCanvasProps) {
  const [input, setInput] = useState("");
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const shouldAutoScrollRef = useRef(true);

  const handleScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    shouldAutoScrollRef.current = distanceFromBottom < 110;
  };

  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el || !shouldAutoScrollRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [messages]);

  // Auto-resize composer textarea cleanly
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 180)}px`;
  }, [input]);

  const submitCurrent = () => {
    const trimmed = input.trim();
    if (!trimmed || isStreaming || trimmed.length > MAX_QUESTION_LEN) return;
    shouldAutoScrollRef.current = true;
    setInput("");
    onSendMessage(trimmed);
  };

  const handleStarterClick = (prompt: StarterPrompt) => {
    if (isStreaming) return;
    shouldAutoScrollRef.current = true;
    onSendMessage(prompt.question);
  };

  const overLimit = input.length > MAX_QUESTION_LEN;

  return (
    <section className="flex min-w-0 flex-1 flex-col bg-[var(--surface-page)]">
      {/* Compact Editorial Top Bar */}
      <header className="flex h-13 shrink-0 items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--surface-page)]/90 px-4 backdrop-blur-xs">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            title="Open sidebar"
            aria-label="Open conversation sidebar"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] lg:hidden"
          >
            <PanelLeftOpen className="h-4 w-4" />
          </button>

          {!sidebarOpen && (
            <button
              type="button"
              onClick={onOpenSidebar}
              title="Open sidebar"
              aria-label="Open sidebar"
              className="hidden h-8 w-8 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] lg:inline-flex"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}

          <div className="flex min-w-0 items-center gap-2">
            <h1 className="truncate text-sm font-semibold text-[var(--ink-primary)]">
              {sessionTitle || BOOK_META.title}
            </h1>
            {health && (
              <span
                title={
                  health.status === "ok"
                    ? `${health.chunk_count} indexed chunks · ${health.primary_model}`
                    : "Backend degraded"
                }
                className="hidden items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-card)] px-2 py-0.5 font-mono text-[10px] text-[var(--ink-muted)] sm:inline-flex"
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    health.status === "ok"
                      ? "bg-[var(--accent-emerald)]"
                      : "bg-[var(--accent-amber)]"
                  }`}
                />
                <span>{health.chunk_count} chunks</span>
              </span>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <ThemeToggle />

          <button
            type="button"
            onClick={onToggleInspector}
            aria-pressed={inspectorOpen}
            title={
              inspectorOpen
                ? "Hide Visual Source Inspector"
                : "Open Visual Source Inspector"
            }
            className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-colors ${
              inspectorOpen
                ? "border-[var(--accent-amber)] bg-[var(--accent-amber-soft)] text-[var(--ink-primary)]"
                : "border-[var(--border-subtle)] bg-[var(--surface-card)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <PanelRightOpen className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Inspector</span>
            {inspectorBadgeCount > 0 && (
              <span className="rounded-full bg-[var(--surface-elevated)] px-1.5 py-0.5 font-mono text-[10px] leading-none text-[var(--ink-primary)]">
                {inspectorBadgeCount}
              </span>
            )}
          </button>
        </div>
      </header>

      {/* Main Scrollable Canvas */}
      <div
        ref={scrollContainerRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto px-4 py-6 sm:px-6"
      >
        {messages.length === 0 ? (
          /* Zero-State Editorial Welcome View */
          <div className="mx-auto flex min-h-full max-w-[740px] flex-col justify-center py-6">
            <div className="space-y-3">
              <div className="inline-flex items-center gap-2 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-card)] px-3 py-1 text-xs text-[var(--ink-secondary)]">
                <BookOpen className="h-3.5 w-3.5 text-[var(--accent-amber)]" />
                <span>
                  {BOOK_META.title} · {BOOK_META.pages} pages ·{" "}
                  {BOOK_META.tables} tables · {BOOK_META.figures} figures
                </span>
              </div>

              <h2 className="font-serif text-3xl font-semibold tracking-tight text-[var(--ink-primary)] sm:text-[34px]">
                Read, verify, and calculate directly from the textbook.
              </h2>

              <p className="max-w-2xl text-sm leading-relaxed text-[var(--ink-secondary)]">
                Every answer is strictly grounded in{" "}
                <code className="rounded border border-[var(--border-subtle)] bg-[var(--surface-card)] px-1.5 py-0.5 font-mono text-xs text-[var(--ink-primary)]">
                  Machine_Learning_Essentials.pdf
                </code>{" "}
                with exact PDF page citations, deterministic Python arithmetic,
                and side-by-side 300-DPI figure and table inspection.
              </p>
            </div>

            {/* 5 One-Click Starter Prompt Cards */}
            <div className="mt-8">
              <p className="mb-3 text-xs font-medium text-[var(--ink-muted)]">
                Try Mr. X&apos;s benchmark suite &amp; refusal guard
              </p>

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                {STARTER_PROMPTS.map((starter, index) => {
                  const isFeatured = index === 0;
                  const darkCardClass = isFeatured
                    ? "starter-card-featured"
                    : "starter-card-teal";

                  return (
                    <button
                      key={starter.id}
                      type="button"
                      disabled={isStreaming}
                      onClick={() => handleStarterClick(starter)}
                      className={`group flex flex-col justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3.5 text-left transition-all hover:border-[var(--border-strong)] hover:bg-[var(--surface-sidebar)]/60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-amber)] disabled:opacity-60 ${darkCardClass} ${
                        index === STARTER_PROMPTS.length - 1 ? "sm:col-span-2" : ""
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`rounded-md px-2 py-0.5 text-[11px] font-medium ${
                            isFeatured
                              ? `${categoryPillClass(starter.category)} dark:bg-white/15 dark:text-white`
                              : categoryPillClass(starter.category)
                          }`}
                        >
                          {starter.category}
                        </span>
                        <span
                          className={`font-mono text-[11px] transition-transform group-hover:translate-x-0.5 ${
                            isFeatured
                              ? "text-[var(--ink-muted)] dark:text-white/80"
                              : "text-[var(--ink-muted)]"
                          }`}
                        >
                          Ask →
                        </span>
                      </div>

                      <p
                        className={`mt-2 text-sm font-medium leading-snug ${
                          isFeatured
                            ? "text-[var(--ink-primary)] dark:text-white"
                            : "text-[var(--ink-primary)]"
                        }`}
                      >
                        {starter.question}
                      </p>

                      <p
                        className={`mt-1.5 text-xs ${
                          isFeatured
                            ? "text-[var(--ink-muted)] dark:text-white/75"
                            : "text-[var(--ink-muted)]"
                        }`}
                      >
                        {starter.hint}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        ) : (
          /* Active Conversation Stream */
          <div className="mx-auto max-w-[740px] space-y-7 pb-6">
            {messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                activeSourceKey={activeSourceKey}
                onSelectSource={onSelectSource}
              />
            ))}
          </div>
        )}
      </div>

      {/* Bottom Editorial Composer */}
      <div className="shrink-0 border-t border-[var(--border-subtle)] bg-[var(--surface-page)] px-4 pt-3 pb-3.5 sm:px-6">
        <div className="mx-auto max-w-[740px]">
          <div
            className={`flex items-end gap-2 rounded-2xl border bg-[var(--surface-card)] px-3.5 py-2.5 shadow-xs transition-colors ${
              overLimit
                ? "border-[var(--accent-danger)]"
                : "border-[var(--border-strong)] focus-within:border-[var(--accent-amber)]"
            }`}
          >
            <textarea
              id="chat-question-input"
              name="question"
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submitCurrent();
                }
              }}
              placeholder="Ask about tables, vector figures, equations, or worked examples..."
              aria-label="Ask a question about Machine Learning Essentials"
              className="max-h-[180px] min-h-[26px] flex-1 resize-none bg-transparent py-1 text-sm leading-relaxed text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none"
            />

            {isStreaming ? (
              <button
                type="button"
                onClick={onStopStreaming}
                title="Stop generating"
                aria-label="Stop generating"
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-[var(--accent-danger)] text-white transition-opacity hover:opacity-90"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="button"
                onClick={submitCurrent}
                disabled={!input.trim() || overLimit}
                title="Send question (Enter)"
                aria-label="Send question"
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--ink-primary)] text-[var(--surface-page)] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-35"
              >
                <ArrowUp className="h-4 w-4" />
              </button>
            )}
          </div>

          <div className="mt-1.5 flex items-center justify-between gap-2 px-1 text-[11px] text-[var(--ink-muted)]">
            <span>
              Strictly grounded in Machine_Learning_Essentials.pdf (pp. 1–48). Arithmetic runs in Python.
            </span>
            {input.length > 1400 && (
              <span
                className={`font-mono ${
                  overLimit ? "text-[var(--accent-danger)]" : ""
                }`}
              >
                {input.length}/{MAX_QUESTION_LEN}
              </span>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
