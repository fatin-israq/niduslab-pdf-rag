"use client";

import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type { User } from "@supabase/supabase-js";
import {
  ArrowUp,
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
import { BrandIcon } from "./BrandIcon";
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
  user: User | null;
  onOpenSidebar: () => void;
  onOpenMobileSidebar: () => void;
  onToggleInspector: () => void;
  onOpenLibrary: () => void;
  onSendMessage: (question: string) => void;
  onStopStreaming: () => void;
  onSelectSource: (
    source: RichSourceCitation,
    allSources: RichSourceCitation[]
  ) => void;
}

const MAX_QUESTION_LEN = 2000;

const SHORT_STARTER_LABELS: Record<string, string> = {
  "mr-x-table": "Scaling table",
  "mr-x-figure": "Loan decision tree",
  "mr-x-calc": "House-price math",
  "mr-x-false-premise": "Ridge zero weights?",
  "out-of-book-trap": "Out-of-book guard",
};

function subscribeNoop(): () => void {
  return () => {};
}

function getTimeGreeting(): string {
  const hour = new Date().getHours();
  if (hour < 12) return "Good morning";
  if (hour < 18) return "Good afternoon";
  return "Good evening";
}

function getServerGreeting(): string {
  return "Welcome";
}

function getFirstName(user: User | null): string {
  const email = user?.email;
  if (!email) return "Researcher";
  const prefix = email.split("@")[0] ?? "";
  const first = prefix.split(/[._-]+/).filter(Boolean)[0];
  if (!first) return "Researcher";
  return first[0].toUpperCase() + first.slice(1);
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
  user,
  onOpenSidebar,
  onOpenMobileSidebar,
  onToggleInspector,
  onOpenLibrary,
  onSendMessage,
  onStopStreaming,
  onSelectSource,
}: ChatCanvasProps) {
  const [input, setInput] = useState("");
  const greetingPrefix = useSyncExternalStore(
    subscribeNoop,
    getTimeGreeting,
    getServerGreeting
  );
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const shouldAutoScrollRef = useRef(true);

  const isEmptyState = messages.length === 0;

  const firstName = useMemo(() => getFirstName(user), [user]);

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
    const maxH = isEmptyState ? 200 : 180;
    ta.style.height = `${Math.min(ta.scrollHeight, maxH)}px`;
  }, [input, isEmptyState]);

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

  const renderComposerCard = (centered: boolean) => (
    <div
      className={`composer-shell flex w-full items-end gap-3 rounded-[22px] border transition-colors ${
        centered ? "px-5 py-4" : "px-4 py-3"
      } ${
        overLimit
          ? "!border-[var(--accent-danger)]"
          : "focus-within:!border-[var(--accent-amber)]/65"
      }`}
    >
      <textarea
        id="chat-question-input"
        name="question"
        ref={textareaRef}
        rows={centered ? 2 : 1}
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submitCurrent();
          }
        }}
        placeholder={
          centered
            ? "How can I help you today?"
            : "Ask a follow-up about tables, figures, equations, or worked examples..."
        }
        aria-label="Ask a question about Machine Learning Essentials"
        className={`flex-1 resize-none bg-transparent text-[15px] leading-relaxed text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none ${
          centered
            ? "max-h-[200px] min-h-[56px]"
            : "max-h-[180px] min-h-[28px]"
        }`}
      />

      <div className="flex shrink-0 items-center gap-2">
        {input.length > 1400 && (
          <span
            className={`font-mono text-[11px] ${
              overLimit
                ? "text-[var(--accent-danger)]"
                : "text-[var(--ink-muted)]"
            }`}
          >
            {input.length}/{MAX_QUESTION_LEN}
          </span>
        )}

        {isStreaming ? (
          <button
            type="button"
            onClick={onStopStreaming}
            title="Stop generating"
            aria-label="Stop generating"
            className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--accent-danger)] text-white transition-opacity hover:opacity-90"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
          </button>
        ) : (
          <button
            type="button"
            onClick={submitCurrent}
            disabled={!input.trim() || overLimit}
            title="Send message (Enter)"
            aria-label="Send message"
            className={`inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl transition-all ${
              input.trim() && !overLimit
                ? "bg-[var(--accent-amber)] text-white shadow-xs hover:bg-[var(--accent-amber-hover)]"
                : "cursor-not-allowed bg-[var(--surface-elevated)] text-[var(--ink-muted)] opacity-60"
            }`}
          >
            <ArrowUp className="h-4 w-4" />
          </button>
        )}
      </div>
    </div>
  );

  return (
    <section className="flex min-w-0 flex-1 flex-col bg-[var(--surface-page)]">
      {/* Top Bar — Ultra-Clean on Zero-State, Structured on Active Thread */}
      <header
        className={`relative flex h-14 shrink-0 items-center justify-between gap-3 px-4 sm:px-6 ${
          isEmptyState
            ? "bg-transparent"
            : "border-b border-[var(--border-subtle)] bg-[var(--surface-page)]/95 backdrop-blur-xs"
        }`}
      >
        {/* Left Controls */}
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            title="Open sidebar"
            aria-label="Open conversation sidebar"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] lg:hidden"
          >
            <PanelLeftOpen className="h-4 w-4" />
          </button>

          {!sidebarOpen && (
            <button
              type="button"
              onClick={onOpenSidebar}
              title="Expand sidebar"
              aria-label="Expand sidebar"
              className="hidden h-8 w-8 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] lg:inline-flex"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}

          {!isEmptyState && (
            <div className="flex min-w-0 items-center gap-2.5">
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
                  className="hidden items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] px-2.5 py-0.5 font-mono text-[10.5px] text-[var(--ink-muted)] sm:inline-flex"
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
          )}
        </div>

        {/* Center Subtle Textbook Status Pill on Zero-State (matches reference top pill) */}
        {isEmptyState && (
          <div className="pointer-events-none absolute inset-x-0 flex justify-center">
            <button
              type="button"
              onClick={onOpenLibrary}
              className="pointer-events-auto hidden items-center gap-2 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] px-3.5 py-1.5 text-[12px] text-[var(--ink-muted)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] sm:inline-flex"
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health?.status === "degraded"
                    ? "bg-[var(--accent-amber)]"
                    : "bg-[var(--accent-emerald)]"
                }`}
              />
              <span>{BOOK_META.title}</span>
              <span aria-hidden="true" className="opacity-45">
                ·
              </span>
              <span className="font-medium text-[var(--ink-secondary)]">
                {BOOK_META.pages} pages
              </span>
            </button>
          </div>
        )}

        {/* Right Utility Controls */}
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
                : "border-[var(--border-subtle)] bg-[var(--surface-sidebar)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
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

      {/* Main Content Area */}
      {isEmptyState ? (
        /* ==============================================================
           ZERO-STATE NEW CHAT: Centered Greeting + Elevated Distinct Chatbox
           ============================================================== */
        <div className="flex min-h-0 flex-1 flex-col justify-between overflow-y-auto px-4 sm:px-8">
          <div className="mx-auto flex w-full max-w-[680px] flex-1 flex-col items-center justify-center py-8 pb-16">
            {/* Centered Greeting with Custom Terracotta Emblem */}
            <div className="mb-7 flex items-center justify-center gap-3.5 text-center">
              <BrandIcon
                variant="mark"
                className="h-9 w-9 shrink-0 text-[var(--accent-amber)] sm:h-11 sm:w-11"
              />
              <h1 className="font-serif text-[30px] font-normal tracking-[-0.02em] text-[var(--ink-primary)] sm:text-[40px]">
                {greetingPrefix}, {firstName}
              </h1>
            </div>

            {/* Centered Distinct Elevated Chatbox */}
            {renderComposerCard(true)}

            {/* Calm, Uncluttered 1-Click Starter Prompt Pills */}
            <div
              aria-label="Suggested textbook questions"
              className="mt-4 flex flex-wrap items-center justify-center gap-2"
            >
              {STARTER_PROMPTS.map((starter) => (
                <button
                  key={starter.id}
                  type="button"
                  disabled={isStreaming}
                  onClick={() => handleStarterClick(starter)}
                  title={`${starter.question} (${starter.hint})`}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-sidebar)]/85 px-3 py-1.5 text-[12px] font-medium text-[var(--ink-secondary)] transition-all hover:border-[var(--border-strong)] hover:bg-[var(--surface-elevated)] hover:text-[var(--ink-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-amber)] disabled:opacity-55"
                >
                  <span>{SHORT_STARTER_LABELS[starter.id] ?? starter.category}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      ) : (
        /* ==============================================================
           ACTIVE CONVERSATION STREAM + FLOATING DISTINCT BOTTOM COMPOSER
           ============================================================== */
        <>
          <div
            ref={scrollContainerRef}
            onScroll={handleScroll}
            className="flex-1 overflow-y-auto px-4 py-6 sm:px-6"
          >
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
          </div>

          <div className="shrink-0 bg-[var(--surface-page)] px-4 pt-2 pb-4 sm:px-6">
            <div className="mx-auto max-w-[740px]">
              {renderComposerCard(false)}
              <p className="mt-2 text-center text-[11.5px] text-[var(--ink-muted)]">
                Strictly grounded in Machine_Learning_Essentials.pdf (pp. 1–48). Arithmetic runs deterministically in Python.
              </p>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
