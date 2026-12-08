"use client";

import { useMemo, useState } from "react";
import type { User } from "@supabase/supabase-js";
import {
  BookOpen,
  Check,
  Cloud,
  HardDrive,
  LogIn,
  LogOut,
  MessageSquare,
  PanelLeftClose,
  Pencil,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import type { SessionRecord } from "@/lib/types";

interface SidebarProps {
  desktopOpen: boolean;
  mobileOpen: boolean;
  sessions: SessionRecord[];
  activeSessionId: string | null;
  loadingSessions: boolean;
  storageMode: "supabase" | "local_fallback";
  user: User | null;
  onCloseDesktop: () => void;
  onCloseMobile: () => void;
  onNewChat: () => void;
  onSelectSession: (sessionId: string) => void;
  onRenameSession: (sessionId: string, title: string) => Promise<void>;
  onDeleteSession: (sessionId: string) => Promise<void>;
  onOpenAuthModal: () => void;
  onSignOut: () => Promise<void>;
}

type RecencyGroup = "Today" | "Yesterday" | "Previous 7 Days" | "Older";

const GROUP_ORDER: RecencyGroup[] = [
  "Today",
  "Yesterday",
  "Previous 7 Days",
  "Older",
];

function classifyRecency(isoDate: string): RecencyGroup {
  const date = new Date(isoDate);
  if (Number.isNaN(date.getTime())) return "Older";

  const now = new Date();
  const startOfToday = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate()
  );
  const startOfTarget = new Date(
    date.getFullYear(),
    date.getMonth(),
    date.getDate()
  );

  const diffDays = Math.floor(
    (startOfToday.getTime() - startOfTarget.getTime()) / (1000 * 60 * 60 * 24)
  );

  if (diffDays <= 0) return "Today";
  if (diffDays === 1) return "Yesterday";
  if (diffDays <= 7) return "Previous 7 Days";
  return "Older";
}

function getUserInitials(email?: string | null): string {
  if (!email) return "U";
  const prefix = email.split("@")[0] ?? "U";
  const parts = prefix.split(/[._-]+/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }
  return prefix.slice(0, 2).toUpperCase();
}

export function Sidebar({
  desktopOpen,
  mobileOpen,
  sessions,
  activeSessionId,
  loadingSessions,
  storageMode,
  user,
  onCloseDesktop,
  onCloseMobile,
  onNewChat,
  onSelectSession,
  onRenameSession,
  onDeleteSession,
  onOpenAuthModal,
  onSignOut,
}: SidebarProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const groupedSessions = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = q
      ? sessions.filter((s) => s.title.toLowerCase().includes(q))
      : sessions;

    const groups: Record<RecencyGroup, SessionRecord[]> = {
      Today: [],
      Yesterday: [],
      "Previous 7 Days": [],
      Older: [],
    };

    for (const session of filtered) {
      const bucket = classifyRecency(session.updated_at || session.created_at);
      groups[bucket].push(session);
    }

    return GROUP_ORDER.map((label) => ({
      label,
      items: groups[label],
    })).filter((g) => g.items.length > 0);
  }, [sessions, searchQuery]);

  const startEditing = (session: SessionRecord) => {
    setConfirmDeleteId(null);
    setEditingId(session.id);
    setEditingTitle(session.title);
  };

  const commitRename = async (sessionId: string) => {
    const cleaned = editingTitle.trim();
    if (!cleaned) {
      setEditingId(null);
      return;
    }
    setBusyId(sessionId);
    try {
      await onRenameSession(sessionId, cleaned);
    } finally {
      setBusyId(null);
      setEditingId(null);
    }
  };

  const handleDelete = async (sessionId: string) => {
    if (confirmDeleteId !== sessionId) {
      setEditingId(null);
      setConfirmDeleteId(sessionId);
      return;
    }
    setBusyId(sessionId);
    try {
      await onDeleteSession(sessionId);
    } finally {
      setBusyId(null);
      setConfirmDeleteId(null);
    }
  };

  const renderSidebarContent = (onClosePanel: () => void) => (
    <aside
      aria-label="Chat history and account"
      className="flex h-full w-[276px] shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--surface-sidebar)]"
    >
      {/* Top Brand & Collapse */}
      <div className="flex items-center justify-between px-3.5 pt-3.5 pb-2.5">
        <button
          type="button"
          onClick={onNewChat}
          className="group flex items-center gap-2.5 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-amber)]"
        >
          <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--border-strong)] bg-[var(--surface-card)] text-[var(--accent-amber)]">
            <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
          </span>
          <div className="leading-tight">
            <span className="block font-serif text-[14.5px] font-semibold tracking-tight text-[var(--ink-primary)]">
              ML Essentials
            </span>
            <span className="block text-[11px] text-[var(--ink-muted)]">
              NidusLab Grounded RAG
            </span>
          </div>
        </button>

        <button
          type="button"
          onClick={onClosePanel}
          title="Collapse sidebar"
          aria-label="Collapse sidebar"
          className="inline-flex h-7 w-7 items-center justify-center rounded-lg text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-elevated)] hover:text-[var(--ink-primary)]"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>
      </div>

      {/* New Chat Button + Search */}
      <div className="space-y-2 px-3 pb-3">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center justify-between rounded-xl border border-[var(--border-strong)] bg-[var(--surface-card)] px-3 py-2 text-sm font-medium text-[var(--ink-primary)] transition-colors hover:border-[var(--accent-amber)]/60 hover:bg-[var(--surface-page)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-amber)]"
        >
          <span className="flex items-center gap-2">
            <Plus className="h-4 w-4 text-[var(--accent-amber)]" />
            <span>New Chat</span>
          </span>
          <kbd className="rounded border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
            ⌘K
          </kbd>
        </button>

        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
          <input
            id="sidebar-session-search"
            name="sessionSearch"
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search conversations..."
            aria-label="Search conversations"
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-page)] py-1.5 pr-7 pl-8 text-xs text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:border-[var(--border-strong)] focus:outline-none"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              aria-label="Clear search"
              className="absolute top-1/2 right-2 -translate-y-1/2 rounded p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            >
              <X className="h-3 w-3" />
            </button>
          )}
        </div>
      </div>

      {/* Recency-Grouped Session List */}
      <div className="flex-1 overflow-y-auto px-2.5 pb-3">
        {loadingSessions ? (
          <div className="space-y-2 px-1.5 pt-2">
            {[1, 2, 3].map((i) => (
              <div
                key={i}
                className="h-8 animate-pulse rounded-lg bg-[var(--surface-elevated)]"
              />
            ))}
          </div>
        ) : groupedSessions.length === 0 ? (
          <div className="px-2.5 py-8 text-center">
            <MessageSquare className="mx-auto h-5 w-5 text-[var(--ink-muted)] opacity-60" />
            <p className="mt-2 text-xs text-[var(--ink-muted)]">
              {searchQuery
                ? "No conversations match your filter."
                : "No conversations yet. Ask a question to start a grounded thread."}
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            {groupedSessions.map((group) => (
              <div key={group.label}>
                <div className="px-2 pb-1 text-[11px] font-medium text-[var(--ink-muted)]">
                  {group.label}
                </div>
                <ul className="space-y-0.5">
                  {group.items.map((session) => {
                    const isActive = session.id === activeSessionId;
                    const isEditing = editingId === session.id;
                    const isConfirmingDelete = confirmDeleteId === session.id;
                    const isBusy = busyId === session.id;

                    return (
                      <li key={session.id}>
                        <div
                          className={`group relative flex items-center rounded-lg transition-colors ${
                            isActive
                              ? "border border-[var(--border-subtle)] bg-[var(--surface-card)] text-[var(--ink-primary)]"
                              : "border border-transparent text-[var(--ink-secondary)] hover:bg-[var(--surface-elevated)] hover:text-[var(--ink-primary)]"
                          }`}
                        >
                          {isEditing ? (
                            <div className="flex w-full items-center gap-1 px-2 py-1">
                              <input
                                type="text"
                                value={editingTitle}
                                autoFocus
                                maxLength={120}
                                disabled={isBusy}
                                onChange={(e) => setEditingTitle(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === "Enter") {
                                    e.preventDefault();
                                    void commitRename(session.id);
                                  } else if (e.key === "Escape") {
                                    setEditingId(null);
                                  }
                                }}
                                aria-label="Rename conversation"
                                className="min-w-0 flex-1 rounded border border-[var(--accent-amber)] bg-[var(--surface-page)] px-1.5 py-0.5 text-xs text-[var(--ink-primary)] focus:outline-none"
                              />
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => void commitRename(session.id)}
                                aria-label="Save title"
                                className="rounded p-1 text-[var(--accent-emerald)] hover:bg-[var(--surface-elevated)]"
                              >
                                <Check className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => setEditingId(null)}
                                aria-label="Cancel rename"
                                className="rounded p-1 text-[var(--ink-muted)] hover:bg-[var(--surface-elevated)]"
                              >
                                <X className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          ) : (
                            <>
                              <button
                                type="button"
                                onClick={() => {
                                  setConfirmDeleteId(null);
                                  onSelectSession(session.id);
                                }}
                                className="flex min-w-0 flex-1 items-center gap-2 px-2.5 py-2 text-left text-[13px] leading-snug"
                              >
                                <span className="truncate font-medium">
                                  {session.title || "New chat"}
                                </span>
                              </button>

                              {/* Hover / Active Row Actions */}
                              <div
                                className={`flex shrink-0 items-center gap-0.5 pr-1.5 transition-opacity ${
                                  isConfirmingDelete
                                    ? "opacity-100"
                                    : "opacity-0 group-focus-within:opacity-100 group-hover:opacity-100"
                                }`}
                              >
                                {isConfirmingDelete ? (
                                  <>
                                    <button
                                      type="button"
                                      disabled={isBusy}
                                      onClick={() => void handleDelete(session.id)}
                                      className="rounded bg-[var(--accent-danger)] px-1.5 py-0.5 text-[10px] font-medium text-white hover:opacity-90"
                                    >
                                      Delete
                                    </button>
                                    <button
                                      type="button"
                                      disabled={isBusy}
                                      onClick={() => setConfirmDeleteId(null)}
                                      aria-label="Cancel delete"
                                      className="rounded p-1 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                                    >
                                      <X className="h-3 w-3" />
                                    </button>
                                  </>
                                ) : (
                                  <>
                                    <button
                                      type="button"
                                      title="Rename chat"
                                      aria-label={`Rename ${session.title}`}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        startEditing(session);
                                      }}
                                      className="rounded p-1 text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-page)] hover:text-[var(--ink-primary)]"
                                    >
                                      <Pencil className="h-3 w-3" />
                                    </button>
                                    <button
                                      type="button"
                                      title="Delete chat"
                                      aria-label={`Delete ${session.title}`}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        void handleDelete(session.id);
                                      }}
                                      className="rounded p-1 text-[var(--ink-muted)] transition-colors hover:bg-[var(--accent-danger-soft)] hover:text-[var(--accent-danger)]"
                                    >
                                      <Trash2 className="h-3 w-3" />
                                    </button>
                                  </>
                                )}
                              </div>
                            </>
                          )}
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Account / Guest Footer */}
      <div className="border-t border-[var(--border-subtle)] p-3">
        {user ? (
          <div className="space-y-2.5">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--surface-card)] font-mono text-xs font-semibold text-[var(--ink-primary)]">
                {getUserInitials(user.email)}
              </div>
              <div className="min-w-0 flex-1">
                <p className="truncate text-xs font-medium text-[var(--ink-primary)]">
                  {user.email}
                </p>
                <p className="flex items-center gap-1 text-[11px] text-[var(--accent-emerald)]">
                  <Cloud className="h-3 w-3" />
                  <span>Synced to Supabase</span>
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => void onSignOut()}
              className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span>Sign out</span>
            </button>
          </div>
        ) : (
          <div className="space-y-2">
            <div className="flex items-center gap-2 px-0.5 text-[11px] text-[var(--ink-muted)]">
              {storageMode === "supabase" ? (
                <Cloud className="h-3.5 w-3.5 shrink-0 text-[var(--accent-emerald)]" />
              ) : (
                <HardDrive className="h-3.5 w-3.5 shrink-0 text-[var(--accent-amber)]" />
              )}
              <span className="truncate">
                {storageMode === "supabase"
                  ? "Guest workspace · Saved to cloud"
                  : "Guest workspace · Local storage"}
              </span>
            </div>

            <button
              type="button"
              onClick={onOpenAuthModal}
              className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--surface-card)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] transition-colors hover:border-[var(--accent-amber)]/60 hover:bg-[var(--surface-page)]"
            >
              <LogIn className="h-3.5 w-3.5 text-[var(--accent-amber)]" />
              <span>Sign in to save progress</span>
            </button>
          </div>
        )}
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop collapsible rail */}
      {desktopOpen && (
        <div className="hidden h-full lg:flex">
          {renderSidebarContent(onCloseDesktop)}
        </div>
      )}

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Conversation sidebar"
        >
          <div
            className="fixed inset-0 bg-black/40 backdrop-blur-[1px]"
            onClick={onCloseMobile}
          />
          <div className="relative z-10 flex h-full">
            {renderSidebarContent(onCloseMobile)}
          </div>
        </div>
      )}
    </>
  );
}
