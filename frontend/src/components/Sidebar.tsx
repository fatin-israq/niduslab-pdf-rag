"use client";

import {
  useCallback,
  useMemo,
  useState,
  useSyncExternalStore,
} from "react";
import type { User } from "@supabase/supabase-js";
import {
  BookOpen,
  Check,
  ChevronRight,
  Cloud,
  HardDrive,
  LogIn,
  LogOut,
  MessageSquare,
  PanelLeftClose,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { BOOK_META } from "@/lib/starters";
import type { SessionRecord } from "@/lib/types";
import { BrandIcon } from "./BrandIcon";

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
  onOpenLibrary: () => void;
}

const SIDEBAR_WIDTH_KEY = "nidus_sidebar_width";
const PINNED_SESSIONS_KEY = "nidus_pinned_sessions";
const DEFAULT_WIDTH = 296;
const MIN_WIDTH = 244;
const MAX_WIDTH = 440;
const INITIAL_VISIBLE_RECENTS = 8;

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

function getUserDisplayName(email?: string | null): string {
  if (!email) return "Guest";
  const prefix = email.split("@")[0] ?? "User";
  const cleaned = prefix.replace(/[._-]+/g, " ").trim();
  if (!cleaned) return "User";
  return cleaned
    .split(" ")
    .filter(Boolean)
    .map((part) => part[0].toUpperCase() + part.slice(1))
    .join(" ");
}

function getUserInitials(email?: string | null): string {
  if (!email) return "G";
  const prefix = email.split("@")[0] ?? "U";
  const parts = prefix.split(/[._-]+/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }
  return prefix.slice(0, 2).toUpperCase();
}

function clampWidth(val: number): number {
  return Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, Math.round(val)));
}

const SIDEBAR_STORE_EVENT = "nidus-sidebar-prefs-change";

function subscribeSidebarPrefs(onStoreChange: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  window.addEventListener("storage", onStoreChange);
  window.addEventListener(SIDEBAR_STORE_EVENT, onStoreChange);
  return () => {
    window.removeEventListener("storage", onStoreChange);
    window.removeEventListener(SIDEBAR_STORE_EVENT, onStoreChange);
  };
}

function readStoredWidth(): number {
  if (typeof window === "undefined") return DEFAULT_WIDTH;
  try {
    const raw = window.localStorage.getItem(SIDEBAR_WIDTH_KEY);
    if (!raw) return DEFAULT_WIDTH;
    const parsed = Number.parseInt(raw, 10);
    return Number.isFinite(parsed) ? clampWidth(parsed) : DEFAULT_WIDTH;
  } catch {
    return DEFAULT_WIDTH;
  }
}

function readStoredPinnedRaw(): string {
  if (typeof window === "undefined") return "[]";
  try {
    return window.localStorage.getItem(PINNED_SESSIONS_KEY) ?? "[]";
  } catch {
    return "[]";
  }
}

function emitSidebarPrefsChange() {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new Event(SIDEBAR_STORE_EVENT));
  }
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
  onOpenLibrary,
}: SidebarProps) {
  const storedWidth = useSyncExternalStore(
    subscribeSidebarPrefs,
    readStoredWidth,
    () => DEFAULT_WIDTH
  );
  const pinnedRaw = useSyncExternalStore(
    subscribeSidebarPrefs,
    readStoredPinnedRaw,
    () => "[]"
  );

  const [dragWidth, setDragWidth] = useState<number | null>(null);
  const sidebarWidth = dragWidth ?? storedWidth;
  const isResizing = dragWidth !== null;

  const pinnedIds = useMemo(() => {
    try {
      const parsed = JSON.parse(pinnedRaw);
      if (Array.isArray(parsed)) {
        return parsed.filter((id): id is string => typeof id === "string");
      }
    } catch {
      // Ignore invalid JSON
    }
    return [];
  }, [pinnedRaw]);

  const [searchQuery, setSearchQuery] = useState("");
  const [showAllRecents, setShowAllRecents] = useState(false);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const persistWidth = useCallback((next: number) => {
    const clamped = clampWidth(next);
    try {
      window.localStorage.setItem(SIDEBAR_WIDTH_KEY, String(clamped));
      emitSidebarPrefsChange();
    } catch {
      // Ignore storage failures
    }
  }, []);

  const togglePin = useCallback(
    (sessionId: string) => {
      const next = pinnedIds.includes(sessionId)
        ? pinnedIds.filter((id) => id !== sessionId)
        : [sessionId, ...pinnedIds];
      try {
        window.localStorage.setItem(PINNED_SESSIONS_KEY, JSON.stringify(next));
        emitSidebarPrefsChange();
      } catch {
        // Ignore storage failures
      }
    },
    [pinnedIds]
  );

  // Pointer drag resizing for desktop sidebar
  const handleResizePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      const startX = e.clientX;
      const startWidth = sidebarWidth;
      setDragWidth(startWidth);

      const onPointerMove = (moveEvent: PointerEvent) => {
        const delta = moveEvent.clientX - startX;
        setDragWidth(clampWidth(startWidth + delta));
      };

      const onPointerUp = (upEvent: PointerEvent) => {
        const delta = upEvent.clientX - startX;
        persistWidth(startWidth + delta);
        setDragWidth(null);
        document.body.style.cursor = "";
        document.body.style.userSelect = "";
        window.removeEventListener("pointermove", onPointerMove);
        window.removeEventListener("pointerup", onPointerUp);
        window.removeEventListener("pointercancel", onPointerUp);
      };

      document.body.style.cursor = "col-resize";
      document.body.style.userSelect = "none";
      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", onPointerUp);
      window.addEventListener("pointercancel", onPointerUp);
    },
    [persistWidth, sidebarWidth]
  );

  const pinnedSet = useMemo(() => new Set(pinnedIds), [pinnedIds]);

  const { pinnedSessions, groupedRecents, totalFilteredRecents, hiddenRecentsCount } =
    useMemo(() => {
      const q = searchQuery.trim().toLowerCase();
      const filtered = q
        ? sessions.filter((s) => (s.title || "New chat").toLowerCase().includes(q))
        : sessions;

      const pinned = filtered.filter((s) => pinnedSet.has(s.id));
      const unpinned = filtered.filter((s) => !pinnedSet.has(s.id));

      const limit = q || showAllRecents ? unpinned.length : INITIAL_VISIBLE_RECENTS;
      const visibleUnpinned = unpinned.slice(0, limit);
      const hiddenCount = Math.max(0, unpinned.length - visibleUnpinned.length);

      const groups: Record<RecencyGroup, SessionRecord[]> = {
        Today: [],
        Yesterday: [],
        "Previous 7 Days": [],
        Older: [],
      };

      for (const session of visibleUnpinned) {
        const bucket = classifyRecency(session.updated_at || session.created_at);
        groups[bucket].push(session);
      }

      const grouped = GROUP_ORDER.map((label) => ({
        label,
        items: groups[label],
      })).filter((g) => g.items.length > 0);

      return {
        pinnedSessions: pinned,
        groupedRecents: grouped,
        totalFilteredRecents: unpinned.length,
        hiddenRecentsCount: hiddenCount,
      };
    }, [sessions, searchQuery, pinnedSet, showAllRecents]);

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

  const renderSessionRow = (session: SessionRecord, isPinnedRow: boolean) => {
    const isActive = session.id === activeSessionId;
    const isEditing = editingId === session.id;
    const isConfirmingDelete = confirmDeleteId === session.id;
    const isBusy = busyId === session.id;

    return (
      <li key={session.id}>
        <div
          className={`group relative flex items-center rounded-xl transition-colors ${
            isActive
              ? "bg-[var(--surface-elevated)] text-[var(--ink-primary)]"
              : "text-[var(--ink-secondary)] hover:bg-[var(--surface-hover)] hover:text-[var(--ink-primary)]"
          }`}
        >
          {isEditing ? (
            <div className="flex w-full items-center gap-1.5 px-2.5 py-2">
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
                className="min-w-0 flex-1 rounded-lg border border-[var(--accent-amber)] bg-[var(--surface-page)] px-2.5 py-1 text-[13.5px] text-[var(--ink-primary)] focus:outline-none"
              />
              <button
                type="button"
                disabled={isBusy}
                onClick={() => void commitRename(session.id)}
                aria-label="Save title"
                className="rounded-lg p-1.5 text-[var(--accent-emerald)] hover:bg-[var(--surface-card)]"
              >
                <Check className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                disabled={isBusy}
                onClick={() => setEditingId(null)}
                aria-label="Cancel rename"
                className="rounded-lg p-1.5 text-[var(--ink-muted)] hover:bg-[var(--surface-card)]"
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
                title={session.title || "New chat"}
                className="flex min-w-0 flex-1 items-center gap-2.5 px-3 py-2.5 text-left text-[13.5px] leading-[1.35]"
              >
                {isPinnedRow && (
                  <Pin
                    className="h-3.5 w-3.5 shrink-0 text-[var(--accent-amber)]/85"
                    aria-hidden="true"
                  />
                )}
                <span
                  className={`truncate ${
                    isActive ? "font-medium text-[var(--ink-primary)]" : "font-normal"
                  }`}
                >
                  {session.title || "New chat"}
                </span>
              </button>

              {/* Clean hover/focus actions with matching backdrop */}
              <div
                className={`absolute top-1/2 right-1.5 flex -translate-y-1/2 items-center gap-0.5 rounded-lg pl-2 transition-opacity ${
                  isActive
                    ? "bg-[var(--surface-elevated)]"
                    : "bg-[var(--surface-hover)]"
                } ${
                  isConfirmingDelete
                    ? "opacity-100"
                    : "pointer-events-none opacity-0 group-focus-within:pointer-events-auto group-focus-within:opacity-100 group-hover:pointer-events-auto group-hover:opacity-100"
                }`}
              >
                {isConfirmingDelete ? (
                  <>
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => void handleDelete(session.id)}
                      className="rounded-md bg-[var(--accent-danger)] px-2 py-1 text-[11px] font-medium text-white hover:opacity-90"
                    >
                      Delete
                    </button>
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => setConfirmDeleteId(null)}
                      aria-label="Cancel delete"
                      className="rounded-md p-1 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      type="button"
                      title={isPinnedRow ? "Unpin chat" : "Pin chat"}
                      aria-label={
                        isPinnedRow
                          ? `Unpin ${session.title}`
                          : `Pin ${session.title}`
                      }
                      onClick={(e) => {
                        e.stopPropagation();
                        togglePin(session.id);
                      }}
                      className="rounded-md p-1.5 text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-card)] hover:text-[var(--ink-primary)]"
                    >
                      {isPinnedRow ? (
                        <PinOff className="h-3.5 w-3.5" />
                      ) : (
                        <Pin className="h-3.5 w-3.5" />
                      )}
                    </button>
                    <button
                      type="button"
                      title="Rename chat"
                      aria-label={`Rename ${session.title}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        startEditing(session);
                      }}
                      className="rounded-md p-1.5 text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-card)] hover:text-[var(--ink-primary)]"
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      title="Delete chat"
                      aria-label={`Delete ${session.title}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDelete(session.id);
                      }}
                      className="rounded-md p-1.5 text-[var(--ink-muted)] transition-colors hover:bg-[var(--accent-danger-soft)] hover:text-[var(--accent-danger)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </>
                )}
              </div>
            </>
          )}
        </div>
      </li>
    );
  };

  const renderSidebarContent = (
    onClosePanel: () => void,
    isMobileDrawer: boolean
  ) => (
    <aside
      aria-label="Chat history and workspace navigation"
      style={isMobileDrawer ? undefined : { width: `${sidebarWidth}px` }}
      className={`flex h-full shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--surface-sidebar)] ${
        isMobileDrawer ? "w-[304px] max-w-[85vw]" : ""
      }`}
    >
      {/* Top Brand Bar — Spacious, Editorial & Instantly Recognizable */}
      <div className="flex items-center justify-between gap-2 px-4 pt-4 pb-3.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={onClosePanel}
            title="Collapse sidebar"
            aria-label="Collapse sidebar"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--ink-primary)]"
          >
            <PanelLeftClose className="h-[18px] w-[18px]" />
          </button>

          <button
            type="button"
            onClick={onNewChat}
            className="group flex min-w-0 items-center gap-2.5 rounded-lg py-0.5 pr-1 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-amber)]"
          >
            <BrandIcon variant="badge" className="h-7 w-7 shrink-0" />
            <span className="truncate font-serif text-[19px] font-semibold tracking-[-0.015em] text-[var(--ink-primary)]">
              NidusLab
            </span>
          </button>
        </div>

        <button
          type="button"
          onClick={onOpenLibrary}
          title="Open Machine Learning Essentials PDF (48 pages)"
          className="shrink-0 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-card)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
        >
          ML PDF
        </button>
      </div>

      {/* Primary Action: New Chat + Spacious Search */}
      <div className="space-y-3 px-4 pb-5">
        <button
          type="button"
          onClick={onNewChat}
          className="group flex w-full items-center justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-elevated)] px-3.5 py-2.5 text-[14px] font-medium text-[var(--ink-primary)] transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--surface-composer)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-amber)]"
        >
          <span className="flex items-center gap-2.5">
            <Plus className="h-[17px] w-[17px] text-[var(--accent-amber)] transition-transform group-hover:rotate-90" />
            <span>New chat</span>
          </span>
          <span className="flex items-center gap-1.5 text-[var(--ink-muted)]">
            <kbd className="rounded-md border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] px-1.5 py-0.5 font-mono text-[10.5px]">
              ⌘K
            </kbd>
            <ChevronRight className="h-3.5 w-3.5 opacity-70 transition-transform group-hover:translate-x-0.5" />
          </span>
        </button>

        {/* Distinct, High-Legibility Search Input */}
        <div className="relative">
          <Search
            className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]"
            aria-hidden="true"
          />
          <input
            id={isMobileDrawer ? "sidebar-search-mobile" : "sidebar-search-desktop"}
            name="sessionSearch"
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search chat history..."
            aria-label="Search chat history"
            className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-page)]/80 py-2.5 pr-9 pl-10 text-[13.5px] text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] transition-colors focus:border-[var(--border-strong)] focus:bg-[var(--surface-page)] focus:outline-none"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              aria-label="Clear search"
              className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded-md p-1 text-[var(--ink-muted)] hover:bg-[var(--surface-hover)] hover:text-[var(--ink-primary)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Spacious Scrollable History Area */}
      <div className="flex-1 overflow-y-auto px-3 pb-4">
        {loadingSessions ? (
          <div className="space-y-2.5 px-2 pt-1">
            <div className="h-3.5 w-16 animate-pulse rounded bg-[var(--surface-elevated)]" />
            {[1, 2, 3, 4].map((i) => (
              <div
                key={i}
                className="h-10 animate-pulse rounded-xl bg-[var(--surface-elevated)]/75"
              />
            ))}
          </div>
        ) : pinnedSessions.length === 0 && groupedRecents.length === 0 ? (
          <div className="px-4 py-10 text-center">
            <MessageSquare
              className="mx-auto h-6 w-6 text-[var(--ink-muted)] opacity-55"
              aria-hidden="true"
            />
            <p className="mt-3 text-[13px] font-medium text-[var(--ink-secondary)]">
              {searchQuery ? "No matching chats" : "No conversations yet"}
            </p>
            <p className="mt-1 text-[12px] leading-relaxed text-[var(--ink-muted)]">
              {searchQuery
                ? `No history matched "${searchQuery}".`
                : "Start a new question to build your grounded reading history."}
            </p>
          </div>
        ) : (
          <div className="space-y-6">
            {/* Pinned Conversations */}
            {pinnedSessions.length > 0 && (
              <div>
                <div className="px-3 pb-2 text-[12px] font-medium text-[var(--ink-muted)]">
                  Pinned
                </div>
                <ul className="space-y-1">
                  {pinnedSessions.map((session) =>
                    renderSessionRow(session, true)
                  )}
                </ul>
              </div>
            )}

            {/* Recency-Grouped History */}
            {groupedRecents.map((group) => (
              <div key={group.label}>
                <div className="flex items-center justify-between px-3 pb-2 text-[12px] font-medium text-[var(--ink-muted)]">
                  <span>{group.label === "Today" && groupedRecents.length === 1 ? "Recents" : group.label}</span>
                  {searchQuery && (
                    <span className="font-mono text-[11px] opacity-80">
                      {group.items.length}
                    </span>
                  )}
                </div>
                <ul className="space-y-1">
                  {group.items.map((session) =>
                    renderSessionRow(session, false)
                  )}
                </ul>
              </div>
            ))}

            {/* Show All / Collapse Toggle (matches reference "Show all") */}
            {!searchQuery && (hiddenRecentsCount > 0 || (showAllRecents && totalFilteredRecents > INITIAL_VISIBLE_RECENTS)) && (
              <div className="px-2 pt-0.5">
                <button
                  type="button"
                  onClick={() => setShowAllRecents((prev) => !prev)}
                  className="rounded-lg px-2 py-1.5 text-[13px] font-medium text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--ink-primary)]"
                >
                  {showAllRecents
                    ? "Show less"
                    : `Show all (${totalFilteredRecents})`}
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Bottom Workspace Navigation + Profile Dock (Spacious & Clear) */}
      <div className="border-t border-[var(--border-subtle)] px-3 pt-3 pb-3.5">
        <nav aria-label="Workspace resources" className="pb-2.5">
          <button
            type="button"
            onClick={onOpenLibrary}
            className="flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-[13.5px] font-medium text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--ink-primary)]"
          >
            <span className="flex items-center gap-3">
              <BookOpen className="h-4 w-4 shrink-0 text-[var(--ink-muted)]" />
              <span>Textbook Library</span>
            </span>
            <span className="text-[12px] tabular-nums text-[var(--ink-muted)]">
              {BOOK_META.pages} pages
            </span>
          </button>
        </nav>

        {/* User / Guest Profile Row */}
        <div className="border-t border-[var(--border-subtle)]/80 pt-3">
          {user ? (
            <div className="flex items-center justify-between gap-2 rounded-xl px-2.5 py-2">
              <div className="flex min-w-0 items-center gap-3">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--accent-amber-soft)] font-mono text-xs font-semibold text-[var(--accent-amber)] ring-1 ring-[var(--accent-amber)]/30">
                  {getUserInitials(user.email)}
                </div>
                <div className="min-w-0">
                  <p className="truncate text-[13.5px] font-medium text-[var(--ink-primary)]">
                    {getUserDisplayName(user.email)}
                  </p>
                  <p className="flex items-center gap-1 text-[11.5px] text-[var(--accent-emerald)]">
                    <Cloud className="h-3 w-3 shrink-0" />
                    <span className="truncate">Synced · Supabase</span>
                  </p>
                </div>
              </div>

              <button
                type="button"
                onClick={() => void onSignOut()}
                title="Sign out"
                aria-label="Sign out"
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-hover)] hover:text-[var(--ink-primary)]"
              >
                <LogOut className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <div className="space-y-2">
              <button
                type="button"
                onClick={onOpenAuthModal}
                className="group flex w-full items-center justify-between gap-2.5 rounded-xl px-2.5 py-2 text-left transition-colors hover:bg-[var(--surface-hover)]"
              >
                <div className="flex min-w-0 items-center gap-3">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--surface-elevated)] text-[var(--ink-primary)]">
                    {storageMode === "supabase" ? (
                      <Cloud className="h-3.5 w-3.5 text-[var(--accent-emerald)]" />
                    ) : (
                      <HardDrive className="h-3.5 w-3.5 text-[var(--accent-amber)]" />
                    )}
                  </div>
                  <div className="min-w-0">
                    <p className="truncate text-[13.5px] font-medium text-[var(--ink-primary)]">
                      Guest · Sign in
                    </p>
                    <p className="truncate text-[11.5px] text-[var(--ink-muted)]">
                      {storageMode === "supabase"
                        ? "Cloud guest workspace"
                        : "Local workspace"}
                    </p>
                  </div>
                </div>
                <LogIn className="h-4 w-4 shrink-0 text-[var(--ink-muted)] transition-colors group-hover:text-[var(--accent-amber)]" />
              </button>
            </div>
          )}
        </div>
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop Resizable Rail */}
      {desktopOpen && (
        <div className="relative hidden h-full shrink-0 lg:flex">
          {renderSidebarContent(onCloseDesktop, false)}

          {/* Smooth Interactive Resize Handle */}
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize sidebar"
            aria-valuemin={MIN_WIDTH}
            aria-valuemax={MAX_WIDTH}
            aria-valuenow={sidebarWidth}
            tabIndex={0}
            title="Drag to resize sidebar (double-click to reset)"
            onPointerDown={handleResizePointerDown}
            onDoubleClick={() => persistWidth(DEFAULT_WIDTH)}
            onKeyDown={(e) => {
              if (e.key === "ArrowRight") {
                e.preventDefault();
                persistWidth(sidebarWidth + 16);
              } else if (e.key === "ArrowLeft") {
                e.preventDefault();
                persistWidth(sidebarWidth - 16);
              } else if (e.key === "Home") {
                e.preventDefault();
                persistWidth(DEFAULT_WIDTH);
              }
            }}
            className="group absolute top-0 -right-1.5 z-20 flex h-full w-3 cursor-col-resize items-center justify-center focus:outline-none"
          >
            <span
              className={`h-full w-[2px] transition-colors ${
                isResizing
                  ? "bg-[var(--accent-amber)]"
                  : "bg-transparent group-hover:bg-[var(--accent-amber)]/65 group-focus-visible:bg-[var(--accent-amber)]"
              }`}
            />
            <span
              aria-hidden="true"
              className={`pointer-events-none absolute top-1/2 left-1/2 h-8 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full transition-opacity ${
                isResizing
                  ? "bg-[var(--accent-amber)] opacity-100"
                  : "bg-[var(--border-strong)] opacity-0 group-hover:opacity-100"
              }`}
            />
          </div>
        </div>
      )}

      {/* Mobile Slide-Over Drawer */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Conversation sidebar"
        >
          <div
            className="fixed inset-0 bg-black/50 backdrop-blur-[1px]"
            onClick={onCloseMobile}
          />
          <div className="relative z-10 flex h-full">
            {renderSidebarContent(onCloseMobile, true)}
          </div>
        </div>
      )}
    </>
  );
}
