"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Session, User } from "@supabase/supabase-js";
import {
  claimGuestSessions,
  deleteSession,
  fetchHealth,
  listSessionMessages,
  listSessions,
  renameSession,
  streamChat,
} from "@/lib/api";
import { getOrCreateClientId, rotateClientId } from "@/lib/client-id";
import { getSupabaseClient } from "@/lib/supabase";
import type {
  ChatMessageUI,
  HealthResponse,
  MessageRecord,
  RichSourceCitation,
  SessionRecord,
} from "@/lib/types";
import { AuthModal } from "./AuthModal";
import { ChatCanvas } from "./ChatCanvas";
import { getSourceKey } from "./MessageBubble";
import { Sidebar } from "./Sidebar";
import { SourceDrawer, type InspectorTab } from "./SourceDrawer";
import { ToastStack, type ToastItem } from "./Toast";

function mapRecordToUi(rec: MessageRecord): ChatMessageUI {
  return {
    id: rec.id,
    role: rec.role,
    content: rec.content,
    sources: Array.isArray(rec.sources) ? rec.sources : [],
    math_trace: Array.isArray(rec.math_trace) ? rec.math_trace : [],
    metrics: rec.metrics ?? null,
    created_at: rec.created_at,
  };
}

function findPrimaryVisualSource(
  sources: RichSourceCitation[]
): RichSourceCitation | null {
  return (
    sources.find(
      (s) => (s.type === "figure" || s.type === "table") && Boolean(s.asset_url)
    ) ||
    sources.find((s) => s.type === "figure" || s.type === "table") ||
    null
  );
}

export function Workspace() {
  const [user, setUser] = useState<User | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [desktopSidebarOpen, setDesktopSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);

  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [loadingSessions, setLoadingSessions] = useState(true);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessageUI[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  // Right Visual Source Inspector state
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorSources, setInspectorSources] = useState<RichSourceCitation[]>(
    []
  );
  const [selectedSource, setSelectedSource] =
    useState<RichSourceCitation | null>(null);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("visual");

  // Toast notifications
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  const claimedUserRef = useRef<string | null>(null);
  const clientIdRef = useRef<string>("");
  const accessTokenRef = useRef<string | null>(null);

  const pushToast = useCallback(
    (tone: ToastItem["tone"], message: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev, { id, tone, message }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4500);
    },
    []
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  // Refresh sessions helper
  const refreshSessions = useCallback(
    async (tokenOverride?: string | null, clientOverride?: string | null) => {
      const resolvedToken =
        tokenOverride !== undefined ? tokenOverride : accessTokenRef.current;
      const resolvedClient =
        clientOverride !== undefined ? clientOverride : clientIdRef.current;
      if (!resolvedToken && !resolvedClient) return;

      try {
        const list = await listSessions(resolvedToken, resolvedClient);
        setSessions(list);
      } catch {
        // Keep existing sessions cleanly on transient network issues
      } finally {
        setLoadingSessions(false);
      }
    },
    []
  );

  // Claim anonymous guest sessions into authenticated account
  const claimAndSyncSession = useCallback(
    async (session: Session, showToast = true) => {
      const token = session.access_token;
      const uid = session.user.id;
      const currentClientId = clientIdRef.current || getOrCreateClientId();

      setUser(session.user);
      accessTokenRef.current = token;

      if (claimedUserRef.current !== uid && currentClientId) {
        claimedUserRef.current = uid;
        try {
          const { claimed_count } = await claimGuestSessions(
            token,
            currentClientId
          );
          if (showToast) {
            if (claimed_count > 0) {
              pushToast(
                "success",
                `Saved ${claimed_count} guest ${
                  claimed_count === 1 ? "chat" : "chats"
                } to your account.`
              );
            } else {
              pushToast("success", "Signed in — your chat history is synced.");
            }
          }
        } catch (err) {
          if (showToast) {
            pushToast(
              "error",
              err instanceof Error
                ? `Signed in, but could not claim guest chats: ${err.message}`
                : "Signed in, but guest chat migration failed."
            );
          }
        }
      }

      await refreshSessions(token, currentClientId);
    },
    [pushToast, refreshSessions]
  );

  // Boot: clientId, backend health, Supabase auth session + listener
  useEffect(() => {
    const id = getOrCreateClientId();
    clientIdRef.current = id;

    // Inspect URL auth callback params before Supabase clears the hash/query.
    let isAuthCallback = false;
    let pendingAuthError: string | null = null;
    if (typeof window !== "undefined") {
      const hashParams = new URLSearchParams(
        window.location.hash.replace(/^#/, "")
      );
      const searchParams = new URLSearchParams(window.location.search);
      const authError =
        hashParams.get("error_description") ||
        searchParams.get("error_description") ||
        hashParams.get("error") ||
        searchParams.get("error");

      if (authError) {
        pendingAuthError = authError.replace(/\+/g, " ");
        window.history.replaceState(
          {},
          document.title,
          window.location.pathname
        );
      } else if (
        hashParams.has("access_token") ||
        hashParams.get("type") === "signup" ||
        searchParams.has("code")
      ) {
        isAuthCallback = true;
      }
    }

    const errorTimer = pendingAuthError
      ? window.setTimeout(() => pushToast("error", pendingAuthError), 0)
      : null;

    void fetchHealth()
      .then((h) => setHealth(h))
      .catch(() => {
        // Backend may still be booting
      });

    const supabase = getSupabaseClient();
    if (!supabase) {
      void refreshSessions(null, id);
      return () => {
        if (errorTimer !== null) window.clearTimeout(errorTimer);
      };
    }

    let active = true;
    void supabase.auth.getSession().then(async ({ data }) => {
      if (!active) return;
      if (data.session) {
        await claimAndSyncSession(data.session, isAuthCallback);
      } else {
        await refreshSessions(null, id);
      }
    });

    const { data: listener } = supabase.auth.onAuthStateChange(
      (event, nextSession) => {
        if (!active) return;
        if (nextSession) {
          if (
            event === "SIGNED_IN" &&
            claimedUserRef.current !== nextSession.user.id
          ) {
            void claimAndSyncSession(nextSession, true);
          } else {
            setUser(nextSession.user);
            accessTokenRef.current = nextSession.access_token;
          }
        } else {
          setUser(null);
          accessTokenRef.current = null;
          claimedUserRef.current = null;
        }
      }
    );

    return () => {
      active = false;
      if (errorTimer !== null) window.clearTimeout(errorTimer);
      listener.subscription.unsubscribe();
    };
  }, [claimAndSyncSession, pushToast, refreshSessions]);

  // New chat handler + Cmd/Ctrl+K global shortcut
  const handleNewChat = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setActiveSessionId(null);
    setMessages([]);
    setInspectorSources([]);
    setSelectedSource(null);
    setMobileSidebarOpen(false);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        handleNewChat();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleNewChat]);

  const handleOpenInspectorTab = useCallback((tab: InspectorTab) => {
    setInspectorTab(tab);
    setInspectorOpen(true);
    setMobileSidebarOpen(false);
  }, []);

  const handleSelectSession = useCallback(
    async (sessionId: string) => {
      abortRef.current?.abort();
      abortRef.current = null;
      setIsStreaming(false);
      setActiveSessionId(sessionId);
      setMobileSidebarOpen(false);

      try {
        const records = await listSessionMessages(
          sessionId,
          accessTokenRef.current,
          clientIdRef.current
        );
        const uiMsgs = records.map(mapRecordToUi);
        setMessages(uiMsgs);

        // Pre-populate inspector with latest assistant turn's citations if present
        const lastWithSources = [...uiMsgs]
          .reverse()
          .find((m) => m.role === "assistant" && m.sources.length > 0);
        if (lastWithSources) {
          setInspectorSources(lastWithSources.sources);
          const visual =
            findPrimaryVisualSource(lastWithSources.sources) ||
            lastWithSources.sources[0];
          setSelectedSource(visual);
          setInspectorTab(visual.asset_url ? "visual" : "text");
        } else {
          setInspectorSources([]);
          setSelectedSource(null);
        }
      } catch (err) {
        pushToast(
          "error",
          err instanceof Error
            ? err.message
            : "Could not load conversation messages."
        );
      }
    },
    [pushToast]
  );

  const handleRenameSession = useCallback(
    async (sessionId: string, title: string) => {
      try {
        const updated = await renameSession(
          sessionId,
          title,
          accessTokenRef.current,
          clientIdRef.current
        );
        setSessions((prev) =>
          prev.map((s) => (s.id === sessionId ? updated : s))
        );
      } catch (err) {
        pushToast(
          "error",
          err instanceof Error ? err.message : "Failed to rename conversation."
        );
      }
    },
    [pushToast]
  );

  const handleDeleteSession = useCallback(
    async (sessionId: string) => {
      try {
        await deleteSession(
          sessionId,
          accessTokenRef.current,
          clientIdRef.current
        );
        setSessions((prev) => prev.filter((s) => s.id !== sessionId));
        if (activeSessionId === sessionId) {
          handleNewChat();
        }
      } catch (err) {
        pushToast(
          "error",
          err instanceof Error ? err.message : "Failed to delete conversation."
        );
      }
    },
    [activeSessionId, handleNewChat, pushToast]
  );

  const handleSignOut = useCallback(async () => {
    const supabase = getSupabaseClient();
    if (supabase) {
      await supabase.auth.signOut();
    }
    const freshGuestId = rotateClientId();
    clientIdRef.current = freshGuestId;
    setUser(null);
    accessTokenRef.current = null;
    claimedUserRef.current = null;
    handleNewChat();
    setSessions([]);
    setLoadingSessions(true);
    await refreshSessions(null, freshGuestId);
    pushToast("info", "Signed out — started a fresh guest workspace.");
  }, [handleNewChat, pushToast, refreshSessions]);

  const handleSelectSource = useCallback(
    (source: RichSourceCitation, allSources: RichSourceCitation[]) => {
      setInspectorSources(allSources);
      setSelectedSource(source);
      setInspectorTab(source.asset_url ? "visual" : "text");
      setInspectorOpen(true);
    },
    []
  );

  const handleStopStreaming = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setMessages((prev) =>
      prev.map((m) =>
        m.isStreaming
          ? {
              ...m,
              isStreaming: false,
              statusMessage: null,
              content: m.content || "_Generation stopped._",
            }
          : m
      )
    );
  }, []);

  const handleSendMessage = useCallback(
    async (question: string) => {
      const cleaned = question.trim();
      if (!cleaned || isStreaming) return;

      const controller = new AbortController();
      abortRef.current = controller;
      setIsStreaming(true);

      const nowIso = new Date().toISOString();
      const userMsgId = `user-${Date.now()}`;
      const assistantMsgId = `assistant-${Date.now() + 1}`;

      const priorHistory = messages
        .filter((m) => !m.isStreaming && !m.errorMessage && m.content.trim())
        .slice(-8)
        .map((m) => ({
          role: m.role,
          content: m.content.slice(0, 8000),
        }));

      const userMessage: ChatMessageUI = {
        id: userMsgId,
        role: "user",
        content: cleaned,
        sources: [],
        math_trace: [],
        metrics: null,
        created_at: nowIso,
      };

      const placeholderAssistant: ChatMessageUI = {
        id: assistantMsgId,
        role: "assistant",
        content: "",
        sources: [],
        math_trace: [],
        metrics: null,
        created_at: nowIso,
        isStreaming: true,
        statusMessage: "Searching Machine Learning Essentials...",
      };

      setMessages((prev) => [...prev, userMessage, placeholderAssistant]);

      let resolvedSessionId = activeSessionId;

      try {
        await streamChat({
          question: cleaned,
          sessionId: activeSessionId,
          history: priorHistory,
          accessToken: accessTokenRef.current,
          clientId: clientIdRef.current || getOrCreateClientId(),
          signal: controller.signal,
          onStatus: (payload) => {
            if (payload.stage === "session" && payload.session_id) {
              resolvedSessionId = payload.session_id;
              setActiveSessionId(payload.session_id);
              const nextTitle = payload.title || cleaned.slice(0, 60);
              setSessions((prev) => {
                const exists = prev.some((s) => s.id === payload.session_id);
                if (exists) {
                  return prev.map((s) =>
                    s.id === payload.session_id
                      ? { ...s, title: nextTitle, updated_at: new Date().toISOString() }
                      : s
                  );
                }
                return [
                  {
                    id: payload.session_id!,
                    client_id: clientIdRef.current,
                    user_id: user?.id ?? null,
                    title: nextTitle,
                    created_at: new Date().toISOString(),
                    updated_at: new Date().toISOString(),
                  },
                  ...prev,
                ];
              });
            }
            if (payload.message) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, statusMessage: payload.message }
                    : m
                )
              );
            }
          },
          onMathTrace: (entry) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, math_trace: [...m.math_trace, entry] }
                  : m
              )
            );
          },
          onDelta: (deltaText) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, content: m.content + deltaText }
                  : m
              )
            );
          },
          onSources: (richSources) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, sources: richSources } : m
              )
            );
            if (richSources.length > 0) {
              setInspectorSources(richSources);
              const visual = findPrimaryVisualSource(richSources);
              if (visual) {
                setSelectedSource(visual);
                setInspectorTab(visual.asset_url ? "visual" : "pdf");
                if (
                  typeof window !== "undefined" &&
                  window.innerWidth >= 1024
                ) {
                  setInspectorOpen(true);
                }
              } else {
                setSelectedSource(richSources[0]);
              }
            }
          },
          onMetrics: (metrics) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, metrics } : m
              )
            );
          },
          onDone: (payload) => {
            const finalSources =
              payload.rich_sources && payload.rich_sources.length > 0
                ? payload.rich_sources
                : payload.sources ?? [];

            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      id: payload.message_id || m.id,
                      content: payload.answer || m.content,
                      sources: finalSources,
                      math_trace:
                        payload.math_trace && payload.math_trace.length > 0
                          ? payload.math_trace
                          : m.math_trace,
                      metrics: payload.metrics ?? m.metrics,
                      isStreaming: false,
                      statusMessage: null,
                    }
                  : m
              )
            );

            if (payload.session_id) {
              resolvedSessionId = payload.session_id;
              setActiveSessionId(payload.session_id);
            }

            if (finalSources.length > 0) {
              setInspectorSources(finalSources);
              const visual = findPrimaryVisualSource(finalSources);
              if (visual) {
                setSelectedSource(visual);
                setInspectorTab(visual.asset_url ? "visual" : "pdf");
                if (
                  typeof window !== "undefined" &&
                  window.innerWidth >= 1024
                ) {
                  setInspectorOpen(true);
                }
              } else {
                setSelectedSource(finalSources[0]);
              }
            }
          },
          onError: (detail) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      isStreaming: false,
                      statusMessage: null,
                      errorMessage: detail,
                    }
                  : m
              )
            );
          },
        });
      } catch (err) {
        if ((err as Error)?.name === "AbortError") {
          return;
        }
        const detail =
          err instanceof Error
            ? err.message
            : "Could not reach the backend API.";
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId
              ? {
                  ...m,
                  isStreaming: false,
                  statusMessage: null,
                  errorMessage: m.errorMessage || detail,
                }
              : m
          )
        );
      } finally {
        abortRef.current = null;
        setIsStreaming(false);
        if (resolvedSessionId) {
          void refreshSessions();
        }
      }
    },
    [activeSessionId, isStreaming, messages, refreshSessions, user?.id]
  );

  const activeSessionTitle = useMemo(() => {
    if (!activeSessionId) return null;
    return sessions.find((s) => s.id === activeSessionId)?.title ?? null;
  }, [activeSessionId, sessions]);

  const activeSourceKey = selectedSource ? getSourceKey(selectedSource) : null;

  return (
    <div className="flex h-full w-full overflow-hidden bg-[var(--surface-page)] text-[var(--ink-primary)]">
      <Sidebar
        desktopOpen={desktopSidebarOpen}
        mobileOpen={mobileSidebarOpen}
        sessions={sessions}
        activeSessionId={activeSessionId}
        loadingSessions={loadingSessions}
        storageMode={health?.storage_mode ?? "supabase"}
        user={user}
        onCloseDesktop={() => setDesktopSidebarOpen(false)}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        onNewChat={handleNewChat}
        onSelectSession={(id) => void handleSelectSession(id)}
        onRenameSession={handleRenameSession}
        onDeleteSession={handleDeleteSession}
        onOpenAuthModal={() => setAuthModalOpen(true)}
        onSignOut={handleSignOut}
        onOpenLibrary={() => handleOpenInspectorTab("pdf")}
      />

      <ChatCanvas
        sessionTitle={activeSessionTitle}
        messages={messages}
        isStreaming={isStreaming}
        sidebarOpen={desktopSidebarOpen}
        inspectorOpen={inspectorOpen}
        inspectorBadgeCount={inspectorSources.length}
        activeSourceKey={activeSourceKey}
        health={health}
        user={user}
        onOpenSidebar={() => setDesktopSidebarOpen(true)}
        onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
        onToggleInspector={() => setInspectorOpen((prev) => !prev)}
        onOpenLibrary={() => handleOpenInspectorTab("pdf")}
        onSendMessage={(q) => void handleSendMessage(q)}
        onStopStreaming={handleStopStreaming}
        onSelectSource={handleSelectSource}
      />

      <SourceDrawer
        open={inspectorOpen}
        sources={inspectorSources}
        selectedSource={selectedSource}
        activeTab={inspectorTab}
        onTabChange={setInspectorTab}
        onSelectSource={(src) => {
          setSelectedSource(src);
          if (src.asset_url && inspectorTab === "visual") {
            setInspectorTab("visual");
          } else if (!src.asset_url && inspectorTab === "visual") {
            setInspectorTab("text");
          }
        }}
        onClose={() => setInspectorOpen(false)}
      />

      <AuthModal
        open={authModalOpen}
        guestSessionCount={user ? 0 : sessions.length}
        onClose={() => setAuthModalOpen(false)}
        onAuthSuccess={async (session) => {
          await claimAndSyncSession(session, true);
        }}
      />

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
