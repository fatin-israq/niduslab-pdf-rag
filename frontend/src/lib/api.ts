import { getOrCreateClientId } from "./client-id";
import type {
  HealthResponse,
  MathTraceEntry,
  MessageRecord,
  ResponseMetrics,
  RichSourceCitation,
  SSEDonePayload,
  SSEStatusPayload,
  SessionRecord,
} from "./types";

const rawApiUrl = process.env.NEXT_PUBLIC_API_URL;
export const API_BASE_URL =
  rawApiUrl === undefined
    ? "http://localhost:8000"
    : ["", "/", "same-origin"].includes(rawApiUrl.trim())
      ? ""
      : rawApiUrl.trim().replace(/\/+$/, "");

export function resolveBackendAssetUrl(assetPath?: string | null): string | null {
  if (!assetPath) return null;
  if (/^https?:\/\//i.test(assetPath)) return assetPath;
  const normalized = assetPath.startsWith("/") ? assetPath : `/${assetPath}`;
  return `${API_BASE_URL}${normalized}`;
}

export function getPdfPageUrl(page: number, dpi = 150): string {
  const safePage = Math.max(1, Math.min(48, Math.round(page)));
  return `${API_BASE_URL}/api/pdf/page/${safePage}?dpi=${dpi}`;
}

export function buildApiHeaders(
  accessToken?: string | null,
  clientIdOverride?: string | null
): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  const clientId = clientIdOverride ?? getOrCreateClientId();
  if (clientId) {
    headers["X-Client-ID"] = clientId;
  }
  if (accessToken) {
    headers["Authorization"] = `Bearer ${accessToken}`;
  }
  return headers;
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
    if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
      return String(body.detail[0].msg);
    }
  } catch {
    // Fallback to HTTP status text
  }
  return `Request failed (${res.status} ${res.statusText})`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json() as Promise<HealthResponse>;
}

export async function listSessions(
  accessToken?: string | null,
  clientId?: string | null
): Promise<SessionRecord[]> {
  const res = await fetch(`${API_BASE_URL}/api/sessions`, {
    headers: buildApiHeaders(accessToken, clientId),
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json() as Promise<SessionRecord[]>;
}

export async function createSession(
  title = "New chat",
  accessToken?: string | null,
  clientId?: string | null
): Promise<SessionRecord> {
  const res = await fetch(`${API_BASE_URL}/api/sessions`, {
    method: "POST",
    headers: buildApiHeaders(accessToken, clientId),
    body: JSON.stringify({ title }),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json() as Promise<SessionRecord>;
}

export async function listSessionMessages(
  sessionId: string,
  accessToken?: string | null,
  clientId?: string | null
): Promise<MessageRecord[]> {
  const res = await fetch(
    `${API_BASE_URL}/api/sessions/${encodeURIComponent(sessionId)}/messages`,
    {
      headers: buildApiHeaders(accessToken, clientId),
      cache: "no-store",
    }
  );
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json() as Promise<MessageRecord[]>;
}

export async function renameSession(
  sessionId: string,
  title: string,
  accessToken?: string | null,
  clientId?: string | null
): Promise<SessionRecord> {
  const res = await fetch(
    `${API_BASE_URL}/api/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "PATCH",
      headers: buildApiHeaders(accessToken, clientId),
      body: JSON.stringify({ title }),
    }
  );
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json() as Promise<SessionRecord>;
}

export async function deleteSession(
  sessionId: string,
  accessToken?: string | null,
  clientId?: string | null
): Promise<void> {
  const res = await fetch(
    `${API_BASE_URL}/api/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "DELETE",
      headers: buildApiHeaders(accessToken, clientId),
    }
  );
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
}

export async function claimGuestSessions(
  accessToken: string,
  clientId?: string | null
): Promise<{ claimed_count: number }> {
  const res = await fetch(`${API_BASE_URL}/api/sessions/claim`, {
    method: "POST",
    headers: buildApiHeaders(accessToken, clientId),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json() as Promise<{ claimed_count: number }>;
}

export interface StreamChatOptions {
  question: string;
  sessionId?: string | null;
  history?: Array<{ role: "user" | "assistant"; content: string }>;
  accessToken?: string | null;
  clientId?: string | null;
  signal?: AbortSignal;
  onStatus?: (payload: SSEStatusPayload) => void;
  onMathTrace?: (entry: MathTraceEntry) => void;
  onDelta?: (text: string) => void;
  onSources?: (sources: RichSourceCitation[]) => void;
  onMetrics?: (metrics: ResponseMetrics) => void;
  onDone?: (payload: SSEDonePayload) => void;
  onError?: (detail: string, code?: string) => void;
}

/**
 * Streams a grounded RAG response from `POST /api/chat/stream` using the Fetch
 * ReadableStream API and dispatches typed SSE frame events.
 */
export async function streamChat(options: StreamChatOptions): Promise<void> {
  const {
    question,
    sessionId,
    history,
    accessToken,
    clientId,
    signal,
    onStatus,
    onMathTrace,
    onDelta,
    onSources,
    onMetrics,
    onDone,
    onError,
  } = options;

  const res = await fetch(`${API_BASE_URL}/api/chat/stream`, {
    method: "POST",
    headers: {
      ...buildApiHeaders(accessToken, clientId),
      Accept: "text/event-stream",
    },
    body: JSON.stringify({
      question,
      session_id: sessionId || null,
      history: history ?? [],
    }),
    signal,
  });

  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    onError?.(detail, String(res.status));
    throw new Error(detail);
  }

  if (!res.body) {
    const detail = "Streaming response body was empty.";
    onError?.(detail, "empty_stream");
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchFrame = (rawFrame: string) => {
    const lines = rawFrame.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(rawData) as Record<string, unknown>;
    } catch {
      return;
    }

    switch (eventName) {
      case "status":
        onStatus?.(parsed as unknown as SSEStatusPayload);
        break;
      case "math_trace":
        onMathTrace?.(parsed as unknown as MathTraceEntry);
        break;
      case "delta":
        if (typeof parsed.text === "string" && parsed.text.length > 0) {
          onDelta?.(parsed.text);
        }
        break;
      case "sources":
        if (Array.isArray(parsed.sources)) {
          onSources?.(parsed.sources as RichSourceCitation[]);
        }
        break;
      case "metrics":
        onMetrics?.(parsed as unknown as ResponseMetrics);
        break;
      case "done":
        onDone?.(parsed as unknown as SSEDonePayload);
        break;
      case "error": {
        const detail =
          typeof parsed.detail === "string"
            ? parsed.detail
            : "An unexpected streaming error occurred.";
        const code = typeof parsed.code === "string" ? parsed.code : undefined;
        onError?.(detail, code);
        break;
      }
      default:
        break;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let separatorIdx = buffer.search(/\r?\n\r?\n/);
    while (separatorIdx !== -1) {
      const frame = buffer.slice(0, separatorIdx);
      const sepMatch = buffer.slice(separatorIdx).match(/^\r?\n\r?\n/);
      const sepLen = sepMatch ? sepMatch[0].length : 2;
      buffer = buffer.slice(separatorIdx + sepLen);
      if (frame.trim()) {
        dispatchFrame(frame);
      }
      separatorIdx = buffer.search(/\r?\n\r?\n/);
    }
  }

  buffer += decoder.decode();
  if (buffer.trim()) {
    dispatchFrame(buffer);
  }
}
