export type SourceType = "text" | "table" | "figure" | "formula";

export type MessageRole = "user" | "assistant";

export interface RichSourceCitation {
  section: string;
  page: number;
  type: SourceType;
  label: string;
  chunk_id?: string;
  snippet?: string;
  asset_url?: string | null;
  rerank_score?: number | null;
}

export interface MathTraceEntry {
  expression: string;
  result?: unknown;
  formatted_result: string;
  steps?: string[];
  working?: string;
  unit_note?: string;
  ok: boolean;
  error?: string | null;
}

export interface ResponseMetrics {
  latency_ms: number;
  retrieval_ms: number;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  fallback_used?: boolean;
  tool_calls?: number;
  cost_usd?: number;
}

export interface SessionRecord {
  id: string;
  client_id: string;
  user_id?: string | null;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface MessageRecord {
  id: string;
  session_id: string;
  role: MessageRole;
  content: string;
  sources: RichSourceCitation[];
  math_trace?: MathTraceEntry[] | null;
  metrics?: ResponseMetrics | null;
  created_at: string;
}

export interface ChatMessageUI {
  id: string;
  role: MessageRole;
  content: string;
  sources: RichSourceCitation[];
  math_trace: MathTraceEntry[];
  metrics: ResponseMetrics | null;
  created_at: string;
  isStreaming?: boolean;
  statusMessage?: string | null;
  errorMessage?: string | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  chunk_count: number;
  pdf_available: boolean;
  gemini_configured: boolean;
  primary_model: string;
  fallback_model: string;
  storage_mode: "supabase" | "local_fallback";
}

export interface SSEStatusPayload {
  stage: "session" | "retrieving" | "generating" | "calculating" | string;
  message?: string;
  session_id?: string;
  title?: string;
}

export interface SSEDonePayload {
  answer: string;
  sources: RichSourceCitation[];
  rich_sources?: RichSourceCitation[];
  math_trace?: MathTraceEntry[];
  metrics?: ResponseMetrics;
  refused?: boolean;
  session_id?: string;
  session_title?: string;
  message_id?: string;
}

export interface StarterPrompt {
  id: string;
  category: "Table" | "Figure" | "Calculation" | "False Premise" | "Out of Book";
  question: string;
  hint: string;
}
