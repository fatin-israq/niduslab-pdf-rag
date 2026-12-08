"""Pydantic v2 request/response schemas for the NidusLab `/ask` contract,
streaming chat UI, visual source inspector, and session persistence."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SourceType = Literal["text", "table", "figure", "formula"]
MessageRole = Literal["user", "assistant"]

MAX_QUESTION_LENGTH = 2000


def _validate_question_text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Question must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Question must not be empty or whitespace-only.")
    if len(cleaned) > MAX_QUESTION_LENGTH:
        raise ValueError(
            f"Question exceeds maximum length of {MAX_QUESTION_LENGTH} characters."
        )
    return cleaned


# ---------------------------------------------------------------------------
# Mandatory NidusLab Grading Contract (POST /ask)
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    """Request payload for `POST /ask`."""

    question: str = Field(..., description="User question about Machine Learning Essentials.")

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        return _validate_question_text(v)


class SourceCitation(BaseModel):
    """Exact source citation schema required by the NidusLab grading contract."""

    model_config = ConfigDict(extra="forbid")

    section: str = Field(..., description="Book section heading (e.g., '7.1 Decision Trees').")
    page: int = Field(..., ge=1, le=48, description="1-indexed PDF page number (1..48).")
    type: SourceType = Field(
        ..., description="Evidence modality: 'text' | 'table' | 'figure' | 'formula'."
    )
    label: str = Field(
        default="",
        description="Exact label (e.g., 'Figure 7.1.1', 'Table A.1.1', 'Equation (2.2.1)') or '' for prose.",
    )


class AskResponse(BaseModel):
    """Exact response payload required by `POST /ask`."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Rich Streaming UI, Math Trace & Telemetry Models
# ---------------------------------------------------------------------------


class RichSourceCitation(SourceCitation):
    """Extended citation metadata for the web UI Visual Source Inspector."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str = Field(default="")
    snippet: str = Field(default="")
    asset_url: str | None = Field(default=None)
    rerank_score: float | None = Field(default=None)

    def to_grading_source(self) -> SourceCitation:
        """Strip UI-only fields to produce the exact `/ask` SourceCitation."""
        return SourceCitation(
            section=self.section,
            page=self.page,
            type=self.type,
            label=self.label,
        )


class MathTraceEntry(BaseModel):
    """Single deterministic Python math tool execution trace."""

    expression: str
    result: Any = None
    formatted_result: str = ""
    steps: list[str] = Field(default_factory=list)
    working: str = ""
    unit_note: str = ""
    ok: bool = True
    error: str | None = None


class ResponseMetrics(BaseModel):
    """Per-response latency, model, and token telemetry."""

    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    fallback_used: bool = False
    tool_calls: int = 0
    cost_usd: float = 0.0


class RAGAnswer(BaseModel):
    """Complete internal RAG response uniting grading contract + UI metadata."""

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    rich_sources: list[RichSourceCitation] = Field(default_factory=list)
    math_trace: list[MathTraceEntry] = Field(default_factory=list)
    metrics: ResponseMetrics = Field(default_factory=ResponseMetrics)
    refused: bool = False

    def to_ask_response(self) -> AskResponse:
        return AskResponse(answer=self.answer, sources=self.sources)


# ---------------------------------------------------------------------------
# Streaming Chat & Session Persistence Schemas (used by Phase 4 API)
# ---------------------------------------------------------------------------


class ChatHistoryMessage(BaseModel):
    """Prior conversation turn for contextual follow-ups."""

    role: MessageRole
    content: str = Field(..., min_length=1, max_length=8000)


class ChatStreamRequest(BaseModel):
    """Request payload for `POST /api/chat/stream`."""

    question: str
    session_id: str | None = None
    history: list[ChatHistoryMessage] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        return _validate_question_text(v)


class SessionCreateRequest(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=120)


class SessionUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Title must not be empty.")
        return cleaned


class SessionRecord(BaseModel):
    id: str
    client_id: str
    user_id: str | None = None
    title: str
    created_at: datetime | str
    updated_at: datetime | str


class MessageRecord(BaseModel):
    id: str
    session_id: str
    role: MessageRole
    content: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    math_trace: list[dict[str, Any]] | None = None
    metrics: dict[str, Any] | None = None
    created_at: datetime | str


class ClaimResponse(BaseModel):
    claimed_count: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    chunk_count: int
    pdf_available: bool
    gemini_configured: bool
    primary_model: str
    fallback_model: str
    storage_mode: Literal["supabase", "local_fallback"]

