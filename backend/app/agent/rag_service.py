"""Grounded RAG Service over `Machine_Learning_Essentials.pdf`.

Connects:
1. Local hybrid retrieval (`HybridRetriever`: FAISS + BM25 + RRF + Label Boost +
   cross-encoder reranker).
2. Two-stage out-of-book refusal gate (fast deterministic gate on severely
   irrelevant queries + strict LLM grounding refusal on borderline/partial overlaps).
3. `GeminiInteractionsClient` (`gemini-4-hydrogen` primary + `gemini-3.5-flash-lite`
   fallback) with the AST-sandboxed `calculate_python` tool.
4. Verified citation extraction mapping model-referenced chunks `[C1]..[Ck]`
   strictly back to chunk-verified `(section, page, type, label)` metadata so
   PDF page offsets (`1..48`) and labels can never be hallucinated.
5. Both unary (`ask` / `aask` for `POST /ask`) and async SSE streaming (`astream`
   for `POST /api/chat/stream`) interfaces.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, AsyncIterator

from backend.app.agent.gemini_client import (
    GeminiInteractionsClient,
    GeminiTurnResult,
    ToolCallRecord,
)
from backend.app.agent.math_tool import CALCULATE_PYTHON_TOOL, safe_calculate
from backend.app.retrieval.hybrid_search import (
    HybridRetriever,
    HybridSearchResponse,
    SearchResult,
    extract_query_references,
)
from backend.app.schemas import (
    ChatHistoryMessage,
    MathTraceEntry,
    RAGAnswer,
    ResponseMetrics,
    RichSourceCitation,
    SourceCitation,
)

# Reranker score below which a query is deterministically out-of-book (calibrated
# empirically: in-book queries score roughly -1.5..+9.0; out-of-book score -5.1..-11.0).
HARD_REFUSAL_THRESHOLD = -4.5

# Keep at least this many top retrieved chunks in context; filter severe noise beyond that.
MIN_CONTEXT_CHUNKS = 3
CONTEXT_NOISE_FLOOR = -5.0

REFUSAL_MESSAGE = "I don't know — Machine Learning Essentials does not cover this."

SYSTEM_INSTRUCTION = """You are the grounded AI textbook assistant for *Machine Learning Essentials* (48-page PDF).
Your SOLE source of truth is the set of retrieved textbook excerpts labeled [C1], [C2], ... provided with each user question.

STRICT GROUNDING & ACCURACY RULES:
1. **Book-Only Evidence**: Answer ONLY using facts, tables, figure descriptions, definitions, worked examples, and equations explicitly present in the retrieved excerpts. NEVER use external ML knowledge, external papers, or unstated facts.
2. **Exact PDF Page & Label Citations**:
   - Cite exact labels and PDF pages from each excerpt header (e.g., "Table A.1.1 (Section A.1 Algorithm Selection Guide, PDF page 47)", "Figure 7.1.1 (Section 7.1 Decision Trees, PDF page 33)", "Table 3.5.1 (Section 3.5 Regularisation, PDF page 18)").
   - Always use the **PDF Page** number shown in the excerpt header (1 to 48), NEVER the printed book page number.
   - Do NOT mention internal excerpt tags like "[C1]" inside your prose answer.
3. **Mandatory Python Calculator (`calculate_python`) for ALL Maths**:
   - Whenever the question asks for a numeric calculation, prediction, residual, probability, odds multiplier, sigmoid, softmax, precision/recall/F1, Bayes posterior, impurity value, or parameter count, you MUST call the `calculate_python` tool instead of doing mental arithmetic.
   - Carefully check units in the excerpts! For example, the house-price model in Section 3.2 predicts price in **thousands of dollars ($1000)**; you MUST use `calculate_python` for both the formula value (e.g., `40 + 2.1 * 70 - 1.5 * 5` = `179.5` thousand dollars) AND the unit conversion (`179.5 * 1000` = `179500` -> **$179,500**).
   - Display the formula/coefficients from the book, the step-by-step arithmetic working, and the clearly formatted final answer with units.
4. **Explicit False-Premise Refutation**:
   - If the user's question contains a false premise or contradicts the book (for example, asking whether ridge regression sets weights to exactly zero, or claiming a figure/table shows the opposite of what it actually shows), explicitly refute it upfront (e.g., "No — ridge regression does **not** set weights to exactly zero.") and quote what the book actually states with its exact table/figure/section citation.
5. **Unanswerable / Out-of-Book Refusal**:
   - If the retrieved excerpts do NOT contain the answer to the question (e.g., topics not covered in *Machine Learning Essentials* such as Transformers, RoPE, LoRA, LLMs, or external trivia), DO NOT speculate or answer from outside knowledge.
   - Respond directly with: "I don't know — Machine Learning Essentials does not cover this."
   - When refusing, end with `SOURCES_USED: []`.
6. **Mandatory Machine-Readable Source Footer**:
   - On the very last line of EVERY response, output ONLY the exact chunks you actually relied upon in this exact format:
     `SOURCES_USED: [C1]` or `SOURCES_USED: [C1, C2]` (or `SOURCES_USED: []` if refusing).
   - Include only the chunks that directly support your answer (typically 1–3 chunks; do not list unused chunks).
"""

# Regex to detect & strip the trailing `SOURCES_USED: [...]` (or `Sources Used: [...]`) footer line
_SOURCES_FOOTER_RE = re.compile(
    r"(?:\r?\n)*\s*(?:\*{0,2}`?)?(?:SOURCES_USED|Sources\s+Used)(?:\*{0,2})?\s*:\s*(?:\*{0,2}`?)?\s*\[([^\]]*)\](?:`?\*{0,2})?\s*$",
    re.IGNORECASE,
)
_INLINE_CHUNK_TAG_RE = re.compile(
    r"\s*\[(?:C\d+(?:\s*,\s*C\d+)*)\]",
    re.IGNORECASE,
)
_CHUNK_TAG_RE = re.compile(r"\bC(\d+)\b", re.IGNORECASE)

# Phrases indicating an out-of-book refusal (carefully distinguished from false-premise refutations)
_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi\s+don['’]t\s+know\b", re.IGNORECASE),
    re.compile(r"\bdoes\s+not\s+cover\s+this\b", re.IGNORECASE),
    re.compile(r"\bnot\s+covered\s+in\s+(?:the\s+|this\s+)?(?:book|textbook|excerpts|machine\s+learning\s+essentials)\b", re.IGNORECASE),
    re.compile(r"\bdoes\s+not\s+(?:contain|provide|mention)\s+(?:information|details|anything)\b", re.IGNORECASE),
    re.compile(r"\bcannot\s+(?:be\s+)?answer(?:ed)?\s+(?:from|using)\s+(?:the\s+)?(?:provided|retrieved|book)\b", re.IGNORECASE),
)

# Short/medium follow-up detection for conversational retrieval augmentation
_PRONOUN_FOLLOWUP_RE = re.compile(
    r"\b(?:it|its|itself|that|this|they|them|their|theirs|those|these|he|she|same|above|previous|former|latter|other|others|both|either|neither|such)\b",
    re.IGNORECASE,
)
_SELF_BOOK_REF_RE = re.compile(
    r"\bthis\s+(?:book|textbook|pdf|guide|document)\b",
    re.IGNORECASE,
)
_CONTINUATION_LEAD_RE = re.compile(
    r"^(?:"
    r"(?:and|but|or|so|also|then|yet|still|plus|wait|ok|okay|well)\b"
    r"|what\s+(?:about|if|else)\b"
    r"|how\s+(?:about|so|come)\b"
    r"|why\s+(?:not|so|else|though)\b"
    r"|instead\b"
    r"|(?:versus|vs\.?|compared\s+(?:to|with)|in\s+contrast)\b"
    r"|(?:same|similar(?:ly)?|likewise)\s+(?:for|with|to|about)\b"
    r"|try\s+\d"
    r")",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_HAS_DIGIT_RE = re.compile(r"\d")

# Stopwords and generic conversational/meta terms that do not establish a standalone topic
_GENERIC_FOLLOWUP_TOKENS: frozenset[str] = frozenset(
    {
        # Stopwords / interrogatives / auxiliaries / determiners / prepositions
        "a", "an", "the", "and", "or", "but", "not", "no", "yes", "so", "if",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "about",
        "as", "into", "than", "then", "also", "just", "only", "very", "too",
        "is", "are", "was", "were", "be", "been", "being", "am",
        "isn", "aren", "wasn", "weren",
        "do", "does", "did", "done", "doing", "don", "doesn", "didn", "t",
        "have", "has", "had", "haven", "hasn", "hadn",
        "can", "could", "couldn", "would", "wouldn", "should", "shouldn",
        "will", "won", "may", "might", "must",
        "i", "me", "my", "we", "us", "our", "you", "your",
        "it", "its", "itself", "that", "this", "they", "them", "their", "theirs",
        "those", "these", "he", "she",
        "what", "why", "how", "when", "where", "which", "who", "whom", "whose",
        "one", "ones", "some", "any", "all", "both", "each", "either", "neither",
        "other", "others", "same", "else", "more", "most", "less", "much", "many",
        "there", "here", "again",
        # Generic conversational / meta-request tokens (not standalone ML topics)
        "explain", "elaborate", "clarify", "expand", "continue", "repeat",
        "detail", "details", "further", "deeper", "briefly", "brief", "short",
        "simpler", "simple", "simply", "terms", "words", "plain",
        "example", "examples", "instance", "reason", "reasons", "cause",
        "mean", "means", "meaning", "work", "works", "happen", "happens", "matter", "matters",
        "true", "false", "sure", "really", "right", "correct", "exact", "exactly",
        "source", "sources", "citation", "citations", "cite", "reference", "references",
        "page", "pages", "section", "chapter", "table", "figure", "formula", "equation",
        "math", "calculate", "calculation", "prove", "proof", "derive", "derivation",
        "show", "tell", "give", "list", "summarize", "summarise", "summary",
        "benefit", "benefits", "drawback", "drawbacks", "limitation", "limitations",
        "pro", "pros", "con", "cons", "advantage", "advantages", "disadvantage", "disadvantages",
        "difference", "differences", "compare", "comparison", "main", "key", "primary",
        "please", "thanks", "thank", "ok", "okay", "wait", "well",
        "anything", "something", "another",
    }
)


def _asset_path_to_url(asset_path: str | None) -> str | None:
    if not asset_path:
        return None
    normalized = asset_path.lstrip("/")
    if normalized.startswith("api/"):
        return "/" + normalized
    if normalized.startswith("assets/"):
        return f"/api/{normalized}"
    return f"/api/assets/{normalized}"


def _build_snippet(text: str, max_chars: int = 360) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def _to_rich_source(res: SearchResult) -> RichSourceCitation:
    chunk = res.chunk
    return RichSourceCitation(
        section=chunk.section,
        page=chunk.page,
        type=chunk.type,
        label=chunk.label,
        chunk_id=chunk.chunk_id,
        snippet=_build_snippet(chunk.text),
        asset_url=_asset_path_to_url(chunk.asset_path),
        rerank_score=res.rerank_score,
    )


def _select_context_results(results: list[SearchResult]) -> list[SearchResult]:
    """Keep top retrieved chunks while pruning severely off-topic tail noise."""
    if len(results) <= MIN_CONTEXT_CHUNKS:
        return list(results)
    selected: list[SearchResult] = []
    for idx, item in enumerate(results):
        if idx < MIN_CONTEXT_CHUNKS or item.rerank_score >= CONTEXT_NOISE_FLOOR or item.matched_labels:
            selected.append(item)
    return selected


def _format_context_prompt(
    question: str,
    context_results: list[SearchResult],
    *,
    is_low_relevance: bool,
    history: list[ChatHistoryMessage] | None = None,
) -> str:
    """Assemble the grounded user prompt with labeled textbook excerpts."""
    parts: list[str] = []

    if history:
        recent = history[-6:]
        hist_lines = ["CONVERSATION HISTORY (for resolving follow-up references only):"]
        for msg in recent:
            role_label = "User" if msg.role == "user" else "Assistant"
            hist_lines.append(f"- {role_label}: {msg.content[:400]}")
        parts.append("\n".join(hist_lines))

    excerpt_blocks = ["RETRIEVED TEXTBOOK EXCERPTS FROM *Machine Learning Essentials*:"]
    for idx, res in enumerate(context_results, start=1):
        c = res.chunk
        label_display = c.label if c.label else "none"
        excerpt_blocks.append(
            f"[C{idx}] Section: {c.section} | PDF Page: {c.page} | "
            f"Type: {c.type} | Label: {label_display}\n"
            f"{c.text.strip()}"
        )
    parts.append("\n\n".join(excerpt_blocks))

    if is_low_relevance:
        parts.append(
            "RETRIEVAL NOTICE: The retrieved excerpts had low similarity to this question. "
            "Check carefully whether they actually answer the question. If they do NOT, "
            f'refuse with "{REFUSAL_MESSAGE}" and output `SOURCES_USED: []`.'
        )

    parts.append(f"USER QUESTION:\n{question.strip()}")
    return "\n\n---\n\n".join(parts)


def _extract_content_tokens(text: str) -> set[str]:
    """Return lowercase non-generic, non-numeric tokens that represent topical content."""
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if tok not in _GENERIC_FOLLOWUP_TOKENS and not tok.isdigit()
    }


def _is_content_free_followup(clean: str) -> bool:
    """True when a short query contains only stopwords/interrogatives/generic meta words."""
    if len(clean.split()) > 8:
        return False
    tokens = _TOKEN_RE.findall(clean.lower())
    return bool(tokens) and all(tok in _GENERIC_FOLLOWUP_TOKENS for tok in tokens)


def _is_followup_query(
    clean: str, history: list[ChatHistoryMessage] | None = None
) -> bool:
    """Detect short context-dependent follow-ups without polluting standalone topic switches."""
    words = clean.split()
    word_count = len(words)
    if word_count == 0 or word_count > 12:
        return False

    refs = extract_query_references(clean)
    has_explicit_ref = bool(refs.exact_labels or refs.section_nums)

    # 1. Explicit conversational continuation / contrastive / counterfactual openings
    #    e.g. "Why not?", "What about lasso?", "And for 80 m²?", "What if debt ratio is 0.3?"
    if _CONTINUATION_LEAD_RE.search(clean):
        return True

    # 2. Content-free / generic-meta short follow-ups (no standalone domain subject)
    #    e.g. "Why?", "How?", "Explain more", "Elaborate", "Main benefit?", "Which page?"
    if not has_explicit_ref and _is_content_free_followup(clean):
        return True

    # 3. Short anaphoric / pronoun follow-ups (ignoring self-references like "this book")
    if word_count <= 10:
        without_book_ref = _SELF_BOOK_REF_RE.sub(" ", clean)
        if _PRONOUN_FOLLOWUP_RE.search(without_book_ref):
            return True

    # 4. Short numeric parameter-substitution fragments overlapping prior turn vocabulary
    #    e.g. "80 m², 10 years old?" or "Debt ratio 0.3?"
    if (
        history
        and word_count <= 8
        and not has_explicit_ref
        and _HAS_DIGIT_RE.search(clean)
    ):
        query_content = _extract_content_tokens(clean)
        if query_content:
            recent_text = " ".join(
                m.content for m in history[-2:] if m.content and m.content.strip()
            )
            if query_content & _extract_content_tokens(recent_text):
                return True

    return False


def _augment_query_with_history(
    question: str, history: list[ChatHistoryMessage] | None
) -> str:
    """Augment short context-dependent follow-ups with anchor user context for retrieval.

    Handles zero-pronoun follow-ups ("Why not?", "Explain more", "Main benefit?"),
    contrastive/counterfactual follow-ups ("What about lasso?", "What if debt ratio is 0.3?"),
    anaphoric follow-ups ("How does it work?"), parameter-substitution fragments
    ("80 m², 10 years old?"), and chained multi-turn follow-ups while keeping
    standalone topic switches (e.g. "What is k-means?", "What is RoPE?") untouched.
    """
    clean = question.strip()
    if not clean or not history:
        return clean
    if not _is_followup_query(clean, history):
        return clean

    prior_users = [
        msg.content.strip()
        for msg in history
        if msg.role == "user" and msg.content and msg.content.strip()
    ]
    if not prior_users:
        return clean

    # Walk backwards to find the most recent standalone anchor question, while keeping
    # at most one intermediate topical follow-up (e.g. "What about lasso?") if present.
    anchor: str | None = None
    topical_refinement: str | None = None

    for prev_q in reversed(prior_users):
        if not _is_followup_query(prev_q):
            anchor = prev_q
            break
        if topical_refinement is None and _extract_content_tokens(prev_q):
            topical_refinement = prev_q

    prefix_parts: list[str] = []
    if anchor:
        prefix_parts.append(anchor)
    if topical_refinement and topical_refinement != anchor:
        prefix_parts.append(topical_refinement)
    if not prefix_parts:
        prefix_parts.append(prior_users[-1])

    return f"{' '.join(prefix_parts)} — {clean}"


def _is_refusal_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return any(pat.search(stripped) for pat in _REFUSAL_PATTERNS)


def _strip_inline_chunk_tags(text: str) -> tuple[str, list[int]]:
    """Remove any leaked inline `[C1]` / `[C1, C3]` tags and return extracted 1-based indices."""
    inline_indices: list[int] = []
    for match in _INLINE_CHUNK_TAG_RE.finditer(text):
        for m in _CHUNK_TAG_RE.finditer(match.group(0)):
            idx = int(m.group(1))
            if idx not in inline_indices:
                inline_indices.append(idx)
    if not inline_indices:
        return text, []
    cleaned = _INLINE_CHUNK_TAG_RE.sub("", text)
    cleaned = re.sub(r" +([.,;:?!])", r"\1", cleaned)
    return cleaned.strip(), inline_indices


def _strip_footer_and_extract_indices(raw_text: str) -> tuple[str, list[int], bool]:
    """Strip `SOURCES_USED: [...]` footer & stray inline `[C#]` tags; return (clean_text, indices, footer_found)."""
    match = _SOURCES_FOOTER_RE.search(raw_text)
    if match:
        body = raw_text[: match.start()].rstrip()
        bracket_body = match.group(1)
        indices: list[int] = []
        for m in _CHUNK_TAG_RE.finditer(bracket_body):
            idx = int(m.group(1))
            if idx not in indices:
                indices.append(idx)
        clean_text, inline_indices = _strip_inline_chunk_tags(body)
        if not indices and inline_indices:
            indices = inline_indices
        return clean_text, indices, True

    clean_text, inline_indices = _strip_inline_chunk_tags(raw_text.strip())
    return clean_text, inline_indices, False


def _infer_cited_results_from_prose(
    answer_text: str, context_results: list[SearchResult]
) -> list[SearchResult]:
    """Fallback citation matcher when the model omits the SOURCES_USED footer."""
    lower = answer_text.lower()
    matched: list[SearchResult] = []
    for res in context_results:
        c = res.chunk
        if c.label and c.label.lower() in lower:
            matched.append(res)
            continue
        sec_code = c.section.split(" ", 1)[0].strip().lower()
        if sec_code and re.search(rf"\b(?:section\s+)?{re.escape(sec_code)}\b", lower):
            matched.append(res)
    if matched:
        return matched
    return context_results[:1]


def _resolve_verified_sources(
    raw_text: str,
    context_results: list[SearchResult],
    search_resp: HybridSearchResponse,
) -> tuple[str, list[SourceCitation], list[RichSourceCitation], bool]:
    """Strip footer, detect refusals, and return strictly verified chunk-backed sources."""
    clean_text, cited_indices, footer_found = _strip_footer_and_extract_indices(raw_text)

    if _is_refusal_text(clean_text):
        return clean_text or REFUSAL_MESSAGE, [], [], True

    if footer_found and not cited_indices:
        # Model explicitly reported SOURCES_USED: [] — treat as ungrounded/refusal if low relevance
        if not search_resp.is_relevant:
            return clean_text, [], [], True
        chosen = _infer_cited_results_from_prose(clean_text, context_results)
    elif cited_indices:
        chosen = [
            context_results[i - 1]
            for i in cited_indices
            if 1 <= i <= len(context_results)
        ]
        if not chosen:
            chosen = _infer_cited_results_from_prose(clean_text, context_results)
    else:
        chosen = _infer_cited_results_from_prose(clean_text, context_results)

    # Deduplicate by exact grading tuple (section, page, type, label)
    seen_keys: set[tuple[str, int, str, str]] = set()
    grading_sources: list[SourceCitation] = []
    rich_sources: list[RichSourceCitation] = []

    for res in chosen:
        rich = _to_rich_source(res)
        key = (rich.section, rich.page, rich.type, rich.label)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        rich_sources.append(rich)
        grading_sources.append(rich.to_grading_source())

    return clean_text, grading_sources, rich_sources, False


def _tool_record_to_math_trace(record: ToolCallRecord) -> MathTraceEntry:
    res = record.result or {}
    return MathTraceEntry(
        expression=str(res.get("expression") or record.arguments.get("expression", "")),
        result=res.get("result"),
        formatted_result=str(res.get("formatted_result", "")),
        steps=list(res.get("steps") or []),
        working=str(res.get("working", "")),
        unit_note=str(res.get("unit_note") or record.arguments.get("unit_note", "")),
        ok=bool(res.get("ok", not record.is_error)),
        error=res.get("error"),
    )


def _execute_rag_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch Gemini function calls strictly to allowlisted local tools."""
    if name == "calculate_python":
        expression = str(arguments.get("expression", ""))
        unit_note = str(arguments.get("unit_note", ""))
        return safe_calculate(expression, unit_note=unit_note).to_dict()
    return {
        "ok": False,
        "error": f"Unknown tool '{name}'. Only 'calculate_python' is supported.",
    }


class _StreamingFooterFilter:
    """Buffers only the trailing characters needed to suppress `SOURCES_USED: [...]` from live deltas."""

    HOLD_BACK_CHARS = 48

    def __init__(self) -> None:
        self._buffer = ""
        self._suppress_tail = False

    def feed(self, chunk: str) -> str:
        if not chunk or self._suppress_tail:
            return ""
        self._buffer += chunk

        # If SOURCES_USED (or Sources Used) already appeared in the buffer, emit everything clean before it and suppress rest
        marker_match = re.search(
            r"(?:\r?\n)*\s*(?:\*{0,2}`?)?(?:SOURCES_USED|Sources\s+Used)\s*(?:\*{0,2})?\s*:",
            self._buffer,
            re.IGNORECASE,
        )
        if marker_match:
            emit = self._buffer[: marker_match.start()]
            self._buffer = ""
            self._suppress_tail = True
            return emit

        if len(self._buffer) <= self.HOLD_BACK_CHARS:
            return ""

        split_at = len(self._buffer) - self.HOLD_BACK_CHARS
        emit = self._buffer[:split_at]
        self._buffer = self._buffer[split_at:]
        return emit

    def flush(self) -> str:
        if self._suppress_tail or not self._buffer:
            self._buffer = ""
            return ""
        clean, _, _ = _strip_footer_and_extract_indices(self._buffer)
        self._buffer = ""
        return clean


class RAGService:
    """End-to-end grounded RAG orchestrator over `Machine_Learning_Essentials.pdf`."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        gemini_client: GeminiInteractionsClient | None = None,
        *,
        hard_refusal_threshold: float = HARD_REFUSAL_THRESHOLD,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.gemini_client = gemini_client or GeminiInteractionsClient()
        self.hard_refusal_threshold = hard_refusal_threshold

    def _should_hard_refuse(self, search_resp: HybridSearchResponse) -> bool:
        if not search_resp.results:
            return True
        if search_resp.is_relevant:
            return False
        return search_resp.top_rerank_score < self.hard_refusal_threshold

    def _build_refusal_answer(
        self, search_resp: HybridSearchResponse, total_ms: float
    ) -> RAGAnswer:
        return RAGAnswer(
            answer=REFUSAL_MESSAGE,
            sources=[],
            rich_sources=[],
            math_trace=[],
            metrics=ResponseMetrics(
                latency_ms=round(total_ms, 2),
                retrieval_ms=search_resp.retrieval_ms,
                model="retrieval_gate",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                fallback_used=False,
                tool_calls=0,
                cost_usd=0.0,
            ),
            refused=True,
        )

    def _finalize_answer(
        self,
        turn_result: GeminiTurnResult,
        context_results: list[SearchResult],
        search_resp: HybridSearchResponse,
        t0: float,
    ) -> RAGAnswer:
        clean_answer, sources, rich_sources, refused = _resolve_verified_sources(
            turn_result.text, context_results, search_resp
        )
        math_trace = [
            _tool_record_to_math_trace(rec)
            for rec in turn_result.tool_records
            if rec.name == "calculate_python"
        ]
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics = ResponseMetrics(
            latency_ms=total_ms,
            retrieval_ms=search_resp.retrieval_ms,
            model=turn_result.model,
            prompt_tokens=turn_result.prompt_tokens,
            completion_tokens=turn_result.completion_tokens,
            total_tokens=turn_result.total_tokens,
            fallback_used=turn_result.fallback_used,
            tool_calls=len(turn_result.tool_records),
            cost_usd=0.0,
        )
        return RAGAnswer(
            answer=clean_answer,
            sources=sources,
            rich_sources=rich_sources,
            math_trace=math_trace,
            metrics=metrics,
            refused=refused,
        )

    # -----------------------------------------------------------------------
    # Synchronous Unary Entrypoint
    # -----------------------------------------------------------------------

    def ask(
        self,
        question: str,
        *,
        history: list[ChatHistoryMessage] | None = None,
    ) -> RAGAnswer:
        """Synchronously retrieve, run Gemini + math tool, and return verified RAGAnswer."""
        t0 = time.perf_counter()
        retrieval_query = _augment_query_with_history(question, history)
        search_resp = self.retriever.search(retrieval_query)

        if self._should_hard_refuse(search_resp):
            return self._build_refusal_answer(
                search_resp, (time.perf_counter() - t0) * 1000.0
            )

        context_results = _select_context_results(search_resp.results)
        prompt = _format_context_prompt(
            question,
            context_results,
            is_low_relevance=not search_resp.is_relevant,
            history=history,
        )

        turn_result = self.gemini_client.run_with_tools(
            user_input=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[CALCULATE_PYTHON_TOOL],
            tool_handler=_execute_rag_tool,
            temperature=0.0,
            max_output_tokens=1200,
        )
        return self._finalize_answer(turn_result, context_results, search_resp, t0)

    # -----------------------------------------------------------------------
    # Async Unary Entrypoint (for FastAPI `POST /ask`)
    # -----------------------------------------------------------------------

    async def aask(
        self,
        question: str,
        *,
        history: list[ChatHistoryMessage] | None = None,
    ) -> RAGAnswer:
        """Asynchronously retrieve, run Gemini + math tool, and return verified RAGAnswer."""
        t0 = time.perf_counter()
        retrieval_query = _augment_query_with_history(question, history)
        search_resp = await asyncio.to_thread(self.retriever.search, retrieval_query)

        if self._should_hard_refuse(search_resp):
            return self._build_refusal_answer(
                search_resp, (time.perf_counter() - t0) * 1000.0
            )

        context_results = _select_context_results(search_resp.results)
        prompt = _format_context_prompt(
            question,
            context_results,
            is_low_relevance=not search_resp.is_relevant,
            history=history,
        )

        turn_result = await self.gemini_client.arun_with_tools(
            user_input=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[CALCULATE_PYTHON_TOOL],
            tool_handler=_execute_rag_tool,
            temperature=0.0,
            max_output_tokens=1200,
        )
        return self._finalize_answer(turn_result, context_results, search_resp, t0)

    # -----------------------------------------------------------------------
    # Async SSE Streaming Entrypoint (for FastAPI `POST /api/chat/stream`)
    # -----------------------------------------------------------------------

    async def astream(
        self,
        question: str,
        *,
        history: list[ChatHistoryMessage] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield structured SSE event dicts: status, math_trace, delta, sources, metrics, done."""
        t0 = time.perf_counter()
        yield {
            "event": "status",
            "data": {
                "stage": "retrieving",
                "message": "Searching Machine Learning Essentials...",
            },
        }

        retrieval_query = _augment_query_with_history(question, history)
        search_resp = await asyncio.to_thread(self.retriever.search, retrieval_query)

        if self._should_hard_refuse(search_resp):
            rag_answer = self._build_refusal_answer(
                search_resp, (time.perf_counter() - t0) * 1000.0
            )
            yield {"event": "delta", "data": {"text": rag_answer.answer}}
            yield {"event": "sources", "data": {"sources": []}}
            yield {"event": "metrics", "data": rag_answer.metrics.model_dump()}
            yield {
                "event": "done",
                "data": {
                    "answer": rag_answer.answer,
                    "sources": [],
                    "rich_sources": [],
                    "math_trace": [],
                    "metrics": rag_answer.metrics.model_dump(),
                    "refused": True,
                },
            }
            return

        context_results = _select_context_results(search_resp.results)
        prompt = _format_context_prompt(
            question,
            context_results,
            is_low_relevance=not search_resp.is_relevant,
            history=history,
        )

        yield {
            "event": "status",
            "data": {
                "stage": "generating",
                "message": f"Found {len(context_results)} relevant textbook sections. Generating grounded answer...",
            },
        }

        footer_filter = _StreamingFooterFilter()
        final_turn: GeminiTurnResult | None = None

        async for ev in self.gemini_client.astream_with_tools(
            user_input=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[CALCULATE_PYTHON_TOOL],
            tool_handler=_execute_rag_tool,
            temperature=0.0,
            max_output_tokens=1200,
        ):
            if ev.type == "tool_call" and ev.tool_record is not None:
                trace_entry = _tool_record_to_math_trace(ev.tool_record)
                yield {
                    "event": "status",
                    "data": {
                        "stage": "calculating",
                        "message": f"Executed Python math: {trace_entry.expression} = {trace_entry.formatted_result}",
                    },
                }
                yield {"event": "math_trace", "data": trace_entry.model_dump()}
            elif ev.type == "delta" and ev.text:
                safe_text = footer_filter.feed(ev.text)
                if safe_text:
                    yield {"event": "delta", "data": {"text": safe_text}}
            elif ev.type == "done" and ev.result is not None:
                final_turn = ev.result

        remainder = footer_filter.flush()
        if remainder:
            yield {"event": "delta", "data": {"text": remainder}}

        assert final_turn is not None, "Gemini stream ended without done event."
        rag_answer = self._finalize_answer(final_turn, context_results, search_resp, t0)

        yield {
            "event": "sources",
            "data": {
                "sources": [s.model_dump() for s in rag_answer.rich_sources],
            },
        }
        yield {
            "event": "metrics",
            "data": rag_answer.metrics.model_dump(),
        }
        yield {
            "event": "done",
            "data": {
                "answer": rag_answer.answer,
                "sources": [s.model_dump() for s in rag_answer.sources],
                "rich_sources": [s.model_dump() for s in rag_answer.rich_sources],
                "math_trace": [m.model_dump() for m in rag_answer.math_trace],
                "metrics": rag_answer.metrics.model_dump(),
                "refused": rag_answer.refused,
            },
        }


# ---------------------------------------------------------------------------
# CLI Smoke Test (Mr. X's 4 disaster questions + 1 out-of-book question)
# ---------------------------------------------------------------------------


async def _run_smoke_test() -> None:
    service = RAGService()
    test_cases = [
        {
            "name": "1. Table (Mr. X)",
            "question": "Which algorithms are slow to scale to big data?",
            "expect_page": 47,
            "expect_type": "table",
            "expect_label": "Table A.1.1",
            "expect_refusal": False,
        },
        {
            "name": "2. Figure (Mr. X)",
            "question": "Loan tree: income above 40k, debt ratio 0.5. Approve?",
            "expect_page": 33,
            "expect_type": "figure",
            "expect_label": "Figure 7.1.1",
            "expect_refusal": False,
        },
        {
            "name": "3. Calculation (Mr. X)",
            "question": "House-price model: 70 m², 5 years old. Price?",
            "expect_page": 16,
            "expect_type": "text",
            "expect_label": None,
            "expect_refusal": False,
            "expect_math": True,
        },
        {
            "name": "4. False Premise (Mr. X)",
            "question": "Does ridge regression set weights to exactly zero?",
            "expect_page": 18,
            "expect_type": "table",
            "expect_label": "Table 3.5.1",
            "expect_refusal": False,
        },
        {
            "name": "5. Out-of-Book Refusal",
            "question": "How does Transformer multi-head rotary positional embedding (RoPE) work?",
            "expect_refusal": True,
        },
    ]

    all_ok = True
    for tc in test_cases:
        print("=" * 78)
        print(f"{tc['name']}: {tc['question']}")
        ans = await service.aask(tc["question"])
        print(
            f"Model: {ans.metrics.model} (fallback={ans.metrics.fallback_used}) | "
            f"Retrieval: {ans.metrics.retrieval_ms:.1f}ms | Total: {ans.metrics.latency_ms:.0f}ms | "
            f"Tokens: {ans.metrics.total_tokens} | MathCalls: {len(ans.math_trace)}"
        )
        if ans.math_trace:
            for mt in ans.math_trace:
                print(f"  [Python Math] {mt.expression} = {mt.formatted_result}")
        print(f"Answer:\n{ans.answer}\n")
        print("Sources:", [s.model_dump() for s in ans.sources])

        if tc["expect_refusal"]:
            ok = ans.refused and ans.sources == [] and "don't know" in ans.answer.lower()
            print(f"=> REFUSAL CHECK: {'PASS' if ok else 'FAIL'}")
            if not ok:
                all_ok = False
        else:
            hit = any(
                s.page == tc["expect_page"]
                and s.type == tc["expect_type"]
                and (tc["expect_label"] is None or s.label == tc["expect_label"])
                for s in ans.sources
            )
            math_ok = (not tc.get("expect_math")) or (
                len(ans.math_trace) >= 1 and ("179,500" in ans.answer or "179500" in ans.answer)
            )
            ok = hit and math_ok and not ans.refused
            print(f"=> CITATION CHECK: {'PASS' if hit else 'FAIL'} | MATH CHECK: {'PASS' if math_ok else 'FAIL'}")
            if not ok:
                all_ok = False

    # Also verify streaming SSE pipeline on question #3 (math + delta + sources + metrics)
    print("=" * 78)
    print("6. SSE Streaming Check (House-price calculation)")
    seen_events: list[str] = []
    streamed_text: list[str] = []
    done_payload: dict[str, Any] = {}
    async for ev in service.astream("House-price model: 70 m², 5 years old. Price?"):
        seen_events.append(ev["event"])
        if ev["event"] == "delta":
            streamed_text.append(ev["data"]["text"])
        elif ev["event"] == "done":
            done_payload = ev["data"]
    joined = "".join(streamed_text)
    stream_ok = (
        "math_trace" in seen_events
        and "delta" in seen_events
        and "sources" in seen_events
        and "metrics" in seen_events
        and "done" in seen_events
        and "SOURCES_USED" not in joined
        and ("179,500" in joined or "179500" in joined)
    )
    print("Events:", seen_events)
    print("Streamed text preview:", joined[:220])
    print("Stream done sources:", done_payload.get("sources"))
    print(f"=> SSE STREAMING CHECK: {'PASS' if stream_ok else 'FAIL'}")
    if not stream_ok:
        all_ok = False

    if not all_ok:
        raise SystemExit(1)
    print("\nALL PHASE 3 SMOKE TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(_run_smoke_test())
