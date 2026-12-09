"""FastAPI contract, input validation, error resilience, math sandbox, visual asset,
and Supabase/SQLite session persistence tests for Phase 4."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import pytest
from fastapi.testclient import TestClient

from backend.app.agent.gemini_client import (
    GeminiConfigError,
    GeminiUnavailableError,
)
from backend.app.agent.math_tool import safe_calculate
from backend.app.config import REPO_ROOT, Settings
from backend.app.db.supabase_store import ChatStore
from backend.app.main import create_app
from backend.app.schemas import (
    ChatHistoryMessage,
    MathTraceEntry,
    RAGAnswer,
    ResponseMetrics,
    RichSourceCitation,
    SourceCitation,
)


# ---------------------------------------------------------------------------
# Helpers & Deterministic Fakes
# ---------------------------------------------------------------------------


class FakeRAGService:
    """Deterministic RAGService stub for fast, offline FastAPI contract testing."""

    def __init__(
        self,
        *,
        answer_factory: Any = None,
        raise_exc: Exception | None = None,
        delay_seconds: float = 0.0,
        chunk_count: int = 176,
    ) -> None:
        self._answer_factory = answer_factory
        self._raise_exc = raise_exc
        self._delay_seconds = delay_seconds
        self.calls: list[dict[str, Any]] = []
        self.retriever = SimpleNamespace(index=SimpleNamespace(num_chunks=chunk_count))
        self.gemini_client = SimpleNamespace(is_configured=True)

    def _default_answer(self, question: str) -> RAGAnswer:
        q = question.lower()
        if "rope" in q or "transformer" in q:
            return RAGAnswer(
                answer="I don't know — Machine Learning Essentials does not cover this.",
                sources=[],
                rich_sources=[],
                math_trace=[],
                metrics=ResponseMetrics(
                    latency_ms=12.4,
                    retrieval_ms=11.8,
                    model="retrieval_gate",
                ),
                refused=True,
            )

        if "house-price" in q or "70" in q:
            src = SourceCitation(
                section="3.2 Fitting by Least Squares",
                page=16,
                type="text",
                label="",
            )
            rich = RichSourceCitation(
                section=src.section,
                page=src.page,
                type=src.type,
                label=src.label,
                chunk_id="chunk_house_16",
                snippet="price ($1000) = 40 + 2.1 * area - 1.5 * age",
                asset_url=None,
                rerank_score=8.42,
            )
            return RAGAnswer(
                answer=(
                    "Using the house-price model (Section 3.2, PDF page 16), "
                    "`40 + 2.1 * 70 - 1.5 * 5 = 179.5` thousand dollars = **$179,500**."
                ),
                sources=[src],
                rich_sources=[rich],
                math_trace=[
                    MathTraceEntry(
                        expression="40 + 2.1 * 70 - 1.5 * 5",
                        result=179.5,
                        formatted_result="179.5",
                        steps=["2.1 * 70 = 147", "1.5 * 5 = 7.5", "40 + 147 - 7.5 = 179.5"],
                        working="40 + 2.1 * 70 - 1.5 * 5 = 179.5",
                        unit_note="thousands of dollars ($1000)",
                        ok=True,
                    )
                ],
                metrics=ResponseMetrics(
                    latency_ms=420.5,
                    retrieval_ms=14.2,
                    model="gemini-4-hydrogen",
                    prompt_tokens=310,
                    completion_tokens=95,
                    total_tokens=405,
                    tool_calls=1,
                ),
                refused=False,
            )

        src = SourceCitation(
            section="7.1 Decision Trees",
            page=33,
            type="figure",
            label="Figure 7.1.1",
        )
        rich = RichSourceCitation(
            section=src.section,
            page=src.page,
            type=src.type,
            label=src.label,
            chunk_id="chunk_fig_7_1_1",
            snippet="Income above 40k? -> yes -> Debt ratio above 0.45? -> yes -> Reject",
            asset_url="/api/assets/figures/figure_7_1_1.png",
            rerank_score=9.15,
        )
        return RAGAnswer(
            answer=(
                "No, reject the loan. According to Figure 7.1.1 (Section 7.1, PDF page 33), "
                "income above 40k and debt ratio 0.5 (> 0.45) leads to Reject."
            ),
            sources=[src],
            rich_sources=[rich],
            math_trace=[],
            metrics=ResponseMetrics(
                latency_ms=350.0,
                retrieval_ms=15.0,
                model="gemini-4-hydrogen",
                prompt_tokens=280,
                completion_tokens=72,
                total_tokens=352,
            ),
            refused=False,
        )

    async def aask(
        self,
        question: str,
        *,
        history: list[ChatHistoryMessage] | None = None,
    ) -> RAGAnswer:
        self.calls.append({"method": "aask", "question": question, "history": history})
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if self._raise_exc is not None:
            raise self._raise_exc
        if self._answer_factory is not None:
            return self._answer_factory(question)
        return self._default_answer(question)

    async def astream(
        self,
        question: str,
        *,
        history: list[ChatHistoryMessage] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        self.calls.append({"method": "astream", "question": question, "history": history})
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        yield {
            "event": "status",
            "data": {
                "stage": "retrieving",
                "message": "Searching Machine Learning Essentials...",
            },
        }
        if self._raise_exc is not None:
            raise self._raise_exc
        ans = (
            self._answer_factory(question)
            if self._answer_factory is not None
            else self._default_answer(question)
        )
        for mt in ans.math_trace:
            yield {"event": "math_trace", "data": mt.model_dump()}
        # Emit two text delta chunks
        midpoint = max(1, len(ans.answer) // 2)
        yield {"event": "delta", "data": {"text": ans.answer[:midpoint]}}
        yield {"event": "delta", "data": {"text": ans.answer[midpoint:]}}
        yield {
            "event": "sources",
            "data": {"sources": [s.model_dump() for s in ans.rich_sources]},
        }
        yield {"event": "metrics", "data": ans.metrics.model_dump()}
        yield {
            "event": "done",
            "data": {
                "answer": ans.answer,
                "sources": [s.model_dump() for s in ans.sources],
                "rich_sources": [s.model_dump() for s in ans.rich_sources],
                "math_trace": [m.model_dump() for m in ans.math_trace],
                "metrics": ans.metrics.model_dump(),
                "refused": ans.refused,
            },
        }


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse standard SSE response text into `[(event_name, json_data), ...]`."""
    events: list[tuple[str, dict[str, Any]]] = []
    blocks = [b for b in raw_text.strip().split("\n\n") if b.strip()]
    for block in blocks:
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _test_token_verifier(token: str) -> str:
    tokens = {
        "valid-jwt-user-1": "11111111-1111-4111-8111-111111111111",
        "valid-jwt-user-2": "22222222-2222-4222-8222-222222222222",
    }
    return tokens.get(token, "")


def _make_client(
    *,
    rag_service: Any = None,
    sqlite_path: str | Path = ":memory:",
    ask_timeout_seconds: float = 10.0,
) -> tuple[TestClient, ChatStore, FakeRAGService | None]:
    store = ChatStore(
        use_supabase=False,
        sqlite_path=sqlite_path,
        token_verifier=_test_token_verifier,
    )
    fake_rag = rag_service if rag_service is not None else FakeRAGService()
    app = create_app(
        rag_service=fake_rag,
        chat_store=store,
        ask_timeout_seconds=ask_timeout_seconds,
    )
    return TestClient(app), store, fake_rag


# ---------------------------------------------------------------------------
# 1. Mandatory Grading Contract (`POST /ask`) & Schema Tests
# ---------------------------------------------------------------------------


def test_ask_exact_niduslab_contract() -> None:
    client, store, _ = _make_client()
    try:
        with client:
            resp = client.post(
                "/ask",
                json={"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"},
            )
        assert resp.status_code == 200
        body = resp.json()
        # Exact top-level keys only: answer, sources
        assert set(body.keys()) == {"answer", "sources"}
        assert "reject" in body["answer"].lower()
        assert len(body["sources"]) == 1
        src = body["sources"][0]
        # Exact source keys only (no UI-only chunk_id / asset_url / snippet leakage)
        assert set(src.keys()) == {"section", "page", "type", "label"}
        assert src["section"] == "7.1 Decision Trees"
        assert isinstance(src["page"], int) and 1 <= src["page"] <= 48
        assert src["page"] == 33
        assert src["type"] == "figure"
        assert src["label"] == "Figure 7.1.1"
    finally:
        store.close()


def test_ask_out_of_book_returns_empty_sources() -> None:
    client, store, _ = _make_client()
    try:
        with client:
            resp = client.post(
                "/ask",
                json={"question": "How does Transformer RoPE work?"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == {"answer", "sources"}
        assert "don't know" in body["answer"].lower()
        assert body["sources"] == []
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Input Validation & Error Resilience (`422`, `503`, `504`, `500`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "    \n\t   "},
        {"question": "x" * 2001},
        {},
    ],
)
def test_ask_invalid_inputs_rejected(payload: dict[str, Any]) -> None:
    client, store, _ = _make_client()
    try:
        with client:
            resp = client.post("/ask", json=payload)
        assert resp.status_code in (400, 422)
        assert "detail" in resp.json()
    finally:
        store.close()


def test_ask_gemini_rate_limit_returns_clean_503() -> None:
    fake_rag = FakeRAGService(
        raise_exc=GeminiUnavailableError("429 RESOURCE_EXHAUSTED across primary and fallback")
    )
    client, store, _ = _make_client(rag_service=fake_rag)
    try:
        with client:
            resp = client.post("/ask", json={"question": "What is PCA?"})
        assert resp.status_code == 503
        body = resp.json()
        assert "detail" in body
        assert "429" in body["detail"] or "unavailable" in body["detail"].lower()
    finally:
        store.close()


def test_ask_gemini_missing_key_returns_clean_503() -> None:
    fake_rag = FakeRAGService(raise_exc=GeminiConfigError("GEMINI_API_KEY is not configured."))
    client, store, _ = _make_client(rag_service=fake_rag)
    try:
        with client:
            resp = client.post("/ask", json={"question": "What is PCA?"})
        assert resp.status_code == 503
        assert "GEMINI_API_KEY" in resp.json()["detail"]
    finally:
        store.close()


def test_ask_timeout_returns_504() -> None:
    fake_rag = FakeRAGService(delay_seconds=0.3)
    client, store, _ = _make_client(rag_service=fake_rag, ask_timeout_seconds=0.05)
    try:
        with client:
            resp = client.post("/ask", json={"question": "What is ridge regression?"})
        assert resp.status_code == 504
        assert "timed out" in resp.json()["detail"].lower()
    finally:
        store.close()


def test_health_degraded_and_ask_500_when_index_missing() -> None:
    store = ChatStore(use_supabase=False, sqlite_path=":memory:")
    app = create_app(rag_service=None, chat_store=store)
    # Simulate startup failure without trying to load real FAISS index
    app.state.runtime.rag_service = None
    app.state.runtime.startup_error = "Missing backend/data/index.faiss"
    try:
        client = TestClient(app)
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "degraded"
        assert hdata["chunk_count"] == 0
        assert hdata["storage_mode"] == "local_fallback"

        ask_resp = client.post("/ask", json={"question": "What is k-NN?"})
        assert ask_resp.status_code == 500
        assert "index.faiss" in ask_resp.json()["detail"]
    finally:
        store.close()


def test_health_ok_payload() -> None:
    client, store, _ = _make_client()
    try:
        with client:
            resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["chunk_count"] == 176
        assert data["pdf_available"] is True
        assert data["gemini_configured"] is True
        assert data["storage_mode"] == "local_fallback"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. SSE Streaming (`POST /api/chat/stream`) & Auto-Persistence Tests
# ---------------------------------------------------------------------------


def test_chat_stream_emits_all_events_and_persists_messages() -> None:
    client, store, _ = _make_client()
    guest_headers = {"X-Client-ID": "browser-guest-001"}
    try:
        with client:
            resp = client.post(
                "/api/chat/stream",
                json={"question": "House-price model: 70 m², 5 years old. Price?"},
                headers=guest_headers,
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]

            events = _parse_sse_stream(resp.text)
            event_names = [name for name, _ in events]
            assert "status" in event_names
            assert "math_trace" in event_names
            assert "delta" in event_names
            assert "sources" in event_names
            assert "metrics" in event_names
            assert "done" in event_names

            done_data = dict(events[-1][1])
            session_id = done_data["session_id"]
            assert session_id
            assert "179,500" in done_data["answer"]
            assert len(done_data["math_trace"]) == 1

            # Verify session and both messages were persisted automatically
            sessions_resp = client.get("/api/sessions", headers=guest_headers)
            assert sessions_resp.status_code == 200
            sessions = sessions_resp.json()
            assert len(sessions) == 1
            assert sessions[0]["id"] == session_id
            assert "House-price" in sessions[0]["title"]

            msgs_resp = client.get(
                f"/api/sessions/{session_id}/messages", headers=guest_headers
            )
            assert msgs_resp.status_code == 200
            msgs = msgs_resp.json()
            assert len(msgs) == 2
            assert msgs[0]["role"] == "user"
            assert msgs[1]["role"] == "assistant"
            assert msgs[1]["math_trace"][0]["result"] == 179.5
            assert msgs[1]["metrics"]["model"] == "gemini-4-hydrogen"
            assert msgs[1]["sources"][0]["page"] == 16
    finally:
        store.close()


def test_chat_stream_emits_sse_error_event_on_upstream_failure() -> None:
    fake_rag = FakeRAGService(raise_exc=GeminiUnavailableError("429 quota exceeded"))
    client, store, _ = _make_client(rag_service=fake_rag)
    try:
        with client:
            resp = client.post(
                "/api/chat/stream",
                json={"question": "What is gradient descent?"},
                headers={"X-Client-ID": "guest-err"},
            )
        assert resp.status_code == 200
        events = _parse_sse_stream(resp.text)
        error_events = [data for name, data in events if name == "error"]
        assert len(error_events) == 1
        assert error_events[0]["code"] == "service_unavailable"
        assert "429" in error_events[0]["detail"]
    finally:
        store.close()


def test_chat_stream_rejects_invalid_token_and_foreign_session() -> None:
    client, store, _ = _make_client()
    try:
        with client:
            bad_auth = client.post(
                "/api/chat/stream",
                json={"question": "What is PCA?"},
                headers={"Authorization": "Bearer expired-token"},
            )
            assert bad_auth.status_code == 401

            s_a = client.post(
                "/api/sessions",
                json={"title": "Guest A chat"},
                headers={"X-Client-ID": "guest-a"},
            ).json()

            foreign = client.post(
                "/api/chat/stream",
                json={"question": "Follow up?", "session_id": s_a["id"]},
                headers={"X-Client-ID": "guest-b"},
            )
            assert foreign.status_code == 404
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Sandboxed Python Math Tool Safety & Accuracy Tests
# ---------------------------------------------------------------------------


def test_math_tool_book_calculations_exact() -> None:
    house = safe_calculate("40 + 2.1 * 70 - 1.5 * 5", unit_note="thousands of dollars")
    assert house.ok is True
    assert house.result == pytest.approx(179.5)

    dollars = safe_calculate("179.5 * 1000")
    assert dollars.ok is True
    assert dollars.result == 179500

    bayes = safe_calculate("bayes_posterior(0.01, 0.95, 0.05)")
    assert bayes.ok is True
    assert bayes.result == pytest.approx(95.0 / 590.0, rel=1e-6)

    sm = safe_calculate("softmax([2.0, 1.0, 0.1])")
    assert sm.ok is True
    assert isinstance(sm.result, list) and len(sm.result) == 3
    assert sum(sm.result) == pytest.approx(1.0, rel=1e-6)
    assert sm.result[0] == pytest.approx(0.659001, rel=1e-4)

    params = safe_calculate("mlp_params([3, 4, 4, 2])")
    assert params.ok is True
    assert params.result == 46

    f1 = safe_calculate("f1_score(0.8, 0.6)")
    assert f1.ok is True
    assert f1.result == pytest.approx(2 * 0.8 * 0.6 / (0.8 + 0.6), rel=1e-6)


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd').read()",
        "(1).__class__.__bases__[0].__subclasses__()",
        "eval('1 + 1')",
        "exec('x = 1')",
        "(lambda x: x + 1)(5)",
        "[x for x in range(10)]",
        "10 ** 10000",
        "1 / 0",
        "   ",
    ],
)
def test_math_tool_blocks_unsafe_and_invalid_expressions(malicious_expr: str) -> None:
    res = safe_calculate(malicious_expr)
    assert res.ok is False
    assert res.error is not None and len(res.error) > 0


# ---------------------------------------------------------------------------
# 5. Visual Asset Serving & PDF Page Rendering Tests
# ---------------------------------------------------------------------------


def test_visual_assets_and_path_traversal_guard() -> None:
    client, store, _ = _make_client()
    try:
        with client:
            fig = client.get("/api/assets/figures/figure_7_1_1.png")
            assert fig.status_code == 200
            assert fig.headers["content-type"] == "image/png"
            assert fig.content[:8] == b"\x89PNG\r\n\x1a\n"

            tbl = client.get("/api/assets/tables/table_3_5_1.png")
            assert tbl.status_code == 200
            assert tbl.headers["content-type"] == "image/png"
            assert tbl.content[:8] == b"\x89PNG\r\n\x1a\n"

            # Path traversal & invalid category/filename protection
            bad_cat = client.get("/api/assets/secret/figure_7_1_1.png")
            assert bad_cat.status_code == 404

            traversal = client.get("/api/assets/figures/..%2F..%2Fchunks.json")
            assert traversal.status_code in (400, 404)

            non_png = client.get("/api/assets/figures/chunks.json")
            assert non_png.status_code == 400

            missing = client.get("/api/assets/figures/does_not_exist.png")
            assert missing.status_code == 404
    finally:
        store.close()


def test_pdf_page_rendering_and_bounds() -> None:
    client, store, _ = _make_client()
    try:
        with client:
            ok = client.get("/api/pdf/page/33?dpi=96")
            assert ok.status_code == 200
            assert ok.headers["content-type"] == "image/png"
            assert ok.content[:8] == b"\x89PNG\r\n\x1a\n"

            # Out-of-bounds PDF pages rejected cleanly
            assert client.get("/api/pdf/page/0").status_code == 422
            assert client.get("/api/pdf/page/49").status_code == 422
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. Session CRUD, Auth Isolation, Claiming & Supabase Store Tests
# ---------------------------------------------------------------------------


def test_session_crud_isolation_and_guest_claim_flow() -> None:
    client, store, _ = _make_client()
    guest_a = {"X-Client-ID": "guest-browser-a"}
    guest_b = {"X-Client-ID": "guest-browser-b"}
    user_1 = {"Authorization": "Bearer valid-jwt-user-1"}
    user_1_claim = {
        "Authorization": "Bearer valid-jwt-user-1",
        "X-Client-ID": "guest-browser-a",
    }
    user_2 = {"Authorization": "Bearer valid-jwt-user-2"}

    try:
        with client:
            # Missing identity rejected
            assert client.get("/api/sessions").status_code == 400

            # Guest A creates 2 sessions + adds message via stream; Guest B creates 1
            s1 = client.post(
                "/api/sessions", json={"title": "First guest thread"}, headers=guest_a
            )
            assert s1.status_code == 201
            s1_id = s1.json()["id"]

            s2 = client.post(
                "/api/sessions", json={"title": "Second guest thread"}, headers=guest_a
            )
            assert s2.status_code == 201
            s2_id = s2.json()["id"]

            sb = client.post(
                "/api/sessions", json={"title": "Guest B thread"}, headers=guest_b
            )
            assert sb.status_code == 201
            sb_id = sb.json()["id"]

            # Rename Guest A's first session
            renamed = client.patch(
                f"/api/sessions/{s1_id}",
                json={"title": "Renamed loan tree chat"},
                headers=guest_a,
            )
            assert renamed.status_code == 200
            assert renamed.json()["title"] == "Renamed loan tree chat"

            # Guest B cannot inspect, rename, or delete Guest A's session
            assert client.get(f"/api/sessions/{s1_id}/messages", headers=guest_b).status_code == 404
            assert (
                client.patch(
                    f"/api/sessions/{s1_id}", json={"title": "Hijack"}, headers=guest_b
                ).status_code
                == 404
            )
            assert client.delete(f"/api/sessions/{s1_id}", headers=guest_b).status_code == 404

            # Claim validation checks
            assert client.post("/api/sessions/claim", headers=guest_a).status_code == 401
            assert client.post("/api/sessions/claim", headers=user_1).status_code == 400

            # User 1 claims Guest A's 2 sessions
            claim_resp = client.post("/api/sessions/claim", headers=user_1_claim)
            assert claim_resp.status_code == 200
            assert claim_resp.json() == {"claimed_count": 2}

            # Second claim is idempotent
            claim_again = client.post("/api/sessions/claim", headers=user_1_claim)
            assert claim_again.status_code == 200
            assert claim_again.json() == {"claimed_count": 0}

            # Sign-out privacy: Guest A no longer sees claimed sessions
            assert client.get("/api/sessions", headers=guest_a).json() == []
            assert client.get(f"/api/sessions/{s1_id}/messages", headers=guest_a).status_code == 404

            # User 1 sees both claimed sessions; User 2 sees none; Guest B still sees theirs
            u1_sessions = client.get("/api/sessions", headers=user_1).json()
            assert {s["id"] for s in u1_sessions} == {s1_id, s2_id}
            assert all(s["user_id"] == "11111111-1111-4111-8111-111111111111" for s in u1_sessions)

            assert client.get("/api/sessions", headers=user_2).json() == []
            gb_sessions = client.get("/api/sessions", headers=guest_b).json()
            assert [s["id"] for s in gb_sessions] == [sb_id]

            # User 1 can delete their claimed session
            del_resp = client.delete(f"/api/sessions/{s2_id}", headers=user_1)
            assert del_resp.status_code == 200
            assert del_resp.json()["deleted"] is True
            assert [s["id"] for s in client.get("/api/sessions", headers=user_1).json()] == [s1_id]
    finally:
        store.close()


def test_supabase_mode_store_queries_and_jwt_verification() -> None:
    """Verify Supabase mode exercises exact PostgREST filters and `auth.get_user`."""

    @dataclass
    class _Resp:
        data: list[dict[str, Any]]

    class _FakeTableQuery:
        def __init__(self, table_name: str, db: dict[str, list[dict[str, Any]]]) -> None:
            self.table_name = table_name
            self.db = db
            self.op = "select"
            self.payload: dict[str, Any] = {}
            self.filters: list[tuple[str, str, Any]] = []

        def select(self, *_args: Any) -> "_FakeTableQuery":
            self.op = "select"
            return self

        def insert(self, payload: dict[str, Any]) -> "_FakeTableQuery":
            self.op = "insert"
            self.payload = dict(payload)
            return self

        def update(self, payload: dict[str, Any]) -> "_FakeTableQuery":
            self.op = "update"
            self.payload = dict(payload)
            return self

        def delete(self) -> "_FakeTableQuery":
            self.op = "delete"
            return self

        def eq(self, col: str, val: Any) -> "_FakeTableQuery":
            self.filters.append(("eq", col, val))
            return self

        def is_(self, col: str, val: Any) -> "_FakeTableQuery":
            self.filters.append(("is", col, val))
            return self

        def order(self, *_args: Any, **_kwargs: Any) -> "_FakeTableQuery":
            return self

        def _matches(self, row: dict[str, Any]) -> bool:
            for kind, col, val in self.filters:
                if kind == "eq" and row.get(col) != val:
                    return False
                if kind == "is" and val == "null" and row.get(col) is not None:
                    return False
            return True

        def execute(self) -> _Resp:
            rows = self.db[self.table_name]
            if self.op == "insert":
                row = {
                    "id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                    "created_at": "2026-12-08T12:00:00+00:00",
                    "updated_at": "2026-12-08T12:00:00+00:00",
                    **self.payload,
                }
                rows.append(row)
                return _Resp(data=[row])
            if self.op == "select":
                return _Resp(data=[r for r in rows if self._matches(r)])
            if self.op == "update":
                updated: list[dict[str, Any]] = []
                for r in rows:
                    if self._matches(r):
                        r.update(self.payload)
                        updated.append(r)
                return _Resp(data=updated)
            if self.op == "delete":
                kept = [r for r in rows if not self._matches(r)]
                self.db[self.table_name] = kept
                return _Resp(data=[])
            return _Resp(data=[])

    class _FakeAuth:
        def get_user(self, jwt: str | None = None) -> Any:
            if jwt == "sb-valid-jwt":
                return SimpleNamespace(
                    user=SimpleNamespace(id="99999999-9999-4999-8999-999999999999")
                )
            raise ValueError("Invalid JWT")

    class _FakeSupabaseClient:
        def __init__(self) -> None:
            self.db: dict[str, list[dict[str, Any]]] = {
                "chat_sessions": [],
                "chat_messages": [],
            }
            self.auth = _FakeAuth()

        def table(self, name: str) -> _FakeTableQuery:
            return _FakeTableQuery(name, self.db)

    fake_sb = _FakeSupabaseClient()
    store = ChatStore(use_supabase=True, supabase_client=fake_sb)
    assert store.storage_mode == "supabase"

    uid = store.verify_jwt("sb-valid-jwt")
    assert uid == "99999999-9999-4999-8999-999999999999"

    s = store.create_session(client_id="sb-guest-1", title="Supabase Guest")
    assert s.user_id is None
    assert len(store.list_sessions(client_id="sb-guest-1")) == 1

    claimed = store.claim_sessions("sb-guest-1", uid)
    assert claimed == 1
    assert store.list_sessions(client_id="sb-guest-1") == []
    assert len(store.list_sessions(user_id=uid)) == 1


def test_supabase_schema_sql_matches_spec() -> None:
    schema_path = REPO_ROOT / "supabase" / "schema.sql"
    assert schema_path.is_file()
    sql = schema_path.read_text(encoding="utf-8")
    for expected in (
        "create extension if not exists pgcrypto;",
        "create table if not exists public.chat_sessions",
        "create table if not exists public.chat_messages",
        "idx_chat_sessions_client_id",
        "idx_chat_sessions_user_id",
        "idx_chat_messages_session_created",
        "public.touch_chat_session()",
        "trg_touch_chat_session",
        "alter table public.chat_sessions enable row level security;",
        "alter table public.chat_messages enable row level security;",
        'create policy "Users can manage their own sessions"',
        'create policy "Users can manage messages in their own sessions"',
    ):
        assert expected in sql


def test_chat_stream_reuses_existing_session_loads_history_and_autotitles() -> None:
    client, store, fake_rag = _make_client()
    assert fake_rag is not None
    headers = {"X-Client-ID": "guest-history"}
    try:
        with client:
            created = client.post("/api/sessions", json={}, headers=headers)
            assert created.status_code == 201
            session = created.json()
            assert session["title"] == "New chat"
            sid = session["id"]

            # Turn 1 auto-titles "New chat" and saves user + assistant messages
            r1 = client.post(
                "/api/chat/stream",
                json={
                    "question": "Loan tree: income above 40k, debt ratio 0.5. Approve?",
                    "session_id": sid,
                },
                headers=headers,
            )
            assert r1.status_code == 200
            sessions = client.get("/api/sessions", headers=headers).json()
            assert sessions[0]["title"].startswith("Loan tree:")

            # Turn 2 without explicit `history` automatically loads stored prior turns
            r2 = client.post(
                "/api/chat/stream",
                json={"question": "What if debt ratio is 0.4?", "session_id": sid},
                headers=headers,
            )
            assert r2.status_code == 200
            assert len(fake_rag.calls) == 2
            turn2_history = fake_rag.calls[1]["history"]
            assert turn2_history is not None and len(turn2_history) == 2
            assert turn2_history[0].role == "user"
            assert turn2_history[1].role == "assistant"

            # All 4 messages persisted chronologically
            msgs = client.get(f"/api/sessions/{sid}/messages", headers=headers).json()
            assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    finally:
        store.close()


def test_session_delete_cascades_messages() -> None:
    client, store, _ = _make_client()
    headers = {"X-Client-ID": "guest-cascade"}
    try:
        with client:
            r = client.post(
                "/api/chat/stream",
                json={"question": "House-price model: 70 m², 5 years old. Price?"},
                headers=headers,
            )
            assert r.status_code == 200
            events = _parse_sse_stream(r.text)
            sid = events[-1][1]["session_id"]
            assert len(client.get(f"/api/sessions/{sid}/messages", headers=headers).json()) == 2

            deleted = client.delete(f"/api/sessions/{sid}", headers=headers)
            assert deleted.status_code == 200
            assert client.get(f"/api/sessions/{sid}/messages", headers=headers).status_code == 404

            # Confirm SQLite ON DELETE CASCADE removed rows from chat_messages table
            assert store._sqlite_conn is not None
            remaining = store._sqlite_conn.execute(
                "SELECT COUNT(*) FROM chat_messages WHERE session_id = ?", (sid,)
            ).fetchone()[0]
            assert remaining == 0
    finally:
        store.close()


def test_source_citation_schema_strictness() -> None:
    from pydantic import ValidationError

    # Rejects out-of-range PDF pages and unknown source types or extra fields
    with pytest.raises(ValidationError):
        SourceCitation(section="7.1", page=0, type="figure", label="Figure 7.1.1")
    with pytest.raises(ValidationError):
        SourceCitation(section="7.1", page=49, type="figure", label="Figure 7.1.1")
    with pytest.raises(ValidationError):
        SourceCitation(section="7.1", page=33, type="image", label="Figure 7.1.1")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SourceCitation(
            section="7.1",
            page=33,
            type="figure",
            label="Figure 7.1.1",
            extra_field="forbidden",  # type: ignore[call-arg]
        )


def test_rag_service_strips_space_sources_footer_and_inline_chunk_tags() -> None:
    from backend.app.agent.rag_service import (
        _StreamingFooterFilter,
        _strip_footer_and_extract_indices,
    )

    # Space-separated bold footer emitted by fallback model
    raw_footer = (
        "Without Laplace smoothing, an unseen word receives probability zero.\n\n"
        "**Sources Used:** [C1, C2, C4]"
    )
    clean, indices, found = _strip_footer_and_extract_indices(raw_footer)
    assert found is True
    assert indices == [1, 2, 4]
    assert "Sources Used" not in clean
    assert "[C1" not in clean

    # Inline [C1] / [C1, C3] tags inside prose
    raw_inline = (
        "The model has intercept 40 [C1]. The residual is +11.5 [C1, C3].\n\n"
        "SOURCES_USED: [C1, C3]"
    )
    clean_inline, indices_inline, found_inline = _strip_footer_and_extract_indices(raw_inline)
    assert found_inline is True
    assert indices_inline == [1, 3]
    assert "[C1" not in clean_inline
    assert "[C3" not in clean_inline
    assert "40." in clean_inline and "+11.5." in clean_inline

    # Streaming footer filter also suppresses `**Sources Used:**`
    filt = _StreamingFooterFilter()
    emitted = filt.feed("Answer text here.\n\n**Sources Used:** [C1]") + filt.flush()
    assert "Sources Used" not in emitted
    assert emitted.strip() == "Answer text here."


def test_gemini_daily_quota_detection_and_cooldown() -> None:
    from backend.app.agent.gemini_client import (
        GeminiInteractionsClient,
        _is_daily_quota_error,
    )

    daily_err = RuntimeError(
        "Error code: 429 - Rate limit exceeded for model gemini-4-hydrogen "
        "(limit: 20 requests per day on Free Tier). Please retry in 16h54m8s."
    )
    transient_err = RuntimeError("Error code: 503 - currently experiencing high demand.")
    assert _is_daily_quota_error(daily_err) is True
    assert _is_daily_quota_error(transient_err) is False

    client = GeminiInteractionsClient(
        api_key="test-key",
        primary_model="gemini-4-hydrogen",
        fallback_model="gemini-3.5-flash-lite",
        daily_quota_cooldown_seconds=3600.0,
    )
    assert client._model_sequence() == [
        ("gemini-4-hydrogen", False),
        ("gemini-3.5-flash-lite", True),
    ]
    client._note_daily_quota_exhausted("gemini-4-hydrogen")
    assert client._model_sequence() == [("gemini-3.5-flash-lite", True)]


def test_math_tool_safe_list_indexing_and_sandbox_boundaries() -> None:
    res = safe_calculate("softmax([2.0, 1.0, 0.1])[0] * 100")
    assert res.ok is True
    assert isinstance(res.result, float)
    assert abs(res.result - 65.9001138886) < 1e-4

    # Out-of-bounds index returns clean error
    oob = safe_calculate("softmax([2.0, 1.0, 0.1])[5]")
    assert oob.ok is False
    assert "out of range" in (oob.error or "").lower()

    # List comprehensions and attribute traversal remain strictly blocked
    comp = safe_calculate("[p * 100 for p in softmax([2.0, 1.0, 0.1])]")
    assert comp.ok is False
    assert "expr[0]" in (comp.error or "")

    attr = safe_calculate("().__class__.__mro__[1]")
    assert attr.ok is False


def test_followup_query_augmentation_handles_short_elliptical_and_chained_followups() -> None:
    from backend.app.agent.rag_service import _augment_query_with_history

    ridge_history = [
        ChatHistoryMessage(
            role="user",
            content="Does ridge regression set weights to exactly zero?",
        ),
        ChatHistoryMessage(
            role="assistant",
            content=(
                "No — ridge regression does not set weights to exactly zero "
                "(Section 3.5 Regularisation, PDF Page 17; Table 3.5.1, PDF Page 18)."
            ),
        ),
    ]

    # Zero-pronoun & elliptical short follow-ups MUST carry prior topic context
    for followup in (
        "Why not?",
        "Why?",
        "How so?",
        "Explain more",
        "Elaborate",
        "Main benefit?",
        "Any drawbacks?",
        "Which page?",
        "Give an example",
        "What about lasso?",
        "And logistic regression?",
        "Compare it with lasso",
        "Why doesn't it?",
    ):
        aug = _augment_query_with_history(followup, ridge_history)
        assert aug == f"Does ridge regression set weights to exactly zero? — {followup}", (
            f"Expected history augmentation for {followup!r}, got {aug!r}"
        )

    # Standalone topic switches (both in-book and out-of-book) MUST remain untouched
    for standalone in (
        "What is k-means?",
        "Explain backpropagation",
        "Explain Table 3.5.1",
        "What is RoPE?",
        "Explain LoRA",
        "What is the capital of France?",
        "Why is the sky blue?",
        "What does this book say about RoPE?",
        "What is 2 + 2?",
    ):
        aug = _augment_query_with_history(standalone, ridge_history)
        assert aug == standalone, (
            f"Standalone query {standalone!r} should not be augmented, got {aug!r}"
        )

    # Numeric parameter-substitution follow-ups inherit prior calculation/tree context
    house_history = [
        ChatHistoryMessage(
            role="user",
            content="House-price model: 70 m², 5 years old. Price?",
        ),
        ChatHistoryMessage(
            role="assistant",
            content="Using Section 3.2 (PDF Page 16), the predicted price is $179,500.",
        ),
    ]
    assert (
        _augment_query_with_history("80 m², 10 years old?", house_history)
        == "House-price model: 70 m², 5 years old. Price? — 80 m², 10 years old?"
    )

    loan_history = [
        ChatHistoryMessage(
            role="user",
            content="Loan tree: income above 40k, debt ratio 0.5. Approve?",
        ),
        ChatHistoryMessage(
            role="assistant",
            content="No — reject the loan per Figure 7.1.1 (PDF Page 33).",
        ),
    ]
    assert (
        _augment_query_with_history("Debt ratio 0.3?", loan_history)
        == "Loan tree: income above 40k, debt ratio 0.5. Approve? — Debt ratio 0.3?"
    )

    # Chained multi-turn follow-ups preserve the original anchor + topical refinement
    chained_history = [
        *ridge_history,
        ChatHistoryMessage(role="user", content="Why not?"),
        ChatHistoryMessage(
            role="assistant",
            content="Ridge adds a sum-of-squares penalty that shrinks weights smoothly towards zero.",
        ),
    ]
    assert (
        _augment_query_with_history("What about lasso?", chained_history)
        == "Does ridge regression set weights to exactly zero? — What about lasso?"
    )

    chained_with_lasso = [
        *chained_history,
        ChatHistoryMessage(role="user", content="What about lasso?"),
        ChatHistoryMessage(
            role="assistant",
            content="Lasso uses a sum of absolute values penalty and drives weights to zero.",
        ),
    ]
    assert (
        _augment_query_with_history("Main benefit?", chained_with_lasso)
        == "Does ridge regression set weights to exactly zero? What about lasso? — Main benefit?"
    )


def test_followup_why_not_retrieves_section_3_5_and_table_3_5_1() -> None:
    from backend.app.agent.rag_service import _augment_query_with_history
    from backend.app.retrieval.hybrid_search import HybridRetriever

    history = [
        ChatHistoryMessage(
            role="user",
            content="Does ridge regression set weights to exactly zero?",
        ),
        ChatHistoryMessage(
            role="assistant",
            content="No — ridge regression does not set weights to exactly zero.",
        ),
    ]
    retrieval_query = _augment_query_with_history("Why not?", history)
    retriever = HybridRetriever()
    resp = retriever.search(retrieval_query)

    assert resp.is_relevant is True
    assert resp.top_rerank_score > 0.0
    top_ids = {r.chunk.chunk_id for r in resp.results[:3]}
    assert "prose_3_5_regularisation_0" in top_ids
    assert "table_3_5_1" in top_ids




