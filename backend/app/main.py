"""FastAPI backend for the NidusLab PDF RAG Chatbot (`Machine_Learning_Essentials.pdf`).

Exposes:
- `POST /ask` — Exact NidusLab grading contract (`question` -> `answer`, `sources`).
- `POST /api/chat/stream` — SSE streaming (`status`, `math_trace`, `delta`, `sources`,
  `metrics`, `done`, `error`) with automatic Supabase/SQLite conversation persistence.
- `GET/POST /api/sessions`, `GET /api/sessions/{id}/messages`,
  `PATCH/DELETE /api/sessions/{id}`, `POST /api/sessions/claim`.
- `GET /api/assets/{category}/{filename}` — Cropped 300-DPI figure & table PNGs.
- `GET /api/pdf/page/{page}` — On-demand cached PNG rendering of PDF pages `1..48`.
- `GET /health` — Index, PDF, Gemini, and storage diagnostics.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, AsyncIterator

import fitz
from fastapi import FastAPI, Header, HTTPException, Path as PathParam, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from backend.app.agent.gemini_client import (
    GeminiClientError,
    GeminiConfigError,
    GeminiInteractionsClient,
    GeminiUnavailableError,
)
from backend.app.agent.rag_service import RAGService
from backend.app.config import FIGURES_DIR, TABLES_DIR, Settings, get_settings
from backend.app.db.supabase_store import (
    ChatStore,
    IdentityRequiredError,
    RequestIdentity,
    SessionNotFoundError,
    StoreError,
    UnauthorizedError,
    auto_title_from_question,
)
from backend.app.retrieval.hybrid_search import HybridRetriever
from backend.app.schemas import (
    AskRequest,
    AskResponse,
    ChatHistoryMessage,
    ChatStreamRequest,
    ClaimResponse,
    HealthResponse,
    MessageRecord,
    SessionCreateRequest,
    SessionRecord,
    SessionUpdateRequest,
)

logger = logging.getLogger(__name__)

# Strict safe filename pattern for `/api/assets/{category}/{filename}`
_SAFE_ASSET_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.png$")

# Default end-to-end request timeout for unary `/ask` calls (seconds)
DEFAULT_ASK_TIMEOUT_SECONDS = 90.0


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a single Server-Sent Events frame."""
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


@lru_cache(maxsize=64)
def _render_pdf_page_png(pdf_path_str: str, page: int, dpi: int) -> bytes:
    """Render 1-indexed PDF page `page` at `dpi` to PNG bytes (cached in-memory)."""
    pdf_path = Path(pdf_path_str)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found at {pdf_path}")

    doc = fitz.open(pdf_path)
    try:
        if page < 1 or page > doc.page_count:
            raise ValueError(
                f"PDF page {page} out of range (valid: 1..{doc.page_count})."
            )
        pdf_page = doc.load_page(page - 1)
        scale = dpi / 72.0
        pix = pdf_page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


class AppRuntimeState:
    """Holds initialized services and startup diagnostics on `app.state`."""

    def __init__(
        self,
        *,
        settings: Settings,
        rag_service: RAGService | None = None,
        chat_store: ChatStore | None = None,
        figures_dir: Path = FIGURES_DIR,
        tables_dir: Path = TABLES_DIR,
        ask_timeout_seconds: float = DEFAULT_ASK_TIMEOUT_SECONDS,
    ) -> None:
        self.settings = settings
        self.rag_service = rag_service
        self.chat_store = chat_store
        self.figures_dir = figures_dir
        self.tables_dir = tables_dir
        self.ask_timeout_seconds = ask_timeout_seconds
        self.startup_error: str | None = None
        self._owns_store = chat_store is None

    def initialize(self) -> None:
        """Initialize default ChatStore and RAGService if not injected."""
        if self.chat_store is None:
            self.chat_store = ChatStore(settings=self.settings)

        if self.rag_service is None:
            try:
                retriever = HybridRetriever()
                gemini_client = GeminiInteractionsClient(settings=self.settings)
                self.rag_service = RAGService(
                    retriever=retriever, gemini_client=gemini_client
                )
                self.startup_error = None
                logger.info(
                    "RAGService initialized (%d chunks indexed).",
                    retriever.index.num_chunks,
                )
            except Exception as exc:
                self.startup_error = f"Failed to initialize RAG index/service: {exc}"
                logger.exception("RAGService startup failed: %s", exc)

    def shutdown(self) -> None:
        if self._owns_store and self.chat_store is not None:
            self.chat_store.close()

    @property
    def chunk_count(self) -> int:
        if self.rag_service is None:
            return 0
        retriever = getattr(self.rag_service, "retriever", None)
        index = getattr(retriever, "index", None)
        if index is None:
            return 0
        return int(getattr(index, "num_chunks", 0) or 0)

    @property
    def gemini_configured(self) -> bool:
        if self.rag_service is not None:
            client = getattr(self.rag_service, "gemini_client", None)
            if client is not None and hasattr(client, "is_configured"):
                return bool(client.is_configured)
        key = (self.settings.gemini_api_key or "").strip()
        return bool(key and key != "your_gemini_api_key_here")


def _translate_store_error(exc: StoreError) -> HTTPException:
    if isinstance(exc, UnauthorizedError):
        return HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )
    if isinstance(exc, IdentityRequiredError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    if isinstance(exc, SessionNotFoundError):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Persistence store error: {exc}",
    )


def create_app(
    *,
    settings: Settings | None = None,
    rag_service: RAGService | None = None,
    chat_store: ChatStore | None = None,
    figures_dir: Path = FIGURES_DIR,
    tables_dir: Path = TABLES_DIR,
    ask_timeout_seconds: float = DEFAULT_ASK_TIMEOUT_SECONDS,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    runtime = AppRuntimeState(
        settings=resolved_settings,
        rag_service=rag_service,
        chat_store=chat_store,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        ask_timeout_seconds=ask_timeout_seconds,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        runtime.initialize()
        app.state.runtime = runtime
        try:
            yield
        finally:
            runtime.shutdown()

    app = FastAPI(
        title="NidusLab PDF RAG Chatbot API",
        description=(
            "Grounded RAG backend over Machine_Learning_Essentials.pdf (48 pages) "
            "with exact /ask grading contract, SSE streaming, sandboxed Python math, "
            "visual asset inspection, and Supabase/SQLite chat persistence."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_runtime(request: Request) -> AppRuntimeState:
        rt: AppRuntimeState = request.app.state.runtime
        if rt.chat_store is None:
            rt.initialize()
        return rt

    def _require_rag(rt: AppRuntimeState) -> RAGService:
        if rt.rag_service is None:
            detail = (
                rt.startup_error
                or "RAG index is not loaded. Run `python -m backend.scripts.ingest` first."
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=detail,
            )
        return rt.rag_service

    def _require_store(rt: AppRuntimeState) -> ChatStore:
        if rt.chat_store is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Chat persistence store is not initialized.",
            )
        return rt.chat_store

    async def _resolve_identity(
        store: ChatStore,
        authorization: str | None,
        x_client_id: str | None,
        *,
        require_identity: bool = True,
    ) -> RequestIdentity:
        try:
            return await asyncio.to_thread(
                store.resolve_identity,
                authorization=authorization,
                client_id=x_client_id,
                require_identity=require_identity,
            )
        except StoreError as exc:
            raise _translate_store_error(exc) from exc

    # -----------------------------------------------------------------------
    # 1. Health & Diagnostics
    # -----------------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        rt = _get_runtime(request)
        pdf_available = rt.settings.resolved_pdf_path.is_file()
        chunk_count = rt.chunk_count
        storage_mode = (
            rt.chat_store.storage_mode
            if rt.chat_store is not None
            else ("supabase" if rt.settings.supabase_enabled else "local_fallback")
        )
        is_healthy = chunk_count > 0 and pdf_available and rt.startup_error is None
        return HealthResponse(
            status="ok" if is_healthy else "degraded",
            chunk_count=chunk_count,
            pdf_available=pdf_available,
            gemini_configured=rt.gemini_configured,
            primary_model=rt.settings.gemini_primary_model,
            fallback_model=rt.settings.gemini_fallback_model,
            storage_mode=storage_mode,
        )

    # -----------------------------------------------------------------------
    # 2. Mandatory NidusLab Grading Contract (`POST /ask`)
    # -----------------------------------------------------------------------

    @app.post(
        "/ask",
        response_model=AskResponse,
        tags=["Grading Contract"],
        summary="Ask a question grounded strictly in Machine_Learning_Essentials.pdf",
    )
    async def ask_question(request: Request, payload: AskRequest) -> AskResponse:
        rt = _get_runtime(request)
        rag = _require_rag(rt)

        try:
            rag_answer = await asyncio.wait_for(
                rag.aask(payload.question),
                timeout=rt.ask_timeout_seconds,
            )
        except GeminiConfigError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"LLM service temporarily unavailable (rate limit or upstream error): {exc}",
            ) from exc
        except GeminiClientError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except (asyncio.TimeoutError, TimeoutError) as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Timed out while generating an answer. Please retry.",
            ) from exc
        except Exception as exc:
            logger.exception("Unhandled error in POST /ask: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal server error while answering the question.",
            ) from exc

        return rag_answer.to_ask_response()

    # -----------------------------------------------------------------------
    # 3. Web UI SSE Streaming Endpoint (`POST /api/chat/stream`)
    # -----------------------------------------------------------------------

    @app.post(
        "/api/chat/stream",
        tags=["Chat UI"],
        summary="Stream grounded RAG answer via SSE with auto-persistence",
    )
    async def chat_stream(
        request: Request,
        payload: ChatStreamRequest,
        authorization: str | None = Header(default=None, alias="Authorization"),
        x_client_id: str | None = Header(default=None, alias="X-Client-ID"),
    ) -> StreamingResponse:
        rt = _get_runtime(request)
        rag = _require_rag(rt)
        store = _require_store(rt)

        # Validate headers upfront so invalid tokens return HTTP 401 cleanly before SSE starts
        identity = await _resolve_identity(
            store,
            authorization,
            x_client_id,
            require_identity=bool(payload.session_id),
        )

        active_session: SessionRecord | None = None
        effective_history: list[ChatHistoryMessage] = list(payload.history)

        if payload.session_id:
            try:
                existing = await asyncio.to_thread(
                    store.get_session,
                    payload.session_id,
                    client_id=identity.client_id,
                    user_id=identity.user_id,
                )
            except StoreError as exc:
                raise _translate_store_error(exc) from exc
            if existing is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Session '{payload.session_id}' not found.",
                )
            active_session = existing

            # Load stored history for follow-up context if the client omitted `history`
            if not effective_history:
                try:
                    prior_msgs = await asyncio.to_thread(
                        store.list_messages,
                        active_session.id,
                        client_id=identity.client_id,
                        user_id=identity.user_id,
                    )
                    effective_history = [
                        ChatHistoryMessage(role=m.role, content=m.content[:8000])
                        for m in prior_msgs[-8:]
                        if m.content.strip()
                    ]
                except StoreError:
                    logger.warning(
                        "Failed to load prior history for session %s", active_session.id
                    )

            # Auto-title untitled sessions on first question
            if active_session.title.strip().lower() == "new chat":
                try:
                    active_session = await asyncio.to_thread(
                        store.update_session_title,
                        active_session.id,
                        auto_title_from_question(payload.question),
                        client_id=identity.client_id,
                        user_id=identity.user_id,
                    )
                except StoreError:
                    logger.warning(
                        "Could not auto-title session %s", active_session.id
                    )
        elif identity.user_id or identity.client_id:
            # Auto-create a persistent session for browser guests and signed-in users
            try:
                active_session = await asyncio.to_thread(
                    store.create_session,
                    client_id=identity.client_id,
                    user_id=identity.user_id,
                    title=auto_title_from_question(payload.question),
                )
            except StoreError as exc:
                raise _translate_store_error(exc) from exc

        # Persist user turn immediately before streaming starts
        if active_session is not None:
            try:
                await asyncio.to_thread(
                    store.add_message,
                    active_session.id,
                    "user",
                    payload.question,
                    client_id=identity.client_id,
                    user_id=identity.user_id,
                )
            except StoreError as exc:
                logger.warning("Failed to persist user message: %s", exc)

        async def event_generator() -> AsyncIterator[str]:
            if active_session is not None:
                yield _format_sse(
                    "status",
                    {
                        "stage": "session",
                        "session_id": active_session.id,
                        "title": active_session.title,
                        "message": "Session ready.",
                    },
                )

            try:
                async for ev in rag.astream(
                    payload.question, history=effective_history or None
                ):
                    event_name = str(ev.get("event", "status"))
                    event_data = dict(ev.get("data") or {})

                    if event_name == "done":
                        assistant_msg_id: str | None = None
                        if active_session is not None:
                            try:
                                saved_msg = await asyncio.to_thread(
                                    store.add_message,
                                    active_session.id,
                                    "assistant",
                                    str(event_data.get("answer", "")),
                                    sources=event_data.get("rich_sources")
                                    or event_data.get("sources")
                                    or [],
                                    math_trace=event_data.get("math_trace") or None,
                                    metrics=event_data.get("metrics") or None,
                                    client_id=identity.client_id,
                                    user_id=identity.user_id,
                                )
                                assistant_msg_id = saved_msg.id
                            except StoreError as exc:
                                logger.warning(
                                    "Failed to persist assistant message: %s", exc
                                )
                        if active_session is not None:
                            event_data["session_id"] = active_session.id
                            event_data["session_title"] = active_session.title
                        if assistant_msg_id is not None:
                            event_data["message_id"] = assistant_msg_id

                    yield _format_sse(event_name, event_data)

            except GeminiConfigError as exc:
                yield _format_sse(
                    "error",
                    {
                        "code": "gemini_not_configured",
                        "detail": str(exc),
                    },
                )
            except GeminiUnavailableError as exc:
                yield _format_sse(
                    "error",
                    {
                        "code": "service_unavailable",
                        "detail": f"LLM service temporarily unavailable: {exc}",
                    },
                )
            except (asyncio.TimeoutError, TimeoutError):
                yield _format_sse(
                    "error",
                    {
                        "code": "timeout",
                        "detail": "Timed out while streaming the response. Please retry.",
                    },
                )
            except Exception as exc:
                logger.exception("Unhandled error during SSE stream: %s", exc)
                yield _format_sse(
                    "error",
                    {
                        "code": "internal_error",
                        "detail": "An unexpected error occurred while generating the answer.",
                    },
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # -----------------------------------------------------------------------
    # 4. Session Persistence CRUD & Guest-to-Account Claiming
    # -----------------------------------------------------------------------

    @app.get(
        "/api/sessions",
        response_model=list[SessionRecord],
        tags=["Sessions"],
    )
    async def list_sessions(
        request: Request,
        authorization: str | None = Header(default=None, alias="Authorization"),
        x_client_id: str | None = Header(default=None, alias="X-Client-ID"),
    ) -> list[SessionRecord]:
        rt = _get_runtime(request)
        store = _require_store(rt)
        identity = await _resolve_identity(store, authorization, x_client_id)
        try:
            return await asyncio.to_thread(
                store.list_sessions,
                client_id=identity.client_id,
                user_id=identity.user_id,
            )
        except StoreError as exc:
            raise _translate_store_error(exc) from exc

    @app.post(
        "/api/sessions",
        response_model=SessionRecord,
        status_code=status.HTTP_201_CREATED,
        tags=["Sessions"],
    )
    async def create_session(
        request: Request,
        payload: SessionCreateRequest | None = None,
        authorization: str | None = Header(default=None, alias="Authorization"),
        x_client_id: str | None = Header(default=None, alias="X-Client-ID"),
    ) -> SessionRecord:
        rt = _get_runtime(request)
        store = _require_store(rt)
        identity = await _resolve_identity(store, authorization, x_client_id)
        title = payload.title if payload is not None else "New chat"
        try:
            return await asyncio.to_thread(
                store.create_session,
                client_id=identity.client_id,
                user_id=identity.user_id,
                title=title,
            )
        except StoreError as exc:
            raise _translate_store_error(exc) from exc

    @app.post(
        "/api/sessions/claim",
        response_model=ClaimResponse,
        tags=["Sessions"],
        summary="Migrate anonymous X-Client-ID sessions to authenticated Supabase account",
    )
    async def claim_sessions(
        request: Request,
        authorization: str | None = Header(default=None, alias="Authorization"),
        x_client_id: str | None = Header(default=None, alias="X-Client-ID"),
    ) -> ClaimResponse:
        rt = _get_runtime(request)
        store = _require_store(rt)

        if not authorization or not authorization.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authorization: Bearer <token> header is required to claim sessions.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        identity = await _resolve_identity(
            store, authorization, x_client_id, require_identity=True
        )
        if not identity.user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Valid authenticated user token is required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not identity.client_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="X-Client-ID header is required to identify guest sessions to claim.",
            )

        try:
            claimed_count = await asyncio.to_thread(
                store.claim_sessions, identity.client_id, identity.user_id
            )
        except StoreError as exc:
            raise _translate_store_error(exc) from exc

        return ClaimResponse(claimed_count=claimed_count)

    @app.get(
        "/api/sessions/{session_id}/messages",
        response_model=list[MessageRecord],
        tags=["Sessions"],
    )
    async def list_session_messages(
        request: Request,
        session_id: str,
        authorization: str | None = Header(default=None, alias="Authorization"),
        x_client_id: str | None = Header(default=None, alias="X-Client-ID"),
    ) -> list[MessageRecord]:
        rt = _get_runtime(request)
        store = _require_store(rt)
        identity = await _resolve_identity(store, authorization, x_client_id)
        try:
            return await asyncio.to_thread(
                store.list_messages,
                session_id,
                client_id=identity.client_id,
                user_id=identity.user_id,
            )
        except StoreError as exc:
            raise _translate_store_error(exc) from exc

    @app.patch(
        "/api/sessions/{session_id}",
        response_model=SessionRecord,
        tags=["Sessions"],
    )
    async def update_session(
        request: Request,
        session_id: str,
        payload: SessionUpdateRequest,
        authorization: str | None = Header(default=None, alias="Authorization"),
        x_client_id: str | None = Header(default=None, alias="X-Client-ID"),
    ) -> SessionRecord:
        rt = _get_runtime(request)
        store = _require_store(rt)
        identity = await _resolve_identity(store, authorization, x_client_id)
        try:
            return await asyncio.to_thread(
                store.update_session_title,
                session_id,
                payload.title,
                client_id=identity.client_id,
                user_id=identity.user_id,
            )
        except StoreError as exc:
            raise _translate_store_error(exc) from exc

    @app.delete(
        "/api/sessions/{session_id}",
        tags=["Sessions"],
    )
    async def delete_session(
        request: Request,
        session_id: str,
        authorization: str | None = Header(default=None, alias="Authorization"),
        x_client_id: str | None = Header(default=None, alias="X-Client-ID"),
    ) -> JSONResponse:
        rt = _get_runtime(request)
        store = _require_store(rt)
        identity = await _resolve_identity(store, authorization, x_client_id)
        try:
            await asyncio.to_thread(
                store.delete_session,
                session_id,
                client_id=identity.client_id,
                user_id=identity.user_id,
            )
        except StoreError as exc:
            raise _translate_store_error(exc) from exc
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"deleted": True, "session_id": session_id},
        )

    # -----------------------------------------------------------------------
    # 5. Visual Assets (Cropped Figures & Tables) + Full PDF Page Renderer
    # -----------------------------------------------------------------------

    @app.get(
        "/api/assets/{category}/{filename}",
        tags=["Visual Assets"],
        summary="Serve cropped 300-DPI PNG for a figure or table",
    )
    async def get_visual_asset(
        request: Request,
        category: str,
        filename: str,
    ) -> FileResponse:
        rt = _get_runtime(request)
        category_dirs = {
            "figures": rt.figures_dir,
            "tables": rt.tables_dir,
        }
        base_dir = category_dirs.get(category)
        if base_dir is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Asset category must be 'figures' or 'tables'.",
            )

        if not _SAFE_ASSET_FILENAME_RE.match(filename) or ".." in filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid asset filename.",
            )

        resolved_base = base_dir.resolve()
        candidate = (resolved_base / filename).resolve()
        if candidate.parent != resolved_base or not candidate.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Asset '{category}/{filename}' not found.",
            )

        return FileResponse(
            path=candidate,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get(
        "/api/pdf/page/{page}",
        tags=["Visual Assets"],
        summary="Render a 1-indexed PDF page (1..48) as PNG",
    )
    async def get_pdf_page(
        request: Request,
        page: int = PathParam(..., ge=1, le=48, description="1-indexed PDF page (1..48)."),
        dpi: int = Query(default=150, ge=72, le=300, description="Render DPI (72..300)."),
    ) -> Response:
        rt = _get_runtime(request)
        pdf_path = rt.settings.resolved_pdf_path
        if not pdf_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Source PDF is missing at {pdf_path}.",
            )

        try:
            png_bytes = await asyncio.to_thread(
                _render_pdf_page_png, str(pdf_path), page, dpi
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception("Failed to render PDF page %d: %s", page, exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to render PDF page {page}.",
            ) from exc

        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    return app


app = create_app()
