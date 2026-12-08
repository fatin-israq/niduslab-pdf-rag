"""Dual-mode chat history persistence: Supabase PostgreSQL + automatic SQLite fallback.

Supports:
1. Anonymous per-browser chat history scoped by `X-Client-ID` (`user_id IS NULL`).
2. Optional authenticated account mode via `Authorization: Bearer <supabase_jwt>`
   verified through `supabase.auth.get_user(jwt)`, scoped to `user_id = user.id`.
3. Seamless guest-to-account migration via `claim_sessions(client_id, user_id)`
   (`UPDATE chat_sessions SET user_id = :user_id WHERE client_id = :client_id AND user_id IS NULL`).
4. Automatic zero-config local SQLite fallback when `SUPABASE_URL` / keys are omitted
   so evaluators can run the backend and `/ask` without external cloud dependencies.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from backend.app.config import Settings, get_settings
from backend.app.schemas import MessageRecord, MessageRole, SessionRecord

logger = logging.getLogger(__name__)

MAX_CLIENT_ID_LENGTH = 128
MAX_SESSION_TITLE_LENGTH = 120


class StoreError(RuntimeError):
    """Base error for persistence store operations."""


class UnauthorizedError(StoreError):
    """Raised when an Authorization Bearer token is missing, invalid, or expired."""


class IdentityRequiredError(StoreError):
    """Raised when neither an authenticated user nor a valid X-Client-ID is supplied."""


class SessionNotFoundError(StoreError):
    """Raised when a session does not exist or is not owned by the caller."""


@dataclass(frozen=True)
class RequestIdentity:
    """Resolved caller identity for session and streaming endpoints."""

    client_id: str | None
    user_id: str | None

    @property
    def is_authenticated(self) -> bool:
        return bool(self.user_id)

    @property
    def effective_client_id(self) -> str:
        if self.client_id:
            return self.client_id
        if self.user_id:
            return f"user:{self.user_id}"
        raise IdentityRequiredError("X-Client-ID header or Bearer token is required.")


TokenVerifier = Callable[[str], str]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def sanitize_client_id(raw: str | None) -> str | None:
    """Validate and normalize an `X-Client-ID` header value."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_CLIENT_ID_LENGTH:
        raise IdentityRequiredError(
            f"X-Client-ID exceeds maximum length of {MAX_CLIENT_ID_LENGTH} characters."
        )
    return cleaned


def extract_bearer_token(authorization: str | None) -> str | None:
    """Parse `Authorization: Bearer <jwt>` header; raise UnauthorizedError if malformed."""
    if authorization is None:
        return None
    stripped = authorization.strip()
    if not stripped:
        return None
    parts = stripped.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise UnauthorizedError(
            "Invalid Authorization header format. Expected 'Bearer <token>'."
        )
    return parts[1].strip()


def auto_title_from_question(question: str, max_len: int = 64) -> str:
    """Generate a concise session title from the first user question."""
    collapsed = " ".join((question or "").split()).strip()
    if not collapsed:
        return "New chat"
    if len(collapsed) <= max_len:
        return collapsed
    cut = collapsed[: max_len - 1].rsplit(" ", 1)[0].strip()
    if not cut:
        cut = collapsed[: max_len - 1].strip()
    return f"{cut}…"


def _row_to_session(row: dict[str, Any]) -> SessionRecord:
    return SessionRecord(
        id=str(row["id"]),
        client_id=str(row["client_id"]),
        user_id=str(row["user_id"]) if row.get("user_id") is not None else None,
        title=str(row.get("title") or "New chat"),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _decode_json_field(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default
    return default


def _row_to_message(row: dict[str, Any]) -> MessageRecord:
    return MessageRecord(
        id=str(row["id"]),
        session_id=str(row["session_id"]),
        role=row["role"],
        content=str(row["content"]),
        sources=_decode_json_field(row.get("sources"), []),
        math_trace=_decode_json_field(row.get("math_trace"), None),
        metrics=_decode_json_field(row.get("metrics"), None),
        created_at=str(row["created_at"]),
    )


_SQLITE_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    user_id TEXT,
    title TEXT NOT NULL DEFAULT 'New chat',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_client_id
    ON chat_sessions (client_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_id
    ON chat_sessions (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]',
    math_trace TEXT,
    metrics TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
    ON chat_messages (session_id, created_at ASC);

CREATE TRIGGER IF NOT EXISTS trg_touch_chat_session
AFTER INSERT ON chat_messages
FOR EACH ROW
BEGIN
    UPDATE chat_sessions
       SET updated_at = NEW.created_at
     WHERE id = NEW.session_id;
END;
"""


class ChatStore:
    """Dual-mode persistence store for chat sessions and messages.

    Uses Supabase when configured (`SUPABASE_URL` + service role or anon key) and
    automatically falls back to a local SQLite database otherwise.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        use_supabase: bool | None = None,
        supabase_client: Any | None = None,
        sqlite_path: str | Path | None = None,
        token_verifier: TokenVerifier | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._token_verifier = token_verifier
        self._lock = threading.RLock()
        self._supabase: Any | None = None
        self._sqlite_conn: sqlite3.Connection | None = None
        self._sqlite_path: str | None = None

        should_use_supabase = (
            use_supabase
            if use_supabase is not None
            else (supabase_client is not None or self._settings.supabase_enabled)
        )

        if should_use_supabase:
            if supabase_client is not None:
                self._supabase = supabase_client
                self._storage_mode: Literal["supabase", "local_fallback"] = "supabase"
            else:
                self._init_supabase()
        else:
            self._init_sqlite(sqlite_path)

    def _init_supabase(self) -> None:
        from supabase import create_client

        url = self._settings.supabase_url.strip()
        # Prefer service_role key on the trusted FastAPI backend so both anonymous guest
        # sessions (user_id IS NULL) and JWT-verified account sessions work cleanly under RLS.
        key = (
            self._settings.supabase_service_role_key.strip()
            or self._settings.supabase_anon_key.strip()
        )
        if not url or not key:
            logger.warning(
                "Supabase credentials incomplete; falling back to local SQLite store."
            )
            self._init_sqlite(None)
            return

        self._supabase = create_client(url, key)
        self._storage_mode = "supabase"
        logger.info("ChatStore initialized in Supabase mode (%s).", url)

    def _init_sqlite(self, sqlite_path: str | Path | None) -> None:
        if sqlite_path is None:
            resolved = self._settings.resolved_local_db_path
            resolved.parent.mkdir(parents=True, exist_ok=True)
            db_str = str(resolved)
        elif str(sqlite_path) == ":memory:":
            db_str = ":memory:"
        else:
            resolved = Path(sqlite_path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            db_str = str(resolved)

        self._sqlite_path = db_str
        conn = sqlite3.connect(db_str, check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        if db_str != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(_SQLITE_SCHEMA_SQL)
        conn.commit()
        self._sqlite_conn = conn
        self._storage_mode = "local_fallback"
        logger.info("ChatStore initialized in local SQLite fallback mode (%s).", db_str)

    @property
    def storage_mode(self) -> Literal["supabase", "local_fallback"]:
        return self._storage_mode

    def close(self) -> None:
        with self._lock:
            if self._sqlite_conn is not None:
                self._sqlite_conn.close()
                self._sqlite_conn = None

    # -----------------------------------------------------------------------
    # Identity & JWT Verification
    # -----------------------------------------------------------------------

    def verify_jwt(self, token: str) -> str:
        """Verify a Supabase JWT and return the authenticated `user_id`."""
        clean_token = (token or "").strip()
        if not clean_token:
            raise UnauthorizedError("Bearer token must not be empty.")

        if self._token_verifier is not None:
            uid = self._token_verifier(clean_token)
            if not uid:
                raise UnauthorizedError("Invalid or expired authentication token.")
            return str(uid)

        if self._supabase is None:
            raise UnauthorizedError(
                "Supabase authentication is not configured on this server."
            )

        try:
            response = self._supabase.auth.get_user(clean_token)
        except Exception as exc:
            logger.warning("Supabase JWT verification failed: %s", exc)
            raise UnauthorizedError("Invalid or expired Supabase session token.") from exc

        user = getattr(response, "user", None)
        user_id = getattr(user, "id", None) if user is not None else None
        if not user_id:
            raise UnauthorizedError("Unable to resolve user from Supabase token.")
        return str(user_id)

    def resolve_identity(
        self,
        *,
        authorization: str | None = None,
        client_id: str | None = None,
        require_identity: bool = True,
    ) -> RequestIdentity:
        """Resolve `(client_id, user_id)` from `Authorization` and `X-Client-ID` headers."""
        sanitized_client_id = sanitize_client_id(client_id)
        token = extract_bearer_token(authorization)
        user_id = self.verify_jwt(token) if token is not None else None

        if require_identity and not user_id and not sanitized_client_id:
            raise IdentityRequiredError(
                "Provide either an 'X-Client-ID' header for guest mode or an "
                "'Authorization: Bearer <token>' header."
            )
        return RequestIdentity(client_id=sanitized_client_id, user_id=user_id)

    # -----------------------------------------------------------------------
    # Ownership Guard Helpers
    # -----------------------------------------------------------------------

    def _check_scope(
        self, client_id: str | None, user_id: str | None
    ) -> tuple[str | None, str | None]:
        clean_uid = str(user_id).strip() if user_id else None
        clean_cid = sanitize_client_id(client_id)
        if not clean_uid and not clean_cid:
            raise IdentityRequiredError(
                "Either user_id or client_id is required to access sessions."
            )
        return clean_cid, clean_uid

    def _is_owner(
        self,
        session: SessionRecord,
        *,
        client_id: str | None,
        user_id: str | None,
    ) -> bool:
        if user_id:
            return session.user_id == user_id
        return session.user_id is None and session.client_id == client_id

    # -----------------------------------------------------------------------
    # Session CRUD
    # -----------------------------------------------------------------------

    def list_sessions(
        self,
        *,
        client_id: str | None = None,
        user_id: str | None = None,
    ) -> list[SessionRecord]:
        """List sessions owned by `user_id` (authenticated) or `client_id` (guest)."""
        clean_cid, clean_uid = self._check_scope(client_id, user_id)

        if self._storage_mode == "supabase":
            assert self._supabase is not None
            query = self._supabase.table("chat_sessions").select("*")
            if clean_uid:
                query = query.eq("user_id", clean_uid)
            else:
                query = query.eq("client_id", clean_cid).is_("user_id", "null")
            resp = query.order("updated_at", desc=True).execute()
            return [_row_to_session(r) for r in (resp.data or [])]

        with self._lock:
            assert self._sqlite_conn is not None
            if clean_uid:
                rows = self._sqlite_conn.execute(
                    """
                    SELECT id, client_id, user_id, title, created_at, updated_at
                      FROM chat_sessions
                     WHERE user_id = ?
                     ORDER BY updated_at DESC, rowid DESC
                    """,
                    (clean_uid,),
                ).fetchall()
            else:
                rows = self._sqlite_conn.execute(
                    """
                    SELECT id, client_id, user_id, title, created_at, updated_at
                      FROM chat_sessions
                     WHERE client_id = ? AND user_id IS NULL
                     ORDER BY updated_at DESC, rowid DESC
                    """,
                    (clean_cid,),
                ).fetchall()
            return [_row_to_session(dict(r)) for r in rows]

    def create_session(
        self,
        *,
        client_id: str | None = None,
        user_id: str | None = None,
        title: str = "New chat",
    ) -> SessionRecord:
        """Create a new guest or authenticated chat session."""
        clean_cid, clean_uid = self._check_scope(client_id, user_id)
        effective_cid = clean_cid or f"user:{clean_uid}"
        clean_title = (title or "New chat").strip()[:MAX_SESSION_TITLE_LENGTH] or "New chat"

        if self._storage_mode == "supabase":
            assert self._supabase is not None
            payload: dict[str, Any] = {
                "client_id": effective_cid,
                "user_id": clean_uid,
                "title": clean_title,
            }
            resp = self._supabase.table("chat_sessions").insert(payload).execute()
            data = resp.data or []
            if not data:
                raise StoreError("Supabase failed to return created chat session.")
            return _row_to_session(data[0])

        session_id = str(uuid.uuid4())
        now = _utc_now_iso()
        with self._lock:
            assert self._sqlite_conn is not None
            self._sqlite_conn.execute(
                """
                INSERT INTO chat_sessions (id, client_id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, effective_cid, clean_uid, clean_title, now, now),
            )
            self._sqlite_conn.commit()
        return SessionRecord(
            id=session_id,
            client_id=effective_cid,
            user_id=clean_uid,
            title=clean_title,
            created_at=now,
            updated_at=now,
        )

    def get_session(
        self,
        session_id: str,
        *,
        client_id: str | None = None,
        user_id: str | None = None,
    ) -> SessionRecord | None:
        """Fetch a single session if it exists and belongs to the caller."""
        clean_cid, clean_uid = self._check_scope(client_id, user_id)
        if not session_id or not _is_valid_uuid(session_id):
            return None

        if self._storage_mode == "supabase":
            assert self._supabase is not None
            query = self._supabase.table("chat_sessions").select("*").eq("id", session_id)
            if clean_uid:
                query = query.eq("user_id", clean_uid)
            else:
                query = query.eq("client_id", clean_cid).is_("user_id", "null")
            resp = query.execute()
            rows = resp.data or []
            return _row_to_session(rows[0]) if rows else None

        with self._lock:
            assert self._sqlite_conn is not None
            row = self._sqlite_conn.execute(
                """
                SELECT id, client_id, user_id, title, created_at, updated_at
                  FROM chat_sessions
                 WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            session = _row_to_session(dict(row))
            if not self._is_owner(session, client_id=clean_cid, user_id=clean_uid):
                return None
            return session

    def update_session_title(
        self,
        session_id: str,
        title: str,
        *,
        client_id: str | None = None,
        user_id: str | None = None,
    ) -> SessionRecord:
        """Rename a session after verifying ownership."""
        clean_cid, clean_uid = self._check_scope(client_id, user_id)
        existing = self.get_session(session_id, client_id=clean_cid, user_id=clean_uid)
        if existing is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")

        clean_title = title.strip()[:MAX_SESSION_TITLE_LENGTH]
        if not clean_title:
            raise ValueError("Session title must not be empty.")
        now = _utc_now_iso()

        if self._storage_mode == "supabase":
            assert self._supabase is not None
            query = (
                self._supabase.table("chat_sessions")
                .update({"title": clean_title, "updated_at": now})
                .eq("id", session_id)
            )
            if clean_uid:
                query = query.eq("user_id", clean_uid)
            else:
                query = query.eq("client_id", clean_cid).is_("user_id", "null")
            resp = query.execute()
            rows = resp.data or []
            if not rows:
                raise SessionNotFoundError(f"Session '{session_id}' not found.")
            return _row_to_session(rows[0])

        with self._lock:
            assert self._sqlite_conn is not None
            self._sqlite_conn.execute(
                """
                UPDATE chat_sessions
                   SET title = ?, updated_at = ?
                 WHERE id = ?
                """,
                (clean_title, now, session_id),
            )
            self._sqlite_conn.commit()
        return SessionRecord(
            id=existing.id,
            client_id=existing.client_id,
            user_id=existing.user_id,
            title=clean_title,
            created_at=existing.created_at,
            updated_at=now,
        )

    def delete_session(
        self,
        session_id: str,
        *,
        client_id: str | None = None,
        user_id: str | None = None,
    ) -> bool:
        """Delete a session (cascading its messages) after verifying ownership."""
        clean_cid, clean_uid = self._check_scope(client_id, user_id)
        existing = self.get_session(session_id, client_id=clean_cid, user_id=clean_uid)
        if existing is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")

        if self._storage_mode == "supabase":
            assert self._supabase is not None
            query = self._supabase.table("chat_sessions").delete().eq("id", session_id)
            if clean_uid:
                query = query.eq("user_id", clean_uid)
            else:
                query = query.eq("client_id", clean_cid).is_("user_id", "null")
            query.execute()
            return True

        with self._lock:
            assert self._sqlite_conn is not None
            self._sqlite_conn.execute(
                "DELETE FROM chat_sessions WHERE id = ?", (session_id,)
            )
            self._sqlite_conn.commit()
        return True

    # -----------------------------------------------------------------------
    # Messages CRUD
    # -----------------------------------------------------------------------

    def list_messages(
        self,
        session_id: str,
        *,
        client_id: str | None = None,
        user_id: str | None = None,
    ) -> list[MessageRecord]:
        """List chronological messages in a session after verifying ownership."""
        clean_cid, clean_uid = self._check_scope(client_id, user_id)
        existing = self.get_session(session_id, client_id=clean_cid, user_id=clean_uid)
        if existing is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")

        if self._storage_mode == "supabase":
            assert self._supabase is not None
            resp = (
                self._supabase.table("chat_messages")
                .select("*")
                .eq("session_id", session_id)
                .order("created_at", desc=False)
                .execute()
            )
            return [_row_to_message(r) for r in (resp.data or [])]

        with self._lock:
            assert self._sqlite_conn is not None
            rows = self._sqlite_conn.execute(
                """
                SELECT id, session_id, role, content, sources, math_trace, metrics, created_at
                  FROM chat_messages
                 WHERE session_id = ?
                 ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
            return [_row_to_message(dict(r)) for r in rows]

    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        *,
        sources: list[dict[str, Any]] | None = None,
        math_trace: list[dict[str, Any]] | None = None,
        metrics: dict[str, Any] | None = None,
        client_id: str | None = None,
        user_id: str | None = None,
    ) -> MessageRecord:
        """Append a message to an owned session and bump session `updated_at`."""
        clean_cid, clean_uid = self._check_scope(client_id, user_id)
        existing = self.get_session(session_id, client_id=clean_cid, user_id=clean_uid)
        if existing is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")

        sources_val = sources if sources is not None else []

        if self._storage_mode == "supabase":
            assert self._supabase is not None
            payload: dict[str, Any] = {
                "session_id": session_id,
                "role": role,
                "content": content,
                "sources": sources_val,
                "math_trace": math_trace,
                "metrics": metrics,
            }
            resp = self._supabase.table("chat_messages").insert(payload).execute()
            rows = resp.data or []
            if not rows:
                raise StoreError("Supabase failed to return inserted chat message.")
            return _row_to_message(rows[0])

        msg_id = str(uuid.uuid4())
        now = _utc_now_iso()
        with self._lock:
            assert self._sqlite_conn is not None
            self._sqlite_conn.execute(
                """
                INSERT INTO chat_messages
                    (id, session_id, role, content, sources, math_trace, metrics, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    session_id,
                    role,
                    content,
                    json.dumps(sources_val, ensure_ascii=False),
                    json.dumps(math_trace, ensure_ascii=False)
                    if math_trace is not None
                    else None,
                    json.dumps(metrics, ensure_ascii=False)
                    if metrics is not None
                    else None,
                    now,
                ),
            )
            self._sqlite_conn.commit()
        return MessageRecord(
            id=msg_id,
            session_id=session_id,
            role=role,
            content=content,
            sources=sources_val,
            math_trace=math_trace,
            metrics=metrics,
            created_at=now,
        )

    # -----------------------------------------------------------------------
    # Guest-to-Account Migration
    # -----------------------------------------------------------------------

    def claim_sessions(self, client_id: str, user_id: str) -> int:
        """Migrate all anonymous sessions for `client_id` (`user_id IS NULL`) to `user_id`.

        Returns the number of sessions claimed.
        """
        clean_cid = sanitize_client_id(client_id)
        if not clean_cid:
            raise IdentityRequiredError(
                "X-Client-ID header is required to claim guest sessions."
            )
        clean_uid = (user_id or "").strip()
        if not clean_uid:
            raise UnauthorizedError(
                "Authenticated user_id is required to claim guest sessions."
            )

        now = _utc_now_iso()

        if self._storage_mode == "supabase":
            assert self._supabase is not None
            resp = (
                self._supabase.table("chat_sessions")
                .update({"user_id": clean_uid, "updated_at": now})
                .eq("client_id", clean_cid)
                .is_("user_id", "null")
                .execute()
            )
            return len(resp.data or [])

        with self._lock:
            assert self._sqlite_conn is not None
            cursor = self._sqlite_conn.execute(
                """
                UPDATE chat_sessions
                   SET user_id = ?, updated_at = ?
                 WHERE client_id = ? AND user_id IS NULL
                """,
                (clean_uid, now, clean_cid),
            )
            self._sqlite_conn.commit()
            return int(cursor.rowcount or 0)
