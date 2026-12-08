"""Database persistence layer (Supabase Postgres + local SQLite fallback)."""

from backend.app.db.supabase_store import (
    ChatStore,
    IdentityRequiredError,
    RequestIdentity,
    SessionNotFoundError,
    StoreError,
    UnauthorizedError,
    auto_title_from_question,
)

__all__ = [
    "ChatStore",
    "IdentityRequiredError",
    "RequestIdentity",
    "SessionNotFoundError",
    "StoreError",
    "UnauthorizedError",
    "auto_title_from_question",
]
