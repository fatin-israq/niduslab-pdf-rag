"""Application settings loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve project root: <repo>/backend/app/config.py -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
DATA_DIR = BACKEND_DIR / "data"
ASSETS_DIR = DATA_DIR / "assets"
FIGURES_DIR = ASSETS_DIR / "figures"
TABLES_DIR = ASSETS_DIR / "tables"


class Settings(BaseSettings):
    """Centralized configuration for ingestion, retrieval, Gemini agent, and API."""

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API (google-genai SDK >= 3.5.0)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_primary_model: str = Field(
        default="gemini-4-hydrogen", alias="GEMINI_PRIMARY_MODEL"
    )
    gemini_fallback_model: str = Field(
        default="gemini-3.5-flash-lite", alias="GEMINI_FALLBACK_MODEL"
    )

    # Supabase persistence (optional — falls back to local SQLite if unset)
    supabase_url: str = Field(default="", alias="SUPABASE_URL")
    supabase_anon_key: str = Field(default="", alias="SUPABASE_ANON_KEY")
    supabase_service_role_key: str = Field(
        default="", alias="SUPABASE_SERVICE_ROLE_KEY"
    )

    # Server & CORS
    backend_host: str = Field(default="0.0.0.0", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="CORS_ORIGINS",
    )

    # Paths
    pdf_path: str = Field(
        default="Machine_Learning_Essentials.pdf", alias="PDF_PATH"
    )
    local_db_path: str = Field(
        default="backend/data/local_chat.sqlite3", alias="LOCAL_DB_PATH"
    )

    # Local ONNX embeddings & reranker
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    reranker_model: str = Field(default="Xenova/ms-marco-MiniLM-L-6-v2")

    @property
    def resolved_pdf_path(self) -> Path:
        path = Path(self.pdf_path)
        if path.is_absolute():
            return path
        repo_candidate = (REPO_ROOT / path).resolve()
        if repo_candidate.is_file():
            return repo_candidate
        data_candidate = (DATA_DIR / path.name).resolve()
        if data_candidate.is_file():
            return data_candidate
        return repo_candidate

    @property
    def resolved_local_db_path(self) -> Path:
        path = Path(self.local_db_path)
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def supabase_enabled(self) -> bool:
        return bool(
            self.supabase_url
            and (self.supabase_service_role_key or self.supabase_anon_key)
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
