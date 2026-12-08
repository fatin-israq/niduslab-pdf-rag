"""Local dense (fastembed + FAISS) and sparse (BM25Okapi) index builder and loader.

Uses `fastembed` (`BAAI/bge-small-en-v1.5`, 384-d) for normalized dense vectors
stored in a `faiss.IndexFlatIP` cosine-similarity index, paired with `rank-bm25`
(`BM25Okapi`) using an ML-symbol-preserving tokenizer.

Persists artifacts to:
- `backend/data/index.faiss`
- `backend/data/index_meta.json`
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from backend.app.config import DATA_DIR, get_settings
from backend.app.ingestion.chunker import Chunk, load_chunks

DEFAULT_FAISS_PATH = DATA_DIR / "index.faiss"
DEFAULT_META_PATH = DATA_DIR / "index_meta.json"
DEFAULT_CACHE_DIR = DATA_DIR / ".cache" / "fastembed"

# Match exact ML symbols, dotted labels/numbers, hyphenated terms, currency, and words:
# e.g. "a.1.1", "7.1.1", "0.45", "40k", "k-nn", "house-price", "ŷ", "$1000", "m2"
_TOKEN_RE = re.compile(
    r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*"
    r"|\$[0-9]+(?:\.[0-9]+)?"
    r"|[ŷσρημλθ]",
    re.IGNORECASE,
)

# Normalize UK textbook spellings <-> US query spellings so BM25 matches both seamlessly
_UK_TO_US_EXACT = {
    "neighbours": "neighbors",
    "neighbour": "neighbor",
    "centre": "center",
    "centres": "centers",
    "labelled": "labeled",
    "labelling": "labeling",
    "modelling": "modeling",
    "modelled": "modeled",
    "specialised": "specialized",
    "generalised": "generalized",
    "generalises": "generalizes",
    "minimised": "minimized",
    "minimises": "minimizes",
    "minimising": "minimizing",
    "maximised": "maximized",
    "maximises": "maximizes",
    "maximising": "maximizing",
    "normalised": "normalized",
    "normalises": "normalizes",
    "normalising": "normalizing",
    "optimised": "optimized",
    "optimises": "optimizes",
    "optimising": "optimizing",
    "regularised": "regularized",
    "standardised": "standardized",
    "visualised": "visualized",
    "behaviour": "behavior",
    "colours": "colors",
    "colour": "color",
    "metres": "meters",
    "metre": "meter",
    "m²": "m2",
}

_UK_SUFFIX_RULES = (
    ("isation", "ization"),
    ("isations", "izations"),
    ("ise", "ize"),
)


def _normalize_token(tok: str) -> str:
    t = tok.lower()
    if t in _UK_TO_US_EXACT:
        return _UK_TO_US_EXACT[t]
    for uk, us in _UK_SUFFIX_RULES:
        if len(t) > len(uk) + 2 and t.endswith(uk):
            return t[: -len(uk)] + us
    return t


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 while preserving ML symbols, numbers, and labels.

    Preserves exact tokens like `k-nn`, `auc`, `40k`, `0.45`, `ŷ`, `a.1.1`, `7.1.1`,
    while folding accents (`naïve` -> `naive`) and UK/US spelling variants
    (`regularisation` -> `regularization`, `neighbours` -> `neighbors`).
    """
    if not text:
        return []

    s = text.lower()
    # Normalize unicode dashes, superscripts, accents (except ŷ), and combining circumflex
    s = (
        s.replace("\u0302y", "ŷ")
        .replace("̂y", "ŷ")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", " ")
        .replace("m²", "m2")
        .replace("ï", "i")
        .replace("é", "e")
        .replace("è", "e")
        .replace("ö", "o")
        .replace("ü", "u")
        .replace("’", "'")
    )

    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(s):
        norm = _normalize_token(raw)
        tokens.append(norm)
        # Emit alias between ŷ and y_hat so either query form hits
        if norm == "ŷ":
            tokens.append("y_hat")
        elif norm == "y_hat":
            tokens.append("ŷ")
        # For hyphenated or slash-joined compounds (e.g. "house-price", "k-nearest"),
        # also emit individual sub-parts so both compound and unhyphenated queries match
        if "-" in norm or "/" in norm:
            parts = [p for p in re.split(r"[-/]", norm) if p]
            if len(parts) > 1:
                for p in parts:
                    tokens.append(_normalize_token(p))
    return tokens


def _resolve_cache_dir() -> str:
    env_cache = os.environ.get("FASTEMBED_CACHE_PATH")
    cache_path = Path(env_cache) if env_cache else DEFAULT_CACHE_DIR
    cache_path.mkdir(parents=True, exist_ok=True)
    return str(cache_path)


@lru_cache(maxsize=2)
def get_embedder(model_name: str | None = None) -> TextEmbedding:
    """Return a cached local fastembed TextEmbedding model."""
    resolved_model = model_name or get_settings().embedding_model
    return TextEmbedding(model_name=resolved_model, cache_dir=_resolve_cache_dir())


@dataclass
class RetrievalIndex:
    """Loaded FAISS dense index + BM25 lexical index + aligned chunk metadata."""

    faiss_index: faiss.Index
    bm25: BM25Okapi
    chunks: list[Chunk]
    bm25_tokens: list[list[str]]
    embedding_model: str
    embedding_dim: int

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode and L2-normalize a single query vector (shape `(1, dim)`)."""
        embedder = get_embedder(self.embedding_model)
        vec = np.asarray(list(embedder.query_embed([query])), dtype=np.float32)
        vec = np.ascontiguousarray(vec)
        faiss.normalize_L2(vec)
        return vec


def build_index(
    chunks: list[Chunk] | None = None,
    *,
    model_name: str | None = None,
    save: bool = True,
    faiss_path: str | Path | None = None,
    meta_path: str | Path | None = None,
) -> RetrievalIndex:
    """Embed all chunks with fastembed, build FAISS IndexFlatIP + BM25Okapi, and persist."""
    chunk_list = chunks if chunks is not None else load_chunks()
    if not chunk_list:
        raise ValueError("Cannot build index from empty chunk list.")

    resolved_model = model_name or get_settings().embedding_model
    resolved_faiss = Path(faiss_path) if faiss_path else DEFAULT_FAISS_PATH
    resolved_meta = Path(meta_path) if meta_path else DEFAULT_META_PATH

    embedder = get_embedder(resolved_model)
    texts = [c.embedding_text for c in chunk_list]
    vectors = np.asarray(list(embedder.passage_embed(texts)), dtype=np.float32)
    vectors = np.ascontiguousarray(vectors)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunk_list):
        raise RuntimeError(
            f"Unexpected embedding matrix shape {vectors.shape} for {len(chunk_list)} chunks."
        )

    faiss.normalize_L2(vectors)
    dim = int(vectors.shape[1])

    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(vectors)

    bm25_tokens = [tokenize_for_bm25(c.embedding_text) for c in chunk_list]
    bm25 = BM25Okapi(bm25_tokens)

    if save:
        resolved_faiss.parent.mkdir(parents=True, exist_ok=True)
        resolved_meta.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(faiss_index, str(resolved_faiss))
        meta_payload = {
            "embedding_model": resolved_model,
            "embedding_dim": dim,
            "num_chunks": len(chunk_list),
            "chunk_ids": [c.chunk_id for c in chunk_list],
            "bm25_tokens": bm25_tokens,
            "chunks": [c.to_dict() for c in chunk_list],
        }
        resolved_meta.write_text(
            json.dumps(meta_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return RetrievalIndex(
        faiss_index=faiss_index,
        bm25=bm25,
        chunks=chunk_list,
        bm25_tokens=bm25_tokens,
        embedding_model=resolved_model,
        embedding_dim=dim,
    )


def load_index(
    *,
    faiss_path: str | Path | None = None,
    meta_path: str | Path | None = None,
) -> RetrievalIndex:
    """Load persisted `index.faiss` and `index_meta.json` cleanly into memory."""
    resolved_faiss = Path(faiss_path) if faiss_path else DEFAULT_FAISS_PATH
    resolved_meta = Path(meta_path) if meta_path else DEFAULT_META_PATH

    if not resolved_faiss.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {resolved_faiss}. Run backend/scripts/ingest.py first."
        )
    if not resolved_meta.exists():
        raise FileNotFoundError(
            f"Index metadata not found at {resolved_meta}. Run backend/scripts/ingest.py first."
        )

    faiss_index = faiss.read_index(str(resolved_faiss))
    meta = json.loads(resolved_meta.read_text(encoding="utf-8"))

    chunks = [Chunk(**item) for item in meta["chunks"]]
    bm25_tokens: list[list[str]] = meta["bm25_tokens"]

    if faiss_index.ntotal != len(chunks) or len(bm25_tokens) != len(chunks):
        raise ValueError(
            f"Index mismatch: faiss={faiss_index.ntotal}, chunks={len(chunks)}, "
            f"bm25_tokens={len(bm25_tokens)}"
        )

    bm25 = BM25Okapi(bm25_tokens)
    return RetrievalIndex(
        faiss_index=faiss_index,
        bm25=bm25,
        chunks=chunks,
        bm25_tokens=bm25_tokens,
        embedding_model=str(meta["embedding_model"]),
        embedding_dim=int(meta["embedding_dim"]),
    )


def main() -> None:
    """Build, persist, and reload FAISS + BM25 index to verify integrity."""
    idx = build_index(save=True)
    reloaded = load_index()
    print(
        f"Built & verified index: {reloaded.num_chunks} chunks, "
        f"dim={reloaded.embedding_dim}, model={reloaded.embedding_model}"
    )
    print(f"FAISS ntotal={reloaded.faiss_index.ntotal} -> {DEFAULT_FAISS_PATH}")
    print(f"Meta file -> {DEFAULT_META_PATH}")


if __name__ == "__main__":
    main()
