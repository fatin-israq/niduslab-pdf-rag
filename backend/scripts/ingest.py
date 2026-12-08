"""End-to-end ingestion script for Machine_Learning_Essentials.pdf.

Runs:
1. Table extraction -> `backend/data/tables.json` + 300-DPI PNG crops (unless `--skip-extract`)
2. Vector figure bbox detection + 300-DPI PNG crops (preserves verified
   `backend/data/figure_descriptions.json`)
3. Structure-aware chunking -> `backend/data/chunks.json`
4. Local embeddings (`fastembed` / `BAAI/bge-small-en-v1.5`) + `faiss-cpu` + `rank-bm25`
   -> `backend/data/index.faiss` and `backend/data/index_meta.json`
5. Reload & sanity verification of persisted index artifacts.

Usage:
    python -m backend.scripts.ingest
    python -m backend.scripts.ingest --skip-extract
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure repo root is on sys.path when executed directly as `python backend/scripts/ingest.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import DATA_DIR, get_settings  # noqa: E402
from backend.app.ingestion.chunker import build_chunks  # noqa: E402
from backend.app.ingestion.figure_extractor import extract_all_figures  # noqa: E402
from backend.app.ingestion.table_extractor import extract_all_tables  # noqa: E402
from backend.app.retrieval.indexer import (  # noqa: E402
    DEFAULT_FAISS_PATH,
    DEFAULT_META_PATH,
    build_index,
    load_index,
)


def run_ingestion(*, skip_extract: bool = False) -> None:
    t0 = time.perf_counter()
    settings = get_settings()
    pdf_path = settings.resolved_pdf_path
    print(f"[ingest] Source PDF: {pdf_path}")

    if not pdf_path.exists():
        raise FileNotFoundError(f"Source PDF not found at {pdf_path}")

    # Step 1 & 2: Tables & Figures
    if skip_extract and (DATA_DIR / "tables.json").exists():
        print("[ingest] Skipping PDF table/figure re-extraction (--skip-extract).")
    else:
        t1 = time.perf_counter()
        tables = extract_all_tables(pdf_path=pdf_path, save_artifacts=True, dpi=300)
        figures = extract_all_figures(pdf_path=pdf_path, save_crops=True, dpi=300)
        print(
            f"[ingest] Extracted {len(tables)} tables & {len(figures)} figure crops "
            f"in {time.perf_counter() - t1:.2f}s"
        )

    fig_desc_path = DATA_DIR / "figure_descriptions.json"
    if not fig_desc_path.exists():
        raise FileNotFoundError(
            f"Missing verified figure descriptions at {fig_desc_path}. "
            "Run backend/scripts/describe_figures.py first."
        )

    # Step 3: Structure-aware chunking
    t2 = time.perf_counter()
    chunks = build_chunks(pdf_path=pdf_path, save=True)
    print(
        f"[ingest] Built & validated {len(chunks)} chunks -> backend/data/chunks.json "
        f"in {time.perf_counter() - t2:.2f}s"
    )

    # Step 4: Local fastembed + FAISS + BM25 index build
    t3 = time.perf_counter()
    idx = build_index(chunks=chunks, save=True)
    print(
        f"[ingest] Built FAISS ({idx.faiss_index.ntotal} × {idx.embedding_dim}) + BM25 "
        f"using {idx.embedding_model} in {time.perf_counter() - t3:.2f}s"
    )

    # Step 5: Reload & verify persisted index artifacts
    t4 = time.perf_counter()
    reloaded = load_index()
    qvec = reloaded.embed_query("Which algorithms are slow to scale to big data?")
    scores, indices = reloaded.faiss_index.search(qvec, 3)
    top_hits = [
        f"{reloaded.chunks[i].chunk_id} (p.{reloaded.chunks[i].page}, cos={scores[0][rank]:.3f})"
        for rank, i in enumerate(indices[0])
        if i >= 0
    ]
    print(
        f"[ingest] Verified clean reload in {time.perf_counter() - t4:.2f}s -> "
        f"{DEFAULT_FAISS_PATH.name} ({DEFAULT_FAISS_PATH.stat().st_size:,} bytes), "
        f"{DEFAULT_META_PATH.name} ({DEFAULT_META_PATH.stat().st_size:,} bytes)"
    )
    print(f"[ingest] Smoke query top-3 dense hits: {', '.join(top_hits)}")
    print(f"[ingest] Total ingestion completed in {time.perf_counter() - t0:.2f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PDF RAG ingestion pipeline.")
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Reuse existing tables.json and figure crops instead of re-extracting PDF assets.",
    )
    args = parser.parse_args()
    run_ingestion(skip_extract=args.skip_extract)


if __name__ == "__main__":
    main()
