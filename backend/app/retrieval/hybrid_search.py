"""Hybrid retrieval combining FAISS dense search, BM25 lexical search, RRF,
regex label boosting, and local cross-encoder reranking.

Pipeline:
1. Dense search via FAISS `IndexFlatIP` (`BAAI/bge-small-en-v1.5`), top 15
2. Sparse lexical search via `BM25Okapi`, top 15
3. Reciprocal Rank Fusion (`k = 60`) + deterministic regex label boosting
   (`Table X.Y.Z`, `Figure X.Y.Z`, `Definition X.Y.Z`, `Equation (X.Y.Z)`, `Section X.Y`)
4. Local cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`) over top 20 candidates
   -> top 6 chunks + calibrated relevance gating score.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable

from fastembed.rerank.cross_encoder import TextCrossEncoder

from backend.app.config import get_settings
from backend.app.ingestion.chunker import Chunk
from backend.app.retrieval.indexer import (
    RetrievalIndex,
    _resolve_cache_dir,
    load_index,
    tokenize_for_bm25,
)

# Default retrieval hyperparameters matching MASTER_PLAN.md Section 3.3
DEFAULT_DENSE_TOP_K = 15
DEFAULT_BM25_TOP_K = 15
DEFAULT_RRF_K = 60
DEFAULT_RERANK_CANDIDATES = 20
DEFAULT_FINAL_TOP_K = 6

# Deterministic RRF boosts for explicit structural references
EXACT_LABEL_RRF_BOOST = 0.08  # > 1/(60+1) so exact Table/Figure/Definition/Equation always enters top-20
SECTION_RRF_BOOST = 0.04

# Tie-breaker bonus added to final_score (NOT raw rerank_score) when the user explicitly
# asks for a specific atomic Table/Figure/Definition/Equation label, ensuring the actual
# atomic chunk outranks prose that merely cites "See Figure X.Y.Z".
EXACT_LABEL_RERANK_BONUS = 2.5
SECTION_RERANK_BONUS = 0.5

# Default relevance gate on raw Xenova/ms-marco-MiniLM-L-6-v2 logit (calibrated empirically)
DEFAULT_RELEVANCE_THRESHOLD = -1.5

# Regex patterns for explicit structural label extraction from user queries
_TABLE_REF_RE = re.compile(
    r"\b(?:table|tab\.?)\s+([0-9A-Z]+\.\d+\.\d+)\b", re.IGNORECASE
)
_FIGURE_REF_RE = re.compile(
    r"\b(?:figure|fig\.?)\s+([0-9A-Z]+\.\d+\.\d+)\b", re.IGNORECASE
)
_DEFINITION_REF_RE = re.compile(
    r"\b(?:definition|def\.?)\s+([0-9A-Z]+\.\d+\.\d+)\b", re.IGNORECASE
)
_EQUATION_REF_RE = re.compile(
    r"\b(?:equation|eq\.?)\s*\(?([0-9A-Z]+\.\d+\.\d+)\)?", re.IGNORECASE
)
_SECTION_REF_RE = re.compile(
    r"\b(?:section|sec\.?|§)\s*([0-9A-Z]+\.\d+)\b", re.IGNORECASE
)


@dataclass
class ExtractedReferences:
    """Explicit structural references parsed from a user query."""

    exact_labels: list[str] = field(default_factory=list)  # e.g. ["Table A.1.1", "Figure 7.1.1"]
    section_nums: list[str] = field(default_factory=list)  # e.g. ["7.1", "A.1"]

    @property
    def all_labels(self) -> list[str]:
        return self.exact_labels + [f"Section {s}" for s in self.section_nums]


@dataclass
class SearchResult:
    """Single retrieved & reranked chunk with full scoring diagnostics."""

    chunk: Chunk
    rank: int
    rerank_score: float
    final_score: float
    rrf_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    label_boost: float = 0.0
    matched_labels: list[str] = field(default_factory=list)

    def to_source_dict(self) -> dict:
        """Format into NidusLab /ask `sources` entry."""
        return {
            "section": self.chunk.section,
            "page": self.chunk.page,
            "type": self.chunk.type,
            "label": self.chunk.label,
        }


@dataclass
class HybridSearchResponse:
    """Complete output of a hybrid retrieval + reranking pass."""

    query: str
    results: list[SearchResult]
    top_rerank_score: float
    relevance_threshold: float
    is_relevant: bool
    retrieval_ms: float
    extracted_labels: list[str] = field(default_factory=list)


@lru_cache(maxsize=2)
def get_reranker(model_name: str | None = None) -> TextCrossEncoder:
    """Return a cached local fastembed TextCrossEncoder reranker."""
    resolved_model = model_name or get_settings().reranker_model
    return TextCrossEncoder(model_name=resolved_model, cache_dir=_resolve_cache_dir())


def extract_query_references(query: str) -> ExtractedReferences:
    """Detect explicit Table, Figure, Definition, Equation, and Section references."""
    exact: list[str] = []
    seen_exact: set[str] = set()

    def _add_exact(prefix: str, raw_id: str, wrap_parens: bool = False) -> None:
        norm_id = raw_id.upper()
        label = f"{prefix} ({norm_id})" if wrap_parens else f"{prefix} {norm_id}"
        key = label.lower()
        if key not in seen_exact:
            seen_exact.add(key)
            exact.append(label)

    for m in _TABLE_REF_RE.finditer(query):
        _add_exact("Table", m.group(1))
    for m in _FIGURE_REF_RE.finditer(query):
        _add_exact("Figure", m.group(1))
    for m in _DEFINITION_REF_RE.finditer(query):
        _add_exact("Definition", m.group(1))
    for m in _EQUATION_REF_RE.finditer(query):
        _add_exact("Equation", m.group(1), wrap_parens=True)

    sections: list[str] = []
    seen_sec: set[str] = set()
    for m in _SECTION_REF_RE.finditer(query):
        sec_id = m.group(1).upper()
        if sec_id not in seen_sec:
            seen_sec.add(sec_id)
            sections.append(sec_id)

    return ExtractedReferences(exact_labels=exact, section_nums=sections)


def _match_chunk_references(
    chunk: Chunk, refs: ExtractedReferences
) -> tuple[float, float, list[str]]:
    """Compute (rrf_boost, rerank_bonus, matched_labels) for a chunk."""
    rrf_boost = 0.0
    rerank_bonus = 0.0
    matched: list[str] = []

    chunk_label_lower = chunk.label.strip().lower()
    for target_label in refs.exact_labels:
        if chunk_label_lower == target_label.lower():
            rrf_boost += EXACT_LABEL_RRF_BOOST
            rerank_bonus += EXACT_LABEL_RERANK_BONUS
            matched.append(target_label)

    chunk_sec_prefix = chunk.section.split(" ", 1)[0].strip().upper()
    for sec_num in refs.section_nums:
        if chunk_sec_prefix == sec_num:
            rrf_boost += SECTION_RRF_BOOST
            rerank_bonus += SECTION_RERANK_BONUS
            matched.append(f"Section {sec_num}")

    return rrf_boost, rerank_bonus, matched


class HybridRetriever:
    """Hybrid FAISS + BM25 + RRF + Label Boost + Cross-Encoder retriever."""

    def __init__(
        self,
        index: RetrievalIndex | None = None,
        *,
        reranker_model: str | None = None,
        relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
        dense_top_k: int = DEFAULT_DENSE_TOP_K,
        bm25_top_k: int = DEFAULT_BM25_TOP_K,
        rrf_k: int = DEFAULT_RRF_K,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
        final_top_k: int = DEFAULT_FINAL_TOP_K,
    ) -> None:
        self.index = index if index is not None else load_index()
        self.reranker_model = reranker_model or get_settings().reranker_model
        self.relevance_threshold = relevance_threshold
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k
        self.rerank_candidates = rerank_candidates
        self.final_top_k = final_top_k

    def _dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        qvec = self.index.embed_query(query)
        actual_k = min(k, self.index.num_chunks)
        scores, indices = self.index.faiss_index.search(qvec, actual_k)
        hits: list[tuple[int, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if int(idx) >= 0:
                hits.append((int(idx), float(score)))
        return hits

    def _bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []
        scores = self.index.bm25.get_scores(q_tokens)
        ranked = sorted(
            ((idx, float(sc)) for idx, sc in enumerate(scores) if sc > 0.0),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:k]

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        relevance_threshold: float | None = None,
    ) -> HybridSearchResponse:
        """Execute full hybrid search + reranking and return top-k chunks + gating score."""
        t0 = time.perf_counter()
        clean_query = query.strip()
        final_k = top_k if top_k is not None else self.final_top_k
        threshold = (
            relevance_threshold
            if relevance_threshold is not None
            else self.relevance_threshold
        )

        if not clean_query:
            return HybridSearchResponse(
                query=query,
                results=[],
                top_rerank_score=-99.0,
                relevance_threshold=threshold,
                is_relevant=False,
                retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                extracted_labels=[],
            )

        # 1. Dense (FAISS) top-15 & Sparse (BM25) top-15
        dense_hits = self._dense_search(clean_query, self.dense_top_k)
        bm25_hits = self._bm25_search(clean_query, self.bm25_top_k)

        dense_map: dict[int, tuple[int, float]] = {
            idx: (rank, score) for rank, (idx, score) in enumerate(dense_hits, start=1)
        }
        bm25_map: dict[int, tuple[int, float]] = {
            idx: (rank, score) for rank, (idx, score) in enumerate(bm25_hits, start=1)
        }

        # 2. Reciprocal Rank Fusion (k=60) + Regex Label Boost
        refs = extract_query_references(clean_query)
        candidate_indices: set[int] = set(dense_map.keys()) | set(bm25_map.keys())

        # Ensure any chunk matching an explicit regex label enters the candidate pool
        label_meta: dict[int, tuple[float, float, list[str]]] = {}
        if refs.exact_labels or refs.section_nums:
            for idx, chunk in enumerate(self.index.chunks):
                rrf_b, rerank_b, matched = _match_chunk_references(chunk, refs)
                if matched:
                    candidate_indices.add(idx)
                    label_meta[idx] = (rrf_b, rerank_b, matched)

        rrf_scored: list[tuple[int, float, float, float, list[str]]] = []
        for idx in candidate_indices:
            rrf = 0.0
            if idx in dense_map:
                rrf += 1.0 / (self.rrf_k + dense_map[idx][0])
            if idx in bm25_map:
                rrf += 1.0 / (self.rrf_k + bm25_map[idx][0])
            rrf_b, rerank_b, matched = label_meta.get(idx, (0.0, 0.0, []))
            total_rrf = rrf + rrf_b
            rrf_scored.append((idx, total_rrf, rrf_b, rerank_b, matched))

        rrf_scored.sort(key=lambda x: x[1], reverse=True)
        top_candidates = rrf_scored[: self.rerank_candidates]

        if not top_candidates:
            return HybridSearchResponse(
                query=clean_query,
                results=[],
                top_rerank_score=-99.0,
                relevance_threshold=threshold,
                is_relevant=False,
                retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                extracted_labels=refs.all_labels,
            )

        # 3. Local Cross-Encoder Reranking (Xenova/ms-marco-MiniLM-L-6-v2)
        reranker = get_reranker(self.reranker_model)
        passages = [self.index.chunks[idx].embedding_text for idx, *_ in top_candidates]
        raw_rerank_scores: list[float] = [
            float(s) for s in reranker.rerank(clean_query, passages)
        ]

        combined: list[SearchResult] = []
        for (idx, total_rrf, rrf_b, rerank_b, matched), ce_score in zip(
            top_candidates, raw_rerank_scores
        ):
            chunk = self.index.chunks[idx]
            d_rank, d_score = dense_map.get(idx, (None, None))
            b_rank, b_score = bm25_map.get(idx, (None, None))
            combined.append(
                SearchResult(
                    chunk=chunk,
                    rank=0,
                    rerank_score=round(ce_score, 4),
                    final_score=round(ce_score + rerank_b, 4),
                    rrf_score=round(total_rrf, 6),
                    dense_score=round(d_score, 4) if d_score is not None else None,
                    dense_rank=d_rank,
                    bm25_score=round(b_score, 4) if b_score is not None else None,
                    bm25_rank=b_rank,
                    label_boost=round(rrf_b, 4),
                    matched_labels=matched,
                )
            )

        combined.sort(key=lambda r: (r.final_score, r.rrf_score), reverse=True)
        selected = combined[:final_k]
        for rank_i, item in enumerate(selected, start=1):
            item.rank = rank_i

        top_raw_score = max(r.rerank_score for r in selected)
        has_exact_label_hit = any(
            any(not lbl.startswith("Section ") for lbl in r.matched_labels)
            for r in selected[:3]
        )
        is_relevant = (top_raw_score >= threshold) or has_exact_label_hit

        return HybridSearchResponse(
            query=clean_query,
            results=selected,
            top_rerank_score=round(top_raw_score, 4),
            relevance_threshold=threshold,
            is_relevant=is_relevant,
            retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            extracted_labels=refs.all_labels,
        )


def format_results_table(response: HybridSearchResponse, max_rows: int = 3) -> str:
    """Pretty-print top retrieval hits for CLI verification."""
    lines = [
        f"Query: {response.query}",
        f"  Relevant: {response.is_relevant} (top_rerank={response.top_rerank_score:.3f}, "
        f"gate={response.relevance_threshold:.2f}, latency={response.retrieval_ms:.1f}ms, "
        f"labels={response.extracted_labels})",
    ]
    for r in response.results[:max_rows]:
        c = r.chunk
        lines.append(
            f"  #{r.rank} | {c.chunk_id:38s} | p.{c.page:2d} | {c.type:7s} | "
            f"label={c.label or '-':34s} | ce={r.rerank_score:+6.3f} | final={r.final_score:+6.3f}"
        )
    return "\n".join(lines)


def _run_verification_suite(queries: Iterable[tuple[str, str, int]]) -> bool:
    retriever = HybridRetriever()
    all_passed = True
    for query, expected_id, expected_page in queries:
        resp = retriever.search(query)
        print(format_results_table(resp, max_rows=3))
        top3 = resp.results[:3]
        hit = any(
            r.chunk.chunk_id == expected_id and r.chunk.page == expected_page
            for r in top3
        )
        rank_found = next(
            (r.rank for r in top3 if r.chunk.chunk_id == expected_id), None
        )
        status = f"PASS (rank #{rank_found})" if hit else f"FAIL (expected {expected_id} p.{expected_page})"
        print(f"  => {status}\n")
        if not hit:
            all_passed = False
    return all_passed


def main() -> None:
    """Verify top-3 retrieval recall on Mr. X's 4 disaster questions + figure/formula/out-of-book queries."""
    in_book_checks = [
        # Mr. X's 4 disaster questions
        ("Which algorithms are slow to scale to big data?", "table_a_1_1", 47),
        ("Loan tree: income above 40k, debt ratio 0.5. Approve?", "figure_7_1_1", 33),
        ("House-price model: 70 m², 5 years old. Price?", "worked_example_reading_a_fitted_model", 16),
        ("Does ridge regression set weights to exactly zero?", "table_3_5_1", 18),
        # Explicit & implicit figure-only queries (Figure 3.2.1, Figure 5.3.1, Figure 8.1.1)
        ("What fitted line equation is shown in Figure 3.2.1?", "figure_3_2_1", 16),
        ("What is the slope and intercept of the least-squares fit line in the scatter plot?", "figure_3_2_1", 16),
        ("What are the AUC values in Figure 5.3.1?", "figure_5_3_1", 27),
        ("Compare the ROC curve AUC of k-NN and logistic regression", "figure_5_3_1", 27),
        ("How many parameters are in Figure 8.1.1?", "figure_8_1_1", 39),
        ("How many units and learned parameters does the 3-4-4-2 fully connected network have?", "figure_8_1_1", 39),
        # Formula & definition queries
        ("What is Equation (2.2.1) for Bayes' theorem?", "formula_equation_2_2_1", 11),
        ("What is Definition 7.1.1?", "definition_7_1_1", 33),
    ]

    passed = _run_verification_suite(in_book_checks)

    print("=== Out-of-book Relevance Gate Checks ===")
    retriever = HybridRetriever()
    out_of_book_queries = [
        "How does Transformer multi-head rotary positional embedding (RoPE) work?",
        "What is the capital city of France?",
        "How does LoRA fine-tuning reduce GPU VRAM usage?",
    ]
    for q in out_of_book_queries:
        resp = retriever.search(q)
        print(format_results_table(resp, max_rows=2))
        print()

    if not passed:
        raise SystemExit(1)
    print("ALL IN-BOOK TOP-3 RECALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
