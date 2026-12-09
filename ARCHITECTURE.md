# Architecture — NidusLab PDF RAG Chatbot

This document explains how `Machine_Learning_Essentials.pdf` (48 pages) is transformed into searchable multimodal chunks at ingestion time and how a user question becomes a grounded, verified answer with exact citations and deterministic Python maths at query time.

---

## 1. Ingestion Pipeline (Offline — PDF to Searchable Index)

All offline artifacts are persisted in [`backend/data/`](backend/data/) so the application boots immediately with zero vision-model calls at runtime.

```mermaid
flowchart TD
    PDF["Machine_Learning_Essentials.pdf\n(48 PDF pages, +4 page offset)"]

    PDF --> PARSER["Layout & Section Parser\n(pdf_parser.py)\n• Tracks Chapter, Section & PDF Page (1..48)\n• Detects Definitions, Worked Examples,\n  Key Ideas, Equations & Chapter Summaries"]
    PDF --> TABLES["Table Extractor\n(table_extractor.py)\n• 15 booktabs & 2D matrix tables\n• GFM Markdown + row-wise NL summaries\n• 300-DPI PNG crops -> assets/tables/"]
    PDF --> FIGS["Vector Figure Extractor\n(figure_extractor.py + describe_figures.py)\n• 18 vector drawings via page.get_drawings()\n• 300-DPI PNG crops -> assets/figures/\n• Canvas text + one-time Gemini Vision\n  -> figure_descriptions.json (verified)"]

    PARSER --> CHUNKER["Structure-Aware Chunker\n(chunker.py -> chunks.json)\n• 110 atomic blocks NEVER split\n  (Tables, Figures, Formulas, Definitions,\n   Worked Examples, Key Ideas, Summaries)\n• 66 prose chunks <= ~450 tokens (1-para overlap)\n• Prepends [Section | PDF Page | Type | Label]"]
    TABLES --> CHUNKER
    FIGS --> CHUNKER

    CHUNKER --> DENSE["Dense Embeddings (Local ONNX)\nfastembed: BAAI/bge-small-en-v1.5 (384-d)\n-> faiss-cpu IndexFlatIP (index.faiss)"]
    CHUNKER --> SPARSE["Sparse Lexical Index\nCustom ML-symbol + UK/US tokenizer\n-> rank-bm25 BM25Okapi (index_meta.json)"]
```

### Ingestion Design Notes
- **Exact PDF Page Mapping (`1..48`)**: PDF pages `1–4` are front matter (cover, preface, table of contents); printed page `1` starts on PDF page `5`. The parser stores the 1-indexed PDF page on every block so citations match NidusLab's API specification (`Figure 7.1.1 -> page 33`, `Table A.1.1 -> page 47`).
- **Dual Representation for Tables**: Each of the 15 tables is stored in a single atomic chunk containing both a structured **GFM Markdown table** (preserving 2D row/column alignment for the LLM) and **compact row-wise natural-language summaries** (improving dense embedding recall for column-filter queries like *"slow to scale to big data"*).
- **Vector-Only Figure Handling**: Because all 18 figures are drawn directly onto the PDF canvas (zero embedded raster images), `figure_extractor.py` clusters vector paths from `page.get_drawings()` around each `Figure X.Y.Z` caption, crops each region at 300 DPI, extracts canvas text labels, and merges them with manually verified offline Gemini Vision descriptions stored in `backend/data/figure_descriptions.json`.
- **Why ~450-Token Prose Chunks (`176` Total Chunks)**: Keeping prose chunks under `1,800` characters (~450 tokens) with 1-paragraph overlap keeps every chunk within `BAAI/bge-small-en-v1.5`'s 512-token window without truncating tail facts, while all 110 structural units (tables, figures, equations, definitions, worked examples) remain completely unsplit.

---

## 2. Query Pipeline (Online — Question to Verified Answer)

Both `POST /ask` (exact NidusLab grading contract) and `POST /api/chat/stream` (SSE web UI stream) run through the same core `RAGService` pipeline.

```mermaid
flowchart TD
    Q["Incoming Question\n(POST /ask or POST /api/chat/stream)"]
    Q --> VAL["1. Input Validation (schemas.py)\n• Reject empty/blank or >2,000 chars (HTTP 422)"]

    VAL --> SEARCH_D["2a. Dense Search\nFAISS IndexFlatIP\n(top 15)"]
    VAL --> SEARCH_B["2b. Sparse Search\nBM25Okapi + ML tokenizer\n(top 15)"]
    VAL --> REGEX["2c. Regex Reference Detector\nTable / Figure / Definition /\nEquation / Section labels"]

    SEARCH_D --> RRF["3. Reciprocal Rank Fusion (k=60)\n+ Deterministic Label Boost\n-> Top 20 Candidates"]
    SEARCH_B --> RRF
    REGEX --> RRF

    RRF --> RERANK["4. Local Cross-Encoder Reranker\nXenova/ms-marco-MiniLM-L-6-v2\n-> Top 6 Chunks + Relevance Score"]

    RERANK --> GATE{"5. Fast Out-of-Book Gate\ntop_rerank < -4.5\nand no exact label?"}
    GATE -- "Yes (Off-topic)" --> REFUSE["Immediate Refusal\n\"I don't know — Machine Learning\nEssentials does not cover this.\"\nsources: [] (~400ms, 0 LLM calls)"]

    GATE -- "No (Relevant / Borderline)" --> LLM["6. Grounded Gemini Interactions Loop\n(gemini-4-hydrogen -> gemini-3.5-flash-lite fallback)\n• System prompt: book-only evidence, refute false\n  premises, refuse if evidence missing\n• Tools: calculate_python"]

    LLM <--> MATH["AST-Sandboxed Python Calculator\n(math_tool.py)\n• Zero eval/exec/imports/attrs\n• Arithmetic + math + safe list indexing\n• ML helpers: sigmoid, softmax, f1_score,\n  bayes_posterior, binary_entropy, gini, mlp_params"]

    LLM --> POST["7. Post-Processing & Citation Verification\n• Strip SOURCES_USED footer & any inline [C#] tags\n• Map cited chunk IDs back to verified\n  (section, page, type, label) metadata\n• Force sources: [] on LLM refusals"]

    POST --> OUT_ASK["POST /ask -> JSON\n{answer, sources}"]
    POST --> OUT_UI["POST /api/chat/stream -> SSE\nstatus | math_trace | delta | sources | metrics | done\n+ Persist turn to Supabase (or SQLite fallback)"]
```

---

## 3. System Deployment & Persistence Topology

```mermaid
flowchart LR
    USER["Browser / Grading Script"]

    subgraph FRONTEND["Frontend Service (Next.js 16 — Local :3000 or Vercel Services)"]
        UI["Editorial Chat Workspace\n• Streaming Markdown + KaTeX\n• Expandable Python Math Pill\n• Side-by-Side Visual Source Inspector"]
    end

    subgraph BACKEND["Backend Service (FastAPI — Local :8000 or Vercel Container Service)"]
        API["FastAPI App (main.py)\n• POST /ask\n• POST /api/chat/stream\n• /api/sessions*\n• /api/assets/* & /api/pdf/page/*"]
        LOCAL_AI["Local ONNX Models (Pre-warmed)\nbge-small-en-v1.5 + ms-marco-MiniLM\n+ FAISS / BM25 Index (176 chunks)"]
    end

    GEMINI["Google Gemini API\n(Interactions API, Free Tier)"]
    DB["Supabase Free Tier\n(PostgreSQL + Auth)\nFallback: Local SQLite"]

    USER -- "POST /ask (direct)" --> API
    USER -- "Web UI" --> UI
    UI -- "HTTPS / SSE + X-Client-ID / JWT" --> API
    API --- LOCAL_AI
    API -- "Grounded generation + tool loop" --> GEMINI
    API -- "Guest & User Chat History" --> DB
    UI -- "Optional Sign-In / Sign-Up" --> DB
```

### Key Architectural Guarantees
1. **Zero Hallucinated Citations**: The model never invents `(section, page, type, label)` tuples from memory. Instead, retrieved chunks are tagged `[C1]..[C6]` in the prompt, the model emits `SOURCES_USED: [C#]` on its final line, and `rag_service.py` strips the footer and maps those indices directly back to the verified metadata in `chunks.json`.
2. **Two-Stage Out-of-Book Protection**: Clearly unrelated queries (e.g., RoPE, LoRA, SHAP) are rejected in `<500ms` at Stage 5 without spending LLM quota (`top_rerank_score < -4.5`). Borderline queries that share vocabulary with the book (e.g., *"closed-form normal equation matrix formula for ridge regression"*, where `Table 3.5.1` mentions a direct formula exists but omits the matrix equation) pass Stage 5 and are refused accurately by the LLM in Stage 6 with `sources: []`.
3. **Graceful Resilience**:
   - **LLM Failover**: If `gemini-4-hydrogen` hits its daily free-tier cap (RPD `429`), `gemini_client.py` puts it on a 1-hour cooldown and routes immediately to `gemini-3.5-flash-lite` with exponential backoff on transient `503`s.
   - **Database Fallback**: `POST /ask` does not touch Supabase at all, and session endpoints transparently fall back to a local SQLite database whenever Supabase environment variables are absent.
