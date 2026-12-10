# NidusLab PDF RAG Chatbot

A grounded, zero-hallucination RAG chatbot over **`Machine_Learning_Essentials.pdf`** (48 pages, 15 tables, 18 vector figures) built with **Python + FastAPI**, **Google Gemini API (Free Tier)**, **local CPU ONNX retrieval (`fastembed` + `faiss-cpu` + `rank-bm25`)**, an **AST-sandboxed Python calculator**, a **Next.js streaming web workspace**, and **Supabase chat history** (anonymous guest persistence by default, plus optional account sign-in to sync chats across devices).

> [!IMPORTANT]
> **Evaluator Quick Note:** All pre-extracted chunks (`176`), structured tables (`15`), verified figure descriptions (`18`), 300-DPI PNG crops, and the FAISS index are committed in [`backend/data/`](backend/data/). You only need a free `GEMINI_API_KEY` to run `POST /ask` immediately — **no vision pass, no re-ingestion, and no Supabase account are required**.

---

## Core Capabilities

- **Exact NidusLab Grading Contract (`POST /ask`)**: Returns `{"answer": "...", "sources": [{"section": "...", "page": 33, "type": "figure", "label": "Figure 7.1.1"}]}` using 1-indexed PDF pages (`1..48`), strict input validation, and `sources: []` on out-of-book refusals.
- **Structured Tables (15/15)**: Keeps rows and columns intact across all 15 comparison tables (including the 2D confusion matrix in `Table 5.3.1` and `Table A.1.1`) as GFM Markdown + row-wise natural-language summaries + 300-DPI PNG crops.
- **Searchable Vector Figures (18/18)**: Detects canvas-drawn vector figures (`page.get_drawings()`), crops them at 300 DPI, combines PDF canvas text labels with offline Gemini Vision descriptions (`backend/data/figure_descriptions.json`), and indexes figure-only facts (decision-tree branches, AUC values, legend equations, layer counts).
- **Deterministic Python Maths**: Executes arithmetic and ML formulas in an AST-sandboxed Python tool (`calculate_python`) instead of LLM mental maths, preserving unit conversions (e.g., `179.5` thousand dollars -> `\$179,500`) and showing step-by-step working.
- **Zero Hallucination & False-Premise Refutation**: Uses a two-stage out-of-book refusal gate plus strict grounding instructions to refute false claims directly (e.g., ridge vs. lasso zero weights) and refuse out-of-book questions cleanly with `sources: []`.
- **Bonus Features Included**: Docker & Docker Compose setup, SSE token streaming, Next.js editorial chat UI, side-by-side visual Figure/Table & full PDF page inspector, persistent chat history (Supabase + zero-config local SQLite fallback), and per-turn latency/token telemetry.

---

## Models & Stack Used (\$0 Free-Tier Stack)

| Layer | Implementation | Notes |
| :--- | :--- | :--- |
| **Backend API** | Python 3.11+, FastAPI, Pydantic v2 | Exposes `POST /ask`, SSE streaming, session CRUD, and asset/PDF endpoints |
| **LLM & Offline Vision** | Google Gemini via `google-genai` (`>=3.5.0`) Interactions API | `gemini-4-hydrogen` (primary + one-time offline figure vision pass) with automatic failover to `gemini-3.5-flash-lite` |
| **Embeddings (Local)** | `fastembed` (`BAAI/bge-small-en-v1.5`, 384-d) | Runs locally on CPU via ONNX; \$0 cost, zero API quota spent on retrieval |
| **Hybrid Search & Rerank** | `faiss-cpu` (`IndexFlatIP`) + `rank-bm25` + `Xenova/ms-marco-MiniLM-L-6-v2` | Reciprocal Rank Fusion (`k=60`) + regex label boost + local cross-encoder reranker |
| **PDF Parsing** | `PyMuPDF` (`fitz`), `pdfplumber`, `Pillow` | Layout hierarchy tracking, booktabs table parsing, vector bbox cropping |
| **Persistence & Auth** | Supabase Free Tier (PostgreSQL + Auth) | Automatic local SQLite fallback (`backend/data/local_chat.sqlite3`) when unset |
| **Frontend UI** | Next.js 16 (App Router, TypeScript, Tailwind CSS) | `react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, `@supabase/supabase-js` |

---

## Quickstart

### 1. Configure Environment Variables

Copy the template and add your free [Google AI Studio](https://aistudio.google.com/) API key:

```bash
cp .env.example .env
```

Minimum `.env` required for grading (`POST /ask` + full local web UI with SQLite fallback):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_PRIMARY_MODEL=gemini-4-hydrogen
GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite
```

> [!NOTE]
> Leave `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and `SUPABASE_SERVICE_ROLE_KEY` blank if you want zero-config local persistence — the backend automatically falls back to a local SQLite database.

### 2. Option A — Run with Docker Compose (Recommended)

Starts both the FastAPI backend (`http://localhost:8000`) and the Next.js frontend (`http://localhost:3000`) with pre-warmed ONNX models:

```bash
docker compose up --build
```

Verify the grading endpoint directly:

```bash
curl -s http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}' | python3 -m json.tool
```

### 3. Option B — Run Locally (Without Docker)

#### Backend (FastAPI on port `8000`)

```bash
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt

# Start the API (uses pre-committed index & figure descriptions in backend/data/)
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

*(Optional)* If you want to rebuild the chunks and FAISS index from scratch:

```bash
# Re-extract PDF text, tables, chunks, and FAISS/BM25 index (uses committed figure_descriptions.json)
python -m backend.scripts.ingest

# Only needed if you also want to re-run the offline Gemini Vision pass over the 18 figure PNGs:
# python -m backend.scripts.describe_figures
```

#### Frontend (Next.js on port `3000`)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## API Contract & Verification

### `POST /ask` (NidusLab Grading Endpoint)

**Request:**

```json
{
  "question": "House-price model: 70 m², 5 years old. Price?"
}
```

**Response (`200 OK`):**

```json
{
  "answer": "Based on the fitted house-price model (Section 3.2, PDF page 16), price in thousands of dollars is 40 + 2.1 × area − 1.5 × age. Substituting 70 m² and 5 years gives 40 + 2.1 × 70 − 1.5 × 5 = 179.5 thousand dollars, or $179,500.",
  "sources": [
    {
      "section": "3.2 Fitting by Least Squares",
      "page": 16,
      "type": "text",
      "label": "Worked Example: Reading a fitted model"
    }
  ]
}
```

- `page` is always the **1-indexed PDF page (`1..48`)** (accounting for the `+4` offset between printed book pages and PDF pages).
- `type` is strictly `"text" | "table" | "figure" | "formula"`.
- `label` is the exact table/figure/equation/definition label or `""`.
- Out-of-book questions return a clear refusal (`"I don't know — Machine Learning Essentials does not cover this."`) with `"sources": []`.
- Invalid input (empty, whitespace-only, or `>2,000` chars) returns `422 Unprocessable Entity`.

### Automated Tests & Benchmark

```bash
# Unit & API contract tests (offline, zero Gemini calls)
backend/.venv/bin/pytest backend/tests/test_api.py -v

# Full 31-question live benchmark against POST /ask
backend/.venv/bin/python backend/tests/evaluate_25_questions.py --mode inprocess
```

See [`TEST_REPORT.md`](TEST_REPORT.md) for the complete 31-question breakdown (`30/31` passed, `96.77%`, `100%` on Text, Tables, Figures, and Out-of-Book/False-Premise) and 3 documented mistakes with root causes.

---

## Key Engineering Choices

### 1. Handling Tables (15 Tables)
Flattening a booktabs comparison table into plain text breaks row-to-column alignment (which is why naive RAG fails on `Table A.1.1` and `Table 3.5.1`). In [`backend/app/ingestion/table_extractor.py`](backend/app/ingestion/table_extractor.py):
- Tables are located by `Table X.Y.Z` captions and parsed via `pdfplumber` plus PyMuPDF word-coordinate clustering (critical for `Table 5.3.1`'s nested 2D `Actual × Predicted` confusion matrix and borderless booktabs layouts).
- Each table is stored as **one atomic chunk** (never split) containing both a clean **GFM Markdown table** (for exact LLM reasoning) and **compact per-row natural-language sentences** (so semantic queries like *"slow to scale to big data"* match the exact algorithm row cleanly inside `bge-small-en-v1.5`'s 512-token window).
- Each table is also cropped at 300 DPI to `backend/data/assets/tables/` so the web UI can display the original table beside the answer.

### 2. Making Vector Figures Searchable (18 Figures)
Inspecting the PDF revealed that `page.get_images()` returns **`0` raster images** — all 18 figures are vector graphics drawn onto the PDF canvas (TikZ diagrams and matplotlib plots). In [`backend/app/ingestion/figure_extractor.py`](backend/app/ingestion/figure_extractor.py) and [`backend/scripts/describe_figures.py`](backend/scripts/describe_figures.py):
- Vector drawing clusters are detected from `page.get_drawings()` bounding boxes paired with each `Figure X.Y.Z` caption region and cropped at 300 DPI to `backend/data/assets/figures/`.
- Embedded canvas text labels (axis ticks, legends, decision-tree thresholds, `yes`/`no` branches) are extracted directly from the PDF geometry.
- An offline one-time Gemini Vision pass (`gemini-4-hydrogen`) generates structured, exhaustive descriptions capturing every node, branch, threshold, curve, legend equation (`ŷ = 1.91x + 3.43`), AUC score (`0.95` vs `0.86`), and parameter count (`46`), which were manually verified against the cropped PNGs and committed to [`backend/data/figure_descriptions.json`](backend/data/figure_descriptions.json).

### 3. Chunking Strategy & Hybrid Retrieval
- **Atomic + Section-Bounded Chunking (`176` chunks)**: Tables (`15`), figures (`18`), numbered equations (`4`), definitions (`49`), worked examples (`10`), key ideas (`5`), and chapter summaries (`9`) are kept intact as atomic units (`110` atomic chunks). Narrative prose is chunked within section boundaries up to **~450 tokens (`1,800` chars)** with a 1-paragraph overlap so chunks stay focused inside `bge-small-en-v1.5`'s 512-token limit while preserving local context.
- **Contextual Headers**: Every chunk is embedded with `[Section: <section> | PDF Page: <page> | Type: <type> | Label: <label>]` prepended.
- **Hybrid Search + Reranking**: Combines `FAISS IndexFlatIP` dense cosine search (top 15) + `BM25Okapi` sparse search (top 15, with a custom ML-symbol tokenizer preserving `k-NN`, `40k`, `0.45`, `ŷ` and normalizing UK/US spellings like `regularisation` <-> `regularization`) via Reciprocal Rank Fusion (`k=60`), deterministic regex boosts for explicit `Table`/`Figure`/`Section` citations, and local cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) to pick the top 6 chunks.

### 4. Deterministic Python Maths
LLMs frequently drop units or make silent arithmetic slips. In [`backend/app/agent/math_tool.py`](backend/app/agent/math_tool.py):
- Every calculation goes through the registered `calculate_python` tool backed by a strict Python `ast` walker (zero `eval()`, zero `exec()`, zero imports, zero attribute traversal, plus DoS exponent/depth caps).
- Provides standard arithmetic, `math` functions, safe integer list indexing, and tested ML helpers (`sigmoid`, `softmax`, `f1_score`, `bayes_posterior`, `binary_entropy`, `gini`, `mlp_params`).
- The system prompt instructs the model to extract exact coefficients and units from the retrieved book chunks, run both the formula and any unit conversion (e.g., `$1000` -> dollars) in Python, and show the working.

---

## Optional Supabase Setup (Guest Mode + Account Sync)

The web UI works immediately without login using a browser-generated `X-Client-ID` UUID (`localStorage`), persisting chats to Supabase (or local SQLite if Supabase vars are omitted). Users can optionally click **Sign in to save progress** in the sidebar footer to create an email/password account; signing in automatically calls `POST /api/sessions/claim` to migrate prior guest chats into their account.

To enable Supabase Free Tier:
1. Create a free project at [supabase.com](https://supabase.com/).
2. Run [`supabase/schema.sql`](supabase/schema.sql) in the Supabase SQL Editor (creates `chat_sessions`, `chat_messages`, indexes, `updated_at` trigger, RLS policies, and role grants).
3. Add your project URL, `anon` key, and `service_role` key to `.env` (see `.env.example`).
4. In **Supabase Dashboard -> Authentication -> URL Configuration**, set **Site URL** to your deployed app URL (e.g. `https://niduslab-pdf-rag.vercel.app`) and add your production, preview, and local URLs (e.g. `https://niduslab-pdf-rag.vercel.app/**`, `http://localhost:3000/**`) to **Redirect URLs** so email confirmation links return to the deployed app instead of `localhost`.

---

## Free Cloud Deployment (Full-Stack on Vercel Hobby)

This repository is pre-configured with [`vercel.json`](vercel.json) using **Vercel Services (Beta, available on Hobby)** to deploy **both the Next.js frontend and the FastAPI backend** into a single Vercel project under one unified URL (`POST /ask`, `GET /health`, and `/api/*` route directly to the FastAPI container service; all other paths route to Next.js, so frontend-to-backend calls are same-origin with zero CORS configuration).

### Deploy Everything on Vercel Hobby (\$0/month)

1. Import this GitHub repository at [vercel.com/new](https://vercel.com/new) using the **repository root** (do not change Root Directory — `vercel.json` declares `frontend/` and `backend/` services automatically).
2. Add Environment Variables in Vercel Project Settings:
   - **Required Secret**: `GEMINI_API_KEY`
   - **Recommended Config**: `GEMINI_PRIMARY_MODEL=gemini-4-hydrogen`, `GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite`
   - **Optional Supabase Persistence & Auth**: `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`
   - *(Note: `NEXT_PUBLIC_API_URL` automatically defaults to same-origin `""` on Vercel; leave it unset or set it to `"/"`.)*
3. Deploy — Vercel builds the Next.js frontend and builds [`backend/Dockerfile.vercel`](backend/Dockerfile.vercel) with pre-warmed `fastembed` ONNX models on Fluid Compute (Hobby provides **2 GB RAM / 1 vCPU** and **300s max duration**).
4. Verify live endpoints:
   - `GET https://<your-app>.vercel.app/health` -> `"status": "ok"`, `"chunk_count": 176`
   - `POST https://<your-app>.vercel.app/ask` -> exact NidusLab JSON contract
   - `https://<your-app>.vercel.app/` -> full Next.js chat workspace with side-by-side visual figure/table inspector

> [!TIP]
> Prefer deploying the backend separately on **Hugging Face Spaces (Free Docker SDK)**? [`backend/Dockerfile`](backend/Dockerfile) also runs standalone as non-root UID `1000` on `${PORT:-8000}` (`PORT=7860` on HF Spaces), and you can point `NEXT_PUBLIC_API_URL` at your Space URL.

---

## What Does Not Work Well Yet (Honest Limitations)

1. **Gemini Free-Tier Daily Quota & Multi-Turn Latency Tail**: The free tier of `gemini-4-hydrogen` has a tight daily request limit (20 RPD), so heavy evaluation sessions automatically fail over to `gemini-3.5-flash-lite`. During upstream Google API `503` high-demand spikes, multi-round calculation questions (which take 2–4 sequential tool-calling turns) can exceed the 90-second `POST /ask` timeout and return HTTP `504` (observed on Question C6 in Run 3 of [`TEST_REPORT.md`](TEST_REPORT.md)).
2. **Pre-Indexed Single-Book Pipeline**: Extraction and indexing are pre-built specifically for `Machine_Learning_Essentials.pdf`. There is no runtime drag-and-drop PDF upload UI yet — indexing a different textbook requires running `backend/scripts/describe_figures.py` and `backend/scripts/ingest.py`.
3. **Unlabelled Coordinates on Continuous Plots**: All figure labels, decision-tree thresholds, legend equations, AUC scores, and network dimensions are indexed accurately, but reading an unlabelled intermediate point off a plotted curve (e.g., the exact validation loss at epoch 43 in `Figure 5.5.1`) is bounded by the precision of the pre-generated description rather than running a fresh vision crop at query time.
4. **Whole-Book Exhaustive Aggregation**: Because retrieval passes the top 6 reranked chunks to the LLM, focused questions spanning 1–2 sections work reliably, whereas broad inventory queries (*"list every exercise across all 9 chapters"*) will omit sections ranked below `#6`.
5. **Single-Expression Calculator Sandboxing**: For security, `calculate_python` intentionally forbids loops, list comprehensions, and variable assignments. Multi-step math problems therefore require sequential tool calls instead of a single short Python script, adding latency on complex exercises.

---

## Repository Guide

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Ingestion and query pipeline diagrams and component explanations.
- [`TEST_REPORT.md`](TEST_REPORT.md) — 31 curated ground-truth questions across 5 types, pass/fail breakdown, and 3 documented mistakes with root causes.
- [`AI_USAGE.md`](AI_USAGE.md) — Honest disclosure of AI tools used, human vs. AI ownership, 1 rejected AI idea, and 1 caught AI mistake.
