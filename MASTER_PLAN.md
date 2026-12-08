# Master Plan — NidusLab PDF RAG Chatbot

> **Single Source of Truth** for building the NidusLab AI Software Engineer Intern Task: an intelligent, zero-hallucination PDF RAG chatbot over `Machine_Learning_Essentials.pdf` (48 pages) powered by **Python + FastAPI**, **Google Gemini API (Free Tier)**, **local ONNX embeddings/reranking**, a **modern Next.js LLM interface**, and **Supabase chat persistence** (anonymous per-browser history by default + optional account login to claim and sync progress).

---

## 1. Executive Summary & Core Constraints

### 1.1 Objective
Build a grounded RAG chatbot that uses **`Machine_Learning_Essentials.pdf`** as its sole source of truth and reliably solves every failure mode highlighted in *Mr. X and the PDF Disaster*:
1. **Tables**: Preserve row-column structure across all 15 comparison tables instead of flattening text.
2. **Vector Figures**: Make all 18 canvas-drawn vector plots and diagrams searchable and inspectable, capturing facts that appear *only* inside figures.
3. **Deterministic Maths**: Extract the book's exact formulas, coefficients, and units, then execute arithmetic deterministically in Python (not in the LLM) and display the working.
4. **Zero Hallucination & False-Premise Correction**: Answer strictly from retrieved book evidence, refute false assumptions directly with citations, and say `"I don't know"` with `sources: []` when the book does not contain the answer.
5. **Exact Grading Contract + Modern UX**: Expose the exact `POST /ask` JSON endpoint required by NidusLab's evaluator while also delivering a modern streaming LLM web UI, Supabase persistent chat history (anonymous guest mode + optional account sign-in), side-by-side visual table/figure inspection, latency/token telemetry, and Docker Compose setup.

### 1.2 100% Free-to-Use Stack (\$0 Cost)

| Layer | Technology Choice | Free-Tier / Local Justification |
| :--- | :--- | :--- |
| **Backend API** | **Python 3.11+ & FastAPI** | Required by NidusLab spec; native async SSE streaming, Pydantic v2 validation, clean REST contracts. |
| **LLM & Vision** | **Google Gemini API (Free Tier)** via official `google-genai` SDK (`>= 3.5.0`) | Uses `client.interactions.create(...)` with `gemini-4-hydrogen` (primary) and `gemini-3.5-flash-lite` (high-throughput/rate-limit fallback). Free tier via Google AI Studio. *Never use deprecated `google-generativeai` or `gemini-2.5-*`/`2.0-*`/`1.5-*` models.* |
| **Embeddings & Reranking** | **Local CPU ONNX (`fastembed`)** | `BAAI/bge-small-en-v1.5` (384-d dense embeddings) + `Xenova/ms-marco-MiniLM-L-6-v2` (cross-encoder reranker). \$0 cost, `<20ms` local latency, zero API quota burned on retrieval. |
| **Vector + Lexical Store** | **`faiss-cpu` + `rank-bm25`** | Persisted local FAISS index + BM25 index combined with Reciprocal Rank Fusion (RRF). Instant boot, no external paid vector DB. |
| **PDF & Graphics Parsing** | **`PyMuPDF` (`fitz`) + `pdfplumber` + `Pillow`** | Layout font-hierarchy tracking, table extraction, vector-drawing bounding-box detection, and 300-DPI PNG cropping. |
| **Chat History & Auth** | **Supabase (Free Tier PostgreSQL + Auth)** | 500 MB free Postgres for persistent threads, messages, citations, math traces, and telemetry. Automatic SQLite/in-memory fallback if Supabase env vars are omitted during automated grading. |
| **Frontend UI** | **Next.js (App Router, TypeScript, Tailwind CSS)** | `@supabase/supabase-js`, `react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, `lucide-react`. Deployable free on Vercel or locally via Docker. |
| **Containerization** | **Docker & Docker Compose** | One-command startup (`docker compose up --build`) covering the optional Docker bonus. |

---

## 2. Ground-Truth Audit of `Machine_Learning_Essentials.pdf`

All 48 pages of `Machine_Learning_Essentials.pdf` were inspected directly. These empirical findings drive the extraction and retrieval design:

### 2.1 PDF Page vs. Printed Book Page Offset (`+4` Pages)
- **PDF pages `1–4`**: Cover (p. 1), Preface `ii` (p. 2), Contents `iii–iv` (pp. 3–4).
- **PDF pages `5–48`**: Chapters `1–9` and Appendix `A` (printed book pages `1–44`).
- **Mandatory Rule**: NidusLab's API contract defines `page` as the **1-indexed PDF page (`1` to `48`)**.
  - Example: `Figure 7.1.1` appears on printed page `29` → **PDF page `33`**.
  - Example: `Table A.1.1` appears on printed page `43` → **PDF page `47`**.
  - Example: `Table 3.5.1` appears on printed page `14` → **PDF page `18`**.
  - Example: House-price worked example appears on printed page `12` → **PDF page `16`**.

### 2.2 Complete Inventory of All 15 Tables
Most tables use clean booktabs horizontal rules without vertical borders, and `Table 5.3.1` uses a nested 2D `Actual × Predicted` matrix. All 15 must be preserved as structured Markdown + row-wise natural-language summaries + cropped PNGs:

| Label | PDF Page | Section | Key Content |
| :--- | :---: | :--- | :--- |
| `Table 1.2.1` | 6 | `1.2 Data, Features and Targets` | Toy housing dataset (5 rows: House, Area, Bedrooms, Age, Distance, Price) |
| `Table 1.3.1` | 7 | `1.3 Types of Learning` | Learning paradigms (Supervised, Unsupervised, Reinforcement, Self-supervised) |
| `Table 2.3.1` | 13 | `2.3 Optimisation` | Optimisation methods compared (Batch GD, SGD, Mini-batch SGD, Momentum, Adam) |
| `Table 3.5.1` | 18 | `3.5 Regularisation` | Ordinary least squares vs Ridge vs Lasso (zero weights: only Lasso = `yes`) |
| `Table 4.4.1` | 22 | `4.4 Generative and Discriminative Approaches` | Generative vs Discriminative classification comparison |
| `Table 5.3.1` | 25 | `5.3 Measuring Classification Performance` | Binary confusion matrix (2D `Actual` rows × `Predicted` columns: TP, FN, FP, TN) |
| `Table 5.3.2` | 26 | `5.3 Measuring Classification Performance` | Classification measures (Accuracy, Precision, Recall, Specificity, F1 score) |
| `Table 5.5.1` | 28 | `5.5 Diagnosing Problems` | Reading training vs validation errors (Underfitting, Overfitting, Good fit) |
| `Table 6.1.1` | 30 | `6.1 k-Nearest Neighbours` | Common distance measures (Euclidean, Manhattan, Cosine, Hamming) |
| `Table 6.2.1` | 31 | `6.2 Naïve Bayes` | *k*-NN vs Naïve Bayes comparison |
| `Table 7.2.1` | 35 | `7.2 Ensemble Methods` | Bagging / random forest vs Gradient boosting comparison |
| `Table 7.3.1` | 36 | `7.3 Support Vector Machines` | Common kernels (Linear, Polynomial, Radial basis function) |
| `Table 8.2.1` | 40 | `8.2 Activation Functions` | Activation functions at a glance (Sigmoid, tanh, ReLU, Leaky ReLU, Softmax) |
| `Table 9.3.1` | 46 | `9.3 Dimensionality Reduction` | Summary of unsupervised methods (*k*-means, GMM, DBSCAN, PCA, Autoencoder) |
| `Table A.1.1` | 47 | `A.1 Algorithm Selection Guide` | Practical algorithm guide (Interpretability, Scaling, Scales to big data, Best suited for) |

### 2.3 Complete Inventory of All 18 Vector Figures
All 18 figures are **vector drawings** (TikZ diagrams and matplotlib plots drawn on the PDF canvas; `page.get_images()` returns `0` raster images). Capturing figure-only values is essential:

| Label | PDF Page | Section | Critical Visual / Figure-Only Facts |
| :--- | :---: | :--- | :--- |
| `Figure 1.5.1` | 8 | `1.5 The Machine Learning Workflow` | Iterative loop: Define problem → Collect & clean data → Engineer features → Train model → Evaluate on validation set ↔ Tune hyperparameters → Final test set check → Deploy & monitor (dashed `new data` arrow back to Collect & clean data) |
| `Figure 2.2.1` | 12 | `2.2 Probability and Uncertainty` | Left: Univariate Gaussian densities (`μ=0, σ=1`; `μ=0, σ=2`; `μ=2, σ=0.7`). Right: Bivariate Gaussian contours with `ρ = 0.7` |
| `Figure 2.3.1` | 13 | `2.3 Optimisation` | Left: `η = 0.1` converges smoothly to minimum (star). Right: `η = 0.6` zig-zags across narrow valley |
| `Figure 3.2.1` | 16 | `3.2 Fitting by Least Squares` | 30 noisy observations with dotted vertical residual segments; fitted line `ŷ = 1.91x + 3.43` |
| `Figure 3.3.1` | 17 | `3.3 Flexibility, Underfitting and Overfitting` | 15 noisy wave samples: Degree 1 (underfit), Degree 3 (good fit), Degree 12 (overfit) |
| `Figure 3.4.1` | 18 | `3.4 The Bias–Variance Trade-off` | Curves for `Bias²`, `Variance`, `Expected test error`, and `Irreducible noise` (~0.1); vertical dashed `sweet spot` at minimum expected test error |
| `Figure 4.1.1` | 21 | `4.1 Logistic Regression` | Left: `Sigmoid σ(z) = 1/(1 + e^{-z})`. Right: `P(y = 1 | x)` contours with black linear decision boundary at `0.5` |
| `Figure 5.2.1` | 25 | `5.2 Cross-Validation` | Five-fold CV rounds (Rounds 1–5), each rotating 1 validation fold and 4 training folds; score = average of 5 |
| `Figure 5.3.1` | 27 | `5.3 Measuring Classification Performance` | ROC curves: `k-NN (k=15)` (`AUC = 0.95`), `Logistic regression` (`AUC = 0.86`), and dashed diagonal `Random guess` (`AUC = 0.5`) |
| `Figure 5.5.1` | 27 | `5.5 Diagnosing Problems` | Training loss vs Validation loss across epochs `0–100`; dashed `early stop` line around epoch ~76 where validation loss starts rising |
| `Figure 6.1.1` | 29 | `6.1 k-Nearest Neighbours` | Decision regions on two interleaved crescents for `k = 1` (overfit), `k = 15` (balanced), `k = 75` (oversmooth) |
| `Figure 7.1.1` | 33 | `7.1 Decision Trees` | Loan approval tree: `Income above 40k?` → **no**: `Has guarantor?` (`yes` → **Approve**, `no` → **Reject**); **yes**: `Debt ratio above 0.45?` (`yes` → **Reject**, `no` → **Approve**) |
| `Figure 7.1.2` | 34 | `7.1 Decision Trees` | Impurity curves (`Entropy (bits)`, `Gini ×2`, `Misclassification`) peaking at `p = 0.5` with value `1.0` |
| `Figure 7.3.1` | 36 | `7.3 Support Vector Machines` | Left: Maximum-margin hyperplane with dashed margin lines and 3 circled support vectors. Right: RBF kernel curved boundary between interleaved crescents |
| `Figure 8.1.1` | 39 | `8.1 From Neurons to Networks` | MLP architecture: `Input` (3 units) → `Hidden 1` (4 units) → `Hidden 2` (4 units) → `Output` (2 units); **46 parameters** total including biases (`(3×4+4) + (4×4+4) + (4×2+2) = 16 + 20 + 10 = 46`) |
| `Figure 8.2.1` | 39 | `8.2 Activation Functions` | Curves on `z ∈ [-4, 4]` for `Sigmoid`, `tanh`, `ReLU`, and `Leaky ReLU` |
| `Figure 9.1.1` | 43 | `9.1 Clustering` | *k*-means with 3 clusters showing centroid crosses migrating after `1`, `2`, and `10` iterations |
| `Figure 9.3.1` | 45 | `9.3 Dimensionality Reduction` | Left: `PC1` and `PC2` principal directions on 2D data. Right: Scree plot (`8×8 digit images`) showing ~`20` of `64` components retain `90%` cumulative explained variance |

### 2.4 Formulas, Worked Examples & Unit Traps
- **Numbered Equations**: `(2.2.1)` Bayes' theorem (PDF p. 11), `(2.3.1)` Gradient descent (PDF p. 13), `(3.1.1)` Linear regression (PDF p. 15), `(4.1.1)` Sigmoid (PDF p. 20), plus `Table 5.3.2` classification metrics (PDF p. 26).
- **Worked Examples & Traps**:
  - **House-price model (PDF p. 16 & Exercise 3.1, PDF p. 19)**: `price ($1000) = 40 + 2.1 × area - 1.5 × age`. For `70 m²`, `5 years`: `40 + 2.1 × 70 - 1.5 × 5 = 179.5` thousand dollars = **\$179,500** (and residual = `actual - predicted`).
  - **Medical test Bayes prior (PDF p. 11 & Exercise 2.1, PDF p. 14)**: `1%` prevalence, `95%` sensitivity, `5%` false positive → `95 / 590 ≈ 16.1%`.
  - **Credit logistic odds (PDF p. 21)**: Weight `w = 0.4` multiplies odds by $e^{0.4} \approx 1.49 \approx 1.5$; weight `-0.7` multiplies odds by $e^{-0.7} \approx 0.497 \approx 0.5$.
  - **Softmax scores (PDF p. 22)**: Scores `[2.0, 1.0, 0.1]` → probabilities `[66%, 24%, 10%]`.
  - **Fraud metrics (PDF p. 26 & Exercise 5.1, PDF p. 28)**: Precision, Recall, Specificity, and F1 harmonic mean.
  - **MLP parameter counting (PDF p. 39)**: $\sum (\text{in} \times \text{out} + \text{out})$.

---

## 3. Ingestion, Chunking, Retrieval & Reasoning Architecture

```
                     [Machine_Learning_Essentials.pdf (48 PDF pages)]
                                            │
            ┌───────────────────────────────┼───────────────────────────────┐
            ▼                               ▼                               ▼
   [Layout & Section Parser]       [15 Table Extractors]          [18 Figure Extractors]
   • Tracks Chapter & Section      • GFM Markdown table           • Vector bbox detection
   • Maps PDF Page (1..48)         • Natural-language row         • 300-DPI PNG crop ->
   • Keeps Definitions, Key          summaries (no flattening!)     data/assets/figures/
     Ideas, Worked Examples,       • 300-DPI PNG crop ->          • Canvas text + Gemini Vision
     and Equations intact            data/assets/tables/            -> data/figure_descriptions.json
            │                               │                               │
            └───────────────────────────────┴───────────────────────────────┘
                                            │
                                            ▼
                            [Structure-Aware Chunker (data/chunks.json)]
                            • Atomic blocks (Tables, Figures, Formulas,
                              Definitions, Worked Examples) NEVER split
                            • Prose <= ~450 tokens (~1800 chars), 1-para overlap
                            • Contextual prefix: [Section | PDF Page | Type | Label]
                                            │
                                            ▼
                     [FAISS Dense Index (fastembed)] + [BM25 Lexical Index]
                                            │
  ══════════════════════════ QUERY PIPELINE (POST /ask & /api/chat/stream) ══════════════════════════
                                            │
        1. Input Validation (reject empty/blank queries, sanitize length)
        2. Hybrid Retrieval + Label Boost:
           FAISS (top 15) + BM25 (top 15) -> RRF (k=60) + Regex Label Boost (Table/Figure/Sec)
        3. Local Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2) -> Top 6 chunks + score gate
        4. Gemini Free-Tier Interaction (google-genai) + Sandboxed Python Math Tool:
           • Extracts formula/weights/units from retrieved chunks
           • Calls safe AST Python evaluator for all arithmetic
           • Enforces strict grounding, false-premise refutation, and "I don't know" -> sources: []
```

### 3.1 Four-Modality Extraction Details
1. **Hierarchy & Prose (`pdf_parser.py`)**:
   - Inspects PyMuPDF text span font sizes, weights, and colors to detect Chapter headings (`1`..`9`, `A`), Section headings (`1.1`, `7.1`, `A.1`, `Exercises`, `Chapter Summary`), callout boxes (`Definition X.Y.Z`, `Worked Example: ...`, `Key Idea`), and numbered equations `(X.Y.Z)`.
   - Maintains a running `(section, pdf_page)` state across pages so blocks continuing across a page break retain accurate section metadata and exact 1-based PDF page numbers.
2. **Tables (`table_extractor.py`)**:
   - Locates `Table X.Y.Z` captions and extracts structured cells via `pdfplumber` / PyMuPDF word-coordinate clustering (critical for `Table 5.3.1` nested headers and booktabs tables without vertical rules).
   - Emits both a clean **GFM Markdown table** and **per-row natural-language sentences** (e.g., *"In Table A.1.1 (PDF page 47), k-nearest neighbours has medium interpretability, needs scaling: yes, scales to big data: slow, best suited for: small, low-dimensional data."*), ensuring dense embeddings match semantic queries reliably.
   - Saves a 300-DPI cropped PNG to `backend/data/assets/tables/table_<id>.png`.
3. **Figures (`figure_extractor.py` + `scripts/describe_figures.py`)**:
   - Detects vector drawing clusters via `page.get_drawings()` bounding boxes paired with each `Figure X.Y.Z` caption region.
   - Crops each figure at 300 DPI to `backend/data/assets/figures/figure_<id>.png` and extracts any embedded PDF canvas text labels (axis labels, node text, edge `yes`/`no` labels, legend text).
   - Calls Gemini Vision (`gemini-4-hydrogen` via `google-genai`) offline once to generate structured, exhaustive text descriptions (capturing every node, branch, threshold, curve, equation on plot, legend, and numeric reading) and saves them to **`backend/data/figure_descriptions.json`**, committed to git so evaluators can run the app immediately without needing a vision pass at startup.
4. **Formulas & Worked Examples**:
   - Kept as atomic chunks tagged `type="formula"` or `type="text"` with explicit equation numbers and unit notes (e.g., `$1000` units in the house-price model).

### 3.2 Structure-Aware Chunking Strategy
- **Atomic Preservation**: `table`, `figure`, `formula`, `definition`, and `worked_example` blocks are **never split in half**, regardless of length.
- **Section-Bounded Prose Chunking**: Narrative prose is grouped by paragraph up to **~450 tokens (~1,800 characters)** with a **1-paragraph (~80-token) overlap**, never crossing a section boundary.
  - *Why ~450 tokens?* Enough to keep an entire concept explanation + intuition together while staying sharp for `bge-small-en-v1.5` (512-token limit) and leaving ample context budget for top-6 retrieved chunks in the LLM prompt.
- **Contextual Header**: Every chunk embeds with `[Section: <section> | PDF Page: <page> | Type: <type> | Label: <label>]` prepended so retrieval scores incorporate location and label identity.

### 3.3 Hybrid Retrieval & Out-of-Book Gate
- **Dense Search**: `fastembed` (`BAAI/bge-small-en-v1.5`) + `faiss-cpu` `IndexFlatIP` (normalized cosine similarity), top 15.
- **Sparse Lexical Search**: `rank-bm25` (`BM25Okapi`) over lowercased tokens + exact symbols (`k-NN`, `AUC`, `40k`, `0.45`, `ŷ`), top 15.
- **Reciprocal Rank Fusion (RRF)**: $\text{score}(d) = \sum \frac{1}{60 + \text{rank}(d)}$, plus a deterministic **label boost** when the query references `Table X.Y.Z`, `Figure X.Y.Z`, `Definition X.Y.Z`, or `Section X.Y`.
- **Cross-Encoder Reranker**: Local `Xenova/ms-marco-MiniLM-L-6-v2` scores top-20 RRF candidates and selects the **top 6 chunks**. If the highest reranker score falls below a calibrated relevance threshold (verified on our 25-question suite), the pipeline short-circuits or flags low evidence to prevent hallucination.

### 3.4 Sandboxed Python Math Tool & Grounding Rules
- **AST-Safe Python Calculator (`backend/app/agent/math_tool.py`)**:
  - Uses Python's `ast` module with an explicit node allowlist (no `exec`, no `eval`, no imports/attribute traversal) supporting `+`, `-`, `*`, `/`, `//`, `%`, `**`, `math` functions (`exp`, `log`, `log2`, `log10`, `sqrt`, `fabs`, `round`), list helpers (`sum`, `min`, `max`, `len`), and ML helper functions (`sigmoid(z)`, `softmax(scores)`, `f1_score(p, r)`, `bayes_posterior(prior, tpr, fpr)`).
  - Registered as a Gemini function-calling tool (`calculate_python`) so the model extracts coefficients/formulas from retrieved chunks, executes exact arithmetic in Python, and reports the step-by-step calculation and final unit-converted answer (e.g., `179.5` thousand → **\$179,500**).
- **Strict Grounding System Prompt**:
  - Answer **only** using retrieved chunks from `Machine_Learning_Essentials.pdf`.
  - If a question makes a false claim (e.g., *"Does ridge regression set weights to exactly zero?"*), explicitly state that it is false and quote what the book actually says (`Table 3.5.1`, PDF p. 18: Ridge = `no`, only Lasso = `yes`).
  - If the retrieved chunks do not answer the question, respond clearly with `"I don't know — Machine Learning Essentials does not cover this."` and return **`sources: []`**.
  - Return exact structured `sources` matching the chunks actually used in the final answer.

---

## 4. Supabase Chat History + Anonymous Guest & Optional Login

### 4.1 Design Goals
1. **Zero Login Friction for Evaluators**: Opening the web app immediately creates an anonymous browser identity (`nidus_client_id` UUID in `localStorage`) and saves all conversations and messages to Supabase automatically.
2. **Optional Account Login for Cross-Device Progress**: Users who want to keep their chats across devices can click **"Sign in to save progress"** in the sidebar footer (Supabase Auth: Email/Password sign-up & sign-in, plus optional OAuth).
3. **Seamless Guest-to-Account Claiming**: Signing in automatically claims all prior anonymous sessions belonging to `nidus_client_id` into the authenticated `user_id` so zero progress is lost.
4. **Grader Resilience**: `POST /ask` has zero dependency on Supabase. If `SUPABASE_URL` / keys are absent from `.env`, the backend falls back cleanly to a local SQLite/in-memory store without crashing.

### 4.2 Database Schema (`supabase/schema.sql`)

```sql
-- Enable pgcrypto / uuid generation (enabled by default on Supabase)
create extension if not exists pgcrypto;

-- 1. Chat Sessions (anonymous via client_id, or owned by user_id after sign-in)
create table if not exists public.chat_sessions (
    id uuid primary key default gen_random_uuid(),
    client_id text not null,
    user_id uuid references auth.users(id) on delete cascade,
    title text not null default 'New chat',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_chat_sessions_client_id
    on public.chat_sessions (client_id, updated_at desc);

create index if not exists idx_chat_sessions_user_id
    on public.chat_sessions (user_id, updated_at desc);

-- 2. Chat Messages (markdown answer, structured sources, python math trace, latency metrics)
create table if not exists public.chat_messages (
    id uuid primary key default gen_random_uuid(),
    session_id uuid not null references public.chat_sessions(id) on delete cascade,
    role text not null check (role in ('user', 'assistant')),
    content text not null,
    sources jsonb not null default '[]'::jsonb,
    math_trace jsonb,
    metrics jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_chat_messages_session_created
    on public.chat_messages (session_id, created_at asc);

-- Keep updated_at fresh on chat_sessions whenever a message is inserted
create or replace function public.touch_chat_session()
returns trigger
language plpgsql
as $$
begin
    update public.chat_sessions
       set updated_at = now()
     where id = new.session_id;
    return new;
end;
$$;

drop trigger if exists trg_touch_chat_session on public.chat_messages;
create trigger trg_touch_chat_session
after insert on public.chat_messages
for each row execute function public.touch_chat_session();

-- Row Level Security (backend uses service role or verified JWT; RLS protects direct client access)
alter table public.chat_sessions enable row level security;
alter table public.chat_messages enable row level security;

create policy "Users can manage their own sessions"
    on public.chat_sessions
    for all
    using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

create policy "Users can manage messages in their own sessions"
    on public.chat_messages
    for all
    using (
        exists (
            select 1 from public.chat_sessions s
             where s.id = chat_messages.session_id
               and s.user_id = auth.uid()
        )
    )
    with check (
        exists (
            select 1 from public.chat_sessions s
             where s.id = chat_messages.session_id
               and s.user_id = auth.uid()
        )
    );
```

### 4.3 Identity & Progress Migration Flow
1. **Guest Mode**: Frontend generates `localStorage.getItem("nidus_client_id")` (or creates a `crypto.randomUUID()`), passes it in header `X-Client-ID` on every `/api/sessions` and `/api/chat/stream` request.
2. **Backend Authorization Resolution (`supabase_store.py`)**:
   - If `Authorization: Bearer <jwt>` is present, verify JWT via Supabase Auth (`supabase.auth.get_user(jwt)`), scope reads/writes to `user_id = user.id` (and enforce ownership on `PATCH`/`DELETE`).
   - Otherwise, scope reads/writes to `client_id = X-Client-ID AND user_id IS NULL`.
3. **Claim Guest Progress (`POST /api/sessions/claim`)**:
   - Triggered automatically by the frontend right after `supabase.auth.signInWithPassword` / `signUp` / OAuth callback.
   - Backend updates `chat_sessions SET user_id = :user_id WHERE client_id = :client_id AND user_id IS NULL` and returns the count of migrated threads so the UI shows a confirmation toast (*"Saved 3 guest chats to your account"*).
4. **Sign-Out Privacy**:
   - Signing out clears the Supabase session in the browser and rotates `nidus_client_id` to a fresh UUID so previously claimed account threads are no longer exposed in anonymous mode.

---

## 5. FastAPI Backend Specification

### 5.1 Mandatory NidusLab Grading Endpoint (`POST /ask`)
Exact schema required by the task PDF:

- **Request Body**:
  ```json
  {
    "question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"
  }
  ```
- **Response (`200 OK`)**:
  ```json
  {
    "answer": "No, reject the loan. According to Figure 7.1.1 (Section 7.1, PDF page 33), when income is above 40k ('yes' branch) and the debt ratio is above 0.45 ('yes' branch, since 0.5 > 0.45), the decision tree predicts Reject.",
    "sources": [
      {
        "section": "7.1 Decision Trees",
        "page": 33,
        "type": "figure",
        "label": "Figure 7.1.1"
      }
    ]
  }
  ```
- **Field Constraints**:
  - `page`: Integer PDF page (`1` to `48`).
  - `type`: Enum `"text" | "table" | "figure" | "formula"`.
  - `label`: Exact table/figure/equation label (e.g., `"Table A.1.1"`, `"Figure 7.1.1"`, `"Equation (2.2.1)"`) or `""` for prose text.
  - **Out-of-book question**: Clear refusal in `answer` + `"sources": []`.
- **Error Handling & Validation**:
  - Empty, whitespace-only, or oversized (`> 2,000` chars) question → `422 Unprocessable Entity` / `400 Bad Request` with clear JSON `detail`.
  - Unreadable/missing PDF or missing index → clean `500` startup/health diagnostic + graceful API error.
  - Gemini free-tier rate limits (`429`) or transient failures → exponential backoff retry + automatic fallback to `gemini-3.5-flash-lite` + clean `503 Service Unavailable` JSON error if exhausted.

### 5.2 Web UI & Bonus Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `POST /api/chat/stream` | SSE stream emitting `status`, `math_trace`, `delta`, `sources` (with `asset_url` & `snippet`), `metrics` (`latency_ms`, `retrieval_ms`, `model`, `prompt_tokens`, `completion_tokens`), `done`, and `error` events; auto-persists turns to Supabase. |
| `GET /api/sessions` | List chat sessions for authenticated `user_id` or anonymous `X-Client-ID`. |
| `POST /api/sessions` | Create a new chat session. |
| `GET /api/sessions/{session_id}/messages` | Fetch chronological message history (including `sources`, `math_trace`, `metrics`). |
| `PATCH /api/sessions/{session_id}` | Rename a chat session. |
| `DELETE /api/sessions/{session_id}` | Delete a chat session (cascades messages). |
| `POST /api/sessions/claim` | Claim anonymous `X-Client-ID` sessions into the authenticated Supabase user account. |
| `GET /api/assets/{category}/{filename}` | Serve cropped 300-DPI PNGs for `figures` and `tables`. |
| `GET /api/pdf/page/{page}` | Render or serve any PDF page (`1–48`) as PNG for full-page visual verification. |
| `GET /health` | Return index chunk count, PDF availability, Gemini configuration status, and Supabase mode (`supabase` vs `local_fallback`). |

---

## 6. Modern LLM Frontend UI Design (Plus All NidusLab Bonuses)

### 6.1 Aesthetic Direction
- **Editorial AI Workspace** (inspired by **Claude.ai** and **Perplexity**): warm off-white parchment light mode (`#FAF9F6` surface, `#FFFFFF` cards, `#1A1917` ink, `#B45309` / `#1E40AF` muted book-accent tones) and deep charcoal obsidian dark mode (`#111214` surface, `#181A1F` cards, `#ECECEE` ink).
- **Typography**: Clean editorial sans (`Inter` / `Plus Jakarta Sans`) for UI + crisp readable serif or clean sans for long-form textbook answers + `JetBrains Mono` for Python math traces and code.
- **Anti-Slop Commitment**: No purple-cyan AI gradients, no floating neon blobs, no fake metric badges. Every UI element serves reading comprehension and source verification.

### 6.2 Three-Pane Layout & Interactive Features
1. **Left Collapsible Sidebar (Supabase Chat History + Auth)**:
   - **"New Chat"** button (`⌘K` shortcut) and session search filter.
   - Sessions grouped by **Today**, **Yesterday**, **Previous 7 Days**, **Older**, with hover actions for rename and delete.
   - **Account Footer**:
     - Guest state: subtle *"Guest workspace · Saved locally to cloud"* badge + **"Sign in to save progress"** button opening a clean Email/Password (and optional OAuth) modal.
     - Signed-in state: user email avatar pill + sync badge + **"Sign out"** button.
2. **Center Streaming Chat Canvas**:
   - **Zero-State Welcome View**: Displays book metadata (*Machine Learning Essentials · 48 pages · 15 tables · 18 figures*) and 5 one-click starter prompt cards covering every required capability (including *Mr. X's 4 test questions* + an out-of-book trap):
     1. *Table*: `"Which algorithms are slow to scale to big data?"`
     2. *Figure*: `"Loan tree: income above 40k, debt ratio 0.5. Approve?"`
     3. *Calculation*: `"House-price model: 70 m², 5 years old. Price?"`
     4. *False Premise*: `"Does ridge regression set weights to exactly zero?"`
     5. *Out of Book*: `"How does Transformer multi-head rotary positional embedding (RoPE) work?"`
   - **Streaming Message Cards**:
     - Renders GFM tables, numbered lists, and **KaTeX** equations (`$...$`, `$$...$$`).
     - **Collapsible "Python Math & Retrieval" Pill**: When `math_trace` exists, displays the exact Python expression and result (e.g., `40 + 2.1 * 70 - 1.5 * 5 = 179.5` → `\$179,500`).
     - **Inline Citation Badges**: Clickable pills like `Figure 7.1.1 · p. 33` or `Table 3.5.1 · p. 18` that open/focus the right Visual Source Inspector.
     - **Telemetry Footer *(Bonus)***: `Retrieval 18ms · Total 1.2s · 412 tokens · $0.00 (Gemini Free Tier)`.
3. **Right Collapsible Visual Source Inspector *(Bonus: "showing the matching table or figure next to the answer")***:
   - Automatically opens (on desktop) whenever the assistant cites a `figure` or `table`, displaying the cropped 300-DPI PNG right next to the answer.
   - Three clean tabs: **Visual Asset** (cropped Figure/Table), **Source Text** (verbatim retrieved chunk + section/page/score), and **Full PDF Page** (page `1–48` preview with zoom).

---

## 7. Planned Repository Structure

```text
niduslab-pdf-rag/
├── Machine_Learning_Essentials.pdf
├── NidusLab_AI_Software_Engineer_Intern_Task.pdf
├── MASTER_PLAN.md                      # This document
├── .env.example                        # GEMINI_API_KEY, SUPABASE_*, NEXT_PUBLIC_*
├── .gitignore
├── docker-compose.yml                  # Runs backend (8000) + frontend (3000)
├── supabase/
│   └── schema.sql                      # Postgres tables, indexes, triggers, RLS policies
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                     # FastAPI routes, CORS, lifespan index loader
│   │   ├── config.py                   # Pydantic settings
│   │   ├── schemas.py                  # Exact /ask & UI request/response models
│   │   ├── ingestion/
│   │   │   ├── pdf_parser.py           # Font-hierarchy parser, definitions, worked examples, formulas
│   │   │   ├── table_extractor.py      # 15 tables -> GFM Markdown + row summaries + PNG crops
│   │   │   ├── figure_extractor.py     # 18 vector figures -> bbox PNG crops + canvas text
│   │   │   └── chunker.py              # Atomic + section-bounded chunker -> chunks.json
│   │   ├── retrieval/
│   │   │   ├── indexer.py              # fastembed + faiss-cpu + BM25 index builder & loader
│   │   │   └── hybrid_search.py        # RRF fusion + label boost + cross-encoder reranking
│   │   ├── agent/
│   │   │   ├── math_tool.py            # AST-safe Python math evaluator + ML helpers
│   │   │   ├── gemini_client.py        # google-genai Interactions API wrapper + SSE streaming
│   │   │   └── rag_service.py          # Grounding prompt, tool loop, citation & refusal formatter
│   │   └── db/
│   │       └── supabase_store.py       # Supabase CRUD + JWT verification + SQLite fallback
│   ├── data/                           # Committed processed artifacts (no vision call needed at runtime)
│   │   ├── chunks.json
│   │   ├── figure_descriptions.json
│   │   ├── tables.json
│   │   ├── index.faiss
│   │   ├── index_meta.json
│   │   └── assets/
│   │       ├── figures/                # 18 cropped 300-DPI figure PNGs
│   │       └── tables/                 # 15 cropped 300-DPI table PNGs
│   ├── scripts/
│   │   ├── ingest.py                   # Full extraction + chunking + FAISS/BM25 build
│   │   └── describe_figures.py         # One-time Gemini Vision pass for figure_descriptions.json
│   └── tests/
│       ├── test_api.py                 # Unit & API contract tests (/ask, validation, math tool, auth)
│       └── evaluate_25_questions.py    # Automated 25+ question benchmark runner
├── frontend/
│   ├── Dockerfile
│   ├── package.json
│   ├── next.config.ts
│   └── src/
│       ├── app/                        # App Router pages & layout
│       ├── components/                 # Sidebar, AuthModal, ChatStream, MessageBubble, SourceDrawer
│       └── lib/                        # Supabase client, guest client_id manager, SSE client
├── README.md                           # Setup, choices (tables/figures/maths), known limitations
├── ARCHITECTURE.md                     # Pipeline diagrams (ingestion & query)
├── TEST_REPORT.md                      # 25+ questions across 5 types, scores, 3 honest mistakes
└── AI_USAGE.md                         # Honest disclosure per NidusLab instructions
```

---

## 8. Phased Implementation Checklist

### Phase 1 — Environment Setup & 48-Page PDF Extraction
- [x] Create `.gitignore`, `.env.example`, and Python virtual environment with `fastapi`, `uvicorn`, `google-genai>=3.5.0`, `pymupdf`, `pdfplumber`, `pillow`, `fastembed`, `faiss-cpu`, `rank-bm25`, `supabase`, `pydantic-settings`, `pytest`, `httpx`.
- [x] Build `pdf_parser.py` to parse all 48 pages with exact `(chapter, section, pdf_page)` tracking, keeping definitions, key ideas, formulas, and worked examples intact.
- [x] Build `table_extractor.py` and verify all **15 tables** (`Table 1.2.1` through `Table A.1.1`, especially nested `Table 5.3.1`), saving GFM Markdown, row summaries, and 300-DPI PNG crops.
- [x] Build `figure_extractor.py` to detect vector drawing bounding boxes and crop all **18 figures** (`Figure 1.5.1` through `Figure 9.3.1`) at 300 DPI.
- [x] Run `scripts/describe_figures.py` using `gemini-4-hydrogen` (`google-genai`) and manually verify all 18 descriptions in `backend/data/figure_descriptions.json` against the cropped PNGs.

### Phase 2 — Structure-Aware Chunking & Hybrid Retrieval
- [x] Implement `chunker.py` ensuring zero split tables, figures, formulas, definitions, or worked examples, and `~450`-token section-bounded prose chunks with contextual headers.
- [x] Implement `indexer.py` using `fastembed` (`BAAI/bge-small-en-v1.5`) + `faiss-cpu` + `rank-bm25`, persisting index artifacts to `backend/data/`.
- [x] Implement `hybrid_search.py` with RRF fusion, explicit regex label boosting (`Table X.Y.Z`, `Figure X.Y.Z`, `Section X.Y`), and `Xenova/ms-marco-MiniLM-L-6-v2` reranking.
- [x] Verify top-3 retrieval recall on all 4 of Mr. X's disaster questions + sample formula/definition queries.

### Phase 3 — Sandboxed Python Math Tool & Grounded Gemini RAG Agent
- [x] Read `gemini-api-dev` skill & Gemini MCP docs (`interactions`, `function-calling`, `streaming`) before writing `gemini_client.py`.
- [x] Implement `math_tool.py` (AST-safe Python expression evaluator + `sigmoid`, `softmax`, `f1_score`, `bayes_posterior`).
- [x] Implement `gemini_client.py` (`gemini-4-hydrogen` primary + `gemini-3.5-flash-lite` fallback via `google-genai` Interactions API) with tool execution loop and SSE streaming.
- [x] Implement `rag_service.py` with strict grounding, explicit false-premise refutation, `"I don't know"` + `sources: []` refusal logic, and verified source metadata formatting (`page` in `1..48`, `type`, `label`).

### Phase 4 — FastAPI Backend & Supabase Persistence
- [x] Author `supabase/schema.sql` and test provisioning on Supabase Free Tier.
- [x] Implement `supabase_store.py` supporting anonymous `X-Client-ID`, authenticated `Authorization: Bearer <jwt>`, `POST /api/sessions/claim`, and automatic local SQLite fallback when Supabase env vars are omitted.
- [x] Build `main.py` exposing `POST /ask` (exact NidusLab contract), `POST /api/chat/stream`, `/api/sessions*`, `/api/assets/*`, `/api/pdf/page/{page}`, and `/health` with full input validation and error handling.
- [x] Write `backend/tests/test_api.py` covering `/ask` schema, empty input errors, LLM error resilience, math tool safety, and session/claim logic.

### Phase 5 — Modern LLM Frontend UI (Next.js + Supabase)
- [ ] Scaffold `frontend/` with Next.js App Router, TypeScript, Tailwind CSS, `@supabase/supabase-js`, `react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, and `lucide-react`.
- [ ] Build Left Sidebar (New Chat `⌘K`, recency-grouped Supabase threads, search, rename/delete, Guest Mode status, and optional Sign In / Sign Up modal that calls `/api/sessions/claim`).
- [ ] Build Center Chat Stream (starter prompts including Mr. X's 4 tests, SSE token streaming, KaTeX math, GFM tables, expandable Python math working pill, clickable citation pills, and latency/token telemetry footer).
- [ ] Build Right Visual Source Inspector Drawer (side-by-side cropped Figure/Table PNG viewer, verbatim chunk snippet, and full PDF page `1–48` viewer).
- [ ] Verify light/dark mode responsiveness and full end-to-end flow in browser.

### Phase 6 — 25-Question Evaluation Suite & Error Analysis
- [ ] Author `backend/tests/evaluate_25_questions.py` with **25+ curated ground-truth questions** (at least 5 each for: Text, Tables, Figures, Calculations, Out-of-Book / False-Premise).
- [ ] Run the full evaluation against `POST /ask`, inspect every answer and cited `(section, page, type, label)` tuple, and iterate on extraction/prompt gaps until accuracy is maximized.
- [ ] Document **3 real mistakes** observed during development/testing and their exact root causes for `TEST_REPORT.md` and `AI_USAGE.md`.

### Phase 7 — Dockerization & Final NidusLab Deliverables
- [ ] Create `backend/Dockerfile`, `frontend/Dockerfile`, and `docker-compose.yml` and verify clean startup via `docker compose up --build`.
- [ ] Write `README.md` (clear run instructions, architectural choices for tables/figures/maths, Supabase setup, and honest limitations).
- [ ] Write `ARCHITECTURE.md` (clear ingestion & query diagrams + explanations).
- [ ] Write `TEST_REPORT.md` (25+ grouped questions, results summary, and 3 documented mistakes with root causes).
- [ ] Write `AI_USAGE.md` (honest account of AI tools used, AI vs human work, 1 rejected AI idea & why, 1 caught AI mistake & how it was found).
- [ ] Final end-to-end smoke test of `POST /ask`, Docker, and the 3–5 minute demo walkthrough script (covering 1 table, 1 figure, and 1 calculation question).
