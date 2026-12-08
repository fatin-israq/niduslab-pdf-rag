# Step-by-Step Build Prompts — NidusLab PDF RAG Chatbot

> Copy and run these **7 prompts in order**, one phase at a time. Each prompt references [`MASTER_PLAN.md`](./MASTER_PLAN.md), follows **professional GitHub Flow** (feature branches, granular Conventional Commits, and `--no-ff` merges into `main`), verifies its deliverables, and checks off (`[x]`) completed items in [`MASTER_PLAN.md`](./MASTER_PLAN.md#L433-L478).

---

## Professional Git & GitHub Workflow Policy

1. **`main` stays clean & releasable**: Direct feature commits do not go onto `main` after the initial bootstrap commit. Each phase runs on a dedicated branch and merges back into `main` only after passing its verification checks.
2. **Branch Naming Convention**:
   - Step 1: `feat/pdf-ingestion`
   - Step 2: `feat/hybrid-retrieval`
   - Step 3: `feat/gemini-rag-agent`
   - Step 4: `feat/fastapi-supabase`
   - Step 5: `feat/nextjs-chat-ui`
   - Step 6: `test/25q-eval-benchmark` (plus `fix/<issue>` branches if evaluation reveals bugs)
   - Step 7: `docs/docker-and-deliverables`
3. **Preserve Merge History (`--no-ff`)**: Merge finished branches into `main` with `git merge --no-ff <branch> -m "merge: ..."` so GitHub's network graph and commit log clearly show each feature branch and milestone merge.
4. **Granular Conventional Commits**: Every verified sub-task gets its own descriptive commit (`chore:`, `feat(...):`, `fix(...):`, `test(...):`, `docs:`) — never a single giant dump commit.
5. **Secret-Safety Guard Before Every Commit & Merge**:
   - `.gitignore` is already configured for [`MASTER_PLAN.md`](./MASTER_PLAN.md)'s full layout.
   - Always inspect `git status` and `git diff --cached --stat` before committing so `.env`, API keys, `.venv/`, `node_modules/`, `.next/`, `*.sqlite*`, `.DS_Store`, and `.agents/` are **never** staged.

---

## Step 1 — Git Init, Environment Setup & 48-Page PDF Extraction (Text, 15 Tables, 18 Vector Figures)

> **Note:** After the bootstrap commit creates `.env.example`, copy it to `.env` and paste your `GEMINI_API_KEY` (or if `.env` is already ready, the Gemini Vision pass can run right away).

```text
Read @MASTER_PLAN.md (Sections 1, 2, 3.1, 7, and Phase 1 in Section 8) and execute Phase 1 — Git Init, Environment Setup & 48-Page PDF Extraction using professional Git branching and granular commits (verify `git status` before every commit so `.env`, `.venv/`, `.DS_Store`, and `.agents/` are never staged):

1. **Repo Bootstrap on `main`**:
   - Run `git init -b main` (if `.git` doesn't exist yet) and verify the existing `.gitignore` covers everything in `MASTER_PLAN.md`.
   - Create `.env.example`, `backend/requirements.txt`, `backend/app/config.py`, and set up `backend/.venv` with all required packages.
   - Stage `.gitignore`, `.env.example`, `backend/requirements.txt`, `backend/app/config.py`, `MASTER_PLAN.md`, `STEP_BY_STEP_PROMPTS.md`, and the two reference PDFs.
   - Commit on `main`: `chore: initialize repository with .gitignore, env template, planning docs, and backend config`
   - Create and switch to feature branch: `git checkout -b feat/pdf-ingestion`

2. **48-Page Layout & Hierarchy Parser**:
   - Build `backend/app/ingestion/pdf_parser.py` to parse all 48 pages of `Machine_Learning_Essentials.pdf` with exact 1-indexed `pdf_page` (1..48), `chapter`, and `section` tracking, keeping Definitions, Key Ideas, Worked Examples, and numbered equations intact.
   - Smoke-test parser output across all 48 pages.
   - Commit on `feat/pdf-ingestion`: `feat(ingestion): add 48-page layout-aware PDF parser with section and formula tracking`

3. **15-Table Extractor & PNG Crops**:
   - Build `backend/app/ingestion/table_extractor.py` to extract all 15 tables (`Table 1.2.1` through `Table A.1.1`, handling booktabs layouts and nested 2D `Table 5.3.1` on PDF p. 25), generating GFM Markdown tables, natural-language row summaries, `backend/data/tables.json`, and 300-DPI PNG crops in `backend/data/assets/tables/`.
   - Run and inspect all 15 extracted tables for zero missing rows or cells.
   - Commit on `feat/pdf-ingestion`: `feat(ingestion): extract all 15 comparison tables with markdown, row summaries, and PNG crops`

4. **18-Figure Vector Extractor & Gemini Vision Descriptions**:
   - Build `backend/app/ingestion/figure_extractor.py` and `backend/scripts/describe_figures.py` to detect vector drawing bounding boxes (`page.get_drawings()` + captions), crop all 18 figures (`Figure 1.5.1` through `Figure 9.3.1`) at 300 DPI into `backend/data/assets/figures/`, extract embedded canvas text, and populate `backend/data/figure_descriptions.json` (using `gemini-4-hydrogen` via `google-genai` if `GEMINI_API_KEY` is in `.env`, plus verified figure ground-truth details).
   - Inspect the cropped figure PNGs and descriptions to verify figure-only facts (thresholds, equations, AUCs, parameter counts).
   - Mark completed Phase 1 checkboxes `[x]` in `MASTER_PLAN.md`.
   - Commit on `feat/pdf-ingestion`: `feat(ingestion): crop 18 vector figures and commit verified figure descriptions`

5. **Merge to `main`**:
   - Run `git checkout main && git merge --no-ff feat/pdf-ingestion -m "merge: Phase 1 PDF extraction (48 pages, 15 tables, 18 vector figures)"`
   - Clean up or keep branch cleanly tracked, and report `git log --oneline -n 6`.
```

---

## Step 2 — Structure-Aware Chunking & Local Hybrid Search (`fastembed` + FAISS + BM25 + Reranker)

```text
Read @MASTER_PLAN.md (Sections 3.2, 3.3, and Phase 2 in Section 8) and execute Phase 2 — Structure-Aware Chunking & Hybrid Retrieval on a dedicated feature branch:

1. **Branch Setup**:
   - Ensure `main` is clean (`git status`) and run `git checkout -b feat/hybrid-retrieval`.

2. **Structure-Aware Chunker**:
   - Build `backend/app/ingestion/chunker.py` so atomic blocks (`table`, `figure`, `formula`, `definition`, `worked_example`) are NEVER split in half, prose stays within section boundaries at ~450 tokens (~1,800 chars) with 1-paragraph overlap, and every chunk carries `[Section | PDF Page | Type | Label]` and exact `1..48` PDF page metadata.
   - Verify generated `backend/data/chunks.json` has zero split tables/figures/worked examples.
   - Commit: `feat(chunking): implement structure-aware atomic and section-bounded chunker`

3. **Local Embeddings & FAISS + BM25 Indexer**:
   - Build `backend/app/retrieval/indexer.py` using `fastembed` (`BAAI/bge-small-en-v1.5`), `faiss-cpu`, and `rank-bm25`, plus `backend/scripts/ingest.py` to run full ingestion end-to-end and persist `index.faiss` and `index_meta.json` in `backend/data/`.
   - Run `backend/scripts/ingest.py` and confirm persisted index files load cleanly.
   - Commit: `feat(retrieval): add local fastembed FAISS and BM25 indexing pipeline`

4. **Hybrid RRF + Label Boost + Cross-Encoder Reranker**:
   - Build `backend/app/retrieval/hybrid_search.py` combining FAISS top-15 + BM25 top-15 via Reciprocal Rank Fusion (`k=60`), regex label boosting (`Table X.Y.Z`, `Figure X.Y.Z`, `Definition X.Y.Z`, `Section X.Y`), and local cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) returning top-6 chunks + relevance gating score.
   - Test top-3 retrieval recall against all 4 of Mr. X's failure questions (`Table A.1.1` p. 47, `Figure 7.1.1` p. 33, House-price model p. 16, `Table 3.5.1` p. 18) plus figure-only queries (`Figure 3.2.1`, `Figure 5.3.1`, `Figure 8.1.1`).
   - Update Phase 2 checkboxes `[x]` in `MASTER_PLAN.md`.
   - Commit: `feat(retrieval): add hybrid RRF search, label boosting, and cross-encoder reranker`

5. **Merge to `main`**:
   - Run `git checkout main && git merge --no-ff feat/hybrid-retrieval -m "merge: Phase 2 structure-aware chunking and hybrid retrieval"`
```

---

## Step 3 — Sandboxed Python Math Tool & Grounded Gemini RAG Agent

> **Note:** Ensure `GEMINI_API_KEY` is set in your `.env` file before running this step.

```text
Read @MASTER_PLAN.md (Sections 1.2, 2.4, 3.4, and Phase 3 in Section 8) and execute Phase 3 — Sandboxed Python Math Tool & Grounded Gemini RAG Agent on a dedicated feature branch:

1. **Branch Setup & Docs Check**:
   - Ensure `main` is clean and run `git checkout -b feat/gemini-rag-agent`.
   - Read the `gemini-api-dev` skill and fetch the latest Gemini MCP documentation for Interactions API, Function Calling, and Streaming (strictly use `google-genai >= 3.5.0` with `gemini-4-hydrogen` primary and `gemini-3.5-flash-lite` fallback; never use deprecated SDKs or `gemini-2.5/2.0/1.5` models).

2. **AST-Safe Python Math Tool**:
   - Build `backend/app/agent/math_tool.py`: an AST-validated sandboxed Python calculator (no `eval`/`exec`) supporting arithmetic, `math` functions, and ML helpers (`sigmoid`, `softmax`, `f1_score`, `bayes_posterior`) returning exact values and step-by-step working.
   - Verify safe expression evaluation and blocked unsafe expressions (imports, attribute access, etc.).
   - Commit: `feat(agent): implement AST-sandboxed Python math calculator and ML helpers`

3. **Gemini Interactions Client & Tool/Streaming Loop**:
   - Build `backend/app/schemas.py` and `backend/app/agent/gemini_client.py` wrapping `google-genai` Interactions API (`gemini-4-hydrogen` primary + `gemini-3.5-flash-lite` fallback on `429`/transient errors), supporting both unary function-calling turns and async SSE event streaming.
   - Commit: `feat(agent): add google-genai Interactions client with fallback and streaming`

4. **Grounded RAG Service & Smoke Test**:
   - Build `backend/app/agent/rag_service.py` implementing:
     - `calculate_python` tool integration for all arithmetic & unit conversions (e.g., `$1000` units in the house-price model -> `$179,500`).
     - Strict book-only grounding over retrieved chunks.
     - Explicit false-premise refutation (citing what the book actually states).
     - Clear `"I don't know"` refusal with `sources: []` when unanswerable from the PDF.
   - Smoke-test on Mr. X's 4 questions + 1 out-of-book question, verify exact `(section, page, type, label)` citations, and check off Phase 3 `[x]` in `MASTER_PLAN.md`.
   - Commit: `feat(rag): build grounded RAG service with Python math tool, refutation, and refusal logic`

5. **Merge to `main`**:
   - Run `git checkout main && git merge --no-ff feat/gemini-rag-agent -m "merge: Phase 3 sandboxed Python math tool and grounded Gemini RAG agent"`
```

---

## Step 4 — FastAPI Server & Supabase Dual-Mode Persistence (Anonymous Guest + Account Claim)

> **Note:** Create a free Supabase project, paste `supabase/schema.sql` (generated in sub-step 2 below) into the Supabase SQL Editor, and add `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and `SUPABASE_SERVICE_ROLE_KEY` (plus `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_ANON_KEY`) to `.env`.

```text
Read @MASTER_PLAN.md (Sections 4, 5, and Phase 4 in Section 8) and execute Phase 4 — FastAPI Backend & Supabase Persistence on a dedicated feature branch:

1. **Branch Setup**:
   - Ensure `main` is clean and run `git checkout -b feat/fastapi-supabase`.

2. **Supabase Schema & Dual-Mode Persistence Store**:
   - Create `supabase/schema.sql` with `chat_sessions`, `chat_messages`, indexes, `updated_at` trigger, and Row-Level Security policies exactly as specified in Section 4.2.
   - Build `backend/app/db/supabase_store.py` supporting anonymous per-browser chat history via `X-Client-ID` (`user_id IS NULL`), optional authenticated account mode via `Authorization: Bearer <supabase_jwt>` (`supabase.auth.get_user`), guest-to-account migration (`claim_sessions(client_id, user_id)`), and automatic local SQLite fallback when Supabase env vars are omitted.
   - Commit: `feat(db): add Supabase chat history schema, guest/auth store, and SQLite fallback`

3. **FastAPI Endpoints & Input/Error Guardrails**:
   - Build `backend/app/main.py` implementing:
     - `POST /ask` matching NidusLab's exact JSON contract (`question` -> `answer`, `sources`), input validation (`400`/`422` for empty/blank/oversized input), and `429`/timeout resilience.
     - `POST /api/chat/stream` (SSE streaming `status`, `math_trace`, `delta`, `sources`, `metrics`, `done`, `error` + Supabase auto-save).
     - `/api/sessions` CRUD + `POST /api/sessions/claim`.
     - `GET /api/assets/{category}/{filename}`, `GET /api/pdf/page/{page}`, and `GET /health`.
   - Commit: `feat(api): expose FastAPI /ask contract, SSE chat stream, sessions, and visual asset endpoints`

4. **Backend API & Contract Tests**:
   - Write and run `backend/tests/test_api.py` via `pytest` covering `/ask` schema, input validation, math tool safety, asset serving, and session/claim flows.
   - Update Phase 4 checkboxes `[x]` in `MASTER_PLAN.md`.
   - Commit: `test(api): add FastAPI contract, validation, math sandbox, and session persistence tests`

5. **Merge to `main`**:
   - Run `git checkout main && git merge --no-ff feat/fastapi-supabase -m "merge: Phase 4 FastAPI backend, Supabase persistence, and API tests"`
```

---

## Step 5 — Modern LLM Web UI (Next.js + Tailwind + KaTeX + Visual Source Drawer + Supabase Auth)

```text
Read @MASTER_PLAN.md (Section 6, Section 7, and Phase 5 in Section 8) and execute Phase 5 — Modern LLM Frontend UI on a dedicated feature branch (verify `node_modules/` and `.next/` stay untracked):

1. **Branch Setup**:
   - Ensure `main` is clean and run `git checkout -b feat/nextjs-chat-ui`.

2. **Next.js Workspace & Editorial Theme Scaffold**:
   - Scaffold `frontend/` with Next.js (App Router, TypeScript, Tailwind CSS) and install `@supabase/supabase-js`, `react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, `katex`, and `lucide-react`.
   - Configure the Editorial AI Workspace aesthetic (warm parchment light mode & crisp obsidian dark mode, typography, KaTeX styles, zero generic AI purple gradients), Supabase client, and `nidus_client_id` guest manager + SSE helper in `frontend/src/lib/`.
   - Commit: `feat(ui): scaffold Next.js frontend with editorial theme, KaTeX, and Supabase client`

3. **Left Sidebar & Optional Supabase Auth Claim Flow**:
   - Build the collapsible Left Sidebar with New Chat (`⌘K`), search filter, recency-grouped Supabase sessions (Today, Yesterday, Previous 7 Days, Older), inline rename/delete, Guest workspace indicator, and `"Sign in to save progress"` Supabase Auth modal (Email/Password sign-in & sign-up) that automatically triggers `POST /api/sessions/claim` on login and rotates `nidus_client_id` on sign-out.
   - Commit: `feat(ui): add Supabase chat history sidebar and optional auth claim modal`

4. **Center Streaming Chat Canvas**:
   - Build the Center Chat Canvas with zero-state welcome view, the 5 one-click starter cards (including Mr. X's 4 questions + out-of-book trap), live SSE token streaming, GFM tables, KaTeX math rendering, collapsible `"Python Math & Retrieval"` working pill, clickable citation chips, and latency/token/`$0.00` telemetry footer.
   - Commit: `feat(ui): add streaming LLM chat canvas with KaTeX math, working pill, and telemetry`

5. **Right Visual Source Inspector Drawer & E2E Build Verification**:
   - Build the collapsible Right Visual Source Inspector that automatically opens when a `figure` or `table` is cited, showing the cropped 300-DPI Figure/Table PNG alongside the answer with tabs for **Visual Asset**, **Source Text**, and **Full PDF Page (`1–48`)** with zoom.
   - Run `npm run build` and test the full browser flow (guest history, auth modal, starter prompts, streaming, visual drawer) end-to-end.
   - Check off Phase 5 `[x]` in `MASTER_PLAN.md`.
   - Commit: `feat(ui): add side-by-side visual figure/table and PDF page inspector drawer`

6. **Merge to `main`**:
   - Run `git checkout main && git merge --no-ff feat/nextjs-chat-ui -m "merge: Phase 5 modern Next.js LLM UI with Supabase auth and visual inspector"`
```

---

## Step 6 — 25-Question Automated Evaluation Benchmark & Honest Error Analysis

```text
Read @MASTER_PLAN.md (Section 2, Phase 6 in Section 8) and the testing requirements in `NidusLab_AI_Software_Engineer_Intern_Task.pdf`, then execute Phase 6 — 25-Question Evaluation Suite & Error Analysis using branches cleanly:

1. **Branch Setup**:
   - Ensure `main` is clean and run `git checkout -b test/25q-eval-benchmark`.

2. **25+ Question Ground-Truth Benchmark Suite**:
   - Build `backend/tests/evaluate_25_questions.py` containing at least 25 rigorous test questions with ground-truth answers and expected `(section, page, type, label)` citations — at least 5 questions in each of the 5 mandatory categories:
     - Text (definitions, explanations, subtle nuances)
     - Tables (multi-column filtering, comparisons, 2D confusion matrix `Table 5.3.1`, `Table A.1.1`, `Table 3.5.1`)
     - Figures (facts present ONLY inside vector figures: `Figure 7.1.1` loan tree paths, `Figure 3.2.1` `1.91x + 3.43`, `Figure 5.3.1` AUC scores, `Figure 8.1.1` 46 params, `Figure 9.3.1` scree plot)
     - Calculations (House-price `$179,500`, Exercise 2.1 medical test at 10% prevalence, Exercise 5.1 fraud precision/recall, softmax/odds calculations)
     - Out-of-Book & False-Premise (topics not in the book expecting `"I don't know"` + `sources: []`, plus false-premise questions expecting explicit refutation + book evidence)
   - Commit: `test(eval): add 25+ question multi-modal RAG evaluation suite`

3. **Benchmark Run, Dedicated Fix Branch (If Needed) & Mistake Analysis**:
   - Run the full 25+ question suite against `POST /ask` and save results to `backend/data/eval_results.json`.
   - If any fixable retrieval/extraction/prompt bugs are uncovered, handle them professionally: merge or stay clean, branch `fix/<short-bug-name>` from `main` (or fix cleanly in a dedicated `fix(...): ...` commit), re-run the evaluation suite to verify the fix, and merge cleanly.
   - Record the final pass/fail score and 3 genuine mistakes/edge-case failures with exact root causes. Check off Phase 6 `[x]` in `MASTER_PLAN.md`.
   - Commit: `test(eval): record verified benchmark results and 3 root-cause failure analyses`

4. **Merge to `main`**:
   - Run `git checkout main && git merge --no-ff test/25q-eval-benchmark -m "merge: Phase 6 25-question benchmark suite and error analysis"`
```

---

## Step 7 — Docker Setup, Mandatory NidusLab Deliverables & GitHub Push Audit

```text
Read @MASTER_PLAN.md (Phase 7 in Section 8) and Page 3–4 of `NidusLab_AI_Software_Engineer_Intern_Task.pdf`, then execute Phase 7 — Dockerization & Final NidusLab Deliverables on a dedicated branch:

1. **Branch Setup**:
   - Ensure `main` is clean and run `git checkout -b docs/docker-and-deliverables`.

2. **Docker & Compose Setup**:
   - Create `backend/Dockerfile`, `frontend/Dockerfile`, and `docker-compose.yml` so `docker compose up --build` launches the full stack cleanly while keeping `POST http://localhost:8000/ask` directly accessible for NidusLab's grading script.
   - Verify Docker configuration/build cleanly.
   - Commit: `chore(docker): add backend/frontend Dockerfiles and docker-compose setup`

3. **Technical & Architecture Documentation**:
   - Author clear, honest, human-readable `README.md` (quickstart for local & Docker, `.env` setup, key choices for tables/figures/maths, Supabase guest/auth setup, and *"What does not work well yet"*) and `ARCHITECTURE.md` (clean ingestion & query pipeline diagrams + explanations).
   - Commit: `docs: add README.md and ARCHITECTURE.md explaining pipeline and engineering choices`

4. **Test Report, AI Usage Disclosure & Final Verification**:
   - Author `TEST_REPORT.md` (all 25+ test questions grouped by the 5 types, pass/fail accuracy table, and 3 documented mistakes with root causes) and `AI_USAGE.md` (honest disclosure of AI tools used, AI vs human parts, 1 rejected AI idea & why, 1 caught AI mistake & how it was found).
   - Run final checks (`pytest`, `POST /ask` smoke test, `npm run build`, and `git status` secret check), and check off all remaining `[x]` items in `MASTER_PLAN.md`.
   - Commit: `docs: add TEST_REPORT.md, AI_USAGE.md, and complete MASTER_PLAN.md checklist`

5. **Merge to `main` & Final GitHub Audit**:
   - Run `git checkout main && git merge --no-ff docs/docker-and-deliverables -m "merge: Phase 7 Docker setup and NidusLab submission documentation"`
   - Run `git log --graph --oneline --decorate` and `git status` to verify a clean working tree, zero committed secrets, and complete branch/merge history.
   - Give me a concise 3–5 minute demo video walkthrough script (covering 1 table, 1 figure, and 1 calculation question) and the exact commands to push all branches/tags to a **private** GitHub repository (`git remote add origin <repo-url> && git push -u origin main`).
```
