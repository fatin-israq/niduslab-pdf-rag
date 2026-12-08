# AI Usage Disclosure — NidusLab PDF RAG Chatbot

Per NidusLab's instructions, this is an honest account of every AI tool used while building this project, how work was divided between the AI and myself, an AI suggestion I rejected, and a real AI-introduced bug I discovered through testing.

---

## 1. Which AI Tools I Used and What I Used Them For

1. **Antigravity (Google Gemini Coding Agent in IDE)**:
   - Used as a pair-programming and implementation assistant across the seven development phases: drafting module skeletons, FastAPI routes, Pydantic schemas, Next.js UI components, unit/benchmark tests, Dockerfiles, and initial documentation drafts.
2. **Google Gemini API (`gemini-4-hydrogen` & `gemini-3.5-flash-lite` via `google-genai`)**:
   - Used offline once via `backend/scripts/describe_figures.py` (`gemini-4-hydrogen` vision) to generate first-pass structured text descriptions of the 18 cropped vector figures (`backend/data/figure_descriptions.json`).
   - Used at runtime as the grounded synthesis and tool-calling LLM inside the chatbot.

---

## 2. What the AI Mostly Wrote vs. What I Drove, Changed, or Verified Myself

### Parts Mostly Written by AI (with my specification & review)
- Boilerplate FastAPI application wiring, SSE frame formatting, and Pydantic v2 models (`backend/app/main.py`, `backend/app/schemas.py`).
- Dual-mode persistence layer (`backend/app/db/supabase_store.py`) implementing Supabase PostgreSQL CRUD plus the local SQLite fallback.
- Next.js App Router frontend components (`frontend/src/components/*`: sidebar, streaming chat canvas, KaTeX rendering, visual source inspector drawer, and auth modal).
- Initial test scaffolding (`backend/tests/test_api.py`, `backend/tests/evaluate_25_questions.py`) and Dockerfiles.

### Parts I Drove, Audited, or Changed Myself
- **Ground-Truth PDF Audit (before writing code):** I opened and inspected `Machine_Learning_Essentials.pdf` directly across all 48 pages to identify the `+4` PDF-to-printed page offset, confirm that all 18 figures are canvas-drawn vector graphics (`0` raster images), catalog all 15 comparison tables (including `Table 5.3.1`'s nested 2D matrix), and list every calculation and unit trap (such as `$1000` units on PDF p. 16).
- **Architecture & Product Decisions:** I chose the \$0-cost stack — specifically local CPU ONNX embeddings (`BAAI/bge-small-en-v1.5`) and cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) so zero Gemini quota is consumed during retrieval, pre-committed verified figure descriptions so evaluators don't need a vision pass, guest-first Supabase history with optional account migration, and single-image Hugging Face Spaces + Vercel free deployment compatibility.
- **Data Quality Verification:** I inspected extracted tables (`backend/data/tables.json`) and manually verified the 18 offline figure descriptions (`backend/data/figure_descriptions.json`) against the cropped 300-DPI PNGs to confirm figure-only facts (`ŷ = 1.91x + 3.43`, `AUC = 0.95` vs `0.86`, `40k` / `0.45` thresholds, `46` MLP parameters, ~`20/64` PCA components).
- **Evaluation, Debugging & Infrastructure:** I designed the 31-question stress test (adding hard multi-column filters, textbook exercises, false-premise reversals, and borderline out-of-book trap `OF7`), audited raw benchmark outputs across 3 runs, directed the fixes for every failure mode (`0f7079a`, `dec9f1f`, `56a8467`), and set up the live environment (Google AI Studio key, Supabase SQL schema/grants, private GitHub repo, and cloud deployment).

---

## 3. One AI Idea I Did Not Accept, and Why

- **Rejected Idea:** Using Python's built-in `eval()` with restricted globals (`eval(expr, {"__builtins__": {}}, math_funcs)`) for the Python math calculator tool — or letting the LLM skip the tool for "simple" arithmetic.
- **Why I Rejected It:**
  1. **Security & DoS risk:** Restricted-globals `eval()` in Python is well known to be bypassable via dunder attribute chains (`().__class__.__bases__[0].__subclasses__()`) and does not stop trivial CPU/memory DoS expressions such as `9**9**9`. Even in a take-home project, accepting arbitrary LLM-generated strings into `eval()` is poor engineering hygiene.
  2. **Silent unit/arithmetic errors:** Allowing the LLM to decide when arithmetic is "simple enough" to do mentally defeats the point of deterministic maths (especially when a problem combines arithmetic with `$1000` unit scaling).
- **What I Did Instead:** Built an explicit Python `ast` tree walker ([`backend/app/agent/math_tool.py`](backend/app/agent/math_tool.py)) with a strict node/operator allowlist, zero `eval()`/`exec()`/`import`/attribute access, hard AST depth/node caps, exponent magnitude limits, and tested ML helper functions (`sigmoid`, `softmax`, `f1_score`, `bayes_posterior`, `binary_entropy`, `gini`, `mlp_params`), backed by security unit tests in `backend/tests/test_api.py`.

---

## 4. One Mistake the AI Made, and How I Found It

- **The Mistake (Softmax Tool-Call Retry Spiral & Silent Empty-Text False Refusal):**
  - The AI originally implemented `math_tool.py` without allowing safe integer indexing on list outputs and implemented `gemini_client.py` with a fixed `max_tool_rounds = 6` loop that returned an empty string `""` if the final round was still a tool call. Meanwhile, `rag_service.py` treated an empty answer string as a refusal (`_is_refusal_text("") -> True`).
- **How I Found It:**
  - When I ran the full 31-question live benchmark (`backend/tests/evaluate_25_questions.py`, Run 2), Question **C4** (*softmax `[2.0, 1.0, 0.1]` as percentages*) returned `"I don't know — Machine Learning Essentials does not cover this."` with `sources: []`.
  - Because I knew Section 4.3 explicitly covers `[2.0, 1.0, 0.1]`, I inspected the retrieval diagnostics and tool execution logs. Retrieval had worked perfectly (`Worked Example: From scores to probabilities`, PDF p. 22, was Rank #1 with cross-encoder score `+7.18`). Tracing the tool loop showed `softmax([2.0, 1.0, 0.1])` succeeded on call #1, but the model's follow-up indexing calls (`softmax(...)[0] * 100`) were rejected by the AST validator until all 6 rounds ran out, leaving empty text that silently triggered an out-of-book refusal.
- **How I Fixed It (commit `56a8467`):**
  - Added strictly validated integer `ast.Subscript` indexing on numeric lists (with clear hints on valid expressions, keeping zero attribute access) in `math_tool.py`, forced a final `tools=None` synthesis turn in `gemini_client.py` so exhausted tool loops always synthesize an answer from completed tool outputs, and added unit regression tests in `test_api.py`. Re-running `C4` passed immediately with exact `65.90%`, `24.24%`, `9.86%`.

*(I also caught two smaller AI mistakes during testing: missing `GRANT` statements for Supabase API roles in `supabase/schema.sql`, fixed in `0f7079a`, and a brittle `SOURCES_USED:` regex that failed to strip `**Sources Used:** [C1, C2]` from the fallback model, fixed in `dec9f1f`.)*
