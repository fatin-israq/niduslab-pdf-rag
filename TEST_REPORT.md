# Test Report — NidusLab PDF RAG Chatbot

This report documents the end-to-end evaluation of `POST /ask` against **`Machine_Learning_Essentials.pdf`** (48 pages) using our automated benchmark suite ([`backend/tests/evaluate_25_questions.py`](backend/tests/evaluate_25_questions.py)) and raw recorded outputs ([`backend/data/eval_results.json`](backend/data/eval_results.json)).

---

## 1. Executive Summary

- **Total Curated Questions:** **31** (exceeding the minimum 20 across all 5 required types, including all 4 of *Mr. X's* failure cases plus hard multi-column filters, figure-only readings, unit traps, textbook exercises, borderline out-of-book traps, and false-premise refutations).
- **Final Verified Run (Run 3 — `2026-12-08T15:31:59Z`):** **30 / 31 passed (`96.77%`)**
  - Schema compliance (`{answer, sources}` with exact types & PDF pages `1..48`): **30 / 31**
  - Factual answer accuracy: **30 / 31**
  - Citation accuracy (`section`, `page`, `type`, `label`, or `[]` on refusals): **30 / 31**
  - Single failure (`C6`): HTTP `504` gateway timeout after `90.0s` during a Gemini free-tier upstream `503` spike (note: `C6` passed accurately in both Run 1 and Run 2; see Mistake **M3** below).
- **Offline Unit & API Contract Suite (`pytest backend/tests/test_api.py`):** Covers `/ask` schema validation, empty/oversized input rejection (`422`), LLM error resilience (`503`/`504`), AST math sandbox security (blocking `eval`/`__import__`/dunder traversal/exponent DoS), citation/tag stripping, and Supabase/SQLite guest + claim persistence.

### Pass/Fail Breakdown by Question Type (Final Verified Run)

| Category | Passed / Total | Answer OK | Citation OK | Pass Rate | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Text** (definitions, nuance, explanations) | **6 / 6** | 6 / 6 | 6 / 6 | **100.0%** | Includes data leakage rule, Laplace smoothing, dropout, bias–variance |
| **2. Tables** (filters, 2D matrix, comparisons) | **6 / 6** | 6 / 6 | 6 / 6 | **100.0%** | Includes Mr. X's `Table A.1.1`, 2D `Table 5.3.1`, `Table 3.5.1`, `7.2.1`, `8.2.1` |
| **3. Figures** (trees, plots, AUC, MLP, scree) | **6 / 6** | 6 / 6 | 6 / 6 | **100.0%** | Includes Mr. X's `Figure 7.1.1`, legend `ŷ = 1.91x + 3.43`, AUC `0.95` vs `0.86` |
| **4. Calculations** (Python maths & unit traps) | **5 / 6** | 5 / 6 | 5 / 6 | **83.33%** | Includes Mr. X's `\$179,500`, Bayes `67.9%`, F1 `47.5%`, Softmax, odds; `C6` hit 90s upstream `504` |
| **5. Out-of-Book & False-Premise** | **7 / 7** | 7 / 7 | 7 / 7 | **100.0%** | 3 fast-gated OOB (`<620ms`), 1 borderline OOB (`OF7`), 3 false-premise refutations |
| **Overall** | **30 / 31** | **30 / 31** | **30 / 31** | **96.77%** | **0 leaked `[C#]` tags; 0 hallucinated citations** |

### Benchmark Iteration Progress

| Run | Score | Pass Rate | Key Findings & Fixes Applied |
| :---: | :---: | :---: | :--- |
| **Run 1** | 26 / 30 | 86.67% | 29/30 factually right, but exposed leaked `**Sources Used:** [C1, C2, C4]` and inline `[C#]` tags under fallback model (`M2`), `C4` HTTP `503` from daily-quota retry thrashing (`M3`), and 3 overly rigid Markdown/KaTeX check regexes (`T3`, `T6`, `OF5`). |
| **Run 2** | 30 / 31 | 96.77% | After commit `dec9f1f` (tag stripping + 1-hour daily-quota cooldown) and adding borderline OOB test `OF7`: 30/31 passed (`OF7` refused cleanly). Exposed `C4` tool-call retry spiral and silent empty-text false refusal (`M1`). |
| **Run 3** | **30 / 31** | **96.77%** | After commit `56a8467` (safe integer list indexing in `math_tool.py` + forced `tools=None` final synthesis turn): `C4` passed in `12.7s` with exact `65.90% / 24.24% / 9.86%`; 100% on Text, Tables, Figures, and OOB/False-Premise; single failure `C6` was an upstream Gemini `503` + `90s` timeout (`M3`). |

---

## 2. All 31 Test Questions Grouped by Type

### Group 1 — Text (`6 / 6` Passed)

| ID | Question | Expected Ground Truth | Cited Source(s) (PDF Page) | Latency | Result |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **T1** | How does the book define generalisation, and what is the generalisation gap? | Generalisation: performing well on unseen new data from the same source. Gap: difference between training and new-data performance. | `Definition 1.4.1`, Sec 1.4 (p. 7) | 4.6s | **PASS** |
| **T2** | Why is calculating feature averages for scaling on the full dataset before splitting it considered data leakage, and what rule does the book give to avoid it? | Leaks evaluation distribution into training, inflating apparent performance. Fit all data-dependent preprocessing on training split only, apply unchanged to val/test. | `Definition 5.1.2` & `Key Idea: Avoid data leakage`, Sec 5.1 (p. 24) | 6.4s | **PASS** |
| **T3** | Without Laplace smoothing, what happens in a Naïve Bayes classifier when a test e-mail contains a word never seen in spam during training? | Unseen feature receives probability `0`, multiplying the product to `0` and vetoing the spam class outright. | `Definition 6.2.2`, Sec 6.2 (p. 31) | 4.1s | **PASS** |
| **T4** | How does dropout behave during training compared to when making predictions, according to the book? | Randomly switches off a fraction of units at each training step; uses all units during prediction. | `Definition 8.4.1`, Sec 8.4 (p. 41) | 17.2s | **PASS** |
| **T5** | According to the book, how should hyperparameters be chosen and how many times should the final test set be used? | Chosen via held-out validation data (never final test data; grid/random/Bayesian search); final test set used exactly once. | `Definition 1.6.1` (p. 8), Sec 5.4 (p. 26), `Figure 1.5.1` (p. 8) | 12.7s | **PASS** |
| **T6** | In the bias-variance trade-off, what three components make up expected error on new data, and what happens to bias and variance when a model becomes more flexible? | Bias, variance, and irreducible noise. Higher flexibility lowers bias and raises variance. | `Definition 3.4.1` (p. 17), `Figure 3.4.1` (p. 18), Sec 3.4 (p. 17) | 12.3s | **PASS** |

---

### Group 2 — Tables (`6 / 6` Passed)

| ID | Question | Expected Ground Truth | Cited Source(s) (PDF Page) | Latency | Result |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **TB1** *(Mr. X)* | Which algorithms are slow to scale to big data? | *k*-nearest neighbours (*k*-NN) and Kernel SVM. | `Table A.1.1`, Sec A.1 (p. 47) | 12.2s | **PASS** |
| **TB2** | According to Table A.1.1, which algorithm(s) have high interpretability AND do not require feature scaling? | Only Decision tree (Linear/logistic regression has high interpretability but needs scaling = yes). | `Table A.1.1`, Sec A.1 (p. 47) | 4.1s | **PASS** |
| **TB3** | In the binary confusion matrix (Table 5.3.1), what outcome is in the cell for Actual Positive and Predicted Negative, and what outcome is in Actual Negative and Predicted Positive? | Actual Positive & Predicted Negative = False negative (FN); Actual Negative & Predicted Positive = False positive (FP). | `Table 5.3.1` & Sec 5.3 (p. 25) | 17.8s | **PASS** |
| **TB4** | Using Table 3.5.1, compare ordinary least squares, ridge, and lasso regression on whether a direct formula is available and how each handles correlated features. | Direct formula: OLS=yes, Ridge=yes, Lasso=no. Correlated features: OLS=poorly, Ridge=well, Lasso=keeps one, drops others. | `Table 3.5.1`, Sec 3.5 (p. 18) | 4.5s | **PASS** |
| **TB5** | According to Table 7.2.1, how do bagging/random forest and gradient boosting differ in typical base learner, what they mainly reduce, and risk of overfitting? | Bagging/RF: deep trees, reduces variance, low overfitting risk. Boosting: shallow trees, reduces bias, higher risk (needs early stopping). | `Table 7.2.1`, Sec 7.2 (p. 35) | 9.4s | **PASS** |
| **TB6** | In Table 8.2.1, which activation function avoids 'dead' units and what is its output range? Also, which activation function is centred on zero with output range -1 to 1? | Leaky ReLU avoids dead units (output range: all values); tanh is centred on zero (output range: −1 to 1). | `Table 8.2.1`, Sec 8.2 (p. 40) | 14.0s | **PASS** |

---

### Group 3 — Figures (`6 / 6` Passed)

| ID | Question | Expected Ground Truth | Cited Source(s) (PDF Page) | Latency | Result |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **F1** *(Mr. X)* | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, **Reject** (`Income > 40k?` -> yes -> `Debt ratio > 0.45?` -> yes -> Reject). | `Figure 7.1.1`, Sec 7.1 (p. 33) | 12.2s | **PASS** |
| **F2** | Following the loan approval tree in Figure 7.1.1, what is the decision for an applicant whose income is 35k and who has a guarantor? | **Approve** (`Income > 40k?` -> no -> `Has guarantor?` -> yes -> Approve). | `Figure 7.1.1`, Sec 7.1 (p. 33) | 4.0s | **PASS** |
| **F3** | What is the exact fitted least-squares line equation displayed in the plot legend of Figure 3.2.1? | `ŷ = 1.91x + 3.43` (slope 1.91, intercept 3.43). | `Figure 3.2.1`, Sec 3.2 (p. 16) | 4.8s | **PASS** |
| **F4** | What are the AUC scores of the two classifiers shown in the ROC plot (Figure 5.3.1), and which classifier performs better? | *k*-NN (`k=15`): `AUC = 0.95`; Logistic regression: `AUC = 0.86`. *k*-NN performs better. | `Figure 5.3.1`, Sec 5.3 (p. 27) | 8.6s | **PASS** |
| **F5** | In the neural network diagram (Figure 8.1.1), how many units are in each layer and how many total learned parameters (including biases) does the network have? | Input 3, Hidden 1: 4, Hidden 2: 4, Output 2 (`3-4-4-2`); **46** learned parameters (`16 + 20 + 10`). | `Figure 8.1.1`, Sec 8.1 (p. 39) | 16.0s | **PASS** |
| **F6** | In the PCA scree plot for handwritten digit images (Figure 9.3.1), how many total components are plotted and about how many are needed to retain 90% of the variance? | **64** total components (`8×8` pixels); about **20** components retain 90% cumulative variance. | `Figure 9.3.1` & `Worked Example: Compressing images`, Sec 9.3 (p. 45) | 17.2s | **PASS** |

---

### Group 4 — Calculations (`5 / 6` Passed in Run 3)

| ID | Question | Expected Ground Truth | Cited Source(s) (PDF Page) | Latency | Result |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **C1** *(Mr. X)* | House-price model: 70 m², 5 years old. Price? | `40 + 2.1×70 − 1.5×5 = 179.5` thousand dollars = **\$179,500**. | `Worked Example: Reading a fitted model` (p. 16), Ch. 3 Exercises (p. 19) | 29.6s | **PASS** |
| **C2** | In the book's medical-test example (Exercise 2.1), roughly what percentage of positive test results are true cases if the disease affects 10% of people? | `950 / 1400 = 67.86%` (~67.9%). | `Worked Example: A medical test` (p. 11), Ch. 2 Exercises (p. 14) | 24.1s | **PASS** |
| **C3** | In Exercise 5.1, the fraud model's threshold is lowered and it now flags 300 transactions, 95 of them truly fraudulent. Using the book's fraud worked example from Section 5.3, calculate its precision, recall, and F1 score. | Precision `95/300 = 31.67%`, Recall `95/100 = 95.0%`, F1 `47.5%` (`0.475`). | `Worked Example: Why accuracy can mislead` (p. 26), Ch. 5 Exercises (p. 28) | 56.7s | **PASS** |
| **C4** | Using the softmax scores `[2.0, 1.0, 0.1]` from the Section 4.3 worked example (cat, dog, rabbit), calculate the exact softmax probabilities as percentages. | Cat `65.90%`, Dog `24.24%`, Rabbit `9.86%` (book rounds to ~66%, 24%, 10%). | `Worked Example: From scores to probabilities`, Sec 4.3 (p. 22) | 12.7s | **PASS** |
| **C5** | In the credit default model from Section 4.2, 'number of late payments' has weight `0.4` and 'years with current employer' has weight `-0.7`. Calculate the exact odds multiplier for 2 additional late payments and for 1 additional year with the current employer. | 2 late payments: `e^0.8 ≈ 2.226x`; 1 year with employer: `e^-0.7 ≈ 0.497x`. | `Worked Example: Interpreting a credit model`, Sec 4.2 (p. 21) | 49.0s | **PASS** |
| **C6** | Using the book's house-price regression model from Section 3.2, calculate both the predicted price and the residual if an 85 m² house aged 10 years actually sold for \$215,000. | Predicted `203.5k` (`\$203,500`); Residual `+11.5k` (`+\$11,500`). | *(HTTP 504 timeout at 90.0s due to upstream Gemini 503 spike; passed in Runs 1 & 2)* | 90.0s | **FAIL** *(504)* |

---

### Group 5 — Out-of-Book & False-Premise (`7 / 7` Passed)

| ID | Question | Expected Ground Truth | Cited Source(s) (PDF Page) | Latency | Result |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **OF1** | How does Transformer multi-head rotary positional embedding (RoPE) work? | Out-of-book refusal (`I don't know...`, `sources: []`). | `[]` *(fast-gated)* | 0.40s | **PASS** |
| **OF2** | How does LoRA (Low-Rank Adaptation) reduce GPU memory usage during LLM fine-tuning? | Out-of-book refusal (`I don't know...`, `sources: []`). | `[]` *(fast-gated)* | 0.61s | **PASS** |
| **OF3** | How do SHAP values use cooperative game theory Shapley values to explain model predictions? | Out-of-book refusal (`I don't know...`, `sources: []`). | `[]` *(fast-gated)* | 0.40s | **PASS** |
| **OF4** *(Mr. X)* | Does ridge regression set weights to exactly zero? | **No** — ridge shrinks weights smoothly toward zero but rarely sets any to zero; only lasso sets weights to exactly zero (`Table 3.5.1`). | `Table 3.5.1` (p. 18) & Sec 3.5 (p. 17) | 18.5s | **PASS** |
| **OF5** | In Figure 5.3.1, logistic regression achieves a higher AUC than *k*-NN (`k=15`), right? | **No** — *k*-NN (`k=15`) is higher (`AUC = 0.95`) than logistic regression (`AUC = 0.86`). | `Figure 5.3.1`, Sec 5.3 (p. 27) | 17.4s | **PASS** |
| **OF6** | According to Table A.1.1, Naïve Bayes requires feature scaling and has high interpretability — is that right? | **No** — Naïve Bayes does **not** need feature scaling (`no`) and has **medium** interpretability. | `Table A.1.1`, Sec A.1 (p. 47) | 3.7s | **PASS** |
| **OF7** | What is the exact closed-form normal equation matrix formula for ridge regression? | Out-of-book refusal (`sources: []`) — `Table 3.5.1` mentions a direct formula exists, but the book never prints the matrix normal equation. | `[]` *(LLM-grounded refusal)* | 5.3s | **PASS** |

---

## 3. Three Documented Mistakes & Root-Cause Analysis

### Mistake 1 — Softmax Tool-Call Retry Spiral & Silent Empty-Text False Refusal (`C4`, Run 2)
- **What happened:** On Question `C4` (*softmax `[2.0, 1.0, 0.1]` as percentages*), `POST /ask` returned `"I don't know — Machine Learning Essentials does not cover this."` with `sources: []`, even though hybrid retrieval had ranked `Worked Example: From scores to probabilities` (p. 22) at **Rank #1** (`rerank_score = +7.18`).
- **Why it happened (two compounding bugs):**
  1. `math_tool.py` executed `softmax([2.0, 1.0, 0.1])` successfully on call #1, returning a Python list `[0.6590..., 0.2424..., 0.0986...]`. When the model tried to convert each element to percentages using a list comprehension (`[p * 100 for p in ...]`) or subscript indexing (`softmax([2.0, 1.0, 0.1])[0] * 100`), the strict AST allowlist rejected both without hinting at allowed expressions, causing the model to burn all `max_tool_rounds = 6` retrying.
  2. When the loop exited on a tool-only turn without a final text turn, `gemini_client.py` returned an empty answer string `""`, and `rag_service._is_refusal_text("")` silently mapped empty text to a false out-of-book refusal.
- **Fix & Verification (commit `56a8467`):** Added strictly validated integer `ast.Subscript` indexing on numeric lists (with actionable error hints and zero attribute traversal) in `math_tool.py`, and disabled tools (`tools=None`) on the final synthesis turn in `gemini_client.py`. In Run 3, `C4` passed in `12.7s` with exact `65.90%`, `24.24%`, `9.86%`.

### Mistake 2 — Internal Prompt Chunk Tags & Space-Separated Footer Leakage (`T3`, `C2`, `C6`, Run 1)
- **What happened:** When the backend failed over from `gemini-4-hydrogen` to `gemini-3.5-flash-lite`, final answers exposed internal prompt scaffolding: `"**Sources Used:** [C1, C2, C4]"` appeared at the end of `T3`, and inline `[C1]` / `[C1, C3]` markers leaked inside the body of `C2` and `C6`.
- **Why it happened:** `rag_service._SOURCES_FOOTER_RE` and `_StreamingFooterFilter` only matched the literal underscore token `SOURCES_USED:`, missing Markdown-styled space variants (`**Sources Used:** [...]`) emitted by the fallback model, and no post-processor stripped stray inline `[C#]` tags from the prose.
- **Fix & Verification (commit `dec9f1f`):** Generalized both batch and streaming footer regexes to handle `SOURCES_USED` and `Sources Used` with optional Markdown bold/backticks, and added `_strip_inline_chunk_tags()` (which extracts any leaked chunk indices as fallback citations before cleaning them out of user-facing prose). Verified **0 leaked tags** across all 31 questions in Run 3.

### Mistake 3 — Free-Tier Daily Quota Thrashing & Multi-Turn Upstream 503/Timeout Cascade (`C4` Run 1, `C6` Run 3)
- **What happened:** In Run 1, `C4` failed with HTTP `503` after `72.9s`. Even after fixing daily-quota failover, `C6` (which passed in Runs 1 and 2) failed in Run 3 with HTTP `504` after hitting the `90.0s` endpoint timeout guard.
- **Why it happened:** Originally, `gemini_client.py` treated daily RPD `429` exhaustion on `gemini-4-hydrogen` (20 requests/day on the free tier) identically to transient per-minute rate limits — retrying twice every 60 seconds and starving the fallback budget. After adding `_is_daily_quota_error()` with a 1-hour per-model cooldown and 3 transient retries (commit `dec9f1f`), wasted primary retries disappeared; however, multi-turn math calculations still require 2–4 sequential API calls and remain exposed to upstream free-tier `503` overload bursts inside the 90-second HTTP timeout.
- **Status:** Daily-quota thrashing is resolved; the free-tier upstream `503` latency tail on multi-turn tool calls is documented honestly in [`README.md`](README.md) as a known operational limitation (and cleanly surfaces HTTP `503`/`504` JSON errors instead of hanging).
