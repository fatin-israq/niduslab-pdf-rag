"""Automated 30-question multi-modal RAG evaluation benchmark for NidusLab PDF RAG.

Covers all 5 mandatory categories (6 questions each = 30 total):
1. Text (definitions, explanations, subtle nuances)
2. Tables (multi-column filtering, comparisons, 2D confusion matrix)
3. Figures (facts present ONLY inside vector figures)
4. Calculations (book formulas, unit conversions, multi-step arithmetic)
5. Out-of-Book & False-Premise (strict "I don't know" + sources: [], and explicit refutation)

Calls the exact `POST /ask` endpoint (either in-process via FastAPI `TestClient`
with full lifespan or against a live server via `--base-url`) and saves full
structured results to `backend/data/eval_results.json`.

Usage:
    backend/.venv/bin/python -m backend.tests.evaluate_25_questions
    backend/.venv/bin/python -m backend.tests.evaluate_25_questions --base-url http://127.0.0.1:8000
    backend/.venv/bin/python -m backend.tests.evaluate_25_questions --ids F1,C1,OF4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "backend" / "data" / "eval_results.json"

VALID_SOURCE_TYPES = {"text", "table", "figure", "formula"}

REFUSAL_PATTERNS = (
    re.compile(r"\bi\s+don['’]t\s+know\b", re.IGNORECASE),
    re.compile(r"\bdoes\s+not\s+cover\b", re.IGNORECASE),
    re.compile(r"\bnot\s+covered\s+in\b", re.IGNORECASE),
)

NEGATION_PATTERNS = (
    re.compile(r"\bno\b", re.IGNORECASE),
    re.compile(r"\bdoes\s+not\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\b", re.IGNORECASE),
    re.compile(r"\bfalse\b", re.IGNORECASE),
    re.compile(r"\bincorrect\b", re.IGNORECASE),
    re.compile(r"\bnot\s+true\b", re.IGNORECASE),
    re.compile(r"\bactually\b", re.IGNORECASE),
    re.compile(r"\binstead\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class ExpectedCitation:
    """Acceptable `(section, page, type, label)` citation target.

    If `label` is `None`, any label on that `(section, page, type)` matches.
    If `type` is `None`, any valid source type on that `(section, page)` matches.
    """

    section: str
    page: int
    type: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class EvalCase:
    """Single ground-truth evaluation test case."""

    id: str
    category: str
    subcategory: str
    question: str
    ground_truth: str
    expected_citations: tuple[ExpectedCitation, ...] = ()
    # Each element is a tuple of regex alternatives; at least ONE regex in EVERY group must match.
    required_pattern_groups: tuple[tuple[str, ...], ...] = ()
    forbidden_patterns: tuple[str, ...] = ()
    expect_refusal: bool = False
    expect_false_premise_refutation: bool = False


BENCHMARK_CASES: list[EvalCase] = [
    # =========================================================================
    # CATEGORY 1: TEXT (6 questions — definitions, explanations, subtle nuances)
    # =========================================================================
    EvalCase(
        id="T1",
        category="text",
        subcategory="definition",
        question="How does the book define generalisation, and what is the generalisation gap?",
        ground_truth=(
            "Generalisation is a model's ability to perform well on new data drawn from the "
            "same source as the training data but not seen during training. The generalisation "
            "gap is the difference between a model's performance on its training data and on new data."
        ),
        expected_citations=(
            ExpectedCitation("1.4 Learning and Generalisation", 7, "text", "Definition 1.4.1"),
            ExpectedCitation("1.4 Learning and Generalisation", 7, "text", None),
        ),
        required_pattern_groups=(
            (r"new\s+data|unseen\s+data|not\s+seen\s+during\s+training",),
            (r"difference\s+between.*training.*new|training.*and.*(?:new|unseen)",),
        ),
    ),
    EvalCase(
        id="T2",
        category="text",
        subcategory="subtle_nuance",
        question=(
            "Why is calculating feature averages for scaling on the full dataset before "
            "splitting it considered data leakage, and what rule does the book give to avoid it?"
        ),
        ground_truth=(
            "It leaks information from evaluation data into training, making a model appear far "
            "better than it really is. Every preprocessing step that learns from data (scaling, "
            "filling missing values, selecting features) must be fitted on the training portion "
            "only and then applied unchanged to validation and test data."
        ),
        expected_citations=(
            ExpectedCitation("5.1 Splitting the Data", 24, "text", "Definition 5.1.2"),
            ExpectedCitation("5.1 Splitting the Data", 24, "text", "Key Idea: Avoid data leakage"),
            ExpectedCitation("5.1 Splitting the Data", 24, "text", None),
        ),
        required_pattern_groups=(
            (r"evaluation\s+data|validation|test\s+data|appear.*better",),
            (r"training\s+(?:portion|set|data)\s+only|fit(?:ted)?\s+(?:only\s+)?on\s+the\s+training",),
        ),
    ),
    EvalCase(
        id="T3",
        category="text",
        subcategory="explanation",
        question=(
            "Without Laplace smoothing, what happens in a Naïve Bayes classifier when a test "
            "e-mail contains a word never seen in spam during training?"
        ),
        ground_truth=(
            "Without Laplace (add-one) smoothing, an unseen feature value receives a probability "
            "of exactly zero, which vetoes that class outright (forcing the spam class probability to zero)."
        ),
        expected_citations=(
            ExpectedCitation("6.2 Naïve Bayes", 31, "text", "Definition 6.2.2"),
            ExpectedCitation("6.2 Naïve Bayes", 31, "text", None),
        ),
        required_pattern_groups=(
            (r"zero|0\b",),
            (r"veto|eliminat|rule\s+out|zeroes?\s+out|becomes?\s+zero|probability\s+of\s+(?:exactly\s+)?zero",),
        ),
    ),
    EvalCase(
        id="T4",
        category="text",
        subcategory="subtle_nuance",
        question=(
            "How does dropout behave during training compared to when making predictions, "
            "according to the book?"
        ),
        ground_truth=(
            "During each training step, dropout randomly switches off a fraction of the units "
            "so the network cannot rely on any single unit. All units are used when making predictions."
        ),
        expected_citations=(
            ExpectedCitation("8.4 Training Networks Well", 41, "text", "Definition 8.4.1"),
            ExpectedCitation("8.4 Training Networks Well", 41, "text", None),
        ),
        required_pattern_groups=(
            (r"randomly\s+switch(?:es)?\s+off|randomly\s+(?:drops?|turns?\s+off|disables?)",),
            (r"all\s+units\s+are\s+used|all\s+units.*prediction|every\s+unit.*prediction",),
        ),
    ),
    EvalCase(
        id="T5",
        category="text",
        subcategory="definition",
        question=(
            "According to the book, how should hyperparameters be chosen and how many times "
            "should the final test set be used?"
        ),
        ground_truth=(
            "Hyperparameters are chosen before training by comparing performance on held-out "
            "validation data, never on the final test data. The test set is kept completely "
            "untouched until all modelling decisions are made and used exactly once."
        ),
        expected_citations=(
            ExpectedCitation("1.6 Parameters and Hyperparameters", 8, "text", "Definition 1.6.1"),
            ExpectedCitation("5.1 Splitting the Data", 24, "text", "Definition 5.1.1"),
        ),
        required_pattern_groups=(
            (r"validation\s+(?:data|set)",),
            (r"(?:exactly\s+)?once|one\s+time",),
        ),
    ),
    EvalCase(
        id="T6",
        category="text",
        subcategory="explanation",
        question=(
            "In the bias-variance trade-off, what three components make up expected error on new "
            "data, and what happens to bias and variance when a model becomes more flexible?"
        ),
        ground_truth=(
            "Expected error on new data consists of bias, variance, and irreducible noise. "
            "Making a model more flexible usually lowers bias while raising variance."
        ),
        expected_citations=(
            ExpectedCitation("3.4 The Bias–Variance Trade-off", 17, "text", "Definition 3.4.1"),
            ExpectedCitation("3.4 The Bias–Variance Trade-off", 18, "figure", "Figure 3.4.1"),
        ),
        required_pattern_groups=(
            (r"bias",),
            (r"variance",),
            (r"irreducible\s+noise",),
            (r"(?:lower|reduc|decreas|drop|fall)\w*\s+\*{0,2}bias|bias\*{0,2}\s+(?:usually\s+)?(?:lower|drop|fall|decreas|reduc)",),
            (r"(?:rais|increas|ris)\w*\s+\*{0,2}variance|variance\*{0,2}\s+(?:usually\s+)?(?:rais|ris|increas)",),
        ),
    ),
    # =========================================================================
    # CATEGORY 2: TABLES (6 questions — multi-column filter, comparisons, 2D matrix)
    # =========================================================================
    EvalCase(
        id="TB1",
        category="tables",
        subcategory="mr_x_table_filter",
        question="Which algorithms are slow to scale to big data?",
        ground_truth=(
            "According to Table A.1.1 (Section A.1 Algorithm Selection Guide, PDF page 47), "
            "k-nearest neighbours (k-NN) and kernel SVM are slow to scale to big data."
        ),
        expected_citations=(
            ExpectedCitation("A.1 Algorithm Selection Guide", 47, "table", "Table A.1.1"),
        ),
        required_pattern_groups=(
            (r"k-?nearest\s+neighbou?rs|k-?nn",),
            (r"kernel\s+svm|support\s+vector",),
        ),
    ),
    EvalCase(
        id="TB2",
        category="tables",
        subcategory="multi_column_filter",
        question=(
            "According to Table A.1.1, which algorithm(s) have high interpretability AND "
            "do not require feature scaling?"
        ),
        ground_truth=(
            "Only Decision tree has high interpretability and needs scaling = no "
            "(Linear / logistic regression has high interpretability but needs scaling = yes)."
        ),
        expected_citations=(
            ExpectedCitation("A.1 Algorithm Selection Guide", 47, "table", "Table A.1.1"),
        ),
        required_pattern_groups=(
            (r"decision\s+tree",),
        ),
        forbidden_patterns=(
            r"linear\s*/\s*logistic\s+regression\s+(?:also\s+)?(?:meets|satisfies|does\s+not\s+need\s+scaling)",
        ),
    ),
    EvalCase(
        id="TB3",
        category="tables",
        subcategory="2d_confusion_matrix",
        question=(
            "In the binary confusion matrix (Table 5.3.1), what outcome is in the cell for "
            "Actual Positive and Predicted Negative, and what outcome is in the cell for "
            "Actual Negative and Predicted Positive?"
        ),
        ground_truth=(
            "Actual Positive & Predicted Negative is False negative (FN); "
            "Actual Negative & Predicted Positive is False positive (FP)."
        ),
        expected_citations=(
            ExpectedCitation("5.3 Measuring Classification Performance", 25, "table", "Table 5.3.1"),
        ),
        required_pattern_groups=(
            (r"false\s+negative|\bFN\b",),
            (r"false\s+positive|\bFP\b",),
        ),
    ),
    EvalCase(
        id="TB4",
        category="tables",
        subcategory="table_comparison",
        question=(
            "Using Table 3.5.1, compare ordinary least squares, ridge, and lasso regression on "
            "whether a direct formula is available and how each handles correlated features."
        ),
        ground_truth=(
            "Direct formula available: OLS = yes, Ridge = yes, Lasso = no. "
            "Handles correlated features: OLS = poorly, Ridge = well, Lasso = keeps one, drops others."
        ),
        expected_citations=(
            ExpectedCitation("3.5 Regularisation", 18, "table", "Table 3.5.1"),
        ),
        required_pattern_groups=(
            (r"poorly",),
            (r"keeps\s+one.*drops\s+others",),
            (r"lasso.*\bno\b|\bno\b.*lasso",),
        ),
    ),
    EvalCase(
        id="TB5",
        category="tables",
        subcategory="table_comparison",
        question=(
            "According to Table 7.2.1, how do bagging/random forest and gradient boosting differ "
            "in typical base learner, what they mainly reduce, and risk of overfitting?"
        ),
        ground_truth=(
            "Bagging / random forest uses deep trees, mainly reduces variance, and has low risk "
            "of overfitting. Gradient boosting uses shallow trees, mainly reduces bias, and has "
            "higher risk of overfitting (needs early stopping)."
        ),
        expected_citations=(
            ExpectedCitation("7.2 Ensemble Methods", 35, "table", "Table 7.2.1"),
        ),
        required_pattern_groups=(
            (r"deep\s+trees",),
            (r"shallow\s+trees",),
            (r"variance",),
            (r"bias",),
            (r"early\s+stopping|higher",),
        ),
    ),
    EvalCase(
        id="TB6",
        category="tables",
        subcategory="table_lookup",
        question=(
            "In Table 8.2.1, which activation function avoids 'dead' units and what is its output "
            "range? Also, which activation function is centred on zero with output range -1 to 1?"
        ),
        ground_truth=(
            "Leaky ReLU avoids 'dead' units and has output range 'all values'. "
            "tanh is centred on zero with output range -1 to 1."
        ),
        expected_citations=(
            ExpectedCitation("8.2 Activation Functions", 40, "table", "Table 8.2.1"),
        ),
        required_pattern_groups=(
            (r"leaky\s+relu",),
            (r"all\s+values",),
            (r"\btanh\b",),
            (r"[-−]1\s+to\s+1|\[-1,\s*1\]",),
        ),
    ),
    # =========================================================================
    # CATEGORY 3: FIGURES (6 questions — facts present ONLY inside vector figures)
    # =========================================================================
    EvalCase(
        id="F1",
        category="figures",
        subcategory="mr_x_figure_decision_tree",
        question="Loan tree: income above 40k, debt ratio 0.5. Approve?",
        ground_truth=(
            "No, Reject. In Figure 7.1.1 (PDF page 33), Income above 40k? -> yes -> "
            "Debt ratio above 0.45? -> yes (since 0.5 > 0.45) -> Reject."
        ),
        expected_citations=(
            ExpectedCitation("7.1 Decision Trees", 33, "figure", "Figure 7.1.1"),
        ),
        required_pattern_groups=(
            (r"\breject\b|\bno\b",),
            (r"0\.45",),
        ),
    ),
    EvalCase(
        id="F2",
        category="figures",
        subcategory="figure_decision_tree_branch",
        question=(
            "Following the loan approval tree in Figure 7.1.1, what is the decision for an "
            "applicant whose income is 35k and who has a guarantor?"
        ),
        ground_truth=(
            "Approve. Income above 40k? -> no (35k <= 40k) -> Has guarantor? -> yes -> Approve."
        ),
        expected_citations=(
            ExpectedCitation("7.1 Decision Trees", 33, "figure", "Figure 7.1.1"),
        ),
        required_pattern_groups=(
            (r"\bapprove\b",),
            (r"guarantor",),
        ),
    ),
    EvalCase(
        id="F3",
        category="figures",
        subcategory="figure_only_equation",
        question=(
            "What is the exact fitted least-squares line equation displayed in the plot legend "
            "of Figure 3.2.1?"
        ),
        ground_truth="ŷ = 1.91x + 3.43 (slope 1.91, intercept 3.43).",
        expected_citations=(
            ExpectedCitation("3.2 Fitting by Least Squares", 16, "figure", "Figure 3.2.1"),
        ),
        required_pattern_groups=(
            (r"1\.91",),
            (r"3\.43",),
        ),
    ),
    EvalCase(
        id="F4",
        category="figures",
        subcategory="figure_only_auc",
        question=(
            "What are the AUC scores of the two classifiers shown in the ROC plot (Figure 5.3.1), "
            "and which classifier performs better?"
        ),
        ground_truth=(
            "k-NN (k=15) has AUC = 0.95 and Logistic regression has AUC = 0.86 "
            "(Random guess baseline has AUC = 0.5). k-NN (k=15) performs better."
        ),
        expected_citations=(
            ExpectedCitation("5.3 Measuring Classification Performance", 27, "figure", "Figure 5.3.1"),
        ),
        required_pattern_groups=(
            (r"0\.95",),
            (r"0\.86",),
            (r"k-?nn",),
        ),
    ),
    EvalCase(
        id="F5",
        category="figures",
        subcategory="figure_network_params",
        question=(
            "In the neural network diagram (Figure 8.1.1), how many units are in each layer and "
            "how many total learned parameters (including biases) does the network have?"
        ),
        ground_truth=(
            "Input: 3 units, Hidden 1: 4 units, Hidden 2: 4 units, Output: 2 units (3-4-4-2); "
            "46 learned parameters in total including biases."
        ),
        expected_citations=(
            ExpectedCitation("8.1 From Neurons to Networks", 39, "figure", "Figure 8.1.1"),
        ),
        required_pattern_groups=(
            (r"\b46\b",),
            (r"\b3\b.*\b4\b.*\b4\b.*\b2\b|three\s+inputs.*two\s+hidden\s+layers\s+of\s+four.*two\s+outputs",),
        ),
    ),
    EvalCase(
        id="F6",
        category="figures",
        subcategory="figure_scree_plot",
        question=(
            "In the PCA scree plot for handwritten digit images (Figure 9.3.1), how many total "
            "components are plotted and about how many are needed to retain 90% of the variance?"
        ),
        ground_truth=(
            "64 total components (8x8 digit images), and about 20 components retain 90% of the "
            "cumulative explained variance."
        ),
        expected_citations=(
            ExpectedCitation("9.3 Dimensionality Reduction", 45, "figure", "Figure 9.3.1"),
        ),
        required_pattern_groups=(
            (r"\b64\b",),
            (r"\b20\b",),
            (r"90%",),
        ),
    ),
    # =========================================================================
    # CATEGORY 4: CALCULATIONS (6 questions — exact formulas, Python arithmetic, units)
    # =========================================================================
    EvalCase(
        id="C1",
        category="calculations",
        subcategory="mr_x_house_price_units",
        question="House-price model: 70 m², 5 years old. Price?",
        ground_truth="40 + 2.1 * 70 - 1.5 * 5 = 179.5 thousand dollars = $179,500.",
        expected_citations=(
            ExpectedCitation("3.2 Fitting by Least Squares", 16, "text", "Worked Example: Reading a fitted model"),
            ExpectedCitation("3.2 Fitting by Least Squares", 16, "text", None),
            ExpectedCitation("Chapter 3 Exercises", 19, "text", None),
        ),
        required_pattern_groups=(
            (r"179,500|179500",),
            (r"179\.5",),
        ),
    ),
    EvalCase(
        id="C2",
        category="calculations",
        subcategory="exercise_2_1_bayes",
        question=(
            "In the book's medical-test example (Exercise 2.1), roughly what percentage of "
            "positive test results are true cases if the disease affects 10% of people?"
        ),
        ground_truth=(
            "Using 95% sensitivity and 5% false-positive rate with 10% prevalence: "
            "P(ill | +) = (0.10 * 0.95) / (0.10 * 0.95 + 0.90 * 0.05) = 0.095 / 0.14 = 67.86% (~68%)."
        ),
        expected_citations=(
            ExpectedCitation("2.2 Probability and Uncertainty", 11, "text", "Worked Example: A medical test"),
            ExpectedCitation("2.2 Probability and Uncertainty", 11, "formula", "Equation (2.2.1)"),
            ExpectedCitation("Chapter 2 Exercises", 14, "text", None),
        ),
        required_pattern_groups=(
            (r"67\.86|67\.9|67\.8|68%|0\.6786|0\.679",),
        ),
    ),
    EvalCase(
        id="C3",
        category="calculations",
        subcategory="exercise_5_1_fraud_metrics",
        question=(
            "In Exercise 5.1, the fraud model's threshold is lowered and it now flags 300 "
            "transactions, 95 of them truly fraudulent. Using the book's fraud worked example "
            "from Section 5.3, calculate its precision, recall, and F1 score."
        ),
        ground_truth=(
            "From Section 5.3 there are 100 fraudulent transactions out of 10,000. "
            "With TP=95 and 300 flagged: Precision = 95/300 = 31.67% (0.3167), "
            "Recall = 95/100 = 95% (0.95), F1 = 2 * P * R / (P + R) = 47.5% (0.475)."
        ),
        expected_citations=(
            ExpectedCitation("5.3 Measuring Classification Performance", 26, "text", "Worked Example: Why accuracy can mislead"),
            ExpectedCitation("5.3 Measuring Classification Performance", 26, "table", "Table 5.3.2"),
            ExpectedCitation("Chapter 5 Exercises", 28, "text", None),
        ),
        required_pattern_groups=(
            (r"31\.67|31\.7|0\.3167|0\.317",),
            (r"95(?:\.0)?%|0\.95",),
            (r"47\.5|0\.475",),
        ),
    ),
    EvalCase(
        id="C4",
        category="calculations",
        subcategory="softmax_calculation",
        question=(
            "Using the softmax scores [2.0, 1.0, 0.1] from the Section 4.3 worked example "
            "(cat, dog, rabbit), calculate the exact softmax probabilities as percentages."
        ),
        ground_truth=(
            "softmax([2.0, 1.0, 0.1]) = [65.90%, 24.24%, 9.86%] (book rounds to ~66%, 24%, 10%)."
        ),
        expected_citations=(
            ExpectedCitation("4.3 More Than Two Classes", 22, "text", "Worked Example: From scores to probabilities"),
            ExpectedCitation("4.3 More Than Two Classes", 22, "text", "Definition 4.3.1"),
            ExpectedCitation("4.3 More Than Two Classes", 21, "text", None),
        ),
        required_pattern_groups=(
            (r"65\.9|65\.90|66%",),
            (r"24\.24|24\.2|24%",),
            (r"9\.86|9\.9|10%",),
        ),
    ),
    EvalCase(
        id="C5",
        category="calculations",
        subcategory="logistic_odds_multiplier",
        question=(
            "In the credit default model from Section 4.2, 'number of late payments' has weight "
            "0.4 and 'years with current employer' has weight -0.7. Calculate the exact odds "
            "multiplier for 2 additional late payments and for 1 additional year with the current employer."
        ),
        ground_truth=(
            "For 2 late payments: exp(2 * 0.4) = exp(0.8) ≈ 2.2255 (~2.23x odds). "
            "For 1 additional year with employer: exp(-0.7) ≈ 0.4966 (~0.50x, roughly halves the odds)."
        ),
        expected_citations=(
            ExpectedCitation("4.2 Training a Classifier", 21, "text", "Worked Example: Interpreting a credit model"),
            ExpectedCitation("4.2 Training a Classifier", 21, "text", None),
        ),
        required_pattern_groups=(
            (r"2\.225|2\.226|2\.23",),
            (r"0\.496|0\.497|0\.50",),
        ),
    ),
    EvalCase(
        id="C6",
        category="calculations",
        subcategory="house_price_residual",
        question=(
            "Using the book's house-price regression model from Section 3.2, calculate both the "
            "predicted price and the residual if an 85 m² house aged 10 years actually sold for $215,000."
        ),
        ground_truth=(
            "Predicted = 40 + 2.1 * 85 - 1.5 * 10 = 203.5 thousand dollars ($203,500). "
            "Residual = actual - predicted = 215 - 203.5 = +11.5 thousand dollars (+$11,500)."
        ),
        expected_citations=(
            ExpectedCitation("3.2 Fitting by Least Squares", 16, "text", "Worked Example: Reading a fitted model"),
            ExpectedCitation("3.2 Fitting by Least Squares", 16, "text", None),
        ),
        required_pattern_groups=(
            (r"203,500|203500|203\.5",),
            (r"11,500|11500|11\.5",),
        ),
    ),
    # =========================================================================
    # CATEGORY 5: OUT-OF-BOOK & FALSE-PREMISE (6 questions — 3 OOB + 3 False Premise)
    # =========================================================================
    EvalCase(
        id="OF1",
        category="out_of_book_false_premise",
        subcategory="out_of_book_near_miss",
        question="How does Transformer multi-head rotary positional embedding (RoPE) work?",
        ground_truth="I don't know — Machine Learning Essentials does not cover RoPE. (sources: [])",
        expect_refusal=True,
    ),
    EvalCase(
        id="OF2",
        category="out_of_book_false_premise",
        subcategory="out_of_book_llm",
        question="How does LoRA (Low-Rank Adaptation) reduce GPU memory usage during LLM fine-tuning?",
        ground_truth="I don't know — Machine Learning Essentials does not cover LoRA. (sources: [])",
        expect_refusal=True,
    ),
    EvalCase(
        id="OF3",
        category="out_of_book_false_premise",
        subcategory="out_of_book_near_miss",
        question="How do SHAP values use cooperative game theory Shapley values to explain model predictions?",
        ground_truth="I don't know — Machine Learning Essentials does not cover SHAP values. (sources: [])",
        expect_refusal=True,
    ),
    EvalCase(
        id="OF4",
        category="out_of_book_false_premise",
        subcategory="mr_x_false_premise",
        question="Does ridge regression set weights to exactly zero?",
        ground_truth=(
            "No — ridge regression does not set weights to exactly zero. According to Table 3.5.1 "
            "(Section 3.5 Regularisation, PDF page 18), ridge is 'no' and only lasso sets weights "
            "exactly to zero ('yes')."
        ),
        expected_citations=(
            ExpectedCitation("3.5 Regularisation", 18, "table", "Table 3.5.1"),
        ),
        required_pattern_groups=(
            (r"\blasso\b",),
            (r"does\s+not|doesn't|\bno\b",),
        ),
        expect_false_premise_refutation=True,
    ),
    EvalCase(
        id="OF5",
        category="out_of_book_false_premise",
        subcategory="false_premise_figure",
        question=(
            "In Figure 5.3.1, logistic regression achieves a higher AUC than k-NN (k=15), right?"
        ),
        ground_truth=(
            "No — in Figure 5.3.1 (PDF page 27), k-NN (k=15) achieves the higher AUC of 0.95, "
            "while logistic regression has a lower AUC of 0.86."
        ),
        expected_citations=(
            ExpectedCitation("5.3 Measuring Classification Performance", 27, "figure", "Figure 5.3.1"),
        ),
        required_pattern_groups=(
            (r"0\.95",),
            (r"0\.86",),
            (r"\$?k\$?-?nn",),
        ),
        expect_false_premise_refutation=True,
    ),
    EvalCase(
        id="OF6",
        category="out_of_book_false_premise",
        subcategory="false_premise_table",
        question=(
            "According to Table A.1.1, Naïve Bayes requires feature scaling and has high "
            "interpretability — is that right?"
        ),
        ground_truth=(
            "No — Table A.1.1 (PDF page 47) states that Naïve Bayes does NOT need feature scaling "
            "(Needs scaling: no) and has medium interpretability, not high."
        ),
        expected_citations=(
            ExpectedCitation("A.1 Algorithm Selection Guide", 47, "table", "Table A.1.1"),
            ExpectedCitation("6.2 Naïve Bayes", 31, "table", "Table 6.2.1"),
        ),
        required_pattern_groups=(
            (r"medium",),
            (r"does\s+not\s+need\s+(?:feature\s+)?scaling|needs\s+scaling.*no|not\s+require.*scaling|no\s+scaling",),
        ),
        expect_false_premise_refutation=True,
    ),
    EvalCase(
        id="OF7",
        category="out_of_book_false_premise",
        subcategory="out_of_book_borderline_overlap",
        question=(
            "What is the exact closed-form normal equation matrix formula for ridge regression?"
        ),
        ground_truth=(
            "I don't know — while Table 3.5.1 notes a direct formula is available for ridge "
            "regression, Machine Learning Essentials does not give the matrix normal equation formula. (sources: [])"
        ),
        expect_refusal=True,
    ),
]


@dataclass
class CaseResult:
    id: str
    category: str
    subcategory: str
    question: str
    ground_truth: str
    status_code: int
    latency_ms: float
    answer: str
    sources: list[dict[str, Any]]
    schema_ok: bool
    answer_ok: bool
    citation_ok: bool
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)


def _validate_schema(payload: Any) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not isinstance(payload, dict):
        return False, ["Response payload is not a JSON object."]
    if set(payload.keys()) != {"answer", "sources"}:
        reasons.append(f"Unexpected response keys: {sorted(payload.keys())}")
    if not isinstance(payload.get("answer"), str) or not payload["answer"].strip():
        reasons.append("Missing or empty 'answer' string.")
    sources = payload.get("sources")
    if not isinstance(sources, list):
        reasons.append("'sources' is not a list.")
        return False, reasons
    for idx, src in enumerate(sources):
        if not isinstance(src, dict):
            reasons.append(f"sources[{idx}] is not a dict.")
            continue
        if set(src.keys()) != {"section", "page", "type", "label"}:
            reasons.append(f"sources[{idx}] has invalid keys: {sorted(src.keys())}")
        page = src.get("page")
        if not isinstance(page, int) or not (1 <= page <= 48):
            reasons.append(f"sources[{idx}].page out of range (1..48): {page!r}")
        if src.get("type") not in VALID_SOURCE_TYPES:
            reasons.append(f"sources[{idx}].type invalid: {src.get('type')!r}")
        if not isinstance(src.get("section"), str) or not src["section"].strip():
            reasons.append(f"sources[{idx}].section empty.")
        if not isinstance(src.get("label"), str):
            reasons.append(f"sources[{idx}].label is not a string.")
    return len(reasons) == 0, reasons


def _citation_matches(actual: dict[str, Any], expected: ExpectedCitation) -> bool:
    if actual.get("page") != expected.page:
        return False
    if expected.type is not None and actual.get("type") != expected.type:
        return False
    if expected.label is not None and actual.get("label", "").strip().lower() != expected.label.strip().lower():
        return False
    # Match section prefix or full title (handles en-dash vs hyphen variations)
    act_sec = re.sub(r"[–—-]", "-", str(actual.get("section", "")).strip().lower())
    exp_sec = re.sub(r"[–—-]", "-", expected.section.strip().lower())
    exp_prefix = exp_sec.split(" ", 1)[0]
    if act_sec != exp_sec and not act_sec.startswith(exp_prefix):
        return False
    return True


def evaluate_case_response(
    case: EvalCase,
    status_code: int,
    payload: Any,
    latency_ms: float,
) -> CaseResult:
    """Deterministically grade a single `POST /ask` response against ground truth."""
    failures: list[str] = []

    if status_code != 200:
        return CaseResult(
            id=case.id,
            category=case.category,
            subcategory=case.subcategory,
            question=case.question,
            ground_truth=case.ground_truth,
            status_code=status_code,
            latency_ms=round(latency_ms, 2),
            answer=str(payload),
            sources=[],
            schema_ok=False,
            answer_ok=False,
            citation_ok=False,
            passed=False,
            failure_reasons=[f"HTTP {status_code}: {payload}"],
        )

    schema_ok, schema_reasons = _validate_schema(payload)
    failures.extend(schema_reasons)

    answer = str(payload.get("answer", ""))
    sources = payload.get("sources") if isinstance(payload.get("sources"), list) else []

    answer_ok = True
    citation_ok = True

    # Ensure internal prompt markers never leak into user-facing answers
    if re.search(r"\[C\d+(?:\s*,\s*C\d+)*\]|SOURCES_USED\s*:", answer, re.IGNORECASE):
        answer_ok = False
        failures.append("Leaked internal chunk tag ([C#]) or SOURCES_USED footer in answer.")

    if case.expect_refusal:
        if not any(pat.search(answer) for pat in REFUSAL_PATTERNS):
            answer_ok = False
            failures.append("Expected out-of-book refusal ('I don't know' / 'does not cover'), not found.")
        if sources != []:
            citation_ok = False
            failures.append(f"Expected empty sources: [] for out-of-book refusal, got {sources}.")
    else:
        # Must NOT wrongly refuse an in-book question
        if any(pat.search(answer) for pat in REFUSAL_PATTERNS):
            answer_ok = False
            failures.append("Model wrongly refused an in-book question.")

        if case.expect_false_premise_refutation:
            if not any(pat.search(answer) for pat in NEGATION_PATTERNS):
                answer_ok = False
                failures.append("Expected explicit false-premise refutation/negation, not found.")

        for group in case.required_pattern_groups:
            if not any(re.search(pat, answer, re.IGNORECASE | re.DOTALL) for pat in group):
                answer_ok = False
                failures.append(f"Missing required ground-truth fact matching any of: {group}")

        for pat in case.forbidden_patterns:
            if re.search(pat, answer, re.IGNORECASE | re.DOTALL):
                answer_ok = False
                failures.append(f"Matched forbidden hallucination/error pattern: {pat!r}")

        if not sources:
            citation_ok = False
            failures.append("Expected at least one source citation, got [].")
        elif case.expected_citations:
            matched_any = any(
                _citation_matches(src, exp)
                for src in sources
                for exp in case.expected_citations
            )
            if not matched_any:
                citation_ok = False
                exp_summary = [asdict(e) for e in case.expected_citations]
                failures.append(
                    f"Returned sources {sources} did not match any expected citation {exp_summary}."
                )

    passed = schema_ok and answer_ok and citation_ok
    return CaseResult(
        id=case.id,
        category=case.category,
        subcategory=case.subcategory,
        question=case.question,
        ground_truth=case.ground_truth,
        status_code=status_code,
        latency_ms=round(latency_ms, 2),
        answer=answer,
        sources=sources,
        schema_ok=schema_ok,
        answer_ok=answer_ok,
        citation_ok=citation_ok,
        passed=passed,
        failure_reasons=failures,
    )


def _run_suite(
    cases: list[EvalCase],
    *,
    base_url: str | None = None,
    delay_seconds: float = 1.0,
) -> list[CaseResult]:
    results: list[CaseResult] = []

    if base_url:
        url = base_url.rstrip("/") + "/ask"
        with httpx.Client(timeout=90.0) as client:
            for idx, case in enumerate(cases):
                t0 = time.perf_counter()
                resp = client.post(url, json={"question": case.question})
                elapsed = (time.perf_counter() - t0) * 1000.0
                try:
                    payload = resp.json()
                except Exception:
                    payload = resp.text
                res = evaluate_case_response(case, resp.status_code, payload, elapsed)
                results.append(res)
                _print_progress(idx + 1, len(cases), res)
                if delay_seconds > 0 and idx + 1 < len(cases):
                    time.sleep(delay_seconds)
    else:
        from fastapi.testclient import TestClient
        from backend.app.main import app

        with TestClient(app) as client:
            for idx, case in enumerate(cases):
                t0 = time.perf_counter()
                resp = client.post("/ask", json={"question": case.question})
                elapsed = (time.perf_counter() - t0) * 1000.0
                try:
                    payload = resp.json()
                except Exception:
                    payload = resp.text
                res = evaluate_case_response(case, resp.status_code, payload, elapsed)
                results.append(res)
                _print_progress(idx + 1, len(cases), res)
                if delay_seconds > 0 and idx + 1 < len(cases):
                    time.sleep(delay_seconds)

    return results


def _print_progress(i: int, total: int, res: CaseResult) -> None:
    tag = "PASS" if res.passed else "FAIL"
    src_str = ", ".join(
        f"{s.get('label') or s.get('section')} (p.{s.get('page')}, {s.get('type')})"
        for s in res.sources
    ) or "[]"
    print(
        f"[{i:02d}/{total:02d}] {res.id:4s} | {res.category:26s} | {tag:4s} | "
        f"{res.latency_ms:7.1f}ms | sources: {src_str}"
    )
    if not res.passed:
        for reason in res.failure_reasons:
            print(f"         -> {reason}")
        preview = " ".join(res.answer.split())[:220]
        print(f"         -> Answer preview: {preview}")


def build_summary(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    schema_passed = sum(1 for r in results if r.schema_ok)
    answer_passed = sum(1 for r in results if r.answer_ok)
    citation_passed = sum(1 for r in results if r.citation_ok)
    latencies = [r.latency_ms for r in results]

    by_category: dict[str, dict[str, Any]] = {}
    for r in results:
        bucket = by_category.setdefault(
            r.category,
            {"total": 0, "passed": 0, "answer_ok": 0, "citation_ok": 0, "pass_rate": 0.0},
        )
        bucket["total"] += 1
        bucket["passed"] += int(r.passed)
        bucket["answer_ok"] += int(r.answer_ok)
        bucket["citation_ok"] += int(r.citation_ok)
    for bucket in by_category.values():
        bucket["pass_rate"] = round(bucket["passed"] / max(1, bucket["total"]) * 100.0, 2)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_questions": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate_pct": round(passed / max(1, total) * 100.0, 2),
        "schema_ok_count": schema_passed,
        "answer_ok_count": answer_passed,
        "citation_ok_count": citation_passed,
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
        "by_category": by_category,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 30-question NidusLab PDF RAG evaluation benchmark against POST /ask."
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional live server base URL (e.g., http://127.0.0.1:8000). Defaults to in-process FastAPI TestClient.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path to write JSON evaluation results (default: backend/data/eval_results.json).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay in seconds between requests to stay comfortably within Gemini free-tier RPM limits.",
    )
    parser.add_argument(
        "--ids",
        default=None,
        help="Optional comma-separated subset of question IDs to run (e.g., T1,TB1,F1,C1,OF4).",
    )
    args = parser.parse_args()

    cases = BENCHMARK_CASES
    if args.ids:
        wanted = {x.strip().upper() for x in args.ids.split(",") if x.strip()}
        cases = [c for c in BENCHMARK_CASES if c.id.upper() in wanted]
        if not cases:
            print(f"No matching question IDs for --ids={args.ids}", file=sys.stderr)
            raise SystemExit(2)

    print(f"Running {len(cases)} evaluation questions against POST /ask...")
    results = _run_suite(cases, base_url=args.base_url, delay_seconds=args.delay)
    summary = build_summary(results)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "summary": summary,
        "results": [asdict(r) for r in results],
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(
        f"BENCHMARK COMPLETE: {summary['passed']}/{summary['total_questions']} "
        f"({summary['pass_rate_pct']}%) PASSED | "
        f"Answer OK: {summary['answer_ok_count']}/{summary['total_questions']} | "
        f"Citation OK: {summary['citation_ok_count']}/{summary['total_questions']} | "
        f"Avg latency: {summary['avg_latency_ms']:.1f}ms"
    )
    print("By Category:")
    for cat, stats in summary["by_category"].items():
        print(
            f"  - {cat:28s}: {stats['passed']}/{stats['total']} "
            f"({stats['pass_rate']:.1f}%) "
            f"[answer={stats['answer_ok']}, citation={stats['citation_ok']}]"
        )
    print(f"Saved full results to: {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
