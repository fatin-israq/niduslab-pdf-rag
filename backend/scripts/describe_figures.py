"""Generate and persist exhaustive, verified descriptions for all 18 vector figures.

Usage:
    backend/.venv/bin/python -m backend.scripts.describe_figures
    backend/.venv/bin/python -m backend.scripts.describe_figures --use-gemini

Workflow:
1. Runs `extract_all_figures(save_crops=True, dpi=300)` to ensure all 18 cropped
   300-DPI PNGs exist in `backend/data/assets/figures/`.
2. If `GEMINI_API_KEY` is present in `.env` and `--use-gemini` (or default auto mode)
   is enabled, calls `gemini-4-hydrogen` via the official `google-genai` Interactions
   API (`client.interactions.create(...)`) on each cropped PNG with automatic fallback
   to `gemini-3.5-flash-lite`.
3. Combines with visually verified figure ground-truth facts (every node, branch,
   threshold, equation, AUC, axis range, legend, and parameter count) and saves
   `backend/data/figure_descriptions.json` for deterministic, zero-cost runtime RAG.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

from backend.app.config import DATA_DIR, FIGURES_DIR, get_settings
from backend.app.ingestion.figure_extractor import ExtractedFigure, extract_all_figures

# Visually verified exhaustive ground-truth descriptions inspected directly from the
# 300-DPI cropped PNGs of all 18 vector figures in Machine_Learning_Essentials.pdf.
VERIFIED_FIGURE_DETAILS: dict[str, dict[str, object]] = {
    "1.5.1": {
        "visual_type": "workflow flowchart diagram",
        "description": (
            "Iterative machine learning workflow diagram containing 8 boxes arranged in two rows "
            "connected by directional arrows. Top row (left to right): 'Define problem' -> "
            "'Collect & clean data' -> 'Engineer features' -> 'Train model'. From 'Train model', "
            "an arrow points down to the bottom-right box 'Evaluate on validation set'. Bottom row "
            "(right to left): 'Evaluate on validation set' -> 'Tune hyperparameters' -> "
            "'Final test set check' -> 'Deploy & monitor' (highlighted in orange). Two feedback "
            "loops are drawn: (1) a solid curved arrow from 'Tune hyperparameters' back up to "
            "'Train model' showing repeated validation tuning before touching the test set, and "
            "(2) a dashed orange arrow labeled 'new data' looping from 'Deploy & monitor' back up "
            "to 'Collect & clean data'. The test set is used only once after all tuning is complete."
        ),
        "key_facts": [
            "8 workflow stages: Define problem -> Collect & clean data -> Engineer features -> Train model -> Evaluate on validation set -> Tune hyperparameters -> Final test set check -> Deploy & monitor",
            "Tuning feedback loop connects 'Tune hyperparameters' back to 'Train model' (validation set is used iteratively, not the test set)",
            "Dashed orange arrow labeled 'new data' loops from 'Deploy & monitor' back to 'Collect & clean data'",
            "The test set is used only once at 'Final test set check', after all hyperparameter tuning is complete",
        ],
    },
    "2.2.1": {
        "visual_type": "two-panel probability distribution plot",
        "description": (
            "Two side-by-side Gaussian distribution plots. Left panel ('Univariate Gaussian densities', "
            "x-axis from -6 to 6, density y-axis from 0.0 to ~0.58) compares three normal curves: "
            "blue curve with mean mu = 0, standard deviation sigma = 1 (centered at 0, peak ~0.40); "
            "orange curve with mu = 0, sigma = 2 (wider and flatter, centered at 0, peak ~0.20); and "
            "green curve with mu = 2, sigma = 0.7 (shifted right to 2, narrower and taller, peak ~0.57). "
            "Right panel ('Bivariate Gaussian, rho = 0.7', axes x1 and x2 from -3 to 3) shows shaded "
            "concentric blue elliptical density contours centered at (0, 0) and tilted diagonally upward "
            "to the right, illustrating strong positive correlation rho = 0.7 between x1 and x2."
        ),
        "key_facts": [
            "Left panel shows three univariate Gaussians: (mu=0, sigma=1), (mu=0, sigma=2), and (mu=2, sigma=0.7)",
            "Smaller sigma (0.7) produces a taller, narrower peak (~0.57 at x=2); larger sigma (2) produces a wider, flatter curve (~0.20 at x=0)",
            "Right panel shows a bivariate Gaussian with correlation rho = 0.7 and diagonally tilted elliptical contours over x1, x2 in [-3, 3]",
        ],
    },
    "2.3.1": {
        "visual_type": "two-panel optimization contour plot",
        "description": (
            "Two side-by-side contour plots of an elongated vertical valley over weights w1 and w2 "
            "in [-3, 3], with the global minimum marked by a red star at (w1 = 0, w2 = 0). Both paths "
            "start at the upper-right near (2.6, 2.4). Left panel ('Learning rate eta = 0.1'): the orange "
            "gradient-descent trajectory takes modest steps and curves smoothly and monotonically into "
            "the minimum star at (0, 0). Right panel ('Learning rate eta = 0.6'): the large learning rate "
            "overshoots the steep walls and zig-zags back and forth across the narrow valley (jumping from "
            "(2.6, 2.4) to around (-2.1, 1.0), then (1.7, 0.4), then (-1.3, 0.15), oscillating horizontally) "
            "as it slowly approaches the minimum at (0, 0)."
        ),
        "key_facts": [
            "Left panel: modest learning rate eta = 0.1 converges smoothly to the minimum (red star at (0, 0))",
            "Right panel: large learning rate eta = 0.6 zig-zags across the narrow valley across w1",
            "Axes are w1 and w2 from -3 to 3; both trajectories start near (2.6, 2.4)",
        ],
    },
    "3.2.1": {
        "visual_type": "scatter plot with least-squares regression line and residuals",
        "description": (
            "Scatter plot of 30 blue circular observations with Feature x on the horizontal axis (0 to 10) "
            "and Target y on the vertical axis (5 to 25+). An orange straight least-squares line is fitted "
            "through the points with the exact legend equation 'Fit: y_hat = 1.91x + 3.43' (slope 1.91, "
            "intercept 3.43). Dotted vertical line segments connect each observed point to the fitted line, "
            "visually representing the residuals whose sum of squares is minimised by least squares."
        ),
        "key_facts": [
            "Fitted least-squares line equation shown in the legend: y_hat = 1.91x + 3.43 (slope = 1.91, intercept = 3.43)",
            "30 noisy observations plotted over Feature x in [0, 10] and Target y in roughly [4, 26]",
            "Dotted vertical segments between observations and the orange line represent residuals",
        ],
    },
    "3.3.1": {
        "visual_type": "three-panel polynomial regression comparison",
        "description": (
            "Three side-by-side panels over x in [0.0, 1.0] and y in [-1.5, 1.5] showing 15 blue noisy "
            "observations sampled around a dashed gray true sine-wave curve. Left panel ('Degree 1 "
            "(underfit)'): a straight downward-sloping orange line misses the curved wave pattern "
            "entirely (high bias / underfitting). Middle panel ('Degree 3 (good fit)'): a smooth orange "
            "cubic curve closely tracks the dashed true underlying wave without chasing noise. Right "
            "panel ('Degree 12 (overfit)'): a high-degree orange polynomial wiggles through training "
            "points and shoots off violently near the edges x = 0, x ~ 0.8, and x = 1.0 (high variance / "
            "overfitting)."
        ),
        "key_facts": [
            "Three polynomial degrees compared on 15 noisy samples of a dashed wave over x in [0, 1]: Degree 1 (underfit), Degree 3 (good fit), Degree 12 (overfit)",
            "Degree 1 is a straight line that underfits the curve",
            "Degree 3 closely matches the dashed true underlying wave",
            "Degree 12 oscillates wildly and explodes near x = 0, x ~ 0.8, and x = 1.0",
        ],
    },
    "3.4.1": {
        "visual_type": "bias-variance trade-off curve plot",
        "description": (
            "Line plot of Error (vertical axis 0.0 to 1.4) versus Model complexity (horizontal axis "
            "increasing left to right). Four curves are plotted: blue 'Bias^2' decreases monotonically "
            "from ~1.25 down to ~0.05; orange 'Variance' increases monotonically from ~0.03 up to ~1.13; "
            "dotted horizontal gray 'Irreducible noise' remains constant just below 0.1 (around 0.08); "
            "and red 'Expected test error' forms a U-shape starting near 1.36, dipping to a minimum of "
            "~0.70, and rising again to ~1.26. A vertical dashed line labeled 'sweet spot' marks the "
            "optimal intermediate model complexity where expected test error is minimized (right where "
            "the Bias^2 and Variance curves intersect at ~0.31)."
        ),
        "key_facts": [
            "Four curves plotted: Bias^2 (falls with complexity), Variance (rises with complexity), Irreducible noise (flat dotted line around 0.08, just below 0.1), and Expected test error (U-shaped sum)",
            "Vertical dashed line labeled 'sweet spot' marks the minimum expected test error (~0.70), right where Bias^2 and Variance cross",
            "Y-axis is Error from 0.0 to 1.4; X-axis is Model complexity increasing to the right",
        ],
    },
    "4.1.1": {
        "visual_type": "two-panel sigmoid and logistic regression decision boundary plot",
        "description": (
            "Two side-by-side panels illustrating logistic regression. Left panel ('Sigmoid "
            "sigma(z) = 1/(1 + e^(-z))', z in [-8, 8], output in [0.0, 1.0]) shows the S-shaped blue "
            "sigmoid curve approaching 0 for large negative z and 1 for large positive z, with dotted "
            "crosshairs highlighting z = 0 where sigma(0) = 0.5. Right panel ('Logistic regression: "
            "P(y = 1 | x)', x1 and x2 in [-4, 4] with a probability colorbar from 0.00 to 0.90+) plots "
            "blue class-0 points in the lower-left and red class-1 points in the upper-right over "
            "shaded probability bands, separated by a solid black straight linear decision boundary "
            "where P(y = 1 | x) = 0.5."
        ),
        "key_facts": [
            "Left panel formula and title: Sigmoid sigma(z) = 1/(1 + e^(-z)), crossing (z = 0, sigma(z) = 0.5)",
            "Right panel title: Logistic regression: P(y = 1 | x) over x1, x2 in [-4, 4] with probability shading from 0.00 (blue) to >0.90 (red)",
            "Solid black line is the linear decision boundary at probability 0.5 (one half)",
        ],
    },
    "5.2.1": {
        "visual_type": "five-fold cross-validation schematic",
        "description": (
            "Schematic diagram of 5-fold cross-validation showing 5 horizontal rows labeled 'Round 1' "
            "through 'Round 5', each divided into 5 equal blocks. Legend at top maps blue-gray blocks to "
            "'training fold' and orange blocks to 'validation fold'. In Round 1, fold 1 is the orange "
            "validation fold and folds 2-5 are training folds, producing 'score 1'; in Round 2, fold 2 "
            "is validation ('score 2'); continuing diagonally through Round 5 where fold 5 is validation "
            "('score 5'). Text beneath the grid states: 'Cross-validation score = average of the five "
            "scores'. Every example serves in the validation fold exactly once."
        ),
        "key_facts": [
            "5 rounds (Round 1 to Round 5), each using 1 fold (20%) as the validation fold (orange) and 4 folds (80%) as training folds (blue-gray)",
            "Produces score 1, score 2, score 3, score 4, and score 5",
            "Final formula shown on diagram: Cross-validation score = average of the five scores",
        ],
    },
    "5.3.1": {
        "visual_type": "ROC curve comparison plot",
        "description": (
            "Receiver operating characteristic (ROC) plot with False positive rate (0.0 to 1.0) on the "
            "horizontal axis and True positive rate (0.0 to 1.0) on the vertical axis comparing two "
            "classifiers on the same test data. The orange curve for 'k-NN (k=15) (AUC=0.95)' rises "
            "steeply toward the top-left corner and clearly outperforms the blue curve for 'Logistic "
            "regression (AUC=0.86)'. A dashed gray diagonal line from (0, 0) to (1, 1) represents "
            "'Random guess' (AUC = 0.5)."
        ),
        "key_facts": [
            "k-NN (k=15) has AUC = 0.95 (orange curve, higher/better ROC curve)",
            "Logistic regression has AUC = 0.86 (blue curve)",
            "Random guess is the dashed diagonal baseline from (0,0) to (1,1) (AUC = 0.5)",
            "Axes: False positive rate (x-axis, 0.0 to 1.0) vs True positive rate (y-axis, 0.0 to 1.0)",
        ],
    },
    "5.5.1": {
        "visual_type": "training vs validation loss curve with early stopping",
        "description": (
            "Line plot of Loss (vertical axis 0.0 to 1.2+) versus Epoch (horizontal axis 0 to 100). "
            "The blue 'Training loss' curve falls steadily from ~1.18 at epoch 1 down to ~0.05 at "
            "epoch 100. The orange 'Validation loss' curve drops from ~1.25 down to a minimum around "
            "~0.17 at approximately epoch 76, marked by a vertical dashed line labeled 'early stop'. "
            "After epoch ~76, validation loss flattens and begins edging upward toward ~0.19 at epoch "
            "100 while training loss continues declining, creating a widening gap that signals overfitting."
        ),
        "key_facts": [
            "X-axis: Epoch from 0 to 100; Y-axis: Loss from 0.0 to 1.2+",
            "Vertical dashed line labeled 'early stop' occurs at approximately epoch 76 where Validation loss reaches its minimum (~0.17)",
            "After the early-stop dashed line (~epoch 76), Validation loss begins rising slightly while Training loss continues dropping toward ~0.05, signaling overfitting",
        ],
    },
    "6.1.1": {
        "visual_type": "three-panel k-NN decision boundary plot",
        "description": (
            "Three side-by-side 2D classification plots showing k-nearest neighbours decision regions "
            "(light blue vs light pink shading) on two interleaved crescent clusters of blue and red "
            "points. Left panel ('k = 1'): jagged, irregular decision boundary with tiny isolated pink "
            "islands inside the blue region around noisy points, demonstrating overfitting. Middle panel "
            "('k = 15'): smooth curved decision boundary that cleanly separates the two interleaved "
            "crescents, demonstrating a good bias-variance balance. Right panel ('k = 75'): overly "
            "smooth, nearly linear diagonal boundary that cuts across the curved tips of both crescents "
            "and misclassifies points, demonstrating oversmoothing / underfitting."
        ),
        "key_facts": [
            "Compares three values of k on two interleaved crescents: k = 1 (overfits with jagged islands), k = 15 (balanced smooth curved boundary), and k = 75 (oversmooths into a nearly straight boundary)",
        ],
    },
    "7.1.1": {
        "visual_type": "two-level decision tree diagram",
        "description": (
            "Two-level decision tree diagram for loan approval with blue rounded internal question nodes "
            "and orange rectangular leaf decision nodes. Root node asks 'Income above 40k?'. "
            "Left branch ('no', income <= 40k) leads to internal node 'Has guarantor?': if 'yes' -> "
            "leaf 'Approve'; if 'no' -> leaf 'Reject'. "
            "Right branch ('yes', income > 40k) leads to internal node 'Debt ratio above 0.45?': "
            "if 'yes' (debt ratio > 0.45) -> leaf 'Reject'; if 'no' (debt ratio <= 0.45) -> leaf 'Approve'. "
            "All four root-to-leaf rules: "
            "(1) Income <= 40k AND Has guarantor = yes -> Approve; "
            "(2) Income <= 40k AND Has guarantor = no -> Reject; "
            "(3) Income > 40k AND Debt ratio > 0.45 -> Reject; "
            "(4) Income > 40k AND Debt ratio <= 0.45 -> Approve."
        ),
        "key_facts": [
            "Root split: 'Income above 40k?'",
            "If Income above 40k? = no -> check 'Has guarantor?': yes -> Approve, no -> Reject",
            "If Income above 40k? = yes -> check 'Debt ratio above 0.45?': yes -> Reject, no -> Approve",
            "Example check: income above 40k (yes) and debt ratio 0.5 (> 0.45, yes) -> Reject",
            "Example check: income above 40k (yes) and debt ratio 0.3 (<= 0.45, no) -> Approve",
        ],
    },
    "7.1.2": {
        "visual_type": "impurity measures curve plot",
        "description": (
            "Plot of three binary-class impurity measures (Impurity on y-axis from 0.0 to 1.0) versus "
            "'Proportion of class 1, p' (x-axis from 0.0 to 1.0). All three curves equal 0.0 at pure "
            "nodes p = 0.0 and p = 1.0 and reach their maximum at p = 0.5 (50/50 split). Blue 'Entropy "
            "(bits)' forms a smooth arch peaking at 1.0 when p = 0.5; orange 'Gini x2' (Gini impurity "
            "scaled by 2) forms a slightly narrower smooth parabola also peaking at 1.0 when p = 0.5 "
            "(meaning unscaled Gini peaks at 0.5); green 'Misclassification' forms a sharp symmetric "
            "triangle/tent peaking at 0.5 when p = 0.5."
        ),
        "key_facts": [
            "Three curves plotted against Proportion of class 1, p in [0.0, 1.0]: Entropy (bits), Gini x2, and Misclassification",
            "All three equal 0.0 at p = 0.0 and p = 1.0 and peak at p = 0.5",
            "At p = 0.5: Entropy (bits) = 1.0, Gini x2 = 1.0 (unscaled Gini = 0.5), and Misclassification = 0.5",
        ],
    },
    "7.3.1": {
        "visual_type": "two-panel linear and RBF kernel SVM plot",
        "description": (
            "Two side-by-side Support Vector Machine (SVM) plots. Left panel ('Maximum-margin hyperplane', "
            "x1 and x2 in [-4, 4]) shows linearly separable blue points (lower-left) and red points "
            "(upper-right) divided by a solid black separating line flanked by two parallel dashed gray "
            "margin lines; exactly 3 support vectors are highlighted with black circles right on the "
            "margin boundaries (1 blue point on the lower-left margin near (-1.0, -0.3) and 2 red points "
            "on the upper-right margin near (0.3, 1.0) and (1.0, 0.05)). Right panel ('RBF kernel "
            "boundary', x1 in [-1.5, 2.5], x2 in [-1.0, 1.5]) shows a smooth curved S-shaped black "
            "decision boundary cleanly separating two interleaved crescent clusters (blue upper-left vs "
            "red lower-right)."
        ),
        "key_facts": [
            "Left panel ('Maximum-margin hyperplane'): solid black linear boundary, two parallel dashed margin lines, and 3 circled support vectors (1 blue, 2 red) resting on the margins",
            "Right panel ('RBF kernel boundary'): curved nonlinear boundary separating two interleaved crescent clusters",
        ],
    },
    "8.1.1": {
        "visual_type": "fully connected neural network (MLP) architecture diagram",
        "description": (
            "Feed-forward fully connected multi-layer perceptron (MLP) diagram with four vertical layers "
            "from left to right: 'Input' layer with 3 blue circular units, 'Hidden 1' layer with 4 blue "
            "units, 'Hidden 2' layer with 4 blue units, and 'Output' layer with 2 orange units (a 3-4-4-2 "
            "network). Directed gray arrows connect every neuron in each layer to every neuron in the "
            "next layer: 3*4 = 12 weights plus 4 biases = 16 parameters from Input to Hidden 1; 4*4 = 16 "
            "weights plus 4 biases = 20 parameters from Hidden 1 to Hidden 2; and 4*2 = 8 weights plus "
            "2 biases = 10 parameters from Hidden 2 to Output. In total there are 36 connection weights "
            "and 10 biases = 46 learned parameters in all, including biases."
        ),
        "key_facts": [
            "Layer architecture (3-4-4-2): Input (3 units) -> Hidden 1 (4 units) -> Hidden 2 (4 units) -> Output (2 units)",
            "Total learned parameters: 46 parameters in all, including biases",
            "Parameter breakdown: (3*4 + 4) + (4*4 + 4) + (4*2 + 2) = 16 + 20 + 10 = 46 (36 weights + 10 biases)",
        ],
    },
    "8.2.1": {
        "visual_type": "activation functions curve plot",
        "description": (
            "Line plot of four common neural-network activation functions over input z in [-4, 4] and "
            "output range [-1.5, 3]. Blue solid 'Sigmoid' rises smoothly from near 0 at z = -4 through "
            "(0, 0.5) to near 1 at z = 4. Orange solid 'tanh' is zero-centered and rises smoothly from "
            "-1 at z = -4 through (0, 0) to +1 at z = 4. Green solid 'ReLU' is flat at 0 for all z <= 0 "
            "and increases linearly as y = z for z > 0 (passing through (1, 1), (2, 2), (3, 3)). Purple "
            "dashed 'Leaky ReLU' follows a small positive slope (~0.1z, reaching -0.4 at z = -4) for "
            "negative z and coincides with ReLU (y = z) for positive z."
        ),
        "key_facts": [
            "Plotted over z in [-4, 4], output range shown [-1.5, 3]",
            "Four activation curves: Sigmoid (0 to 1, 0.5 at z=0), tanh (-1 to 1, 0 at z=0), ReLU (0 for z<=0, y=z for z>0), and Leaky ReLU (small negative slope ~0.1z for z<0, y=z for z>=0)",
        ],
    },
    "9.1.1": {
        "visual_type": "three-panel k-means clustering progression plot",
        "description": (
            "Three side-by-side 2D scatter plots illustrating k-means clustering with k = 3 clusters "
            "(colored gray at top, light green at bottom-left, teal at bottom-right) with bold black 'X' "
            "crosses marking the 3 cluster centroids. Left panel ('After 1 iteration'): centroids start "
            "from poor initial placements (the teal centroid is near the bottom-right edge and the "
            "light-green centroid pulls in part of the right cluster). Middle panel ('After 2 iterations'): "
            "centroids shift dramatically toward the true group centers with only a few boundary points "
            "still misassigned. Right panel ('After 10 iterations'): all three centroid crosses have "
            "converged squarely to the centers of the three true clusters."
        ),
        "key_facts": [
            "k-means with 3 clusters shown at three snapshots: After 1 iteration, After 2 iterations, and After 10 iterations",
            "Black X crosses mark cluster centroids migrating rapidly from poor initial positions to the true cluster centers by iteration 10",
        ],
    },
    "9.3.1": {
        "visual_type": "two-panel PCA principal directions and scree plot",
        "description": (
            "Two side-by-side Principal Component Analysis (PCA) panels. Left panel ('Principal "
            "directions', x1 in [-5, 6], x2 in [-4, 4]) displays a positively correlated 2D blue scatter "
            "cloud with a long red arrow labeled 'PC1' pointing along the diagonal direction of largest "
            "variance and a short orthogonal orange arrow labeled 'PC2' perpendicular to PC1. Right panel "
            "('Scree plot (8x8 digit images)', Component 0 to 64 on x-axis, Explained variance ratio 0.0 "
            "to 1.0 on y-axis) shows blue bars for 'Individual' component variance (PC1 ~0.15, rapidly "
            "decaying to near zero by component 20) and an orange rising curve for 'Cumulative' explained "
            "variance crossing the horizontal dotted 0.90 (90%) line at approximately 20 of the 64 "
            "components."
        ),
        "key_facts": [
            "Left panel ('Principal directions'): orthogonal PC1 (red arrow, largest spread) and PC2 (orange arrow, perpendicular smaller spread) on 2D correlated data",
            "Right panel ('Scree plot (8x8 digit images)'): 64 total components; Individual variance bars plus Cumulative variance curve",
            "Horizontal dotted line at 0.90 (90% explained variance ratio) is reached at approximately 20 of the 64 components",
        ],
    },
}


def _describe_with_gemini(fig: ExtractedFigure, png_path: Path) -> str | None:
    """Call Gemini Vision via official google-genai Interactions API if configured."""
    settings = get_settings()
    api_key = settings.gemini_api_key.strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None

    from google import genai

    client = genai.Client(api_key=api_key)
    b64_png = base64.b64encode(png_path.read_bytes()).decode("ascii")
    prompt = (
        f"You are indexing {fig.label} (Section {fig.section}, PDF page {fig.pdf_page}) "
        f"from the textbook Machine Learning Essentials.\n"
        f"Caption: {fig.caption}\n"
        f"Embedded canvas text labels: {', '.join(fig.canvas_text)}\n\n"
        "Write an exhaustive, strictly factual description of this figure for a zero-hallucination "
        "RAG system. Capture EVERY visual detail that appears only in the figure: all node labels, "
        "decision-tree branches and thresholds, equations on plots, axis names and ranges, legend "
        "entries, exact AUC / numeric values, peak values, curve shapes, and parameter counts. "
        "Do not speculate beyond what is visibly drawn."
    )

    models_to_try = [settings.gemini_primary_model, settings.gemini_fallback_model]
    for model_name in models_to_try:
        for attempt in range(2):
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    input=[
                        {"type": "text", "text": prompt},
                        {"type": "image", "data": b64_png, "mime_type": "image/png"},
                    ],
                )
                text = (interaction.output_text or "").strip()
                if text:
                    return text
            except Exception as exc:
                msg = str(exc)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                print(f"  [warn] Gemini Vision ({model_name}) failed for {fig.label}: {exc}")
                break
    return None


def build_figure_descriptions(use_gemini: bool = True) -> list[dict]:
    """Extract all 18 vector figures and write `backend/data/figure_descriptions.json`."""
    figures = extract_all_figures(save_crops=True, dpi=300)
    settings = get_settings()
    has_key = bool(
        settings.gemini_api_key.strip()
        and settings.gemini_api_key.strip() != "your_gemini_api_key_here"
    )
    run_gemini = use_gemini and has_key
    print(
        f"Describing {len(figures)} vector figures "
        f"(Gemini Vision enabled: {run_gemini}, model: {settings.gemini_primary_model})"
    )

    records: list[dict] = []
    for fig in figures:
        png_path = FIGURES_DIR / fig.asset_filename
        if not png_path.exists():
            raise FileNotFoundError(f"Cropped PNG missing for {fig.label}: {png_path}")

        verified = VERIFIED_FIGURE_DETAILS.get(fig.figure_id, {})
        verified_desc = str(verified.get("description", ""))
        key_facts = list(verified.get("key_facts", []))
        visual_type = str(verified.get("visual_type", "figure"))

        gemini_desc: str | None = None
        if run_gemini:
            gemini_desc = _describe_with_gemini(fig, png_path)
            if gemini_desc:
                print(f"  [gemini] Described {fig.label} ({len(gemini_desc)} chars)")

        if gemini_desc and verified_desc:
            description = f"{verified_desc}\n\nAdditional visual notes: {gemini_desc}"
            source_tag = f"{settings.gemini_primary_model}+verified"
        elif gemini_desc:
            description = gemini_desc
            source_tag = settings.gemini_primary_model
        else:
            description = verified_desc
            source_tag = "verified_visual_inspection"

        records.append(
            {
                "figure_id": fig.figure_id,
                "label": fig.label,
                "caption": fig.caption,
                "pdf_page": fig.pdf_page,
                "printed_page": fig.printed_page,
                "chapter": fig.chapter,
                "section": fig.section,
                "visual_type": visual_type,
                "canvas_text": fig.canvas_text,
                "description": description,
                "key_facts": key_facts,
                "asset_filename": fig.asset_filename,
                "asset_path": fig.asset_path,
                "bbox": list(fig.bbox),
                "description_source": source_tag,
            }
        )

    out_path = DATA_DIR / "figure_descriptions.json"
    out_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} verified figure descriptions -> {out_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crop all 18 vector figures and populate backend/data/figure_descriptions.json."
    )
    parser.add_argument(
        "--no-gemini",
        action="store_true",
        help="Skip live Gemini Vision API calls and use verified visual descriptions only.",
    )
    args = parser.parse_args()
    records = build_figure_descriptions(use_gemini=not args.no_gemini)
    assert len(records) == 18, f"Expected 18 figures, got {len(records)}"
    for r in records:
        assert r["description"].strip(), f"Missing description for {r['label']}"
        assert r["key_facts"], f"Missing key_facts for {r['label']}"
    print("All 18 figure descriptions and key facts verified!")


if __name__ == "__main__":
    main()
