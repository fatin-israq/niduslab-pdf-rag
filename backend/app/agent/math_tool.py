"""AST-validated sandboxed Python math calculator and ML helper library.

Evaluates mathematical expressions strictly by walking Python's AST with an
explicit node and operator allowlist — zero `eval()`, zero `exec()`, zero
imports, and zero attribute access.

Supported operations:
- Arithmetic: `+`, `-`, `*`, `/`, `//`, `%`, `**` (with DoS exponent guard)
- Math functions: `exp`, `log`, `log2`, `log10`, `sqrt`, `fabs`, `abs`,
  `round`, `floor`, `ceil`, `pow`, `sin`, `cos`, `tan`, `erf`
- Sequence helpers: `sum`, `min`, `max`, `len`, `mean`
- Constants: `pi`, `e`, `tau`
- ML helpers: `sigmoid(z)`, `softmax(scores)`, `f1_score(p, r)`,
  `bayes_posterior(prior, tpr, fpr)`, `binary_entropy(p)`, `gini(p)`,
  `mlp_params(layers)`
"""

from __future__ import annotations

import ast
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

# Hard safety limits against expression DoS / deeply nested ASTs
MAX_EXPRESSION_LENGTH = 500
MAX_AST_NODES = 200
MAX_AST_DEPTH = 30
MAX_EXPONENT_ABS = 1000.0
MAX_BASE_FOR_LARGE_EXP = 1e6
MAX_LARGE_EXP = 20.0
MAX_SEQUENCE_LEN = 256


class MathToolError(ValueError):
    """Base error raised for invalid or failed math expressions."""


class UnsafeExpressionError(MathToolError):
    """Raised when an expression contains disallowed AST nodes or identifiers."""


Number = int | float
MathValue = Number | list[float]


def _ensure_number(value: Any, name: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathToolError(f"Expected a numeric {name}, got {type(value).__name__}.")
    if math.isnan(value) or math.isinf(value):
        raise MathToolError(f"Numeric {name} must be finite, got {value}.")
    return float(value)


def _ensure_number_sequence(value: Any, name: str = "sequence") -> list[float]:
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_SEQUENCE_LEN:
            raise MathToolError(f"{name} exceeds maximum length of {MAX_SEQUENCE_LEN}.")
        return [_ensure_number(v, f"element of {name}") for v in value]
    raise MathToolError(f"Expected a list/tuple of numbers for {name}.")


def _format_num(value: Any) -> str:
    """Format a number or numeric list cleanly for step-by-step display."""
    if isinstance(value, list):
        return "[" + ", ".join(_format_num(v) for v in value) + "]"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value == 0.0:
            return "0"
        if abs(value - round(value)) < 1e-12 and abs(value) < 1e15:
            return str(int(round(value)))
        return f"{value:.10g}"
    return str(value)


def _safe_pow(base: Number, exp: Number) -> Number:
    b = _ensure_number(base, "base")
    e = _ensure_number(exp, "exponent")
    if abs(e) > MAX_EXPONENT_ABS:
        raise UnsafeExpressionError(
            f"Exponent magnitude {abs(e)} exceeds safety limit ({MAX_EXPONENT_ABS})."
        )
    if abs(b) > MAX_BASE_FOR_LARGE_EXP and abs(e) > MAX_LARGE_EXP:
        raise UnsafeExpressionError(
            "Power operation blocked to prevent excessive magnitude."
        )
    if b < 0 and not float(e).is_integer():
        raise MathToolError("Cannot raise negative base to a non-integer exponent.")
    try:
        res = base**exp
    except OverflowError as exc:
        raise MathToolError("Exponentiation overflowed float range.") from exc
    if isinstance(res, complex):
        raise MathToolError("Complex numbers are not supported.")
    if isinstance(res, float) and (math.isinf(res) or math.isnan(res)):
        raise MathToolError("Result of exponentiation is not finite.")
    return res


def _safe_div(left: Number, right: Number) -> float:
    _ensure_number(left, "numerator")
    r = _ensure_number(right, "denominator")
    if r == 0.0:
        raise MathToolError("Division by zero.")
    return left / right


def _safe_floordiv(left: Number, right: Number) -> Number:
    _ensure_number(left, "numerator")
    r = _ensure_number(right, "denominator")
    if r == 0.0:
        raise MathToolError("Floor division by zero.")
    return left // right


def _safe_mod(left: Number, right: Number) -> Number:
    _ensure_number(left, "dividend")
    r = _ensure_number(right, "divisor")
    if r == 0.0:
        raise MathToolError("Modulo by zero.")
    return left % right


# ---------------------------------------------------------------------------
# ML helper functions (exact deterministic implementations)
# ---------------------------------------------------------------------------


def sigmoid(z: Number) -> float:
    """Compute logistic sigmoid 1 / (1 + exp(-z)) with overflow protection."""
    val = _ensure_number(z, "z")
    if val >= 0:
        return 1.0 / (1.0 + math.exp(-val))
    ez = math.exp(val)
    return ez / (1.0 + ez)


def softmax(*args: Any) -> list[float]:
    """Compute numerically stable softmax probabilities from a list or varargs."""
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        scores = _ensure_number_sequence(args[0], "scores")
    elif len(args) >= 1:
        scores = [_ensure_number(a, "score") for a in args]
    else:
        raise MathToolError("softmax() requires a non-empty list of numeric scores.")

    if not scores:
        raise MathToolError("softmax() requires at least one score.")

    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def f1_score(precision: Number, recall: Number) -> float:
    """Compute harmonic mean F1 = 2 * precision * recall / (precision + recall)."""
    p = _ensure_number(precision, "precision")
    r = _ensure_number(recall, "recall")
    if p < 0.0 or r < 0.0:
        raise MathToolError("precision and recall must be non-negative.")
    denom = p + r
    if denom == 0.0:
        return 0.0
    return 2.0 * p * r / denom


def bayes_posterior(prior: Number, tpr: Number, fpr: Number) -> float:
    """Compute P(H | E) = (prior * tpr) / (prior * tpr + (1 - prior) * fpr)."""
    p = _ensure_number(prior, "prior")
    t = _ensure_number(tpr, "tpr")
    f = _ensure_number(fpr, "fpr")
    if not (0.0 <= p <= 1.0 and 0.0 <= t <= 1.0 and 0.0 <= f <= 1.0):
        raise MathToolError("prior, tpr, and fpr must each be in [0, 1].")
    numerator = p * t
    denominator = numerator + (1.0 - p) * f
    if denominator == 0.0:
        raise MathToolError("Total evidence probability is zero; posterior undefined.")
    return numerator / denominator


def binary_entropy(p: Number) -> float:
    """Compute binary Shannon entropy in bits: -p*log2(p) - (1-p)*log2(1-p)."""
    prob = _ensure_number(p, "p")
    if not (0.0 <= prob <= 1.0):
        raise MathToolError("p must be in [0, 1].")
    if prob in (0.0, 1.0):
        return 0.0
    return -(prob * math.log2(prob) + (1.0 - prob) * math.log2(1.0 - prob))


def gini(p: Number) -> float:
    """Compute binary Gini impurity: 2 * p * (1 - p)."""
    prob = _ensure_number(p, "p")
    if not (0.0 <= prob <= 1.0):
        raise MathToolError("p must be in [0, 1].")
    return 2.0 * prob * (1.0 - prob)


def mlp_params(layers: Sequence[Number]) -> int:
    """Count total weights + biases in a fully-connected MLP: sum(in*out + out)."""
    sizes = _ensure_number_sequence(layers, "layers")
    if len(sizes) < 2:
        raise MathToolError("mlp_params() requires at least 2 layer sizes.")
    int_sizes: list[int] = []
    for s in sizes:
        if s <= 0 or not float(s).is_integer():
            raise MathToolError("Layer sizes must be positive integers.")
        int_sizes.append(int(s))
    return sum(
        int_sizes[i] * int_sizes[i + 1] + int_sizes[i + 1]
        for i in range(len(int_sizes) - 1)
    )


def _safe_mean(values: Any) -> float:
    seq = _ensure_number_sequence(values, "values")
    if not seq:
        raise MathToolError("mean() requires a non-empty sequence.")
    return sum(seq) / len(seq)


def _safe_sum(values: Any) -> Number:
    seq = _ensure_number_sequence(values, "values")
    total = sum(seq)
    if all(float(x).is_integer() for x in seq):
        return int(round(total))
    return total


def _safe_min(*args: Any) -> float:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        seq = _ensure_number_sequence(args[0], "values")
    else:
        seq = [_ensure_number(a, "arg") for a in args]
    if not seq:
        raise MathToolError("min() requires at least one value.")
    return min(seq)


def _safe_max(*args: Any) -> float:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        seq = _ensure_number_sequence(args[0], "values")
    else:
        seq = [_ensure_number(a, "arg") for a in args]
    if not seq:
        raise MathToolError("max() requires at least one value.")
    return max(seq)


def _safe_len(values: Any) -> int:
    if not isinstance(values, (list, tuple)):
        raise MathToolError("len() only accepts a list or tuple of numbers.")
    return len(values)


def _safe_round(value: Number, ndigits: int | None = None) -> Number:
    v = _ensure_number(value, "value")
    if ndigits is None:
        return round(v)
    if isinstance(ndigits, bool) or not isinstance(ndigits, int):
        raise MathToolError("round() ndigits must be an integer.")
    if abs(ndigits) > 15:
        raise MathToolError("round() ndigits must be between -15 and 15.")
    return round(v, ndigits)


def _safe_exp(x: Number) -> float:
    v = _ensure_number(x, "x")
    if v > 709.0:
        raise MathToolError("exp() argument too large (overflow).")
    return math.exp(v)


def _safe_log(x: Number, base: Number | None = None) -> float:
    v = _ensure_number(x, "x")
    if v <= 0.0:
        raise MathToolError("log() requires a positive argument.")
    if base is None:
        return math.log(v)
    b = _ensure_number(base, "base")
    if b <= 0.0 or b == 1.0:
        raise MathToolError("log() base must be positive and != 1.")
    return math.log(v, b)


def _safe_log2(x: Number) -> float:
    v = _ensure_number(x, "x")
    if v <= 0.0:
        raise MathToolError("log2() requires a positive argument.")
    return math.log2(v)


def _safe_log10(x: Number) -> float:
    v = _ensure_number(x, "x")
    if v <= 0.0:
        raise MathToolError("log10() requires a positive argument.")
    return math.log10(v)


def _safe_sqrt(x: Number) -> float:
    v = _ensure_number(x, "x")
    if v < 0.0:
        raise MathToolError("sqrt() requires a non-negative argument.")
    return math.sqrt(v)


# ---------------------------------------------------------------------------
# Explicit allowlists
# ---------------------------------------------------------------------------

ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

ALLOWED_FUNCTIONS: dict[str, Callable[..., Any]] = {
    # Core math
    "exp": _safe_exp,
    "log": _safe_log,
    "log2": _safe_log2,
    "log10": _safe_log10,
    "sqrt": _safe_sqrt,
    "fabs": lambda x: math.fabs(_ensure_number(x, "x")),
    "abs": lambda x: abs(_ensure_number(x, "x")),
    "round": _safe_round,
    "floor": lambda x: math.floor(_ensure_number(x, "x")),
    "ceil": lambda x: math.ceil(_ensure_number(x, "x")),
    "pow": _safe_pow,
    "sin": lambda x: math.sin(_ensure_number(x, "x")),
    "cos": lambda x: math.cos(_ensure_number(x, "x")),
    "tan": lambda x: math.tan(_ensure_number(x, "x")),
    "erf": lambda x: math.erf(_ensure_number(x, "x")),
    # Sequence helpers
    "sum": _safe_sum,
    "min": _safe_min,
    "max": _safe_max,
    "len": _safe_len,
    "mean": _safe_mean,
    # ML helpers
    "sigmoid": sigmoid,
    "softmax": softmax,
    "f1_score": f1_score,
    "bayes_posterior": bayes_posterior,
    "binary_entropy": binary_entropy,
    "gini": gini,
    "mlp_params": mlp_params,
}

ALLOWED_BINOPS: dict[type[ast.operator], tuple[str, Callable[[Number, Number], Number]]] = {
    ast.Add: ("+", lambda a, b: a + b),
    ast.Sub: ("-", lambda a, b: a - b),
    ast.Mult: ("*", lambda a, b: a * b),
    ast.Div: ("/", _safe_div),
    ast.FloorDiv: ("//", _safe_floordiv),
    ast.Mod: ("%", _safe_mod),
    ast.Pow: ("**", _safe_pow),
}

ALLOWED_UNARYOPS: dict[type[ast.unaryop], tuple[str, Callable[[Number], Number]]] = {
    ast.UAdd: ("+", lambda a: +a),
    ast.USub: ("-", lambda a: -a),
}

ALLOWED_AST_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.List,
    ast.Tuple,
    ast.Subscript,
    ast.keyword,
    *ALLOWED_BINOPS.keys(),
    *ALLOWED_UNARYOPS.keys(),
)


@dataclass
class MathEvalResult:
    """Structured output of a sandboxed Python math evaluation."""

    ok: bool
    expression: str
    result: MathValue | None = None
    formatted_result: str = ""
    steps: list[str] = field(default_factory=list)
    working: str = ""
    unit_note: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_ast(tree: ast.AST) -> None:
    """Strictly validate AST node count, nesting depth, and node allowlist."""
    node_count = 0

    def _walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise UnsafeExpressionError(
                f"Expression exceeds maximum AST node limit ({MAX_AST_NODES})."
            )
        if depth > MAX_AST_DEPTH:
            raise UnsafeExpressionError(
                f"Expression exceeds maximum nesting depth ({MAX_AST_DEPTH})."
            )
        if not isinstance(node, ALLOWED_AST_NODE_TYPES):
            raise UnsafeExpressionError(
                f"Disallowed Python syntax: {type(node).__name__}. "
                "Use pure arithmetic expressions, integer list indexing like expr[0], "
                "or allowlisted math/ML functions (no comprehensions, lambdas, or assignments)."
            )

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise UnsafeExpressionError(
                    f"Only int and float literals are allowed, got {type(node.value).__name__}."
                )
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise UnsafeExpressionError(
                    "Only direct calls to allowlisted math/ML functions are permitted."
                )
            if node.func.id not in ALLOWED_FUNCTIONS:
                raise UnsafeExpressionError(
                    f"Function '{node.func.id}' is not in the math allowlist."
                )
            for kw in node.keywords:
                if kw.arg is None:
                    raise UnsafeExpressionError("**kwargs unpacking is not allowed.")
        elif isinstance(node, ast.Name):
            # Name must be either a constant or the direct func target of a Call (checked above)
            if node.id not in ALLOWED_CONSTANTS and node.id not in ALLOWED_FUNCTIONS:
                raise UnsafeExpressionError(
                    f"Unknown or disallowed identifier: '{node.id}'."
                )

        for child in ast.iter_child_nodes(node):
            _walk(child, depth + 1)

    _walk(tree, 0)


class _SafeEvaluator:
    """Evaluates a pre-validated AST and records deterministic step-by-step working."""

    def __init__(self) -> None:
        self.steps: list[str] = []

    def eval_node(self, node: ast.AST) -> MathValue:
        if isinstance(node, ast.Expression):
            return self.eval_node(node.body)

        if isinstance(node, ast.Constant):
            assert isinstance(node.value, (int, float)) and not isinstance(
                node.value, bool
            )
            return node.value

        if isinstance(node, ast.Name):
            if node.id in ALLOWED_CONSTANTS:
                return ALLOWED_CONSTANTS[node.id]
            raise UnsafeExpressionError(
                f"Identifier '{node.id}' cannot be evaluated as a standalone value."
            )

        if isinstance(node, (ast.List, ast.Tuple)):
            items: list[float] = []
            for elt in node.elts:
                val = self.eval_node(elt)
                items.append(_ensure_number(val, "list element"))
            return items

        if isinstance(node, ast.Subscript):
            container = self.eval_node(node.value)
            if not isinstance(container, list):
                raise UnsafeExpressionError(
                    "Indexing is only supported on numeric list results (e.g. softmax([...])[0])."
                )
            index_val = self.eval_node(node.slice)
            if isinstance(index_val, bool) or not isinstance(index_val, int):
                raise UnsafeExpressionError("List index must be an integer.")
            if not (-len(container) <= index_val < len(container)):
                raise MathToolError(
                    f"List index {index_val} out of range for list of length {len(container)}."
                )
            res = container[index_val]
            self.steps.append(f"{_format_num(container)}[{index_val}] = {_format_num(res)}")
            return res

        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in ALLOWED_UNARYOPS:
                raise UnsafeExpressionError(f"Disallowed unary operator: {op_type.__name__}.")
            operand = self.eval_node(node.operand)
            _ensure_number(operand, "unary operand")
            _, fn = ALLOWED_UNARYOPS[op_type]
            return fn(operand)  # type: ignore[arg-type]

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in ALLOWED_BINOPS:
                raise UnsafeExpressionError(f"Disallowed binary operator: {op_type.__name__}.")
            left = self.eval_node(node.left)
            right = self.eval_node(node.right)
            _ensure_number(left, "left operand")
            _ensure_number(right, "right operand")
            symbol, fn = ALLOWED_BINOPS[op_type]
            res = fn(left, right)  # type: ignore[arg-type]
            self.steps.append(
                f"{_format_num(left)} {symbol} {_format_num(right)} = {_format_num(res)}"
            )
            return res

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise UnsafeExpressionError("Disallowed callable target.")
            func_name = node.func.id
            func = ALLOWED_FUNCTIONS.get(func_name)
            if func is None:
                raise UnsafeExpressionError(f"Disallowed function: '{func_name}'.")
            pos_args = [self.eval_node(arg) for arg in node.args]
            kw_args = {
                kw.arg: self.eval_node(kw.value)
                for kw in node.keywords
                if kw.arg is not None
            }
            try:
                res = func(*pos_args, **kw_args)
            except MathToolError:
                raise
            except TypeError as exc:
                raise MathToolError(
                    f"Invalid arguments for {func_name}(): {exc}"
                ) from exc
            except Exception as exc:
                raise MathToolError(f"Error in {func_name}(): {exc}") from exc

            arg_reprs = [_format_num(a) for a in pos_args] + [
                f"{k}={_format_num(v)}" for k, v in kw_args.items()
            ]
            self._record_call_steps(func_name, pos_args, kw_args, arg_reprs, res)
            return res

        raise UnsafeExpressionError(f"Unsupported AST node: {type(node).__name__}.")

    def _record_call_steps(
        self,
        func_name: str,
        pos_args: list[Any],
        kw_args: dict[str, Any],
        arg_reprs: list[str],
        res: Any,
    ) -> None:
        if func_name == "bayes_posterior":
            prior = pos_args[0] if len(pos_args) > 0 else kw_args.get("prior")
            tpr = pos_args[1] if len(pos_args) > 1 else kw_args.get("tpr")
            fpr = pos_args[2] if len(pos_args) > 2 else kw_args.get("fpr")
            if prior is not None and tpr is not None and fpr is not None:
                num = float(prior) * float(tpr)
                false_pos_mass = (1.0 - float(prior)) * float(fpr)
                denom = num + false_pos_mass
                self.steps.append(
                    f"bayes_posterior(prior={_format_num(prior)}, tpr={_format_num(tpr)}, "
                    f"fpr={_format_num(fpr)}) = {_format_num(num)} / "
                    f"({_format_num(num)} + {_format_num(false_pos_mass)}) = "
                    f"{_format_num(num)} / {_format_num(denom)} = {_format_num(res)}"
                )
                return
        elif func_name == "f1_score":
            p = pos_args[0] if len(pos_args) > 0 else kw_args.get("precision")
            r = pos_args[1] if len(pos_args) > 1 else kw_args.get("recall")
            if p is not None and r is not None:
                self.steps.append(
                    f"f1_score(precision={_format_num(p)}, recall={_format_num(r)}) = "
                    f"2 * {_format_num(p)} * {_format_num(r)} / "
                    f"({_format_num(p)} + {_format_num(r)}) = {_format_num(res)}"
                )
                return
        elif func_name == "sigmoid" and (pos_args or "z" in kw_args):
            z = pos_args[0] if pos_args else kw_args["z"]
            self.steps.append(
                f"sigmoid({_format_num(z)}) = 1 / (1 + exp(-{_format_num(z)})) = {_format_num(res)}"
            )
            return
        elif func_name == "softmax":
            self.steps.append(
                f"softmax({', '.join(arg_reprs)}) = {_format_num(res)}"
            )
            return

        self.steps.append(f"{func_name}({', '.join(arg_reprs)}) = {_format_num(res)}")


def safe_calculate(expression: str, *, unit_note: str = "") -> MathEvalResult:
    """Parse, AST-validate, and deterministically evaluate a Python math expression.

    Never executes arbitrary Python code (`eval`/`exec` are never used).
    Returns a `MathEvalResult` with `ok=False` and `error` on unsafe or invalid inputs.
    """
    cleaned = (expression or "").strip()
    if not cleaned:
        return MathEvalResult(
            ok=False,
            expression=expression or "",
            unit_note=unit_note,
            error="Expression must not be empty.",
        )
    if len(cleaned) > MAX_EXPRESSION_LENGTH:
        return MathEvalResult(
            ok=False,
            expression=cleaned[:80] + "...",
            unit_note=unit_note,
            error=f"Expression exceeds maximum length ({MAX_EXPRESSION_LENGTH} chars).",
        )

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        return MathEvalResult(
            ok=False,
            expression=cleaned,
            unit_note=unit_note,
            error=f"Syntax error in expression: {exc.msg}.",
        )

    try:
        _validate_ast(tree)
        evaluator = _SafeEvaluator()
        value = evaluator.eval_node(tree)
    except MathToolError as exc:
        return MathEvalResult(
            ok=False,
            expression=cleaned,
            unit_note=unit_note,
            error=str(exc),
        )

    formatted = _format_num(value)
    steps = evaluator.steps or [f"{cleaned} = {formatted}"]
    working_lines = [f"{i}. {step}" for i, step in enumerate(steps, start=1)]
    if unit_note.strip():
        working_lines.append(f"Note: {unit_note.strip()}")
    working = "\n".join(working_lines)

    return MathEvalResult(
        ok=True,
        expression=cleaned,
        result=value,
        formatted_result=formatted,
        steps=steps,
        working=working,
        unit_note=unit_note.strip(),
        error=None,
    )


# Gemini Interactions API function tool declaration (`FunctionParam`)
CALCULATE_PYTHON_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "calculate_python",
    "description": (
        "Deterministic AST-sandboxed Python calculator for ALL arithmetic, formula "
        "evaluation, unit conversions, probabilities, and ML metrics. ALWAYS call "
        "this tool whenever a question requires any numeric calculation, worked-example "
        "substitution, unit scaling (e.g., multiplying $1000 units by 1000), odds "
        "ratios (exp(w)), sigmoid, softmax, F1 score, Bayes posterior, or MLP parameter "
        "counting. Available operators: +, -, *, /, //, %, **. Available functions: "
        "exp, log, log2, log10, sqrt, fabs, abs, round, floor, ceil, pow, sum, min, "
        "max, len, mean, sigmoid(z), softmax([s1, s2, ...]), f1_score(precision, recall), "
        "bayes_posterior(prior, tpr, fpr), binary_entropy(p), gini(p), mlp_params([n0, n1, ...]). "
        "Constants: pi, e, tau."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": (
                    "Pure Python math expression using only numbers, operators, integer list "
                    "indexing (e.g., 'softmax([2.0, 1.0, 0.1])[0] * 100'), and allowlisted "
                    "functions (no imports, no list comprehensions, no variable assignments, "
                    "no attribute access). Example: '40 + 2.1 * 70 - 1.5 * 5' or "
                    "'bayes_posterior(0.01, 0.95, 0.05)'."
                ),
            },
            "unit_note": {
                "type": "string",
                "description": (
                    "Optional note describing the units or formula context from the book "
                    "(e.g., 'House price model in $1000 units; multiply by 1000 for dollars')."
                ),
            },
        },
        "required": ["expression"],
    },
}
