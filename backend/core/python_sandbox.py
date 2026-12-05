"""Safe AST-restricted Python mathematical and financial computation sandbox."""

from __future__ import annotations

import ast
import math
import re
import statistics
import time
from typing import Any, Optional

from pydantic import BaseModel

MAX_EXPONENT = 1000
MAX_SEQUENCE_LEN = 1000

_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: None,  # Handled explicitly with exponent cap
}

_ALLOWED_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}

_ALLOWED_CMPOPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}


def _safe_pow(base: int | float, exp: int | float) -> int | float:
    if isinstance(exp, bool) or isinstance(base, bool):
        raise ValueError("Boolean operands are not permitted in exponentiation")
    if abs(exp) > MAX_EXPONENT:
        raise ValueError(
            f"Exponent {exp} exceeds safety cap of {MAX_EXPONENT} (DoS protection)"
        )
    return base**exp


def _safe_mean(values: list[float] | tuple[float, ...]) -> float:
    if not values:
        raise ValueError("mean() requires a non-empty sequence")
    return float(statistics.mean(values))


def _safe_median(values: list[float] | tuple[float, ...]) -> float:
    if not values:
        raise ValueError("median() requires a non-empty sequence")
    return float(statistics.median(values))


def _safe_pct_change(old_value: float, new_value: float) -> float:
    if old_value == 0:
        raise ValueError("pct_change() old_value cannot be zero")
    return ((new_value - old_value) / old_value) * 100.0


def _safe_compound_interest(
    principal: float,
    rate: float,
    years: float,
    compounds_per_year: int = 1,
) -> float:
    if compounds_per_year <= 0 or years < 0:
        raise ValueError("compounds_per_year must be > 0 and years must be >= 0")
    total_periods = compounds_per_year * years
    if total_periods > MAX_EXPONENT:
        raise ValueError(f"Compound periods ({total_periods}) exceed cap {MAX_EXPONENT}")
    return float(principal * ((1.0 + (rate / compounds_per_year)) ** total_periods))


def _safe_log(value: float, base: Optional[float] = None) -> float:
    if base is None:
        return math.log(value)
    return math.log(value, base)


SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "pow": _safe_pow,
    "sqrt": math.sqrt,
    "log": _safe_log,
    "mean": _safe_mean,
    "median": _safe_median,
    "pct_change": _safe_pct_change,
    "compound_interest": _safe_compound_interest,
}

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Call,
    ast.List,
    ast.Tuple,
    ast.Compare,
    ast.IfExp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


class SandboxResult(BaseModel):
    """Structured output of an AST-sandboxed calculation."""

    success: bool
    expression: str
    result: Optional[float | int | bool | list[Any]] = None
    error: Optional[str] = None
    latency_ms: float = 0.0


def _validate_ast(tree: ast.AST) -> None:
    """Walk every node and reject anything outside the strict math allowlist."""
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(
                f"Disallowed AST node '{type(node).__name__}' in sandbox expression"
            )
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool)):
                raise ValueError(
                    f"Disallowed constant type '{type(node.value).__name__}'"
                )
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct calls to allowlisted math functions are permitted")
            if node.func.id not in SAFE_FUNCTIONS:
                raise ValueError(f"Function '{node.func.id}' is not allowlisted")
            if node.keywords:
                raise ValueError("Keyword arguments are not permitted in sandbox calls")
        elif isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > MAX_SEQUENCE_LEN:
                raise ValueError(f"Sequence exceeds max length {MAX_SEQUENCE_LEN}")


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)

    if isinstance(node, ast.Constant):
        return node.value

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unknown variable '{node.id}'")
        return env[node.id]

    if isinstance(node, ast.List):
        return [_eval_node(elt, env) for elt in node.elts]

    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(elt, env) for elt in node.elts)

    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_UNARYOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator '{type(node.op).__name__}'")
        return op_fn(_eval_node(node.operand, env))

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(node.op, ast.Pow):
            return _safe_pow(left, right)
        op_fn = _ALLOWED_BINOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator '{type(node.op).__name__}'")
        return op_fn(left, right)

    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, env)
            cmp_fn = _ALLOWED_CMPOPS.get(type(op))
            if cmp_fn is None:
                raise ValueError(f"Unsupported comparator '{type(op).__name__}'")
            if not cmp_fn(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, env)
        branch = node.body if cond else node.orelse
        return _eval_node(branch, env)

    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        fn = SAFE_FUNCTIONS[node.func.id]
        args = [_eval_node(arg, env) for arg in node.args]
        return fn(*args)

    raise ValueError(f"Unsupported AST node '{type(node).__name__}'")


def evaluate(
    expression: str,
    variables: Optional[dict[str, int | float]] = None,
) -> SandboxResult:
    """Safely parse, validate, and evaluate a mathematical expression."""
    started = time.perf_counter()
    clean_expr = expression.strip()
    if not clean_expr:
        return SandboxResult(
            success=False,
            expression=expression,
            error="Empty expression",
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )

    env: dict[str, Any] = {}
    if variables:
        for k, v in variables.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return SandboxResult(
                    success=False,
                    expression=clean_expr,
                    error=f"Variable '{k}' must be int or float",
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
                )
            env[k] = v

    try:
        tree = ast.parse(clean_expr, mode="eval")
        _validate_ast(tree)
        raw_val = _eval_node(tree, env)
        if isinstance(raw_val, tuple):
            raw_val = list(raw_val)
        if isinstance(raw_val, float):
            raw_val = round(raw_val, 10)
        return SandboxResult(
            success=True,
            expression=clean_expr,
            result=raw_val,
            error=None,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )
    except Exception as exc:
        return SandboxResult(
            success=False,
            expression=clean_expr,
            result=None,
            error=str(exc),
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )


_PCT_OF_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s+of\s+(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE
)
_PCT_CHANGE_RE = re.compile(
    r"(?:percentage|percent)\s+(?:growth|change|increase|delta)\s+"
    r"(?:from|of)\s+(\d[\d,]*(?:\.\d+)?)\s+(?:to|over)\s+(\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_COMPOUND_RE = re.compile(
    r"compound\s+interest\s+(?:on|for)\s+\$?(\d[\d,]*(?:\.\d+)?)\s+"
    r"at\s+(\d+(?:\.\d+)?)\s*%\s+for\s+(\d+(?:\.\d+)?)\s+years?",
    re.IGNORECASE,
)
_INLINE_MATH_RE = re.compile(
    r"([\(\d][\d\s\.\+\-\*/%\(\),]*[\+\-\*/%][\d\s\.\+\-\*/%\(\)]*[\d\)])"
)


def extract_math_expression(query: str) -> Optional[str]:
    """Extract a deterministic math expression from common arithmetic/finance prompts."""
    pct_of = _PCT_OF_RE.search(query)
    if pct_of:
        pct = float(pct_of.group(1)) / 100.0
        base = pct_of.group(2).replace(",", "")
        return f"{pct:g} * {base}"

    pct_chg = _PCT_CHANGE_RE.search(query)
    if pct_chg:
        a = float(pct_chg.group(1).replace(",", ""))
        b = float(pct_chg.group(2).replace(",", ""))
        # Note: 'from A to B' -> (A, B); 'of B over A' -> (A, B)
        if " over " in pct_chg.group(0).lower():
            return f"pct_change({b:g}, {a:g})"
        return f"pct_change({a:g}, {b:g})"

    comp = _COMPOUND_RE.search(query)
    if comp:
        principal = comp.group(1).replace(",", "")
        rate = float(comp.group(2)) / 100.0
        years = comp.group(3)
        return f"compound_interest({principal}, {rate:g}, {years})"

    inline = _INLINE_MATH_RE.search(query)
    if inline:
        expr = inline.group(1).strip().replace(",", "")
        return expr

    return None
