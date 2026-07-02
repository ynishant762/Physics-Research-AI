"""SymPy-backed symbolic computation engine with graceful degradation.

All operations run in a thread pool via asyncio.to_thread() because SymPy's
parser and algebraic engine are CPU-bound and synchronous.

A 10-second timeout is enforced on every call — pathological LaTeX (e.g.
deeply nested expressions) can cause SymPy to stall indefinitely.

Graceful degradation:
  - If sympy is not installed → every method returns {error, hint}
  - If sympy.parsing.latex is unavailable (antlr4 missing) → parse falls back
    to sympy_parser.parse_expr() which requires Python-style input
  - If parsing succeeds but the operation fails → returns {error, latex}
  - On timeout → returns {error: "timeout"}
"""

import asyncio
import functools
import re
from typing import Any, Dict, List, Optional

from loguru import logger

# ── Availability checks ────────────────────────────────────────────────────────

try:
    import sympy  # type: ignore
    _SYMPY_AVAILABLE = True
except ImportError:
    _SYMPY_AVAILABLE = False

_LATEX_PARSER_AVAILABLE = False
if _SYMPY_AVAILABLE:
    try:
        from sympy.parsing.latex import parse_latex as _parse_latex  # type: ignore
        _LATEX_PARSER_AVAILABLE = True
    except (ImportError, Exception):
        pass

_SYMPY_PARSER_AVAILABLE = False
if _SYMPY_AVAILABLE:
    try:
        from sympy.parsing.sympy_parser import parse_expr as _parse_expr  # type: ignore
        _SYMPY_PARSER_AVAILABLE = True
    except ImportError:
        pass

_TIMEOUT_SECS = 10.0
_NOT_AVAILABLE = {"error": "sympy not installed", "hint": "pip install sympy antlr4-python3-runtime"}


# ── Sync helpers (run inside thread pool) ─────────────────────────────────────

def _sync_parse(latex: str) -> Optional[Any]:
    """Parse a LaTeX string to a SymPy expression. Returns None on failure."""
    if not _SYMPY_AVAILABLE:
        return None
    if _LATEX_PARSER_AVAILABLE:
        try:
            return _parse_latex(latex)
        except Exception:
            pass
    if _SYMPY_PARSER_AVAILABLE:
        # Strip LaTeX artefacts and try the Python-syntax parser as fallback
        py_expr = re.sub(r"\\(?:frac|cdot|times|left|right|,)", " ", latex)
        py_expr = re.sub(r"\\[a-zA-Z]+", "", py_expr)  # strip remaining commands
        py_expr = py_expr.replace("{", "(").replace("}", ")")
        try:
            return _parse_expr(py_expr)
        except Exception:
            pass
    return None


def _sync_simplify(latex: str) -> Dict:
    expr = _sync_parse(latex)
    if expr is None:
        return {"error": "parse_failed", "latex": latex}
    try:
        simplified = sympy.simplify(expr)
        return {
            "original":   latex,
            "simplified": sympy.latex(simplified),
            "equivalent": bool(sympy.simplify(expr - simplified) == 0),
        }
    except Exception as exc:
        return {"error": str(exc), "latex": latex}


def _sync_solve(equation_latex: str, variable: str) -> Dict:
    expr = _sync_parse(equation_latex)
    if expr is None:
        return {"error": "parse_failed", "latex": equation_latex}
    try:
        var = sympy.Symbol(variable)
        solutions = sympy.solve(expr, var)
        return {
            "variable":  variable,
            "solutions": [sympy.latex(s) for s in solutions],
            "count":     len(solutions),
        }
    except Exception as exc:
        return {"error": str(exc), "variable": variable}


def _sync_equivalent(latex1: str, latex2: str) -> Dict:
    e1 = _sync_parse(latex1)
    e2 = _sync_parse(latex2)
    if e1 is None or e2 is None:
        return {
            "equivalent": None,
            "error": "parse_failed",
            "parsed_expr1": e1 is not None,
            "parsed_expr2": e2 is not None,
        }
    try:
        diff = sympy.simplify(e1 - e2)
        eq = bool(diff == 0)
        return {
            "equivalent": eq,
            "difference": sympy.latex(diff) if not eq else "0",
        }
    except Exception as exc:
        return {"equivalent": None, "error": str(exc)}


def _sync_expand(latex: str) -> Dict:
    expr = _sync_parse(latex)
    if expr is None:
        return {"error": "parse_failed", "latex": latex}
    try:
        expanded = sympy.expand(expr)
        return {
            "original": latex,
            "expanded": sympy.latex(expanded),
        }
    except Exception as exc:
        return {"error": str(exc), "latex": latex}


def _sync_factor(latex: str) -> Dict:
    expr = _sync_parse(latex)
    if expr is None:
        return {"error": "parse_failed", "latex": latex}
    try:
        factored = sympy.factor(expr)
        return {
            "original": latex,
            "factored": sympy.latex(factored),
        }
    except Exception as exc:
        return {"error": str(exc), "latex": latex}


def _sync_symbols(latex: str) -> Dict:
    expr = _sync_parse(latex)
    if expr is None:
        return {"error": "parse_failed", "latex": latex}
    try:
        free = [str(s) for s in expr.free_symbols]
        return {"symbols": sorted(free), "count": len(free)}
    except Exception as exc:
        return {"error": str(exc)}


# ── Async wrapper ──────────────────────────────────────────────────────────────

async def _run(fn, *args) -> Dict:
    """Run a sync SymPy function in a thread pool with a hard timeout."""
    if not _SYMPY_AVAILABLE:
        return _NOT_AVAILABLE
    try:
        return await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(None, fn, *args),
            timeout=_TIMEOUT_SECS,
        )
    except asyncio.TimeoutError:
        logger.warning(f"[symbolic] operation timed out after {_TIMEOUT_SECS}s")
        return {"error": "timeout", "hint": "expression too complex for symbolic engine"}
    except Exception as exc:
        return {"error": str(exc)}


class SymbolicEngine:
    """
    Async interface to SymPy's symbolic algebra engine.

    All methods return a plain dict regardless of success or failure:
      - On success: domain-specific keys (simplified, solutions, equivalent, …)
      - On parse failure: {"error": "parse_failed", "latex": <input>}
      - On timeout: {"error": "timeout"}
      - If sympy not installed: {"error": "sympy not installed", "hint": ...}
    """

    @property
    def available(self) -> bool:
        return _SYMPY_AVAILABLE

    @property
    def latex_parser_available(self) -> bool:
        return _LATEX_PARSER_AVAILABLE

    async def simplify(self, latex: str) -> Dict:
        """Simplify a LaTeX expression and return its simplified form."""
        return await _run(_sync_simplify, latex)

    async def solve(self, equation_latex: str, variable: str) -> Dict:
        """Solve a LaTeX equation for a named variable."""
        return await _run(_sync_solve, equation_latex, variable)

    async def check_equivalent(self, latex1: str, latex2: str) -> Dict:
        """Check whether two LaTeX expressions are symbolically equivalent."""
        return await _run(_sync_equivalent, latex1, latex2)

    async def expand(self, latex: str) -> Dict:
        """Expand a LaTeX expression (distribute products over sums)."""
        return await _run(_sync_expand, latex)

    async def factor(self, latex: str) -> Dict:
        """Factor a LaTeX expression into irreducible factors."""
        return await _run(_sync_factor, latex)

    async def free_symbols(self, latex: str) -> Dict:
        """Return the set of free (unbound) symbols in a LaTeX expression."""
        return await _run(_sync_symbols, latex)

    def status(self) -> Dict:
        """Report which SymPy capabilities are available."""
        return {
            "sympy_available":        _SYMPY_AVAILABLE,
            "latex_parser_available": _LATEX_PARSER_AVAILABLE,
            "sympy_parser_available": _SYMPY_PARSER_AVAILABLE,
            "sympy_version":          getattr(sympy, "__version__", None) if _SYMPY_AVAILABLE else None,
        }
