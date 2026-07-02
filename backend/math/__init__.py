"""Physics math intelligence — equation extraction and symbolic computation.

IMPORTANT — naming collision guard
-----------------------------------
This package is named ``math``, which normally shadows Python's stdlib ``math``
module for any code imported after this package first loads.  To prevent that,
the top of this ``__init__`` locates the real stdlib ``math.pyd / math.so``
by walking ``sys.path`` entries that are NOT the backend directory, loads it
under the temporary name ``_stdlib_math``, and injects every stdlib symbol
(``log``, ``sqrt``, ``pi``, …) into this module's namespace.

Result: ``from math import log`` continues to work for all callers regardless
of import order.  Our own classes (``MathAnalyzer``, etc.) occupy names that
don't exist in the stdlib ``math`` module, so there is no collision.
"""

import importlib.machinery
import importlib.util
import os
import sys

# ── Stdlib math passthrough ───────────────────────────────────────────────────

def _load_stdlib_math():
    """Find and load stdlib math.pyd/.so without triggering our own package."""
    our_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for entry in sys.path:
        if not entry:
            continue
        abs_entry = os.path.abspath(entry)
        if abs_entry == our_dir:
            continue  # skip backend/ — that's us
        for suffix in importlib.machinery.EXTENSION_SUFFIXES + [".py"]:
            candidate = os.path.join(entry, f"math{suffix}")
            if os.path.isfile(candidate):
                try:
                    spec = importlib.util.spec_from_file_location("_stdlib_math", candidate)
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        return mod
                except Exception:
                    continue
    return None


_stdlib_math = _load_stdlib_math()
if _stdlib_math is not None:
    _this = sys.modules[__name__]
    for _attr in dir(_stdlib_math):
        if not _attr.startswith("__"):
            setattr(_this, _attr, getattr(_stdlib_math, _attr))
    del _this, _attr  # loop var is always defined; dir() is never empty
del _load_stdlib_math, _stdlib_math

# ── Physics math exports ──────────────────────────────────────────────────────

from math.extractor import (  # noqa: E402
    Equation,
    EquationExtractor,
    extract_equations,
    find_physics_constants,
    PHYSICS_CONSTANTS,
)
from math.symbolic import SymbolicEngine  # noqa: E402
from math.analyzer import MathAnalyzer, get_analyzer  # noqa: E402

__all__ = [
    # stdlib symbols are also present (dynamically injected above)
    "Equation",
    "EquationExtractor",
    "extract_equations",
    "find_physics_constants",
    "PHYSICS_CONSTANTS",
    "SymbolicEngine",
    "MathAnalyzer",
    "get_analyzer",
]
