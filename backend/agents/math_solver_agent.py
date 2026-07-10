"""
Math Solver Agent — routes equation-solving requests to the physics_engine
numerical methods library, maintaining the same async interface as other
platform agents.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

# Ensure the monorepo root (arxiv-agent/) is on sys.path so that
# `import physics_engine` works regardless of how the backend is launched.
_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Populate TOOL_REGISTRY for the numerical sub-package.
import physics_engine.numerical_methods  # noqa: F401 — registers numerical tools

from physics_engine._registry import TOOL_REGISTRY  # noqa: E402

# ---------------------------------------------------------------------------
# Supported equation types → default function names
# ---------------------------------------------------------------------------

_EQUATION_DEFAULTS: dict[str, str] = {
    "ode": "rk4_method",
    "root": "newton_raphson",
    "eigenvalue": "jacobi_eigenvalue",
    "integral": "gaussian_quadrature",
    "linear_system": "lu_decomposition",
}

# Allowed override targets per equation type (guards against arbitrary injection)
_EQUATION_ALLOWED_METHODS: dict[str, list[str]] = {
    "ode": [
        "rk4_method",
        "rk45_adaptive",
        "rk2_method",
        "heun_method",
        "euler_method",
        "midpoint_method",
    ],
    "root": [
        "newton_raphson",
        "bisection",
        "secant_method",
        "false_position",
    ],
    "eigenvalue": [
        "jacobi_eigenvalue",
        "power_iteration",
    ],
    "integral": [
        "gaussian_quadrature",
        "trapezoidal_rule",
        "simpsons_rule",
        "monte_carlo_integration",
    ],
    "linear_system": [
        "lu_decomposition",
        "gaussian_elimination",
        "cholesky_decomposition",
        "qr_decomposition",
    ],
}


# ---------------------------------------------------------------------------
# Helper: build callable kwargs from parameters dict + registry defaults
# ---------------------------------------------------------------------------

def _build_kwargs(tool_name: str, parameters: dict | None) -> dict[str, Any]:
    """
    Merge caller-supplied `parameters` with registry defaults.

    Parameters typed as 'callable' are skipped unless the caller provides a
    real callable.
    """
    params_in = parameters or {}
    schema = TOOL_REGISTRY.get(tool_name, {}).get("parameters", {})

    kwargs: dict[str, Any] = {}
    for param_name, meta in schema.items():
        if param_name in params_in:
            kwargs[param_name] = params_in[param_name]
        elif "default" in meta:
            kwargs[param_name] = meta["default"]
    return kwargs


# ---------------------------------------------------------------------------
# Helper: format a PhysicsResult into the agent response dict
# ---------------------------------------------------------------------------

def _format_result(result, tool_name: str) -> dict[str, Any]:
    """Convert a PhysicsResult into the standardised agent response dict."""
    full = result.to_dict()
    accuracy = result.accuracy_statement or "No accuracy estimate available."
    summary_parts = [f"Solver: {result.function_name}.", accuracy]
    if result.numerical_result is not None:
        summary_parts.append(f"Result: {result.numerical_result}.")

    return {
        "function_called": result.function_name,
        "equation": result.equation_latex,
        "result_summary": " ".join(summary_parts),
        "assumptions": result.assumptions,
        "plot_path": result.plot_path,
        "animation_path": result.animation_path,
        "csv_path": result.csv_path,
        "numerical_result": full.get("numerical_result"),
        "error_vs_analytical": result.error_vs_analytical,
        "full_result": full,
    }


# ---------------------------------------------------------------------------
# Main agent class
# ---------------------------------------------------------------------------

class MathSolverAgent:
    """
    Routes equation-solving requests to the physics_engine numerical methods.

    Supported equation types
    ------------------------
    'ode'           — ordinary differential equations (default: rk4_method)
    'root'          — root finding (default: newton_raphson)
    'eigenvalue'    — eigenvalue decomposition (default: jacobi_eigenvalue)
    'integral'      — numerical integration (default: gaussian_quadrature)
    'linear_system' — linear system Ax=b (default: lu_decomposition)

    The caller may override the method by setting parameters["method"] to any
    allowed method name for that equation type.
    """

    async def solve(self, equation_type: str, parameters: dict | None = None) -> dict:
        """
        Solve a mathematical equation.

        Args:
            equation_type: One of 'ode', 'root', 'eigenvalue', 'integral',
                           'linear_system'.
            parameters:    Dict of parameters for the chosen solver.  An
                           optional "method" key selects a non-default solver.

        Returns:
            dict with keys:
                "function_called"     — name of solver invoked
                "equation"            — LaTeX governing equation
                "result_summary"      — human-readable result with accuracy
                "assumptions"         — assumptions made
                "plot_path"           — path to saved visualisation or None
                "animation_path"      — path to saved animation or None
                "csv_path"            — raw data path or None
                "numerical_result"    — raw result value
                "error_vs_analytical" — relative error vs exact or None
                "full_result"         — complete PhysicsResult.to_dict()
        """
        params = dict(parameters or {})

        # --- Validate equation type ---
        if equation_type not in _EQUATION_DEFAULTS:
            supported = ", ".join(f"'{k}'" for k in _EQUATION_DEFAULTS)
            return {
                "function_called": None,
                "equation": "",
                "result_summary": (
                    f"Unknown equation_type '{equation_type}'. "
                    f"Supported types: {supported}."
                ),
                "assumptions": [],
                "plot_path": None,
                "animation_path": None,
                "csv_path": None,
                "numerical_result": None,
                "error_vs_analytical": None,
                "full_result": {},
                "error": "unknown_equation_type",
            }

        # --- Resolve method ---
        requested_method: str | None = params.pop("method", None)
        allowed = _EQUATION_ALLOWED_METHODS[equation_type]

        if requested_method is not None:
            if requested_method not in allowed:
                return {
                    "function_called": None,
                    "equation": "",
                    "result_summary": (
                        f"Method '{requested_method}' is not allowed for "
                        f"equation_type='{equation_type}'. "
                        f"Allowed: {', '.join(allowed)}."
                    ),
                    "assumptions": [],
                    "plot_path": None,
                    "animation_path": None,
                    "csv_path": None,
                    "numerical_result": None,
                    "error_vs_analytical": None,
                    "full_result": {},
                    "error": "invalid_method",
                }
            tool_name = requested_method
        else:
            tool_name = _EQUATION_DEFAULTS[equation_type]

        # --- Look up callable ---
        entry = TOOL_REGISTRY.get(tool_name)
        if entry is None:
            return {
                "function_called": tool_name,
                "equation": "",
                "result_summary": f"Tool '{tool_name}' not found in TOOL_REGISTRY.",
                "assumptions": [],
                "plot_path": None,
                "animation_path": None,
                "csv_path": None,
                "numerical_result": None,
                "error_vs_analytical": None,
                "full_result": {},
                "error": "tool_not_found",
            }

        fn = entry.get("callable")
        if fn is None:
            return {
                "function_called": tool_name,
                "equation": entry.get("equation", ""),
                "result_summary": f"Tool '{tool_name}' is registered but has no callable attached.",
                "assumptions": [],
                "plot_path": None,
                "animation_path": None,
                "csv_path": None,
                "numerical_result": None,
                "error_vs_analytical": None,
                "full_result": {},
                "error": "no_callable",
            }

        kwargs = _build_kwargs(tool_name, params)

        # --- Execute in thread to avoid blocking the event loop ---
        try:
            result = await asyncio.to_thread(fn, **kwargs)
        except Exception as exc:
            return {
                "function_called": tool_name,
                "equation": entry.get("equation", ""),
                "result_summary": f"Execution error in '{tool_name}': {exc}",
                "assumptions": [],
                "plot_path": None,
                "animation_path": None,
                "csv_path": None,
                "numerical_result": None,
                "error_vs_analytical": None,
                "full_result": {},
                "error": str(exc),
            }

        return _format_result(result, tool_name)
