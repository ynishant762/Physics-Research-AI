"""
Physics Simulation Agent — bridges natural-language requests to the physics_engine
TOOL_REGISTRY, maintaining the same async interface as other platform agents.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure the monorepo root (arxiv-agent/) is on sys.path so that
# `import physics_engine` works regardless of how the backend is launched.
_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Populate TOOL_REGISTRY by importing every sub-package.
import physics_engine.numerical_methods          # noqa: F401 — registers numerical tools
import physics_engine.simulations                # noqa: F401 — registers simulation tools
import physics_engine.computational_physics      # noqa: F401 — registers computational tools

# Advanced modules are optional — import silently.
for _adv in ("gravity", "electromagnetics", "quantum_computing"):
    try:
        import importlib as _il
        _il.import_module(f"physics_engine.advanced.{_adv}")
    except Exception:
        pass

from physics_engine._registry import TOOL_REGISTRY, registry_manifest  # noqa: E402

# ---------------------------------------------------------------------------
# Keyword → function-name routing table
# ---------------------------------------------------------------------------

KEYWORD_ROUTES: dict[str, str] = {
    "pendulum": "solve_pendulum",
    "double pendulum": "simulate_double_pendulum",
    "harmonic oscillator": "solve_shm",
    "simple harmonic": "solve_shm",
    "shm": "solve_shm",
    "quantum harmonic": "solve_quantum_harmonic_oscillator",
    "quantum oscillator": "solve_quantum_harmonic_oscillator",
    "schrödinger": "solve_infinite_square_well",
    "schrodinger": "solve_infinite_square_well",
    "square well": "solve_infinite_square_well",
    "infinite well": "solve_infinite_square_well",
    "tunneling": "solve_quantum_tunneling",
    "tunnel": "solve_quantum_tunneling",
    "wave packet": "simulate_wavepacket",
    "wavepacket": "simulate_wavepacket",
    "runge kutta": "rk4_method",
    "runge-kutta": "rk4_method",
    "rk4": "rk4_method",
    "ode": "rk4_method",
    "euler method": "euler_method",
    "root": "newton_raphson",
    "newton": "newton_raphson",
    "eigenvalue": "jacobi_eigenvalue",
    "eigenvector": "jacobi_eigenvalue",
    "integration": "gaussian_quadrature",
    "quadrature": "gaussian_quadrature",
    "integrate": "gaussian_quadrature",
    "projectile": "simulate_projectile",
    "trajectory": "simulate_projectile",
    "n-body": "simulate_nbody",
    "nbody": "simulate_nbody",
    "many body": "simulate_nbody",
    "planetary": "simulate_planetary_orbits",
    "planet": "simulate_planetary_orbits",
    "solar system": "simulate_planetary_orbits",
    "wave equation": "solve_wave_equation_fd",
    "heat equation": "solve_heat_equation_fd",
    "diffusion": "solve_heat_equation_fd",
    "ising": "simulate_ising_model",
    "ising model": "simulate_ising_model",
    "random walk": "simulate_random_walk",
    "brownian": "simulate_brownian_motion",
    "brownian motion": "simulate_brownian_motion",
    "molecular dynamics": "simulate_md",
    "lennard jones": "simulate_md",
    "fluid": "simulate_fluid",
    "navier stokes": "simulate_fluid",
    "fdtd": "simulate_fdtd_2d",
    "maxwell": "simulate_fdtd_2d",
    "electromagnetic": "simulate_fdtd_2d",
    "quantum circuit": "create_circuit",
    "bell state": "create_circuit",
    "qubit": "create_circuit",
    "galaxy": "simulate_galaxy",
    "orbit": "simulate_gravitational_orbits",
    "gravitational orbit": "simulate_gravitational_orbits",
    "kepler": "find_kepler_eccentric_anomaly",
    "eccentric anomaly": "find_kepler_eccentric_anomaly",
    "lagrange": "find_lagrange_points",
    "lagrange point": "find_lagrange_points",
    "pi": "estimate_pi_monte_carlo",
    "monte carlo": "monte_carlo_integration",
    "radioactive": "solve_radioactive_decay",
    "decay": "solve_radioactive_decay",
    "logistic": "solve_logistic",
    "population": "solve_logistic",
    "coupled oscillator": "solve_coupled_oscillators",
    "lu decomposition": "lu_decomposition",
    "lu factori": "lu_decomposition",
    "linear system": "lu_decomposition",
    "gaussian elimination": "gaussian_elimination",
    "bisection": "bisection",
    "secant": "secant_method",
    "fem": "solve_fem_1d",
    "finite element": "solve_fem_1d",
    "poisson": "solve_poisson_1d",
}

# ---------------------------------------------------------------------------
# Log file
# ---------------------------------------------------------------------------

_LOG_DIR = _ROOT / "physics_engine" / "outputs"
_LOG_FILE = _LOG_DIR / "run_log.jsonl"


def _append_log(entry: dict) -> None:
    """Append one JSON line to the run log (creates file if absent)."""
    try:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        with _LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    except Exception:
        pass  # Logging must never crash the agent


# ---------------------------------------------------------------------------
# Helper: score a query against a tool entry
# ---------------------------------------------------------------------------

def _score_tool(query_lower: str, tool_name: str) -> float:
    """
    Return a relevance score for `tool_name` given a lower-cased query.

    Multi-word phrases in KEYWORD_ROUTES score higher (length bonus).
    Falls back to scanning the tool description for individual query words.
    """
    score = 0.0

    # Phase 1 — check explicit keyword routes (prefer longer matches)
    for kw, fn in KEYWORD_ROUTES.items():
        if fn == tool_name and kw in query_lower:
            score = max(score, 1.0 + len(kw.split()))

    # Phase 2 — description / category overlap
    entry = TOOL_REGISTRY.get(tool_name, {})
    description = (entry.get("description") or "").lower()
    category = (entry.get("category") or "").lower()

    query_words = set(query_lower.split())
    for word in query_words:
        if len(word) < 3:
            continue
        if word in description:
            score += 0.2
        if word in category:
            score += 0.1

    return score


# ---------------------------------------------------------------------------
# Helper: build callable kwargs from parameters dict + registry defaults
# ---------------------------------------------------------------------------

def _build_kwargs(tool_name: str, parameters: dict | None) -> dict[str, Any]:
    """
    Merge caller-supplied `parameters` with registry defaults.

    Parameters with type 'callable' (e.g. `f` in rk4_method) are skipped
    unless the caller provides a real callable — those functions cannot be
    driven from the HTTP layer and will use the tool's built-in wrapper.
    """
    params_in = parameters or {}
    schema = TOOL_REGISTRY.get(tool_name, {}).get("parameters", {})

    kwargs: dict[str, Any] = {}
    for param_name, meta in schema.items():
        if param_name in params_in:
            kwargs[param_name] = params_in[param_name]
        elif "default" in meta:
            kwargs[param_name] = meta["default"]
        # params with no default and no caller value are omitted —
        # the function will raise if it truly requires them.
    return kwargs


# ---------------------------------------------------------------------------
# Helper: format a PhysicsResult into the agent response dict
# ---------------------------------------------------------------------------

def _format_result(result) -> dict[str, Any]:
    """Convert a PhysicsResult into the standardised agent response dict."""
    full = result.to_dict()
    accuracy = result.accuracy_statement or "No accuracy estimate available."
    summary_parts = [f"Function: {result.function_name}.", accuracy]
    if result.numerical_result is not None:
        summary_parts.append(f"Primary result: {result.numerical_result}.")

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

class PhysicsSimulationAgent:
    """
    Agent that routes natural-language physics questions to the physics_engine
    library.

    Maintains the same async interface as other agents in the platform.
    Uses keyword matching to select the right physics function, then executes
    it inside asyncio.to_thread so the event loop is never blocked.
    """

    async def run(self, query: str, parameters: dict | None = None) -> dict:
        """
        Parse a natural-language physics request and execute the matching
        simulation.

        Args:
            query: Natural language request (e.g. "solve the Schrödinger
                   equation for a harmonic oscillator with omega=5 THz").
            parameters: Optional dict of pre-parsed parameters (bypasses NL
                        parsing for function arguments).

        Returns:
            dict with keys:
                "function_called"     — name of physics function invoked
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
        query_lower = query.lower()

        # --- Select best-matching tool ---
        best_name: str | None = None
        best_score = -1.0

        for tool_name in TOOL_REGISTRY:
            s = _score_tool(query_lower, tool_name)
            if s > best_score:
                best_score = s
                best_name = tool_name

        if best_name is None or best_score == 0.0:
            return {
                "function_called": None,
                "equation": "",
                "result_summary": f"No matching physics function found for query: {query!r}",
                "assumptions": [],
                "plot_path": None,
                "animation_path": None,
                "csv_path": None,
                "numerical_result": None,
                "error_vs_analytical": None,
                "full_result": {},
                "error": "no_match",
            }

        entry = TOOL_REGISTRY[best_name]
        fn = entry.get("callable")

        if fn is None:
            return {
                "function_called": best_name,
                "equation": entry.get("equation", ""),
                "result_summary": f"Tool '{best_name}' is registered but has no callable attached.",
                "assumptions": [],
                "plot_path": None,
                "animation_path": None,
                "csv_path": None,
                "numerical_result": None,
                "error_vs_analytical": None,
                "full_result": {},
                "error": "no_callable",
            }

        kwargs = _build_kwargs(best_name, parameters)

        # --- Execute in thread to avoid blocking the event loop ---
        try:
            result = await asyncio.to_thread(fn, **kwargs)
        except Exception as exc:
            error_resp = {
                "function_called": best_name,
                "equation": entry.get("equation", ""),
                "result_summary": f"Execution error in '{best_name}': {exc}",
                "assumptions": [],
                "plot_path": None,
                "animation_path": None,
                "csv_path": None,
                "numerical_result": None,
                "error_vs_analytical": None,
                "full_result": {},
                "error": str(exc),
            }
            _append_log({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query": query,
                "function": best_name,
                "parameters": kwargs,
                "result_summary": error_resp["result_summary"],
                "plot_path": None,
            })
            return error_resp

        formatted = _format_result(result)

        _append_log({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "function": best_name,
            "parameters": kwargs,
            "result_summary": formatted["result_summary"],
            "plot_path": formatted["plot_path"],
        })

        return formatted
