"""
Physics Engine API — FastAPI router exposing the physics_engine TOOL_REGISTRY
and its agent bridge over HTTP.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the monorepo root is on sys.path before any physics_engine imports.
_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agents.physics_simulation_agent import PhysicsSimulationAgent
from agents.math_solver_agent import MathSolverAgent

# Importing all physics_engine sub-packages populates TOOL_REGISTRY.
import physics_engine.numerical_methods      # noqa: F401
import physics_engine.simulations            # noqa: F401
import physics_engine.computational_physics  # noqa: F401

for _adv in ("gravity", "electromagnetics", "quantum_computing"):
    try:
        import importlib as _il
        _il.import_module(f"physics_engine.advanced.{_adv}")
    except Exception:
        pass

from physics_engine._registry import TOOL_REGISTRY, registry_manifest  # noqa: E402

router = APIRouter(prefix="/physics", tags=["physics"])

# Singletons — lightweight, stateless agents.
_sim_agent = PhysicsSimulationAgent()
_math_agent = MathSolverAgent()


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class SimulationRequest(BaseModel):
    query: str
    parameters: dict = {}


class MathRequest(BaseModel):
    equation_type: str
    parameters: dict = {}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/simulate")
async def run_simulation(req: SimulationRequest) -> dict:
    """
    Run a physics simulation from a natural-language query.

    The agent scores every registered tool against `query` using keyword
    matching and executes the best match with the supplied `parameters`.
    Returns a structured result dict including governing equation, plot paths,
    and numerical outputs.
    """
    if not req.query.strip():
        raise HTTPException(status_code=422, detail="'query' must not be empty.")

    result = await _sim_agent.run(req.query, req.parameters or None)

    if result.get("error") == "no_match":
        raise HTTPException(
            status_code=422,
            detail=f"No matching physics function found for query: {req.query!r}",
        )

    # Surface execution errors as 422 so clients get a meaningful message.
    if "error" in result and result.get("function_called") is not None:
        raise HTTPException(status_code=422, detail=result["result_summary"])

    return result


@router.post("/solve")
async def solve_math(req: MathRequest) -> dict:
    """
    Solve a mathematical equation.

    `equation_type` must be one of:
        'ode' | 'root' | 'eigenvalue' | 'integral' | 'linear_system'

    Supply solver-specific parameters in `parameters`.  An optional
    `parameters["method"]` key selects a non-default solver within the
    equation type family.
    """
    if not req.equation_type.strip():
        raise HTTPException(status_code=422, detail="'equation_type' must not be empty.")

    result = await _math_agent.solve(req.equation_type, req.parameters or None)

    if result.get("error") == "unknown_equation_type":
        raise HTTPException(status_code=422, detail=result["result_summary"])

    if result.get("error") == "invalid_method":
        raise HTTPException(status_code=422, detail=result["result_summary"])

    if result.get("error") == "tool_not_found":
        raise HTTPException(
            status_code=404,
            detail=result["result_summary"],
        )

    if "error" in result and result.get("function_called") is not None:
        raise HTTPException(status_code=422, detail=result["result_summary"])

    return result


@router.get("/tools")
async def list_tools() -> list:
    """
    Return the full TOOL_REGISTRY manifest (no callables — JSON-serialisable).

    Each entry contains: name, description, equation (LaTeX), category,
    parameters schema, and returns description.
    """
    return registry_manifest()


@router.get("/tools/{name}")
async def get_tool(name: str) -> dict:
    """
    Return the schema for a specific registered tool.

    Raises 404 if the tool name is not in the registry.
    """
    entry = TOOL_REGISTRY.get(name)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Tool '{name}' not found in TOOL_REGISTRY.",
        )
    # Strip non-serialisable callable before returning.
    return {k: v for k, v in entry.items() if k != "callable"}
