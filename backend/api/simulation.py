"""Simulation API — catalog and execution endpoints for physics simulations."""

import asyncio
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from simulation.runner import get_runner, SimulationValidationError

router = APIRouter()


# ── Request / response models ──────────────────────────────────────────────────

class RunRequest(BaseModel):
    params: Dict[str, Any] = {}
    timeout: float = 30.0


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.get("/catalog")
async def list_simulations(
    category: Optional[str] = Query(
        None,
        description="Filter by category: classical | quantum | waves | thermodynamics",
    )
):
    """Return metadata for all available simulations (optionally filtered by category)."""
    runner = get_runner()
    return {"simulations": runner.catalog(category=category)}


@router.get("/catalog/{name}")
async def get_simulation(name: str):
    """Return metadata and parameter schema for a single simulation."""
    runner = get_runner()
    spec = runner.get_spec(name)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Simulation '{name}' not found")
    return spec


@router.post("/run/{name}")
async def run_simulation(name: str, body: RunRequest):
    """
    Execute a simulation with the supplied parameters.

    Returns `{"series": [...], "scalars": {...}, "meta": {...}}`.
    Unknown parameter keys are ignored; missing keys use defaults.
    """
    runner = get_runner()

    # Quick existence check before spinning up a thread
    if runner.get_spec(name) is None:
        raise HTTPException(status_code=404, detail=f"Simulation '{name}' not found")

    if body.timeout <= 0 or body.timeout > 120:
        raise HTTPException(
            status_code=422,
            detail="timeout must be between 0 and 120 seconds",
        )

    try:
        result = await runner.run(name, body.params, timeout=body.timeout)
    except SimulationValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Simulation '{name}' exceeded timeout of {body.timeout}s",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Simulation error: {exc}")

    return result
