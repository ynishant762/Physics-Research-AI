"""Registry API — model discovery, capability routing, metadata inspection, benchmarks."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel, Field

from registry.capability import ModelCapability
from registry.model_registry import BenchmarkEntry, get_registry

router = APIRouter()


# ── Request models ─────────────────────────────────────────────────────────────

class BenchmarkRequest(BaseModel):
    model:       str   = Field(..., min_length=1, max_length=200)
    benchmark:   str   = Field(..., min_length=1, max_length=100)
    score:       float = Field(..., ge=0.0, le=1.0)
    latency_ms:  float = Field(..., ge=0.0)
    task_type:   str   = Field("", max_length=100)


class HealthUpdateRequest(BaseModel):
    model:   str  = Field(..., min_length=1, max_length=200)
    healthy: bool


# ── Helpers ────────────────────────────────────────────────────────────────────

def _parse_capability(name: str) -> ModelCapability:
    try:
        return ModelCapability(name)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown capability {name!r}. Valid: {[c.value for c in ModelCapability]}",
        )


# ── Model endpoints ────────────────────────────────────────────────────────────

@router.get("/models")
async def list_models(
    capability:   Optional[str]  = Query(None, description="Filter by capability value"),
    healthy_only: bool           = Query(False, description="Return only healthy models"),
) -> Dict[str, Any]:
    """List all registered models with full metadata."""
    reg    = get_registry()
    models = reg.get_healthy_models() if healthy_only else reg.get_all_models()
    if capability:
        cap    = _parse_capability(capability)
        models = [m for m in models if cap in m.capabilities]
    return {"models": [m.to_dict() for m in models], "total": len(models)}


@router.get("/models/{name:path}")
async def get_model(name: str) -> Dict[str, Any]:
    """Retrieve full metadata for a specific model."""
    meta = get_registry().get_model(name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Model {name!r} not found in registry")
    return meta.to_dict()


# ── Capability endpoints ───────────────────────────────────────────────────────

@router.get("/capabilities")
async def list_capabilities() -> Dict[str, Any]:
    """Return the full capability → model routing map."""
    reg = get_registry()
    return {
        "capability_map":     reg.capability_map(),
        "all_capabilities":   [c.value for c in ModelCapability],
        "uncovered":          reg.status()["uncovered_capabilities"],
    }


@router.get("/capabilities/{capability}")
async def get_capability_model(capability: str) -> Dict[str, Any]:
    """Return the model currently assigned to a capability."""
    cap   = _parse_capability(capability)
    reg   = get_registry()
    model = reg.get_model_for_capability(cap)
    meta  = reg.get_model(model)
    return {
        "capability": capability,
        "model":      model,
        "metadata":   meta.to_dict() if meta else None,
    }


@router.post("/capabilities/resolve")
async def resolve_capabilities(capabilities: List[str]) -> Dict[str, Any]:
    """
    Batch-resolve a list of capability names to their assigned models.
    Useful for agents that need multiple capabilities in one call.
    """
    reg    = get_registry()
    result = {}
    errors = []
    for c in capabilities:
        try:
            cap         = ModelCapability(c)
            result[c]   = reg.get_model_for_capability(cap)
        except ValueError:
            errors.append(c)
    return {"resolved": result, "unknown_capabilities": errors}


# ── Registry management ────────────────────────────────────────────────────────

@router.post("/refresh")
async def refresh_registry(background_tasks: BackgroundTasks) -> Dict[str, str]:
    """
    Trigger a background re-discovery of all Ollama models.
    Returns immediately; the refresh runs in the background (~5-30 s for large model lists).
    """
    background_tasks.add_task(get_registry().refresh)
    return {"status": "refresh_started", "message": "Registry refresh running in background"}


@router.get("/status")
async def registry_status() -> Dict[str, Any]:
    """Return a health summary of the registry."""
    return get_registry().status()


# ── Benchmark endpoints ────────────────────────────────────────────────────────

@router.post("/benchmark")
async def record_benchmark(body: BenchmarkRequest) -> Dict[str, str]:
    """Store a benchmark result for a model in the registry's history."""
    reg = get_registry()
    if reg.get_model(body.model) is None:
        raise HTTPException(status_code=404, detail=f"Model {body.model!r} not in registry")
    entry = BenchmarkEntry(
        timestamp  = datetime.now(timezone.utc).isoformat(),
        benchmark  = body.benchmark,
        score      = body.score,
        latency_ms = body.latency_ms,
        task_type  = body.task_type,
    )
    reg.add_benchmark(body.model, entry)
    return {"status": "recorded", "model": body.model, "benchmark": body.benchmark}


@router.get("/benchmark/{name:path}")
async def get_model_benchmarks(name: str) -> Dict[str, Any]:
    """Return benchmark history for a model."""
    meta = get_registry().get_model(name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Model {name!r} not in registry")
    return {
        "model":    name,
        "count":    len(meta.benchmark_history),
        "history":  [
            {
                "timestamp":  b.timestamp,
                "benchmark":  b.benchmark,
                "score":      b.score,
                "latency_ms": b.latency_ms,
                "task_type":  b.task_type,
            }
            for b in meta.benchmark_history
        ],
    }


# ── Health update ──────────────────────────────────────────────────────────────

@router.post("/health")
async def update_model_health(body: HealthUpdateRequest) -> Dict[str, str]:
    """Update the health status of a model (called by monitoring probes)."""
    reg = get_registry()
    if reg.get_model(body.model) is None:
        raise HTTPException(status_code=404, detail=f"Model {body.model!r} not in registry")
    reg.record_health(body.model, body.healthy)
    status = "healthy" if body.healthy else "degraded"
    return {"model": body.model, "health_status": status}
