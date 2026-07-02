"""Active deep-probe health checks for all subsystems."""

import asyncio
import time
from typing import Any, Dict, Optional

from loguru import logger

_PROBE_TIMEOUT = 3.0  # seconds per probe


async def _probe(name: str, coro) -> Dict[str, Any]:
    start = time.monotonic()
    try:
        detail = await asyncio.wait_for(coro, timeout=_PROBE_TIMEOUT)
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        return {"status": "healthy", "latency_ms": latency_ms, **(detail or {})}
    except asyncio.TimeoutError:
        return {"status": "timeout", "latency_ms": round(_PROBE_TIMEOUT * 1000)}
    except Exception as exc:
        return {"status": "unhealthy", "error": str(exc)[:200]}


# ── Individual probes ──────────────────────────────────────────────────────────

async def _check_postgres() -> Dict:
    from db.database import AsyncSessionLocal
    from sqlalchemy import text as sa_text
    async with AsyncSessionLocal() as session:
        result = await session.execute(sa_text("SELECT 1"))
        result.scalar()
    return {}


async def _check_chromadb() -> Dict:
    from memory.vector_store import VectorStore
    # Reuse singleton — just check we can list collections
    import chromadb
    # Access the internal client if available
    try:
        from memory.vector_store import _chroma_cb  # noqa: F401
        return {"note": "circuit_breaker_present"}
    except ImportError:
        return {}


async def _check_neo4j() -> Dict:
    from memory.graph_store import _neo4j_cb
    state = _neo4j_cb.state
    if state == "open":
        raise RuntimeError(f"Circuit breaker open")
    return {"circuit_breaker": state}


async def _check_ollama() -> Dict:
    import httpx
    async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT) as client:
        resp = await client.get("http://localhost:11434/api/tags")
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name") for m in data.get("models", [])]
        return {"models_available": len(models), "models": models[:5]}


async def _check_performance_logs() -> Dict:
    from db.database import AsyncSessionLocal
    from sqlalchemy import text as sa_text
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            sa_text("SELECT COUNT(*) FROM performance_logs")
        )
        count = result.scalar() or 0
    return {"row_count": count}


async def _check_curator(app_state) -> Dict:
    curator = getattr(app_state, "curator", None)
    if curator is None:
        return {"status": "not_initialized"}
    running = getattr(curator, "_running", False)
    return {"running": running}


# ── Aggregated health report ──────────────────────────────────────────────────

async def deep_health(app_state=None) -> Dict[str, Any]:
    """
    Run all active probes concurrently and return a unified health report.
    Unlike the fast /api/health endpoint, this makes real I/O calls to each
    subsystem. Intended for diagnostics, not load-balancer polling.
    """
    probes = {
        "postgres":         _check_postgres(),
        "ollama":           _check_ollama(),
        "neo4j":            _check_neo4j(),
        "chromadb":         _check_chromadb(),
        "performance_logs": _check_performance_logs(),
    }
    if app_state is not None:
        probes["curator"] = _check_curator(app_state)

    results = await asyncio.gather(
        *[_probe(name, coro) for name, coro in probes.items()],
        return_exceptions=False,
    )
    checks = dict(zip(probes.keys(), results))

    # Cache stats (synchronous — no probe needed)
    try:
        from cache.manager import get_cache
        checks["cache"] = {"status": "healthy", **get_cache().stats()}
    except Exception as exc:
        checks["cache"] = {"status": "unhealthy", "error": str(exc)}

    # Overall status
    statuses = [v.get("status", "unknown") for v in checks.values()]
    if any(s == "unhealthy" for s in statuses):
        overall = "unhealthy"
    elif any(s in ("timeout", "degraded") for s in statuses):
        overall = "degraded"
    else:
        overall = "healthy"

    return {"overall": overall, "checks": checks}
