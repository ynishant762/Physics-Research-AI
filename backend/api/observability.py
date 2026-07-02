"""Observability API — enhanced metrics, deep health, SLO status, log buffer."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from monitoring.telemetry import get_metrics
from monitoring.slo import evaluate_slos
from monitoring.log_buffer import get_log_buffer
from monitoring.health import deep_health
from cache.manager import get_cache

router = APIRouter()


# ── Metrics ────────────────────────────────────────────────────────────────────

@router.get("/metrics")
async def get_full_metrics():
    """
    Full in-process metrics snapshot: HTTP request durations, LLM latency,
    agent call counts, DB operation stats, WebSocket events, and cache stats.
    All percentiles (p50/p95/p99) are from rolling 1000-observation windows.
    """
    registry = get_metrics()
    cache    = get_cache()
    return {
        "metrics": registry.snapshot(),
        "cache":   cache.stats(),
    }


@router.get("/metrics/summary")
async def metrics_summary():
    """
    Condensed metrics view — only the most operationally relevant numbers.
    Suitable for a dashboard panel that polls every few seconds.
    """
    snap = get_metrics().snapshot()
    histos   = snap.get("histograms", {})
    counters = snap.get("counters", {})

    def _p95(prefix: str) -> Optional[float]:
        for k, v in histos.items():
            if k.startswith(prefix):
                return v.get("p95")
        return None

    def _sum_counters(prefix: str) -> int:
        return sum(v for k, v in counters.items() if k.startswith(prefix))

    return {
        "http": {
            "total_requests":   _sum_counters("http.requests"),
            "total_errors":     _sum_counters("http.errors"),
            "p95_latency_ms":   _p95("http.request_duration_ms"),
        },
        "llm": {
            "total_calls":      _sum_counters("llm.calls"),
            "total_errors":     _sum_counters("llm.errors"),
            "p95_latency_ms":   _p95("llm.duration_ms"),
        },
        "agents": {
            "total_calls":      _sum_counters("agent.calls"),
            "total_errors":     _sum_counters("agent.errors"),
            "p95_latency_ms":   _p95("agent.duration_ms"),
        },
        "db": {
            "total_calls":      _sum_counters("db.calls"),
            "total_errors":     _sum_counters("db.errors"),
            "p95_latency_ms":   _p95("db.duration_ms"),
        },
    }


# ── Health probes ──────────────────────────────────────────────────────────────

@router.get("/health")
async def observability_health(request: Request):
    """
    Deep active-probe health check — makes real I/O calls to every subsystem.
    Slower than GET /api/health (which only reads circuit-breaker state).
    Use this for diagnostics, not load-balancer ping checks.
    """
    app_state = getattr(request.app, "state", None)
    try:
        return await deep_health(app_state=app_state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Health probe failed: {exc}")


# ── SLO status ─────────────────────────────────────────────────────────────────

@router.get("/slo")
async def slo_status():
    """
    Evaluate all defined SLOs against current in-process metric histograms.

    Returns:
    - overall: green | amber | red
    - slos_met / slos_violated counts
    - violations: list of breached SLOs with current vs threshold
    - all_slos: full per-SLO status for audit
    """
    return evaluate_slos()


# ── Log buffer ─────────────────────────────────────────────────────────────────

@router.get("/logs")
async def recent_logs(
    n: int = Query(100, ge=1, le=500, description="Number of recent log entries to return"),
    level: Optional[str] = Query(None, description="Filter by level: DEBUG, INFO, WARNING, ERROR"),
):
    """
    Return recent structured log entries from the in-memory ring buffer.
    The buffer holds the last 500 entries. Each entry includes timestamp,
    level, module, function, line, message, and request_id for correlation.
    """
    buf = get_log_buffer()
    entries = buf.recent(n=n, level=level)
    return {
        "total_buffered": len(buf),
        "returned":       len(entries),
        "logs":           entries,
    }


# ── Dashboard ──────────────────────────────────────────────────────────────────

@router.get("/dashboard")
async def observability_dashboard(request: Request):
    """
    Single endpoint that aggregates metrics summary, SLO status, recent errors,
    and cache stats — everything a monitoring dashboard needs in one call.
    Does NOT run active probes (use /observability/health for that).
    """
    import asyncio

    snap      = get_metrics().snapshot()
    histos    = snap.get("histograms", {})
    counters  = snap.get("counters", {})
    buf       = get_log_buffer()

    def _p95(prefix: str) -> Optional[float]:
        for k, v in histos.items():
            if k.startswith(prefix):
                return v.get("p95")
        return None

    def _sum(prefix: str) -> int:
        return sum(v for k, v in counters.items() if k.startswith(prefix))

    slo_status = evaluate_slos()
    recent_errors = buf.recent(n=20, level="ERROR")

    return {
        "slo": {
            "overall":       slo_status["overall"],
            "violations":    len(slo_status["violations"]),
            "slos_met":      slo_status["slos_met"],
        },
        "http": {
            "requests":     _sum("http.requests"),
            "errors":       _sum("http.errors"),
            "p95_ms":       _p95("http.request_duration_ms"),
        },
        "llm": {
            "calls":        _sum("llm.calls"),
            "errors":       _sum("llm.errors"),
            "p95_ms":       _p95("llm.duration_ms"),
        },
        "agents": {
            "calls":        _sum("agent.calls"),
            "errors":       _sum("agent.errors"),
        },
        "cache":    get_cache().stats(),
        "recent_errors": recent_errors[:10],
        "log_buffer_size": len(buf),
    }
