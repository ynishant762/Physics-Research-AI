"""Scientific Operations Dashboard API (Phase 26)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter

router = APIRouter()

_start_time = time.time()


@router.get("/overview")
async def system_overview() -> Dict[str, Any]:
    """System health overview — CPU, RAM, disk, cache, queue sizes."""
    uptime_s = int(time.time() - _start_time)
    data: Dict[str, Any] = {
        "uptime_seconds": uptime_s,
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import psutil
        data["cpu_percent"] = psutil.cpu_percent(interval=0.1)
        vm = psutil.virtual_memory()
        data["ram_used_gb"] = round(vm.used / 1e9, 2)
        data["ram_total_gb"] = round(vm.total / 1e9, 2)
        data["ram_percent"] = vm.percent
        du = psutil.disk_usage("/")
        data["disk_used_gb"] = round(du.used / 1e9, 2)
        data["disk_total_gb"] = round(du.total / 1e9, 2)
        data["disk_percent"] = du.percent
    except ImportError:
        data["note"] = "psutil not installed; install for system metrics"
    try:
        from cache.manager import get_cache
        data["cache"] = get_cache().stats()
    except Exception:
        pass
    try:
        from monitoring.telemetry import get_metrics
        snapshot = get_metrics().snapshot()
        data["metrics_snapshot"] = snapshot
    except Exception:
        pass
    return data


@router.get("/agents")
async def agent_dashboard() -> Dict[str, Any]:
    """Live performance cards for every agent."""
    agent_names = [
        "ResearchDirector", "SearchAgent", "KnowledgeExtractor",
        "ReportWriter", "Reviewer", "ContradictionAgent",
        "GapDiscovery", "RetrievalReasoning", "StatisticalAnalysis",
        "HypothesisAgent", "ReflectionAgent", "ReaderAgent",
    ]
    cards: List[Dict] = []
    try:
        from monitoring.telemetry import get_metrics
        snapshot = get_metrics().snapshot()
    except Exception:
        snapshot = {}

    for name in agent_names:
        key = name.lower().replace("agent", "").replace("director", "")
        card: Dict[str, Any] = {
            "name": name,
            "state": "idle",
            "requests_processed": 0,
            "success_rate": 1.0,
            "avg_latency_ms": 0.0,
            "avg_confidence": 0.0,
            "health_score": 1.0,
        }
        for metric_key, val in snapshot.items():
            if key in metric_key.lower():
                if "count" in metric_key:
                    card["requests_processed"] = val
                elif "latency" in metric_key:
                    card["avg_latency_ms"] = val
                elif "error" in metric_key:
                    card["state"] = "degraded" if val > 0 else "idle"
        cards.append(card)

    return {"agents": cards, "total": len(cards)}


@router.get("/models")
async def model_analytics() -> Dict[str, Any]:
    """Analytics for every installed local model."""
    try:
        from registry.model_registry import get_registry
        models = get_registry().get_all_models()
        return {
            "models": [m.to_dict() for m in models],
            "total": len(models),
            "healthy": sum(1 for m in models if m.health_status == "healthy"),
        }
    except Exception as exc:
        return {"models": [], "error": str(exc)}


@router.get("/workflow-timeline")
async def workflow_timeline() -> Dict[str, Any]:
    """Recent workflow execution timelines."""
    try:
        from execution.workflow import get_workflow_engine
        workflows = get_workflow_engine().list_workflows()
        return {"workflows": workflows[-20:], "total": len(workflows)}
    except Exception as exc:
        return {"workflows": [], "error": str(exc)}


@router.get("/retrieval")
async def retrieval_dashboard() -> Dict[str, Any]:
    """Retrieval system metrics."""
    data: Dict[str, Any] = {
        "vector_latency_ms": None,
        "bm25_latency_ms": None,
        "hybrid_latency_ms": None,
        "reranker_latency_ms": None,
        "cache_hit_ratio": None,
        "retrieval_failures": 0,
    }
    try:
        from cache.manager import get_cache
        stats = get_cache().stats()
        hits = stats.get("hits", 0)
        total = hits + stats.get("misses", 0)
        data["cache_hit_ratio"] = round(hits / total, 4) if total > 0 else 0.0
        data["cache_stats"] = stats
    except Exception:
        pass
    try:
        from monitoring.telemetry import get_metrics
        snapshot = get_metrics().snapshot()
        for k, v in snapshot.items():
            if "vector" in k and "latency" in k:
                data["vector_latency_ms"] = v
            elif "rerank" in k and "latency" in k:
                data["reranker_latency_ms"] = v
    except Exception:
        pass
    return data


@router.get("/knowledge-graph")
async def knowledge_graph_dashboard() -> Dict[str, Any]:
    """Knowledge graph and ontology statistics."""
    data: Dict[str, Any] = {}
    try:
        from memory.graph_store import GraphStore
        gs = GraphStore()
        stats = await gs.get_stats()
        data["graph_store"] = stats
    except Exception:
        data["graph_store"] = {"note": "unavailable"}
    try:
        from ontology.ontology import get_ontology
        data["ontology"] = get_ontology().stats()
    except Exception:
        data["ontology"] = {"note": "unavailable"}
    return data


@router.get("/continuous-learning")
async def continuous_learning_dashboard() -> Dict[str, Any]:
    """Continuous learning metrics — papers, concepts, hypotheses."""
    data: Dict[str, Any] = {
        "papers_discovered": 0,
        "papers_processed": 0,
        "ocr_queue": 0,
        "failed_ocr": 0,
        "extracted_concepts": 0,
        "extracted_equations": 0,
        "new_hypotheses": 0,
    }
    try:
        from notebook.notebook import get_notebook
        stats = await get_notebook().stats()
        by_type = stats.get("by_type", {})
        data["new_hypotheses"] = by_type.get("hypothesis", 0)
        data["papers_discovered"] = by_type.get("paper", 0)
        data["notebook_total"] = stats.get("total_entries", 0)
    except Exception:
        pass
    return data


@router.get("/self-improvement")
async def self_improvement_dashboard() -> Dict[str, Any]:
    """Self-improvement metrics — weaknesses, routing recommendations."""
    try:
        from improvement.self_assessor import SelfAssessor
        assessor = SelfAssessor()
        snapshot = await assessor.get_snapshot()
        return snapshot
    except Exception:
        pass
    try:
        from feedback.analyzer import FeedbackAnalyzer
        from feedback.collector import get_feedback_collector
        agg = await get_feedback_collector().aggregate()
        recs = FeedbackAnalyzer().analyze(agg)
        return {
            "recommendations": [r.to_dict() for r in recs],
            "feedback_summary": agg,
        }
    except Exception as exc:
        return {"note": "self-improvement data unavailable", "error": str(exc)}


@router.get("/logs")
async def system_logs(
    limit: int = 100,
    agent: Optional[str] = None,
    severity: Optional[str] = None,
) -> Dict[str, Any]:
    """Recent structured log entries from the ring buffer."""
    try:
        from monitoring.log_buffer import get_log_buffer
        logs = get_log_buffer().tail(limit)
        if agent:
            logs = [l for l in logs if agent.lower() in l.get("message", "").lower()]
        if severity:
            logs = [l for l in logs if l.get("level", "").upper() == severity.upper()]
        return {"logs": logs, "count": len(logs)}
    except Exception as exc:
        return {"logs": [], "error": str(exc)}
