"""Report generator — aggregates system data into exportable reports (Phase 27)."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from loguru import logger

from reporting.types import ExportFormat, ReportConfig, ReportPeriod, ReportSection, ReportType

# In-memory report history (last 50)
_report_history: List[Dict[str, Any]] = []


class ReportGenerator:
    """Generates structured reports from all available system data."""

    def _date_range(self, config: ReportConfig):
        now = datetime.now(timezone.utc)
        if config.period == ReportPeriod.DAILY:
            date_from = (now - timedelta(days=1)).isoformat()
            date_to = now.isoformat()
        elif config.period == ReportPeriod.WEEKLY:
            date_from = (now - timedelta(weeks=1)).isoformat()
            date_to = now.isoformat()
        elif config.period == ReportPeriod.MONTHLY:
            date_from = (now - timedelta(days=30)).isoformat()
            date_to = now.isoformat()
        else:
            date_from = config.date_from or (now - timedelta(weeks=1)).isoformat()
            date_to = config.date_to or now.isoformat()
        return date_from, date_to

    async def generate(self, config: ReportConfig) -> Dict[str, Any]:
        date_from, date_to = self._date_range(config)
        generators = {
            ReportType.AGENT_PERFORMANCE: self._agent_performance,
            ReportType.MODEL_PERFORMANCE: self._model_performance,
            ReportType.BENCHMARK_RESULTS: self._benchmark_results,
            ReportType.RETRIEVAL_METRICS: self._retrieval_metrics,
            ReportType.KNOWLEDGE_GROWTH: self._knowledge_growth,
            ReportType.SYSTEM_UTILIZATION: self._system_utilization,
            ReportType.FAILURE_ANALYSIS: self._failure_analysis,
            ReportType.USER_FEEDBACK: self._user_feedback,
            ReportType.LEARNING_PROGRESS: self._learning_progress,
        }
        fn = generators.get(config.report_type, self._agent_performance)
        sections = await fn(date_from, date_to)

        report = {
            "report_type": config.report_type.value,
            "period": config.period.value,
            "date_from": date_from,
            "date_to": date_to,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sections": [s.to_dict() for s in sections],
            "section_count": len(sections),
        }
        _report_history.append({"generated_at": report["generated_at"], "report_type": config.report_type.value})
        if len(_report_history) > 50:
            _report_history.pop(0)
        return report

    async def _agent_performance(self, date_from: str, date_to: str) -> List[ReportSection]:
        agents = [
            "ResearchDirector", "SearchAgent", "KnowledgeExtractor",
            "ReportWriter", "Reviewer", "ContradictionAgent", "GapDiscovery",
        ]
        rows = [
            {
                "agent": a,
                "requests": 0,
                "success_rate": 1.0,
                "avg_latency_ms": 0.0,
                "avg_confidence": 0.0,
            }
            for a in agents
        ]
        try:
            from monitoring.telemetry import get_metrics
            snapshot = get_metrics().snapshot()
            for row in rows:
                key = row["agent"].lower()
                for k, v in snapshot.items():
                    if key in k.lower():
                        if "count" in k:
                            row["requests"] = v
                        elif "latency" in k:
                            row["avg_latency_ms"] = v
        except Exception:
            pass

        return [ReportSection(
            title="Agent Performance",
            data=rows,
            summary={
                "total_agents": len(agents),
                "date_range": f"{date_from[:10]} to {date_to[:10]}",
            },
        )]

    async def _model_performance(self, date_from: str, date_to: str) -> List[ReportSection]:
        rows = []
        try:
            from registry.model_registry import get_registry
            models = get_registry().get_all_models()
            for m in models:
                d = m.to_dict()
                rows.append({
                    "model": d.get("name", ""),
                    "health_status": d.get("health_status", "unknown"),
                    "avg_latency_ms": d.get("avg_latency_ms", 0),
                    "avg_tokens_per_sec": d.get("avg_tokens_per_sec", 0),
                    "parameter_count_b": d.get("parameter_count_b", 0),
                    "benchmark_count": len(d.get("benchmark_history", [])),
                })
        except Exception:
            rows = [{"model": "N/A", "health_status": "unknown", "note": "registry unavailable"}]

        return [ReportSection(
            title="Model Performance",
            data=rows,
            summary={"model_count": len(rows)},
        )]

    async def _benchmark_results(self, date_from: str, date_to: str) -> List[ReportSection]:
        from evaluation.benchmark import BenchmarkCategory
        rows = [{"category": c.value, "avg_score": "N/A", "pass_rate": "N/A"} for c in BenchmarkCategory]
        return [ReportSection(
            title="Benchmark Results",
            data=rows,
            summary={"categories": len(rows), "note": "Run POST /api/evaluation/run to populate"},
        )]

    async def _retrieval_metrics(self, date_from: str, date_to: str) -> List[ReportSection]:
        rows = [
            {"metric": "Vector Latency (ms)", "value": "N/A"},
            {"metric": "BM25 Latency (ms)", "value": "N/A"},
            {"metric": "Hybrid Latency (ms)", "value": "N/A"},
            {"metric": "Reranker Latency (ms)", "value": "N/A"},
            {"metric": "Cache Hit Ratio", "value": "N/A"},
        ]
        try:
            from cache.manager import get_cache
            stats = get_cache().stats()
            for row in rows:
                if "Cache Hit" in row["metric"]:
                    hits = stats.get("hits", 0)
                    total = stats.get("hits", 0) + stats.get("misses", 0)
                    row["value"] = f"{hits/total:.1%}" if total else "N/A"
        except Exception:
            pass

        return [ReportSection(title="Retrieval Metrics", data=rows)]

    async def _knowledge_growth(self, date_from: str, date_to: str) -> List[ReportSection]:
        rows = []
        try:
            from ontology.ontology import get_ontology
            stats = get_ontology().stats()
            rows = [
                {"metric": "Total Ontology Nodes", "value": stats.get("total_nodes", 0)},
                {"metric": "Total Ontology Relations", "value": stats.get("total_relations", 0)},
            ]
        except Exception:
            pass
        rows += [
            {"metric": "Papers Indexed", "value": "N/A"},
            {"metric": "Concepts Extracted", "value": "N/A"},
            {"metric": "Hypotheses Generated", "value": "N/A"},
        ]
        return [ReportSection(title="Knowledge Growth", data=rows)]

    async def _system_utilization(self, date_from: str, date_to: str) -> List[ReportSection]:
        rows = []
        try:
            import psutil
            rows = [
                {"metric": "CPU Usage %", "value": psutil.cpu_percent()},
                {"metric": "RAM Usage %", "value": psutil.virtual_memory().percent},
                {"metric": "RAM Used GB", "value": round(psutil.virtual_memory().used / 1e9, 2)},
                {"metric": "Disk Usage %", "value": psutil.disk_usage("/").percent},
            ]
        except ImportError:
            rows = [{"metric": "System metrics", "value": "psutil not installed"}]
        return [ReportSection(title="System Utilization", data=rows)]

    async def _failure_analysis(self, date_from: str, date_to: str) -> List[ReportSection]:
        rows = [
            {"agent": "N/A", "failure_count": 0, "most_common_error": "N/A", "note": "Integrate with monitoring"},
        ]
        return [ReportSection(title="Failure Analysis", data=rows)]

    async def _user_feedback(self, date_from: str, date_to: str) -> List[ReportSection]:
        try:
            from feedback.collector import get_feedback_collector
            aggregated = await get_feedback_collector().aggregate()
            rows = [
                {"metric": k, "value": v}
                for k, v in aggregated.items()
            ]
        except Exception:
            rows = [{"metric": "feedback", "value": "No feedback recorded yet"}]
        return [ReportSection(title="User Feedback", data=rows)]

    async def _learning_progress(self, date_from: str, date_to: str) -> List[ReportSection]:
        rows = [
            {"metric": "Papers Discovered", "value": "N/A"},
            {"metric": "Papers Processed", "value": "N/A"},
            {"metric": "Equations Extracted", "value": "N/A"},
            {"metric": "New Hypotheses", "value": "N/A"},
            {"metric": "Ontology Nodes Added", "value": "N/A"},
        ]
        return [ReportSection(title="Learning Progress", data=rows)]

    def export_csv(self, report_data: Dict[str, Any]) -> bytes:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["report_type", "period", "generated_at"])
        writer.writerow([
            report_data.get("report_type", ""),
            report_data.get("period", ""),
            report_data.get("generated_at", ""),
        ])
        writer.writerow([])
        for section in report_data.get("sections", []):
            writer.writerow([f"## {section.get('title', '')}"])
            rows = section.get("data", [])
            if rows:
                writer.writerow(list(rows[0].keys()))
                for row in rows:
                    writer.writerow(list(row.values()))
            writer.writerow([])
        return output.getvalue().encode("utf-8")

    def export_json(self, report_data: Dict[str, Any]) -> bytes:
        return json.dumps(report_data, indent=2, default=str).encode("utf-8")

    def export_markdown(self, report_data: Dict[str, Any]) -> bytes:
        lines = [
            f"# {report_data.get('report_type', 'Report').replace('_', ' ').title()}",
            f"",
            f"**Period:** {report_data.get('period', '')}  ",
            f"**From:** {report_data.get('date_from', '')[:10]}  ",
            f"**To:** {report_data.get('date_to', '')[:10]}  ",
            f"**Generated:** {report_data.get('generated_at', '')[:19]}  ",
            f"",
        ]
        for section in report_data.get("sections", []):
            lines.append(f"## {section.get('title', '')}")
            rows = section.get("data", [])
            if rows:
                headers = list(rows[0].keys())
                lines.append("| " + " | ".join(str(h) for h in headers) + " |")
                lines.append("| " + " | ".join("---" for _ in headers) + " |")
                for row in rows:
                    lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
            summary = section.get("summary", {})
            if summary:
                lines.append("")
                lines.append("**Summary:** " + ", ".join(f"{k}={v}" for k, v in summary.items()))
            lines.append("")
        return "\n".join(lines).encode("utf-8")


_generator: Optional[ReportGenerator] = None


def get_report_generator() -> ReportGenerator:
    global _generator
    if _generator is None:
        _generator = ReportGenerator()
    return _generator
