"""Self-assessor — generates a comprehensive capability report using all improvement data."""

import json
import re
from typing import Any, Dict, Optional

from loguru import logger
from utils.llm import ollama_chat
from improvement.performance_tracker import get_tracker
from improvement.weakness_detector import get_detector
from improvement.strategy_optimizer import get_optimizer

_REPORT_SYSTEM = """\
You are a senior AI systems analyst writing a self-assessment report for a physics research AI.
Using the provided performance data, weaknesses analysis, and strategy effectiveness,
produce a comprehensive assessment.

Be specific and honest — do not sugarcoat poor performance.
Provide concrete, actionable recommendations.

Respond ONLY with valid JSON:
{
  "overall_score": 0.75,
  "grade": "A|B|C|D|F",
  "executive_summary": "2-3 sentence overall assessment",
  "capability_profile": {
    "literature_search": {"score": 0.8, "notes": "..."},
    "concept_explanation": {"score": 0.7, "notes": "..."},
    "verification": {"score": 0.6, "notes": "..."},
    "exercise_generation": {"score": 0.75, "notes": "..."},
    "simulation": {"score": 0.9, "notes": "..."}
  },
  "top_strengths": ["strength 1", "strength 2", "strength 3"],
  "critical_weaknesses": ["weakness 1", "weakness 2"],
  "knowledge_gaps": ["gap 1", "gap 2"],
  "recommendations": [
    {
      "priority": "high|medium|low",
      "action": "concrete action",
      "expected_impact": "what improves"
    }
  ],
  "trend": "improving|stable|declining|insufficient_data"
}\
"""


def _parse_json(raw: str, fallback: Dict) -> Dict:
    text = raw.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    try:
        return json.loads(text.strip())
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return fallback


class SelfAssessor:

    def __init__(self):
        self._tracker   = get_tracker()
        self._detector  = get_detector()
        self._optimizer = get_optimizer()

    async def generate_report(
        self,
        project_id: str = "global",
        since_hours: int = 168,
        task_type: str = "deep",
    ) -> Dict[str, Any]:
        """
        Collect all performance signals and produce a comprehensive
        self-assessment report via LLM synthesis.
        """
        import asyncio

        # Gather data concurrently
        perf_stats_task  = asyncio.create_task(
            self._tracker.get_stats(project_id=project_id, since_hours=since_hours)
        )
        topic_stats_task = asyncio.create_task(
            self._tracker.get_topic_stats(project_id=project_id, since_hours=since_hours)
        )
        weaknesses_task  = asyncio.create_task(
            self._detector.analyze_gaps(project_id=project_id, since_hours=since_hours, task_type="fast")
        )
        strategies_task  = asyncio.create_task(
            self._optimizer.get_strategy_performance(project_id=project_id)
        )

        perf_stats, topic_stats, weaknesses, strategies = await asyncio.gather(
            perf_stats_task, topic_stats_task, weaknesses_task, strategies_task,
            return_exceptions=True,
        )

        def _safe(val, default):
            return default if isinstance(val, Exception) else val

        payload = {
            "performance_by_operation": _safe(perf_stats, {}).get("operations", [])[:10],
            "weak_topics":             _safe(topic_stats, [])[:10],
            "weaknesses_analysis":     _safe(weaknesses, {}),
            "strategy_performance":    _safe(strategies, [])[:8],
            "since_hours":             since_hours,
            "project_id":              project_id,
        }

        raw = await ollama_chat(
            [{"role": "user", "content": f"Assessment data:\n{json.dumps(payload, indent=2)[:3000]}"}],
            system=_REPORT_SYSTEM,
            task_type=task_type,
        )
        report = _parse_json(raw, {
            "overall_score": 0.0,
            "grade": "F",
            "executive_summary": "Insufficient data for assessment.",
            "capability_profile": {},
            "top_strengths": [],
            "critical_weaknesses": [],
            "knowledge_gaps": [],
            "recommendations": [],
            "trend": "insufficient_data",
        })
        report["raw_data"] = payload
        report["since_hours"] = since_hours
        return report

    async def get_capability_snapshot(
        self,
        project_id: str = "global",
        since_hours: int = 72,
    ) -> Dict[str, Any]:
        """
        Lightweight snapshot — operation success rates only, no LLM call.
        Suitable for dashboards that poll frequently.
        """
        stats    = await self._tracker.get_stats(project_id=project_id, since_hours=since_hours)
        failures = await self._tracker.get_recent_failures(n=5, project_id=project_id)

        ops = stats.get("operations", [])
        overall = (
            sum(o["success_rate"] for o in ops) / len(ops) if ops else None
        )

        return {
            "overall_success_rate": round(overall, 3) if overall is not None else None,
            "operations": ops,
            "recent_failures_count": len(failures),
            "since_hours": since_hours,
        }


_assessor: Optional[SelfAssessor] = None


def get_assessor() -> SelfAssessor:
    global _assessor
    if _assessor is None:
        _assessor = SelfAssessor()
    return _assessor
