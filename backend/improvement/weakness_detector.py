"""Weakness detector — mines performance logs and episodic memory to find knowledge gaps."""

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat
from improvement.performance_tracker import get_tracker

_GAP_SYSTEM = """\
You are a research AI analyst reviewing a physics research assistant's performance data.
Identify specific weaknesses, knowledge gaps, and improvement opportunities from the data.

Respond ONLY with valid JSON:
{
  "weaknesses": [
    {
      "area": "short label",
      "description": "what the system struggles with",
      "evidence": "the data supporting this finding",
      "severity": "high|medium|low",
      "suggested_action": "concrete improvement step"
    }
  ],
  "strengths": ["strength 1", "strength 2"],
  "priority_improvement": "the single most impactful thing to fix"
}\
"""

_LOW_SCORE_THRESHOLD = 0.55
_MIN_SAMPLES = 2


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


class WeaknessDetector:

    def __init__(self):
        self._tracker = get_tracker()

    async def find_weak_topics(
        self,
        project_id: str = "global",
        since_hours: int = 168,
        score_threshold: float = _LOW_SCORE_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """Return topics where avg_score is below threshold (sorted worst-first)."""
        all_topics = await self._tracker.get_topic_stats(
            project_id=project_id,
            since_hours=since_hours,
            min_samples=_MIN_SAMPLES,
        )
        weak = [
            t for t in all_topics
            if t.get("avg_score") is not None and t["avg_score"] < score_threshold
        ]
        return sorted(weak, key=lambda t: t.get("avg_score", 1.0))

    async def find_failing_operations(
        self,
        project_id: str = "global",
        since_hours: int = 168,
        success_threshold: float = 0.60,
    ) -> List[Dict[str, Any]]:
        """Return operations with success_rate below threshold."""
        stats = await self._tracker.get_stats(
            project_id=project_id, since_hours=since_hours
        )
        failing = [
            op for op in stats.get("operations", [])
            if op.get("success_rate", 1.0) < success_threshold
               and op.get("total", 0) >= _MIN_SAMPLES
        ]
        return sorted(failing, key=lambda o: o.get("success_rate", 1.0))

    async def find_episodic_gaps(
        self,
        project_id: str = "global",
        limit: int = 50,
    ) -> List[str]:
        """
        Scan EpisodicMemory for low-confidence events and return the
        associated topics as candidate knowledge gaps.
        """
        gaps: List[str] = []
        try:
            from db.database import AsyncSessionLocal
            from sqlalchemy import text as sa_text
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text("""
                        SELECT DISTINCT
                            payload->>'query'   AS topic
                        FROM episodic_memories
                        WHERE project_id = :pid
                          AND event_type IN ('search', 'paper_gap', 'knowledge_gap')
                          AND payload->>'result_count' = '0'
                        ORDER BY topic
                        LIMIT :lim
                    """),
                    {"pid": project_id, "lim": limit},
                )).fetchall()
                gaps = [r[0] for r in rows if r[0]]
        except Exception as exc:
            logger.warning(f"[improvement] episodic gap scan failed: {exc}")
        return gaps

    async def analyze_gaps(
        self,
        project_id: str = "global",
        since_hours: int = 168,
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        """
        Combine weak topics, failing operations, and episodic gaps into an
        LLM-synthesized weakness report.
        """
        weak_topics   = await self.find_weak_topics(project_id=project_id, since_hours=since_hours)
        failing_ops   = await self.find_failing_operations(project_id=project_id, since_hours=since_hours)
        episodic_gaps = await self.find_episodic_gaps(project_id=project_id)
        failures      = await self._tracker.get_recent_failures(n=10, project_id=project_id)

        payload = {
            "weak_topics":    weak_topics[:10],
            "failing_ops":    failing_ops[:10],
            "knowledge_gaps": episodic_gaps[:10],
            "recent_failures": failures[:10],
        }

        raw = await ollama_chat(
            [{"role": "user", "content": f"Performance data:\n{json.dumps(payload, indent=2)[:2500]}"}],
            system=_GAP_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {
            "weaknesses": [],
            "strengths": [],
            "priority_improvement": "Insufficient data for analysis",
        })
        result["raw_data"] = payload
        return result


_detector: Optional[WeaknessDetector] = None


def get_detector() -> WeaknessDetector:
    global _detector
    if _detector is None:
        _detector = WeaknessDetector()
    return _detector
