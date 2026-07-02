"""Strategy optimizer — syncs performance outcomes back into ProceduralMemory."""

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat
from improvement.performance_tracker import get_tracker

_SUGGEST_SYSTEM = """\
You are a research strategy advisor for a physics AI system.
Given performance statistics per operation and topic, suggest concrete changes
to research strategies to improve outcomes.

Respond ONLY with valid JSON:
{
  "adjustments": [
    {
      "strategy_id": "existing strategy name or 'new_strategy'",
      "action": "increase_weight|decrease_weight|add|modify",
      "rationale": "why this change is recommended",
      "expected_improvement": "what outcome this should improve"
    }
  ],
  "task_type_suggestions": [
    {
      "operation": "explain|verify|exercise|search",
      "current_task_type": "fast|balanced|deep",
      "suggested_task_type": "fast|balanced|deep",
      "reason": "brief reason"
    }
  ]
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


# Map operation names → ProceduralMemory strategy IDs
_OP_TO_STRATEGY = {
    "search":          "breadth_first_survey",
    "verify":          "contradiction_driven",
    "explain":         "review_then_deep_dive",
    "exercise":        "experimental_grounding",
    "literature_review": "breadth_first_survey",
    "curator":         "breadth_first_survey",
}


class StrategyOptimizer:

    def __init__(self):
        self._tracker = get_tracker()

    async def sync_strategy_outcomes(
        self,
        project_id: str = "global",
        since_hours: int = 168,
    ) -> Dict[str, Any]:
        """
        Pull operation success rates from performance_logs and push them
        into ProceduralMemory.mark_outcome() for each mapped strategy.

        Returns a summary of what was updated.
        """
        stats   = await self._tracker.get_stats(project_id=project_id, since_hours=since_hours)
        updated: List[Dict] = []

        try:
            from memory.procedural import ProceduralMemory
            pm = ProceduralMemory(project_id=project_id)
            await pm._ensure_table()
        except Exception as exc:
            logger.warning(f"[improvement] ProceduralMemory unavailable: {exc}")
            return {"updated": [], "error": str(exc)}

        for op_stat in stats.get("operations", []):
            op   = op_stat.get("operation", "")
            sid  = _OP_TO_STRATEGY.get(op)
            if not sid:
                continue

            total    = op_stat.get("total", 0)
            success  = op_stat.get("successes", 0)
            if total < 2:
                continue

            # Fractional outcome: push one synthetic outcome per 5 samples
            # to avoid drowning out cold-start priors
            n_pushes = max(1, total // 5)
            avg_success = (success / total) if total > 0 else 0.5
            try:
                for _ in range(n_pushes):
                    await pm.mark_outcome(sid, success=avg_success >= 0.6)
                updated.append({
                    "strategy":    sid,
                    "operation":   op,
                    "n_samples":   total,
                    "avg_success": round(avg_success, 3),
                    "pushes":      n_pushes,
                })
            except Exception as exc:
                logger.warning(f"[improvement] mark_outcome failed for {sid}: {exc}")

        return {"updated": updated, "since_hours": since_hours}

    async def suggest_adjustments(
        self,
        project_id: str = "global",
        since_hours: int = 168,
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        """Ask the LLM to suggest strategy and task_type adjustments."""
        stats        = await self._tracker.get_stats(project_id=project_id, since_hours=since_hours)
        topic_stats  = await self._tracker.get_topic_stats(project_id=project_id, since_hours=since_hours)
        failures     = await self._tracker.get_recent_failures(n=5, project_id=project_id)

        payload = {
            "operations":   stats.get("operations", [])[:10],
            "weak_topics":  [t for t in topic_stats if t.get("avg_score", 1) < 0.6][:5],
            "recent_failures": failures[:5],
        }

        raw = await ollama_chat(
            [{"role": "user", "content": f"Performance data:\n{json.dumps(payload, indent=2)[:2000]}"}],
            system=_SUGGEST_SYSTEM,
            task_type=task_type,
        )
        return _parse_json(raw, {"adjustments": [], "task_type_suggestions": []})

    async def get_strategy_performance(
        self,
        project_id: str = "global",
    ) -> List[Dict[str, Any]]:
        """Return current strategy stats from ProceduralMemory."""
        try:
            from memory.procedural import ProceduralMemory
            pm = ProceduralMemory(project_id=project_id)
            strategies = await pm.get_all_strategies()
            return [
                {
                    "strategy_id":   s.get("strategy_id"),
                    "name":          s.get("name"),
                    "success_rate":  s.get("success_rate"),
                    "use_count":     s.get("use_count"),
                    "description":   s.get("description"),
                }
                for s in strategies
            ]
        except Exception as exc:
            logger.warning(f"[improvement] strategy fetch failed: {exc}")
            return []


_optimizer: Optional[StrategyOptimizer] = None


def get_optimizer() -> StrategyOptimizer:
    global _optimizer
    if _optimizer is None:
        _optimizer = StrategyOptimizer()
    return _optimizer
