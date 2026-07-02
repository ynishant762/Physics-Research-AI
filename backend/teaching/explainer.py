"""Physics concept explanation engine — multi-level explanations, analogies, Socratic questions."""

import json
import re
from typing import Any, Dict, Optional

from loguru import logger

from cache.manager import get_cache
from utils.llm import ollama_chat

_LEVELS = {"beginner", "intermediate", "advanced", "expert"}

_EXPLAIN_SYSTEM = """\
You are an expert physics educator who excels at explaining complex concepts clearly.
Adapt explanation style and vocabulary to the specified audience level:

  beginner:     No math beyond arithmetic. Use everyday analogies. Define all terms.
  intermediate: High-school physics. Basic algebra and simple equations allowed.
  advanced:     Undergraduate level. Calculus and standard notation expected.
  expert:       Graduate/research level. Be concise and rigorous; assume deep background.

Respond ONLY with valid JSON — no prose outside the object:
{
  "explanation": "main explanation text",
  "key_points": ["point 1", "point 2"],
  "analogy": "one intuitive analogy",
  "common_misconceptions": ["misconception 1"],
  "next_steps": ["concept to explore next"]
}\
"""

_EQUATION_SYSTEM = """\
You are a physics educator specialising in mathematical explanations.
Given a LaTeX equation and optional context, explain it clearly.

Respond ONLY with valid JSON:
{
  "physical_meaning": "what this equation describes",
  "symbols": [{"symbol": "...", "meaning": "...", "unit": "..."}],
  "derivation_hint": "brief hint about how it is derived",
  "applications": ["application 1"],
  "related_equations": ["related equation 1"]
}\
"""

_ANALOGY_SYSTEM = """\
Generate an intuitive, memorable analogy for a physics concept.
Use familiar everyday experiences appropriate for the specified audience.

Respond ONLY with valid JSON:
{
  "analogy": "the analogy text",
  "mapping": [{"physics_element": "...", "analogy_element": "..."}],
  "limitations": "where the analogy breaks down"
}\
"""

_SOCRATIC_SYSTEM = """\
Generate Socratic questions to deepen understanding of a physics concept.
Progress from recall → comprehension → application → analysis → synthesis.

Respond ONLY with valid JSON:
{
  "questions": [
    {"level": "recall|comprehension|application|analysis|synthesis", "question": "..."}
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
    logger.warning("[teaching] Could not parse LLM JSON response")
    return fallback


class PhysicsExplainer:

    def __init__(self):
        self._cache = get_cache().llm_responses  # TTLCache, not CacheManager

    async def explain_concept(
        self,
        concept: str,
        level: str = "intermediate",
        context: Optional[str] = None,
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        level = level.lower() if level.lower() in _LEVELS else "intermediate"
        cache_key = f"explain:{concept.lower()}:{level}"
        hit = await self._cache.get(cache_key)
        if hit:
            return hit

        user_msg = f"Concept: {concept}\nAudience level: {level}"
        if context:
            user_msg += f"\nContext: {context[:500]}"

        raw = await ollama_chat(
            user_msg,
            system=_EXPLAIN_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {
            "explanation": raw,
            "key_points": [],
            "analogy": "",
            "common_misconceptions": [],
            "next_steps": [],
        })
        result["concept"] = concept
        result["level"] = level
        await self._cache.set(cache_key, result, ttl=3600)
        return result

    async def explain_equation(
        self,
        latex: str,
        context: Optional[str] = None,
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        cache_key = f"eq_explain:{hash(latex)}"
        hit = await self._cache.get(cache_key)
        if hit:
            return hit

        user_msg = f"Equation: ${latex}$"
        if context:
            user_msg += f"\nContext: {context[:500]}"

        raw = await ollama_chat(
            user_msg,
            system=_EQUATION_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {
            "physical_meaning": raw,
            "symbols": [],
            "derivation_hint": "",
            "applications": [],
            "related_equations": [],
        })
        result["latex"] = latex
        await self._cache.set(cache_key, result, ttl=3600)
        return result

    async def generate_analogy(
        self,
        concept: str,
        audience: str = "general",
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        raw = await ollama_chat(
            f"Concept: {concept}\nAudience: {audience}",
            system=_ANALOGY_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {"analogy": raw, "mapping": [], "limitations": ""})
        result["concept"] = concept
        return result

    async def socratic_questions(
        self,
        concept: str,
        n: int = 5,
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        n = max(1, min(n, 10))
        raw = await ollama_chat(
            f"Concept: {concept}\nGenerate {n} Socratic questions.",
            system=_SOCRATIC_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {"questions": []})
        result["concept"] = concept
        if "questions" in result:
            result["questions"] = result["questions"][:n]
        return result

    def suggest_simulations(self, concept: str):
        """Return simulation names whose display_name or description mentions the concept."""
        from simulation.registry import get_registry
        kw = concept.lower()
        hits = []
        for spec in get_registry().values():
            haystack = f"{spec.display_name} {spec.description}".lower()
            if kw in haystack or any(kw in tag for tag in [spec.category]):
                hits.append({
                    "name": spec.name,
                    "display_name": spec.display_name,
                    "category": spec.category,
                    "description": spec.description,
                })
        return hits


_explainer: Optional[PhysicsExplainer] = None


def get_explainer() -> PhysicsExplainer:
    global _explainer
    if _explainer is None:
        _explainer = PhysicsExplainer()
    return _explainer
