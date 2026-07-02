"""Concept mapper — prerequisite trees, related concepts, structured learning paths."""

from typing import Any, Dict, Optional

from cache.manager import get_cache
from utils.llm import ollama_chat
from teaching.explainer import _parse_json

_PREREQ_SYSTEM = """\
You are a physics curriculum expert.
For a given concept, identify the prerequisites a student must understand first.
Organise them in tiers (tier 1 = must know before anything else; tier 2 = needed next; …).

Respond ONLY with valid JSON:
{
  "concept": "the concept",
  "prerequisites": [
    {
      "concept": "prerequisite name",
      "tier": 1,
      "importance": "essential|helpful|optional",
      "description": "why this prerequisite matters"
    }
  ],
  "estimated_study_hours": 10,
  "difficulty_level": "beginner|intermediate|advanced|expert"
}\
"""

_RELATED_SYSTEM = """\
You are a physics curriculum expert.
For a given concept, identify closely related concepts the student should also study.

Respond ONLY with valid JSON:
{
  "concept": "the concept",
  "related": [
    {
      "concept": "related concept",
      "relationship": "generalization|specialization|application|analogy|contrast",
      "description": "how they relate"
    }
  ]
}\
"""

_PATH_SYSTEM = """\
You are a physics curriculum designer.
Create a structured, step-by-step learning path to master a goal concept
starting from the student's current level.

Respond ONLY with valid JSON:
{
  "goal": "goal concept",
  "starting_level": "beginner|intermediate|advanced",
  "path": [
    {
      "step": 1,
      "concept": "concept name",
      "description": "what to learn at this step",
      "estimated_hours": 3,
      "resource_types": ["textbook", "video", "exercises", "simulation"],
      "milestone": "what you can do after completing this step"
    }
  ],
  "total_estimated_hours": 30
}\
"""

_TTL_CURRICULUM = 86_400  # 24 h — curriculum structure rarely changes


class ConceptMapper:

    def __init__(self):
        self._cache = get_cache().llm_responses  # TTLCache, not CacheManager

    async def get_prerequisites(
        self,
        concept: str,
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        key = f"prereq:{concept.lower()}"
        hit = await self._cache.get(key)
        if hit:
            return hit

        raw = await ollama_chat(
            f"Physics concept: {concept}",
            system=_PREREQ_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {
            "concept": concept,
            "prerequisites": [],
            "estimated_study_hours": 0,
            "difficulty_level": "intermediate",
        })
        await self._cache.set(key, result, ttl=_TTL_CURRICULUM)
        return result

    async def get_related_concepts(
        self,
        concept: str,
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        key = f"related:{concept.lower()}"
        hit = await self._cache.get(key)
        if hit:
            return hit

        raw = await ollama_chat(
            f"Physics concept: {concept}",
            system=_RELATED_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {"concept": concept, "related": []})
        await self._cache.set(key, result, ttl=_TTL_CURRICULUM)
        return result

    async def build_learning_path(
        self,
        goal_concept: str,
        current_level: str = "beginner",
        task_type: str = "deep",
    ) -> Dict[str, Any]:
        level = current_level.lower()
        if level not in {"beginner", "intermediate", "advanced"}:
            level = "beginner"

        raw = await ollama_chat(
            f"Goal concept: {goal_concept}\nStudent's current level: {level}",
            system=_PATH_SYSTEM,
            task_type=task_type,
        )
        return _parse_json(raw, {
            "goal": goal_concept,
            "starting_level": level,
            "path": [],
            "total_estimated_hours": 0,
        })


_mapper: Optional[ConceptMapper] = None


def get_mapper() -> ConceptMapper:
    global _mapper
    if _mapper is None:
        _mapper = ConceptMapper()
    return _mapper
