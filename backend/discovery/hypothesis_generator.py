"""Hypothesis generator — produces novel, testable physics hypotheses from concept pairs and frontiers."""

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat
from world_model.model_store import WorldModelStore, get_store
from world_model.schema import PhysicsHypothesis

_HYPOTHESIS_SYSTEM = """\
You are a creative theoretical physicist generating novel, falsifiable research hypotheses.

A good hypothesis must be:
1. Specific and testable
2. Grounded in known physics but extending it
3. Non-trivial — not already a well-established result
4. Physically plausible

Given two physics concepts and optional context (recent papers, world model relations),
generate a novel hypothesis connecting them.

Respond ONLY with valid JSON:
{
  "title": "short descriptive title",
  "hypothesis": "the full hypothesis statement (2-4 sentences)",
  "key_prediction": "the specific, measurable prediction this makes",
  "experimental_approach": "how one could test this hypothesis",
  "plausibility": 0.6,
  "novelty_score": 0.8,
  "required_tools": ["theory", "experiment", "simulation", "observation"],
  "related_open_questions": ["existing open question this addresses"],
  "domains": ["quantum", "condensed_matter"]
}\
"""

_FRONTIER_HYPOTHESIS_SYSTEM = """\
You are a theoretical physicist specializing in research frontiers.
Given a known open problem or frontier area in physics, generate a specific,
novel hypothesis that could advance the field.

The hypothesis should propose a concrete mechanism, connection, or mathematical structure
that has not been conclusively established.

Respond ONLY with valid JSON:
{
  "title": "short descriptive title",
  "hypothesis": "the full hypothesis (3-5 sentences)",
  "key_prediction": "specific measurable prediction",
  "experimental_approach": "how to test it",
  "plausibility": 0.5,
  "novelty_score": 0.9,
  "domains": ["relevant", "domains"],
  "required_tools": ["theory", "experiment", "simulation"],
  "breakthrough_potential": "what this would mean if confirmed"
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


class HypothesisGenerator:

    def __init__(self, store: Optional[WorldModelStore] = None):
        self._store = store or get_store()

    async def generate(
        self,
        concept_a: str,
        concept_b: str,
        context: str = "",
        task_type: str = "deep",
        save: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate a novel hypothesis connecting two physics concepts.
        Optionally pulls known relations and recent paper context from the world model.
        """
        # Enrich prompt with world model relations for these concepts
        relations_a = await self._store.get_relations(concept=concept_a, limit=5)
        relations_b = await self._store.get_relations(concept=concept_b, limit=5)
        rel_context = "\n".join(
            f"  - {r['from']} → {r['to']} ({r['type']}): {r['description']}"
            for r in (relations_a + relations_b)[:8]
        )

        user_msg = (
            f"Concept A: {concept_a}\n"
            f"Concept B: {concept_b}\n"
            f"\nKnown relations:\n{rel_context or '(none in model)'}\n"
        )
        if context:
            user_msg += f"\nAdditional context:\n{context[:600]}"

        raw = await ollama_chat(
            [{"role": "user", "content": user_msg}],
            system=_HYPOTHESIS_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {
            "title": f"Hypothesis: {concept_a} ↔ {concept_b}",
            "hypothesis": raw[:300],
            "key_prediction": "",
            "experimental_approach": "",
            "plausibility": 0.5,
            "novelty_score": 0.5,
            "required_tools": [],
            "related_open_questions": [],
            "domains": [],
        })
        result["concepts"] = [concept_a, concept_b]

        if save:
            h = PhysicsHypothesis(
                title=result.get("title", "Untitled"),
                hypothesis=result.get("hypothesis", ""),
                concepts=result.get("concepts", []),
                domains=result.get("domains", []),
                plausibility=result.get("plausibility"),
                novelty_score=result.get("novelty_score"),
            )
            result["id"] = await self._store.add_hypothesis(h)

        return result

    async def generate_from_frontier(
        self,
        frontier: Dict[str, Any],
        recent_papers: Optional[List[Dict[str, Any]]] = None,
        task_type: str = "deep",
        save: bool = True,
    ) -> Dict[str, Any]:
        """Generate a hypothesis targeting a known research frontier / open question."""
        paper_ctx = ""
        if recent_papers:
            paper_ctx = "\n".join(
                f"- {p.get('title', 'Unknown')} ({p.get('year', '')})"
                for p in recent_papers[:5]
            )

        user_msg = (
            f"Frontier: {frontier.get('area')}\n"
            f"Description: {frontier.get('description')}\n"
            f"Domains: {', '.join(frontier.get('domains', []))}\n"
        )
        if paper_ctx:
            user_msg += f"\nRecent papers in this area:\n{paper_ctx}"

        raw = await ollama_chat(
            [{"role": "user", "content": user_msg}],
            system=_FRONTIER_HYPOTHESIS_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {
            "title": f"Hypothesis for {frontier.get('area')}",
            "hypothesis": raw[:300],
            "key_prediction": "",
            "experimental_approach": "",
            "plausibility": 0.5,
            "novelty_score": 0.7,
            "domains": frontier.get("domains", []),
            "required_tools": [],
            "breakthrough_potential": "",
        })
        result["frontier"] = frontier.get("area")

        if save:
            h = PhysicsHypothesis(
                title=result.get("title", "Untitled"),
                hypothesis=result.get("hypothesis", ""),
                domains=result.get("domains", []),
                plausibility=result.get("plausibility"),
                novelty_score=result.get("novelty_score"),
            )
            result["id"] = await self._store.add_hypothesis(h)

        return result

    async def batch_generate(
        self,
        concept_pairs: List[tuple],
        task_type: str = "balanced",
    ) -> List[Dict[str, Any]]:
        """Generate hypotheses for multiple concept pairs concurrently."""
        import asyncio
        sem = asyncio.Semaphore(2)

        async def _bounded(pair):
            async with sem:
                a, b = pair if len(pair) == 2 else (pair[0], pair[1])
                return await self.generate(a, b, task_type=task_type)

        results = await asyncio.gather(*[_bounded(p) for p in concept_pairs], return_exceptions=True)
        return [r if not isinstance(r, Exception) else {"error": str(r)} for r in results]


_generator: Optional[HypothesisGenerator] = None


def get_generator(store=None) -> HypothesisGenerator:
    global _generator
    if _generator is None:
        _generator = HypothesisGenerator(store=store)
    return _generator
