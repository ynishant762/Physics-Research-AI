"""WorldModelEnricher — extracts new concepts and relations from indexed papers via LLM."""

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat
from world_model.model_store import WorldModelStore, get_store
from world_model.schema import PhysicsConcept, PhysicsRelation

_ENRICH_SYSTEM = """\
You are a physics knowledge graph builder.
Given a paper abstract and title, extract:
1. New physics concepts not yet in the model
2. New relations between concepts (existing or new)

Valid relation types: derivation, application, contradiction, generalization, specialization, analogy

Respond ONLY with valid JSON:
{
  "new_concepts": [
    {"name": "concept name", "domain": "classical|quantum|thermodynamics|electromagnetic|statistical|relativity|condensed_matter|particle|other",
     "description": "1-2 sentence description", "importance": 0.6}
  ],
  "new_relations": [
    {"from_concept": "...", "to_concept": "...", "relation_type": "...", "description": "why", "strength": 0.7}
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


class WorldModelEnricher:

    def __init__(self, store: Optional[WorldModelStore] = None):
        self._store = store or get_store()

    async def enrich_from_paper(
        self,
        abstract: str,
        title: str = "",
        arxiv_id: str = "",
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        """
        Extract new concepts and relations from a paper and add them to the world model.
        Returns a summary of what was added.
        """
        user_msg = f"Title: {title}\n\nAbstract:\n{abstract[:1200]}"
        raw = await ollama_chat(
            [{"role": "user", "content": user_msg}],
            system=_ENRICH_SYSTEM,
            task_type=task_type,
        )
        extracted = _parse_json(raw, {"new_concepts": [], "new_relations": []})

        added_concepts:  List[str] = []
        added_relations: List[str] = []

        for c in extracted.get("new_concepts", [])[:5]:
            try:
                concept = PhysicsConcept(
                    name=c.get("name", "").strip(),
                    domain=c.get("domain", "other"),
                    description=c.get("description", ""),
                    importance=float(c.get("importance", 0.5)),
                )
                if concept.name and await self._store.add_concept(concept):
                    added_concepts.append(concept.name)
            except Exception as exc:
                logger.warning(f"[enricher] concept error: {exc}")

        source = arxiv_id or "paper"
        for r in extracted.get("new_relations", [])[:8]:
            try:
                relation = PhysicsRelation(
                    from_concept=r.get("from_concept", "").strip(),
                    to_concept=r.get("to_concept", "").strip(),
                    relation_type=r.get("relation_type", "application"),
                    description=r.get("description", ""),
                    strength=float(r.get("strength", 0.5)),
                    source=source,
                )
                if relation.from_concept and relation.to_concept:
                    if await self._store.add_relation(relation):
                        added_relations.append(f"{relation.from_concept} → {relation.to_concept}")
            except Exception as exc:
                logger.warning(f"[enricher] relation error: {exc}")

        return {
            "added_concepts":  added_concepts,
            "added_relations": added_relations,
            "source":          source,
        }

    async def enrich_batch(
        self,
        papers: List[Dict[str, Any]],
        task_type: str = "fast",
    ) -> List[Dict[str, Any]]:
        """Enrich from multiple papers with bounded concurrency."""
        import asyncio
        sem = asyncio.Semaphore(3)

        async def _bounded(paper: Dict) -> Dict:
            async with sem:
                return await self.enrich_from_paper(
                    abstract=paper.get("abstract", ""),
                    title=paper.get("title", ""),
                    arxiv_id=paper.get("arxiv_id", ""),
                    task_type=task_type,
                )

        results = await asyncio.gather(*[_bounded(p) for p in papers], return_exceptions=True)
        return [r if not isinstance(r, Exception) else {"error": str(r)} for r in results]


_enricher: Optional[WorldModelEnricher] = None


def get_enricher() -> WorldModelEnricher:
    global _enricher
    if _enricher is None:
        _enricher = WorldModelEnricher()
    return _enricher
