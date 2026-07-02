"""Frontier detector — identifies research frontiers from world model gaps and known anomalies."""

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat
from world_model.model_store import WorldModelStore, get_store
from world_model.seed_data import SEED_FRONTIERS

_FRONTIER_ANALYSIS_SYSTEM = """\
You are a physics research strategist analyzing where the field's most important open problems lie.
Given data about known contradictions, domain coverage, and paper distribution,
identify and rank the most promising research frontiers.

Respond ONLY with valid JSON:
{
  "frontiers": [
    {
      "area": "frontier name",
      "description": "why this is a frontier and what is unknown",
      "domains": ["domain1", "domain2"],
      "opportunity": "specific opportunity for new research",
      "urgency": "high|medium|low",
      "approach_suggestions": ["concrete research approach 1", "approach 2"]
    }
  ],
  "most_fertile_cross_domain": "the most promising unexplored cross-domain connection"
}\
"""

_BRIDGE_SYSTEM = """\
You are a theoretical physicist specializing in finding unexpected connections between domains.
Given two physics domains and their key concepts, identify deep mathematical or conceptual analogies
that could enable insights in one domain to transfer to another.

Respond ONLY with valid JSON:
{
  "bridge_title": "concise name for the connection",
  "connection": "detailed explanation of the mathematical/conceptual bridge",
  "known_examples": ["known instance of this type of bridge", "another example"],
  "novel_prediction": "what new result could follow if this bridge is formalized",
  "mathematical_structure": "the shared mathematical structure (if identifiable)",
  "strength": 0.7,
  "domains": ["domain_a", "domain_b"]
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


class FrontierDetector:

    def __init__(self, store: Optional[WorldModelStore] = None):
        self._store = store or get_store()

    async def detect(
        self,
        vector_store=None,
        task_type: str = "deep",
    ) -> Dict[str, Any]:
        """
        Detect research frontiers by combining:
        1. Seeded known open questions
        2. World model contradiction relations
        3. Domain coverage analysis
        4. LLM synthesis
        """
        # Pull world model data
        summary     = await self._store.get_summary()
        contradictions = summary.get("contradictions", [])

        # Domain coverage (from wm_concepts count)
        domain_coverage = summary.get("domains", {})

        # Paper coverage per domain (from vector store if available)
        paper_coverage: Dict[str, int] = {}
        if vector_store is not None:
            for domain in domain_coverage:
                try:
                    results = await vector_store.search(domain + " physics", n_results=3)
                    paper_coverage[domain] = len(results)
                except Exception:
                    paper_coverage[domain] = 0

        # Identify under-covered domains
        underexplored = [
            d for d, cnt in domain_coverage.items()
            if cnt < 3 or paper_coverage.get(d, 0) == 0
        ]

        payload = {
            "known_contradictions":   contradictions[:8],
            "domain_coverage":        domain_coverage,
            "underexplored_domains":  underexplored,
            "seeded_open_questions":  [f["area"] for f in SEED_FRONTIERS],
        }

        raw = await ollama_chat(
            [{"role": "user", "content": f"World model data:\n{json.dumps(payload, indent=2)[:2000]}"}],
            system=_FRONTIER_ANALYSIS_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {"frontiers": [], "most_fertile_cross_domain": ""})

        # Merge seeded frontiers for completeness
        seeded = [
            {"area": f["area"], "description": f["description"],
             "domains": f["domains"], "urgency": f["severity"],
             "opportunity": "See description", "approach_suggestions": [],
             "source": "seeded"}
            for f in SEED_FRONTIERS
        ]
        llm_areas = {f.get("area", "") for f in result.get("frontiers", [])}
        for f in seeded:
            if f["area"] not in llm_areas:
                result.setdefault("frontiers", []).append(f)

        result["domain_coverage"]   = domain_coverage
        result["underexplored"]     = underexplored
        result["contradictions"]    = contradictions
        return result

    async def find_cross_domain_bridge(
        self,
        domain_a: str,
        domain_b: str,
        task_type: str = "deep",
    ) -> Dict[str, Any]:
        """
        Identify deep mathematical or conceptual bridges between two physics domains.
        """
        # Gather concepts and relations from both domains
        concepts_a = await self._store.get_concepts(domain=domain_a, limit=10)
        concepts_b = await self._store.get_concepts(domain=domain_b, limit=10)
        relations  = await self._store.get_relations(limit=20)

        cross_relations = [
            r for r in relations
            if any(c["name"] == r["from"] for c in concepts_a) and
               any(c["name"] == r["to"]   for c in concepts_b)
            or any(c["name"] == r["from"] for c in concepts_b) and
               any(c["name"] == r["to"]   for c in concepts_a)
        ]

        user_msg = (
            f"Domain A: {domain_a}\n"
            f"Key concepts: {', '.join(c['name'] for c in concepts_a[:6])}\n\n"
            f"Domain B: {domain_b}\n"
            f"Key concepts: {', '.join(c['name'] for c in concepts_b[:6])}\n\n"
            f"Known cross-domain relations:\n"
            + "\n".join(f"  {r['from']} → {r['to']}: {r['description']}" for r in cross_relations[:5])
            or "  (none found in world model)"
        )

        raw = await ollama_chat(
            [{"role": "user", "content": user_msg}],
            system=_BRIDGE_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {
            "bridge_title": f"{domain_a} ↔ {domain_b} connection",
            "connection": raw[:300],
            "known_examples": [],
            "novel_prediction": "",
            "mathematical_structure": "",
            "strength": 0.5,
            "domains": [domain_a, domain_b],
        })
        result["existing_cross_relations"] = cross_relations
        return result

    def get_seeded_frontiers(self) -> List[Dict[str, Any]]:
        """Return the pre-seeded list of known open questions."""
        return list(SEED_FRONTIERS)


_detector: Optional[FrontierDetector] = None


def get_detector(store=None) -> FrontierDetector:
    global _detector
    if _detector is None:
        _detector = FrontierDetector(store=store)
    return _detector
