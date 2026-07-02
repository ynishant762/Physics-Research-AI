"""DiscoveryEngine — orchestrates hypothesis generation, frontier detection, and cross-domain bridging."""

import asyncio
import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat
from world_model.model_store import WorldModelStore, get_store
from discovery.hypothesis_generator import HypothesisGenerator, get_generator
from discovery.frontier_detector import FrontierDetector, get_detector

_EXPLORE_SYSTEM = """\
You are a visionary physics research director synthesizing a comprehensive discovery report.
Given frontiers, hypotheses, cross-domain bridges, and world model data, produce a
strategic overview of where the field should head next.

Respond ONLY with valid JSON:
{
  "executive_summary": "3-5 sentence overview of the discovery landscape",
  "top_opportunities": [
    {
      "rank": 1,
      "opportunity": "description",
      "domains": ["d1", "d2"],
      "required_breakthroughs": ["what would need to happen"],
      "timeline_estimate": "5 years|10 years|20+ years|unknown"
    }
  ],
  "surprising_connections": [
    {"connection": "description", "domains": ["d1", "d2"], "novelty": 0.8}
  ],
  "recommended_next_papers": ["suggested arxiv search query 1", "query 2", "query 3"],
  "discovery_score": 0.75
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


class DiscoveryEngine:

    def __init__(
        self,
        store: Optional[WorldModelStore] = None,
        vector_store=None,
    ):
        self._store   = store or get_store()
        self._vs      = vector_store
        self._gen     = get_generator(store=self._store)
        self._detect  = get_detector(store=self._store)

    def set_vector_store(self, vs) -> None:
        self._vs = vs

    # ── Full exploration report ───────────────────────────────────────────────

    async def explore(
        self,
        domain: Optional[str] = None,
        context: str = "",
        n_hypotheses: int = 3,
        task_type: str = "deep",
    ) -> Dict[str, Any]:
        """
        Run a full discovery exploration:
        1. Detect frontiers
        2. Find the top cross-domain bridge for the target domain
        3. Generate hypotheses for the highest-priority frontiers
        4. Synthesize an executive discovery report

        This is the flagship endpoint — slow (60–120s), call on demand.
        """
        # 1. Frontiers
        frontiers_data = await self._detect.detect(vector_store=self._vs, task_type=task_type)
        top_frontiers  = (frontiers_data.get("frontiers") or [])[:5]

        # 2. Cross-domain bridge for target domain (or pick the most fertile pair)
        cross_bridge: Dict = {}
        fertile = frontiers_data.get("most_fertile_cross_domain", "")
        if domain:
            # Find a complementary domain
            all_domains = list(frontiers_data.get("domain_coverage", {}).keys())
            partner = next((d for d in all_domains if d != domain), "quantum")
            cross_bridge = await self._detect.find_cross_domain_bridge(domain, partner, task_type=task_type)
        elif fertile:
            cross_bridge = {"connection": fertile, "source": "llm_suggestion"}

        # 3. Generate hypotheses for top frontiers (concurrently, capped)
        sem = asyncio.Semaphore(2)

        async def _hyp(frontier):
            async with sem:
                try:
                    return await self._gen.generate_from_frontier(frontier, task_type=task_type)
                except Exception as exc:
                    return {"error": str(exc), "frontier": frontier.get("area")}

        hypotheses = await asyncio.gather(*[_hyp(f) for f in top_frontiers[:n_hypotheses]])

        # 4. Synthesize report
        wm_summary = await self._store.get_summary()
        payload = {
            "domain_focus":    domain or "all",
            "world_model":     wm_summary,
            "top_frontiers":   top_frontiers[:4],
            "hypotheses":      [h for h in hypotheses if "error" not in h][:3],
            "cross_domain_bridge": cross_bridge,
            "context":         context[:300],
        }

        raw = await ollama_chat(
            [{"role": "user", "content": f"Discovery data:\n{json.dumps(payload, indent=2)[:3000]}"}],
            system=_EXPLORE_SYSTEM,
            task_type=task_type,
        )
        report = _parse_json(raw, {
            "executive_summary": "Exploration complete.",
            "top_opportunities": [],
            "surprising_connections": [],
            "recommended_next_papers": [],
            "discovery_score": 0.0,
        })
        report["frontiers"]          = top_frontiers
        report["hypotheses"]         = list(hypotheses)
        report["cross_domain_bridge"] = cross_bridge
        report["world_model_summary"] = wm_summary
        return report

    # ── Point queries ─────────────────────────────────────────────────────────

    async def connect(
        self,
        concept_a: str,
        concept_b: str,
        context: str = "",
        task_type: str = "deep",
    ) -> Dict[str, Any]:
        """Find the connection between two concepts: known relations + novel hypothesis."""
        known = await self._store.get_relations(concept=concept_a, limit=10)
        relevant = [r for r in known if r["to"] == concept_b or r["from"] == concept_b]

        hypothesis = await self._gen.generate(
            concept_a, concept_b,
            context=context,
            task_type=task_type,
        )

        related_a = await self._store.get_relations(concept=concept_a, limit=5)
        related_b = await self._store.get_relations(concept=concept_b, limit=5)

        return {
            "concept_a":        concept_a,
            "concept_b":        concept_b,
            "known_relations":  relevant,
            "context_of_a":     related_a,
            "context_of_b":     related_b,
            "novel_hypothesis": hypothesis,
        }

    async def search_related_papers(
        self,
        frontier: str,
        n: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search the vector store for papers related to a frontier area."""
        if self._vs is None:
            return []
        try:
            results = await self._vs.search(frontier, n_results=n)
            return results
        except Exception as exc:
            logger.warning(f"[discovery] VS search failed: {exc}")
            return []


_engine: Optional[DiscoveryEngine] = None


def get_engine(vector_store=None) -> DiscoveryEngine:
    global _engine
    if _engine is None:
        _engine = DiscoveryEngine(vector_store=vector_store)
    elif vector_store is not None and _engine._vs is None:
        _engine.set_vector_store(vector_store)
    return _engine
