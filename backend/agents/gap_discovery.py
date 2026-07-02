"""Gap Discovery Agent — finds underexplored research areas.

LLM call is skipped when the Neo4j graph already provides ≥ 5 gaps. The graph
data is derived from the full indexed corpus and is structurally superior to
what the LLM infers from 8 abstract snippets. The LLM is used only as a
fallback when the graph is sparse (< 5 gaps found) AND papers are available
to provide grounding context.

When called with an empty papers list (e.g. from run_hypothesis_generation),
the LLM receives zero paper context and would hallucinate — so it is always
skipped in that case regardless of graph gap count.
"""

import json
from typing import List, Dict
from loguru import logger
from utils.llm import ollama_chat
from monitoring.telemetry import trace_agent, get_metrics

_MIN_GRAPH_GAPS_TO_SKIP_LLM = 5


def _graph_gap_to_dict(gap: Dict) -> Dict:
    """Convert a Neo4j knowledge gap record to the standard gap format."""
    concept = gap.get("concept", "unknown")
    paper_count = gap.get("paper_count", 0)

    # Derive priority from coverage: 0 papers = high priority, 1-2 = medium, else low
    if paper_count == 0:
        priority = "high"
    elif paper_count <= 2:
        priority = "medium"
    else:
        priority = "low"

    return {
        "gap": f"Limited research on: {concept}",
        "type": "theoretical",
        "opportunity": f"Only {paper_count} paper(s) cover '{concept}' — significant room for new work",
        "priority": priority,
        "source": "graph",
    }


class GapDiscoveryAgent:
    def __init__(self, graph_store):
        self.graph_store = graph_store

    @trace_agent("gap_discovery")
    async def find_gaps(self, topic: str, papers: List[Dict]) -> List[Dict]:
        registry = get_metrics()

        # Step 1: Graph-based gaps (always run — cached, fast)
        graph_gaps = await self.graph_store.get_knowledge_gaps()
        await registry.increment("gap_discovery.graph_gaps_found", value=len(graph_gaps))

        # Step 2: Decide whether to call the LLM
        has_enough_graph_data = len(graph_gaps) >= _MIN_GRAPH_GAPS_TO_SKIP_LLM
        has_paper_context = len(papers) > 0

        if has_enough_graph_data:
            logger.debug(
                f"[gap_discovery] graph returned {len(graph_gaps)} gaps "
                f"(≥ {_MIN_GRAPH_GAPS_TO_SKIP_LLM}) — skipping LLM call"
            )
            await registry.increment("gap_discovery.llm_skipped")
            # Convert graph gaps to standard format, sorted by priority
            result = [_graph_gap_to_dict(g) for g in graph_gaps[:8]]
            return result

        if not has_paper_context:
            logger.debug(
                f"[gap_discovery] no papers provided and only {len(graph_gaps)} graph gaps — "
                "skipping LLM (would hallucinate without grounding)"
            )
            await registry.increment("gap_discovery.llm_skipped")
            return [_graph_gap_to_dict(g) for g in graph_gaps]

        # Step 3: LLM fallback — only when graph is sparse AND papers are available
        logger.debug(
            f"[gap_discovery] only {len(graph_gaps)} graph gaps — "
            "calling LLM with paper context"
        )
        await registry.increment("gap_discovery.llm_called")

        paper_summaries = "\n".join(
            f"- {p.get('title', '')[:80]}: {p.get('abstract', '')[:150]}"
            for p in papers[:8]
        )

        response = await ollama_chat(
            prompt=f"""Topic: {topic}

Existing work:
{paper_summaries}

Identify 5-7 research gaps or underexplored areas. Return JSON:
[{{"gap": "description", "type": "experimental|theoretical|methodological|application", "opportunity": "what could be done", "priority": "high|medium|low"}}]""",
            system="You are an expert physics researcher identifying novel research directions.",
            task_type="gap_discovery",
            temperature=0.4,
        )
        try:
            clean = response.strip().strip("```json").strip("```").strip()
            llm_gaps = json.loads(clean)
            if not isinstance(llm_gaps, list):
                llm_gaps = []
        except Exception:
            llm_gaps = []

        # Merge graph gaps at the end (they are ground-truth; LLM gaps come first)
        for g in graph_gaps[:3]:
            llm_gaps.append(_graph_gap_to_dict(g))

        return llm_gaps[:8]
