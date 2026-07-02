"""Contradiction Detection Agent.

LLM is only called when papers have demonstrated topical overlap.
A Jaccard keyword pre-filter eliminates paper pairs that are on entirely
different sub-fields — those pairs cannot logically contradict each other,
so sending them to the reasoning model wastes context and time.

The filter uses significant-word overlap (Jaccard similarity) rather than
vector embeddings to avoid additional Ollama calls.

Similarity thresholds:
  < 0.05  — different sub-fields (skip: no contradiction possible)
  0.05–0.80 — overlapping topics (candidate pair)
  > 0.80  — near-duplicate abstracts (skip: same study, no contradiction)
"""

import json
from typing import List, Dict, Set, Tuple
from loguru import logger
from utils.llm import ollama_chat
from monitoring.telemetry import trace_agent, get_metrics


# ── Keyword similarity helpers ─────────────────────────────────────────────────

_STOP = frozenset({
    "the", "a", "an", "of", "in", "to", "and", "or", "for", "with", "that",
    "this", "is", "are", "was", "were", "be", "been", "by", "from", "at", "as",
    "on", "it", "its", "we", "our", "their", "which", "have", "has", "had",
    "not", "also", "can", "may", "more", "these", "those", "such", "show",
    "shows", "shown", "using", "used", "use", "based", "results", "paper",
    "study", "work", "here", "present", "propose", "proposed", "new", "novel",
    "approach", "method", "model", "system", "data", "high", "low", "two",
    "first", "second", "while", "when", "between", "within", "thus", "well",
    "both", "each", "further", "over", "under", "then", "than",
})

_SIM_LOW = 0.05   # below → different sub-field, no contradiction possible
_SIM_HIGH = 0.80  # above → near-duplicate abstract, no contradiction possible


def _significant_words(text: str) -> Set[str]:
    """Return the set of meaningful words from text (length > 3, not stop words)."""
    return {
        w.lower().strip(".,;:()[]{}\"'")
        for w in text.split()
        if len(w) > 3 and w.lower().strip(".,;:()[]{}\"'") not in _STOP
    }


def _jaccard(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union)


def _filter_topically_related(papers: List[Dict]) -> Tuple[List[Dict], int]:
    """
    Keep only papers that share enough keywords with at least one other paper
    to be a contradiction candidate.

    Returns: (filtered_papers, skipped_count)
    """
    if len(papers) <= 2:
        return papers, 0

    word_sets = [
        _significant_words(p.get("title", "") + " " + p.get("abstract", ""))
        for p in papers
    ]

    keep: Set[int] = set()
    for i in range(len(papers)):
        for j in range(i + 1, len(papers)):
            sim = _jaccard(word_sets[i], word_sets[j])
            if _SIM_LOW <= sim <= _SIM_HIGH:
                keep.add(i)
                keep.add(j)

    skipped = len(papers) - len(keep)
    if not keep:
        # No overlapping pairs found — nothing to contradict
        return [], skipped

    return [papers[i] for i in sorted(keep)], skipped


class ContradictionAgent:

    @trace_agent("contradiction")
    async def check(self, papers: List[Dict]) -> List[Dict]:
        if len(papers) < 2:
            return []

        # ── Pre-filter: keep only topically overlapping papers ─────────────────
        candidates, skipped = _filter_topically_related(papers[:8])

        registry = get_metrics()
        await registry.increment("contradiction.papers_filtered", value=skipped)
        await registry.increment("contradiction.candidates", value=len(candidates))

        if not candidates:
            logger.debug(
                f"[contradiction] all {len(papers[:8])} papers are on different sub-fields "
                "— skipping LLM call (no contradictions possible)"
            )
            return []

        if len(candidates) == 1:
            # Only one paper survived filtering — can't have a contradiction with itself
            return []

        logger.debug(
            f"[contradiction] {len(candidates)}/{len(papers[:8])} papers passed topic filter "
            f"({skipped} skipped as off-topic)"
        )

        # ── LLM call on the reduced candidate set ─────────────────────────────
        summaries = "\n".join(
            f"- Paper: {p.get('title', '')[:80]}\n  Finding: {p.get('abstract', '')[:200]}"
            for p in candidates
        )

        response = await ollama_chat(
            prompt=f"""Analyze these papers for contradictions or conflicting findings:

{summaries}

Return JSON array of contradictions:
[{{"paper1": "title1", "paper2": "title2", "conflict": "description", "severity": "low|medium|high"}}]

If no contradictions, return []""",
            system="You are a critical scientific reviewer. Identify genuine contradictions, not just different approaches.",
            task_type="contradiction",
            temperature=0.2,
        )
        try:
            clean = response.strip().strip("```json").strip("```").strip()
            return json.loads(clean)
        except Exception:
            return []
