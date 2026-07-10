"""QueryRouter — classify query intent and route to the optimal pipeline.

Intent classes:
  FACTUAL      — "What is the Planck constant?", "Define entropy"
  EQUATION     — "What is the equation for blackbody radiation?"
  COMPUTATION  — "Calculate the energy of a photon at 500nm", "Solve for x"
  HYPOTHESIS   — "What if dark matter is a scalar field?", "Could quantum effects explain..."
  LITERATURE   — "What papers exist on topological insulators?", "Review of..."
  CONTRADICTION — "Do papers agree on the value of H0?", "Is there debate about..."
  EXPLANATION  — "Why does superconductivity occur?", "How does..."
  ANALOGY      — "What is the thermal analogy to Ohm's law?", "Similar to..."

Routing decisions:
  FACTUAL      → context_builder (world model heavy) + standard RAG
  EQUATION     → equation DB lookup first, then context_builder
  COMPUTATION  → physics engine first, fall back to LLM if not computable
  HYPOTHESIS   → multi-hop reasoning + GraphRAG + speculative RAG
  LITERATURE   → GraphRAG + external search (arXiv, SS)
  CONTRADICTION → contradiction DB + GraphRAG
  EXPLANATION  → context_builder (all sections) + multi-hop
  ANALOGY      → analogy DB + world model + context_builder
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from loguru import logger


class QueryIntent(str, Enum):
    FACTUAL      = "factual"
    EQUATION     = "equation"
    COMPUTATION  = "computation"
    HYPOTHESIS   = "hypothesis"
    LITERATURE   = "literature"
    CONTRADICTION = "contradiction"
    EXPLANATION  = "explanation"
    ANALOGY      = "analogy"


@dataclass
class RoutingDecision:
    intent: QueryIntent
    confidence: float                  # 0–1
    sub_intents: List[QueryIntent]     # secondary intents
    use_graphrag: bool
    use_speculative_rag: bool
    use_physics_engine: bool
    use_multi_hop: bool
    search_external: bool              # query arXiv / Semantic Scholar
    max_results: int
    context_sections: List[str]        # which context_builder sections to include


# ── Pattern banks ─────────────────────────────────────────────────────────────

_EQUATION_PATTERNS = re.compile(
    r"\b(equation|formula|expression|law|relation|identity|theorem|definition)\b"
    r"|\bwhat\s+is\s+the\s+\w+\s+(equation|formula)\b"
    r"|\bderive\b"
    r"|\blatex\b",
    re.IGNORECASE,
)

_COMPUTATION_PATTERNS = re.compile(
    r"\b(calculate|compute|solve|find the value|numerical|numerically|"
    r"how much|how many|what is the (value|magnitude|amplitude|frequency|"
    r"wavelength|energy|momentum|force|pressure|temperature|velocity))\b",
    re.IGNORECASE,
)

_HYPOTHESIS_PATTERNS = re.compile(
    r"\b(what if|could|would|might|hypothesis|hypothesize|suppose|assume|"
    r"is it possible|could it be|novel|predict|speculation|theory suggests)\b",
    re.IGNORECASE,
)

_LITERATURE_PATTERNS = re.compile(
    r"\b(paper|papers|publication|study|review|literature|survey|"
    r"who (found|discovered|proved)|cite|citation|reference|recent work|"
    r"state of the art|sota|what does the literature)\b",
    re.IGNORECASE,
)

_CONTRADICTION_PATTERNS = re.compile(
    r"\b(disagree|contradiction|conflict|debate|controversy|inconsistent|"
    r"discrepancy|tension between|disputed|agreed|consensus|do papers|"
    r"is there agreement|established|settled)\b",
    re.IGNORECASE,
)

_EXPLANATION_PATTERNS = re.compile(
    r"\b(why|how|explain|mechanism|reason|cause|effect|underlying|"
    r"intuition|physical interpretation|what causes|what drives)\b",
    re.IGNORECASE,
)

_ANALOGY_PATTERNS = re.compile(
    r"\b(analogy|analogous|similar to|equivalent to|like|correspond|"
    r"thermal equivalent|electrical equivalent|mechanical equivalent|"
    r"what is the \w+ analogy|cross.domain)\b",
    re.IGNORECASE,
)

_FACTUAL_PATTERNS = re.compile(
    r"\b(what is|define|definition of|what are|who is|when was|"
    r"what does .* mean|describe|list)\b",
    re.IGNORECASE,
)


def _score_patterns(query: str) -> Dict[QueryIntent, float]:
    """Return pattern-match score for each intent (0 = no match, up to 1.0)."""
    scores: Dict[QueryIntent, float] = {}

    def _score(pattern: re.Pattern, intent: QueryIntent, weight: float = 1.0):
        matches = len(pattern.findall(query))
        if matches:
            scores[intent] = min(1.0, scores.get(intent, 0.0) + matches * weight)

    _score(_equation_p := _EQUATION_PATTERNS,   QueryIntent.EQUATION,      1.5)
    _score(_computation_p := _COMPUTATION_PATTERNS, QueryIntent.COMPUTATION, 2.0)
    _score(_HYPOTHESIS_PATTERNS,   QueryIntent.HYPOTHESIS,   1.2)
    _score(_LITERATURE_PATTERNS,   QueryIntent.LITERATURE,   1.5)
    _score(_CONTRADICTION_PATTERNS, QueryIntent.CONTRADICTION, 2.0)
    _score(_EXPLANATION_PATTERNS,  QueryIntent.EXPLANATION,  1.0)
    _score(_ANALOGY_PATTERNS,      QueryIntent.ANALOGY,      1.8)
    _score(_FACTUAL_PATTERNS,      QueryIntent.FACTUAL,      0.8)

    # Normalize
    total = sum(scores.values()) or 1.0
    return {k: round(v / total, 3) for k, v in scores.items()}


class QueryRouter:
    """
    Classifies a physics query and returns a RoutingDecision that configures
    the PhysicsQAAgent pipeline.
    """

    def route(self, query: str) -> RoutingDecision:
        """
        Classify query intent and return a fully configured RoutingDecision.
        This is synchronous (pure text analysis, no LLM call needed).
        """
        query_lower = query.lower()
        scores = _score_patterns(query)

        if not scores:
            primary = QueryIntent.FACTUAL
            confidence = 0.5
        else:
            primary = max(scores, key=lambda k: scores[k])
            confidence = scores[primary]

        sub_intents = [
            k for k, v in sorted(scores.items(), key=lambda x: -x[1])
            if k != primary and v > 0.1
        ][:2]

        # ── Routing rules ─────────────────────────────────────────────────────
        use_graphrag        = True    # always; gracefully degrades without Neo4j
        use_speculative_rag = primary in (QueryIntent.HYPOTHESIS, QueryIntent.EXPLANATION)
        use_physics_engine  = primary == QueryIntent.COMPUTATION
        use_multi_hop       = primary in (
            QueryIntent.HYPOTHESIS, QueryIntent.EXPLANATION, QueryIntent.ANALOGY
        )
        search_external     = primary in (QueryIntent.LITERATURE, QueryIntent.HYPOTHESIS)
        max_results         = {
            QueryIntent.FACTUAL:       8,
            QueryIntent.EQUATION:      6,
            QueryIntent.COMPUTATION:   4,
            QueryIntent.HYPOTHESIS:    12,
            QueryIntent.LITERATURE:    20,
            QueryIntent.CONTRADICTION: 10,
            QueryIntent.EXPLANATION:   10,
            QueryIntent.ANALOGY:       8,
        }.get(primary, 10)

        # Which context sections to include
        all_sections = ["QUERY", "WORLD MODEL", "EQUATIONS", "KEY FINDINGS",
                        "CONTRADICTIONS", "SUPPORTING PAPERS", "OPEN QUESTIONS", "INSTRUCTIONS"]
        section_map = {
            QueryIntent.FACTUAL:       ["QUERY", "WORLD MODEL", "SUPPORTING PAPERS", "INSTRUCTIONS"],
            QueryIntent.EQUATION:      ["QUERY", "WORLD MODEL", "EQUATIONS", "SUPPORTING PAPERS", "INSTRUCTIONS"],
            QueryIntent.COMPUTATION:   ["QUERY", "EQUATIONS", "INSTRUCTIONS"],
            QueryIntent.HYPOTHESIS:    all_sections,
            QueryIntent.LITERATURE:    ["QUERY", "SUPPORTING PAPERS", "KEY FINDINGS", "INSTRUCTIONS"],
            QueryIntent.CONTRADICTION: ["QUERY", "CONTRADICTIONS", "SUPPORTING PAPERS", "INSTRUCTIONS"],
            QueryIntent.EXPLANATION:   all_sections,
            QueryIntent.ANALOGY:       ["QUERY", "WORLD MODEL", "EQUATIONS", "SUPPORTING PAPERS", "INSTRUCTIONS"],
        }
        context_sections = section_map.get(primary, all_sections)

        logger.debug(
            f"[router] intent={primary.value} conf={confidence:.2f} "
            f"sub={[s.value for s in sub_intents]} "
            f"graphrag={use_graphrag} multi_hop={use_multi_hop}"
        )

        return RoutingDecision(
            intent=primary,
            confidence=confidence,
            sub_intents=sub_intents,
            use_graphrag=use_graphrag,
            use_speculative_rag=use_speculative_rag,
            use_physics_engine=use_physics_engine,
            use_multi_hop=use_multi_hop,
            search_external=search_external,
            max_results=max_results,
            context_sections=context_sections,
        )


_router: Optional[QueryRouter] = None


def get_query_router() -> QueryRouter:
    global _router
    if _router is None:
        _router = QueryRouter()
    return _router
