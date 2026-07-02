"""Procedural Memory — research strategies and their success histories.

What it stores:
  Named research strategies with keyword tags.  Each strategy tracks how many
  times it has been used and its running success rate so the agent can
  preferentially pick approaches that have worked before.

What it does NOT store:
  Time-ordered events (→ EpisodicMemory), domain facts (→ SemanticMemory).

Backed by PostgreSQL table `procedural_memories` (auto-created on first use).
Pre-seeded with 8 default physics research strategies on first access.
Retrieval: keyword overlap between topic and strategy keywords.
"""

import json
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import text

_db_session_factory = None

_DEFAULT_STRATEGIES = [
    {
        "strategy_id": "breadth_first_survey",
        "name": "Breadth-First Survey",
        "description": (
            "Start with broad keyword searches, collect 20+ papers, then narrow scope "
            "to sub-topics with the highest citation density."
        ),
        "keywords": ["survey", "overview", "introduction", "broad", "general"],
    },
    {
        "strategy_id": "citation_chain",
        "name": "Citation Chain Walk",
        "description": (
            "Identify 2–3 seminal papers via semantic search, then follow forward and "
            "backward citation chains to discover the full research lineage."
        ),
        "keywords": ["citation", "reference", "seminal", "foundational", "history"],
    },
    {
        "strategy_id": "contradiction_driven",
        "name": "Contradiction-Driven Research",
        "description": (
            "Run contradiction detection first; use disagreements as anchor points to "
            "locate competing theoretical frameworks and open experimental debates."
        ),
        "keywords": ["contradiction", "debate", "disagreement", "conflict", "competing"],
    },
    {
        "strategy_id": "gap_hypothesis_loop",
        "name": "Gap–Hypothesis Loop",
        "description": (
            "Identify research gaps, generate hypotheses for each gap, then search for "
            "existing partial evidence — repeat until gaps are well-characterised."
        ),
        "keywords": ["gap", "hypothesis", "novel", "unexplored", "open question"],
    },
    {
        "strategy_id": "experimental_grounding",
        "name": "Experimental Grounding",
        "description": (
            "Prioritise papers that include experimental data or observational evidence; "
            "use statistical analysis to validate theoretical claims against data."
        ),
        "keywords": ["experiment", "data", "measurement", "observation", "empirical"],
    },
    {
        "strategy_id": "review_then_deep_dive",
        "name": "Review-Then-Deep-Dive",
        "description": (
            "First collect recent review articles (last 3 years) to get the lay of the "
            "land, then retrieve primary research papers from high-interest sub-areas."
        ),
        "keywords": ["review", "recent", "state of the art", "current", "2023", "2024"],
    },
    {
        "strategy_id": "multi_modal_fusion",
        "name": "Multi-Modal Fusion",
        "description": (
            "Combine dense semantic search, BM25 keyword search, and graph-based "
            "concept retrieval; use ensemble reranking to fuse the three result sets."
        ),
        "keywords": ["retrieval", "search", "fusion", "rerank", "hybrid"],
    },
    {
        "strategy_id": "cross_disciplinary",
        "name": "Cross-Disciplinary Mapping",
        "description": (
            "Search adjacent fields (e.g., condensed matter ↔ HEP, cosmology ↔ GR) "
            "for analogous methods; highlight where techniques transfer across domains."
        ),
        "keywords": ["cross", "interdisciplinary", "analogy", "transfer", "bridge"],
    },
]


def _get_sf():
    global _db_session_factory
    if _db_session_factory is None:
        from db.database import AsyncSessionLocal
        _db_session_factory = AsyncSessionLocal
    return _db_session_factory


class ProceduralMemory:
    """
    Strategy store for research procedures with outcome tracking.

    Strategies are project-scoped.  The 8 built-in physics research strategies
    are seeded into the global project on first `_ensure_table()` call so every
    new project starts with a useful baseline.
    """

    def __init__(self, project_id: Optional[str] = None):
        self.project_id = project_id or "global"
        self._table_ready = False

    async def _ensure_table(self) -> None:
        if self._table_ready:
            return
        sf = _get_sf()
        async with sf() as session:
            await session.execute(text("""
                CREATE TABLE IF NOT EXISTS procedural_memories (
                    id           SERIAL PRIMARY KEY,
                    project_id   TEXT    NOT NULL DEFAULT 'global',
                    strategy_id  TEXT    NOT NULL,
                    name         TEXT    NOT NULL,
                    description  TEXT    NOT NULL,
                    keywords     JSONB   NOT NULL DEFAULT '[]',
                    success_rate FLOAT   NOT NULL DEFAULT 0.5,
                    use_count    INT     NOT NULL DEFAULT 0,
                    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE (project_id, strategy_id)
                )
            """))
            await session.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_procedural_project "
                "ON procedural_memories (project_id, use_count DESC)"
            ))
            await session.commit()

            # Seed defaults into the global scope if not already present
            for s in _DEFAULT_STRATEGIES:
                await session.execute(text("""
                    INSERT INTO procedural_memories
                        (project_id, strategy_id, name, description, keywords)
                    VALUES ('global', :sid, :name, :desc, CAST(:kw AS jsonb))
                    ON CONFLICT (project_id, strategy_id) DO NOTHING
                """), {
                    "sid":  s["strategy_id"],
                    "name": s["name"],
                    "desc": s["description"],
                    "kw":   json.dumps(s["keywords"]),
                })
            await session.commit()

        self._table_ready = True

    # ── Write ─────────────────────────────────────────────────────────────────

    async def add_strategy(
        self,
        strategy_id: str,
        name: str,
        description: str,
        keywords: List[str],
    ) -> None:
        """Upsert a named research strategy (project-scoped)."""
        try:
            await self._ensure_table()
            sf = _get_sf()
            async with sf() as session:
                await session.execute(text("""
                    INSERT INTO procedural_memories
                        (project_id, strategy_id, name, description, keywords)
                    VALUES (:pid, :sid, :name, :desc, CAST(:kw AS jsonb))
                    ON CONFLICT (project_id, strategy_id)
                    DO UPDATE SET name = :name, description = :desc,
                                  keywords = CAST(:kw AS jsonb),
                                  updated_at = NOW()
                """), {
                    "pid":  self.project_id,
                    "sid":  strategy_id,
                    "name": name,
                    "desc": description,
                    "kw":   json.dumps(keywords),
                })
                await session.commit()
        except Exception as e:
            logger.debug(f"[procedural] add_strategy failed ({strategy_id}): {e}")

    async def mark_outcome(self, strategy_id: str, success: bool) -> None:
        """
        Record the outcome of applying a strategy (updates rolling success rate).

        success_rate = (old_rate * use_count + outcome) / (use_count + 1)
        """
        try:
            await self._ensure_table()
            outcome = 1.0 if success else 0.0
            sf = _get_sf()
            async with sf() as session:
                await session.execute(text("""
                    UPDATE procedural_memories
                    SET success_rate = (success_rate * use_count + :outcome) / (use_count + 1),
                        use_count    = use_count + 1,
                        updated_at   = NOW()
                    WHERE project_id = :pid AND strategy_id = :sid
                """), {
                    "pid":     self.project_id,
                    "sid":     strategy_id,
                    "outcome": outcome,
                })
                # Also update in global scope if this is a project-level strategy
                if self.project_id != "global":
                    await session.execute(text("""
                        UPDATE procedural_memories
                        SET success_rate = (success_rate * use_count + :outcome) / (use_count + 1),
                            use_count    = use_count + 1,
                            updated_at   = NOW()
                        WHERE project_id = 'global' AND strategy_id = :sid
                    """), {"sid": strategy_id, "outcome": outcome})
                await session.commit()
        except Exception as e:
            logger.debug(f"[procedural] mark_outcome failed ({strategy_id}): {e}")

    # ── Read ──────────────────────────────────────────────────────────────────

    async def get_relevant_strategies(
        self, topic: str, limit: int = 3
    ) -> List[Dict]:
        """
        Return strategies whose keywords overlap with the topic.

        Falls back to the global scope when no project-specific strategies match.
        Strategies are sorted by (keyword_overlap × success_rate) descending.
        """
        try:
            await self._ensure_table()
            all_strats = await self.get_all_strategies()
            topic_words = set(topic.lower().split())

            scored = []
            for s in all_strats:
                kw = s.get("keywords") or []
                kw_words = set(w.lower() for word in kw for w in word.split())
                overlap = len(topic_words & kw_words) / max(len(topic_words), 1)
                if overlap > 0:
                    weighted = overlap * s.get("success_rate", 0.5)
                    scored.append({**s, "relevance": round(overlap, 3),
                                   "weighted_score": round(weighted, 4)})

            if not scored:
                # Fallback: return top-N by success_rate
                scored = [
                    {**s, "relevance": 0.0, "weighted_score": s.get("success_rate", 0.5)}
                    for s in all_strats
                ]

            scored.sort(key=lambda x: x["weighted_score"], reverse=True)
            return scored[:limit]
        except Exception as e:
            logger.debug(f"[procedural] get_relevant_strategies failed: {e}")
            return []

    async def get_all_strategies(self) -> List[Dict]:
        """
        Return all strategies visible to this project.

        Merges project-specific strategies with global defaults; project rows
        take priority on strategy_id conflicts.
        """
        try:
            await self._ensure_table()
            sf = _get_sf()
            async with sf() as session:
                # Project-specific first, then global; DISTINCT ON keeps first occurrence
                result = await session.execute(text("""
                    SELECT DISTINCT ON (strategy_id)
                           strategy_id, name, description, keywords,
                           success_rate, use_count, updated_at
                    FROM   procedural_memories
                    WHERE  project_id = :pid OR project_id = 'global'
                    ORDER  BY strategy_id, (project_id = :pid) DESC, updated_at DESC
                """), {"pid": self.project_id})
                rows = result.fetchall()
                return [
                    {
                        "strategy_id":  r[0],
                        "name":         r[1],
                        "description":  r[2],
                        "keywords":     r[3] if isinstance(r[3], list) else [],
                        "success_rate": round(r[4], 4),
                        "use_count":    r[5],
                        "updated_at":   str(r[6]),
                    }
                    for r in rows
                ]
        except Exception as e:
            logger.debug(f"[procedural] get_all_strategies failed: {e}")
            return []
