"""WorldModelStore — PostgreSQL-backed CRUD for concepts, laws, relations, hypotheses."""

import json
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import text as sa_text

from db.database import AsyncSessionLocal
from world_model.schema import PhysicsConcept, PhysicsLaw, PhysicsRelation, PhysicsHypothesis

_DDL_STATEMENTS = [
    """CREATE TABLE IF NOT EXISTS wm_concepts (
        id          BIGSERIAL PRIMARY KEY,
        name        TEXT NOT NULL UNIQUE,
        domain      TEXT NOT NULL,
        description TEXT,
        aliases     JSONB DEFAULT '[]',
        properties  JSONB DEFAULT '{}',
        importance  FLOAT DEFAULT 0.5,
        created_at  TIMESTAMP DEFAULT NOW()
    )""",
    """CREATE TABLE IF NOT EXISTS wm_laws (
        id          BIGSERIAL PRIMARY KEY,
        name        TEXT NOT NULL UNIQUE,
        domain      TEXT NOT NULL,
        description TEXT,
        equation    TEXT DEFAULT '',
        conditions  JSONB DEFAULT '[]',
        year        INTEGER,
        authors     JSONB DEFAULT '[]',
        created_at  TIMESTAMP DEFAULT NOW()
    )""",
    """CREATE TABLE IF NOT EXISTS wm_relations (
        id            BIGSERIAL PRIMARY KEY,
        from_concept  TEXT NOT NULL,
        to_concept    TEXT NOT NULL,
        relation_type TEXT NOT NULL,
        description   TEXT,
        strength      FLOAT DEFAULT 0.5,
        source        TEXT DEFAULT 'seed',
        created_at    TIMESTAMP DEFAULT NOW(),
        UNIQUE(from_concept, to_concept, relation_type)
    )""",
    "CREATE INDEX IF NOT EXISTS wm_rel_from_idx ON wm_relations (from_concept)",
    "CREATE INDEX IF NOT EXISTS wm_rel_to_idx   ON wm_relations (to_concept)",
    """CREATE TABLE IF NOT EXISTS wm_hypotheses (
        id              BIGSERIAL PRIMARY KEY,
        title           TEXT NOT NULL,
        hypothesis      TEXT NOT NULL,
        concepts        JSONB DEFAULT '[]',
        domains         JSONB DEFAULT '[]',
        plausibility    FLOAT,
        novelty_score   FLOAT,
        status          TEXT DEFAULT 'generated',
        evidence        JSONB DEFAULT '[]',
        created_at      TIMESTAMP DEFAULT NOW()
    )""",
]

_INITIALIZED = False


async def _ensure_tables() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    try:
        from db.database import engine
        async with engine.begin() as conn:
            for stmt in _DDL_STATEMENTS:
                await conn.execute(sa_text(stmt))
        _INITIALIZED = True
        logger.info("[world_model] Tables created/verified")
    except Exception as exc:
        logger.warning(f"[world_model] table init failed: {exc}")


class WorldModelStore:

    # ── Initialization & seeding ───────────────────────────────────────────────

    async def initialize(self) -> Dict[str, int]:
        """Create tables and seed with fundamental physics knowledge."""
        await _ensure_tables()
        from world_model.seed_data import SEED_CONCEPTS, SEED_LAWS, SEED_RELATIONS
        c = await self._seed_concepts(SEED_CONCEPTS)
        l = await self._seed_laws(SEED_LAWS)
        r = await self._seed_relations(SEED_RELATIONS)
        logger.info(f"[world_model] Seeded {c} concepts, {l} laws, {r} relations")
        return {"concepts": c, "laws": l, "relations": r}

    async def _seed_concepts(self, concepts: List[PhysicsConcept]) -> int:
        count = 0
        async with AsyncSessionLocal() as session:
            for c in concepts:
                result = await session.execute(
                    sa_text("""
                        INSERT INTO wm_concepts (name, domain, description, aliases, properties, importance)
                        VALUES (:n, :d, :desc, CAST(:al AS jsonb), CAST(:pr AS jsonb), :imp)
                        ON CONFLICT (name) DO NOTHING
                        RETURNING id
                    """),
                    {"n": c.name, "d": c.domain, "desc": c.description,
                     "al": json.dumps(c.aliases), "pr": json.dumps(c.properties),
                     "imp": c.importance},
                )
                if result.fetchone():
                    count += 1
            await session.commit()
        return count

    async def _seed_laws(self, laws: List[PhysicsLaw]) -> int:
        count = 0
        async with AsyncSessionLocal() as session:
            for l in laws:
                result = await session.execute(
                    sa_text("""
                        INSERT INTO wm_laws (name, domain, description, equation, conditions, year, authors)
                        VALUES (:n, :d, :desc, :eq, CAST(:cond AS jsonb), :yr, CAST(:auth AS jsonb))
                        ON CONFLICT (name) DO NOTHING
                        RETURNING id
                    """),
                    {"n": l.name, "d": l.domain, "desc": l.description, "eq": l.equation,
                     "cond": json.dumps(l.conditions), "yr": l.year,
                     "auth": json.dumps(l.authors)},
                )
                if result.fetchone():
                    count += 1
            await session.commit()
        return count

    async def _seed_relations(self, relations: List[PhysicsRelation]) -> int:
        count = 0
        async with AsyncSessionLocal() as session:
            for r in relations:
                result = await session.execute(
                    sa_text("""
                        INSERT INTO wm_relations (from_concept, to_concept, relation_type, description, strength, source)
                        VALUES (:fc, :tc, :rt, :desc, :str, :src)
                        ON CONFLICT (from_concept, to_concept, relation_type) DO NOTHING
                        RETURNING id
                    """),
                    {"fc": r.from_concept, "tc": r.to_concept, "rt": r.relation_type,
                     "desc": r.description, "str": r.strength, "src": r.source},
                )
                if result.fetchone():
                    count += 1
            await session.commit()
        return count

    # ── Concepts ───────────────────────────────────────────────────────────────

    async def add_concept(self, concept: PhysicsConcept) -> bool:
        await _ensure_tables()
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                sa_text("""
                    INSERT INTO wm_concepts (name, domain, description, aliases, properties, importance)
                    VALUES (:n, :d, :desc, CAST(:al AS jsonb), CAST(:pr AS jsonb), :imp)
                    ON CONFLICT (name) DO NOTHING RETURNING id
                """),
                {"n": concept.name, "d": concept.domain, "desc": concept.description,
                 "al": json.dumps(concept.aliases), "pr": json.dumps(concept.properties),
                 "imp": concept.importance},
            )
            await session.commit()
            return bool(result.fetchone())

    async def get_concepts(
        self,
        domain: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        await _ensure_tables()
        where = "WHERE domain = :domain" if domain else ""
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text(f"""
                    SELECT name, domain, description, aliases, importance
                    FROM wm_concepts {where}
                    ORDER BY importance DESC, name
                    LIMIT :lim
                """),
                {"domain": domain, "lim": limit},
            )).fetchall()
        return [{"name": r[0], "domain": r[1], "description": r[2],
                 "aliases": r[3] or [], "importance": r[4]} for r in rows]

    async def search_concepts(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        await _ensure_tables()
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text("""
                    SELECT name, domain, description, importance
                    FROM wm_concepts
                    WHERE name ILIKE :q OR description ILIKE :q
                    ORDER BY importance DESC
                    LIMIT :lim
                """),
                {"q": f"%{query}%", "lim": limit},
            )).fetchall()
        return [{"name": r[0], "domain": r[1], "description": r[2], "importance": r[3]} for r in rows]

    # ── Laws ───────────────────────────────────────────────────────────────────

    async def get_laws(self, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        await _ensure_tables()
        where = "WHERE domain = :domain" if domain else ""
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text(f"""
                    SELECT name, domain, description, equation, year, authors
                    FROM wm_laws {where}
                    ORDER BY name
                """),
                {"domain": domain},
            )).fetchall()
        return [{"name": r[0], "domain": r[1], "description": r[2],
                 "equation": r[3], "year": r[4], "authors": r[5] or []} for r in rows]

    # ── Relations ──────────────────────────────────────────────────────────────

    async def add_relation(self, relation: PhysicsRelation) -> bool:
        await _ensure_tables()
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                sa_text("""
                    INSERT INTO wm_relations (from_concept, to_concept, relation_type, description, strength, source)
                    VALUES (:fc, :tc, :rt, :desc, :str, :src)
                    ON CONFLICT (from_concept, to_concept, relation_type) DO NOTHING RETURNING id
                """),
                {"fc": relation.from_concept, "tc": relation.to_concept,
                 "rt": relation.relation_type, "desc": relation.description,
                 "str": relation.strength, "src": relation.source},
            )
            await session.commit()
            return bool(result.fetchone())

    async def get_relations(
        self,
        concept: Optional[str] = None,
        relation_type: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        await _ensure_tables()
        clauses = []
        params: Dict[str, Any] = {"lim": limit}
        if concept:
            clauses.append("(from_concept = :concept OR to_concept = :concept)")
            params["concept"] = concept
        if relation_type:
            clauses.append("relation_type = :rtype")
            params["rtype"] = relation_type
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text(f"""
                    SELECT from_concept, to_concept, relation_type, description, strength, source
                    FROM wm_relations {where}
                    ORDER BY strength DESC
                    LIMIT :lim
                """),
                params,
            )).fetchall()
        return [{"from": r[0], "to": r[1], "type": r[2],
                 "description": r[3], "strength": r[4], "source": r[5]} for r in rows]

    # ── Hypotheses ─────────────────────────────────────────────────────────────

    async def add_hypothesis(self, h: PhysicsHypothesis) -> int:
        await _ensure_tables()
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                sa_text("""
                    INSERT INTO wm_hypotheses
                        (title, hypothesis, concepts, domains, plausibility, novelty_score, status, evidence)
                    VALUES
                        (:title, :hyp, CAST(:con AS jsonb), CAST(:dom AS jsonb), :pla, :nov, :sta, CAST(:evi AS jsonb))
                    RETURNING id
                """),
                {"title": h.title, "hyp": h.hypothesis,
                 "con": json.dumps(h.concepts), "dom": json.dumps(h.domains),
                 "pla": h.plausibility, "nov": h.novelty_score, "sta": h.status,
                 "evi": json.dumps(h.evidence)},
            )
            row = result.fetchone()
            await session.commit()
            return row[0] if row else -1

    async def get_hypotheses(
        self,
        status: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        await _ensure_tables()
        where = "WHERE status = :status" if status else ""
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text(f"""
                    SELECT id, title, hypothesis, concepts, domains, plausibility, novelty_score, status, created_at
                    FROM wm_hypotheses {where}
                    ORDER BY created_at DESC
                    LIMIT :lim
                """),
                {"status": status, "lim": limit},
            )).fetchall()
        return [{"id": r[0], "title": r[1], "hypothesis": r[2],
                 "concepts": r[3] or [], "domains": r[4] or [],
                 "plausibility": r[5], "novelty_score": r[6],
                 "status": r[7], "created_at": r[8].isoformat() if r[8] else None}
                for r in rows]

    async def update_hypothesis_status(
        self,
        hypothesis_id: int,
        status: str,
        notes: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Update a hypothesis status (confirmed/rejected/partial/generated) and return it."""
        await _ensure_tables()
        valid = {"confirmed", "rejected", "partial", "generated", "validated", "refuted"}
        if status not in valid:
            raise ValueError(f"Invalid status '{status}'. Must be one of: {valid}")
        async with AsyncSessionLocal() as session:
            row = (await session.execute(
                sa_text("""
                    UPDATE wm_hypotheses
                    SET status = :status,
                        evidence = evidence || CAST(:note AS jsonb)
                    WHERE id = :id
                    RETURNING id, title, hypothesis, concepts, domains, plausibility,
                              novelty_score, status, created_at
                """),
                {"status": status, "id": hypothesis_id,
                 "note": json.dumps([notes]) if notes else "[]"},
            )).fetchone()
            await session.commit()
        if not row:
            return None
        return {
            "id": row[0], "title": row[1], "hypothesis": row[2],
            "concepts": row[3] or [], "domains": row[4] or [],
            "plausibility": row[5], "novelty_score": row[6],
            "status": row[7],
            "created_at": row[8].isoformat() if row[8] else None,
        }

    # ── Summary ────────────────────────────────────────────────────────────────

    async def get_summary(self) -> Dict[str, Any]:
        await _ensure_tables()
        async with AsyncSessionLocal() as session:
            def _count(tbl):
                return sa_text(f"SELECT COUNT(*) FROM {tbl}")

            n_concepts = (await session.execute(_count("wm_concepts"))).scalar() or 0
            n_laws      = (await session.execute(_count("wm_laws"))).scalar() or 0
            n_relations = (await session.execute(_count("wm_relations"))).scalar() or 0
            n_hyp       = (await session.execute(_count("wm_hypotheses"))).scalar() or 0

            domain_rows = (await session.execute(
                sa_text("SELECT domain, COUNT(*) FROM wm_concepts GROUP BY domain ORDER BY COUNT(*) DESC")
            )).fetchall()

            contradiction_rows = (await session.execute(
                sa_text("SELECT from_concept, to_concept, description FROM wm_relations WHERE relation_type='contradiction'")
            )).fetchall()

        return {
            "concepts":      n_concepts,
            "laws":          n_laws,
            "relations":     n_relations,
            "hypotheses":    n_hyp,
            "domains":       {r[0]: r[1] for r in domain_rows},
            "contradictions": [{"from": r[0], "to": r[1], "description": r[2]} for r in contradiction_rows],
        }


_store: Optional[WorldModelStore] = None


def get_store() -> WorldModelStore:
    global _store
    if _store is None:
        _store = WorldModelStore()
    return _store
