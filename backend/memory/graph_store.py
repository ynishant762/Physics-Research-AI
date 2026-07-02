"""Neo4j knowledge graph wrapper — batch UNWIND writes, query-result caching."""

from neo4j import AsyncGraphDatabase
import os
from loguru import logger
from typing import List, Dict, Any, Optional
import time
from monitoring.telemetry import trace_db
from utils.circuit_breaker import CircuitBreaker

# Circuit breaker for Neo4j writes.
# Opens after 5 consecutive failures; recovery probe after 60s.
# Read queries (find_related, get_knowledge_gaps, etc.) bypass the breaker
# since they are decorated separately and often called outside the write path.
_neo4j_cb = CircuitBreaker("neo4j", failure_threshold=5, recovery_secs=60.0)


NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "research123")

_CACHE_TTL = 600  # 10 min for read queries
_read_cache: Dict[str, Any] = {}


def _rc_get(key: str) -> Optional[Any]:
    entry = _read_cache.get(key)
    if entry is None:
        return None
    value, exp = entry
    if time.monotonic() > exp:
        del _read_cache[key]
        return None
    return value


def _rc_set(key: str, value: Any):
    _read_cache[key] = (value, time.monotonic() + _CACHE_TTL)


class GraphStore:
    def __init__(self):
        self.driver = None

    async def initialize(self):
        try:
            self.driver = AsyncGraphDatabase.driver(
                NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
            )
            await self._create_constraints()
            logger.info("Neo4j initialized")
        except Exception as e:
            logger.error(f"Neo4j init failed: {e}")

    async def _create_constraints(self):
        queries = [
            "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (c:Concept) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT author_name IF NOT EXISTS FOR (a:Author) REQUIRE a.name IS UNIQUE",
        ]
        async with self.driver.session() as session:
            for q in queries:
                try:
                    await session.run(q)
                except Exception:
                    pass

    async def add_paper(self, paper_id: str, title: str, year: int, authors: List[str],
                        concepts: List[str], methods: List[str]):
        """Add a paper and all its relationships (circuit-breaker protected)."""
        if not self.driver:
            return

        async def _write():
            async with self.driver.session() as session:
                async with await session.begin_transaction() as tx:
                    await tx.run(
                        "MERGE (p:Paper {id: $id}) SET p.title = $title, p.year = $year",
                        id=paper_id, title=title, year=year or 0,
                    )

                    if authors:
                        await tx.run(
                            """
                            UNWIND $names AS name
                            MERGE (a:Author {name: name})
                            WITH a
                            MATCH (p:Paper {id: $paper_id})
                            MERGE (a)-[:AUTHORED]->(p)
                            """,
                            names=list(authors), paper_id=paper_id,
                        )

                    if concepts:
                        await tx.run(
                            """
                            UNWIND $names AS name
                            MERGE (c:Concept {name: name})
                            WITH c
                            MATCH (p:Paper {id: $paper_id})
                            MERGE (p)-[:COVERS]->(c)
                            """,
                            names=list(concepts), paper_id=paper_id,
                        )

                    if methods:
                        await tx.run(
                            """
                            UNWIND $names AS name
                            MERGE (m:Method {name: name})
                            WITH m
                            MATCH (p:Paper {id: $paper_id})
                            MERGE (p)-[:USES]->(m)
                            """,
                            names=list(methods), paper_id=paper_id,
                        )

                    await tx.commit()

        await _neo4j_cb.call(_write, fallback=None, max_retries=2)

        # Invalidate read cache entries that reference this paper's data
        for key in list(_read_cache.keys()):
            if "concept" in key or "gap" in key or "stat" in key:
                del _read_cache[key]

    async def add_papers_batch(self, papers: List[Dict]):
        """Add multiple papers in a single transaction — for bulk ingestion."""
        if not self.driver or not papers:
            return

        async with self.driver.session() as session:
            async with await session.begin_transaction() as tx:
                for p in papers:
                    paper_id = p.get("id", "")
                    if not paper_id:
                        continue

                    await tx.run(
                        "MERGE (paper:Paper {id: $id}) SET paper.title = $title, paper.year = $year",
                        id=paper_id, title=p.get("title", ""), year=p.get("year", 0),
                    )

                    if p.get("authors"):
                        await tx.run(
                            """
                            UNWIND $names AS name
                            MERGE (a:Author {name: name})
                            WITH a
                            MATCH (paper:Paper {id: $paper_id})
                            MERGE (a)-[:AUTHORED]->(paper)
                            """,
                            names=p["authors"], paper_id=paper_id,
                        )

                    if p.get("concepts"):
                        await tx.run(
                            """
                            UNWIND $names AS name
                            MERGE (c:Concept {name: name})
                            WITH c
                            MATCH (paper:Paper {id: $paper_id})
                            MERGE (paper)-[:COVERS]->(c)
                            """,
                            names=p["concepts"], paper_id=paper_id,
                        )

                await tx.commit()

    async def add_citation(self, citing_id: str, cited_id: str):
        if not self.driver:
            return
        async with self.driver.session() as session:
            await session.run(
                """
                MATCH (a:Paper {id: $citing}), (b:Paper {id: $cited})
                MERGE (a)-[:CITES]->(b)
                """,
                citing=citing_id, cited=cited_id,
            )

    @trace_db("neo4j", "find_related")
    async def find_related_papers(self, paper_id: str, depth: int = 2) -> List[Dict]:
        if not self.driver:
            return []
        cache_key = f"related:{paper_id}:{depth}"
        cached = _rc_get(cache_key)
        if cached is not None:
            return cached

        async def _read():
            async with self.driver.session() as session:
                result = await session.run(
                    """
                    MATCH (p:Paper {id: $id})-[:CITES*1..$depth]-(related:Paper)
                    RETURN DISTINCT related.id as id, related.title as title, related.year as year
                    LIMIT 20
                    """,
                    id=paper_id, depth=depth,
                )
                return [{"id": r["id"], "title": r["title"], "year": r["year"]}
                        async for r in result]

        rows = await _neo4j_cb.call(_read, fallback=[]) or []
        _rc_set(cache_key, rows)
        return rows

    @trace_db("neo4j", "find_by_concept")
    async def find_papers_by_concept(self, concept: str) -> List[Dict]:
        if not self.driver:
            return []
        cache_key = f"concept:{concept.lower()}"
        cached = _rc_get(cache_key)
        if cached is not None:
            return cached

        async def _read():
            async with self.driver.session() as session:
                result = await session.run(
                    """
                    MATCH (p:Paper)-[:COVERS]->(c:Concept)
                    WHERE toLower(c.name) CONTAINS toLower($concept)
                    RETURN p.id as id, p.title as title, p.year as year
                    LIMIT 15
                    """,
                    concept=concept,
                )
                return [{"id": r["id"], "title": r["title"], "year": r["year"]}
                        async for r in result]

        rows = await _neo4j_cb.call(_read, fallback=[]) or []
        _rc_set(cache_key, rows)
        return rows

    @trace_db("neo4j", "knowledge_gaps")
    async def get_knowledge_gaps(self) -> List[Dict]:
        if not self.driver:
            return []
        cache_key = "gaps:underexplored"
        cached = _rc_get(cache_key)
        if cached is not None:
            return cached

        async def _read():
            async with self.driver.session() as session:
                result = await session.run(
                    """
                    MATCH (c:Concept)<-[:COVERS]-(p:Paper)
                    WITH c, count(p) as paper_count
                    WHERE paper_count < 3
                    RETURN c.name as concept, paper_count
                    ORDER BY paper_count ASC
                    LIMIT 20
                    """
                )
                return [{"concept": r["concept"], "paper_count": r["paper_count"]}
                        async for r in result]

        rows = await _neo4j_cb.call(_read, fallback=[]) or []
        _rc_set(cache_key, rows)
        return rows

    @trace_db("neo4j", "stats")
    async def get_graph_stats(self) -> Dict:
        if not self.driver:
            return {}
        cache_key = "stats:graph"
        cached = _rc_get(cache_key)
        if cached is not None:
            return cached

        async def _read():
            async with self.driver.session() as session:
                r = await session.run(
                    """
                    MATCH (p:Paper) WITH count(p) as papers
                    MATCH (c:Concept) WITH papers, count(c) as concepts
                    MATCH (a:Author) WITH papers, concepts, count(a) as authors
                    RETURN papers, concepts, authors
                    """
                )
                record = await r.single()
                if record:
                    return {"papers": record["papers"], "concepts": record["concepts"],
                            "authors": record["authors"]}
                return {"papers": 0, "concepts": 0, "authors": 0}

        stats = await _neo4j_cb.call(_read, fallback={"papers": 0, "concepts": 0, "authors": 0}) or {}
        _rc_set(cache_key, stats)
        return stats
