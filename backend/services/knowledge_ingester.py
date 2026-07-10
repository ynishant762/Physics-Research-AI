"""Knowledge Ingester — multi-phase background scheduler for continuous physics learning.

Five independent phases, each with its own configurable interval:

  Phase 1 — Paper deep crawl     (default every  2h, env PAPER_CRAWL_HOURS)
    Cycles round-robin through 12 arXiv physics categories (50 papers/cycle).
    Papers indexed into ChromaDB + Neo4j + EpisodicMemory.
    Each paper also triggers: PDF full-text chunking + citation expansion (depth=1).

  Phase 2 — Web knowledge scrape (default every  6h, env WEB_SCRAPE_HOURS)
    Wikipedia physics articles, HyperPhysics pages, NIST constants.
    Concepts / relations / constants → WorldModelStore + ChromaDB.

  Phase 3 — Knowledge graph build (default every 12h, env GRAPH_BUILD_HOURS)
    Neo4j MERGE pass: connects Concepts that co-appear in ≥2 papers with
    RELATED_TO edges; updates degree; promotes high-degree concepts into
    WorldModelStore.

  Phase 4 — World model sync     (default every 24h, env WM_SYNC_HOURS)
    LLM-generated cross-domain hypotheses written to wm_hypotheses.

  Phase 5 — Dataset ingestion    (default every 48h, env DATASET_INGEST_HOURS)
    Physics datasets from ZENODO REST API (no key needed).
    NASA ADS papers when NASA_ADS_TOKEN env var is set.
    Records indexed into ChromaDB alongside papers.

Phase state (last_run_at, total_items) persists in PostgreSQL table
`ingester_state` so restarts resume correctly.

Poll loop ticks every INGESTER_POLL_SECONDS (default 600 s = 10 min).
"""

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import text

_POLL_SECONDS               = int(os.getenv("INGESTER_POLL_SECONDS",      "600"))
_PAPER_CRAWL_HOURS          = int(os.getenv("PAPER_CRAWL_HOURS",          "2"))
_WEB_SCRAPE_HOURS           = int(os.getenv("WEB_SCRAPE_HOURS",           "6"))
_GRAPH_BUILD_HOURS          = int(os.getenv("GRAPH_BUILD_HOURS",          "12"))
_WM_SYNC_HOURS              = int(os.getenv("WM_SYNC_HOURS",              "24"))
_DATASET_INGEST_HOURS       = int(os.getenv("DATASET_INGEST_HOURS",       "48"))
_CONTRADICTION_DETECT_HOURS = int(os.getenv("CONTRADICTION_DETECT_HOURS", "36"))
_MATH_SCRAPE_HOURS          = int(os.getenv("MATH_SCRAPE_HOURS",          "72"))
_ACTIVE_LEARNING_HOURS      = int(os.getenv("ACTIVE_LEARNING_HOURS",      "12"))

# arXiv categories to rotate through (round-robin, one per paper_crawl cycle)
_ARXIV_CATEGORIES: List[tuple] = [
    ("quant-ph",         "Quantum Physics"),
    ("cond-mat",         "Condensed Matter Physics"),
    ("hep-th",           "High Energy Physics - Theory"),
    ("hep-ph",           "High Energy Physics - Phenomenology"),
    ("gr-qc",            "General Relativity and Quantum Cosmology"),
    ("astro-ph",         "Astrophysics"),
    ("physics.class-ph", "Classical Physics"),
    ("physics.optics",   "Optics"),
    ("physics.flu-dyn",  "Fluid Dynamics"),
    ("physics.plasm-ph", "Plasma Physics"),
    ("nucl-th",          "Nuclear Theory"),
    ("math-ph",          "Mathematical Physics"),
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class KnowledgeIngester:
    """
    Continuous learning scheduler — four phases of knowledge ingestion.

    Lifecycle (mirrors BackgroundCurator):
        ingester = KnowledgeIngester(vector_store, graph_store, ws_manager)
        await ingester.start()   # server startup
        ...
        await ingester.stop()    # server shutdown
    """

    def __init__(
        self,
        vector_store=None,
        graph_store=None,
        ws_manager=None,
    ):
        self.vector_store = vector_store
        self.graph_store  = graph_store
        self.ws_manager   = ws_manager

        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._table_ready = False

        # Cumulative stats for status endpoint
        self._stats: Dict[str, Any] = {
            "papers_indexed":        0,
            "concepts_stored":       0,
            "relations_added":       0,
            "hypotheses_added":      0,
            "datasets_indexed":      0,
            "contradictions_found":  0,
            "math_items_indexed":    0,
            "active_topics_watched": 0,
            "last_paper_crawl":          None,
            "last_web_scrape":           None,
            "last_graph_build":          None,
            "last_wm_sync":              None,
            "last_dataset_ingest":       None,
            "last_contradiction_detect": None,
            "last_math_scrape":          None,
            "last_active_learning":      None,
        }

        self._phase_last_run: Dict[str, Optional[datetime]] = {
            "paper_crawl":          None,
            "web_scrape":           None,
            "graph_build":          None,
            "wm_sync":              None,
            "dataset_ingest":       None,
            "contradiction_detect": None,
            "math_scrape":          None,
            "active_learning":      None,
        }
        self._arxiv_idx = 0   # round-robin index into _ARXIV_CATEGORIES

    # ── DB state ─────────────────────────────────────────────────────────────

    async def _ensure_table(self) -> None:
        if self._table_ready:
            return
        from db.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            await session.execute(text("""
                CREATE TABLE IF NOT EXISTS ingester_state (
                    phase       TEXT PRIMARY KEY,
                    last_run_at TIMESTAMPTZ,
                    total_items INT NOT NULL DEFAULT 0,
                    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """))
            await session.commit()
        self._table_ready = True
        await self._load_phase_state()

    async def _load_phase_state(self) -> None:
        from db.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                text("SELECT phase, last_run_at FROM ingester_state")
            )
            for phase, last_run in result.fetchall():
                if phase in self._phase_last_run:
                    self._phase_last_run[phase] = _to_utc(last_run)
        logger.debug(f"[ingester] Loaded phase state: {self._phase_last_run}")

    async def _save_phase_state(self, phase: str, items: int) -> None:
        from db.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            await session.execute(text("""
                INSERT INTO ingester_state (phase, last_run_at, total_items, updated_at)
                VALUES (:phase, NOW(), :items, NOW())
                ON CONFLICT (phase) DO UPDATE SET
                    last_run_at  = NOW(),
                    total_items  = ingester_state.total_items + EXCLUDED.total_items,
                    updated_at   = NOW()
            """), {"phase": phase, "items": items})
            await session.commit()
        self._phase_last_run[phase] = _utcnow()

    def _is_due(self, phase: str, interval_hours: int) -> bool:
        last = self._phase_last_run.get(phase)
        if last is None:
            return True
        return (_utcnow() - last).total_seconds() >= interval_hours * 3600

    # ── Phase 1: Paper deep crawl ─────────────────────────────────────────────

    async def _run_paper_crawl(self) -> int:
        cat_id, cat_name = _ARXIV_CATEGORIES[self._arxiv_idx % len(_ARXIV_CATEGORIES)]
        self._arxiv_idx += 1
        logger.info(f"[ingester] Paper crawl: '{cat_name}' ({cat_id})")

        papers = await self._fetch_arxiv_category(cat_id, max_results=50)
        if not papers:
            return 0

        await self._index_papers(papers)

        try:
            from memory.episodic import EpisodicMemory
            mem = EpisodicMemory(project_id="global")
            await mem.record("ingester_paper_crawl", {
                "category":      cat_id,
                "category_name": cat_name,
                "papers_found":  len(papers),
                "cycle_at":      _utcnow().isoformat(),
            })
        except Exception as e:
            logger.debug(f"[ingester] episodic record failed: {e}")

        # Also extract knowledge from new papers immediately
        if self.vector_store and self.graph_store:
            try:
                from agents.knowledge_extractor import KnowledgeExtractorAgent
                extractor = KnowledgeExtractorAgent(self.vector_store, self.graph_store)
                await extractor.extract_from_papers(papers[:10])
            except Exception as e:
                logger.debug(f"[ingester] knowledge extraction failed: {e}")

        # Build typed KG fragments from each paper's abstract (3 per cycle)
        try:
            from agents.knowledge_graph_builder import get_kg_builder
            builder = get_kg_builder()
            for paper in papers[:3]:
                abstract = paper.get("abstract", "")
                if not abstract:
                    continue
                await builder.build_from_paper_id(
                    paper_id=paper.get("arxiv_id") or paper.get("doi") or "unknown",
                    abstract=abstract,
                    title=paper.get("title", ""),
                )
        except Exception as e:
            logger.debug(f"[ingester] kg build failed: {e}")

        await self._broadcast("ingester_paper_crawl", {
            "category":        cat_name,
            "papers_indexed":  len(papers),
        })
        self._stats["papers_indexed"] += len(papers)
        return len(papers)

    async def _fetch_arxiv_category(
        self, category: str, max_results: int = 50
    ) -> List[Dict]:
        try:
            import arxiv
            client = arxiv.Client(num_retries=2, delay_seconds=3.0)
            search = arxiv.Search(
                query=f"cat:{category}",
                max_results=max_results,
                sort_by=arxiv.SortCriterion.SubmittedDate,
            )
            papers = []
            for result in client.results(search):
                arxiv_id = result.entry_id.split("/abs/")[-1]
                arxiv_id = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id
                papers.append({
                    "arxiv_id":  arxiv_id,
                    "title":     result.title,
                    "abstract":  result.summary,
                    "authors":   [a.name for a in result.authors[:5]],
                    "year":      result.published.year,
                    "published": result.published.isoformat(),
                    "url":       result.pdf_url or result.entry_id,
                    "source":    "arxiv",
                    "category":  category,
                })
            return papers
        except Exception as e:
            logger.warning(f"[ingester] arXiv fetch '{category}' failed: {e}")
            return []

    async def _index_papers(self, papers: List[Dict]) -> None:
        if not papers or not self.vector_store:
            return
        try:
            from agents.search import SearchAgent
            agent = SearchAgent(self.vector_store, self.graph_store)
            await agent._index_papers_parallel(papers)
        except Exception as e:
            logger.warning(f"[ingester] paper indexing failed: {e}")

    # ── Phase 2: Web knowledge scrape ─────────────────────────────────────────

    async def _run_web_scrape(self) -> int:
        logger.info("[ingester] Web scrape phase starting")
        try:
            from world_model.model_store import get_store as _get_wm
            wm = _get_wm()
        except Exception as e:
            logger.warning(f"[ingester] WorldModelStore unavailable: {e}")
            wm = None

        from agents.web_scraper_agent import WebScraperAgent
        scraper = WebScraperAgent(vector_store=self.vector_store, world_model=wm)
        try:
            result = await scraper.run_full_scrape()
        except Exception as e:
            logger.error(f"[ingester] Web scrape failed: {e}")
            await scraper.close()
            return 0

        total = result.get("concepts_stored", 0) + result.get("constants_stored", 0)
        self._stats["concepts_stored"] += total
        self._stats["relations_added"] += result.get("relations_stored", 0)

        await self._broadcast("ingester_web_scrape", {
            "concepts_stored":  result.get("concepts_stored", 0),
            "constants_stored": result.get("constants_stored", 0),
            "relations_stored": result.get("relations_stored", 0),
        })
        return total

    # ── Phase 3: Knowledge graph build ────────────────────────────────────────

    async def _run_graph_build(self) -> int:
        """
        Enrich Neo4j with concept co-occurrence edges and degree centrality.
        Concepts appearing together in ≥2 papers get a RELATED_TO edge.
        High-degree concepts are promoted into WorldModelStore.
        """
        logger.info("[ingester] Knowledge graph build phase starting")
        if not self.graph_store or not self.graph_store.driver:
            logger.debug("[ingester] Graph store unavailable — skipping graph build")
            return 0

        edges_added = 0
        try:
            async with self.graph_store.driver.session() as session:
                # Create RELATED_TO edges from concept co-occurrences
                result = await session.run("""
                    MATCH (c1:Concept)<-[:COVERS]-(p:Paper)-[:COVERS]->(c2:Concept)
                    WHERE c1.name < c2.name
                    WITH c1, c2, count(p) AS shared_papers
                    WHERE shared_papers >= 2
                    MERGE (c1)-[r:RELATED_TO]-(c2)
                    ON CREATE SET r.weight = shared_papers, r.source = 'co_occurrence'
                    ON MATCH  SET r.weight = shared_papers
                    RETURN count(r) AS edges
                """)
                record = await result.single()
                if record:
                    edges_added = record["edges"]

                # Update degree centrality on each Concept node
                await session.run("""
                    MATCH (c:Concept)
                    SET c.degree = size((c)--())
                """)

                # Fetch high-degree concepts for WorldModel promotion
                top_result = await session.run("""
                    MATCH (c:Concept)
                    WHERE c.degree IS NOT NULL AND c.degree > 3
                    RETURN c.name AS name, c.degree AS degree
                    ORDER BY c.degree DESC
                    LIMIT 200
                """)
                top_records = [r.data() async for r in top_result]

            if top_records:
                await self._promote_top_concepts(top_records)

        except Exception as e:
            logger.warning(f"[ingester] Graph build failed: {e}")

        self._stats["relations_added"] += edges_added
        await self._broadcast("ingester_graph_build", {"relations_added": edges_added})
        logger.info(f"[ingester] Graph build done: {edges_added} RELATED_TO edges")
        return edges_added

    async def _promote_top_concepts(self, top_records: List[Dict]) -> None:
        """Upsert high-degree Neo4j concepts into WorldModelStore."""
        try:
            from world_model.model_store import get_store as _get_wm
            from world_model.schema import PhysicsConcept
            from agents.web_scraper_agent import detect_domain
            wm = _get_wm()
            for rec in top_records[:100]:
                name   = rec.get("name", "")
                degree = rec.get("degree", 0)
                if not name or len(name) < 3:
                    continue
                importance = min(1.0, 0.3 + (degree / 50.0) * 0.7)
                try:
                    await wm.add_concept(PhysicsConcept(
                        name=name,
                        domain=detect_domain("", name),
                        description=f"High-connectivity physics concept (co-occurrence degree={degree})",
                        aliases=[],
                        properties={"source": "graph_analysis", "degree": degree},
                        importance=importance,
                    ))
                except Exception:
                    pass
        except Exception as e:
            logger.debug(f"[ingester] promote_top_concepts failed: {e}")

    # ── Phase 4: World model sync ─────────────────────────────────────────────

    async def _run_wm_sync(self) -> int:
        """
        Generate cross-domain physics hypotheses from recently crawled categories
        and persist them in wm_hypotheses.
        """
        logger.info("[ingester] World model sync phase starting")
        hypotheses_added = 0
        try:
            from memory.episodic import EpisodicMemory
            from world_model.model_store import get_store as _get_wm
            from world_model.schema import PhysicsHypothesis

            wm  = _get_wm()
            mem = EpisodicMemory(project_id="global")
            recent = await mem.recall_recent(event_type="ingester_paper_crawl", limit=20)
            if not recent:
                logger.debug("[ingester] No recent crawl events — skipping WM sync")
                return 0

            categories = list({
                r.get("event_data", {}).get("category_name", "")
                for r in recent
                if r.get("event_data", {}).get("category_name")
            })
            if len(categories) < 2:
                return 0

            sem = asyncio.Semaphore(2)

            async def _gen(cat_a: str, cat_b: str) -> Optional[Dict]:
                async with sem:
                    return await self._generate_hypothesis(cat_a, cat_b)

            pairs = [
                (categories[i], categories[j])
                for i in range(min(len(categories), 4))
                for j in range(i + 1, min(len(categories), 4))
            ]
            hyp_results = await asyncio.gather(
                *[_gen(a, b) for a, b in pairs], return_exceptions=True
            )

            for hyp in hyp_results:
                if not isinstance(hyp, dict) or not hyp.get("hypothesis"):
                    continue
                try:
                    await wm.add_hypothesis(PhysicsHypothesis(
                        title=hyp.get("title", "Cross-domain hypothesis"),
                        hypothesis=hyp["hypothesis"],
                        concepts=hyp.get("concepts", []),
                        domains=hyp.get("domains", []),
                        plausibility=hyp.get("plausibility", 0.5),
                        novelty_score=hyp.get("novelty_score", 0.5),
                        status="generated",
                        evidence=[],
                    ))
                    hypotheses_added += 1
                except Exception as e:
                    logger.debug(f"[ingester] hypothesis store failed: {e}")

        except Exception as e:
            logger.warning(f"[ingester] WM sync failed: {e}")

        self._stats["hypotheses_added"] += hypotheses_added
        await self._broadcast("ingester_wm_sync", {"hypotheses_added": hypotheses_added})
        logger.info(f"[ingester] WM sync done: {hypotheses_added} hypotheses")
        return hypotheses_added

    async def _generate_hypothesis(self, domain_a: str, domain_b: str) -> Optional[Dict]:
        try:
            from utils.llm import ollama_chat
            prompt = (
                f"Generate one specific, testable research hypothesis connecting "
                f"'{domain_a}' and '{domain_b}' in physics. "
                "Return JSON only: "
                "{\"title\": \"...\", \"hypothesis\": \"...\", "
                "\"concepts\": [\"...\"], \"domains\": [\"...\"], "
                "\"plausibility\": 0.0-1.0, \"novelty_score\": 0.0-1.0}"
            )
            response = await ollama_chat(
                prompt=prompt,
                system="You are a physics research hypothesis generator. Return only valid JSON.",
                temperature=0.7,
                task_type="hypothesis",
            )
            clean = response.strip().strip("```json").strip("```").strip()
            return json.loads(clean)
        except Exception as e:
            logger.debug(f"[ingester] hypothesis generation failed ({domain_a}↔{domain_b}): {e}")
            return None

    # ── Phase 5: Dataset ingestion ────────────────────────────────────────────

    async def _run_dataset_ingest(self) -> int:
        """Fetch physics datasets from ZENODO and (optionally) NASA ADS."""
        logger.info("[ingester] Dataset ingestion phase starting")
        total = 0

        try:
            total += await self._fetch_zenodo_datasets()
        except Exception as e:
            logger.warning(f"[ingester] ZENODO fetch failed: {e}")

        nasa_token = os.getenv("NASA_ADS_TOKEN")
        if nasa_token:
            try:
                total += await self._fetch_nasa_ads(nasa_token)
            except Exception as e:
                logger.warning(f"[ingester] NASA ADS fetch failed: {e}")
        else:
            logger.debug("[ingester] NASA_ADS_TOKEN not set — skipping NASA ADS")

        self._stats["datasets_indexed"] += total
        await self._broadcast("ingester_dataset_ingest", {"datasets_indexed": total})
        logger.info(f"[ingester] Dataset ingestion done: {total} records")
        return total

    async def _fetch_zenodo_datasets(self) -> int:
        """Fetch recent physics datasets from ZENODO REST API (no key needed)."""
        import httpx
        count = 0
        keywords = [
            "quantum physics", "condensed matter",
            "high energy physics", "astrophysics",
        ]
        async with httpx.AsyncClient(timeout=20.0) as client:
            for keyword in keywords:
                try:
                    resp = await client.get(
                        "https://zenodo.org/api/records",
                        params={
                            "q": keyword,
                            "type": "dataset",
                            "page": 1,
                            "size": 10,
                            "sort": "mostrecent",
                        },
                        headers={"User-Agent": "PhysicsResearchAI/1.0"},
                    )
                    if resp.status_code != 200:
                        continue
                    papers: List[Dict] = []
                    for hit in resp.json().get("hits", {}).get("hits", []):
                        meta = hit.get("metadata", {})
                        title = meta.get("title", "")
                        if not title:
                            continue
                        year = None
                        pub_date = meta.get("publication_date", "")
                        if pub_date:
                            try:
                                year = int(pub_date[:4])
                            except ValueError:
                                pass
                        papers.append({
                            "title":    title,
                            "abstract": (meta.get("description") or "")[:500],
                            "authors":  [c.get("name", "") for c in meta.get("creators", [])[:5]],
                            "year":     year,
                            "doi":      meta.get("doi", ""),
                            "url":      hit.get("links", {}).get("self", ""),
                            "source":   "zenodo",
                            "arxiv_id": None,
                        })
                    if papers:
                        await self._index_papers(papers)
                        count += len(papers)
                    await asyncio.sleep(0.5)
                except Exception as e:
                    logger.debug(f"[zenodo] '{keyword}' failed: {e}")
        return count

    async def _fetch_nasa_ads(self, token: str) -> int:
        """Fetch physics papers from NASA ADS (requires token in NASA_ADS_TOKEN)."""
        import httpx
        count = 0
        queries = [
            "property:refereed AND collection:astronomy",
            "title:quantum AND property:refereed",
        ]
        async with httpx.AsyncClient(timeout=20.0) as client:
            for q in queries:
                try:
                    resp = await client.get(
                        "https://api.adsabs.harvard.edu/v1/search/query",
                        params={
                            "q": q,
                            "fl": "title,abstract,author,year,identifier,citation_count,bibcode",
                            "rows": 15,
                            "sort": "date desc",
                        },
                        headers={
                            "Authorization": f"Bearer {token}",
                            "User-Agent": "PhysicsResearchAI/1.0",
                        },
                    )
                    if resp.status_code != 200:
                        continue
                    papers: List[Dict] = []
                    for doc in resp.json().get("response", {}).get("docs", []):
                        title = (doc.get("title") or [""])[0]
                        if not title:
                            continue
                        arxiv_id = None
                        for ident in doc.get("identifier", []):
                            if ident.startswith("arXiv:"):
                                arxiv_id = ident.replace("arXiv:", "").split("v")[0]
                                break
                        papers.append({
                            "title":     title,
                            "abstract":  doc.get("abstract", ""),
                            "authors":   (doc.get("author") or [])[:5],
                            "year":      doc.get("year"),
                            "arxiv_id":  arxiv_id,
                            "url":       f"https://ui.adsabs.harvard.edu/abs/{doc.get('bibcode', '')}",
                            "citations": doc.get("citation_count", 0),
                            "source":    "nasa_ads",
                        })
                    if papers:
                        await self._index_papers(papers)
                        count += len(papers)
                    await asyncio.sleep(1.0)
                except Exception as e:
                    logger.debug(f"[nasa_ads] query failed: {e}")
        return count

    # ── Phase 7: Math knowledge scrape (DLMF + Physics SE) ───────────────────

    async def _run_math_scrape(self) -> int:
        """Scrape DLMF and Physics StackExchange for structured math knowledge."""
        logger.info("[ingester] Math knowledge scrape phase starting")
        try:
            from agents.math_knowledge_scraper import get_math_knowledge_scraper
            from world_model.model_store import get_store as _get_wm
            wm = _get_wm()
            scraper = get_math_knowledge_scraper(
                vector_store=self.vector_store,
                world_model=wm,
                graph_store=self.graph_store,
            )
            result = await scraper.run_full_scrape()
            total = result.get("total", 0)
            self._stats["math_items_indexed"] += total
            await self._broadcast("ingester_math_scrape", result)
            logger.info(f"[ingester] Math scrape done: {total} items")
            return total
        except Exception as e:
            logger.warning(f"[ingester] Math scrape failed: {e}")
            return 0

    # ── Phase 8: Active learning prioritization ────────────────────────────────

    async def _run_active_learning(self) -> int:
        """Process the active learning queue and watch weak topics."""
        logger.info("[ingester] Active learning phase starting")
        try:
            from agents.active_learner import get_active_learner
            learner = get_active_learner()
            curator = getattr(self, "_curator_ref", None)
            result = await learner.run_prioritization(curator=curator, max_topics=15)
            watched = result.get("watched", 0)
            self._stats["active_topics_watched"] += watched
            await self._broadcast("ingester_active_learning", result)
            logger.info(f"[ingester] Active learning done: {watched} topics watched")
            return watched
        except Exception as e:
            logger.warning(f"[ingester] Active learning failed: {e}")
            return 0

    # ── Phase 6: Contradiction detection ─────────────────────────────────────

    async def _run_contradiction_detect(self) -> int:
        """
        Compare recent claims from extracted papers and detect contradictions.
        Persists CONTRADICTS Neo4j edges + rows in the `contradictions` table.
        """
        logger.info("[ingester] Contradiction detection phase starting")
        try:
            from agents.contradiction_detector import get_contradiction_detector
            detector = get_contradiction_detector(graph_store=self.graph_store)
            result = await detector.run(limit_claims=300)
            found = result.get("contradictions_found", 0)
            self._stats["contradictions_found"] += found
            await self._broadcast("ingester_contradiction_detect", {
                "pairs_evaluated":    result.get("pairs_evaluated", 0),
                "contradictions_found": found,
            })
            logger.info(
                f"[ingester] Contradiction detect done: "
                f"{result.get('pairs_evaluated',0)} pairs → {found} contradictions"
            )
            return found
        except Exception as e:
            logger.warning(f"[ingester] Contradiction detection failed: {e}")
            return 0

    # ── Broadcast ─────────────────────────────────────────────────────────────

    async def _broadcast(self, event_type: str, data: Dict) -> None:
        if not self.ws_manager:
            return
        try:
            await self.ws_manager.broadcast({
                "type":      event_type,
                "data":      data,
                "timestamp": _utcnow().isoformat(),
            })
        except Exception:
            pass

    # ── Cycle orchestration ───────────────────────────────────────────────────

    async def run_cycle(self) -> Dict[str, Any]:
        """Run any phases that are currently due; return per-phase result counts."""
        await self._ensure_table()
        results: Dict[str, Any] = {}

        if self._is_due("paper_crawl", _PAPER_CRAWL_HOURS):
            count = await self._run_paper_crawl()
            await self._save_phase_state("paper_crawl", count)
            results["paper_crawl"] = count
            self._stats["last_paper_crawl"] = _utcnow().isoformat()

        if self._is_due("web_scrape", _WEB_SCRAPE_HOURS):
            count = await self._run_web_scrape()
            await self._save_phase_state("web_scrape", count)
            results["web_scrape"] = count
            self._stats["last_web_scrape"] = _utcnow().isoformat()

        if self._is_due("graph_build", _GRAPH_BUILD_HOURS):
            count = await self._run_graph_build()
            await self._save_phase_state("graph_build", count)
            results["graph_build"] = count
            self._stats["last_graph_build"] = _utcnow().isoformat()

        if self._is_due("wm_sync", _WM_SYNC_HOURS):
            count = await self._run_wm_sync()
            await self._save_phase_state("wm_sync", count)
            results["wm_sync"] = count
            self._stats["last_wm_sync"] = _utcnow().isoformat()

        if self._is_due("dataset_ingest", _DATASET_INGEST_HOURS):
            count = await self._run_dataset_ingest()
            await self._save_phase_state("dataset_ingest", count)
            results["dataset_ingest"] = count
            self._stats["last_dataset_ingest"] = _utcnow().isoformat()

        if self._is_due("contradiction_detect", _CONTRADICTION_DETECT_HOURS):
            count = await self._run_contradiction_detect()
            await self._save_phase_state("contradiction_detect", count)
            results["contradiction_detect"] = count
            self._stats["last_contradiction_detect"] = _utcnow().isoformat()

        if self._is_due("math_scrape", _MATH_SCRAPE_HOURS):
            count = await self._run_math_scrape()
            await self._save_phase_state("math_scrape", count)
            results["math_scrape"] = count
            self._stats["last_math_scrape"] = _utcnow().isoformat()

        if self._is_due("active_learning", _ACTIVE_LEARNING_HOURS):
            count = await self._run_active_learning()
            await self._save_phase_state("active_learning", count)
            results["active_learning"] = count
            self._stats["last_active_learning"] = _utcnow().isoformat()

        return results

    # ── Background loop ───────────────────────────────────────────────────────

    async def _loop(self) -> None:
        logger.info(f"[ingester] Loop started (poll every {_POLL_SECONDS}s)")
        while self._running:
            try:
                results = await self.run_cycle()
                if results:
                    logger.info(f"[ingester] Cycle results: {results}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[ingester] Unhandled cycle error: {e}")
            try:
                await asyncio.sleep(_POLL_SECONDS)
            except asyncio.CancelledError:
                break

    async def start(self) -> None:
        """Start the background ingestion loop (idempotent)."""
        if self._task and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("[ingester] Knowledge ingester started")

    async def stop(self) -> None:
        """Gracefully stop the ingestion loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("[ingester] Knowledge ingester stopped")

    # ── Status ────────────────────────────────────────────────────────────────

    def status(self) -> Dict[str, Any]:
        running = self._running and bool(self._task) and not self._task.done()
        phase_intervals = {
            "paper_crawl":          _PAPER_CRAWL_HOURS,
            "web_scrape":           _WEB_SCRAPE_HOURS,
            "graph_build":          _GRAPH_BUILD_HOURS,
            "wm_sync":              _WM_SYNC_HOURS,
            "dataset_ingest":       _DATASET_INGEST_HOURS,
            "contradiction_detect": _CONTRADICTION_DETECT_HOURS,
            "math_scrape":          _MATH_SCRAPE_HOURS,
            "active_learning":      _ACTIVE_LEARNING_HOURS,
        }
        phases = {}
        now = _utcnow()
        for phase, hours in phase_intervals.items():
            last = self._phase_last_run.get(phase)
            if last is None:
                remaining_h = 0.0
                overdue = True
            else:
                remaining_h = max(0.0, hours - (now - last).total_seconds() / 3600)
                overdue = remaining_h <= 0
            phases[phase] = {
                "interval_hours": hours,
                "last_run":       str(last) if last else "never",
                "next_run_eta":   f"{remaining_h:.1f}h" if remaining_h > 0 else "immediately",
                "overdue":        overdue,
            }
        return {
            "running":             running,
            "poll_interval_seconds": _POLL_SECONDS,
            "phases":              phases,
            "stats":               self._stats,
            "arxiv_categories_total": len(_ARXIV_CATEGORIES),
            "next_arxiv_category": _ARXIV_CATEGORIES[self._arxiv_idx % len(_ARXIV_CATEGORIES)][1],
        }
