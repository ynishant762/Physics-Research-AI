"""MathKnowledgeScraper — ingest structured math/physics knowledge from free sources.

Sources:
  1. DLMF (Digital Library of Mathematical Functions) — nist.gov
     Authoritative reference for special functions, identities, series expansions.
     Scraped from the DLMF JSON API at https://dlmf.nist.gov/search/
     and individual chapter pages.

  2. Physics StackExchange — api.stackexchange.com
     High-quality community Q&A, sorted by votes.
     Free API, 10k requests/day without key (300 with key).

Both sources are indexed into ChromaDB and WorldModelStore.
DLMF equations also go into the `equations` table via EquationExtractorAgent.

Rate limiting:
  - DLMF: 1 req/s (polite crawl, public resource)
  - StackExchange: 0.5 req/s (free tier has burst limits)
"""

import asyncio
import re
from typing import Dict, List, Optional

import httpx
from loguru import logger

# DLMF chapters with their physics/math relevance
_DLMF_CHAPTERS = [
    (1,  "Algebraic and Analytic Methods"),
    (4,  "Elementary Functions"),
    (5,  "Gamma Function"),
    (6,  "Exponential, Logarithmic, Sine and Cosine Integrals"),
    (7,  "Error Functions"),
    (9,  "Airy and Related Functions"),
    (10, "Bessel Functions"),
    (13, "Confluent Hypergeometric Functions"),
    (14, "Legendre and Related Functions"),
    (18, "Orthogonal Polynomials"),
    (20, "Theta Functions"),
    (22, "Jacobian Elliptic Functions"),
    (25, "Zeta and Related Functions"),
    (33, "Coulomb Functions"),
]

_SE_PHYSICS_TAGS = [
    "quantum-mechanics", "electromagnetism", "thermodynamics",
    "general-relativity", "statistical-mechanics", "condensed-matter",
    "particle-physics", "fluid-dynamics", "optics",
]

_DLMF_HEADERS = {
    "User-Agent": "PhysicsResearchAI/1.0 (educational; mailto:physics@research.ai)"
}
_SE_HEADERS = {
    "User-Agent": "PhysicsResearchAI/1.0"
}


class MathKnowledgeScraper:
    """
    Scrapes DLMF and Physics StackExchange and indexes results into
    ChromaDB (vector store) and WorldModelStore.
    """

    def __init__(self, vector_store=None, world_model=None, graph_store=None):
        self.vs = vector_store
        self.wm = world_model
        self.gs = graph_store

    async def run_full_scrape(self) -> Dict:
        """Run DLMF + SE scrape. Returns counts."""
        dlmf_count = await self.scrape_dlmf()
        se_count    = await self.scrape_stackexchange()
        total = dlmf_count + se_count
        logger.info(f"[math_scraper] Done: {dlmf_count} DLMF + {se_count} SE = {total} total")
        return {"dlmf_indexed": dlmf_count, "se_indexed": se_count, "total": total}

    # ── DLMF ──────────────────────────────────────────────────────────────────

    async def scrape_dlmf(self) -> int:
        """Scrape DLMF chapter summaries and index them."""
        count = 0
        async with httpx.AsyncClient(
            timeout=20.0,
            headers=_DLMF_HEADERS,
            follow_redirects=True,
        ) as client:
            for chapter_num, chapter_title in _DLMF_CHAPTERS:
                try:
                    items = await self._fetch_dlmf_chapter(client, chapter_num, chapter_title)
                    for item in items:
                        await self._index_dlmf_item(item)
                        count += 1
                    await asyncio.sleep(1.2)  # polite rate limit
                except Exception as e:
                    logger.debug(f"[dlmf] chapter {chapter_num} failed: {e}")
        return count

    async def _fetch_dlmf_chapter(
        self, client: httpx.AsyncClient, chapter: int, title: str
    ) -> List[Dict]:
        """
        Fetch a DLMF chapter overview page and extract key formulas/descriptions.
        Returns a list of indexable items.
        """
        try:
            # DLMF search API (returns JSON)
            resp = await client.get(
                f"https://dlmf.nist.gov/search/search",
                params={"q": title, "vis": "0"},
                timeout=15.0,
            )
            items = []
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    for hit in (data.get("results") or [])[:5]:
                        text = hit.get("text") or hit.get("title") or ""
                        url  = hit.get("url", f"https://dlmf.nist.gov/{chapter}")
                        if text.strip():
                            items.append({
                                "title":    f"DLMF §{chapter}: {title} — {hit.get('title', '')}",
                                "abstract": _clean_html(text)[:800],
                                "source":   "dlmf",
                                "url":      f"https://dlmf.nist.gov{url}" if url.startswith("/") else url,
                                "year":     None,
                                "authors":  ["NIST"],
                                "domain":   "mathematics",
                            })
                except Exception:
                    pass

            # Fallback: index chapter as a single entry
            if not items:
                items.append({
                    "title":    f"DLMF Chapter {chapter}: {title}",
                    "abstract": f"NIST Digital Library of Mathematical Functions — {title}. "
                                f"Reference chapter for {title.lower()} used in physics.",
                    "source":   "dlmf",
                    "url":      f"https://dlmf.nist.gov/{chapter}",
                    "year":     None,
                    "authors":  ["NIST"],
                    "domain":   "mathematics",
                })
            return items

        except Exception as e:
            logger.debug(f"[dlmf] chapter {chapter} fetch failed: {e}")
            return []

    async def _index_dlmf_item(self, item: Dict) -> None:
        if not self.vs:
            return
        paper_id = f"dlmf:{re.sub(r'[^a-z0-9]', '_', item['title'].lower())[:60]}"
        text = f"{item['title']}\n\n{item['abstract']}"
        meta = {
            "title":   item["title"],
            "source":  "dlmf",
            "url":     item.get("url", ""),
            "authors": "NIST",
            "year":    "",
        }
        try:
            await self.vs.upsert_paper(paper_id=paper_id, text=text, metadata=meta)
        except Exception as e:
            logger.debug(f"[dlmf] index failed: {e}")

        # Add to WorldModel as a mathematical concept
        if self.wm:
            try:
                from world_model.schema import PhysicsConcept
                await self.wm.add_concept(PhysicsConcept(
                    name=item["title"][:100],
                    domain="mathematics",
                    description=item["abstract"][:300],
                    aliases=[],
                    properties={"source": "dlmf", "url": item.get("url", "")},
                    importance=0.7,
                ))
            except Exception:
                pass

    # ── Physics StackExchange ──────────────────────────────────────────────────

    async def scrape_stackexchange(self) -> int:
        """Fetch top-voted physics questions from SE API and index Q+A pairs."""
        count = 0
        async with httpx.AsyncClient(timeout=20.0, headers=_SE_HEADERS) as client:
            for tag in _SE_PHYSICS_TAGS:
                try:
                    items = await self._fetch_se_questions(client, tag, page_size=10)
                    for item in items:
                        await self._index_se_item(item)
                        count += 1
                    await asyncio.sleep(2.0)  # SE free-tier rate limit
                except Exception as e:
                    logger.debug(f"[se] tag '{tag}' failed: {e}")
        return count

    async def _fetch_se_questions(
        self,
        client: httpx.AsyncClient,
        tag: str,
        page_size: int = 10,
    ) -> List[Dict]:
        try:
            resp = await client.get(
                "https://api.stackexchange.com/2.3/questions",
                params={
                    "order":     "desc",
                    "sort":      "votes",
                    "tagged":    tag,
                    "site":      "physics",
                    "filter":    "withbody",
                    "pagesize":  page_size,
                },
                timeout=15.0,
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            items = []
            for q in data.get("items", []):
                if not q.get("is_answered"):
                    continue
                title   = q.get("title", "")
                body    = _clean_html(q.get("body", ""))[:600]
                # Accepted answer body
                answers = q.get("answers", [])
                best_ans = ""
                if answers:
                    accepted = next((a for a in answers if a.get("is_accepted")), answers[0])
                    best_ans = _clean_html(accepted.get("body", ""))[:600]

                combined = f"Q: {title}\n\n{body}"
                if best_ans:
                    combined += f"\n\nA: {best_ans}"

                items.append({
                    "title":    title,
                    "abstract": combined,
                    "source":   "physics_stackexchange",
                    "url":      q.get("link", ""),
                    "year":     None,
                    "authors":  [q.get("owner", {}).get("display_name", "Community")],
                    "votes":    q.get("score", 0),
                    "tag":      tag,
                })
            return items
        except Exception as e:
            logger.debug(f"[se] API call failed for tag '{tag}': {e}")
            return []

    async def _index_se_item(self, item: Dict) -> None:
        if not self.vs:
            return
        paper_id = f"se:{re.sub(r'[^a-z0-9]', '_', item['title'].lower())[:60]}"
        text = item["abstract"]
        meta = {
            "title":   item["title"][:300],
            "source":  "physics_stackexchange",
            "url":     item.get("url", ""),
            "authors": item["authors"][0] if item.get("authors") else "Community",
            "year":    "",
        }
        try:
            await self.vs.upsert_paper(paper_id=paper_id, text=text, metadata=meta)
        except Exception as e:
            logger.debug(f"[se] index failed: {e}")


def _clean_html(html: str) -> str:
    """Strip HTML tags and normalise whitespace."""
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ── Module-level factory ───────────────────────────────────────────────────────

_scraper: Optional[MathKnowledgeScraper] = None


def get_math_knowledge_scraper(
    vector_store=None, world_model=None, graph_store=None
) -> MathKnowledgeScraper:
    global _scraper
    if _scraper is None:
        _scraper = MathKnowledgeScraper(
            vector_store=vector_store,
            world_model=world_model,
            graph_store=graph_store,
        )
    else:
        if vector_store and _scraper.vs is None:
            _scraper.vs = vector_store
        if world_model and _scraper.wm is None:
            _scraper.wm = world_model
    return _scraper
