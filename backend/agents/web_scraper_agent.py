"""Web Scraper Agent — fetches physics knowledge from web APIs and pages.

Sources:
  1. Wikipedia REST API — physics category tree + article summaries
  2. Wikipedia MediaWiki API — category members, wikilinks
  3. HyperPhysics — concept pages (predefined topic list)
  4. NIST CODATA — fundamental physical constants (ASCII data file)

HTTP is async via aiohttp, gated by Semaphore(3) + per-request delays.
Extracted knowledge flows to WorldModelStore (concepts/laws/relations)
and ChromaDB (semantic search index).

No external HTML-parsing libraries required — uses stdlib html.parser only.
"""

import asyncio
import html
import json
import re
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import aiohttp
from loguru import logger

from monitoring.telemetry import trace_agent

_USER_AGENT = (
    "PhysicsResearchAI/1.0 (autonomous research platform; "
    "https://github.com/physics-research-ai)"
)
_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=30, connect=10)
_HTTP_SEM = asyncio.Semaphore(3)  # max 3 concurrent outbound requests

_WIKI_REST = "https://en.wikipedia.org/api/rest_v1"
_WIKI_API  = "https://en.wikipedia.org/w/api.php"
_HYPERPHYSICS_BASE = "http://hyperphysics.phy-astr.gsu.edu/hbase"

# Physics Wikipedia categories to traverse
_WIKI_PHYSICS_CATEGORIES = [
    "Classical_mechanics",
    "Quantum_mechanics",
    "Electromagnetism",
    "Thermodynamics",
    "Statistical_mechanics",
    "Special_relativity",
    "General_relativity",
    "Nuclear_physics",
    "Particle_physics",
    "Condensed_matter_physics",
    "Astrophysics",
    "Optics",
    "Acoustics",
    "Fluid_dynamics",
    "Plasma_physics",
    "Atomic_physics",
    "Mathematical_physics",
    "Quantum_field_theory",
    "Biophysics",
    "Computational_physics",
]

# HyperPhysics topic paths → human-readable names
_HYPERPHYSICS_TOPICS: List[Tuple[str, str]] = [
    ("mechanics", "Classical Mechanics"),
    ("thermo", "Thermodynamics"),
    ("quantum", "Quantum Physics"),
    ("emcon", "Electricity and Magnetism"),
    ("nuclear", "Nuclear Physics"),
    ("relativ", "Relativity"),
    ("astro", "Astrophysics"),
    ("sound", "Sound and Waves"),
    ("light", "Light and Vision"),
    ("fluid", "Fluid Mechanics"),
]

# Domain keywords for heuristic classification
_DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "quantum_mechanics": [
        "quantum", "wave function", "schrödinger", "hamiltonian",
        "eigenstate", "superposition", "entanglement", "qubit",
    ],
    "classical_mechanics": [
        "newton", "lagrangian", "momentum", "force", "gravitational",
        "trajectory", "inertia", "kinetic energy",
    ],
    "electromagnetism": [
        "electric", "magnetic", "maxwell", "electromagnetic",
        "charge", "coulomb", "faraday", "inductance",
    ],
    "thermodynamics": [
        "entropy", "temperature", "heat", "thermal", "carnot",
        "boltzmann", "thermodynamic", "enthalpy",
    ],
    "statistical_mechanics": [
        "partition function", "statistical", "ensemble",
        "phase space", "ergodic", "microstate",
    ],
    "relativity": [
        "spacetime", "lorentz", "einstein", "geodesic",
        "curvature", "relativistic", "metric tensor",
    ],
    "nuclear_physics": [
        "nucleus", "proton", "neutron", "nuclear",
        "fission", "fusion", "radioact",
    ],
    "particle_physics": [
        "quark", "lepton", "boson", "higgs",
        "standard model", "collider", "hadron",
    ],
    "condensed_matter": [
        "solid state", "crystal", "semiconductor", "superconductor",
        "band structure", "lattice", "fermi",
    ],
    "astrophysics": [
        "star", "galaxy", "black hole", "cosmology",
        "dark matter", "neutron star", "pulsar",
    ],
    "optics": [
        "light", "refraction", "diffraction", "lens",
        "photon", "spectroscopy", "interference",
    ],
    "fluid_dynamics": [
        "fluid", "turbulence", "viscosity", "navier-stokes",
        "flow", "vortex", "laminar",
    ],
    "plasma_physics": [
        "plasma", "ionization", "magneto", "tokamak",
        "fusion reactor", "bremsstrahlung",
    ],
    "mathematical_physics": [
        "group theory", "topology", "manifold",
        "differential geometry", "lie algebra",
    ],
}


def detect_domain(text: str, title: str) -> str:
    """Heuristically classify a physics concept into a domain."""
    combined = (title + " " + text).lower()
    scores = {
        domain: sum(1 for kw in keywords if kw in combined)
        for domain, keywords in _DOMAIN_KEYWORDS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general_physics"


# ── Minimal stdlib HTML stripper ─────────────────────────────────────────────

class _HTMLStripper(HTMLParser):
    """Plain-text extraction from HTML using only stdlib."""

    _SKIP_TAGS = frozenset({"script", "style", "head", "nav", "footer", "noscript"})
    _BLOCK_TAGS = frozenset({"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr", "td"})

    def __init__(self):
        super().__init__()
        self._parts: List[str] = []
        self._depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP_TAGS:
            self._depth += 1
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP_TAGS:
            self._depth = max(0, self._depth - 1)

    def handle_data(self, data):
        if self._depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        raw = html.unescape(raw)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def _strip_html(raw: str) -> str:
    stripper = _HTMLStripper()
    stripper.feed(raw)
    return stripper.get_text()


# ── Agent ─────────────────────────────────────────────────────────────────────

class WebScraperAgent:
    """Fetches and structures physics knowledge from public web sources."""

    def __init__(self, vector_store=None, world_model=None):
        self.vector_store = vector_store
        self.world_model = world_model
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={"User-Agent": _USER_AGENT},
                timeout=_REQUEST_TIMEOUT,
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def _get(self, url: str, params: Optional[Dict] = None) -> Optional[Any]:
        """Rate-limited GET; returns parsed JSON or raw text."""
        async with _HTTP_SEM:
            try:
                session = await self._get_session()
                async with session.get(url, params=params) as resp:
                    if resp.status != 200:
                        logger.debug(f"[scraper] HTTP {resp.status}: {url}")
                        return None
                    ct = resp.content_type or ""
                    if "json" in ct:
                        return await resp.json(content_type=None)
                    return await resp.text()
            except asyncio.TimeoutError:
                logger.debug(f"[scraper] Timeout: {url}")
                return None
            except Exception as e:
                logger.debug(f"[scraper] Request error {url}: {e}")
                return None

    # ── Wikipedia ─────────────────────────────────────────────────────────────

    async def _wiki_category_members(self, category: str, limit: int = 50) -> List[str]:
        data = await self._get(_WIKI_API, params={
            "action":  "query",
            "list":    "categorymembers",
            "cmtitle": f"Category:{category}",
            "cmlimit": str(limit),
            "cmtype":  "page",
            "format":  "json",
        })
        if not isinstance(data, dict):
            return []
        return [m["title"] for m in data.get("query", {}).get("categorymembers", [])]

    async def _wiki_article_summary(self, title: str) -> Optional[Dict]:
        encoded = quote(title.replace(" ", "_"), safe="")
        data = await self._get(f"{_WIKI_REST}/page/summary/{encoded}")
        if not isinstance(data, dict):
            return None
        extract = (data.get("extract") or "").strip()
        if len(extract) < 30:
            return None
        return {
            "title":       data.get("title", title),
            "description": (data.get("description") or "")[:120],
            "extract":     extract[:2000],
            "url":         data.get("content_urls", {}).get("desktop", {}).get("page", ""),
            "source":      "wikipedia",
        }

    async def _wiki_article_links(self, title: str, limit: int = 30) -> List[str]:
        data = await self._get(_WIKI_API, params={
            "action":      "query",
            "titles":      title,
            "prop":        "links",
            "pllimit":     str(limit),
            "plnamespace": "0",
            "format":      "json",
        })
        if not isinstance(data, dict):
            return []
        pages = data.get("query", {}).get("pages", {})
        links: List[str] = []
        for page in pages.values():
            links.extend(lk["title"] for lk in page.get("links", []))
        return links

    async def scrape_wikipedia_physics(
        self, max_articles_per_category: int = 25
    ) -> Tuple[List[Dict], List[Tuple[str, str, str]]]:
        """
        Traverse physics category tree; return (concepts, relations).
        concepts — list of PhysicsConcept-compatible dicts.
        relations — list of (from_concept, to_concept, relation_type) tuples.
        """
        all_concepts: List[Dict] = []
        all_relations: List[Tuple[str, str, str]] = []
        seen: set = set()

        for category in _WIKI_PHYSICS_CATEGORIES:
            await asyncio.sleep(0.3)
            titles = await self._wiki_category_members(category, limit=max_articles_per_category)
            new_titles = [t for t in titles if t not in seen]
            seen.update(new_titles)

            logger.debug(f"[scraper] Wikipedia '{category}': {len(new_titles)} articles")

            summary_tasks = [self._wiki_article_summary(t) for t in new_titles]
            summaries = await asyncio.gather(*summary_tasks, return_exceptions=True)

            for title, summary in zip(new_titles, summaries):
                if isinstance(summary, Exception) or not summary:
                    continue
                extract = summary["extract"]
                domain = detect_domain(extract, title)
                all_concepts.append({
                    "name":        summary["title"],
                    "domain":      domain,
                    "description": extract[:500],
                    "aliases":     [],
                    "properties":  {
                        "source": "wikipedia",
                        "url":    summary.get("url", ""),
                        "description_short": summary.get("description", ""),
                    },
                    "importance":  0.6,
                })
                await asyncio.sleep(0.05)

            # Fetch wikilinks for first 40 articles to build relations
            link_tasks = [self._wiki_article_links(t) for t in new_titles[:40]]
            link_results = await asyncio.gather(*link_tasks, return_exceptions=True)

            skip = frozenset({"Category:", "File:", "Template:", "Help:", "Wikipedia:", "Portal:"})
            for title, links in zip(new_titles[:40], link_results):
                if isinstance(links, list):
                    for link in links[:20]:
                        if any(link.startswith(s) for s in skip):
                            continue
                        all_relations.append((title, link, "related_to"))

        logger.info(
            f"[scraper] Wikipedia done: {len(all_concepts)} concepts, "
            f"{len(all_relations)} relations"
        )
        return all_concepts, all_relations

    # ── HyperPhysics ──────────────────────────────────────────────────────────

    async def _scrape_hyperphysics_page(
        self, topic_path: str, topic_name: str
    ) -> Optional[Dict]:
        url = f"{_HYPERPHYSICS_BASE}/{topic_path}.html"
        raw = await self._get(url)
        if not isinstance(raw, str) or len(raw) < 200:
            return None
        text = _strip_html(raw)
        if len(text) < 100:
            return None

        # Extract short lines that look like concept headings
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        concepts = [
            ln for ln in lines[:60]
            if 5 < len(ln) < 80 and ln[0].isupper() and not ln.endswith(".")
        ]
        return {
            "source":    "hyperphysics",
            "topic":     topic_name,
            "url":       url,
            "text":      text[:3000],
            "concepts":  concepts[:12],
        }

    async def scrape_hyperphysics(self) -> List[Dict]:
        results = []
        for path, name in _HYPERPHYSICS_TOPICS:
            await asyncio.sleep(0.5)
            page = await self._scrape_hyperphysics_page(path, name)
            if page:
                results.append(page)
                logger.debug(f"[scraper] HyperPhysics '{name}': {len(page['text'])} chars")
        logger.info(f"[scraper] HyperPhysics: {len(results)} topic pages fetched")
        return results

    # ── NIST Physical Constants ───────────────────────────────────────────────

    async def fetch_nist_constants(self) -> List[Dict]:
        """Fetch CODATA physical constants from NIST ASCII data."""
        url = (
            "https://physics.nist.gov/cgi-bin/cuu/"
            "Results?search_for=all&action=Search&format=ascii"
        )
        raw = await self._get(url)
        if not isinstance(raw, str):
            return []
        constants = []
        for line in raw.split("\n"):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 4:
                name  = parts[0].strip()
                value = parts[1].strip().replace(" ", "")
                unit  = parts[3].strip()
                if name and value and len(name) > 2:
                    constants.append({
                        "name":  name,
                        "value": value,
                        "unit":  unit,
                    })
        logger.info(f"[scraper] NIST: {len(constants)} constants")
        return constants

    # ── Persistence ───────────────────────────────────────────────────────────

    async def _store_concepts(self, concepts: List[Dict]) -> int:
        from world_model.schema import PhysicsConcept
        stored = 0
        for c in concepts:
            name = (c.get("name") or "").strip()
            if not name or len(name) < 3 or len(name) > 200:
                continue
            try:
                if self.world_model:
                    await self.world_model.add_concept(PhysicsConcept(
                        name=name,
                        domain=c.get("domain", "general_physics"),
                        description=(c.get("description") or "")[:1000],
                        aliases=c.get("aliases", []),
                        properties=c.get("properties", {"source": c.get("source", "web")}),
                        importance=c.get("importance", 0.5),
                    ))
                if self.vector_store:
                    await self.vector_store.upsert_concept(
                        concept_id=f"web_{name[:50].lower().replace(' ', '_').replace('/', '_')}",
                        text=f"{name}: {(c.get('description') or '')[:400]}",
                        metadata={
                            "name":   name,
                            "domain": c.get("domain", "general_physics"),
                            "source": c.get("source", "web"),
                        },
                    )
                stored += 1
            except Exception as e:
                logger.debug(f"[scraper] store_concept '{name}': {e}")
        return stored

    async def _store_relations(
        self, relations: List[Tuple[str, str, str]]
    ) -> int:
        from world_model.schema import PhysicsRelation
        stored = 0
        for from_c, to_c, rel_type in relations:
            if not from_c or not to_c or from_c == to_c:
                continue
            try:
                if self.world_model:
                    await self.world_model.add_relation(PhysicsRelation(
                        from_concept=from_c[:200],
                        to_concept=to_c[:200],
                        relation_type=rel_type,
                        description=f"{from_c} {rel_type.replace('_', ' ')} {to_c}",
                        strength=0.4,
                        source="wikipedia",
                    ))
                stored += 1
            except Exception as e:
                logger.debug(f"[scraper] store_relation: {e}")
        return stored

    async def _store_constants(self, constants: List[Dict]) -> int:
        from world_model.schema import PhysicsLaw
        stored = 0
        batch = []
        for const in constants:
            name = (const.get("name") or "").strip()
            if not name:
                continue
            batch.append(PhysicsLaw(
                name=name[:200],
                domain="general_physics",
                description=f"NIST CODATA fundamental constant: {name}",
                equation=f"{name} = {const.get('value', '')} {const.get('unit', '')}".strip(),
                conditions=[],
                year=2022,
                authors=["NIST CODATA 2022"],
            ))
        if batch and self.world_model:
            try:
                stored = await self.world_model._seed_laws(batch)
            except Exception as e:
                logger.debug(f"[scraper] store_constants failed: {e}")
        return stored

    # ── Full cycle ────────────────────────────────────────────────────────────

    @trace_agent("web_scraping")
    async def run_full_scrape(self) -> Dict[str, int]:
        """
        Run a complete web scraping cycle.

        Returns:
            concepts_stored   — concepts upserted into WorldModel + ChromaDB
            relations_stored  — relations upserted into WorldModel
            constants_stored  — NIST constants stored as physics laws
        """
        logger.info("[scraper] Full web scrape cycle starting")
        stats = {"concepts_stored": 0, "relations_stored": 0, "constants_stored": 0}

        try:
            # 1. Wikipedia physics category tree
            wiki_concepts, wiki_relations = await self.scrape_wikipedia_physics(
                max_articles_per_category=25
            )
            stats["concepts_stored"] += await self._store_concepts(wiki_concepts)
            stats["relations_stored"] += await self._store_relations(wiki_relations)

            # 2. HyperPhysics concept pages
            hp_pages = await self.scrape_hyperphysics()
            hp_concepts: List[Dict] = []
            for page in hp_pages:
                text = page.get("text", "")
                for concept_name in page.get("concepts", []):
                    hp_concepts.append({
                        "name":        concept_name,
                        "domain":      detect_domain(text, concept_name),
                        "description": text[:250],
                        "properties":  {"source": "hyperphysics", "url": page.get("url", "")},
                        "importance":  0.65,
                    })
                # Index full topic page in ChromaDB for semantic search
                if self.vector_store and text:
                    try:
                        await self.vector_store.upsert_concept(
                            concept_id=f"hp_{page['topic'].lower().replace(' ', '_')}",
                            text=text[:2000],
                            metadata={"source": "hyperphysics", "topic": page["topic"]},
                        )
                    except Exception:
                        pass
            stats["concepts_stored"] += await self._store_concepts(hp_concepts)

            # 3. NIST physical constants
            constants = await self.fetch_nist_constants()
            stats["constants_stored"] += await self._store_constants(constants)

        finally:
            await self.close()

        logger.info(f"[scraper] Full scrape done: {stats}")
        return stats
