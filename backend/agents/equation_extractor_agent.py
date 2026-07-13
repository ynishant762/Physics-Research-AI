"""EquationExtractorAgent — extract structured equations from papers and persist them.

Pipeline per paper:
  1. MathAnalyzer.analyze_paper() → fast regex extraction of LaTeX equations
  2. LLM enrichment (Ollama) → variable descriptions + physical domain per equation
  3. Persist to PostgreSQL `equations` table (structured storage)
  4. Persist to Neo4j as Equation nodes with HAS_EQUATION edges

Also extracts textual claims from key_findings and persists those to the
`claims` table and as Claim nodes in Neo4j.

Designed to be called fire-and-forget from knowledge_extractor.py.
"""

import asyncio
import json
import re
from typing import Dict, List, Optional

from loguru import logger

from phys_math.analyzer import get_analyzer
from utils.llm import ollama_chat
from db.database import AsyncSessionLocal, Equation, Claim
from sqlalchemy import text as sa_text


_DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "quantum_mechanics": ["psi", "hbar", "hamiltonian", "schrodinger", "wavefunction", "eigenvalue"],
    "electrodynamics":   ["epsilon_0", "mu_0", "maxwell", "coulomb", "faraday", "lorentz"],
    "thermodynamics":    ["entropy", "boltzmann", "partition", "free energy", "temperature", "heat"],
    "general_relativity":["riemann", "ricci", "einstein", "metric", "geodesic", "schwarzschild"],
    "fluid_dynamics":    ["navier", "stokes", "reynolds", "bernoulli", "viscosity", "flow"],
    "statistical_mechanics": ["partition function", "ensemble", "probability", "boltzmann"],
    "condensed_matter":  ["phonon", "fermi", "bose", "lattice", "band structure", "superconductor"],
    "particle_physics":  ["feynman", "qcd", "qed", "gauge", "symmetry", "lagrangian"],
}

_CLAIM_TRIGGERS = re.compile(
    r"\b(show|demonstrate|find|observe|measure|report|reveal|confirm|verify|"
    r"establish|determine|calculate|predict|obtain|result in|indicate)\b",
    re.IGNORECASE,
)

_CLAIM_TYPES = {
    "measurement": re.compile(r"\b(measure|observ|detect)\b", re.IGNORECASE),
    "prediction":  re.compile(r"\b(predict|expect|theor)\b", re.IGNORECASE),
    "observation": re.compile(r"\b(observ|show|find)\b", re.IGNORECASE),
    "theoretical": re.compile(r"\b(derive|proof|demonstrate|theor|formulat)\b", re.IGNORECASE),
}

_ENRICH_SYSTEM = """You are a physics equation analyst.
Given a LaTeX equation and its surrounding context from a physics paper,
extract structured information. Return ONLY valid JSON:
{
  "variables": {"symbol": "physical meaning"},
  "physical_domain": "one of: quantum_mechanics|electrodynamics|thermodynamics|general_relativity|fluid_dynamics|statistical_mechanics|condensed_matter|particle_physics|classical_mechanics|optics|other",
  "plain_description": "one plain-English sentence describing what this equation expresses"
}
Be concise. Only include variables that appear in the equation."""


def _guess_domain(latex: str, symbols: List[str]) -> str:
    combined = (latex + " " + " ".join(symbols)).lower()
    best_domain = "other"
    best_score = 0
    for domain, keywords in _DOMAIN_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in combined)
        if score > best_score:
            best_score = score
            best_domain = domain
    return best_domain


def _classify_claim(text: str) -> str:
    for claim_type, pattern in _CLAIM_TYPES.items():
        if pattern.search(text):
            return claim_type
    return "observation"


class EquationExtractorAgent:
    """
    Extracts structured equations and claims from a paper and persists them
    to PostgreSQL + Neo4j.

    Pass graph_store=None to skip Neo4j (equations still go to PostgreSQL).
    Pass enrich=False to skip the LLM enrichment step (faster, less metadata).
    """

    def __init__(self, graph_store=None, enrich: bool = True):
        self.graph_store = graph_store
        self.enrich = enrich
        self._analyzer = get_analyzer()

    async def process_paper(
        self,
        paper_id: str,
        text: str,
        title: str = "",
        year: Optional[int] = None,
        key_findings: Optional[List[str]] = None,
    ) -> Dict:
        """
        Full pipeline for one paper.  Returns summary dict with counts.
        Never raises — all errors are logged and swallowed.
        """
        if not text or not text.strip():
            return {"equations_saved": 0, "claims_saved": 0}

        try:
            profile = await self._analyzer.analyze_paper(
                text[:12000], title=title, max_equations=30
            )
        except Exception as e:
            logger.debug(f"[eea] math analysis failed for {paper_id}: {e}")
            return {"equations_saved": 0, "claims_saved": 0}

        raw_equations = profile.get("equations", [])
        eq_count = await self._persist_equations(paper_id, raw_equations, text)

        claims_src = key_findings or []
        cl_count = await self._persist_claims(paper_id, title, claims_src, year)

        logger.debug(
            f"[eea] {paper_id}: {eq_count} equations, {cl_count} claims persisted"
        )
        return {"equations_saved": eq_count, "claims_saved": cl_count}

    # ── Equation persistence ───────────────────────────────────────────────────

    async def _persist_equations(
        self, paper_id: str, raw_equations: List[Dict], context_text: str
    ) -> int:
        if not raw_equations:
            return 0

        # Enrich top-10 equations with LLM (concurrently, max 3 at once)
        to_enrich = raw_equations[:10]
        sem = asyncio.Semaphore(3)
        enriched = await asyncio.gather(
            *[self._enrich_equation(eq, context_text, sem) for eq in to_enrich],
            return_exceptions=True,
        )

        saved = 0
        async with AsyncSessionLocal() as session:
            for i, eq in enumerate(raw_equations):
                latex = eq.get("latex", "").strip()
                if not latex or len(latex) < 3:
                    continue

                extra: Dict = {}
                if i < len(enriched) and isinstance(enriched[i], dict):
                    extra = enriched[i]

                variables = extra.get("variables", {})
                domain = extra.get("physical_domain") or _guess_domain(
                    latex, eq.get("symbols", [])
                )
                eq_type = eq.get("classification", "algebraic")
                complexity = eq.get("complexity_score", 0.0) or 0.0

                try:
                    await session.execute(
                        sa_text("""
                            INSERT INTO equations
                                (paper_id, latex, variables, physical_domain,
                                 equation_type, context, complexity_score)
                            VALUES
                                (:pid, :latex, CAST(:vars AS jsonb),
                                 :domain, :etype, :ctx, :complexity)
                            ON CONFLICT DO NOTHING
                        """),
                        {
                            "pid": paper_id,
                            "latex": latex[:1000],
                            "vars": json.dumps(variables),
                            "domain": domain,
                            "etype": eq_type,
                            "ctx": extra.get("plain_description", "")[:500],
                            "complexity": float(complexity),
                        },
                    )
                    saved += 1

                    if self.graph_store:
                        await self.graph_store.add_equation_node(
                            paper_id=paper_id,
                            latex=latex,
                            equation_type=eq_type,
                            domain=domain,
                            complexity=float(complexity),
                        )
                except Exception as e:
                    logger.debug(f"[eea] equation insert failed: {e}")

            await session.commit()

        return saved

    async def _enrich_equation(
        self, eq: Dict, context: str, sem: asyncio.Semaphore
    ) -> Dict:
        if not self.enrich:
            return {}
        latex = eq.get("latex", "")
        if not latex:
            return {}

        # Fast domain guess from symbols — skip LLM if domain is obvious
        symbols = eq.get("symbols", [])
        domain_guess = _guess_domain(latex, symbols)

        # Only call LLM for complex equations (complexity > 0.3)
        complexity = eq.get("complexity_score", 0.0) or 0.0
        if complexity < 0.3 and domain_guess != "other":
            return {"physical_domain": domain_guess, "variables": {}}

        async with sem:
            try:
                prompt = (
                    f"Equation: {latex}\n\n"
                    f"Context (first 500 chars of paper): {context[:500]}"
                )
                resp = await ollama_chat(
                    prompt=prompt,
                    system=_ENRICH_SYSTEM,
                    temperature=0.05,
                    task_type="extraction",
                )
                clean = resp.strip().strip("```json").strip("```").strip()
                return json.loads(clean)
            except Exception as e:
                logger.debug(f"[eea] equation enrichment failed: {e}")
                return {"physical_domain": domain_guess, "variables": {}}

    # ── Claim persistence ──────────────────────────────────────────────────────

    async def _persist_claims(
        self,
        paper_id: str,
        paper_title: str,
        key_findings: List[str],
        year: Optional[int],
    ) -> int:
        if not key_findings:
            return 0

        saved = 0
        async with AsyncSessionLocal() as session:
            for finding in key_findings[:10]:
                if not finding or not _CLAIM_TRIGGERS.search(finding):
                    continue

                claim_type = _classify_claim(finding)
                # Simple numerical value extraction: find first number with optional unit
                num_match = re.search(r"(\d+\.?\d*)\s*(%|eV|GeV|K|J|m|s|kg|Pa|T|Hz|nm)?", finding)
                num_val = num_match.group(1) if num_match else None
                units = num_match.group(2) if num_match and num_match.group(2) else None

                try:
                    await session.execute(
                        sa_text("""
                            INSERT INTO claims
                                (paper_id, paper_title, claim_text, claim_type,
                                 numerical_value, units, year)
                            VALUES
                                (:pid, :ptitle, :text, :ctype, :num, :units, :yr)
                            ON CONFLICT DO NOTHING
                        """),
                        {
                            "pid": paper_id,
                            "ptitle": paper_title[:500] if paper_title else "",
                            "text": finding[:1000],
                            "ctype": claim_type,
                            "num": num_val,
                            "units": units,
                            "yr": year,
                        },
                    )
                    saved += 1

                    if self.graph_store:
                        await self.graph_store.add_claim_node(
                            paper_id=paper_id,
                            claim_text=finding,
                            claim_type=claim_type,
                        )
                except Exception as e:
                    logger.debug(f"[eea] claim insert failed: {e}")

            await session.commit()

        return saved


# ── Module-level singleton ─────────────────────────────────────────────────────

_agent: Optional[EquationExtractorAgent] = None


def get_equation_extractor(graph_store=None) -> EquationExtractorAgent:
    global _agent
    if _agent is None:
        _agent = EquationExtractorAgent(graph_store=graph_store)
    elif graph_store is not None and _agent.graph_store is None:
        _agent.graph_store = graph_store
    return _agent
