"""ContextBuilder — assembles structured, typed knowledge context for the LLM.

Instead of dumping a wall of retrieved text, this builder organises knowledge
into clearly labelled sections so qwen2.5 can reason over structure rather than
prose.

Sections emitted (present only when non-empty):
  [QUERY]              — reformulated query
  [WORLD MODEL]        — matched concepts and physics laws
  [EQUATIONS]          — LaTeX equations relevant to the query domain
  [KEY FINDINGS]       — extracted claims from top papers
  [CONTRADICTIONS]     — known disagreements between papers on this topic
  [SUPPORTING PAPERS]  — top-k papers with title, year, abstract excerpt
  [OPEN QUESTIONS]     — hypotheses and gaps from the world model
  [INSTRUCTIONS]       — what the model should do with the above

The final assembled string is injected directly as the user prompt, with the
standard physics system prompt wrapping it.
"""

import re
from typing import Dict, List, Optional, Tuple

from loguru import logger

from db.database import AsyncSessionLocal
from sqlalchemy import text as sa_text


# ── Domain detection ──────────────────────────────────────────────────────────

_DOMAIN_HINTS: Dict[str, List[str]] = {
    "quantum_mechanics":  ["quantum", "wavefunction", "hamiltonian", "schrodinger",
                           "entanglement", "superposition", "eigenvalue", "qubit"],
    "electrodynamics":    ["maxwell", "electric", "magnetic", "photon", "em field",
                           "coulomb", "faraday", "lorentz", "permittivity"],
    "thermodynamics":     ["entropy", "temperature", "heat", "energy", "partition",
                           "boltzmann", "gibbs", "carnot", "thermodynamic"],
    "general_relativity": ["spacetime", "curvature", "metric", "einstein", "geodesic",
                           "black hole", "gravitational wave", "riemann"],
    "fluid_dynamics":     ["fluid", "flow", "turbulence", "viscosity", "navier",
                           "stokes", "reynolds", "bernoulli", "vortex"],
    "condensed_matter":   ["phonon", "fermi", "bose", "lattice", "band structure",
                           "superconductor", "topological", "crystal"],
    "particle_physics":   ["quark", "lepton", "boson", "feynman", "symmetry",
                           "gauge", "standard model", "higgs", "qcd"],
    "statistical_mechanics": ["partition function", "ensemble", "probability",
                              "phase transition", "ising", "renormalization"],
}

_MAX_EQUATIONS = 6
_MAX_PAPERS = 5
_MAX_CLAIMS = 8
_MAX_CONTRADICTIONS = 3
_MAX_HYPOTHESES = 4
_MAX_LAWS = 4


def _detect_domains(query: str) -> List[str]:
    q_lower = query.lower()
    matched = []
    for domain, keywords in _DOMAIN_HINTS.items():
        if any(kw in q_lower for kw in keywords):
            matched.append(domain)
    return matched[:3]  # top 3 domains


def _excerpt(text: str, max_chars: int = 280) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"


# ── DB queries ────────────────────────────────────────────────────────────────

async def _fetch_equations(domains: List[str], limit: int = _MAX_EQUATIONS) -> List[Dict]:
    if not domains:
        return []
    try:
        async with AsyncSessionLocal() as session:
            placeholders = ", ".join(f":d{i}" for i in range(len(domains)))
            params = {f"d{i}": d for i, d in enumerate(domains)}
            params["lim"] = limit
            rows = (await session.execute(
                sa_text(f"""
                    SELECT latex, physical_domain, equation_type, context, complexity_score
                    FROM equations
                    WHERE physical_domain IN ({placeholders})
                    ORDER BY complexity_score DESC
                    LIMIT :lim
                """),
                params,
            )).fetchall()
        return [
            {
                "latex": r[0], "domain": r[1], "type": r[2],
                "context": r[3] or "", "complexity": r[4],
            }
            for r in rows
        ]
    except Exception as e:
        logger.debug(f"[ctx] equations fetch failed: {e}")
        return []


async def _fetch_contradictions(query: str, limit: int = _MAX_CONTRADICTIONS) -> List[Dict]:
    try:
        async with AsyncSessionLocal() as session:
            # keyword match on topic column
            q_words = [w for w in query.split() if len(w) > 4][:4]
            if not q_words:
                return []
            like_clause = " OR ".join(f"topic ILIKE :kw{i}" for i in range(len(q_words)))
            params = {f"kw{i}": f"%{w}%" for i, w in enumerate(q_words)}
            params["lim"] = limit
            rows = (await session.execute(
                sa_text(f"""
                    SELECT paper_a_id, paper_b_id, claim_a_text, claim_b_text,
                           topic, severity, context
                    FROM contradictions
                    WHERE ({like_clause}) AND resolved = FALSE
                    ORDER BY severity DESC
                    LIMIT :lim
                """),
                params,
            )).fetchall()
        return [
            {
                "paper_a": r[0], "paper_b": r[1],
                "claim_a": r[2] or "", "claim_b": r[3] or "",
                "topic": r[4] or "", "severity": r[5],
                "explanation": r[6] or "",
            }
            for r in rows
        ]
    except Exception as e:
        logger.debug(f"[ctx] contradictions fetch failed: {e}")
        return []


async def _fetch_world_model(query: str) -> Tuple[List[Dict], List[Dict]]:
    """Return (concepts, laws) matching the query."""
    try:
        async with AsyncSessionLocal() as session:
            concepts = (await session.execute(
                sa_text("""
                    SELECT name, domain, description, importance
                    FROM wm_concepts
                    WHERE name ILIKE :q OR description ILIKE :q
                    ORDER BY importance DESC
                    LIMIT 6
                """),
                {"q": f"%{query[:60]}%"},
            )).fetchall()

            laws = (await session.execute(
                sa_text("""
                    SELECT name, domain, description, equation
                    FROM wm_laws
                    WHERE name ILIKE :q OR description ILIKE :q
                    ORDER BY name
                    LIMIT :lim
                """),
                {"q": f"%{query[:60]}%", "lim": _MAX_LAWS},
            )).fetchall()

        return (
            [{"name": r[0], "domain": r[1], "description": r[2], "importance": r[3]} for r in concepts],
            [{"name": r[0], "domain": r[1], "description": r[2], "equation": r[3]} for r in laws],
        )
    except Exception as e:
        logger.debug(f"[ctx] world model fetch failed: {e}")
        return [], []


async def _fetch_hypotheses(query: str, limit: int = _MAX_HYPOTHESES) -> List[Dict]:
    try:
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text("""
                    SELECT title, hypothesis, plausibility, novelty_score, status
                    FROM wm_hypotheses
                    WHERE hypothesis ILIKE :q OR title ILIKE :q
                    ORDER BY novelty_score DESC NULLS LAST
                    LIMIT :lim
                """),
                {"q": f"%{query[:60]}%", "lim": limit},
            )).fetchall()
        return [
            {"title": r[0], "hypothesis": r[1],
             "plausibility": r[2], "novelty": r[3], "status": r[4]}
            for r in rows
        ]
    except Exception as e:
        logger.debug(f"[ctx] hypotheses fetch failed: {e}")
        return []


# ── Assembly ──────────────────────────────────────────────────────────────────

class ContextBuilder:
    """
    Assembles a structured knowledge context string for the LLM.

    Usage::

        builder = ContextBuilder()
        ctx = await builder.build(
            query="How does quantum entanglement affect thermodynamic entropy?",
            papers=[...],          # from GraphRAG/HybridRetriever
        )
        # ctx is a formatted string ready to send to ollama_chat as user prompt
    """

    async def build(
        self,
        query: str,
        papers: Optional[List[Dict]] = None,
        extra_equations: Optional[List[Dict]] = None,
    ) -> str:
        """
        Build the full structured context string.

        Args:
            query: The original user query.
            papers: Pre-retrieved paper dicts (title, abstract, year, url).
            extra_equations: Equations already in memory (e.g. from math extractor).
        Returns:
            Multi-section context string.
        """
        papers = papers or []
        domains = _detect_domains(query)

        # Fan out DB queries concurrently
        import asyncio
        equations, contradictions, (concepts, laws), hypotheses = await asyncio.gather(
            _fetch_equations(domains),
            _fetch_contradictions(query),
            _fetch_world_model(query),
            _fetch_hypotheses(query),
            return_exceptions=False,
        )

        if extra_equations:
            # Prepend caller-supplied equations, de-dup by latex prefix
            seen_latex = {e["latex"][:30] for e in equations}
            for eq in extra_equations:
                if eq.get("latex", "")[:30] not in seen_latex:
                    equations.insert(0, eq)
                    seen_latex.add(eq["latex"][:30])
            equations = equations[:_MAX_EQUATIONS]

        sections: List[str] = []

        # ── [QUERY] ────────────────────────────────────────────────────────────
        sections.append(f"[QUERY]\n{query}")

        # ── [WORLD MODEL] ──────────────────────────────────────────────────────
        if concepts or laws:
            wm_lines = []
            if concepts:
                wm_lines.append("Relevant concepts:")
                for c in concepts:
                    wm_lines.append(f"  • {c['name']} ({c['domain']}): {_excerpt(c['description'] or '', 120)}")
            if laws:
                wm_lines.append("Established laws:")
                for l in laws:
                    eq_part = f" | Equation: {l['equation']}" if l.get("equation") else ""
                    wm_lines.append(f"  • {l['name']}: {_excerpt(l['description'] or '', 120)}{eq_part}")
            sections.append("[WORLD MODEL]\n" + "\n".join(wm_lines))

        # ── [EQUATIONS] ────────────────────────────────────────────────────────
        if equations:
            eq_lines = []
            for eq in equations[:_MAX_EQUATIONS]:
                ctx_part = f" ({_excerpt(eq.get('context', ''), 80)})" if eq.get("context") else ""
                eq_lines.append(
                    f"  • [{eq.get('type', 'eq')}] ${eq['latex']}${ctx_part}"
                )
            sections.append("[EQUATIONS]\n" + "\n".join(eq_lines))

        # ── [KEY FINDINGS] ─────────────────────────────────────────────────────
        findings: List[str] = []
        for p in papers[:_MAX_PAPERS]:
            # Extract key_findings if stored in paper dict
            kf = p.get("key_findings") or p.get("_signals", {})  # fallback
            if isinstance(kf, str):
                for line in kf.split(" | ")[:2]:
                    if line.strip():
                        findings.append(f"  • [{p.get('title', '?')[:50]}] {_excerpt(line, 150)}")
            elif p.get("abstract"):
                # Fall back to first sentence of abstract
                first_sent = p["abstract"].split(".")[0].strip()
                if first_sent:
                    findings.append(f"  • [{p.get('title', '?')[:50]}] {_excerpt(first_sent, 150)}")
        if findings:
            sections.append("[KEY FINDINGS]\n" + "\n".join(findings[:_MAX_CLAIMS]))

        # ── [CONTRADICTIONS] ───────────────────────────────────────────────────
        if contradictions:
            contra_lines = []
            for c in contradictions[:_MAX_CONTRADICTIONS]:
                sev = f"{c['severity']:.1f}" if c.get("severity") else "?"
                contra_lines.append(
                    f"  • Topic: {c.get('topic', '?')} (severity {sev}/1.0)\n"
                    f"    Paper A claims: {_excerpt(c.get('claim_a', ''), 120)}\n"
                    f"    Paper B claims: {_excerpt(c.get('claim_b', ''), 120)}"
                )
            sections.append("[CONTRADICTIONS — UNRESOLVED DEBATES]\n" + "\n".join(contra_lines))

        # ── [SUPPORTING PAPERS] ────────────────────────────────────────────────
        if papers:
            paper_lines = []
            for p in papers[:_MAX_PAPERS]:
                year = p.get("year", "")
                url = p.get("url", "")
                abstract_excerpt = _excerpt(p.get("abstract", ""), 200)
                paper_lines.append(
                    f"  • {p.get('title', 'Untitled')} ({year}){' — ' + url if url else ''}\n"
                    f"    {abstract_excerpt}"
                )
            sections.append("[SUPPORTING PAPERS]\n" + "\n".join(paper_lines))

        # ── [OPEN QUESTIONS] ───────────────────────────────────────────────────
        if hypotheses:
            hyp_lines = []
            for h in hypotheses[:_MAX_HYPOTHESES]:
                status = h.get("status", "generated")
                plaus = f"plausibility={h['plausibility']:.2f}" if h.get("plausibility") else ""
                hyp_lines.append(
                    f"  • [{status}] {h.get('title', '')}: "
                    f"{_excerpt(h.get('hypothesis', ''), 150)} {plaus}"
                )
            sections.append("[OPEN QUESTIONS & HYPOTHESES]\n" + "\n".join(hyp_lines))

        # ── [INSTRUCTIONS] ────────────────────────────────────────────────────
        sections.append(
            "[INSTRUCTIONS]\n"
            "Using the structured knowledge above:\n"
            "1. Answer the [QUERY] accurately and specifically.\n"
            "2. Cite supporting papers by title when making factual claims.\n"
            "3. If [CONTRADICTIONS] exist, acknowledge the debate and explain both sides.\n"
            "4. If relevant [EQUATIONS] are listed, reference them in your explanation.\n"
            "5. If the question involves open problems, mention the relevant [OPEN QUESTIONS].\n"
            "6. Be precise — prefer equations and numbers over vague qualitative descriptions.\n"
            "7. If knowledge is insufficient, say so explicitly rather than speculating."
        )

        return "\n\n".join(sections)

    def token_estimate(self, context: str) -> int:
        """Rough token count (4 chars ≈ 1 token)."""
        return len(context) // 4


_builder: Optional[ContextBuilder] = None


def get_context_builder() -> ContextBuilder:
    global _builder
    if _builder is None:
        _builder = ContextBuilder()
    return _builder
