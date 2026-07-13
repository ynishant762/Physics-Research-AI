"""Knowledge Extractor Agent — parallel extraction with concurrency limit.

LLM calls are gated on abstract richness: papers with fewer than 60 abstract
words use lightweight keyword extraction instead (zero LLM cost). This cuts
3–8 LLM calls per literature review with no meaningful quality loss, because
short abstracts contain too little text for the model to add value over the
title words and physics keyword heuristics already present.
"""

import asyncio
import json
import re
from typing import List, Dict, Any, Optional
from loguru import logger
from utils.llm import ollama_chat
from monitoring.telemetry import trace_agent


async def _run_temporal_tracking(
    paper_id: str,
    title: str,
    year: Optional[int],
    claims: List[str],
) -> None:
    try:
        from world_model.temporal_tracker import get_temporal_tracker
        tracker = get_temporal_tracker()
        await tracker.record(paper_id=paper_id, paper_title=title, year=year, claims=claims)
    except Exception as e:
        logger.debug(f"[ke] temporal tracking failed: {e}")


async def _run_equation_extraction(
    paper_id: str,
    text: str,
    title: str,
    year: Optional[int],
    key_findings: List[str],
    graph_store=None,
) -> None:
    try:
        from agents.equation_extractor_agent import get_equation_extractor
        agent = get_equation_extractor(graph_store=graph_store)
        await agent.process_paper(
            paper_id=paper_id,
            text=text,
            title=title,
            year=year,
            key_findings=key_findings,
        )
    except Exception as e:
        logger.debug(f"[ke] equation extraction background task failed: {e}")


async def _extract_math_batch(papers: list) -> dict:
    """
    Run fast regex-based math extraction across all papers concurrently.

    Returns a summary dict:
      total_equations, unique_symbols, constant_mentions,
      has_differential_equations, has_tensors, avg_complexity
    """
    try:
        from phys_math.analyzer import get_analyzer
        analyzer = get_analyzer()
        profiles = await analyzer.analyze_papers_batch(papers, text_key="abstract")

        total_eq   = sum(p.get("equation_count", 0) for p in profiles)
        all_syms   = list({s for p in profiles for s in p.get("unique_symbols", [])})
        all_consts = {}
        for p in profiles:
            for k, v in (p.get("physics_constants") or {}).items():
                all_consts.setdefault(k, [])
                all_consts[k].extend(v)
        complexities = [p.get("complexity_score", 0) for p in profiles if p]
        avg_complexity = round(sum(complexities) / len(complexities), 3) if complexities else 0.0

        return {
            "total_equations":           total_eq,
            "unique_symbols":            all_syms[:40],
            "constant_mentions":         {k: len(v) for k, v in all_consts.items()},
            "has_differential_equations": any(p.get("has_differential_equations") for p in profiles),
            "has_tensors":               any(p.get("has_tensors") for p in profiles),
            "avg_complexity_score":      avg_complexity,
        }
    except Exception as e:
        logger.debug(f"[ke] math batch extraction failed (non-critical): {e}")
        return {}


EXTRACT_SYSTEM = """You are a physics research knowledge extractor.
Given a paper's title and abstract, extract structured information.

Return ONLY valid JSON with this exact structure:
{
  "concepts": ["concept1", "concept2"],
  "methods": ["method1", "method2"],
  "datasets": ["dataset1"],
  "key_findings": ["finding1", "finding2"],
  "assumptions": ["assumption1"],
  "equations_mentioned": ["E=mc^2"],
  "open_questions": ["question1"]
}

Be specific and concise. Extract 3-8 items per category maximum."""

_EMPTY_EXTRACTION: Dict[str, List] = {
    "concepts": [], "methods": [], "datasets": [],
    "key_findings": [], "assumptions": [],
    "equations_mentioned": [], "open_questions": [],
}

# Minimum abstract word count to justify an LLM call.
# Below this threshold the model has too little signal — lightweight heuristics
# are equally informative and orders of magnitude faster.
_MIN_ABSTRACT_WORDS_FOR_LLM = 60

# ── Lightweight extraction helpers ─────────────────────────────────────────────

_STOP_WORDS = frozenset({
    "the", "a", "an", "of", "in", "to", "and", "or", "for", "with", "that",
    "this", "is", "are", "was", "were", "be", "been", "by", "from", "at", "as",
    "on", "it", "its", "we", "our", "their", "which", "have", "has", "had",
    "not", "also", "can", "may", "more", "these", "those", "such", "show",
    "shows", "shown", "using", "used", "use", "based", "results", "paper",
    "study", "work", "here", "present", "propose", "proposed", "new", "novel",
    "recent", "approach", "method", "model", "system", "data", "high", "low",
    "large", "small", "two", "three", "first", "second", "while", "when",
    "between", "within", "among", "into", "about", "than", "then", "thus",
    "well", "both", "each", "further", "over", "under", "i.e.", "e.g.",
})

# Physics method keywords that appear verbatim in abstracts.
# Matched case-insensitively via substring scan — no NLP library required.
_PHYSICS_METHODS: List[str] = [
    "Monte Carlo", "density functional theory", "DFT",
    "molecular dynamics", "perturbation theory", "quantum Monte Carlo",
    "variational method", "renormalization group", "Hamiltonian",
    "Lagrangian", "spectroscopy", "X-ray diffraction", "neutron scattering",
    "electron microscopy", "tomography", "interferometry", "simulation",
    "numerical method", "analytical solution", "experimental measurement",
    "theoretical framework", "computational approach",
    "machine learning", "neural network", "deep learning",
    "statistical mechanics", "field theory", "lattice QCD",
    "ab initio", "first principles", "mean field",
]

_FINDING_TRIGGERS = frozenset({
    "show", "demonstrat", "find", "observ", "measur",
    "report", "reveal", "confirm", "verif", "establish",
    "determin", "calculat", "predict", "obtain", "result",
})


def _lightweight_extract(paper: Dict) -> Dict:
    """
    Extract concepts/methods from title+abstract using only string heuristics.

    Used when abstract_words < _MIN_ABSTRACT_WORDS_FOR_LLM.
    Runs in < 1ms, zero HTTP calls.
    """
    title = paper.get("title", "")
    abstract = paper.get("abstract", "")
    combined_lower = (title + " " + abstract).lower()

    # Concepts: significant words from the title (highest information density)
    raw_title_words = re.split(r"[\s\-–:,;()[\]{}]+", title)
    concepts = []
    seen = set()
    for w in raw_title_words:
        w_clean = w.strip(".,;:()[]{}\"'")
        w_lower = w_clean.lower()
        if len(w_clean) > 3 and w_lower not in _STOP_WORDS and w_lower not in seen:
            concepts.append(w_clean)
            seen.add(w_lower)
    concepts = concepts[:6]

    # Methods: case-insensitive substring match against known physics methods
    methods = [m for m in _PHYSICS_METHODS if m.lower() in combined_lower][:4]

    # Key findings: first two sentences that contain result-indicating words
    sentences = [s.strip() for s in abstract.split(".") if len(s.strip()) > 20]
    key_findings = [
        s[:120] + ("…" if len(s) > 120 else "")
        for s in sentences
        if any(k in s.lower() for k in _FINDING_TRIGGERS)
    ][:2]

    return {
        **_EMPTY_EXTRACTION,
        "concepts": concepts,
        "methods": methods,
        "key_findings": key_findings,
    }


class KnowledgeExtractorAgent:
    def __init__(self, vector_store, graph_store):
        self.vector_store = vector_store
        self.graph_store = graph_store

    async def extract_from_paper(self, paper: Dict) -> Dict:
        abstract_words = len(paper.get("abstract", "").split())

        if abstract_words < _MIN_ABSTRACT_WORDS_FOR_LLM:
            # Not enough text to justify an LLM call — use heuristics instead.
            logger.debug(
                f"[ke] lightweight extract for '{paper.get('title', '')[:60]}' "
                f"(abstract={abstract_words} words < {_MIN_ABSTRACT_WORDS_FOR_LLM})"
            )
            extracted = _lightweight_extract(paper)
        else:
            text = f"Title: {paper.get('title', '')}\n\nAbstract: {paper.get('abstract', '')}"
            if paper.get("full_text"):
                text += f"\n\nExcerpt: {paper['full_text'][:2000]}"

            response = await ollama_chat(
                prompt=text,
                system=EXTRACT_SYSTEM,
                temperature=0.1,
                task_type="extraction",
            )
            try:
                clean = response.strip().strip("```json").strip("```").strip()
                extracted = json.loads(clean)
            except Exception:
                # LLM returned malformed JSON — fall back to lightweight
                logger.warning(
                    f"[ke] LLM JSON parse failed for '{paper.get('title', '')[:60]}' — "
                    "falling back to lightweight extraction"
                )
                extracted = _lightweight_extract(paper)

        paper_id = paper.get("arxiv_id") or paper.get("doi") or paper.get("title", "")[:50]

        # Parallel vector upserts for all concepts
        concept_tasks = [
            self.vector_store.upsert_concept(
                concept_id=f"{paper_id}_{c[:30]}",
                text=c,
                metadata={"paper_id": paper_id, "type": "concept"},
            )
            for c in extracted.get("concepts", [])
        ]
        if concept_tasks:
            await asyncio.gather(*concept_tasks, return_exceptions=True)

        await self.graph_store.add_paper(
            paper_id=paper_id,
            title=paper.get("title", ""),
            year=paper.get("year", 0),
            authors=paper.get("authors", []),
            concepts=extracted.get("concepts", []),
            methods=extracted.get("methods", []),
        )

        # Write extracted metadata back to ChromaDB so the Papers library can surface it
        try:
            concepts_str = ", ".join(extracted.get("concepts", [])[:8])
            methods_str = ", ".join(extracted.get("methods", [])[:6])
            findings_str = " | ".join(extracted.get("key_findings", [])[:3])
            if concepts_str or methods_str:
                await self.vector_store.update_paper_metadata(paper_id, {
                    "extracted_concepts": concepts_str,
                    "extracted_methods": methods_str,
                    "key_findings": findings_str,
                })
        except Exception as e:
            logger.debug(f"[ke] ChromaDB metadata write-back failed: {e}")

        # Fire-and-forget: extract + persist equations and claims in the background
        text_for_math = paper.get("full_text") or paper.get("abstract", "")
        if text_for_math:
            asyncio.ensure_future(
                _run_equation_extraction(
                    paper_id=paper_id,
                    text=text_for_math,
                    title=paper.get("title", ""),
                    year=paper.get("year"),
                    key_findings=extracted.get("key_findings", []),
                    graph_store=self.graph_store,
                )
            )

        # Fire-and-forget: record temporal knowledge evolution
        if extracted.get("key_findings") and paper.get("year"):
            asyncio.ensure_future(
                _run_temporal_tracking(
                    paper_id=paper_id,
                    title=paper.get("title", ""),
                    year=paper.get("year"),
                    claims=extracted.get("key_findings", []),
                )
            )

        return extracted

    @trace_agent("knowledge_extraction")
    async def extract_from_papers(self, papers: List[Dict]) -> Dict:
        """Extract knowledge from up to 10 papers in parallel (max 3 concurrent LLM calls).

        Papers with short abstracts skip the LLM and use heuristic extraction,
        so the semaphore slot is freed immediately for rich-abstract papers.
        """
        sem = asyncio.Semaphore(3)

        async def _extract_guarded(paper: Dict) -> Dict:
            async with sem:
                try:
                    return await self.extract_from_paper(paper)
                except Exception as e:
                    logger.error(f"Extraction failed for '{paper.get('title', '?')}': {e}")
                    return dict(_EMPTY_EXTRACTION)

        results = await asyncio.gather(
            *[_extract_guarded(p) for p in papers[:10]],
            return_exceptions=False,
        )

        all_concepts: set = set()
        all_methods: set = set()
        all_findings: list = []
        all_questions: list = []

        for r in results:
            all_concepts.update(r.get("concepts", []))
            all_methods.update(r.get("methods", []))
            all_findings.extend(r.get("key_findings", []))
            all_questions.extend(r.get("open_questions", []))

        # Run math extraction concurrently — pure regex, no LLM cost
        math_profile = await _extract_math_batch(papers[:10])

        return {
            "concepts":      list(all_concepts),
            "methods":       list(all_methods),
            "key_findings":  all_findings[:20],
            "open_questions": all_questions[:10],
            "math":          math_profile,
        }
