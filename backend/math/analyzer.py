"""MathAnalyzer — high-level mathematical analysis pipeline for physics papers.

Combines EquationExtractor (fast, regex-only) with SymbolicEngine (SymPy,
optional) to produce a rich mathematical profile of a paper or text excerpt.

All public methods are async and safe to call concurrently.
"""

import asyncio
from collections import Counter
from typing import Dict, List, Optional

from loguru import logger

from math.extractor import Equation, EquationExtractor, find_physics_constants
from math.symbolic import SymbolicEngine


class MathAnalyzer:
    """
    High-level mathematical analysis for physics text.

    Usage::

        analyzer = MathAnalyzer()
        profile  = await analyzer.analyze_paper(text, title="Quantum Gravity")
        similar  = await analyzer.find_similar("E = mc^2", equations)
    """

    def __init__(self):
        self._extractor = EquationExtractor()
        self._engine    = SymbolicEngine()

    # ── Full-paper analysis ────────────────────────────────────────────────────

    async def analyze_paper(
        self,
        text: str,
        title: str = "",
        max_equations: int = 50,
    ) -> Dict:
        """
        Extract and classify all mathematical content in `text`.

        Returns a dict with:
          equation_count, equations (capped at max_equations),
          equation_density (per 100 words), classifications breakdown,
          unique_symbols, physics_constants, has_differential_equations,
          has_integrals, complexity_score (0–1)
        """
        equations = self._extractor.extract(text, max_equations=max_equations)
        constants = self._extractor.find_constants(text)

        word_count = max(len(text.split()), 1)
        density    = len(equations) / word_count * 100

        classifications = dict(Counter(e.classification for e in equations))

        all_symbols: List[str] = []
        seen_sym: set = set()
        for eq in equations:
            for s in eq.symbols:
                if s not in seen_sym:
                    seen_sym.add(s)
                    all_symbols.append(s)

        # Complexity heuristic: weighted by eq types and symbol diversity
        type_weights = {
            "differential": 3, "tensor": 3, "integral": 2,
            "summation": 2, "algebraic": 1, "conservation": 1, "definition": 0.5,
        }
        if equations:
            raw_complexity = sum(
                type_weights.get(e.classification, 1) for e in equations
            ) / len(equations)
            # Normalise to [0, 1] (max realistic raw value ≈ 3)
            complexity = min(1.0, round(raw_complexity / 3.0, 3))
        else:
            complexity = 0.0

        return {
            "equation_count":            len(equations),
            "equations":                 [e.to_dict() for e in equations],
            "equation_density_per_100w": round(density, 3),
            "classifications":           classifications,
            "unique_symbols":            all_symbols[:60],
            "symbol_count":              len(all_symbols),
            "physics_constants":         constants,
            "has_differential_equations": classifications.get("differential", 0) > 0,
            "has_integrals":             classifications.get("integral", 0) > 0,
            "has_tensors":               classifications.get("tensor", 0) > 0,
            "complexity_score":          complexity,
            "symbolic_engine":           self._engine.status(),
        }

    # ── Equation similarity ────────────────────────────────────────────────────

    async def find_similar(
        self,
        query_latex: str,
        equations: List[Equation],
        top_n: int = 5,
        min_score: float = 0.1,
    ) -> List[Dict]:
        """
        Find equations structurally similar to `query_latex` using token overlap.

        Token overlap is fast (no SymPy required) and works well for structural
        similarity (same operators, similar variable names). For exact symbolic
        equivalence, use check_equivalence() on a small candidate set.
        """
        query_tokens = _tokenize_latex(query_latex)
        if not query_tokens:
            return []

        scored = []
        for eq in equations:
            eq_tokens = _tokenize_latex(eq.latex)
            if not eq_tokens:
                continue
            intersection = query_tokens & eq_tokens
            union        = query_tokens | eq_tokens
            jaccard      = len(intersection) / len(union) if union else 0.0
            if jaccard >= min_score:
                scored.append({**eq.to_dict(), "similarity": round(jaccard, 4)})

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_n]

    # ── Symbolic operations (proxy to SymbolicEngine) ─────────────────────────

    async def simplify(self, latex: str) -> Dict:
        return await self._engine.simplify(latex)

    async def solve_for(self, latex: str, variable: str) -> Dict:
        return await self._engine.solve(latex, variable)

    async def check_equivalence(self, latex1: str, latex2: str) -> Dict:
        return await self._engine.check_equivalent(latex1, latex2)

    async def expand(self, latex: str) -> Dict:
        return await self._engine.expand(latex)

    async def factor(self, latex: str) -> Dict:
        return await self._engine.factor(latex)

    async def free_symbols(self, latex: str) -> Dict:
        return await self._engine.free_symbols(latex)

    # ── Batch analysis (for knowledge extractor integration) ──────────────────

    async def analyze_papers_batch(
        self,
        papers: List[Dict],
        text_key: str = "abstract",
    ) -> List[Dict]:
        """
        Analyze a batch of papers concurrently.

        `text_key` selects which paper field to analyze; falls back to
        concatenating title + abstract if the key is missing.
        """
        async def _one(paper: Dict) -> Dict:
            try:
                text = paper.get(text_key) or (
                    paper.get("title", "") + " " + paper.get("abstract", "")
                )
                return await self.analyze_paper(text[:8000], title=paper.get("title", ""))
            except Exception as e:
                logger.debug(f"[math] analyze_paper failed: {e}")
                return {}

        return await asyncio.gather(*[_one(p) for p in papers], return_exceptions=False)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _tokenize_latex(latex: str) -> set:
    """
    Tokenise a LaTeX string into a set of meaningful tokens for overlap scoring.

    Strips positional artefacts (braces, spaces, alignment markers) and keeps
    mathematical operators, commands, and variable tokens.
    """
    import re
    # Extract LaTeX commands (\alpha, \frac, \partial, ...)
    commands = set(re.findall(r"\\[A-Za-z]+", latex))
    # Extract operator symbols
    operators = set(re.findall(r"[=+\-*/^_<>!]", latex))
    # Extract alphabetic tokens (variable names) not part of a command
    vars_ = set(re.findall(r"(?<!\\)(?<![A-Za-z])([A-Za-z]{1,4})(?![A-Za-z])", latex))
    return commands | operators | vars_


# ── Module-level singleton ─────────────────────────────────────────────────────

_analyzer: Optional[MathAnalyzer] = None


def get_analyzer() -> MathAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = MathAnalyzer()
    return _analyzer
