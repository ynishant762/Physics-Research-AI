"""Stage 7 — Published Result Extraction.

Extracts figures, tables, and numerical values reported in the paper.
These become the comparison targets for Stage 8.

Uses LLM to parse the results section for:
  - Named figures (Figure 1, Fig. 2a) and their described quantities
  - Tables with numerical entries
  - Inline numerical results ("we obtain X = 3.14 ± 0.02")

Never invents numbers. If a value is described qualitatively without a
number, records it as a qualitative result (extraction_confidence < 0.4).
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from typing import Any, Dict, List, Optional

from loguru import logger

from utils.llm import ollama_chat
from agents.reproducibility.schema import PaperAnalysis, PublishedResult

# ---------------------------------------------------------------------------
# LLM system prompt
# ---------------------------------------------------------------------------

_EXTRACTOR_SYSTEM = """You are a physics results extractor. Extract all numerical results from the paper's results section.
Return ONLY valid JSON array:
[{
  "result_type": "figure|table|value",
  "identifier": "Figure 3",
  "description": "Time evolution of position x(t)",
  "values": [1.23, 4.56],
  "units": "m",
  "error_bars": [0.01, 0.02],
  "location": "Section 4.1",
  "context": "As shown in Figure 3, the position reaches...",
  "extraction_confidence": 0.85
}]
Only include entries with at least one numerical value.
For values [], include them if the description clearly names a quantity even without a number (set extraction_confidence < 0.4).
error_bars: [] if not mentioned."""

# ---------------------------------------------------------------------------
# Inline value regex
# Pattern captures:
#   group(1) — operator (=, ≈, ≃)
#   group(2) — the number
#   group(3) — optional unit string
# ---------------------------------------------------------------------------

_INLINE_VALUE_RE = re.compile(
    r"([=≈≃]\s*)"
    r"([-+]?\d+\.?\d*(?:[eE][+-]?\d+)?)"
    r"\s*(?:\\pm\s*\d+\.?\d*\s*)?"
    r"([a-zA-Z/²³⁻¹]+)?",
)

# ---------------------------------------------------------------------------
# ResultExtractor
# ---------------------------------------------------------------------------


class ResultExtractor:
    """Stage 7: extracts published results from a paper for comparison."""

    # ── Public interface ──────────────────────────────────────────────────────

    async def extract(self, analysis: PaperAnalysis) -> List[PublishedResult]:
        """Extract published results from a PaperAnalysis.

        Returns results sorted by extraction_confidence descending.
        Never raises.
        """
        try:
            results_text = self._select_results_text(analysis)
            return await self._run_extraction(results_text)
        except Exception as exc:
            logger.warning(f"[result_extractor] extract() failed: {exc}")
            return []

    async def extract_from_text(
        self, text: str, paper_id: str
    ) -> List[PublishedResult]:
        """Extract published results from raw text.

        Identical logic to extract() but accepts a raw string directly.
        Never raises.
        """
        try:
            if not text or not text.strip():
                logger.debug(f"[result_extractor] empty text for paper_id={paper_id}")
                return []
            return await self._run_extraction(text)
        except Exception as exc:
            logger.warning(
                f"[result_extractor] extract_from_text() failed for {paper_id}: {exc}"
            )
            return []

    # ── Text selection ────────────────────────────────────────────────────────

    @staticmethod
    def _select_results_text(analysis: PaperAnalysis) -> str:
        """Choose the best text slice for result extraction."""
        if analysis.results_text and analysis.results_text.strip():
            return analysis.results_text[:4000]
        if analysis.full_text:
            half = len(analysis.full_text) // 2
            return analysis.full_text[half : half + 3000]
        return ""

    # ── Core extraction pipeline ──────────────────────────────────────────────

    async def _run_extraction(self, text: str) -> List[PublishedResult]:
        """Run LLM + regex extraction, de-duplicate, and sort."""
        if not text or not text.strip():
            logger.debug("[result_extractor] no text to extract from")
            return []

        llm_results   = await self._llm_extract(text)
        regex_results = self._regex_extract(text)

        # Merge: drop regex results whose value is already in LLM results.
        llm_values = self._flatten_values(llm_results)
        deduped_regex: List[PublishedResult] = []
        for r in regex_results:
            if not self._covered_by(r.values, llm_values, tolerance=0.01):
                deduped_regex.append(r)

        combined = llm_results + deduped_regex
        combined.sort(key=lambda r: r.extraction_confidence, reverse=True)

        logger.debug(
            f"[result_extractor] llm={len(llm_results)} regex={len(regex_results)} "
            f"deduped_regex={len(deduped_regex)} total={len(combined)}"
        )
        return combined

    # ── LLM extraction ────────────────────────────────────────────────────────

    async def _llm_extract(self, text: str) -> List[PublishedResult]:
        """Call the LLM to extract structured results.  Returns [] on failure."""
        try:
            response = await ollama_chat(
                prompt=f"Results section:\n{text}",
                system=_EXTRACTOR_SYSTEM,
                temperature=0.05,
                task_type="extraction",
            )
            raw = response.strip()
            # Strip markdown code fences if present.
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
            raw = re.sub(r"\s*```$",          "", raw, flags=re.MULTILINE)
            raw = raw.strip()

            items: List[Dict[str, Any]] = json.loads(raw)
            if not isinstance(items, list):
                logger.warning("[result_extractor] LLM returned non-list JSON")
                return []

            results: List[PublishedResult] = []
            for item in items:
                try:
                    result = self._item_to_result(item)
                    results.append(result)
                except Exception as inner:
                    logger.debug(f"[result_extractor] skipping LLM item: {inner}")

            return results

        except json.JSONDecodeError as exc:
            logger.warning(f"[result_extractor] LLM JSON parse error: {exc}")
            return []
        except Exception as exc:
            logger.warning(f"[result_extractor] LLM extraction failed: {exc}")
            return []

    @staticmethod
    def _item_to_result(item: Dict[str, Any]) -> PublishedResult:
        """Convert a raw LLM dict to a PublishedResult."""
        raw_values = item.get("values") or []
        values: List[float] = []
        for v in raw_values:
            try:
                values.append(float(v))
            except (TypeError, ValueError):
                pass

        raw_errors = item.get("error_bars") or []
        error_bars: List[float] = []
        for e in raw_errors:
            try:
                error_bars.append(float(e))
            except (TypeError, ValueError):
                pass

        confidence = float(item.get("extraction_confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))

        return PublishedResult(
            result_id=str(uuid.uuid4()),
            result_type=str(item.get("result_type", "value")),
            identifier=str(item.get("identifier", "")),
            description=str(item.get("description", "")),
            values=values,
            units=str(item.get("units", "")),
            error_bars=error_bars,
            location=str(item.get("location", "")),
            context=str(item.get("context", "")),
            extraction_confidence=confidence,
        )

    # ── Regex extraction ──────────────────────────────────────────────────────

    def _regex_extract(self, text: str) -> List[PublishedResult]:
        """Scan text for inline numerical values using _INLINE_VALUE_RE."""
        results: List[PublishedResult] = []
        for i, match in enumerate(_INLINE_VALUE_RE.finditer(text)):
            try:
                num_str  = match.group(2)
                unit_str = (match.group(3) or "").strip()
                value    = float(num_str)

                # Provide 30 characters of surrounding context.
                start   = max(0, match.start() - 30)
                end     = min(len(text), match.end() + 30)
                context = text[start:end].strip()

                results.append(PublishedResult(
                    result_id=str(uuid.uuid4()),
                    result_type="value",
                    identifier=f"inline_{i}",
                    description=context,
                    values=[value],
                    units=unit_str,
                    error_bars=[],
                    location="inline",
                    context=context,
                    extraction_confidence=0.7,
                ))
            except Exception as exc:
                logger.debug(f"[result_extractor] regex match {i} failed: {exc}")

        return results

    # ── De-duplication helpers ────────────────────────────────────────────────

    @staticmethod
    def _flatten_values(results: List[PublishedResult]) -> List[float]:
        flat: List[float] = []
        for r in results:
            flat.extend(r.values)
        return flat

    @staticmethod
    def _covered_by(
        candidate_values: List[float],
        reference_values: List[float],
        tolerance: float = 0.01,
    ) -> bool:
        """Return True if every candidate value is within tolerance of a reference value."""
        if not candidate_values:
            return False
        for cv in candidate_values:
            matched = False
            for rv in reference_values:
                if rv == 0.0:
                    if abs(cv) < tolerance:
                        matched = True
                        break
                elif abs((cv - rv) / rv) <= tolerance:
                    matched = True
                    break
            if not matched:
                return False
        return True
