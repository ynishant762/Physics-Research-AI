"""Stage 1 — Paper Analysis.

Takes a PDF path + optional arXiv metadata.
Returns a PaperAnalysis with:
  - title, authors, year, journal, field, keywords
  - methodology_text: text of computational/methods sections
  - results_text: text of results/numerical sections
  - computational_sections: list of {name, content, page_hint}
  - missing_sections: what couldn't be found
"""

import asyncio
import json
import re
import uuid
from typing import Dict, List, Optional

from loguru import logger

from utils.parsers import parse_pdf
from utils.llm import ollama_chat
from .schema import PaperAnalysis


# ── constants ─────────────────────────────────────────────────────────────────

_COMPUTATIONAL_KEYWORDS = [
    "computational", "numerical", "simulation", "method", "model",
    "algorithm", "implementation", "calculation", "solver",
]

_METHODOLOGY_HEADERS = re.compile(
    r"(?:method|methodology|computational|numerical|model|simulation|"
    r"algorithm|implementation|approach|formulation|framework)",
    re.IGNORECASE,
)

_RESULTS_HEADERS = re.compile(
    r"(?:result|numerical result|simulation result|discussion|finding|"
    r"output|performance|benchmark|validation|verification|experiment)",
    re.IGNORECASE,
)

_SECTION_BREAK = re.compile(
    r"\n\s*(?:\d+\.?\s+[A-Z]|\b(?:Abstract|Introduction|Background|"
    r"Related Work|Conclusion|Appendix|References|Acknowledgement))",
    re.IGNORECASE,
)

_LLM_SYSTEM = (
    "You are a physics paper metadata extractor. Given paper text, extract structured metadata.\n"
    "Return ONLY valid JSON:\n"
    "{\n"
    '  "title": "...",\n'
    '  "authors": ["..."],\n'
    '  "year": 2024,\n'
    '  "journal": "...",\n'
    '  "field": "...",\n'
    '  "keywords": ["..."],\n'
    '  "methodology_section_headers": ["..."],\n'
    '  "results_section_headers": ["..."]\n'
    "}\n"
    "If a field is not found, use null for year, \"\" for strings, [] for arrays."
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _extract_section_text(
    full_text: str,
    headers: List[str],
    max_chars: int = 3000,
) -> str:
    """Return concatenated text for all matched section headers, up to max_chars each."""
    chunks: List[str] = []
    for header in headers:
        escaped = re.escape(header.strip())
        pattern = re.compile(
            rf"(?i){escaped}[^\n]*\n(.*?)(?=\n\s*(?:\d+\.?\s+[A-Z]|\Z))",
            re.DOTALL,
        )
        m = pattern.search(full_text)
        if m:
            chunk = m.group(1).strip()[:max_chars]
            chunks.append(chunk)
            logger.debug("Extracted section '{}' ({} chars)", header, len(chunk))
    return "\n\n".join(chunks)


def _fallback_section_text(full_text: str, header_re: re.Pattern, max_chars: int = 3000) -> str:
    """Scan full_text with a regex for likely header lines; extract up to max_chars after each."""
    chunks: List[str] = []
    for m in header_re.finditer(full_text):
        start = m.start()
        snippet = full_text[start : start + max_chars]
        chunks.append(snippet.strip())
        if len(chunks) >= 3:
            break
    return "\n\n".join(chunks)


def _parse_llm_json(raw: str) -> Dict:
    """Extract JSON object from LLM output, stripping markdown fences if present."""
    raw = raw.strip()
    # strip ```json ... ``` fences
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try to extract the first {...} block
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


# ── main class ────────────────────────────────────────────────────────────────


class PaperAnalyzer:
    """Stage 1 of the ARE pipeline."""

    async def analyze(
        self,
        pdf_path: str,
        metadata: Optional[Dict] = None,
    ) -> PaperAnalysis:
        paper_id = str(uuid.uuid4())[:12]
        metadata = metadata or {}

        # ── Step 1: parse PDF ──────────────────────────────────────────────
        try:
            parsed = await asyncio.to_thread(parse_pdf, pdf_path)
            logger.debug("PDF parsed: {} pages, {} chars", parsed.get("page_count", 0), len(parsed.get("full_text", "")))
        except Exception as exc:
            logger.warning("PDF parse failed for {}: {}", pdf_path, exc)
            return PaperAnalysis(
                paper_id=paper_id,
                title=metadata.get("title", ""),
                missing_sections=["all - PDF parse failed"],
            )

        full_text: str = parsed.get("full_text", "")
        sections: List[Dict] = parsed.get("sections", [])
        page_count: int = parsed.get("page_count", 0)

        # ── Step 2: seed from parsed result + metadata overrides ───────────
        title: str = metadata.get("title") or parsed.get("title", "")
        abstract: str = metadata.get("abstract") or parsed.get("abstract", "")

        # ── Step 3: LLM metadata extraction ───────────────────────────────
        llm_data: Dict = {}
        try:
            raw_llm = await ollama_chat(
                prompt=(
                    f"Extract metadata from this physics paper text:\n\n"
                    f"{full_text[:6000]}"
                ),
                system=_LLM_SYSTEM,
                temperature=0.1,
                task_type="extraction",
            )
            llm_data = _parse_llm_json(raw_llm)
            logger.debug("LLM metadata extracted: {}", list(llm_data.keys()))
        except Exception as exc:
            logger.warning("LLM metadata extraction failed: {}", exc)

        # Resolve fields (metadata arg overrides LLM, which overrides parsed)
        title = metadata.get("title") or llm_data.get("title") or title or ""
        authors: List[str] = (
            metadata.get("authors")
            or llm_data.get("authors")
            or []
        )
        year_raw = metadata.get("year") or llm_data.get("year")
        try:
            year: Optional[int] = int(year_raw) if year_raw is not None else None
        except (TypeError, ValueError):
            year = None

        journal: str = metadata.get("journal") or llm_data.get("journal") or ""
        # PaperAnalysis uses `physics_field` to avoid shadowing the `field` builtin
        physics_field: str = metadata.get("field") or llm_data.get("field") or ""
        keywords: List[str] = metadata.get("keywords") or llm_data.get("keywords") or []

        methodology_headers: List[str] = llm_data.get("methodology_section_headers") or []
        results_headers: List[str] = llm_data.get("results_section_headers") or []

        # ── Step 4: extract methodology_text and results_text ─────────────
        methodology_text: str = ""
        if methodology_headers:
            methodology_text = _extract_section_text(full_text, methodology_headers)
        if not methodology_text:
            methodology_text = _fallback_section_text(full_text, _METHODOLOGY_HEADERS)

        results_text: str = ""
        if results_headers:
            results_text = _extract_section_text(full_text, results_headers)
        if not results_text:
            results_text = _fallback_section_text(full_text, _RESULTS_HEADERS)

        # ── Step 5: build computational_sections ──────────────────────────
        computational_sections: List[Dict] = []
        for sec in sections:
            sec_name: str = str(sec.get("name", "") or sec.get("title", "")).lower()
            if any(kw in sec_name for kw in _COMPUTATIONAL_KEYWORDS):
                computational_sections.append(
                    {
                        "name": sec.get("name") or sec.get("title", ""),
                        "content": str(sec.get("content", "") or sec.get("text", ""))[:3000],
                        "page_hint": sec.get("page", sec.get("page_num", None)),
                    }
                )
        logger.debug("{} computational sections found", len(computational_sections))

        # ── Step 6: identify missing_sections ─────────────────────────────
        missing_sections: List[str] = []
        if not methodology_text:
            missing_sections.append("methodology")
            logger.warning("No methodology section found in paper {}", paper_id)
        if not results_text:
            missing_sections.append("results")
            logger.warning("No results section found in paper {}", paper_id)
        if not abstract:
            missing_sections.append("abstract")
            logger.warning("No abstract found in paper {}", paper_id)

        # ── Step 7: return ─────────────────────────────────────────────────
        return PaperAnalysis(
            paper_id=paper_id,
            title=title,
            authors=authors,
            year=year,
            journal=journal,
            physics_field=physics_field,
            keywords=keywords,
            abstract=abstract,
            methodology_text=methodology_text,
            results_text=results_text,
            computational_sections=computational_sections,
            full_text=full_text,
            page_count=page_count,
            missing_sections=missing_sections,
        )
