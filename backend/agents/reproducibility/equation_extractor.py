"""Stage 2 — Equation Extraction (ARE-specific, no DB side-effects).

Primary path: downloads the arXiv source tarball and parses raw .tex files
for exact LaTeX — no Unicode approximation artifacts from PDF rendering.

Fallback path: regex scan on the PDF text from PaperAnalysis when the paper
is not an arXiv submission or the tarball download fails.

Returns List[ExtractedEquation] with full provenance.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger

from utils.llm import ollama_chat
from .schema import ExtractedEquation, PaperAnalysis, _new_id


# ── arXiv ID detection ────────────────────────────────────────────────────────

_ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")


def _looks_like_arxiv(paper_id: str) -> bool:
    return bool(_ARXIV_ID_RE.match(paper_id.strip()))


def _strip_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id.strip())


# ── TeX equation patterns ─────────────────────────────────────────────────────

_TEX_ENV_RE = re.compile(
    r"\\begin\{(equation|align|eqnarray|gather|multline)\*?\}"
    r"(.*?)"
    r"\\end\{\1\*?\}",
    re.DOTALL,
)
_DISPLAY_MATH_RE = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)
_LABEL_RE        = re.compile(r"\\label\{([^}]+)\}")
_TAG_RE          = re.compile(r"\\tag\{([^}]+)\}")

# ── PDF text fallback patterns ────────────────────────────────────────────────

_PDF_DISPLAY_RE = re.compile(
    r"\\\[(.+?)\\\]|\\begin\{equation\*?\}(.+?)\\end\{equation\*?\}",
    re.DOTALL,
)
_PDF_INLINE_RE = re.compile(r"\$([^$\n]{4,120})\$")
_PDF_EQ_NUM_RE = re.compile(r"\((\d+(?:\.\d+)?[a-z]?)\)\s*$", re.MULTILINE)

# ── LLM enrichment ────────────────────────────────────────────────────────────

_ENRICH_SYSTEM = """You are a physics equation analyst.
Given a LaTeX equation and surrounding context, extract structured info.
Return ONLY valid JSON:
{
  "equation_type": "governing|differential|algebraic|constraint|conservation|objective|other",
  "variables": {"symbol": "physical meaning"},
  "units": {"symbol": "SI unit"},
  "dependencies": ["symbols this depends on"],
  "domain": "quantum_mechanics|electrodynamics|thermodynamics|general_relativity|fluid_dynamics|statistical_mechanics|condensed_matter|particle_physics|classical_mechanics|optics|other",
  "plain_description": "one sentence"
}
Only include variables that actually appear in the equation."""

_MAX_EQ    = 20
_MAX_ENRICH = 12
_SEM_SLOTS  = 3


# ── arXiv source download ─────────────────────────────────────────────────────

async def _download_tarball(arxiv_id: str) -> Optional[bytes]:
    """Download arXiv source tarball. Returns raw bytes or None on failure."""
    try:
        import httpx
        url = f"https://arxiv.org/src/{arxiv_id}"
        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": "PhysicsResearchAI/1.0"},
        ) as client:
            resp = await client.get(url)
            if resp.status_code == 200 and len(resp.content) > 500:
                return resp.content
            logger.debug(f"[eq_extract] arXiv src {arxiv_id}: HTTP {resp.status_code}")
            return None
    except Exception as exc:
        logger.debug(f"[eq_extract] tarball download failed ({arxiv_id}): {exc}")
        return None


def _find_main_tex(tex_files: List[Path]) -> Optional[Path]:
    """Pick the main .tex file (the one containing \\begin{document})."""
    candidates = []
    for f in tex_files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
            if r"\begin{document}" in text:
                candidates.append((f, len(text)))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][0]


def _extract_from_tex(tex_source: str, paper_id: str) -> List[Tuple[str, str, str]]:
    """
    Return list of (latex, eq_number, context_snippet) from a TeX source string.
    """
    results: List[Tuple[str, str, str]] = []

    def _context(start: int, end: int) -> str:
        snip = tex_source[max(0, start - 100): end + 100]
        return re.sub(r"\s+", " ", snip).strip()[:200]

    # Named environments
    for m in _TEX_ENV_RE.finditer(tex_source):
        latex = m.group(2).strip()
        if len(latex) < 3 or len(latex) > 800:
            continue
        ctx = _context(m.start(), m.end())
        # Look for \label or \tag nearby (within 50 chars after closing tag)
        suffix = tex_source[m.end(): m.end() + 60]
        label_m = _LABEL_RE.search(ctx + suffix)
        tag_m   = _TAG_RE.search(ctx + suffix)
        eq_num  = (label_m.group(1) if label_m else "") or (tag_m.group(1) if tag_m else "")
        results.append((latex, eq_num, ctx))

    # Display math $$...$$
    for m in _DISPLAY_MATH_RE.finditer(tex_source):
        latex = m.group(1).strip()
        if len(latex) < 3 or len(latex) > 600:
            continue
        ctx = _context(m.start(), m.end())
        results.append((latex, "", ctx))

    # Deduplicate by 25-char latex prefix
    seen: set = set()
    unique: List[Tuple[str, str, str]] = []
    for item in results:
        key = item[0][:25]
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique[:_MAX_EQ]


# ── PDF text fallback ─────────────────────────────────────────────────────────

def _extract_from_pdf_text(text: str) -> List[Tuple[str, str]]:
    """Fallback regex on PDF plain text. Returns (latex, eq_number) pairs."""
    raw: List[Tuple[str, str]] = []

    for m in _PDF_DISPLAY_RE.finditer(text):
        latex = (m.group(1) or m.group(2) or "").strip()
        if 4 <= len(latex) <= 600:
            end = m.end()
            eq_m = _PDF_EQ_NUM_RE.search(text[end: end + 20])
            raw.append((latex, eq_m.group(1) if eq_m else ""))

    for m in _PDF_INLINE_RE.finditer(text):
        latex = m.group(1).strip()
        if any(c in latex for c in [r"\\", "frac", "sum", "int", "=", "^"]):
            raw.append((latex, ""))

    seen: set = set()
    unique: List[Tuple[str, str]] = []
    for latex, eq_num in raw:
        key = latex[:20]
        if key not in seen:
            seen.add(key)
            unique.append((latex, eq_num))
    return unique[:_MAX_EQ]


# ── LLM enrichment ────────────────────────────────────────────────────────────

async def _enrich(latex: str, context: str, sem: asyncio.Semaphore) -> Dict:
    async with sem:
        try:
            resp = await ollama_chat(
                prompt=f"Equation: {latex[:300]}\nContext: {context[:300]}",
                system=_ENRICH_SYSTEM,
                temperature=0.05,
                task_type="extraction",
            )
            clean = resp.strip().strip("```json").strip("```").strip()
            return json.loads(clean)
        except Exception as exc:
            logger.debug(f"[eq_extract] enrich failed: {exc}")
            return {}


# ── Main class ────────────────────────────────────────────────────────────────

class EquationExtractorStage:
    """Stage 2 — returns ExtractedEquation objects without DB writes."""

    async def extract(self, analysis: PaperAnalysis) -> List[ExtractedEquation]:
        paper_id = analysis.paper_id
        raw_items: List[Tuple[str, str, str]] = []  # (latex, eq_num, context)
        source = "pdf_fallback"

        # ── Primary: arXiv source tarball ─────────────────────────────────────
        if _looks_like_arxiv(paper_id):
            clean_id = _strip_version(paper_id)
            tarball_bytes = await _download_tarball(clean_id)

            if tarball_bytes:
                tmp_dir = tempfile.mkdtemp(prefix="are_tex_")
                try:
                    with tarfile.open(fileobj=io.BytesIO(tarball_bytes), mode="r:gz") as tf:
                        tex_members = [
                            m for m in tf.getmembers()
                            if m.name.endswith(".tex") and m.size < 5_000_000
                        ]
                        tf.extractall(tmp_dir, members=tex_members)

                    tex_files = list(Path(tmp_dir).rglob("*.tex"))
                    main_tex = _find_main_tex(tex_files)

                    if main_tex:
                        tex_source = main_tex.read_text(encoding="utf-8", errors="replace")
                        raw_items = _extract_from_tex(tex_source, paper_id)
                        source = "arxiv_tarball"
                        logger.debug(
                            f"[eq_extract] {len(raw_items)} eqs from TeX source "
                            f"({paper_id})"
                        )
                except Exception as exc:
                    logger.warning(f"[eq_extract] TeX parse failed for {paper_id}: {exc}")
                finally:
                    import shutil
                    try:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                    except Exception:
                        pass

        # ── Fallback: PDF plain text ───────────────────────────────────────────
        if not raw_items:
            text = analysis.methodology_text or analysis.full_text
            pdf_pairs = _extract_from_pdf_text(text)
            raw_items = [(lat, eq_num, "") for lat, eq_num in pdf_pairs]
            logger.debug(
                f"[eq_extract] {len(raw_items)} eqs from PDF text ({paper_id})"
            )

        if not raw_items:
            return []

        # ── LLM enrichment ─────────────────────────────────────────────────────
        sem = asyncio.Semaphore(_SEM_SLOTS)
        enrich_tasks = [
            _enrich(latex, ctx, sem)
            for latex, _, ctx in raw_items[:_MAX_ENRICH]
        ]
        enriched = await asyncio.gather(*enrich_tasks, return_exceptions=True)

        equations: List[ExtractedEquation] = []
        for i, (latex, eq_num, ctx) in enumerate(raw_items):
            meta = enriched[i] if i < len(enriched) and isinstance(enriched[i], dict) else {}
            equations.append(ExtractedEquation(
                equation_id    = _new_id(),
                latex          = latex,
                equation_number= eq_num,
                equation_type  = meta.get("equation_type", "other"),
                variables      = meta.get("variables", {}),
                units          = meta.get("units", {}),
                dependencies   = meta.get("dependencies", []),
                domain         = meta.get("domain", "other"),
                location       = source,
                context        = ctx,
                provenance     = f"{paper_id}::{source}",
            ))

        return equations
