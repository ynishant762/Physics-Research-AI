"""
Reviewer Agent — critiques a generated report and extracts actionable weaknesses.
Used in the Writer → Reviewer → Rewriter self-critique loop.
Does NOT call an LLM for simple structural checks; only invokes LLM for content critique.
"""

import json
import re
from typing import Dict, List
from utils.llm import ollama_chat
from monitoring.telemetry import trace_agent


_MIN_WORDS_FOR_LLM_REVIEW = 200  # below this, structural checks alone are enough


class ReviewerAgent:

    @trace_agent("reviewer")
    async def review(self, content: str, topic: str, papers: List[Dict]) -> Dict:
        """Return structured critique of the report content."""
        word_count = len(content.split())
        issues = self._structural_checks(content, word_count)

        # Only call LLM when there is enough content to meaningfully review
        if word_count >= _MIN_WORDS_FOR_LLM_REVIEW:
            llm_critique = await self._llm_review(content, topic, papers)
        else:
            llm_critique = {"strengths": [], "weaknesses": ["Report is too short"], "suggestions": []}

        all_weaknesses = issues + llm_critique.get("weaknesses", [])
        needs_rewrite = len(all_weaknesses) >= 2 or any(
            sev in w.lower() for w in all_weaknesses for sev in ("missing", "no reference", "unclear", "lacks")
        )

        return {
            "word_count": word_count,
            "structural_issues": issues,
            "strengths": llm_critique.get("strengths", []),
            "weaknesses": all_weaknesses,
            "suggestions": llm_critique.get("suggestions", []),
            "score": llm_critique.get("score", 5.0),
            "needs_rewrite": needs_rewrite,
        }

    def _structural_checks(self, content: str, word_count: int) -> List[str]:
        """Fast, deterministic structural checks — no LLM needed."""
        issues = []
        content_lower = content.lower()

        if word_count < 300:
            issues.append(f"Report is very short ({word_count} words); aim for 800+")
        if not re.search(r"\[\d+\]|\[.{1,40},\s*\d{4}\]|et al\.|\\cite", content):
            issues.append("No in-text citations found — add references like [Author, Year]")
        if "introduction" not in content_lower and "background" not in content_lower:
            issues.append("Missing Introduction or Background section")
        if "conclusion" not in content_lower and "summary" not in content_lower:
            issues.append("Missing Conclusion or Summary section")
        if "future" not in content_lower and "further" not in content_lower:
            issues.append("No future work or directions mentioned")

        # Check for repetition (same sentence appearing twice)
        sentences = [s.strip() for s in re.split(r'[.!?]', content) if len(s.strip()) > 40]
        seen = set()
        for s in sentences:
            normalized = " ".join(s.lower().split()[:8])
            if normalized in seen:
                issues.append("Repeated sentence detected — possible LLM repetition artifact")
                break
            seen.add(normalized)

        return issues

    async def _llm_review(self, content: str, topic: str, papers: List[Dict]) -> Dict:
        paper_titles = ", ".join(p.get("title", "")[:60] for p in papers[:5])
        response = await ollama_chat(
            prompt=f"""Review this {topic} report excerpt (first 1500 words):

{content[:1500]}

Available source papers: {paper_titles}

Return JSON:
{{
  "score": 7.5,
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "suggestions": ["do X", "add section Y"]
}}

Be specific. Focus on: accuracy, completeness, citation quality, logical flow.""",
            system="You are a rigorous peer reviewer for a physics journal. Be constructive and specific.",
            task_type="review",
            temperature=0.2,
        )
        try:
            clean = response.strip().strip("```json").strip("```").strip()
            return json.loads(clean) if clean.startswith("{") else {}
        except Exception:
            return {}
