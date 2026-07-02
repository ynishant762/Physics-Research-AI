"""Reflection Agent — deterministic quality scoring (no LLM call needed)."""

from typing import Dict, Any
from monitoring.telemetry import trace_agent


class ReflectionAgent:

    @trace_agent("reflection")
    async def evaluate(self, task: str, output: Dict) -> Dict:
        papers = output.get("papers", [])
        contradictions = output.get("contradictions", [])
        gaps = output.get("gaps", [])
        report = output.get("report", {})
        plagiarism = output.get("plagiarism", {})

        papers_found = len(papers)
        word_count = report.get("word_count", 0)
        plag_score = plagiarism.get("overall_score", 0.0)

        # Papers coverage: 0–3 points
        paper_pts = min(papers_found / 5.0, 1.0) * 3.0

        # Report depth: 0–3 points (500 words = 1.5 pts, 1500 = 3 pts)
        depth_pts = min(word_count / 1500.0, 1.0) * 3.0

        # Knowledge breadth: 0–2 points (contradictions + gaps found)
        breadth_pts = min((len(contradictions) + len(gaps)) / 4.0, 1.0) * 2.0

        # Originality: 0–2 points (plagiarism penalty)
        originality_pts = (1.0 - min(plag_score, 1.0)) * 2.0

        quality_score = round(paper_pts + depth_pts + breadth_pts + originality_pts, 1)

        strengths = []
        weaknesses = []

        if papers_found >= 5:
            strengths.append(f"Good literature coverage ({papers_found} papers)")
        else:
            weaknesses.append(f"Limited sources ({papers_found} papers found)")

        if word_count >= 800:
            strengths.append(f"Substantive report ({word_count} words)")
        elif word_count > 0:
            weaknesses.append(f"Report is brief ({word_count} words)")

        if len(contradictions) > 0:
            strengths.append(f"Identified {len(contradictions)} contradictions in the literature")

        if len(gaps) > 0:
            strengths.append(f"Mapped {len(gaps)} research gaps")
        else:
            weaknesses.append("No research gaps identified")

        if plag_score > 0.3:
            weaknesses.append(f"High similarity to existing text ({plag_score:.0%})")
        elif plag_score < 0.1:
            strengths.append("High originality score")

        # Hallucination risk: high when few papers back up a long report
        if papers_found > 0 and word_count > 0:
            words_per_paper = word_count / papers_found
            hallucination_risk = round(min(words_per_paper / 500.0, 10.0), 1)
        else:
            hallucination_risk = 5.0

        recommendations = []
        if papers_found < 5:
            recommendations.append("Search for more relevant papers to broaden coverage")
        if word_count < 800:
            recommendations.append("Expand the report with more detailed analysis")
        if len(gaps) == 0:
            recommendations.append("Run gap discovery to identify underexplored research areas")
        if plag_score > 0.3:
            recommendations.append("Rephrase sections with high similarity to source material")

        return {
            "quality_score": quality_score,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "hallucination_risk": hallucination_risk,
            "recommendations": recommendations,
            "breakdown": {
                "paper_coverage": round(paper_pts, 1),
                "report_depth": round(depth_pts, 1),
                "knowledge_breadth": round(breadth_pts, 1),
                "originality": round(originality_pts, 1),
            },
        }
