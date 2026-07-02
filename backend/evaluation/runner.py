"""End-to-end evaluation runner for literature review pipeline outputs."""

from typing import Any, Dict

from .metrics import (
    citation_quality_score,
    contradiction_detection_rate,
    gap_discovery_coverage,
    hallucination_risk_score,
    retrieval_precision_recall,
)


class EvaluationRunner:
    """
    Scores a complete literature review result dict end-to-end.

    Accepts the same dict returned by ResearchDirector (keys: topic, papers,
    knowledge, contradictions, gaps, report, reflection) and returns a
    structured scores dict with per-metric details and a blended overall score.

    All metrics are computed deterministically — no I/O, no LLM calls.
    """

    async def run(self, results: Dict[str, Any]) -> Dict[str, Any]:
        topic = results.get("topic", "")
        papers = results.get("papers") or []
        knowledge = results.get("knowledge") or {}
        contradictions = results.get("contradictions") or []
        gaps = results.get("gaps") or []
        report = results.get("report") or {}
        reflection = results.get("reflection") or {}

        content = report.get("content", "")

        # ── Per-metric scoring ────────────────────────────────────────────────
        retrieval = retrieval_precision_recall(topic, papers)
        citations = citation_quality_score(content, papers)
        hallucination = hallucination_risk_score(content, papers)
        contradiction_cov = contradiction_detection_rate(papers, contradictions)
        gap_cov = gap_discovery_coverage(gaps, knowledge)

        # Invert hallucination risk so higher = better (like every other metric)
        hallu_score = 10.0 - hallucination["risk_score"]

        component_scores = {
            "retrieval":              round(retrieval["f1"] * 10, 2),
            "citations":              round(citations["score"], 2),
            "hallucination":          round(hallu_score, 2),
            "contradiction_coverage": round(contradiction_cov["coverage"] * 10, 2),
            "gap_coverage":           round(gap_cov["coverage"] * 10, 2),
        }

        # Weighted average — retrieval + citations most important for validity
        weights = {
            "retrieval":              0.25,
            "citations":              0.25,
            "hallucination":          0.20,
            "contradiction_coverage": 0.15,
            "gap_coverage":           0.15,
        }

        eval_score = sum(component_scores[k] * weights[k] for k in weights)

        # Blend with ReflectionAgent quality score when available (50/50)
        reflection_score = float(reflection.get("quality_score") or 0.0)
        if reflection_score > 0:
            overall = round((eval_score + reflection_score) / 2, 2)
        else:
            overall = round(eval_score, 2)

        return {
            "overall_score": overall,
            "component_scores": component_scores,
            "weights": weights,
            "details": {
                "retrieval": retrieval,
                "citations": citations,
                "hallucination": hallucination,
                "contradiction_coverage": contradiction_cov,
                "gap_coverage": gap_cov,
            },
            "reflection_score": reflection_score,
            "pass": overall >= 6.0,
        }
