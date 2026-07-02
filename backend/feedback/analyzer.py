"""Feedback analyzer — generates optimization recommendations (Phase 25).

NEVER automatically modifies prompts. Only generates recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class OptimizationRecommendation:
    target: str  # "prompts", "routing", "retrieval", "teaching_style"
    issue: str
    recommendation: str
    priority: str  # "high", "medium", "low"
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "issue": self.issue,
            "recommendation": self.recommendation,
            "priority": self.priority,
            "evidence": self.evidence,
        }


class FeedbackAnalyzer:
    """Rule-based analysis of aggregated feedback."""

    def analyze(self, aggregated: Dict[str, Any]) -> List[OptimizationRecommendation]:
        recs: List[OptimizationRecommendation] = []
        total = aggregated.get("total_feedback", 0)
        if total == 0:
            return recs

        avg_correctness = aggregated.get("avg_correctness")
        avg_completeness = aggregated.get("avg_completeness")
        avg_clarity = aggregated.get("avg_clarity")
        avg_citation = aggregated.get("avg_citation_quality")
        avg_teaching = aggregated.get("avg_teaching_quality")
        hallu_rate = aggregated.get("hallucination_rate", 0.0)

        if hallu_rate > 0.2:
            recs.append(OptimizationRecommendation(
                target="prompts",
                issue="High hallucination rate detected",
                recommendation=(
                    "Add explicit grounding instructions to prompts: "
                    "'Only state facts that are directly supported by the provided papers.' "
                    "Also increase retrieval top-k to provide more grounding context."
                ),
                priority="high",
                evidence={"hallucination_rate": hallu_rate, "threshold": 0.2},
            ))

        if avg_correctness is not None and avg_correctness < 3.0:
            recs.append(OptimizationRecommendation(
                target="prompts",
                issue=f"Low correctness score (avg={avg_correctness})",
                recommendation=(
                    "Review prompt templates for the affected agent. "
                    "Consider adding chain-of-thought reasoning instructions "
                    "and explicit verification steps."
                ),
                priority="high",
                evidence={"avg_correctness": avg_correctness, "threshold": 3.0},
            ))

        if avg_citation is not None and avg_citation < 3.0:
            recs.append(OptimizationRecommendation(
                target="retrieval",
                issue=f"Low citation quality (avg={avg_citation})",
                recommendation=(
                    "Improve retrieval to return more relevant papers. "
                    "Add citation instruction to report writer prompt: "
                    "'Cite specific papers using [Author, Year] format for each claim.'"
                ),
                priority="medium",
                evidence={"avg_citation_quality": avg_citation, "threshold": 3.0},
            ))

        if avg_clarity is not None and avg_clarity < 3.0:
            recs.append(OptimizationRecommendation(
                target="teaching_style",
                issue=f"Low clarity score (avg={avg_clarity})",
                recommendation=(
                    "Add audience-level instructions to explanation prompts. "
                    "Use 'Explain for a [level] student using concrete examples and analogies.'"
                ),
                priority="medium",
                evidence={"avg_clarity": avg_clarity, "threshold": 3.0},
            ))

        if avg_teaching is not None and avg_teaching < 3.0:
            recs.append(OptimizationRecommendation(
                target="routing",
                issue=f"Low teaching quality (avg={avg_teaching})",
                recommendation=(
                    "Route teaching tasks to a model with higher teaching capability. "
                    "Consider installing a dedicated TeachingPlugin with structured pedagogy."
                ),
                priority="low",
                evidence={"avg_teaching_quality": avg_teaching, "threshold": 3.0},
            ))

        if avg_completeness is not None and avg_completeness < 3.0:
            recs.append(OptimizationRecommendation(
                target="prompts",
                issue=f"Low completeness score (avg={avg_completeness})",
                recommendation=(
                    "Increase max_tokens for generation. "
                    "Add 'Ensure the response is comprehensive and covers all aspects of the question' "
                    "to system prompts."
                ),
                priority="medium",
                evidence={"avg_completeness": avg_completeness, "threshold": 3.0},
            ))

        return recs

    def generate_report(
        self,
        aggregated: Dict[str, Any],
        recommendations: List[OptimizationRecommendation],
    ) -> Dict[str, Any]:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": aggregated,
            "recommendation_count": len(recommendations),
            "high_priority": sum(1 for r in recommendations if r.priority == "high"),
            "recommendations": [r.to_dict() for r in recommendations],
            "action_required": any(r.priority == "high" for r in recommendations),
        }
