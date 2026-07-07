"""Stage 10 — Report Generation.

Assembles all pipeline outputs into a ReproducibilityReport.
Computes a weighted reproducibility score (0–100).

Score weights:
  equation_extraction:    20%  (extracted / max(expected, 1))
  parameter_completeness: 20%  (1 - missing/total)
  simulation_success:     20%  (1.0 if success, 0.0 if not)
  numerical_agreement:    20%  (mean(1 - min(rel_error, 1)) across comparisons)
  visual_agreement:       10%  (figures_matched / max(figures_total, 1))
  documentation:          10%  (1 - missing_info_count/10 clamped to 0)
"""

from __future__ import annotations

from typing import List, Optional

from loguru import logger

from .schema import (
    Comparison,
    Discrepancy,
    ExtractedEquation,
    PaperAnalysis,
    Parameter,
    PublishedResult,
    ReproducibilityReport,
    SimConfig,
    SimResult,
    SimulationPlan,
    _new_id,
)

_SCORE_WEIGHTS = {
    "equation_extraction": 0.20,
    "parameter_completeness": 0.20,
    "simulation_success": 0.20,
    "numerical_agreement": 0.20,
    "visual_agreement": 0.10,
    "documentation": 0.10,
}


class ReportGenerator:
    """Assemble a ReproducibilityReport from all pipeline stage outputs."""

    def generate(
        self,
        run_id: str,
        paper_id: str,
        analysis: PaperAnalysis,
        equations: List[ExtractedEquation],
        parameters: List[Parameter],
        plan: SimulationPlan,
        config: SimConfig,
        sim_result: SimResult,
        published_results: List[PublishedResult],
        comparisons: List[Comparison],
        discrepancies: List[Discrepancy],
    ) -> ReproducibilityReport:
        equations_extracted = len(equations)
        parameters_extracted = sum(1 for p in parameters if not p.is_missing)
        parameters_missing = sum(1 for p in parameters if p.is_missing)
        parameters_total = len(parameters)

        figure_results = [p for p in published_results if p.result_type == "figure"]
        table_results = [p for p in published_results if p.result_type == "table"]
        figures_total = len(figure_results)
        tables_total = len(table_results)

        figure_result_ids = {p.result_id for p in figure_results}
        table_result_ids = {p.result_id for p in table_results}

        figures_matched = sum(
            1
            for c in comparisons
            if c.published_result_id in figure_result_ids
            and c.match_quality in ("excellent", "good")
        )
        tables_matched = sum(
            1
            for c in comparisons
            if c.published_result_id in table_result_ids
            and c.match_quality in ("excellent", "good")
        )

        score_breakdown = self._compute_score_breakdown(
            equations_extracted=equations_extracted,
            parameters_extracted=parameters_extracted,
            parameters_total=parameters_total,
            sim_success=sim_result.success,
            comparisons=comparisons,
            figures_matched=figures_matched,
            figures_total=figures_total,
            missing_info_count=len(analysis.missing_sections),
        )

        raw_score = sum(
            score_breakdown[k] * w for k, w in _SCORE_WEIGHTS.items()
        )
        score = min(max(raw_score * 100.0, 0.0), 100.0)
        confidence = min(max(score / 100.0, 0.0), 1.0)

        overall_status = self._determine_status(
            score=score,
            sim_success=sim_result.success,
            comparisons=comparisons,
        )

        missing_information: List[str] = []
        for p in parameters:
            if p.is_missing and p.missing_reason:
                missing_information.append(p.missing_reason)
        missing_information.extend(analysis.missing_sections)

        recommendations = self._build_recommendations(
            score_breakdown=score_breakdown,
            sim_result=sim_result,
            discrepancies=discrepancies,
            parameters=parameters,
        )

        avg_numerical_error = self._avg_rel_error(comparisons)
        largest_disc_identifier = self._largest_discrepancy_identifier(comparisons)

        diagnostic_message: Optional[str] = None
        if not plan.is_supported:
            diagnostic_message = plan.unsupported_reason

        report = ReproducibilityReport(
            run_id=run_id,
            paper_id=paper_id,
            paper_title=analysis.title,
            overall_status=overall_status,
            confidence=confidence,
            score=score,
            score_breakdown=score_breakdown,
            simulation_success=sim_result.success,
            equations_extracted=equations_extracted,
            parameters_extracted=parameters_extracted,
            parameters_missing=parameters_missing,
            figures_matched=figures_matched,
            figures_total=figures_total,
            tables_matched=tables_matched,
            tables_total=tables_total,
            avg_numerical_error=avg_numerical_error,
            largest_discrepancy_identifier=largest_disc_identifier or "",
            discrepancies=discrepancies,
            missing_information=missing_information,
            recommendations=recommendations,
            diagnostic_message=diagnostic_message or "",
        )

        logger.info(
            "ReportGenerator: paper='{}' status='{}' score={:.1f}",
            paper_id,
            overall_status,
            score,
        )
        return report

    # ── Score computation ──────────────────────────────────────────────────────

    def _compute_score_breakdown(
        self,
        equations_extracted: int,
        parameters_extracted: int,
        parameters_total: int,
        sim_success: bool,
        comparisons: List[Comparison],
        figures_matched: int,
        figures_total: int,
        missing_info_count: int,
    ) -> dict:
        eq_score = min(equations_extracted / max(equations_extracted, 1), 1.0)

        if parameters_total > 0:
            param_score = 1.0 - (parameters_total - parameters_extracted) / parameters_total
        else:
            param_score = 1.0

        sim_score = 1.0 if sim_success else 0.0

        if comparisons:
            agreements = []
            for c in comparisons:
                r = abs(c.relative_error) if c.relative_error is not None else 1.0
                agreements.append(1.0 - min(r, 1.0))
            num_score = sum(agreements) / len(agreements)
        else:
            num_score = 0.0

        vis_score = figures_matched / max(figures_total, 1)

        doc_score = max(1.0 - missing_info_count / 10.0, 0.0)

        return {
            "equation_extraction": round(eq_score, 4),
            "parameter_completeness": round(param_score, 4),
            "simulation_success": round(sim_score, 4),
            "numerical_agreement": round(num_score, 4),
            "visual_agreement": round(vis_score, 4),
            "documentation": round(doc_score, 4),
        }

    # ── Status determination ───────────────────────────────────────────────────

    @staticmethod
    def _determine_status(
        score: float,
        sim_success: bool,
        comparisons: List[Comparison],
    ) -> str:
        if not sim_success:
            return "Simulation Failed"
        if not comparisons:
            return "Insufficient Data"
        if score >= 80.0:
            return "Reproduced"
        return "Partially Reproduced"

    # ── Recommendations ────────────────────────────────────────────────────────

    @staticmethod
    def _build_recommendations(
        score_breakdown: dict,
        sim_result: SimResult,
        discrepancies: List[Discrepancy],
        parameters: List[Parameter],
    ) -> List[str]:
        recs: List[str] = []

        param_score = score_breakdown.get("parameter_completeness", 1.0)
        if param_score < 0.7:
            missing_names = [
                p.name or p.symbol
                for p in parameters
                if p.is_missing and (p.name or p.symbol)
            ]
            names_str = ", ".join(missing_names[:5]) if missing_names else "unknown"
            recs.append(
                f"Request supplementary material for missing parameters: {names_str}"
            )

        if not sim_result.success:
            recs.append(
                f"Simulation failed: {sim_result.error}. "
                "Review simulation type selection."
            )

        critical_causes = [
            d.cause_type for d in discrepancies if d.severity == "critical"
        ]
        if critical_causes:
            causes_str = ", ".join(sorted(set(critical_causes)))
            recs.append(f"Critical discrepancies found — verify {causes_str}")

        doc_score = score_breakdown.get("documentation", 1.0)
        if doc_score < 0.5:
            recs.append(
                "Paper lacks reproducibility documentation (random seeds, grid resolution)"
            )

        return recs

    # ── Aggregates ─────────────────────────────────────────────────────────────

    @staticmethod
    def _avg_rel_error(comparisons: List[Comparison]) -> Optional[float]:
        errors = [
            abs(c.relative_error)
            for c in comparisons
            if c.relative_error is not None
        ]
        if not errors:
            return None
        return sum(errors) / len(errors)

    @staticmethod
    def _largest_discrepancy_identifier(
        comparisons: List[Comparison],
    ) -> Optional[str]:
        worst: Optional[Comparison] = None
        for c in comparisons:
            if c.relative_error is None:
                continue
            if worst is None or abs(c.relative_error) > abs(worst.relative_error):
                worst = c
        return worst.published_identifier if worst else None
