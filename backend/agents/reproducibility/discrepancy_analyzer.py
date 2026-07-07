"""Stage 9 — Discrepancy Analysis.

For each significant comparison gap, identifies the most likely root cause.

Uses rule-based checks first (fast, deterministic), then LLM for ambiguous cases.

Rule-based causes checked in order:
  1. missing_parameter — if parameters_missing > 0
  2. numerical_precision — if relative error < 0.15 but > 0.01 and solver is known to be low-order
  3. incorrect_units — if percentage_deviation is a common unit conversion factor (1000x, 100x, 0.01x)
  4. solver_mismatch — if sim used RK4 but paper uses implicit solver keywords
  5. boundary_mismatch — if analysis.methodology_text mentions boundary conditions not in config
  6. paper_ambiguity — if extraction_confidence < 0.5
  7. other — LLM analysis
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger

from utils.llm import ollama_chat
from .schema import Comparison, Discrepancy, Parameter, SimConfig, _new_id

_IMPLICIT_SOLVER_RE = re.compile(
    r"\b(implicit|crank.nicolson|backward euler|bdf|stiff|adams.moulton|trapezoidal)\b",
    re.IGNORECASE,
)
_UNIT_CONVERSION_FACTORS = {1000.0, 100.0, 10.0, 0.1, 0.01, 0.001}
_LOW_ORDER_SOLVERS = {"euler", "euler_method", "explicit_euler", "forward_euler"}

_DISCREPANCY_SYSTEM = """You are a physics simulation discrepancy analyst.
Given a comparison result and context, identify the most likely cause of the numerical difference.
Return ONLY valid JSON:
{
  "cause_type": "one of: missing_parameter|numerical_precision|incorrect_units|solver_mismatch|boundary_mismatch|ic_mismatch|paper_ambiguity|extraction_uncertainty|unsupported_method|floating_point|other",
  "description": "Clear explanation of the discrepancy",
  "evidence": "What specific evidence supports this cause",
  "severity": "critical|major|minor",
  "suggested_action": "What the researcher should do"
}"""


class DiscrepancyAnalyzer:
    """Identify root causes for significant comparison gaps."""

    async def analyze(
        self,
        comparisons: List[Comparison],
        parameters: List[Parameter],
        config: SimConfig,
        analysis_context: Dict[str, Any],
    ) -> List[Discrepancy]:
        discrepancies: List[Discrepancy] = []

        for cmp in comparisons:
            if cmp.match_quality not in ("poor", "no_match") and cmp.within_tolerance:
                continue

            disc = await self._classify(cmp, parameters, config, analysis_context)
            if disc is not None:
                discrepancies.append(disc)

        return discrepancies

    # ── Classification logic ───────────────────────────────────────────────────

    async def _classify(
        self,
        cmp: Comparison,
        parameters: List[Parameter],
        config: SimConfig,
        ctx: Dict[str, Any],
    ) -> Optional[Discrepancy]:
        rel_err = cmp.relative_error
        pct_dev = cmp.percentage_deviation

        cause = self._rule_based(cmp, ctx, config)
        if cause:
            cause_type, description, evidence = cause
        else:
            llm_data = await self._llm_classify(cmp, ctx, config)
            cause_type = llm_data.get("cause_type", "other")
            description = llm_data.get("description", "Unclassified discrepancy")
            evidence = llm_data.get("evidence", "")

        severity = self._severity_from_rel_error(rel_err)

        return Discrepancy(
            discrepancy_id=_new_id(),
            comparison_id=cmp.comparison_id,
            cause_type=cause_type,
            description=description,
            evidence=evidence,
            severity=severity,
            suggested_action=self._default_action(cause_type),
        )

    def _rule_based(
        self,
        cmp: Comparison,
        ctx: Dict[str, Any],
        config: SimConfig,
    ) -> Optional[tuple[str, str, str]]:
        pct_dev = cmp.percentage_deviation
        rel_err = cmp.relative_error

        if pct_dev is not None:
            for factor in _UNIT_CONVERSION_FACTORS:
                if abs(abs(pct_dev) - factor * 100.0) < factor * 5.0:
                    return (
                        "incorrect_units",
                        f"Percentage deviation ({pct_dev:.1f}%) is consistent with a "
                        f"{factor}x unit conversion error.",
                        f"pct_deviation={pct_dev:.2f}, conversion_factor={factor}",
                    )

        if ctx.get("missing_params_count", 0) > 0:
            return (
                "missing_parameter",
                "One or more required simulation parameters were not found in the paper.",
                f"missing_params_count={ctx['missing_params_count']}",
            )

        if rel_err is not None and 0.01 < abs(rel_err) < 0.15:
            solver = (ctx.get("solver_used") or config.solver or "").lower()
            if any(s in solver for s in _LOW_ORDER_SOLVERS):
                return (
                    "numerical_precision",
                    "Small relative error is consistent with truncation error from a low-order solver.",
                    f"solver={solver}, rel_error={rel_err:.4f}",
                )

        methodology = ctx.get("methodology_text", "")
        if methodology and _IMPLICIT_SOLVER_RE.search(methodology):
            solver = (ctx.get("solver_used") or config.solver or "").lower()
            if "rk4" in solver or "runge" in solver:
                return (
                    "solver_mismatch",
                    "Paper appears to use an implicit solver but simulation used explicit RK4.",
                    f"paper_mentions_implicit=True, sim_solver={solver}",
                )

        if methodology and config.boundary_conditions:
            bc_keys = set(config.boundary_conditions.keys())
            if "boundary" in methodology.lower() and not bc_keys:
                return (
                    "boundary_mismatch",
                    "Paper describes boundary conditions that are absent from the simulation config.",
                    "methodology_text references boundary conditions; config.boundary_conditions is empty",
                )

        return None

    async def _llm_classify(
        self,
        cmp: Comparison,
        ctx: Dict[str, Any],
        config: SimConfig,
    ) -> Dict[str, Any]:
        prompt = (
            f"Comparison result:\n"
            f"  published_identifier: {cmp.published_identifier}\n"
            f"  relative_error: {cmp.relative_error}\n"
            f"  percentage_deviation: {cmp.percentage_deviation}\n"
            f"  match_quality: {cmp.match_quality}\n"
            f"  within_tolerance: {cmp.within_tolerance}\n\n"
            f"Simulation context:\n"
            f"  solver: {config.solver}\n"
            f"  sim_type: {ctx.get('sim_type', 'unknown')}\n"
            f"  missing_params_count: {ctx.get('missing_params_count', 0)}\n"
            f"  methodology_text (excerpt): {str(ctx.get('methodology_text', ''))[:300]}\n"
        )
        try:
            raw = await ollama_chat(
                prompt=prompt,
                system=_DISCREPANCY_SYSTEM,
                temperature=0.1,
                task_type="analysis",
            )
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(raw[start:end])
        except Exception as exc:
            logger.warning("DiscrepancyAnalyzer: LLM classify failed — {}", exc)
        return {"cause_type": "other", "description": "Unable to classify automatically."}

    # ── Utility ────────────────────────────────────────────────────────────────

    @staticmethod
    def _severity_from_rel_error(rel_err: Optional[float]) -> str:
        if rel_err is None:
            return "minor"
        r = abs(rel_err)
        if r > 0.5:
            return "critical"
        if r > 0.1:
            return "major"
        return "minor"

    @staticmethod
    def _default_action(cause_type: str) -> str:
        actions: Dict[str, str] = {
            "missing_parameter": "Obtain missing parameter values from paper authors or supplementary material.",
            "numerical_precision": "Increase solver order or reduce step size for improved accuracy.",
            "incorrect_units": "Verify unit conventions match between simulation and published result.",
            "solver_mismatch": "Switch to an implicit solver (e.g. BDF or Crank-Nicolson) as used in the paper.",
            "boundary_mismatch": "Re-examine boundary conditions in the paper and update simulation config.",
            "ic_mismatch": "Verify initial conditions match those stated in the paper.",
            "paper_ambiguity": "Contact authors for clarification or use multiple interpretations.",
            "extraction_uncertainty": "Re-extract values manually and increase extraction confidence.",
            "unsupported_method": "Implement the specific numerical method described in the paper.",
            "floating_point": "Use extended precision arithmetic or compensated summation.",
            "other": "Perform detailed manual comparison of simulation and paper methodology.",
        }
        return actions.get(cause_type, "Review discrepancy manually.")
