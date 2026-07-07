"""Stage 8 — Comparison Engine.

Compares simulation outputs against published results.
Computes: absolute error, relative error, RMSE, MAE, correlation,
percentage deviation, tolerance compliance.

Matching strategy:
  1. Direct scalar comparison when both sides have single values
  2. Array comparison when both sides have matching-length arrays
  3. Statistical comparison (mean/std) when arrays differ in length
  4. No-match when simulation produced no comparable output
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

from loguru import logger

from .schema import Comparison, PublishedResult, SimResult, _new_id

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


class ComparisonEngine:
    """Compare SimResult against a list of PublishedResult objects."""

    def compare(
        self,
        sim_result: SimResult,
        published_results: List[PublishedResult],
    ) -> List[Comparison]:
        if not sim_result.success:
            return []

        comparisons: List[Comparison] = []
        sim_val = self._extract_single_value(sim_result.numerical_result)
        sim_list = self._coerce_to_list(sim_result.numerical_result)

        for pub in published_results:
            if not pub.values:
                continue

            cmp = Comparison(
                comparison_id=_new_id(),
                sim_output_key="numerical_result",
                published_result_id=pub.result_id,
                published_identifier=pub.identifier,
                tolerance_used=0.05,
            )

            pub_val_single = pub.values[0] if len(pub.values) == 1 else None
            pub_list = pub.values

            if sim_val is not None and pub_val_single is not None:
                self._scalar_comparison(cmp, sim_val, pub_val_single)
            elif sim_list and pub_list:
                if len(sim_list) == len(pub_list):
                    self._array_comparison(cmp, sim_list, pub_list)
                else:
                    self._statistical_comparison(cmp, sim_list, pub_list)
            else:
                cmp.match_quality = "no_match"

            comparisons.append(cmp)

        return comparisons

    # ── Comparison strategies ──────────────────────────────────────────────────

    def _scalar_comparison(
        self, cmp: Comparison, sim: float, pub: float
    ) -> None:
        abs_err = abs(sim - pub)
        rel_err = abs_err / abs(pub) if pub != 0.0 else None
        pct_dev = (rel_err * 100.0) if rel_err is not None else None

        cmp.absolute_error = abs_err
        cmp.relative_error = rel_err
        cmp.percentage_deviation = pct_dev
        cmp.within_tolerance = (
            abs(rel_err) <= cmp.tolerance_used if rel_err is not None else False
        )
        cmp.match_quality = self._quality_from_rel_error(rel_err)

    def _array_comparison(
        self, cmp: Comparison, sim: List[float], pub: List[float]
    ) -> None:
        cmp.rmse = self._compute_rmse(sim, pub)
        cmp.mae = self._compute_mae(sim, pub)
        cmp.correlation = self._safe_correlation(sim, pub)

        sim_mean = sum(sim) / len(sim)
        pub_mean = sum(pub) / len(pub)
        abs_err = abs(sim_mean - pub_mean)
        rel_err = abs_err / abs(pub_mean) if pub_mean != 0.0 else None

        cmp.absolute_error = abs_err
        cmp.relative_error = rel_err
        cmp.percentage_deviation = (rel_err * 100.0) if rel_err is not None else None
        cmp.within_tolerance = (
            abs(rel_err) <= cmp.tolerance_used if rel_err is not None else False
        )
        cmp.match_quality = self._quality_from_rel_error(rel_err)

    def _statistical_comparison(
        self, cmp: Comparison, sim: List[float], pub: List[float]
    ) -> None:
        sim_mean = sum(sim) / len(sim)
        pub_mean = sum(pub) / len(pub)
        abs_err = abs(sim_mean - pub_mean)
        rel_err = abs_err / abs(pub_mean) if pub_mean != 0.0 else None

        cmp.absolute_error = abs_err
        cmp.relative_error = rel_err
        cmp.percentage_deviation = (rel_err * 100.0) if rel_err is not None else None
        cmp.within_tolerance = (
            abs(rel_err) <= cmp.tolerance_used if rel_err is not None else False
        )
        cmp.match_quality = self._quality_from_rel_error(rel_err)

    # ── Quality classification ─────────────────────────────────────────────────

    @staticmethod
    def _quality_from_rel_error(rel_err: Optional[float]) -> str:
        if rel_err is None:
            return "no_match"
        r = abs(rel_err)
        if r < 0.01:
            return "excellent"
        if r < 0.05:
            return "good"
        if r < 0.20:
            return "partial"
        if r < 0.50:
            return "poor"
        return "no_match"

    # ── Math helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _compute_rmse(predicted: List[float], actual: List[float]) -> float:
        if _HAS_NUMPY:
            p = np.array(predicted, dtype=float)
            a = np.array(actual, dtype=float)
            return float(np.sqrt(np.mean((p - a) ** 2)))
        n = len(predicted)
        return math.sqrt(sum((p - a) ** 2 for p, a in zip(predicted, actual)) / n)

    @staticmethod
    def _compute_mae(predicted: List[float], actual: List[float]) -> float:
        if _HAS_NUMPY:
            p = np.array(predicted, dtype=float)
            a = np.array(actual, dtype=float)
            return float(np.mean(np.abs(p - a)))
        n = len(predicted)
        return sum(abs(p - a) for p, a in zip(predicted, actual)) / n

    @staticmethod
    def _safe_correlation(a: List[float], b: List[float]) -> Optional[float]:
        try:
            if _HAS_NUMPY:
                return float(np.corrcoef(a, b)[0, 1])
            n = len(a)
            if n < 2:
                return None
            mean_a = sum(a) / n
            mean_b = sum(b) / n
            num = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
            den_a = math.sqrt(sum((x - mean_a) ** 2 for x in a))
            den_b = math.sqrt(sum((y - mean_b) ** 2 for y in b))
            if den_a == 0.0 or den_b == 0.0:
                return None
            return num / (den_a * den_b)
        except Exception:
            return None

    @staticmethod
    def _extract_single_value(numerical_result: Any) -> Optional[float]:
        if numerical_result is None:
            return None
        if isinstance(numerical_result, (int, float)):
            return float(numerical_result)
        if isinstance(numerical_result, list) and numerical_result:
            first = numerical_result[0]
            if isinstance(first, (int, float)):
                return float(first)
        if isinstance(numerical_result, dict) and numerical_result:
            first = next(iter(numerical_result.values()))
            if isinstance(first, (int, float)):
                return float(first)
        return None

    @staticmethod
    def _coerce_to_list(numerical_result: Any) -> List[float]:
        if numerical_result is None:
            return []
        if isinstance(numerical_result, (int, float)):
            return [float(numerical_result)]
        if isinstance(numerical_result, list):
            out: List[float] = []
            for item in numerical_result:
                if isinstance(item, (int, float)):
                    out.append(float(item))
            return out
        return []
