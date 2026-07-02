"""Benchmark runner for evaluating model outputs against standard datasets (Phase 16)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

from evaluation.metrics import (
    citation_quality_score,
    hallucination_risk_score,
    retrieval_precision_recall,
)


class BenchmarkCategory(str, Enum):
    PHYSICS_QA = "physics_qa"
    DIFFERENTIAL_EQUATIONS = "differential_equations"
    LITERATURE_REVIEW = "literature_review"
    RESEARCH_SYNTHESIS = "research_synthesis"
    SCIENTIFIC_VERIFICATION = "scientific_verification"
    TEACHING = "teaching"
    OCR_EXTRACTION = "ocr_extraction"
    RETRIEVAL = "retrieval"
    HALLUCINATION_DETECTION = "hallucination_detection"
    CITATION_QUALITY = "citation_quality"


@dataclass
class BenchmarkResult:
    item_id: str
    category: BenchmarkCategory
    score: float
    details: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    passed: bool = False


@dataclass
class BenchmarkReport:
    run_id: str
    model: str
    category: BenchmarkCategory
    results: List[BenchmarkResult] = field(default_factory=list)
    avg_score: float = 0.0
    pass_rate: float = 0.0
    avg_latency_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "model": self.model,
            "category": self.category.value,
            "avg_score": self.avg_score,
            "pass_rate": self.pass_rate,
            "avg_latency_ms": self.avg_latency_ms,
            "item_count": len(self.results),
            "timestamp": self.timestamp,
            "results": [
                {
                    "item_id": r.item_id,
                    "score": r.score,
                    "passed": r.passed,
                    "latency_ms": r.latency_ms,
                    "details": r.details,
                }
                for r in self.results
            ],
        }


def _keyword_overlap(response: str, expected: str, threshold: float = 0.3) -> float:
    """Fraction of expected keywords found in response (case-insensitive)."""
    stop = {"a", "an", "the", "is", "it", "in", "of", "to", "and", "or", "for", "with"}
    expected_words = {
        w.lower().strip(".,;:()[]\"'")
        for w in expected.split()
        if len(w) > 2 and w.lower() not in stop
    }
    if not expected_words:
        return 1.0
    response_lower = response.lower()
    matched = sum(1 for w in expected_words if w in response_lower)
    return matched / len(expected_words)


class BenchmarkRunner:
    """
    Evaluates responses against benchmark datasets.
    All scoring is deterministic (no LLM calls).
    """

    def get_dataset(self, category: BenchmarkCategory) -> List[Any]:
        from evaluation.datasets import (
            get_citation_dataset,
            get_diff_eq_dataset,
            get_hallucination_dataset,
            get_literature_dataset,
            get_ocr_dataset,
            get_physics_qa_dataset,
            get_research_synthesis_dataset,
            get_retrieval_dataset,
            get_scientific_verification_dataset,
            get_teaching_dataset,
        )
        mapping = {
            BenchmarkCategory.PHYSICS_QA: get_physics_qa_dataset,
            BenchmarkCategory.DIFFERENTIAL_EQUATIONS: get_diff_eq_dataset,
            BenchmarkCategory.LITERATURE_REVIEW: get_literature_dataset,
            BenchmarkCategory.RESEARCH_SYNTHESIS: get_research_synthesis_dataset,
            BenchmarkCategory.SCIENTIFIC_VERIFICATION: get_scientific_verification_dataset,
            BenchmarkCategory.TEACHING: get_teaching_dataset,
            BenchmarkCategory.OCR_EXTRACTION: get_ocr_dataset,
            BenchmarkCategory.RETRIEVAL: get_retrieval_dataset,
            BenchmarkCategory.HALLUCINATION_DETECTION: get_hallucination_dataset,
            BenchmarkCategory.CITATION_QUALITY: get_citation_dataset,
        }
        return mapping[category]()

    def score_item(
        self,
        item: Any,
        response: str,
        retrieved_papers: Optional[List[Dict]] = None,
    ) -> BenchmarkResult:
        cat = BenchmarkCategory(item.category)
        threshold = 0.35
        papers = retrieved_papers or []

        if cat in (
            BenchmarkCategory.PHYSICS_QA,
            BenchmarkCategory.DIFFERENTIAL_EQUATIONS,
            BenchmarkCategory.LITERATURE_REVIEW,
            BenchmarkCategory.RESEARCH_SYNTHESIS,
            BenchmarkCategory.TEACHING,
            BenchmarkCategory.OCR_EXTRACTION,
        ):
            score = _keyword_overlap(response, item.expected_answer)
            details = {"method": "keyword_overlap", "expected_keywords": item.expected_answer[:100]}

        elif cat == BenchmarkCategory.RETRIEVAL:
            # Use retrieval metrics — treat response as retrieved papers text
            mock_papers = [{"title": response, "abstract": response}]
            metrics = retrieval_precision_recall(item.expected_answer, mock_papers)
            score = metrics["f1"]
            details = metrics

        elif cat == BenchmarkCategory.HALLUCINATION_DETECTION:
            # Parse risk from response; compare to expected level
            paper_count = item.metadata.get("paper_count", 1)
            word_count = item.metadata.get("word_count", len(item.question.split()))
            # Re-run metric on the original content (question is the content)
            mock_papers = [{"title": f"paper_{i}"} for i in range(max(paper_count, 1))]
            metrics = hallucination_risk_score(item.question, mock_papers)
            risk = metrics["risk_score"]
            expected = item.expected_answer.lower()
            if expected == "high" and risk >= 6:
                score = 1.0
            elif expected == "medium" and 3 <= risk < 7:
                score = 1.0
            elif expected == "low" and risk < 4:
                score = 1.0
            else:
                score = 0.3
            details = {**metrics, "expected_level": expected}

        elif cat == BenchmarkCategory.CITATION_QUALITY:
            paper_dicts = item.metadata.get("papers", [])
            metrics = citation_quality_score(item.question, paper_dicts)
            expected = item.expected_answer.lower()
            if expected == "high" and metrics["score"] >= 6:
                score = 1.0
            elif expected == "medium" and 3 <= metrics["score"] < 7:
                score = 1.0
            elif expected == "low" and metrics["score"] < 4:
                score = 1.0
            else:
                score = max(0.0, min(1.0, metrics["score"] / 10))
            details = metrics

        elif cat == BenchmarkCategory.SCIENTIFIC_VERIFICATION:
            expected = item.expected_answer.lower()
            response_lower = response.lower()
            if expected in response_lower:
                score = 1.0
            elif expected == "supported" and any(
                w in response_lower for w in ["confirmed", "verified", "correct", "true", "evidence"]
            ):
                score = 0.8
            elif expected == "contradicted" and any(
                w in response_lower for w in ["false", "incorrect", "wrong", "disproven", "contradict"]
            ):
                score = 0.8
            elif expected == "insufficient_evidence" and any(
                w in response_lower for w in ["unclear", "uncertain", "insufficient", "unknown", "not confirmed"]
            ):
                score = 0.8
            else:
                score = 0.1
            details = {"expected": expected}

        else:
            score = _keyword_overlap(response, item.expected_answer)
            details = {"method": "keyword_overlap"}

        return BenchmarkResult(
            item_id=item.item_id,
            category=cat,
            score=round(score, 4),
            details=details,
            passed=score >= threshold,
        )

    async def run_category(
        self,
        category: BenchmarkCategory,
        model: str,
        response_fn: Optional[Callable] = None,
        max_items: Optional[int] = None,
    ) -> BenchmarkReport:
        import asyncio
        import uuid

        items = self.get_dataset(category)
        if max_items:
            items = items[:max_items]

        results: List[BenchmarkResult] = []
        for item in items:
            t0 = time.monotonic()
            if response_fn:
                try:
                    if asyncio.iscoroutinefunction(response_fn):
                        response = await response_fn(item.question)
                    else:
                        response = response_fn(item.question)
                except Exception as exc:
                    logger.warning(f"[benchmark] response_fn failed for {item.item_id}: {exc}")
                    response = ""
            else:
                response = item.expected_answer  # self-scoring for debugging
            latency_ms = (time.monotonic() - t0) * 1000
            result = self.score_item(item, response)
            result.latency_ms = round(latency_ms, 1)
            results.append(result)

        avg_score = sum(r.score for r in results) / len(results) if results else 0.0
        pass_rate = sum(1 for r in results if r.passed) / len(results) if results else 0.0
        avg_latency = sum(r.latency_ms for r in results) / len(results) if results else 0.0

        report = BenchmarkReport(
            run_id=str(uuid.uuid4()),
            model=model,
            category=category,
            results=results,
            avg_score=round(avg_score, 4),
            pass_rate=round(pass_rate, 4),
            avg_latency_ms=round(avg_latency, 1),
        )
        logger.info(
            f"[benchmark] {category.value} | {model} | avg={avg_score:.3f} pass={pass_rate:.1%}"
        )
        return report

    async def run_all(
        self,
        model: str,
        response_fn: Optional[Callable] = None,
        categories: Optional[List[BenchmarkCategory]] = None,
        max_items_per_category: int = 5,
    ) -> Dict[str, BenchmarkReport]:
        cats = categories or list(BenchmarkCategory)
        reports: Dict[str, BenchmarkReport] = {}
        for cat in cats:
            try:
                report = await self.run_category(cat, model, response_fn, max_items_per_category)
                reports[cat.value] = report
            except Exception as exc:
                logger.error(f"[benchmark] {cat.value} failed: {exc}")
        return reports

    def generate_comparison_report(
        self,
        reports_by_model: Dict[str, Dict[str, BenchmarkReport]],
    ) -> Dict[str, Any]:
        """Compare multiple models across all benchmarks."""
        models = list(reports_by_model.keys())
        all_cats = set()
        for m_reports in reports_by_model.values():
            all_cats.update(m_reports.keys())

        per_category: Dict[str, Dict[str, float]] = {}
        for cat in all_cats:
            per_category[cat] = {}
            for model in models:
                r = reports_by_model.get(model, {}).get(cat)
                if r:
                    per_category[cat][model] = r.avg_score

        best_per_category: Dict[str, str] = {}
        for cat, scores in per_category.items():
            if scores:
                best_per_category[cat] = max(scores, key=lambda m: scores[m])

        overall: Dict[str, float] = {}
        for model in models:
            m_reports = reports_by_model.get(model, {})
            scores = [r.avg_score for r in m_reports.values()]
            overall[model] = round(sum(scores) / len(scores), 4) if scores else 0.0

        ranking = sorted(models, key=lambda m: overall.get(m, 0.0), reverse=True)

        return {
            "models": models,
            "per_category_scores": per_category,
            "best_per_category": best_per_category,
            "overall_scores": overall,
            "ranking": ranking,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
