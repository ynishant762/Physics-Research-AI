"""Tests for Phase 16 — Evaluation Framework."""

import pytest

from evaluation.benchmark import (
    BenchmarkCategory, BenchmarkReport, BenchmarkResult, BenchmarkRunner,
    _keyword_overlap,
)
from evaluation.datasets import (
    BenchmarkItem,
    get_physics_qa_dataset,
    get_diff_eq_dataset,
    get_retrieval_dataset,
    get_hallucination_dataset,
    get_citation_dataset,
    get_teaching_dataset,
    get_research_synthesis_dataset,
    get_scientific_verification_dataset,
    get_literature_dataset,
    get_ocr_dataset,
)


# ──────────────────────────────────────────────
# BenchmarkCategory
# ──────────────────────────────────────────────

class TestBenchmarkCategory:
    def test_all_categories_exist(self):
        expected = [
            "physics_qa", "differential_equations", "literature_review",
            "research_synthesis", "scientific_verification", "teaching",
            "ocr_extraction", "retrieval", "hallucination_detection", "citation_quality",
        ]
        values = {c.value for c in BenchmarkCategory}
        for e in expected:
            assert e in values, f"{e!r} missing from BenchmarkCategory"

    def test_string_enum(self):
        assert BenchmarkCategory.PHYSICS_QA == "physics_qa"


# ──────────────────────────────────────────────
# _keyword_overlap helper
# ──────────────────────────────────────────────

class TestKeywordOverlap:
    def test_exact_match(self):
        score = _keyword_overlap("mass equals force divided by acceleration", "F = ma force mass")
        assert score > 0.5

    def test_no_match(self):
        score = _keyword_overlap("banana pineapple tropical", "quantum mechanics wavelength")
        assert score == 0.0

    def test_empty_response(self):
        score = _keyword_overlap("", "quantum mechanics")
        assert score == 0.0

    def test_empty_expected(self):
        score = _keyword_overlap("anything here", "")
        assert score == 1.0  # vacuously true


# ──────────────────────────────────────────────
# Datasets
# ──────────────────────────────────────────────

class TestDatasets:
    def test_physics_qa_nonempty(self):
        items = get_physics_qa_dataset()
        assert len(items) >= 10
        assert all(isinstance(i, BenchmarkItem) for i in items)

    def test_physics_qa_fields(self):
        items = get_physics_qa_dataset()
        item = items[0]
        assert hasattr(item, "item_id")
        assert hasattr(item, "question")
        assert hasattr(item, "expected_answer")
        assert hasattr(item, "category")
        assert item.category == "physics_qa"

    def test_differential_equations_nonempty(self):
        items = get_diff_eq_dataset()
        assert len(items) >= 5

    def test_retrieval_nonempty(self):
        items = get_retrieval_dataset()
        assert len(items) >= 5

    def test_hallucination_nonempty(self):
        items = get_hallucination_dataset()
        assert len(items) >= 5

    def test_citation_quality_nonempty(self):
        items = get_citation_dataset()
        assert len(items) >= 5

    def test_teaching_nonempty(self):
        items = get_teaching_dataset()
        assert len(items) >= 5

    def test_research_synthesis_nonempty(self):
        items = get_research_synthesis_dataset()
        assert len(items) >= 5

    def test_scientific_verification_nonempty(self):
        items = get_scientific_verification_dataset()
        assert len(items) >= 5

    def test_literature_review_nonempty(self):
        items = get_literature_dataset()
        assert len(items) >= 5

    def test_ocr_nonempty(self):
        items = get_ocr_dataset()
        assert len(items) >= 3


# ──────────────────────────────────────────────
# BenchmarkItem dataclass
# ──────────────────────────────────────────────

class TestBenchmarkItem:
    def test_fields(self):
        item = BenchmarkItem(
            item_id="test-1",
            question="What is F=ma?",
            expected_answer="Newton's second law: force equals mass times acceleration",
            difficulty="easy",
            category="physics_qa",
        )
        assert item.item_id == "test-1"
        assert item.metadata == {}
        assert item.tags == []


# ──────────────────────────────────────────────
# BenchmarkRunner
# ──────────────────────────────────────────────

class TestBenchmarkRunner:
    def setup_method(self):
        self.runner = BenchmarkRunner()

    def test_get_dataset_physics_qa(self):
        items = self.runner.get_dataset(BenchmarkCategory.PHYSICS_QA)
        assert len(items) > 0

    def test_get_dataset_retrieval(self):
        items = self.runner.get_dataset(BenchmarkCategory.RETRIEVAL)
        assert len(items) > 0

    def test_get_dataset_all_categories(self):
        for cat in BenchmarkCategory:
            items = self.runner.get_dataset(cat)
            assert len(items) > 0, f"Empty dataset for {cat}"

    def test_score_item_returns_benchmark_result(self):
        items = self.runner.get_dataset(BenchmarkCategory.PHYSICS_QA)
        item = items[0]
        result = self.runner.score_item(item, item.expected_answer)
        assert isinstance(result, BenchmarkResult)
        assert result.item_id == item.item_id

    def test_score_item_perfect_response(self):
        items = self.runner.get_dataset(BenchmarkCategory.PHYSICS_QA)
        item = items[0]
        result = self.runner.score_item(item, item.expected_answer)
        assert result.score > 0.5
        assert 0.0 <= result.score <= 1.0

    def test_score_item_empty_response(self):
        items = self.runner.get_dataset(BenchmarkCategory.PHYSICS_QA)
        result = self.runner.score_item(items[0], "")
        assert result.score == 0.0

    def test_score_item_has_passed_flag(self):
        items = self.runner.get_dataset(BenchmarkCategory.PHYSICS_QA)
        result = self.runner.score_item(items[0], items[0].expected_answer)
        assert isinstance(result.passed, bool)

    def test_score_item_scientific_verification_correct(self):
        items = self.runner.get_dataset(BenchmarkCategory.SCIENTIFIC_VERIFICATION)
        item = items[0]
        # Use the expected answer as response (contains the verdict word)
        result = self.runner.score_item(item, item.expected_answer)
        assert result.score >= 0.8

    @pytest.mark.asyncio
    async def test_run_category_returns_report(self):
        async def mock_response_fn(question: str) -> str:
            return "energy mass velocity quantum mechanics"

        report = await self.runner.run_category(
            BenchmarkCategory.PHYSICS_QA,
            model="test-model",
            response_fn=mock_response_fn,
            max_items=3,
        )
        assert isinstance(report, BenchmarkReport)
        assert report.category == BenchmarkCategory.PHYSICS_QA
        assert report.model == "test-model"
        assert 0.0 <= report.avg_score <= 1.0
        assert len(report.results) <= 3

    @pytest.mark.asyncio
    async def test_run_category_self_scoring(self):
        # Without response_fn, uses expected_answer as response
        report = await self.runner.run_category(
            BenchmarkCategory.PHYSICS_QA,
            model="self",
            max_items=2,
        )
        assert report.avg_score > 0.5  # should score well against own answers

    @pytest.mark.asyncio
    async def test_run_all_returns_dict(self):
        async def fn(question: str) -> str:
            return "energy"

        reports = await self.runner.run_all(
            model="test",
            response_fn=fn,
            categories=[BenchmarkCategory.PHYSICS_QA, BenchmarkCategory.RETRIEVAL],
            max_items_per_category=2,
        )
        assert isinstance(reports, dict)
        assert "physics_qa" in reports or BenchmarkCategory.PHYSICS_QA.value in reports

    @pytest.mark.asyncio
    async def test_run_all_covers_requested_categories(self):
        async def fn(question: str) -> str:
            return "energy mass"

        categories = [BenchmarkCategory.PHYSICS_QA, BenchmarkCategory.TEACHING]
        reports = await self.runner.run_all(
            model="test",
            response_fn=fn,
            categories=categories,
            max_items_per_category=2,
        )
        assert len(reports) == 2

    def test_generate_comparison_report(self):
        # Build minimal mock reports
        r1 = BenchmarkReport(run_id="r1", model="m1", category=BenchmarkCategory.PHYSICS_QA,
                             avg_score=0.8, pass_rate=0.6)
        r2 = BenchmarkReport(run_id="r2", model="m2", category=BenchmarkCategory.PHYSICS_QA,
                             avg_score=0.9, pass_rate=0.7)
        reports_by_model = {
            "m1": {BenchmarkCategory.PHYSICS_QA.value: r1},
            "m2": {BenchmarkCategory.PHYSICS_QA.value: r2},
        }
        report = self.runner.generate_comparison_report(reports_by_model)
        assert "models" in report
        assert "m1" in report["models"] or "m2" in report["models"]

    def test_benchmark_report_to_dict(self):
        r = BenchmarkReport(
            run_id="r1", model="test-model",
            category=BenchmarkCategory.PHYSICS_QA,
            avg_score=0.75, pass_rate=0.5,
        )
        d = r.to_dict()
        assert d["model"] == "test-model"
        assert d["category"] == "physics_qa"
        assert d["avg_score"] == 0.75
