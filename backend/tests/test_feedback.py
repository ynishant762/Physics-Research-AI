"""Tests for Phase 25 — Continuous Human Feedback (mocked DB)."""

import pytest
from unittest.mock import patch

from tests.mock_db import InMemorySessionFactory
from feedback.collector import FeedbackCollector, FeedbackDimension, FeedbackSubmission, get_feedback_collector
from feedback.analyzer import FeedbackAnalyzer, OptimizationRecommendation


# ──────────────────────────────────────────────
# FeedbackDimension
# ──────────────────────────────────────────────

class TestFeedbackDimension:
    def test_all_dimensions(self):
        for name in ["CORRECTNESS", "COMPLETENESS", "CLARITY", "CITATION_QUALITY",
                     "TEACHING_QUALITY"]:
            assert hasattr(FeedbackDimension, name)

    def test_string_values(self):
        assert FeedbackDimension.CORRECTNESS == "correctness"


# ──────────────────────────────────────────────
# FeedbackSubmission
# ──────────────────────────────────────────────

class TestFeedbackSubmission:
    def test_creation(self):
        fb = FeedbackSubmission(
            request_id="req-1",
            response_id="res-1",
            agent_name="ResearchDirector",
            task_type="research",
            correctness=4,
            completeness=3,
            clarity=5,
            citation_quality=4,
            teaching_quality=3,
            hallucination_flag=False,
            comment="Good answer",
        )
        assert fb.correctness == 4
        assert fb.hallucination_flag is False

    def test_defaults(self):
        fb = FeedbackSubmission(request_id="r", response_id="res")
        assert fb.hallucination_flag is False
        assert fb.comment == ""


# ──────────────────────────────────────────────
# FeedbackCollector (mocked DB)
# ──────────────────────────────────────────────

@pytest.fixture
def collector_with_db():
    db = InMemorySessionFactory()
    with patch("feedback.collector.AsyncSessionLocal", db):
        collector = FeedbackCollector()
        yield collector, db


def _fb(**kwargs):
    defaults = dict(
        request_id="req-default",
        response_id="res-default",
        agent_name="SearchAgent",
        task_type="search",
        correctness=4,
        completeness=4,
        clarity=4,
        citation_quality=4,
        teaching_quality=4,
        hallucination_flag=False,
    )
    defaults.update(kwargs)
    return FeedbackSubmission(**defaults)


class TestFeedbackCollector:
    @pytest.mark.asyncio
    async def test_submit_returns_id(self, collector_with_db):
        collector, _ = collector_with_db
        fid = await collector.submit(_fb())
        assert isinstance(fid, str)
        assert len(fid) == 36  # UUID

    @pytest.mark.asyncio
    async def test_get(self, collector_with_db):
        collector, _ = collector_with_db
        fid = await collector.submit(_fb(comment="great"))
        fb = await collector.get(fid)
        assert fb is not None
        assert fb["comment"] == "great"

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, collector_with_db):
        collector, _ = collector_with_db
        import uuid
        result = await collector.get(str(uuid.uuid4()))
        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_request(self, collector_with_db):
        collector, _ = collector_with_db
        await collector.submit(_fb(request_id="req-uniq"))
        results = await collector.get_by_request("req-uniq")
        assert len(results) >= 1
        assert all(r["request_id"] == "req-uniq" for r in results)

    @pytest.mark.asyncio
    async def test_get_by_agent(self, collector_with_db):
        collector, _ = collector_with_db
        await collector.submit(_fb(agent_name="ReviewerAgent"))
        results = await collector.get_by_agent("ReviewerAgent")
        assert all(r["agent_name"] == "ReviewerAgent" for r in results)

    @pytest.mark.asyncio
    async def test_aggregate_avg_correctness(self, collector_with_db):
        collector, _ = collector_with_db
        await collector.submit(_fb(correctness=2))
        await collector.submit(_fb(correctness=4))
        agg = await collector.aggregate()
        assert "avg_correctness" in agg
        assert agg["avg_correctness"] == 3.0

    @pytest.mark.asyncio
    async def test_aggregate_hallucination_rate(self, collector_with_db):
        collector, _ = collector_with_db
        await collector.submit(_fb(hallucination_flag=True))
        await collector.submit(_fb(hallucination_flag=False))
        agg = await collector.aggregate()
        assert "hallucination_rate" in agg
        assert agg["hallucination_rate"] == 0.5

    @pytest.mark.asyncio
    async def test_aggregate_empty(self, collector_with_db):
        collector, _ = collector_with_db
        agg = await collector.aggregate()
        assert agg["total_feedback"] == 0
        assert agg["avg_correctness"] is None

    @pytest.mark.asyncio
    async def test_aggregate_filter_agent(self, collector_with_db):
        collector, _ = collector_with_db
        await collector.submit(_fb(agent_name="AgentX", correctness=5))
        await collector.submit(_fb(agent_name="AgentY", correctness=1))
        agg = await collector.aggregate(agent_name="AgentX")
        assert agg["avg_correctness"] == 5.0

    def test_singleton(self):
        c1 = get_feedback_collector()
        c2 = get_feedback_collector()
        assert c1 is c2


# ──────────────────────────────────────────────
# FeedbackAnalyzer (pure logic, no DB)
# ──────────────────────────────────────────────

class TestFeedbackAnalyzer:
    def setup_method(self):
        self.analyzer = FeedbackAnalyzer()

    def _agg(self, **kwargs):
        defaults = {
            "avg_correctness": 4.5,
            "avg_completeness": 4.5,
            "avg_clarity": 4.5,
            "avg_citation_quality": 4.5,
            "avg_teaching_quality": 4.5,
            "hallucination_rate": 0.0,
            "total_feedback": 10,
        }
        defaults.update(kwargs)
        return defaults

    def test_analyze_no_issues(self):
        recs = self.analyzer.analyze(self._agg())
        assert isinstance(recs, list)

    def test_analyze_high_hallucination(self):
        recs = self.analyzer.analyze(self._agg(hallucination_rate=0.5))
        priorities = [r.priority for r in recs]
        assert "high" in priorities

    def test_analyze_low_correctness(self):
        recs = self.analyzer.analyze(self._agg(avg_correctness=2.0))
        issues = [r.issue.lower() for r in recs]
        assert any("correct" in i for i in issues)

    def test_analyze_low_citation_quality(self):
        recs = self.analyzer.analyze(self._agg(avg_citation_quality=2.0))
        issues = [r.issue.lower() for r in recs]
        assert any("citation" in i or "retrieval" in i for i in issues)

    def test_analyze_low_clarity(self):
        recs = self.analyzer.analyze(self._agg(avg_clarity=2.0))
        issues = [r.issue.lower() for r in recs]
        assert any("clarity" in i or "teaching" in i for i in issues)

    def test_analyze_low_completeness(self):
        recs = self.analyzer.analyze(self._agg(avg_completeness=2.0))
        issues = [r.issue.lower() for r in recs]
        assert any("complet" in i or "prompt" in i for i in issues)

    def test_analyze_low_teaching_quality(self):
        recs = self.analyzer.analyze(self._agg(avg_teaching_quality=2.0))
        issues = [r.issue.lower() for r in recs]
        assert any("teaching" in i or "routing" in i for i in issues)

    def test_recommendation_has_required_fields(self):
        recs = self.analyzer.analyze(self._agg(hallucination_rate=0.9))
        for r in recs:
            assert hasattr(r, "target")
            assert hasattr(r, "issue")
            assert hasattr(r, "recommendation")
            assert hasattr(r, "priority")
            assert hasattr(r, "evidence")

    def test_generate_report(self):
        agg = self._agg()
        recs = self.analyzer.analyze(agg)
        report = self.analyzer.generate_report(agg, recs)
        assert "recommendations" in report
        assert "summary" in report

    def test_generate_report_with_problems(self):
        agg = self._agg(
            hallucination_rate=0.5,
            avg_correctness=2.0,
            avg_citation_quality=2.0,
        )
        recs = self.analyzer.analyze(agg)
        report = self.analyzer.generate_report(agg, recs)
        assert len(report["recommendations"]) > 0
