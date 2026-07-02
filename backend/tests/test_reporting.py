"""Tests for Phase 27 — Analytics & Reporting."""

import json
import pytest

from reporting.types import ExportFormat, ReportConfig, ReportPeriod, ReportSection, ReportType
from reporting.generator import ReportGenerator, get_report_generator, _report_history


# ──────────────────────────────────────────────
# Enum tests
# ──────────────────────────────────────────────

class TestReportingEnums:
    def test_report_types(self):
        expected = [
            "agent_performance", "model_performance", "benchmark_results",
            "retrieval_metrics", "knowledge_growth", "system_utilization",
            "failure_analysis", "user_feedback", "learning_progress",
        ]
        values = {t.value for t in ReportType}
        for e in expected:
            assert e in values

    def test_export_formats(self):
        values = {f.value for f in ExportFormat}
        assert "csv" in values
        assert "json" in values
        assert "markdown" in values

    def test_periods(self):
        values = {p.value for p in ReportPeriod}
        for p in ["daily", "weekly", "monthly", "custom"]:
            assert p in values


# ──────────────────────────────────────────────
# ReportSection
# ──────────────────────────────────────────────

class TestReportSection:
    def test_to_dict(self):
        section = ReportSection(
            title="Agent Performance",
            data=[{"agent": "SearchAgent", "requests": 10}],
            summary={"total": 1},
        )
        d = section.to_dict()
        assert d["title"] == "Agent Performance"
        assert len(d["data"]) == 1

    def test_empty_summary(self):
        s = ReportSection(title="T", data=[])
        d = s.to_dict()
        assert "title" in d


# ──────────────────────────────────────────────
# ReportConfig
# ──────────────────────────────────────────────

class TestReportConfig:
    def test_creation(self):
        cfg = ReportConfig(
            report_type=ReportType.AGENT_PERFORMANCE,
            period=ReportPeriod.WEEKLY,
            format=ExportFormat.JSON,
        )
        assert cfg.report_type == ReportType.AGENT_PERFORMANCE
        assert cfg.period == ReportPeriod.WEEKLY

    def test_custom_period_with_dates(self):
        cfg = ReportConfig(
            report_type=ReportType.SYSTEM_UTILIZATION,
            period=ReportPeriod.CUSTOM,
            date_from="2024-01-01",
            date_to="2024-01-31",
            format=ExportFormat.CSV,
        )
        assert cfg.date_from == "2024-01-01"


# ──────────────────────────────────────────────
# ReportGenerator
# ──────────────────────────────────────────────

class TestReportGenerator:
    def setup_method(self):
        self.gen = ReportGenerator()

    def _config(self, rt=ReportType.AGENT_PERFORMANCE, period=ReportPeriod.WEEKLY):
        return ReportConfig(report_type=rt, period=period, format=ExportFormat.JSON)

    @pytest.mark.asyncio
    async def test_generate_agent_performance(self):
        cfg = self._config(ReportType.AGENT_PERFORMANCE)
        report = await self.gen.generate(cfg)
        assert report["report_type"] == "agent_performance"
        assert "sections" in report
        assert report["section_count"] > 0

    @pytest.mark.asyncio
    async def test_generate_model_performance(self):
        report = await self.gen.generate(self._config(ReportType.MODEL_PERFORMANCE))
        assert report["report_type"] == "model_performance"

    @pytest.mark.asyncio
    async def test_generate_benchmark_results(self):
        report = await self.gen.generate(self._config(ReportType.BENCHMARK_RESULTS))
        assert report["report_type"] == "benchmark_results"

    @pytest.mark.asyncio
    async def test_generate_retrieval_metrics(self):
        report = await self.gen.generate(self._config(ReportType.RETRIEVAL_METRICS))
        assert report["report_type"] == "retrieval_metrics"

    @pytest.mark.asyncio
    async def test_generate_knowledge_growth(self):
        report = await self.gen.generate(self._config(ReportType.KNOWLEDGE_GROWTH))
        assert report["report_type"] == "knowledge_growth"

    @pytest.mark.asyncio
    async def test_generate_system_utilization(self):
        report = await self.gen.generate(self._config(ReportType.SYSTEM_UTILIZATION))
        assert report["report_type"] == "system_utilization"

    @pytest.mark.asyncio
    async def test_generate_failure_analysis(self):
        report = await self.gen.generate(self._config(ReportType.FAILURE_ANALYSIS))
        assert report["report_type"] == "failure_analysis"

    @pytest.mark.asyncio
    async def test_generate_user_feedback(self):
        report = await self.gen.generate(self._config(ReportType.USER_FEEDBACK))
        assert report["report_type"] == "user_feedback"

    @pytest.mark.asyncio
    async def test_generate_learning_progress(self):
        report = await self.gen.generate(self._config(ReportType.LEARNING_PROGRESS))
        assert report["report_type"] == "learning_progress"

    @pytest.mark.asyncio
    async def test_generate_adds_to_history(self):
        initial_count = len(_report_history)
        await self.gen.generate(self._config())
        assert len(_report_history) == initial_count + 1

    @pytest.mark.asyncio
    async def test_generate_history_capped_at_50(self):
        for _ in range(55):
            await self.gen.generate(self._config())
        assert len(_report_history) <= 50

    @pytest.mark.asyncio
    async def test_generate_has_date_range(self):
        report = await self.gen.generate(self._config())
        assert "date_from" in report
        assert "date_to" in report

    @pytest.mark.asyncio
    async def test_generate_custom_period(self):
        cfg = ReportConfig(
            report_type=ReportType.AGENT_PERFORMANCE,
            period=ReportPeriod.CUSTOM,
            date_from="2024-01-01T00:00:00+00:00",
            date_to="2024-01-31T00:00:00+00:00",
            format=ExportFormat.JSON,
        )
        report = await self.gen.generate(cfg)
        assert report["date_from"].startswith("2024-01-01")

    @pytest.mark.asyncio
    async def test_export_json(self):
        report = await self.gen.generate(self._config())
        exported = self.gen.export_json(report)
        assert isinstance(exported, bytes)
        parsed = json.loads(exported.decode())
        assert "sections" in parsed

    @pytest.mark.asyncio
    async def test_export_csv(self):
        report = await self.gen.generate(self._config())
        exported = self.gen.export_csv(report)
        assert isinstance(exported, bytes)
        text = exported.decode()
        assert "agent_performance" in text or "report_type" in text

    @pytest.mark.asyncio
    async def test_export_markdown(self):
        report = await self.gen.generate(self._config())
        exported = self.gen.export_markdown(report)
        assert isinstance(exported, bytes)
        text = exported.decode()
        assert "##" in text or "#" in text

    @pytest.mark.asyncio
    async def test_agent_performance_has_rows(self):
        report = await self.gen.generate(self._config(ReportType.AGENT_PERFORMANCE))
        sections = report["sections"]
        assert len(sections) > 0
        data = sections[0]["data"]
        assert len(data) > 0
        assert "agent" in data[0]

    def test_singleton(self):
        g1 = get_report_generator()
        g2 = get_report_generator()
        assert g1 is g2
