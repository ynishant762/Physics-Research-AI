"""Reporting types (Phase 27)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ReportType(str, Enum):
    AGENT_PERFORMANCE = "agent_performance"
    MODEL_PERFORMANCE = "model_performance"
    BENCHMARK_RESULTS = "benchmark_results"
    RETRIEVAL_METRICS = "retrieval_metrics"
    KNOWLEDGE_GROWTH = "knowledge_growth"
    SYSTEM_UTILIZATION = "system_utilization"
    FAILURE_ANALYSIS = "failure_analysis"
    USER_FEEDBACK = "user_feedback"
    LEARNING_PROGRESS = "learning_progress"


class ExportFormat(str, Enum):
    CSV = "csv"
    JSON = "json"
    MARKDOWN = "markdown"


class ReportPeriod(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    CUSTOM = "custom"


@dataclass
class ReportConfig:
    report_type: ReportType
    period: ReportPeriod = ReportPeriod.WEEKLY
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    format: ExportFormat = ExportFormat.JSON
    include_charts: bool = False
    filters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReportSection:
    title: str
    data: List[Dict[str, Any]]
    summary: Dict[str, Any] = field(default_factory=dict)
    trend: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "row_count": len(self.data),
            "data": self.data,
            "summary": self.summary,
            "trend": self.trend,
        }
