"""Tests for ARE ReportGenerator (Stage 10) — pure Python, no DB or LLM."""
import pytest

from agents.reproducibility.report_generator import ReportGenerator
from agents.reproducibility.schema import (
    Comparison,
    Discrepancy,
    ExtractedEquation,
    PaperAnalysis,
    Parameter,
    ReproducibilityReport,
    SimConfig,
    SimResult,
    SimulationPlan,
    SimType,
)


def _analysis(paper_id="p1", title="Test Paper"):
    return PaperAnalysis(paper_id=paper_id, title=title, physics_field="classical_mechanics")


def _plan(sim_type=SimType.ODE, supported=True):
    return SimulationPlan(sim_type=sim_type, is_supported=supported, confidence=0.8)


def _sim_result(success=True, fn="solve_shm"):
    return SimResult(success=success, function_called=fn, numerical_result=42.0)


def _comparison(rel_error=0.02, within=True, quality="good"):
    c = Comparison()
    c.relative_error = rel_error
    c.within_tolerance = within
    c.match_quality = quality
    return c


@pytest.fixture
def gen():
    return ReportGenerator()


# ── Basic generation ──────────────────────────────────────────────────────────

def test_generate_returns_report(gen):
    report = gen.generate(
        "run1", "p1", _analysis(), [], [], _plan(), SimConfig(),
        _sim_result(), [], [], [],
    )
    assert isinstance(report, ReproducibilityReport)

def test_report_run_id(gen):
    report = gen.generate(
        "run-xyz", "p1", _analysis(), [], [], _plan(), SimConfig(),
        _sim_result(), [], [], [],
    )
    assert report.run_id == "run-xyz"

def test_report_paper_id(gen):
    report = gen.generate(
        "run1", "paper-42", _analysis(paper_id="paper-42"), [], [],
        _plan(), SimConfig(), _sim_result(), [], [], [],
    )
    assert report.paper_id == "paper-42"

def test_report_title_from_analysis(gen):
    report = gen.generate(
        "r1", "p1", _analysis(title="My Paper"), [], [], _plan(),
        SimConfig(), _sim_result(), [], [], [],
    )
    assert report.paper_title == "My Paper"


# ── Counts ────────────────────────────────────────────────────────────────────

def test_equations_extracted_count(gen):
    eqs = [ExtractedEquation(latex=f"E_{i}") for i in range(5)]
    report = gen.generate(
        "r1", "p1", _analysis(), eqs, [], _plan(), SimConfig(),
        _sim_result(), [], [], [],
    )
    assert report.equations_extracted == 5

def test_parameters_extracted_count(gen):
    params = [Parameter(name=f"p{i}") for i in range(3)]
    report = gen.generate(
        "r1", "p1", _analysis(), [], params, _plan(), SimConfig(),
        _sim_result(), [], [], [],
    )
    assert report.parameters_extracted == 3

def test_parameters_missing_count(gen):
    params = [
        Parameter(name="p1", is_missing=False),
        Parameter(name="p2", is_missing=True),
        Parameter(name="p3", is_missing=True),
    ]
    report = gen.generate(
        "r1", "p1", _analysis(), [], params, _plan(), SimConfig(),
        _sim_result(), [], [], [],
    )
    assert report.parameters_missing == 2


# ── Simulation success ────────────────────────────────────────────────────────

def test_simulation_success_reflected(gen):
    report = gen.generate(
        "r1", "p1", _analysis(), [], [], _plan(), SimConfig(),
        _sim_result(success=True), [], [], [],
    )
    assert report.simulation_success is True

def test_simulation_failure_reflected(gen):
    report = gen.generate(
        "r1", "p1", _analysis(), [], [], _plan(), SimConfig(),
        _sim_result(success=False, fn=""), [], [], [],
    )
    assert report.simulation_success is False


# ── Score and status ──────────────────────────────────────────────────────────

def test_score_is_float(gen):
    report = gen.generate(
        "r1", "p1", _analysis(), [], [], _plan(), SimConfig(),
        _sim_result(), [], [], [],
    )
    assert isinstance(report.score, float)

def test_score_in_range(gen):
    report = gen.generate(
        "r1", "p1", _analysis(), [], [], _plan(), SimConfig(),
        _sim_result(), [], [], [],
    )
    assert 0.0 <= report.score <= 100.0

def test_overall_status_is_string(gen):
    report = gen.generate(
        "r1", "p1", _analysis(), [], [], _plan(), SimConfig(),
        _sim_result(), [], [], [],
    )
    assert isinstance(report.overall_status, str)
    assert len(report.overall_status) > 0

def test_discrepancies_forwarded(gen):
    disc = [Discrepancy(description="mismatch", severity="major")]
    report = gen.generate(
        "r1", "p1", _analysis(), [], [], _plan(), SimConfig(),
        _sim_result(), [], [], disc,
    )
    assert len(report.discrepancies) == 1
    assert report.discrepancies[0].severity == "major"
