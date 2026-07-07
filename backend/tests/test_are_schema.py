"""Tests for ARE schema dataclasses and enums."""
import pytest
from agents.reproducibility.schema import (
    AREStage,
    Comparison,
    Discrepancy,
    ExtractedEquation,
    PaperAnalysis,
    Parameter,
    ParameterType,
    PublishedResult,
    ReproducibilityReport,
    SimConfig,
    SimResult,
    SimType,
    SimulationPlan,
    _new_id,
)


# ── _new_id ───────────────────────────────────────────────────────────────────

def test_new_id_is_string():
    assert isinstance(_new_id(), str)

def test_new_id_length():
    assert len(_new_id()) == 12

def test_new_id_unique():
    ids = {_new_id() for _ in range(100)}
    assert len(ids) == 100


# ── SimType ───────────────────────────────────────────────────────────────────

def test_sim_type_values_are_strings():
    for member in SimType:
        assert isinstance(member.value, str)

def test_sim_type_other_exists():
    assert SimType.OTHER.value == "other"

def test_sim_type_ode():
    assert SimType.ODE.value == "ode"

def test_sim_type_monte_carlo():
    assert SimType.MONTE_CARLO.value == "monte_carlo"


# ── ParameterType ─────────────────────────────────────────────────────────────

def test_parameter_type_values_are_strings():
    for member in ParameterType:
        assert isinstance(member.value, str)

def test_parameter_type_physical_constant():
    assert ParameterType.PHYSICAL_CONSTANT.value == "physical_constant"

def test_parameter_type_initial_condition():
    assert ParameterType.INITIAL_CONDITION.value == "initial_condition"


# ── AREStage ──────────────────────────────────────────────────────────────────

def test_are_stage_pending():
    assert AREStage.PENDING.value == "pending"

def test_are_stage_completed():
    assert AREStage.COMPLETED.value == "completed"

def test_are_stage_failed():
    assert AREStage.FAILED.value == "failed"

def test_are_stage_count():
    # 13 stages total including pending, completed, failed
    assert len(AREStage) == 13


# ── PaperAnalysis ─────────────────────────────────────────────────────────────

def test_paper_analysis_defaults():
    pa = PaperAnalysis(paper_id="abc", title="Test")
    assert pa.authors == []
    assert pa.year is None
    assert pa.journal == ""
    assert pa.physics_field == ""
    assert pa.keywords == []
    assert pa.full_text == ""
    assert pa.page_count == 0
    assert pa.missing_sections == []

def test_paper_analysis_lists_are_independent():
    pa1 = PaperAnalysis(paper_id="a", title="A")
    pa2 = PaperAnalysis(paper_id="b", title="B")
    pa1.authors.append("Alice")
    assert pa2.authors == []


# ── ExtractedEquation ─────────────────────────────────────────────────────────

def test_extracted_equation_defaults():
    eq = ExtractedEquation()
    assert eq.latex == ""
    assert eq.equation_type == "other"
    assert eq.variables == {}
    assert eq.units == {}
    assert eq.dependencies == []
    assert len(eq.equation_id) == 12

def test_extracted_equation_custom_fields():
    eq = ExtractedEquation(latex=r"E = mc^2", equation_type="algebraic")
    assert eq.latex == r"E = mc^2"
    assert eq.equation_type == "algebraic"


# ── Parameter ─────────────────────────────────────────────────────────────────

def test_parameter_defaults():
    p = Parameter()
    assert p.value is None
    assert p.confidence == 0.0
    assert p.is_missing is False
    assert p.param_type == ParameterType.OTHER
    assert p.ambiguous is False

def test_parameter_missing_flag():
    p = Parameter(is_missing=True, missing_reason="Not in paper")
    assert p.is_missing
    assert p.missing_reason == "Not in paper"


# ── SimulationPlan ────────────────────────────────────────────────────────────

def test_simulation_plan_defaults():
    plan = SimulationPlan()
    assert plan.sim_type == SimType.OTHER
    assert plan.backend_function is None
    assert plan.confidence == 0.0
    assert plan.is_supported is False
    assert plan.required_parameters == []
    assert plan.missing_parameters == []

def test_simulation_plan_with_backend():
    plan = SimulationPlan(
        sim_type=SimType.ODE,
        backend_function="rk4_method",
        confidence=0.85,
        is_supported=True,
    )
    assert plan.backend_function == "rk4_method"
    assert plan.is_supported


# ── SimConfig ─────────────────────────────────────────────────────────────────

def test_sim_config_defaults():
    cfg = SimConfig()
    assert cfg.solver == ""
    assert cfg.precision == "float64"
    assert cfg.parameters == {}
    assert cfg.provenance_notes == []

def test_sim_config_with_params():
    cfg = SimConfig(solver="RK45", parameters={"g": {"value": 9.81, "units": "m/s^2"}})
    assert cfg.solver == "RK45"
    assert cfg.parameters["g"]["value"] == 9.81


# ── SimResult ─────────────────────────────────────────────────────────────────

def test_sim_result_defaults():
    sr = SimResult()
    assert sr.success is False
    assert sr.numerical_result is None
    assert sr.execution_time_s == 0.0
    assert sr.warnings == []
    assert sr.error is None

def test_sim_result_success():
    sr = SimResult(success=True, numerical_result=42.0, function_called="solve_shm")
    assert sr.success
    assert sr.numerical_result == 42.0


# ── PublishedResult ───────────────────────────────────────────────────────────

def test_published_result_defaults():
    pr = PublishedResult()
    assert pr.values == []
    assert pr.units == ""
    assert pr.extraction_confidence == 0.0
    assert len(pr.result_id) == 12


# ── Comparison ────────────────────────────────────────────────────────────────

def test_comparison_defaults():
    cmp = Comparison()
    assert cmp.absolute_error is None
    assert cmp.relative_error is None
    assert cmp.within_tolerance is False
    assert cmp.tolerance_used == 0.05
    assert cmp.match_quality == "no_match"


# ── Discrepancy ───────────────────────────────────────────────────────────────

def test_discrepancy_defaults():
    d = Discrepancy()
    assert d.cause_type == "other"
    assert d.severity == "minor"
    assert d.suggested_action == ""
    assert len(d.discrepancy_id) == 12


# ── ReproducibilityReport ─────────────────────────────────────────────────────

def test_reproducibility_report_defaults():
    r = ReproducibilityReport()
    assert r.overall_status == "Insufficient Data"
    assert r.score == 0.0
    assert r.confidence == 0.0
    assert r.simulation_success is False
    assert r.discrepancies == []
    assert r.missing_information == []
    assert r.recommendations == []

def test_report_lists_independent():
    r1 = ReproducibilityReport()
    r2 = ReproducibilityReport()
    r1.recommendations.append("Do something")
    assert r2.recommendations == []

def test_report_created_at_is_set():
    r = ReproducibilityReport()
    assert r.created_at  # non-empty ISO timestamp
    assert "T" in r.created_at  # ISO format
