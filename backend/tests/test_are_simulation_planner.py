"""Tests for ARE SimulationPlanner (Stage 4) — mocks ollama_chat to avoid LLM calls."""
import json
from unittest.mock import AsyncMock, patch
import pytest

from agents.reproducibility.simulation_planner import SimulationPlanner
from agents.reproducibility.schema import (
    ExtractedEquation,
    PaperAnalysis,
    Parameter,
    ParameterType,
    SimType,
    SimulationPlan,
)


def _analysis(field="classical_mechanics", methodology=""):
    return PaperAnalysis(
        paper_id="p1",
        title="Test",
        physics_field=field,
        methodology_text=methodology,
        keywords=[],
    )


def _eq(latex="F = ma", domain="classical_mechanics"):
    return ExtractedEquation(latex=latex, domain=domain)


def _param(name, value=1.0):
    return Parameter(name=name, value=value, param_type=ParameterType.MODEL_PARAMETER)


def _llm_response(sim_type="ode", backend="rk4_method", confidence=0.85, supported=True):
    return json.dumps({
        "sim_type": sim_type,
        "backend_function": backend,
        "confidence": confidence,
        "is_supported": supported,
        "required_parameters": ["m", "k"],
        "missing_parameters": [],
        "routing_keywords": ["ode", "rk4"],
        "unsupported_reason": "",
    })


@pytest.fixture
def planner():
    return SimulationPlanner()


# ── LLM response parsing ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_plan_returns_simulation_plan(planner):
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value=_llm_response())):
        plan = await planner.plan(_analysis(), [_eq()], [_param("m")])
    assert isinstance(plan, SimulationPlan)

@pytest.mark.asyncio
async def test_plan_sim_type_parsed(planner):
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value=_llm_response(sim_type="monte_carlo"))):
        plan = await planner.plan(_analysis(), [], [])
    assert plan.sim_type == SimType.MONTE_CARLO

@pytest.mark.asyncio
async def test_plan_backend_function(planner):
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value=_llm_response(backend="solve_shm"))):
        plan = await planner.plan(_analysis(), [], [])
    assert plan.backend_function == "solve_shm"

@pytest.mark.asyncio
async def test_plan_confidence(planner):
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value=_llm_response(confidence=0.72))):
        plan = await planner.plan(_analysis(), [], [])
    assert plan.confidence == pytest.approx(0.72)

@pytest.mark.asyncio
async def test_plan_is_supported_true(planner):
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value=_llm_response(supported=True))):
        plan = await planner.plan(_analysis(), [], [])
    assert plan.is_supported is True

@pytest.mark.asyncio
async def test_plan_is_supported_false(planner):
    resp = json.dumps({
        "sim_type": "other",
        "backend_function": None,
        "confidence": 0.1,
        "is_supported": False,
        "required_parameters": [],
        "missing_parameters": [],
        "routing_keywords": [],
        "unsupported_reason": "No matching solver",
    })
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value=resp)):
        plan = await planner.plan(_analysis(), [], [])
    assert plan.is_supported is False


# ── LLM failure resilience ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_plan_survives_llm_exception(planner):
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(side_effect=RuntimeError("LLM down"))):
        plan = await planner.plan(_analysis(), [], [])
    assert isinstance(plan, SimulationPlan)  # fallback, no crash

@pytest.mark.asyncio
async def test_plan_survives_bad_json(planner):
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value="not valid JSON")):
        plan = await planner.plan(_analysis(), [], [])
    assert isinstance(plan, SimulationPlan)

@pytest.mark.asyncio
async def test_plan_survives_partial_json(planner):
    partial = json.dumps({"sim_type": "ode"})  # missing many keys
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value=partial)):
        plan = await planner.plan(_analysis(), [], [])
    assert isinstance(plan, SimulationPlan)

@pytest.mark.asyncio
async def test_plan_unknown_sim_type_falls_back_to_other(planner):
    resp = json.dumps({
        "sim_type": "nonexistent_type",
        "backend_function": None,
        "confidence": 0.5,
        "is_supported": False,
        "required_parameters": [],
        "missing_parameters": [],
        "routing_keywords": [],
        "unsupported_reason": "",
    })
    with patch("agents.reproducibility.simulation_planner.ollama_chat",
               new=AsyncMock(return_value=resp)):
        plan = await planner.plan(_analysis(), [], [])
    assert plan.sim_type == SimType.OTHER
