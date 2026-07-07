"""Tests for ARE ConfigGenerator (Stage 5) — pure Python, no DB or LLM."""
import pytest

from agents.reproducibility.config_generator import ConfigGenerator
from agents.reproducibility.schema import (
    Parameter,
    ParameterType,
    SimConfig,
    SimulationPlan,
    SimType,
)


def _plan(backend=None, sim_type=SimType.ODE):
    return SimulationPlan(sim_type=sim_type, backend_function=backend, is_supported=True)


def _param(symbol, value, units="", ptype=ParameterType.MODEL_PARAMETER, name=None):
    return Parameter(
        symbol=symbol,
        name=name or symbol,
        value=value,
        units=units,
        param_type=ptype,
        confidence=0.9,
    )


@pytest.fixture
def gen():
    return ConfigGenerator()


# ── Basic generation ──────────────────────────────────────────────────────────

def test_generate_returns_sim_config(gen):
    cfg = gen.generate(_plan(), [])
    assert isinstance(cfg, SimConfig)

def test_generate_solver_from_backend(gen):
    cfg = gen.generate(_plan(backend="rk4_method"), [])
    assert cfg.solver == "RK45"

def test_generate_unknown_backend_generic_solver(gen):
    cfg = gen.generate(_plan(backend="unknown_fn"), [])
    assert cfg.solver == "Generic Solver"

def test_generate_no_backend_generic_solver(gen):
    cfg = gen.generate(_plan(), [])
    assert cfg.solver == "Generic Solver"

def test_precision_always_float64(gen):
    cfg = gen.generate(_plan(), [])
    assert cfg.precision == "float64"


# ── Parameter collection ──────────────────────────────────────────────────────

def test_parameters_appear_in_main_params(gen):
    params = [_param("m", 1.0, "kg"), _param("k", 10.0, "N/m")]
    cfg = gen.generate(_plan(), params)
    assert "m" in cfg.parameters
    assert cfg.parameters["m"]["value"] == 1.0

def test_missing_params_excluded(gen):
    p = Parameter(symbol="x", value=5.0, is_missing=True)
    cfg = gen.generate(_plan(), [p])
    assert "x" not in cfg.parameters

def test_initial_condition_goes_to_ic(gen):
    p = _param("x0", 0.0, "m", ptype=ParameterType.INITIAL_CONDITION)
    cfg = gen.generate(_plan(), [p])
    assert "x0" in cfg.initial_conditions
    assert "x0" not in cfg.parameters

def test_boundary_condition_goes_to_bc(gen):
    p = _param("u_wall", 300.0, "K", ptype=ParameterType.BOUNDARY_CONDITION)
    cfg = gen.generate(_plan(), [p])
    assert "u_wall" in cfg.boundary_conditions


# ── Time config defaults ──────────────────────────────────────────────────────

def test_time_config_has_keys(gen):
    cfg = gen.generate(_plan(), [])
    assert "t_start" in cfg.time_config
    assert "t_end" in cfg.time_config
    assert "dt" in cfg.time_config

def test_time_config_uses_paper_dt(gen):
    p = _param("dt", 0.001, "s")
    cfg = gen.generate(_plan(), [p])
    assert cfg.time_config["dt"]["value"] == 0.001

def test_time_config_uses_paper_t_end(gen):
    p = _param("t_final", 50.0, "s")
    cfg = gen.generate(_plan(), [p])
    assert cfg.time_config["t_end"]["value"] == 50.0


# ── Grid config defaults ──────────────────────────────────────────────────────

def test_grid_config_has_n(gen):
    cfg = gen.generate(_plan(), [])
    assert "N" in cfg.grid_config

def test_grid_config_uses_paper_n(gen):
    p = _param("N", 512, "")
    cfg = gen.generate(_plan(), [p])
    assert cfg.grid_config["N"]["value"] == 512


# ── Provenance notes ──────────────────────────────────────────────────────────

def test_missing_default_noted(gen):
    cfg = gen.generate(_plan(), [])
    # All time/grid defaults trigger notes
    assert len(cfg.provenance_notes) > 0

def test_no_extra_notes_when_params_provided(gen):
    params = [
        _param("dt", 0.01, "s"),
        _param("t_final", 10.0, "s"),
        _param("t0", 0.0, "s"),
        _param("N", 100, ""),
    ]
    cfg = gen.generate(_plan(), params)
    # Should have fewer provenance notes since all common params are present
    assert len(cfg.provenance_notes) < 4


# ── Query string ──────────────────────────────────────────────────────────────

def test_query_string_without_backend(gen):
    cfg = gen.generate(_plan(sim_type=SimType.ODE), [])
    assert "ode" in cfg.query_string

def test_query_string_with_params(gen):
    params = [_param("m", 2.0, "kg")]
    cfg = gen.generate(_plan(backend="solve_shm", sim_type=SimType.ODE), params)
    assert "m=2.0" in cfg.query_string


# ── to_yaml ───────────────────────────────────────────────────────────────────

def test_to_yaml_returns_string(gen):
    cfg = gen.generate(_plan(), [])
    yaml_str = gen.to_yaml(cfg)
    assert isinstance(yaml_str, str)
    assert "solver" in yaml_str

def test_to_yaml_never_raises(gen):
    cfg = SimConfig()  # edge case: empty config
    yaml_str = gen.to_yaml(cfg)
    assert isinstance(yaml_str, str)
