"""Tests for SimulationRunner parameter validation and async execution."""

import asyncio
import pytest
from unittest.mock import patch

from simulation.runner import SimulationRunner, SimulationValidationError, get_runner
from simulation.registry import get_registry, SimulationParam, SimulationSpec


# ── validate_params ────────────────────────────────────────────────────────────

class TestValidateParams:

    def setup_method(self):
        self.runner = SimulationRunner()

    def _spec_with(self, params):
        return SimulationSpec(
            name="test", display_name="Test", category="classical",
            description="", parameters=params, fn=lambda: None,
        )

    def test_coerce_string_float(self):
        spec = self._spec_with([SimulationParam("v0", "float", 30.0, min=0, max=500)])
        result = self.runner.validate_params(spec, {"v0": "25.5"})
        assert result["v0"] == pytest.approx(25.5)
        assert isinstance(result["v0"], float)

    def test_coerce_string_int(self):
        spec = self._spec_with([SimulationParam("n", "int", 4, min=1, max=10)])
        result = self.runner.validate_params(spec, {"n": "7"})
        assert result["n"] == 7
        assert isinstance(result["n"], int)

    def test_coerce_bool_string_true(self):
        spec = self._spec_with([SimulationParam("rel", "bool", False)])
        assert self.runner.validate_params(spec, {"rel": "true"})["rel"] is True
        assert self.runner.validate_params(spec, {"rel": "1"})["rel"] is True
        assert self.runner.validate_params(spec, {"rel": "yes"})["rel"] is True

    def test_coerce_bool_string_false(self):
        spec = self._spec_with([SimulationParam("rel", "bool", True)])
        assert self.runner.validate_params(spec, {"rel": "false"})["rel"] is False
        assert self.runner.validate_params(spec, {"rel": "0"})["rel"] is False

    def test_missing_key_uses_default(self):
        spec = self._spec_with([SimulationParam("v0", "float", 42.0)])
        result = self.runner.validate_params(spec, {})
        assert result["v0"] == pytest.approx(42.0)

    def test_unknown_keys_dropped(self):
        spec = self._spec_with([SimulationParam("v0", "float", 30.0)])
        result = self.runner.validate_params(spec, {"v0": 10.0, "unknown_key": 999})
        assert "unknown_key" not in result

    def test_below_min_raises(self):
        spec = self._spec_with([SimulationParam("v0", "float", 30.0, min=1.0, max=500.0)])
        with pytest.raises(SimulationValidationError, match="below minimum"):
            self.runner.validate_params(spec, {"v0": 0.0})

    def test_above_max_raises(self):
        spec = self._spec_with([SimulationParam("v0", "float", 30.0, min=1.0, max=500.0)])
        with pytest.raises(SimulationValidationError, match="exceeds maximum"):
            self.runner.validate_params(spec, {"v0": 1000.0})

    def test_multiple_errors_in_one_message(self):
        spec = self._spec_with([
            SimulationParam("a", "float", 1.0, min=0.0, max=10.0),
            SimulationParam("b", "float", 1.0, min=0.0, max=10.0),
        ])
        with pytest.raises(SimulationValidationError) as exc_info:
            self.runner.validate_params(spec, {"a": -1.0, "b": 100.0})
        msg = str(exc_info.value)
        assert "a" in msg and "b" in msg

    def test_bool_param_no_range_check(self):
        spec = self._spec_with([SimulationParam("flag", "bool", False)])
        result = self.runner.validate_params(spec, {"flag": True})
        assert result["flag"] is True


# ── catalog and get_spec ───────────────────────────────────────────────────────

class TestCatalog:

    def setup_method(self):
        self.runner = SimulationRunner()

    def test_catalog_returns_all(self):
        cat = self.runner.catalog()
        assert len(cat) == 12

    def test_catalog_filter_by_category(self):
        classical = self.runner.catalog(category="classical")
        assert len(classical) == 3
        assert all(s["category"] == "classical" for s in classical)

    def test_catalog_all_categories(self):
        for cat in ("classical", "quantum", "waves", "thermodynamics"):
            items = self.runner.catalog(category=cat)
            assert len(items) == 3, f"Expected 3 simulations in {cat}"

    def test_get_spec_returns_correct(self):
        spec = self.runner.get_spec("projectile_motion")
        assert spec is not None
        assert spec["name"] == "projectile_motion"
        assert spec["category"] == "classical"

    def test_get_spec_unknown_returns_none(self):
        assert self.runner.get_spec("does_not_exist") is None

    def test_spec_has_parameters(self):
        spec = self.runner.get_spec("projectile_motion")
        assert len(spec["parameters"]) > 0
        for p in spec["parameters"]:
            assert "name" in p and "type" in p and "default" in p


# ── async run ─────────────────────────────────────────────────────────────────

class TestRunAsync:

    async def test_run_projectile_motion(self):
        runner = SimulationRunner()
        result = await runner.run("projectile_motion", {"v0": 20.0, "angle_deg": 30.0})
        assert "series" in result
        assert "scalars" in result
        assert "meta" in result
        assert result["meta"]["simulation"] == "projectile_motion"

    async def test_run_unknown_simulation_raises(self):
        runner = SimulationRunner()
        with pytest.raises(SimulationValidationError):
            await runner.run("nonexistent_sim", {})

    async def test_run_with_defaults(self):
        runner = SimulationRunner()
        result = await runner.run("standing_waves", {})
        assert result["scalars"]["fundamental_freq_Hz"] > 0

    async def test_run_timeout(self):
        runner = SimulationRunner()
        # Very short timeout — double pendulum with long t_max should be fine
        # but let's just verify the timeout parameter is accepted
        result = await runner.run("standing_waves", {}, timeout=5.0)
        assert "series" in result

    async def test_meta_contains_params_used(self):
        runner = SimulationRunner()
        result = await runner.run("projectile_motion", {"v0": 50.0})
        assert result["meta"]["params_used"]["v0"] == pytest.approx(50.0)


# ── singleton ─────────────────────────────────────────────────────────────────

def test_get_runner_singleton():
    r1 = get_runner()
    r2 = get_runner()
    assert r1 is r2
