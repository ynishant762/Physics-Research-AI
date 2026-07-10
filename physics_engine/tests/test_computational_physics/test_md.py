"""Tests for physics_engine.computational_physics.molecular_dynamics"""

import pytest
from pathlib import Path

from physics_engine._types import PhysicsResult
from physics_engine.computational_physics.molecular_dynamics import simulate_md


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def test_returns_result():
    """Fast smoke test — 10 particles, 100 steps."""
    result = simulate_md(n_particles=10, n_steps=100, box_size=4.0, seed=0)
    assert isinstance(result, PhysicsResult)


# ---------------------------------------------------------------------------
# Array presence
# ---------------------------------------------------------------------------

def test_arrays_present():
    """KE, PE, E_total, T_measured must all be present in arrays."""
    result = simulate_md(n_particles=10, n_steps=100, box_size=4.0, seed=1)
    for key in ("KE", "PE", "E_total", "T_measured"):
        assert key in result.arrays, f"Missing array: {key}"
        assert len(result.arrays[key]) > 0


# ---------------------------------------------------------------------------
# Energy conservation (NVE)
# ---------------------------------------------------------------------------

def test_energy_drift_nve():
    """
    NVE energy drift should be < 5% for reasonable dt and n_steps=500.
    """
    result = simulate_md(
        n_particles=10,
        n_steps=500,
        box_size=4.0,
        dt=0.005,
        seed=42,
        thermostat=False,
    )
    assert result.scalars["energy_drift"] < 0.05, (
        f"Energy drift too large: {result.scalars['energy_drift']:.3f}"
    )


# ---------------------------------------------------------------------------
# Thermostat temperature control
# ---------------------------------------------------------------------------

def test_thermostat_controls_temperature():
    """
    With Berendsen thermostat, mean temperature should be close to target.
    """
    target_T = 1.0
    result = simulate_md(
        n_particles=16,
        n_steps=500,
        box_size=5.0,
        temperature=target_T,
        dt=0.005,
        seed=7,
        thermostat=True,
        tau_therm=0.05,
    )
    mean_T = result.scalars["mean_temperature"]
    assert abs(mean_T - target_T) < 0.3, (
        f"Thermostat: mean T={mean_T:.3f} too far from target={target_T}"
    )


# ---------------------------------------------------------------------------
# Plot existence
# ---------------------------------------------------------------------------

def test_plot_exists():
    result = simulate_md(n_particles=8, n_steps=50, box_size=3.0, seed=99)
    assert result.plot_path is not None
    assert Path(result.plot_path).exists(), f"Plot not found: {result.plot_path}"
