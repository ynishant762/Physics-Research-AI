"""Tests for physics_engine.advanced.gravity"""

import os
import pytest
from physics_engine.advanced.gravity import simulate_gravitational_orbits
from physics_engine._types import PhysicsResult


def test_earth_sun_energy_conservation():
    """1-year Earth-Sun sim: energy drift should be < 1%."""
    result = simulate_gravitational_orbits(
        preset="earth_sun",
        t_max_years=1.0,
        rtol=1e-6,
        output_every=50,
    )
    assert isinstance(result, PhysicsResult)
    drift = result.scalars["final_energy_drift"]
    assert drift < 0.01, f"Energy drift too large: {drift:.4e} (expected < 0.01)"


def test_adaptive_timestep_faster_than_fixed():
    """Adaptive integrator should use fewer steps than a naive fixed-step run."""
    result_adaptive = simulate_gravitational_orbits(
        preset="earth_sun",
        t_max_years=0.5,
        rtol=1e-5,
        output_every=1,
    )
    result_fixed = simulate_gravitational_orbits(
        preset="earth_sun",
        t_max_years=0.5,
        fixed_dt_days=0.1,
        output_every=1,
    )
    n_adaptive = result_adaptive.scalars["n_steps"]
    n_fixed    = result_fixed.scalars["n_steps"]
    # Adaptive should generally take fewer (or similar) steps
    # Fixed at 0.1 day → ~1825 steps; adaptive at rtol=1e-5 should be fewer
    assert n_adaptive < n_fixed, (
        f"Adaptive steps ({n_adaptive}) should be < fixed steps ({n_fixed})"
    )


def test_solar_inner_all_planets_present():
    """solar_inner preset should populate arrays for all four planets."""
    result = simulate_gravitational_orbits(
        preset="solar_inner",
        t_max_years=0.5,
        rtol=1e-5,
        output_every=100,
    )
    assert "x_mercury" in result.arrays, "x_mercury array missing"
    assert "x_venus"   in result.arrays, "x_venus array missing"
    assert "x_earth"   in result.arrays, "x_earth array missing"
    assert "x_mars"    in result.arrays, "x_mars array missing"


def test_plot_exists():
    """Plot file must be created on disk."""
    result = simulate_gravitational_orbits(
        preset="binary_star",
        t_max_years=0.1,
        rtol=1e-4,
        output_every=50,
    )
    assert result.plot_path is not None
    assert os.path.isfile(result.plot_path), f"Plot file not found: {result.plot_path}"
