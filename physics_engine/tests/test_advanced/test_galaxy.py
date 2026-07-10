"""Tests for physics_engine.advanced.galaxy"""

import os
import pytest
from physics_engine.advanced.galaxy import simulate_galaxy
from physics_engine._types import PhysicsResult


def test_returns_result():
    """Basic run returns a PhysicsResult."""
    result = simulate_galaxy(n_particles=50, n_steps=20, seed=0)
    assert isinstance(result, PhysicsResult)


def test_particle_count():
    """x_final array length equals n_particles."""
    n = 50
    result = simulate_galaxy(n_particles=n, n_steps=20, seed=1)
    assert len(result.arrays["x_final"]) == n, (
        f"Expected {n} particles, got {len(result.arrays['x_final'])}"
    )


def test_energy_drift_bounded():
    """Energy drift should be < 30% for BH N-body simulation."""
    result = simulate_galaxy(n_particles=50, n_steps=20, seed=2)
    drift = result.scalars["energy_drift"]
    assert drift < 0.30, f"Energy drift too large: {drift:.4f} (expected < 0.30)"


def test_collision_runs():
    """Galaxy collision preset runs without error."""
    result = simulate_galaxy(
        n_particles=100, galaxy_type="collision", n_steps=20, seed=3
    )
    assert isinstance(result, PhysicsResult)
    assert result.scalars["n_particles"] == 100


def test_plot_exists():
    """Plot file must be created on disk."""
    result = simulate_galaxy(n_particles=50, n_steps=20, seed=4)
    assert result.plot_path is not None
    assert os.path.isfile(result.plot_path), f"Plot not found: {result.plot_path}"


def test_animation_exists():
    """Animation GIF must be created on disk."""
    result = simulate_galaxy(n_particles=50, n_steps=20, seed=5)
    assert result.animation_path is not None
    assert os.path.isfile(result.animation_path), (
        f"Animation not found: {result.animation_path}"
    )
