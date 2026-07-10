"""Tests for physics_engine.advanced.fluids"""

import os
import numpy as np
import pytest
from physics_engine.advanced.fluids import simulate_fluid
from physics_engine._types import PhysicsResult


def test_returns_result():
    """Basic run returns a PhysicsResult."""
    result = simulate_fluid(grid_size=32, n_steps=10)
    assert isinstance(result, PhysicsResult)


def test_density_field_shape():
    """density_final has exactly N^2 elements."""
    N = 32
    result = simulate_fluid(grid_size=N, n_steps=10)
    assert len(result.arrays["density_final"]) == N * N, (
        f"Expected {N*N} elements, got {len(result.arrays['density_final'])}"
    )


def test_density_positive():
    """All density values should be >= 0 (physically required)."""
    result = simulate_fluid(grid_size=32, n_steps=10, force_type="smoke")
    density = np.array(result.arrays["density_final"])
    assert np.all(density >= 0.0), (
        f"Negative density values found: min = {density.min():.4e}"
    )


def test_smoke_rises():
    """For force_type='smoke', density centre-of-mass y should be in upper half."""
    N = 32
    result = simulate_fluid(
        grid_size=N, n_steps=60, force_type="smoke", dt=0.1
    )
    density = np.array(result.arrays["density_final"]).reshape(N, N)
    # Compute centre of mass in j (y) direction
    j_arr = np.arange(N)
    total_density = density.sum() + 1e-30
    com_j = float((density * j_arr[np.newaxis, :]).sum()) / total_density
    # Upper half means com_j > N/2
    assert com_j > N / 2, (
        f"Smoke centre of mass at j={com_j:.2f}, expected > {N/2} (upper half)"
    )


def test_plot_exists():
    """Plot file must be created on disk."""
    result = simulate_fluid(grid_size=32, n_steps=10)
    assert result.plot_path is not None
    assert os.path.isfile(result.plot_path), f"Plot not found: {result.plot_path}"


def test_animation_exists():
    """Animation GIF must be created on disk."""
    result = simulate_fluid(grid_size=32, n_steps=10, save_frames=5)
    assert result.animation_path is not None
    assert os.path.isfile(result.animation_path), (
        f"Animation not found: {result.animation_path}"
    )


def test_all_force_types():
    """All three force types run without error."""
    for force_type in ("smoke", "vortex", "buoyancy"):
        result = simulate_fluid(grid_size=32, n_steps=10, force_type=force_type)
        assert isinstance(result, PhysicsResult), f"Failed for force_type={force_type}"
