"""Tests for physics_engine.computational_physics.fem"""

import pytest
from pathlib import Path

from physics_engine.computational_physics.fem import solve_fem_1d


# ---------------------------------------------------------------------------
# Accuracy tests
# ---------------------------------------------------------------------------

def test_uniform_source_error():
    """
    Linear FEM is O(h²); for n=50 elements, h=0.02, expected error < 1e-4.
    """
    result = solve_fem_1d(source_type='uniform', n_elements=50, f_value=1.0)
    assert result.error_vs_analytical is not None
    assert result.error_vs_analytical < 1e-4, (
        f"Uniform source FEM error too large: {result.error_vs_analytical:.2e}"
    )


def test_sine_source_error():
    """Sine source analytical solution available; error should be < 1e-3."""
    result = solve_fem_1d(
        source_type='sine', n_elements=50, u_left=0.0, u_right=0.0
    )
    assert result.error_vs_analytical is not None
    assert result.error_vs_analytical < 1e-3, (
        f"Sine source FEM error too large: {result.error_vs_analytical:.2e}"
    )


# ---------------------------------------------------------------------------
# Convergence test: error should decrease with refinement
# ---------------------------------------------------------------------------

def test_convergence():
    """
    FEM error should decrease (or stay ≤ machine precision) with refinement.

    For uniform source the FEM solution is numerically exact for linear elements
    (the polynomial degree matches the solution exactly), so errors already sit
    at machine-epsilon (~4e-16) for n=10. The test verifies:
      1. All errors are <= 1e-4 (well within the O(h²) guarantee for h=1/10).
      2. No error increases as the mesh is refined (monotone non-increase).
    """
    errors = []
    for n in [10, 20, 40]:
        result = solve_fem_1d(source_type='uniform', n_elements=n, f_value=1.0)
        assert result.error_vs_analytical is not None
        errors.append(result.error_vs_analytical)

    # All errors well within the O(h²) bound
    for n, err in zip([10, 20, 40], errors):
        assert err <= 1e-4, f"n={n}: error {err:.2e} exceeds 1e-4"

    # Errors must be non-increasing (or already at machine precision)
    eps = 1e-14  # tolerance for floating-point ties
    assert errors[0] >= errors[1] - eps, (
        f"Error increased from n=10 to n=20: {errors[0]:.2e} -> {errors[1]:.2e}"
    )
    assert errors[1] >= errors[2] - eps, (
        f"Error increased from n=20 to n=40: {errors[1]:.2e} -> {errors[2]:.2e}"
    )


# ---------------------------------------------------------------------------
# Output existence
# ---------------------------------------------------------------------------

def test_plot_exists():
    result = solve_fem_1d(source_type='uniform', n_elements=20)
    assert result.plot_path is not None
    assert Path(result.plot_path).exists(), f"Plot not found: {result.plot_path}"
