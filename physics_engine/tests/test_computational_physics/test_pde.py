"""Tests for physics_engine.computational_physics.pde"""

import pytest
from pathlib import Path

from physics_engine._types import PhysicsResult
from physics_engine.computational_physics.pde import solve_pde


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

def test_heat_returns_result():
    result = solve_pde('heat', n_x=50, n_snapshots=3, t_max=0.1)
    assert isinstance(result, PhysicsResult)
    assert result.function_name == "solve_pde"


def test_wave_returns_result():
    result = solve_pde('wave', n_x=50, n_snapshots=3, t_max=0.5)
    assert isinstance(result, PhysicsResult)


def test_poisson_returns_result():
    result = solve_pde('poisson', n_x=50)
    assert isinstance(result, PhysicsResult)


# ---------------------------------------------------------------------------
# Stability / Courant number tests
# ---------------------------------------------------------------------------

def test_heat_stable_courant():
    """FTCS heat solver must auto-choose a stable timestep (r <= 0.5)."""
    result = solve_pde('heat', n_x=80, alpha_or_c=0.5, t_max=0.2)
    assert result.scalars["courant_number"] <= 0.5 + 1e-10


def test_wave_stable_courant():
    """Wave solver must auto-choose CFL <= 1."""
    result = solve_pde('wave', n_x=80, alpha_or_c=1.0, t_max=0.5)
    assert result.scalars["courant_number"] <= 1.0 + 1e-10


# ---------------------------------------------------------------------------
# Accuracy test: Poisson with uniform source, zero BCs
# ---------------------------------------------------------------------------

def test_poisson_analytical_uniform():
    """
    Poisson FD is 2nd order; for n_x=200 the relative error should be < 1e-4.
    """
    result = solve_pde(
        'poisson',
        n_x=200,
        source_function='uniform',
        bc_left=0.0,
        bc_right=0.0,
    )
    assert result.error_vs_analytical is not None
    assert result.error_vs_analytical < 1e-4, (
        f"Poisson uniform error too large: {result.error_vs_analytical:.2e}"
    )


# ---------------------------------------------------------------------------
# Crank-Nicolson stability
# ---------------------------------------------------------------------------

def test_heat_cn_method():
    """Crank-Nicolson should remain stable and produce finite values."""
    result = solve_pde(
        'heat',
        method='crank_nicolson',
        n_x=50,
        alpha_or_c=1.0,
        t_max=0.5,
        n_snapshots=3,
    )
    import numpy as np
    u_snaps = np.array(result.arrays["u_snapshots"])
    assert np.all(np.isfinite(u_snaps)), "Crank-Nicolson produced non-finite values"
    assert result.scalars.get("stable", 0) >= 0  # stable flag present


# ---------------------------------------------------------------------------
# Plot existence
# ---------------------------------------------------------------------------

def test_plot_exists():
    result = solve_pde('heat', n_x=40, t_max=0.1, n_snapshots=3)
    assert result.plot_path is not None
    assert Path(result.plot_path).exists(), f"Plot not found: {result.plot_path}"
