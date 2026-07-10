"""Tests for physics_engine.computational_physics.monte_carlo"""

import math
import pytest
from pathlib import Path

from physics_engine.computational_physics.monte_carlo import (
    metropolis_ising_1d,
    monte_carlo_integral,
)


# ---------------------------------------------------------------------------
# Ising 1D tests
# ---------------------------------------------------------------------------

def test_ising_1d_energy():
    """Metropolis <E>/N should match exact within 10%."""
    result = metropolis_ising_1d(N=100, J=1.0, T=2.0, n_steps=200_000, seed=42)
    assert result.error_vs_analytical is not None
    assert result.error_vs_analytical < 0.10, (
        f"Ising energy error too large: {result.error_vs_analytical:.3f}"
    )


def test_ising_1d_magnetisation():
    """<M²> must be > 0 (fluctuations always present)."""
    result = metropolis_ising_1d(N=50, J=1.0, T=2.0, n_steps=100_000, seed=0)
    assert result.scalars["mean_M2"] > 0.0


# ---------------------------------------------------------------------------
# MC Integral tests
# ---------------------------------------------------------------------------

def test_mc_gaussian_integral():
    """1D Gaussian integral: MC error < 1%."""
    result = monte_carlo_integral(
        integrand='gaussian', n_dim=1, n_samples=200_000, seed=42
    )
    assert result.error_vs_analytical is not None
    assert result.error_vs_analytical < 0.01, (
        f"Gaussian MC error too large: {result.error_vs_analytical:.4f}"
    )


def test_mc_sphere_volume_3d():
    """3D sphere volume (heaviside): |result - 4π/3| / (4π/3) < 5%."""
    result = monte_carlo_integral(
        integrand='heaviside', n_dim=3, n_samples=500_000, seed=7
    )
    exact = 4.0 * math.pi / 3.0
    mc_val = result.scalars["mc_value"]
    rel_err = abs(mc_val - exact) / exact
    assert rel_err < 0.05, (
        f"3D sphere volume: MC={mc_val:.4f}, exact={exact:.4f}, rel_err={rel_err:.3f}"
    )


def test_mc_oscillatory():
    """Oscillatory integral (exact=0): MC magnitude < 0.01."""
    result = monte_carlo_integral(
        integrand='oscillatory', n_dim=1, n_samples=200_000, seed=13
    )
    mc_val = abs(result.scalars["mc_value"])
    assert mc_val < 0.01, f"Oscillatory MC result too large: {mc_val:.4f}"


# ---------------------------------------------------------------------------
# Plot existence
# ---------------------------------------------------------------------------

def test_plot_exists_ising():
    result = metropolis_ising_1d(N=20, T=2.0, n_steps=5_000, seed=1)
    assert result.plot_path is not None
    assert Path(result.plot_path).exists(), f"Plot not found: {result.plot_path}"


def test_plot_exists_mc_integral():
    result = monte_carlo_integral(integrand='gaussian', n_dim=1, n_samples=10_000, seed=1)
    assert result.plot_path is not None
    assert Path(result.plot_path).exists(), f"Plot not found: {result.plot_path}"
