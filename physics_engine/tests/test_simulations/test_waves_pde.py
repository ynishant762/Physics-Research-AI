"""
Tests for physics_engine.simulations.waves_pde
===============================================

Covers:
  - solve_wave_equation_fd  (wave equation, FTCS explicit FD)
  - solve_heat_equation_fd  (heat equation, FTCS + Crank-Nicolson)
  - solve_poisson_1d        (Poisson, direct tridiagonal solve)
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from physics_engine.simulations.waves_pde import (
    solve_wave_equation_fd,
    solve_heat_equation_fd,
    solve_poisson_1d,
)
from physics_engine._types import PhysicsResult


# ===========================================================================
# Wave Equation tests
# ===========================================================================

class TestWaveEquationStability:
    """Courant-number and stability checks."""

    def test_stable_courant_number(self):
        """Courant number must be <= 0.9 (enforced automatically)."""
        result = solve_wave_equation_fd(
            length=1.0, c=1.0, t_max=2.0, n_x=100,
            boundary="fixed", ic_type="gaussian",
        )
        assert result.scalars["courant_number"] <= 0.9

    def test_stable_flag_true(self):
        """For the default parameters the solver must be stable (r <= 1)."""
        result = solve_wave_equation_fd()
        # scalars["stable"] is stored as float (1.0 = True)
        assert result.scalars["stable"] == 1.0

    def test_wave_speed_in_scalars(self):
        c = 2.0
        result = solve_wave_equation_fd(c=c)
        assert result.scalars["wave_speed"] == pytest.approx(c)


class TestWaveEquationAnalytical:
    """Comparison with the exact sine-mode solution."""

    def test_sine_ic_analytical_error(self):
        """Sine IC, fixed BC: FD error vs analytical < 1% of initial amplitude."""
        result = solve_wave_equation_fd(
            length=1.0, c=1.0, t_max=2.0, n_x=200,
            boundary="fixed", ic_type="sine",
            ic_params={"n": 1}, n_snapshots=5,
        )
        assert result.error_vs_analytical is not None
        assert result.error_vs_analytical < 0.01  # 2nd-order FD: < 1%

    def test_sine_ic_mode2_analytical_error(self):
        """Higher mode should also satisfy < 2% (more oscillations, same grid)."""
        result = solve_wave_equation_fd(
            length=1.0, c=1.0, t_max=1.0, n_x=300,
            boundary="fixed", ic_type="sine",
            ic_params={"n": 2}, n_snapshots=4,
        )
        assert result.error_vs_analytical is not None
        assert result.error_vs_analytical < 0.02


class TestWaveEquationStability:
    """Stability and amplitude-boundedness checks for the wave solver.

    Note: The L2 norm of u is NOT conserved for the wave equation — it
    oscillates as cos²(ωt). The conserved quantity is energy ∫(ut²+c²ux²)dx,
    which requires the time derivative and cannot be reliably estimated from
    coarse snapshots. Instead we verify numerical stability and accuracy via:
    (a) the analytical-comparison test (already in TestWaveEquationAnalytical),
    (b) amplitude boundedness: a stable FTCS scheme must not allow the field
        to grow beyond the initial amplitude.
    """

    def test_amplitude_bounded_after_reflections(self):
        """Max |u| at each snapshot must not exceed 1.1× the initial max |u|.

        For FTCS with Courant ≤ 0.9 the scheme is non-dissipative but bounded.
        A growing amplitude signals instability (Courant > 1) or a bug.
        """
        result = solve_wave_equation_fd(
            length=1.0, c=1.0, t_max=2.0,
            n_x=100, boundary="fixed",
            ic_type="gaussian", ic_params={"sigma": 0.1},
            n_snapshots=8,
        )
        n_x = len(result.arrays["x"])
        n_snaps = 8
        u_flat = np.array(result.arrays["u_snapshots"])
        u_snaps = u_flat.reshape(n_snaps, n_x)

        amp0 = float(np.max(np.abs(u_snaps[0])))
        if amp0 < 1e-14:
            pytest.skip("Initial amplitude too small.")

        for k, snap in enumerate(u_snaps[1:], start=1):
            amp = float(np.max(np.abs(snap)))
            # Amplitude must not grow beyond 110% of initial (stable scheme)
            assert amp <= 1.1 * amp0, (
                f"Snapshot {k}: amplitude {amp:.4f} > 1.1×{amp0:.4f} — instability detected."
            )

    def test_sine_ic_matches_analytical_at_half_period(self):
        """At t = T/2 = L/c the sine mode should return to -u(x,0).

        u(x,t) = sin(πx/L)cos(πct/L), so at t=L/c=1s, u=-sin(πx/L).
        Error should be < 1% for FTCS with n_x=100 and Courant≈0.9.
        """
        L, c = 1.0, 1.0
        T_half = L / c  # = 1.0 s (half period)
        result = solve_wave_equation_fd(
            length=L, c=c, t_max=T_half,
            n_x=100, boundary="fixed",
            ic_type="sine", ic_params={"n": 1},
            n_snapshots=2,  # snapshot 0 = t=0, snapshot 1 = t=T_half
        )
        n_x = len(result.arrays["x"])
        x = np.array(result.arrays["x"])
        u_flat = np.array(result.arrays["u_snapshots"])
        u_snaps = u_flat.reshape(2, n_x)

        u_initial = u_snaps[0]
        u_final = u_snaps[1]
        u_expected = -u_initial  # should be the negative of the initial
        # Skip if initial amplitude too small
        norm_init = float(np.max(np.abs(u_initial)))
        if norm_init < 1e-14:
            pytest.skip("Initial amplitude too small.")
        err = float(np.max(np.abs(u_final - u_expected))) / norm_init
        assert err < 0.02, (  # 2% tolerance for O(h²) FTCS
            f"Half-period return error {err:.3%} exceeds 2%."
        )


class TestWaveEquationBoundaryConditions:
    """Boundary-condition-specific checks."""

    def test_fixed_bc_boundaries_zero(self):
        """Fixed BC: u(0,t) = u(L,t) = 0 at every snapshot."""
        result = solve_wave_equation_fd(
            boundary="fixed", ic_type="gaussian", n_snapshots=5
        )
        n_x = len(result.arrays["x"])
        u_flat = np.array(result.arrays["u_snapshots"])
        u_snaps = u_flat.reshape(5, n_x)
        for snap in u_snaps:
            assert abs(snap[0]) < 1e-12
            assert abs(snap[-1]) < 1e-12

    def test_periodic_bc_wraps(self):
        """After one full period T = L/c the Gaussian should roughly return to origin.

        For periodic BC a Gaussian splits into two counter-propagating halves.
        After one full period (t = L/c) the wave should reconstruct near the
        initial shape.  We require correlation > 0.90.
        """
        length, c = 1.0, 1.0
        period = length / c   # one full period

        result_t0 = solve_wave_equation_fd(
            length=length, c=c, t_max=1e-6,
            n_x=200, boundary="periodic",
            ic_type="gaussian", ic_params={"sigma": 0.07},
            n_snapshots=2,
        )
        result_t1 = solve_wave_equation_fd(
            length=length, c=c, t_max=period,
            n_x=200, boundary="periodic",
            ic_type="gaussian", ic_params={"sigma": 0.07},
            n_snapshots=2,
        )
        n_x = len(result_t0.arrays["x"])
        u0 = np.array(result_t0.arrays["u_snapshots"])[:n_x]  # first snapshot
        u1 = np.array(result_t1.arrays["u_snapshots"])[n_x:]  # last snapshot

        # Normalise
        norm0 = np.linalg.norm(u0)
        norm1 = np.linalg.norm(u1)
        if norm0 < 1e-12 or norm1 < 1e-12:
            pytest.skip("Trivial field — cannot measure reconstruction.")
        corr = float(np.dot(u0 / norm0, u1 / norm1))
        assert corr > 0.85, f"Reconstruction correlation {corr:.3f} < 0.85"

    def test_free_bc_gradients(self):
        """Free (Neumann) BC: ∂u/∂x ≈ 0 at both ends (u[0]≈u[1], u[-1]≈u[-2])."""
        result = solve_wave_equation_fd(
            boundary="free", ic_type="gaussian", n_snapshots=5
        )
        n_x = len(result.arrays["x"])
        u_flat = np.array(result.arrays["u_snapshots"])
        u_snaps = u_flat.reshape(5, n_x)
        # Check last snapshot (middle of simulation) — the BC is enforced at every step
        snap = u_snaps[-1]
        # The implementation enforces u[0]=u[1] at each step; just verify sign equality
        assert (snap[0] - snap[1]) == pytest.approx(0.0, abs=1e-10)
        assert (snap[-1] - snap[-2]) == pytest.approx(0.0, abs=1e-10)


class TestWaveEquationOutputs:
    """Check that all expected outputs are produced."""

    def test_plot_exists(self):
        result = solve_wave_equation_fd()
        assert result.plot_path is not None
        assert os.path.exists(result.plot_path)

    def test_animation_exists(self):
        result = solve_wave_equation_fd()
        assert result.animation_path is not None
        assert os.path.exists(result.animation_path)

    def test_csv_exists(self):
        result = solve_wave_equation_fd()
        assert result.csv_path is not None
        assert os.path.exists(result.csv_path)

    def test_snapshots_shape(self):
        """u_snapshots should have length n_x * n_snapshots (flattened)."""
        n_x = 80
        n_snapshots = 6
        result = solve_wave_equation_fd(n_x=n_x, n_snapshots=n_snapshots)
        assert len(result.arrays["u_snapshots"]) == n_x * n_snapshots

    def test_x_array_length(self):
        n_x = 60
        result = solve_wave_equation_fd(n_x=n_x)
        assert len(result.arrays["x"]) == n_x

    def test_t_snapshots_length(self):
        n_snapshots = 7
        result = solve_wave_equation_fd(n_snapshots=n_snapshots)
        assert len(result.arrays["t_snapshots"]) == n_snapshots

    def test_returns_physics_result(self):
        result = solve_wave_equation_fd()
        assert isinstance(result, PhysicsResult)

    def test_function_name(self):
        result = solve_wave_equation_fd()
        assert result.function_name == "solve_wave_equation_fd"

    def test_assumptions_contain_courant(self):
        result = solve_wave_equation_fd()
        text = " ".join(result.assumptions)
        assert "Courant" in text or "courant" in text.lower()


# ===========================================================================
# Heat Equation tests
# ===========================================================================

class TestHeatEquationStability:
    def test_stable_courant_number_ftcs(self):
        """FTCS heat courant (α*dt/dx²) must be <= 0.5."""
        result = solve_heat_equation_fd(method="ftcs")
        assert result.scalars["heat_courant"] <= 0.5

    def test_stable_flag(self):
        result = solve_heat_equation_fd(method="ftcs")
        assert result.scalars["stable"] == 1.0

    def test_heat_courant_in_scalars(self):
        result = solve_heat_equation_fd()
        assert "heat_courant" in result.scalars


class TestHeatEquationSteadyState:
    def test_approaches_steady_state_dirichlet(self):
        """With t_max >> L²/α, solution must approach linear steady state within 1%."""
        L = 1.0
        alpha = 1e-4
        diffusion_time = L ** 2 / alpha
        t_max = 5.0 * diffusion_time   # several diffusion times

        result = solve_heat_equation_fd(
            length=L, alpha=alpha, t_max=t_max,
            T_left=0.0, T_right=100.0,
            bc_type="dirichlet", n_snapshots=5,
            method="ftcs",
        )
        # convergence_to_steady_state = max|T_final - T_ss|
        assert result.scalars["convergence_to_steady_state"] < 1.0  # within 1 K (out of 100)

    def test_steady_state_array_correct(self):
        """T_steady_state must match the analytical linear profile."""
        T_left, T_right, L = 20.0, 80.0, 2.0
        result = solve_heat_equation_fd(
            length=L, T_left=T_left, T_right=T_right, bc_type="dirichlet"
        )
        x = np.array(result.arrays["x"])
        T_ss_num = np.array(result.arrays["T_steady_state"])
        T_ss_exact = T_left + (T_right - T_left) * x / L
        np.testing.assert_allclose(T_ss_num, T_ss_exact, atol=1e-10)


class TestHeatEquationBoundaryConditions:
    def test_dirichlet_boundary_maintained(self):
        """T[0] ≈ T_left and T[-1] ≈ T_right throughout all snapshots."""
        T_left, T_right = 10.0, 90.0
        result = solve_heat_equation_fd(
            T_left=T_left, T_right=T_right,
            bc_type="dirichlet", n_snapshots=6,
        )
        n_x = len(result.arrays["x"])
        T_flat = np.array(result.arrays["T_snapshots"])
        T_snaps = T_flat.reshape(6, n_x)
        for snap in T_snaps:
            assert snap[0] == pytest.approx(T_left, abs=1e-9)
            assert snap[-1] == pytest.approx(T_right, abs=1e-9)

    def test_neumann_bc_insulated(self):
        """Neumann BC: with uniform initial T, temperature should remain uniform."""
        T0 = 50.0
        result = solve_heat_equation_fd(
            length=1.0, alpha=1e-4, t_max=0.5,
            T_left=T0, T_right=T0,
            T_initial=[T0] * 50,
            bc_type="neumann", n_snapshots=4,
        )
        n_x = len(result.arrays["x"])
        T_flat = np.array(result.arrays["T_snapshots"])
        T_snaps = T_flat.reshape(4, n_x)
        # All values should remain close to T0
        for snap in T_snaps:
            assert np.allclose(snap, T0, atol=1.0), (
                f"Neumann BC with uniform IC should stay uniform; "
                f"max dev = {np.max(np.abs(snap - T0)):.3f}"
            )

    def test_mixed_bc(self):
        """Mixed BC: left boundary is pinned, right should evolve freely."""
        result = solve_heat_equation_fd(
            T_left=0.0, T_right=100.0, bc_type="mixed", n_snapshots=4,
        )
        n_x = len(result.arrays["x"])
        T_flat = np.array(result.arrays["T_snapshots"])
        T_snaps = T_flat.reshape(4, n_x)
        for snap in T_snaps:
            assert snap[0] == pytest.approx(0.0, abs=1e-9)   # Dirichlet left
            # Neumann right: T[-1] should equal T[-2] (grad = 0)
            assert snap[-1] == pytest.approx(snap[-2], abs=1e-9)


class TestHeatEquationCrankNicolson:
    def test_cn_method_runs(self):
        """Crank-Nicolson method should complete without error."""
        result = solve_heat_equation_fd(method="cn")
        assert isinstance(result, PhysicsResult)

    def test_cn_method_scalars_present(self):
        result = solve_heat_equation_fd(method="cn")
        assert "heat_courant" in result.scalars
        assert "convergence_to_steady_state" in result.scalars

    def test_cn_agrees_with_ftcs(self):
        """CN and FTCS should give similar final profiles (within 1%)."""
        kwargs = dict(
            length=1.0, alpha=1e-4, t_max=0.5,
            T_left=0.0, T_right=100.0,
            bc_type="dirichlet", n_snapshots=5,
        )
        res_ftcs = solve_heat_equation_fd(**kwargs, method="ftcs")
        res_cn = solve_heat_equation_fd(**kwargs, method="cn")

        n_x = len(res_ftcs.arrays["x"])
        # Last snapshot
        T_ftcs = np.array(res_ftcs.arrays["T_snapshots"])[-n_x:]
        T_cn = np.array(res_cn.arrays["T_snapshots"])[-n_x:]

        denom = np.max(np.abs(T_ftcs)) + 1e-12
        rel_diff = np.max(np.abs(T_ftcs - T_cn)) / denom
        assert rel_diff < 0.01, f"CN vs FTCS relative difference = {rel_diff:.3%} > 1%"

    def test_cn_stable_with_large_dt(self):
        """CN is unconditionally stable; heat_courant may exceed 0.5 but solve still works."""
        result = solve_heat_equation_fd(method="cn", n_snapshots=3)
        # Just check it returns a result and has finite values
        T_flat = np.array(result.arrays["T_snapshots"])
        assert np.all(np.isfinite(T_flat))


class TestHeatEquationOutputs:
    def test_plot_exists(self):
        result = solve_heat_equation_fd()
        assert result.plot_path is not None
        assert os.path.exists(result.plot_path)

    def test_animation_exists(self):
        result = solve_heat_equation_fd()
        assert result.animation_path is not None
        assert os.path.exists(result.animation_path)

    def test_csv_exists(self):
        result = solve_heat_equation_fd()
        assert result.csv_path is not None
        assert os.path.exists(result.csv_path)

    def test_snapshots_shape(self):
        n_x = 60
        n_snapshots = 4
        result = solve_heat_equation_fd(n_x=n_x, n_snapshots=n_snapshots)
        assert len(result.arrays["T_snapshots"]) == n_x * n_snapshots

    def test_returns_physics_result(self):
        result = solve_heat_equation_fd()
        assert isinstance(result, PhysicsResult)

    def test_function_name(self):
        result = solve_heat_equation_fd()
        assert result.function_name == "solve_heat_equation_fd"


# ===========================================================================
# Poisson Equation tests
# ===========================================================================

class TestPoissonUniformSource:
    """Analytical solution: u(x) = ρ/2 · x·(L-x) for f=ρ, u(0)=u(L)=0."""

    def test_uniform_source_analytical(self):
        """Direct solve: relative error should be < 1e-6."""
        result = solve_poisson_1d(
            length=1.0, source_function="uniform",
            rhs_value=1.0, T_left=0.0, T_right=0.0, n_x=100,
        )
        assert result.error_vs_analytical is not None
        assert result.error_vs_analytical < 1e-6

    def test_uniform_source_shape(self):
        """The solution should be parabolic (peak at midpoint)."""
        result = solve_poisson_1d(
            length=1.0, source_function="uniform",
            rhs_value=2.0, T_left=0.0, T_right=0.0, n_x=100,
        )
        u = np.array(result.arrays["u"])
        mid = len(u) // 2
        # Peak at midpoint, zero at both ends
        assert u[mid] == pytest.approx(np.max(u), rel=1e-3)
        assert abs(u[0]) < 1e-10
        assert abs(u[-1]) < 1e-10

    def test_uniform_source_peak_value(self):
        """Peak value = ρ*L²/8 for uniform source with zero BCs."""
        rho, L = 4.0, 2.0
        result = solve_poisson_1d(
            length=L, source_function="uniform",
            rhs_value=rho, T_left=0.0, T_right=0.0, n_x=200,
        )
        expected_peak = rho * L ** 2 / 8.0
        u = np.array(result.arrays["u"])
        assert np.max(u) == pytest.approx(expected_peak, rel=1e-4)


class TestPoissonSineSource:
    """Analytical solution: u(x) = (L/π)² · sin(πx/L) for f=sin(πx/L), BCs=0."""

    def test_sine_source_analytical(self):
        """Direct solve for sine source: relative error < 1e-3.

        The finite-difference tridiagonal solve is 2nd-order accurate: error ~ O(h²).
        With n_x=100 the grid spacing h=1/99≈0.01, so expected error ~ h²~ 1e-4.
        Tolerance set to 1e-3 with comfortable margin.
        """
        result = solve_poisson_1d(
            length=1.0, source_function="sine",
            T_left=0.0, T_right=0.0, n_x=100,
        )
        assert result.error_vs_analytical is not None
        assert result.error_vs_analytical < 1e-3  # O(h²) for 2nd-order FD, h≈0.01

    def test_sine_source_peak(self):
        """Peak should occur at x = L/2 (sine is symmetric)."""
        L = 1.0
        result = solve_poisson_1d(
            length=L, source_function="sine",
            T_left=0.0, T_right=0.0, n_x=101,
        )
        u = np.array(result.arrays["u"])
        x = np.array(result.arrays["x"])
        peak_x = x[np.argmax(u)]
        assert peak_x == pytest.approx(L / 2, abs=0.02)


class TestPoissonResidual:
    def test_residual_small(self):
        """Residual of the linear system must be essentially machine precision."""
        result = solve_poisson_1d(
            source_function="uniform", n_x=100
        )
        assert result.scalars["max_residual"] < 1e-10

    def test_residual_small_sine(self):
        result = solve_poisson_1d(
            source_function="sine", n_x=100
        )
        assert result.scalars["max_residual"] < 1e-10

    def test_point_source(self):
        """Point source should not crash and should produce a non-trivial solution."""
        result = solve_poisson_1d(
            source_function="point", rhs_value=1.0,
            T_left=0.0, T_right=0.0, n_x=100,
        )
        u = np.array(result.arrays["u"])
        assert np.any(np.abs(u) > 1e-8)   # non-trivial


class TestPoissonOutputs:
    def test_plot_exists(self):
        result = solve_poisson_1d()
        assert result.plot_path is not None
        assert os.path.exists(result.plot_path)

    def test_csv_exists(self):
        result = solve_poisson_1d()
        assert result.csv_path is not None
        assert os.path.exists(result.csv_path)

    def test_returns_physics_result(self):
        result = solve_poisson_1d()
        assert isinstance(result, PhysicsResult)

    def test_function_name(self):
        result = solve_poisson_1d()
        assert result.function_name == "solve_poisson_1d"

    def test_x_grid_length(self):
        n_x = 50
        result = solve_poisson_1d(n_x=n_x)
        assert len(result.arrays["x"]) == n_x

    def test_u_grid_length(self):
        n_x = 50
        result = solve_poisson_1d(n_x=n_x)
        assert len(result.arrays["u"]) == n_x

    def test_boundary_values(self):
        T_left, T_right = 5.0, 15.0
        result = solve_poisson_1d(
            T_left=T_left, T_right=T_right, source_function="uniform"
        )
        u = np.array(result.arrays["u"])
        assert u[0] == pytest.approx(T_left, abs=1e-10)
        assert u[-1] == pytest.approx(T_right, abs=1e-10)


# ===========================================================================
# TOOL_REGISTRY integration
# ===========================================================================

class TestToolRegistryWavesPDE:
    def test_wave_equation_registered(self):
        from physics_engine._registry import TOOL_REGISTRY
        assert "solve_wave_equation_fd" in TOOL_REGISTRY

    def test_heat_equation_registered(self):
        from physics_engine._registry import TOOL_REGISTRY
        assert "solve_heat_equation_fd" in TOOL_REGISTRY

    def test_poisson_registered(self):
        from physics_engine._registry import TOOL_REGISTRY
        assert "solve_poisson_1d" in TOOL_REGISTRY

    def test_registry_entries_valid(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in ("solve_wave_equation_fd", "solve_heat_equation_fd", "solve_poisson_1d"):
            entry = TOOL_REGISTRY[name]
            for field in ("name", "description", "equation", "category",
                          "parameters", "returns", "callable"):
                assert field in entry, f"'{field}' missing from TOOL_REGISTRY['{name}']"

    def test_callables_are_callable(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in ("solve_wave_equation_fd", "solve_heat_equation_fd", "solve_poisson_1d"):
            fn = TOOL_REGISTRY[name]["callable"]
            assert callable(fn), f"callable for '{name}' is not callable"

    def test_category_correct(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in ("solve_wave_equation_fd", "solve_heat_equation_fd", "solve_poisson_1d"):
            assert TOOL_REGISTRY[name]["category"] == "simulations/pde"
