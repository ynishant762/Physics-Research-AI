"""
Tests for physics_engine.simulations.statistical
=================================================

Covers:
    simulate_ising_model     — magnetisation, energy, T_c detection, files, registry
    simulate_random_walk     — MSD diffusion law, Levy super-diffusion, files
    simulate_brownian_motion — Einstein relation, D recovery, files, registry
"""

from __future__ import annotations

import os
import math

import numpy as np
import pytest

from physics_engine.simulations.statistical import (
    simulate_ising_model,
    simulate_random_walk,
    simulate_brownian_motion,
)
from physics_engine._types import PhysicsResult
from physics_engine._registry import TOOL_REGISTRY


# ===========================================================================
# Ising model tests
# ===========================================================================

class TestIsingModel:
    """Tests for simulate_ising_model."""

    # ------------------------------------------------------------------
    # 1. Return type
    # ------------------------------------------------------------------

    def test_returns_physics_result(self):
        """Function must return a PhysicsResult instance."""
        # N=10, n_steps=200 keeps the test fast (200 sweeps * 100 sites)
        result = simulate_ising_model(N=10, n_steps=200, seed=0)
        assert isinstance(result, PhysicsResult), (
            f"Expected PhysicsResult, got {type(result)}"
        )

    # ------------------------------------------------------------------
    # 2. Required arrays present
    # ------------------------------------------------------------------

    def test_required_arrays_present(self):
        """result.arrays must contain all four standard observable keys."""
        result = simulate_ising_model(N=10, n_steps=200, seed=0)
        for key in ("T", "magnetisation", "energy_per_spin", "susceptibility"):
            assert key in result.arrays, (
                f"Missing required array key '{key}' in result.arrays"
            )

    # ------------------------------------------------------------------
    # 3. Low-T ferromagnetic order
    # ------------------------------------------------------------------

    def test_low_T_ordered(self):
        """At T=0.5 (well below T_c≈2.27) the lattice should be strongly magnetised.

        For a 20×20 lattice starting from all-+1 spins, 500 sweeps at T=0.5
        gives thermal fluctuations of order exp(-4J/T)≈exp(-8)≈3e-4, so
        |M| should remain above 0.7 with high confidence.
        """
        result = simulate_ising_model(
            N=20, T_values=[0.5], n_steps=500, seed=1
        )
        mag = result.arrays["magnetisation"][0]
        assert mag > 0.7, (
            f"Magnetisation at T=0.5 is {mag:.4f} < 0.7 — ferromagnetic order expected"
        )

    # ------------------------------------------------------------------
    # 4. High-T paramagnetic disorder
    # ------------------------------------------------------------------

    def test_high_T_disordered(self):
        """At T=5.0 (well above T_c≈2.27) the system should be disordered.

        The mean absolute magnetisation of a random ±1 lattice with N=20
        is ≈1/sqrt(400)≈0.05, so |M|<0.4 is a very generous upper bound.
        """
        result = simulate_ising_model(
            N=20, T_values=[5.0], n_steps=500, seed=2
        )
        mag = result.arrays["magnetisation"][0]
        assert mag < 0.4, (
            f"Magnetisation at T=5.0 is {mag:.4f} >= 0.4 — paramagnetic disorder expected"
        )

    # ------------------------------------------------------------------
    # 5. Critical temperature detected
    # ------------------------------------------------------------------

    def test_critical_temperature_detected(self):
        """Peak susceptibility should locate T_c in [1.5, 3.5] for N=20.

        The thermodynamic-limit T_c is 2.269; finite-size effects for N=20
        shift the measured peak to roughly 2.1–2.4, but we use a wide bracket
        [1.5, 3.5] to be robust against limited n_steps=300 statistics.
        """
        T_values = np.linspace(0.5, 5.0, 15).tolist()
        result = simulate_ising_model(
            N=20, T_values=T_values, n_steps=300, seed=3
        )
        assert "T_critical_measured" in result.scalars, (
            "T_critical_measured not present in result.scalars"
        )
        T_c = result.scalars["T_critical_measured"]
        assert 1.5 < T_c < 3.5, (
            f"Measured T_c={T_c:.3f} outside expected finite-size range [1.5, 3.5]"
        )

    # ------------------------------------------------------------------
    # 6. Energy decreases with temperature
    # ------------------------------------------------------------------

    def test_energy_decreases_with_temperature(self):
        """Ground-state (low-T) energy per spin must be lower than high-T energy.

        At T=0.5 the ferromagnetic ground state has E/N²≈-2J (each spin aligned
        with all four neighbours), while T=5.0 produces a disordered state with
        E/N²≈0. So E(T=0.5) < E(T=5.0) by a large margin.
        """
        result_low = simulate_ising_model(
            N=20, T_values=[0.5], n_steps=500, seed=4
        )
        result_high = simulate_ising_model(
            N=20, T_values=[5.0], n_steps=500, seed=4
        )
        e_low = result_low.arrays["energy_per_spin"][0]
        e_high = result_high.arrays["energy_per_spin"][0]
        assert e_low < e_high, (
            f"Energy at T=0.5 ({e_low:.4f}) is not less than at T=5.0 ({e_high:.4f})"
        )

    # ------------------------------------------------------------------
    # 7. Magnetisation roughly monotone decreasing with T
    # ------------------------------------------------------------------

    def test_magnetisation_monotone_roughly(self):
        """Average magnetisation at T<1.5 should exceed that at T>4.0.

        Rather than requiring strict per-step monotonicity (which fails near T_c
        due to finite-size fluctuations), we compare the mean of the cold and
        hot ends of the temperature sweep. This is robust to small n_steps.
        """
        T_values = np.linspace(0.5, 5.0, 15).tolist()
        result = simulate_ising_model(
            N=20, T_values=T_values, n_steps=300, seed=5
        )
        T_arr = np.array(result.arrays["T"])
        mag_arr = np.array(result.arrays["magnetisation"])

        # Mean magnetisation over the cold end (T < 1.5)
        cold_mask = T_arr < 1.5
        # Mean magnetisation over the hot end (T > 4.0)
        hot_mask = T_arr > 4.0

        assert cold_mask.any(), "No temperature points below 1.5 in sweep"
        assert hot_mask.any(), "No temperature points above 4.0 in sweep"

        mag_cold = float(np.mean(mag_arr[cold_mask]))
        mag_hot = float(np.mean(mag_arr[hot_mask]))

        assert mag_cold > mag_hot, (
            f"Cold magnetisation ({mag_cold:.4f}) not greater than hot ({mag_hot:.4f}) — "
            "expected ferromagnet → paramagnet transition"
        )

    # ------------------------------------------------------------------
    # 8. Plot file exists
    # ------------------------------------------------------------------

    def test_plot_exists(self):
        """simulate_ising_model must write a plot file to disk."""
        result = simulate_ising_model(N=10, n_steps=200, seed=6)
        assert result.plot_path is not None, "result.plot_path is None"
        assert os.path.exists(result.plot_path), (
            f"Plot file does not exist: {result.plot_path}"
        )

    # ------------------------------------------------------------------
    # 9. Animation (GIF) file exists
    # ------------------------------------------------------------------

    def test_animation_exists(self):
        """simulate_ising_model must write an animation file to disk."""
        result = simulate_ising_model(N=10, n_steps=200, seed=7)
        assert result.animation_path is not None, "result.animation_path is None"
        assert os.path.exists(result.animation_path), (
            f"Animation file does not exist: {result.animation_path}"
        )

    # ------------------------------------------------------------------
    # 10. Registry entry
    # ------------------------------------------------------------------

    def test_registry_entry(self):
        """simulate_ising_model must be registered in TOOL_REGISTRY at import time."""
        assert "simulate_ising_model" in TOOL_REGISTRY, (
            "simulate_ising_model not found in TOOL_REGISTRY"
        )


# ===========================================================================
# Random walk tests
# ===========================================================================

class TestRandomWalk:
    """Tests for simulate_random_walk."""

    # ------------------------------------------------------------------
    # 1. Return type
    # ------------------------------------------------------------------

    def test_returns_physics_result(self):
        """Function must return a PhysicsResult instance."""
        result = simulate_random_walk()
        assert isinstance(result, PhysicsResult), (
            f"Expected PhysicsResult, got {type(result)}"
        )

    # ------------------------------------------------------------------
    # 2. MSD diffusion law — 1D
    # ------------------------------------------------------------------

    def test_msd_diffusion_law_1d(self):
        """For 1D uniform walk, MSD/n_steps should be ≈ 1 (variance of ±1 step = 1).

        With 500 walkers and 5000 steps, the standard error on the MSD ratio is
        ≈ 1/sqrt(500) ≈ 0.045, so ±20% tolerance (0.8–1.2) is >4σ safe.
        """
        result = simulate_random_walk(
            dimensions=1, n_steps=5000, n_walkers=500, seed=42
        )
        msd_ratio = result.scalars["msd_ratio"]
        assert 0.8 < msd_ratio < 1.2, (
            f"1D MSD ratio {msd_ratio:.4f} outside [0.8, 1.2] — "
            "expected ≈1.0 for uniform ±1 steps"
        )

    # ------------------------------------------------------------------
    # 3. MSD diffusion law — 2D
    # ------------------------------------------------------------------

    def test_msd_diffusion_law_2d(self):
        """For 2D uniform walk, simulated final MSD should be within 20% of theoretical.

        Theoretical MSD = dimensions * step_var * n_steps = 2 * 1 * 5000 = 10000.
        The ratio msd_final / theoretical_msd_final should be in [0.8, 1.2].
        """
        result = simulate_random_walk(
            dimensions=2, n_steps=5000, n_walkers=500, seed=42
        )
        msd_final = result.scalars["msd_final"]
        theoretical = result.scalars["theoretical_msd_final"]
        ratio = msd_final / theoretical
        assert 0.8 < ratio < 1.2, (
            f"2D MSD ratio {ratio:.4f} outside [0.8, 1.2] — "
            f"msd_final={msd_final:.1f}, theoretical={theoretical:.1f}"
        )

    # ------------------------------------------------------------------
    # 4. Diffusion exponent for normal (uniform) walk
    # ------------------------------------------------------------------

    def test_diffusion_exponent_normal(self):
        """For uniform steps, the log-log MSD fit should give α ≈ 1 (normal diffusion).

        Normal diffusion satisfies MSD ~ t^1. With n_steps=5000 and n_walkers=200,
        the log-log fit is accurate to a few percent; [0.85, 1.15] is ±15%.
        """
        result = simulate_random_walk(
            dimensions=2, n_steps=5000, n_walkers=200, seed=42,
            step_distribution="uniform",
        )
        alpha = result.scalars["diffusion_exponent_alpha"]
        assert 0.85 < alpha < 1.15, (
            f"Diffusion exponent α={alpha:.4f} outside [0.85, 1.15] for uniform walk — "
            "expected α≈1 (normal diffusion)"
        )

    # ------------------------------------------------------------------
    # 5. Levy walk is superdiffusive
    # ------------------------------------------------------------------

    def test_levy_superdiffusion(self):
        """Lévy stable (α_stable=1.5) walk should give diffusion exponent > 1.

        Lévy flights exhibit superdiffusion (MSD grows faster than linear in t)
        because rare large steps dominate. The fitted exponent is reliably > 1.0
        even with moderate n_steps and n_walkers.
        """
        result = simulate_random_walk(
            dimensions=2, step_distribution="levy",
            n_steps=2000, n_walkers=100, seed=42,
        )
        alpha = result.scalars["diffusion_exponent_alpha"]
        assert alpha > 1.0, (
            f"Lévy walk diffusion exponent α={alpha:.4f} is not > 1.0 — "
            "superdiffusion expected for Lévy stable distribution"
        )

    # ------------------------------------------------------------------
    # 6. 2D trajectory arrays present
    # ------------------------------------------------------------------

    def test_2d_trajectory_arrays(self):
        """For dimensions=2, result.arrays must include 'trajectory_x' and 'trajectory_y'."""
        result = simulate_random_walk(dimensions=2, n_steps=100, n_walkers=5, seed=0)
        assert "trajectory_x" in result.arrays, (
            "trajectory_x missing from result.arrays for 2D walk"
        )
        assert "trajectory_y" in result.arrays, (
            "trajectory_y missing from result.arrays for 2D walk"
        )

    # ------------------------------------------------------------------
    # 7. MSD array length
    # ------------------------------------------------------------------

    def test_msd_array_length(self):
        """result.arrays['msd'] must have exactly n_steps + 1 elements.

        MSD is computed at t=0, 1, ..., n_steps inclusive, giving n_steps+1 values.
        """
        n_steps = 200
        result = simulate_random_walk(dimensions=1, n_steps=n_steps, n_walkers=10, seed=0)
        msd_len = len(result.arrays["msd"])
        assert msd_len == n_steps + 1, (
            f"MSD array length {msd_len} != n_steps+1 = {n_steps + 1}"
        )

    # ------------------------------------------------------------------
    # 8. Plot file exists
    # ------------------------------------------------------------------

    def test_plot_exists(self):
        """simulate_random_walk must write a plot file to disk."""
        result = simulate_random_walk(dimensions=2, n_steps=100, n_walkers=10, seed=0)
        assert result.plot_path is not None, "result.plot_path is None"
        assert os.path.exists(result.plot_path), (
            f"Plot file does not exist: {result.plot_path}"
        )


# ===========================================================================
# Brownian motion tests
# ===========================================================================

class TestBrownianMotion:
    """Tests for simulate_brownian_motion."""

    # ------------------------------------------------------------------
    # 1. Return type
    # ------------------------------------------------------------------

    def test_returns_physics_result(self):
        """Function must return a PhysicsResult instance."""
        result = simulate_brownian_motion()
        assert isinstance(result, PhysicsResult), (
            f"Expected PhysicsResult, got {type(result)}"
        )

    # ------------------------------------------------------------------
    # 2. Measured D matches Einstein relation
    # ------------------------------------------------------------------

    def test_msd_matches_einstein(self):
        """D_measured from linear MSD fit should lie within [0.005, 0.02] for D=0.01.

        Einstein relation in 2D: MSD = 4*D*t.  With 100 particles and t_max=1 s,
        dt=0.001 (1000 time steps), the statistical error on D_measured is
        ≈ D/sqrt(n_particles * n_time) which is tiny, so [0.5D, 2D] is conservative.
        """
        D = 0.01
        result = simulate_brownian_motion(
            D=D, n_particles=100, t_max=1.0, dt=0.001, seed=42
        )
        D_measured = result.scalars["D_measured"]
        assert 0.005 < D_measured < 0.02, (
            f"D_measured={D_measured:.6f} outside [0.005, 0.02] for D_input=0.01 — "
            "Einstein relation not satisfied"
        )

    # ------------------------------------------------------------------
    # 3. MSD is linear in time (slope ≈ 4*D)
    # ------------------------------------------------------------------

    def test_msd_linear_in_time(self):
        """The slope of MSD vs t should be ≈ 4*D (within 50%).

        For 2D Brownian motion, MSD = 4*D*t, so slope/D_measured ≈ 4.
        We allow ±50% to account for finite-particle and finite-time noise.
        With 100 particles over 1 s this ratio is typically within 5%.
        """
        D = 0.01
        result = simulate_brownian_motion(
            D=D, n_particles=100, t_max=1.0, dt=0.001, seed=42
        )
        t_arr = np.array(result.arrays["t"])
        msd_arr = np.array(result.arrays["msd"])

        # Linear fit MSD = slope * t + intercept (skip t=0)
        t_fit = t_arr[1:]
        msd_fit = msd_arr[1:]
        coeffs = np.polyfit(t_fit, msd_fit, 1)
        slope = float(coeffs[0])

        D_measured = result.scalars["D_measured"]
        # slope should be ≈ 4 * D_measured; ratio ≈ 4
        ratio = slope / D_measured
        assert 2.0 < ratio < 6.0, (
            f"MSD slope / D_measured = {ratio:.3f}, expected ≈4 (within 50%); "
            f"slope={slope:.6f}, D_measured={D_measured:.6f}"
        )

    # ------------------------------------------------------------------
    # 4. Diffusion coefficient recovered within factor of 2
    # ------------------------------------------------------------------

    def test_diffusion_coefficient_recovered(self):
        """D_measured must lie in [0.5*D, 2.0*D] for D=0.01.

        This generous factor-of-2 bound is robust to small n_particles and
        confirms that the simulation does not produce wildly wrong diffusivity.
        """
        D = 0.01
        result = simulate_brownian_motion(
            D=D, n_particles=100, t_max=1.0, dt=0.001, seed=42
        )
        D_measured = result.scalars["D_measured"]
        assert 0.5 * D < D_measured < 2.0 * D, (
            f"D_measured={D_measured:.6f} outside [0.5*D={0.5*D}, 2*D={2.0*D}] — "
            "diffusion coefficient not recovered within factor of 2"
        )

    # ------------------------------------------------------------------
    # 5. Required scalars present
    # ------------------------------------------------------------------

    def test_required_scalars(self):
        """result.scalars must contain 'D_measured' and 'D_input'."""
        result = simulate_brownian_motion(D=0.01, n_particles=10, t_max=0.1, dt=0.01)
        assert "D_measured" in result.scalars, (
            "D_measured missing from result.scalars"
        )
        assert "D_input" in result.scalars, (
            "D_input missing from result.scalars"
        )

    # ------------------------------------------------------------------
    # 6. Plot file exists
    # ------------------------------------------------------------------

    def test_plot_exists(self):
        """simulate_brownian_motion must write a plot file to disk."""
        result = simulate_brownian_motion(
            n_particles=10, t_max=0.1, dt=0.01, seed=0
        )
        assert result.plot_path is not None, "result.plot_path is None"
        assert os.path.exists(result.plot_path), (
            f"Plot file does not exist: {result.plot_path}"
        )

    # ------------------------------------------------------------------
    # 7. Registry entry
    # ------------------------------------------------------------------

    def test_registry_entry(self):
        """simulate_brownian_motion must be registered in TOOL_REGISTRY at import time."""
        assert "simulate_brownian_motion" in TOOL_REGISTRY, (
            "simulate_brownian_motion not found in TOOL_REGISTRY"
        )
