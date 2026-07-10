"""
Tests for physics_engine.simulations.mechanics
===============================================

Covers:
    simulate_projectile        — accuracy, files, energy, trajectory constraints
    simulate_double_pendulum   — energy conservation, chaos, registry entries
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from physics_engine.simulations.mechanics import (
    simulate_projectile,
    simulate_double_pendulum,
)
from physics_engine._registry import TOOL_REGISTRY


# ===========================================================================
# Projectile tests
# ===========================================================================

class TestProjectile:
    """Tests for simulate_projectile."""

    # ------------------------------------------------------------------
    # Fixtures / shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _analytical_range(v0: float, angle_deg: float, g: float = 9.81) -> float:
        theta = math.radians(angle_deg)
        return (v0 ** 2 * math.sin(2.0 * theta)) / g

    @staticmethod
    def _analytical_max_height(v0: float, angle_deg: float, g: float = 9.81) -> float:
        theta = math.radians(angle_deg)
        return (v0 ** 2 * math.sin(theta) ** 2) / (2.0 * g)

    # ------------------------------------------------------------------
    # 1. Accuracy vs analytical (no drag)
    # ------------------------------------------------------------------

    def test_no_drag_range(self):
        """RK4 numerical range must be within 0.1 % of analytical for 45° shot."""
        result = simulate_projectile(v0=20.0, angle_deg=45.0, drag_coeff=0.0, dt=0.01)
        numerical_range = result.scalars["range_m"]
        analytical_range = self._analytical_range(20.0, 45.0)
        rel_err = abs(numerical_range - analytical_range) / analytical_range
        assert rel_err < 1e-3, (
            f"Range error {rel_err:.2e} exceeds 1e-3 for v0=20, θ=45°"
        )
        # Also check the built-in error_vs_analytical field
        assert result.error_vs_analytical is not None
        assert result.error_vs_analytical < 1e-3

    def test_no_drag_max_height(self):
        """Numerical max height must be within 1 % of analytical."""
        v0, angle = 20.0, 45.0
        result = simulate_projectile(v0=v0, angle_deg=angle, drag_coeff=0.0, dt=0.01)
        y_arr = np.array(result.arrays["y"])
        numerical_height = float(np.max(y_arr))
        analytical_height = self._analytical_max_height(v0, angle)
        rel_err = abs(numerical_height - analytical_height) / analytical_height
        assert rel_err < 0.01, (
            f"Max-height error {rel_err:.2e} exceeds 1 % for v0={v0}, θ={angle}°"
        )

    # ------------------------------------------------------------------
    # 2. Optimality of 45° (no drag)
    # ------------------------------------------------------------------

    def test_45deg_is_optimal(self):
        """With no drag, 45° must yield at least as much range as 30° or 60°."""
        v0 = 20.0
        r_45 = simulate_projectile(v0=v0, angle_deg=45.0, drag_coeff=0.0).scalars["range_m"]
        r_30 = simulate_projectile(v0=v0, angle_deg=30.0, drag_coeff=0.0).scalars["range_m"]
        r_60 = simulate_projectile(v0=v0, angle_deg=60.0, drag_coeff=0.0).scalars["range_m"]
        assert r_45 >= r_30, f"45° range ({r_45:.4f}) < 30° range ({r_30:.4f})"
        assert r_45 >= r_60, f"45° range ({r_45:.4f}) < 60° range ({r_60:.4f})"

    # ------------------------------------------------------------------
    # 3. Drag reduces range
    # ------------------------------------------------------------------

    def test_drag_reduces_range(self):
        """Adding drag should strictly reduce the horizontal range."""
        v0, angle = 20.0, 45.0
        r_no_drag = simulate_projectile(v0=v0, angle_deg=angle, drag_coeff=0.0).scalars["range_m"]
        r_drag = simulate_projectile(v0=v0, angle_deg=angle, drag_coeff=0.1).scalars["range_m"]
        assert r_drag < r_no_drag, (
            f"Drag (b=0.1) range {r_drag:.4f} not less than no-drag range {r_no_drag:.4f}"
        )

    # ------------------------------------------------------------------
    # 4. Output file checks
    # ------------------------------------------------------------------

    def test_plot_file_exists(self):
        result = simulate_projectile(v0=20.0, angle_deg=45.0)
        assert result.plot_path is not None
        assert os.path.exists(result.plot_path), f"Plot file missing: {result.plot_path}"

    def test_animation_file_exists(self):
        result = simulate_projectile(v0=20.0, angle_deg=45.0)
        assert result.animation_path is not None
        assert os.path.exists(result.animation_path), (
            f"Animation file missing: {result.animation_path}"
        )

    def test_csv_file_exists(self):
        result = simulate_projectile(v0=20.0, angle_deg=45.0)
        assert result.csv_path is not None
        assert os.path.exists(result.csv_path), f"CSV file missing: {result.csv_path}"

    # ------------------------------------------------------------------
    # 5. Arrays present
    # ------------------------------------------------------------------

    def test_arrays_present(self):
        """result.arrays must contain all required keys."""
        result = simulate_projectile(v0=20.0, angle_deg=45.0)
        for key in ("t", "x", "y", "vx", "vy"):
            assert key in result.arrays, f"Missing array key '{key}'"

    # ------------------------------------------------------------------
    # 6. Trajectory stays above ground (y >= -0.1 for all steps)
    # ------------------------------------------------------------------

    def test_trajectory_stays_above_ground(self):
        """All y values must be >= -0.1 (landing interpolation tolerance)."""
        result = simulate_projectile(v0=20.0, angle_deg=45.0)
        y_arr = np.array(result.arrays["y"])
        assert np.all(y_arr >= -0.1), (
            f"Trajectory went below -0.1: min y = {float(np.min(y_arr)):.4f}"
        )

    # ------------------------------------------------------------------
    # 7. Mechanical energy conservation (no drag, no wind)
    # ------------------------------------------------------------------

    def test_energy_with_no_drag(self):
        """Without drag, total mechanical energy (½mv² + mgy) should be conserved to 1%."""
        v0, angle, mass, g = 20.0, 45.0, 1.0, 9.81
        result = simulate_projectile(v0=v0, angle_deg=angle, mass=mass, drag_coeff=0.0, g=g)
        vx = np.array(result.arrays["vx"])
        vy = np.array(result.arrays["vy"])
        y = np.array(result.arrays["y"])
        KE = 0.5 * mass * (vx ** 2 + vy ** 2)
        PE = mass * g * y
        E_total = KE + PE
        E0 = float(E_total[0])
        rel_drift = np.abs((E_total - E0) / abs(E0))
        max_drift = float(np.max(rel_drift))
        assert max_drift < 0.01, (
            f"Energy not conserved: max relative drift = {max_drift:.2e} (should be < 1%)"
        )


# ===========================================================================
# Double pendulum tests
# ===========================================================================

class TestDoublePendulum:
    """Tests for simulate_double_pendulum."""

    # Default params — short run for fast tests
    _DEFAULT_KWARGS = dict(
        L1=1.0, L2=1.0, m1=1.0, m2=1.0,
        theta1_0=1.0, theta2_0=0.5,
        omega1_0=0.0, omega2_0=0.0,
        t_max=10.0, dt=0.005,
    )

    # ------------------------------------------------------------------
    # 1. Energy conservation
    # ------------------------------------------------------------------

    def test_energy_conservation_rk4(self):
        """RK4 with dt=0.005 should conserve energy to within 1%."""
        result = simulate_double_pendulum(**self._DEFAULT_KWARGS)
        drift = result.scalars["max_energy_drift"]
        assert drift < 0.01, (
            f"Energy drift {drift:.4e} exceeds 1% — RK4 energy conservation failed"
        )

    def test_energy_drift_flagged_correctly(self):
        """energy_conserved scalar should be 1 when drift < 0.01."""
        result = simulate_double_pendulum(**self._DEFAULT_KWARGS)
        drift = result.scalars["max_energy_drift"]
        expected = 1.0 if drift < 0.01 else 0.0
        assert result.scalars["energy_conserved"] == expected

    # ------------------------------------------------------------------
    # 2. Arrays present
    # ------------------------------------------------------------------

    def test_arrays_present(self):
        """All required array keys must be in result.arrays."""
        result = simulate_double_pendulum(**self._DEFAULT_KWARGS)
        for key in ("theta1", "theta2", "x1", "y1", "x2", "y2"):
            assert key in result.arrays, f"Missing array key '{key}'"

    # ------------------------------------------------------------------
    # 3. Physical bounds on Cartesian positions
    # ------------------------------------------------------------------

    def test_bob_positions_physical(self):
        """All bob positions must lie within (L1+L2+0.1) from origin."""
        L1, L2 = 1.0, 1.0
        result = simulate_double_pendulum(**self._DEFAULT_KWARGS)
        x1 = np.array(result.arrays["x1"])
        y1 = np.array(result.arrays["y1"])
        x2 = np.array(result.arrays["x2"])
        y2 = np.array(result.arrays["y2"])
        max_reach = L1 + L2 + 0.1
        assert np.all(np.abs(x1) <= max_reach), "x1 out of physical range"
        assert np.all(np.abs(y1) <= max_reach), "y1 out of physical range"
        assert np.all(np.abs(x2) <= max_reach), "x2 out of physical range"
        assert np.all(np.abs(y2) <= max_reach), "y2 out of physical range"

    # ------------------------------------------------------------------
    # 4. Output file checks
    # ------------------------------------------------------------------

    def test_plot_file_exists(self):
        result = simulate_double_pendulum(**self._DEFAULT_KWARGS)
        assert result.plot_path is not None
        assert os.path.exists(result.plot_path), f"Plot file missing: {result.plot_path}"

    def test_animation_file_exists(self):
        result = simulate_double_pendulum(**self._DEFAULT_KWARGS)
        assert result.animation_path is not None
        assert os.path.exists(result.animation_path), (
            f"Animation file missing: {result.animation_path}"
        )

    # ------------------------------------------------------------------
    # 5. Sensitivity / chaos
    # ------------------------------------------------------------------

    def test_sensitivity_run(self):
        """With theta1_perturbation set, arrays must include 'theta1_perturbed'."""
        result = simulate_double_pendulum(
            **self._DEFAULT_KWARGS, theta1_perturbation=1e-3
        )
        assert "theta1_perturbed" in result.arrays, (
            "theta1_perturbed not in result.arrays — perturbation run not stored"
        )

    def test_sensitivity_diverges(self):
        """Perturbed trajectory must grow at least 5× the initial perturbation (chaos).

        A 1e-3 rad perturbation that grows to > 5e-3 rad confirms sensitivity to
        initial conditions — the hallmark of chaotic dynamics. The exact threshold
        depends on the Lyapunov exponent and integration time; 5× is conservative
        enough to be reliable at t_max=30 s.
        """
        perturbation = 1e-3
        result = simulate_double_pendulum(
            L1=1.0, L2=1.0, m1=1.0, m2=1.0,
            theta1_0=1.0, theta2_0=0.5,
            omega1_0=0.0, omega2_0=0.0,
            t_max=30.0, dt=0.005,
            theta1_perturbation=perturbation,
        )
        th1 = np.array(result.arrays["theta1"])
        th1_pert = np.array(result.arrays["theta1_perturbed"])
        max_diff = float(np.max(np.abs(th1 - th1_pert)))
        # Perturbation must grow at least 5× its initial value (>5e-3 rad)
        assert max_diff > 5 * perturbation, (
            f"Perturbed trajectory divergence {max_diff:.4f} <= {5*perturbation:.4f} — chaos not observed"
        )

    # ------------------------------------------------------------------
    # 6. Registry entries
    # ------------------------------------------------------------------

    def test_registry_entries(self):
        """Both mechanics functions must appear in TOOL_REGISTRY."""
        assert "simulate_projectile" in TOOL_REGISTRY, (
            "simulate_projectile not in TOOL_REGISTRY"
        )
        assert "simulate_double_pendulum" in TOOL_REGISTRY, (
            "simulate_double_pendulum not in TOOL_REGISTRY"
        )
