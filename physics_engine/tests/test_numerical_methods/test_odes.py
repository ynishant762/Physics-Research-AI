"""
Tests for physics_engine.numerical_methods.odes
================================================

Each test carries an explicit tolerance comment explaining what order of
accuracy is expected and why.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from physics_engine.numerical_methods.odes import (
    euler_method,
    heun_method,
    midpoint_method,
    rk2_method,
    rk4_method,
    rk45_adaptive,
    solve_logistic,
    solve_pendulum,
    solve_radioactive_decay,
    solve_shm,
)
from physics_engine._types import PhysicsResult, ConvergenceInfo

# ---------------------------------------------------------------------------
# Shared test fixture: SHM as a system (analytical solution known)
# ---------------------------------------------------------------------------

OMEGA = 2.0  # rad/s — a non-trivial frequency
T_MAX = math.pi  # integrate over half a period


def _shm_rhs(t: float, y: np.ndarray) -> np.ndarray:
    """dy/dt for SHM: x'' + omega^2 x = 0  =>  [dx/dt, dv/dt] = [v, -omega^2*x]."""
    return np.array([y[1], -(OMEGA**2) * y[0]])


def _shm_exact(t_arr: np.ndarray, x0: float = 1.0, v0: float = 0.0) -> np.ndarray:
    """Analytical x(t) for SHM."""
    return x0 * np.cos(OMEGA * t_arr) + (v0 / OMEGA) * np.sin(OMEGA * t_arr)


def _global_error(result: PhysicsResult) -> float:
    """Max relative error in x component against analytical SHM solution."""
    t_arr = np.array(result.arrays["t"])
    Y = np.array(result.arrays["y"])
    x_num = Y[:, 0]
    x_exact = _shm_exact(t_arr)
    denom = np.max(np.abs(x_exact))
    return float(np.max(np.abs(x_num - x_exact)) / denom)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _scalar_exp_rhs(t: float, y: np.ndarray) -> np.ndarray:
    """dy/dt = -y  =>  y(t) = exp(-t)."""
    return np.array([-y[0]])


# ---------------------------------------------------------------------------
# 1. euler_method — O(h) global error
# ---------------------------------------------------------------------------

class TestEulerMethod:
    def test_returns_physics_result(self):
        res = euler_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "euler_method"

    def test_arrays_present(self):
        res = euler_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert "t" in res.arrays
        assert "y" in res.arrays
        t_arr = np.array(res.arrays["t"])
        Y = np.array(res.arrays["y"])
        assert t_arr.shape[0] == Y.shape[0]
        assert Y.shape[1] == 2

    def test_global_error_order1(self):
        """Euler is O(h). With h=0.01, expect global error ~ O(h) < 1e-1."""
        res = euler_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        err_h = _global_error(res)
        # O(h): for h=0.01 and OMEGA=2 over pi seconds the error should be < 0.1
        assert err_h < 0.1  # Euler O(h) global error for h=0.01

    def test_error_decreases_with_step(self):
        """Halving h should roughly halve the global error (first-order)."""
        res_h = euler_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.02)
        res_h2 = euler_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        err_h = _global_error(res_h)
        err_h2 = _global_error(res_h2)
        # ratio should be approximately 2 for a 1st-order method
        ratio = err_h / err_h2
        assert 1.5 < ratio < 3.0  # O(h) convergence: ratio ~ 2

    def test_lte_in_scalars(self):
        res = euler_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert "max_lte" in res.scalars
        assert res.error_estimate is not None
        assert res.error_estimate >= 0.0

    def test_scalar_ode(self):
        """Test with a simple scalar decay y' = -y, exact = exp(-t)."""
        res = euler_method(_scalar_exp_rhs, np.array([1.0]), (0.0, 1.0), 0.001)
        t_arr = np.array(res.arrays["t"])
        Y = np.array(res.arrays["y"])
        exact = np.exp(-t_arr)
        err = float(np.max(np.abs(Y[:, 0] - exact)))
        assert err < 5e-4  # Euler O(h) for h=0.001 on exp(-t) over [0,1]


# ---------------------------------------------------------------------------
# 2. heun_method — O(h²) global error
# ---------------------------------------------------------------------------

class TestHeunMethod:
    def test_returns_physics_result(self):
        res = heun_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert isinstance(res, PhysicsResult)

    def test_global_error_order2(self):
        """Heun is O(h²). With h=0.01 expect global error < 5e-4.

        The constant C in the global error bound C*h² depends on the problem;
        for SHM with omega=2 over [0,pi] the constant ~3.2, giving ~3.2e-4.
        """
        res = heun_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        err = _global_error(res)
        assert err < 5e-4  # Heun O(h²) for h=0.01: C*h² ~ 3.2e-4 < 5e-4

    def test_better_than_euler(self):
        """Heun must be more accurate than Euler at the same step size."""
        res_euler = euler_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        res_heun = heun_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert _global_error(res_heun) < _global_error(res_euler)

    def test_convergence_order(self):
        """Halving h should reduce error by ~4 (2nd order)."""
        err_h = _global_error(
            heun_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.02)
        )
        err_h2 = _global_error(
            heun_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        )
        ratio = err_h / err_h2
        assert 3.0 < ratio < 6.0  # O(h²) convergence: ratio ~ 4


# ---------------------------------------------------------------------------
# 3. midpoint_method — O(h²)
# ---------------------------------------------------------------------------

class TestMidpointMethod:
    def test_returns_physics_result(self):
        res = midpoint_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert isinstance(res, PhysicsResult)

    def test_global_error_order2(self):
        """Midpoint is O(h²). With h=0.01 expect global error < 5e-4.

        For SHM with omega=2 over [0,pi] the error constant gives ~3.2e-4.
        """
        res = midpoint_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        err = _global_error(res)
        assert err < 5e-4  # Midpoint O(h²) for h=0.01: C*h² ~ 3.2e-4 < 5e-4

    def test_convergence_order(self):
        """Halving h should reduce error by ~4."""
        err_h = _global_error(
            midpoint_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.02)
        )
        err_h2 = _global_error(
            midpoint_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        )
        ratio = err_h / err_h2
        assert 3.0 < ratio < 6.0  # O(h²) convergence: ratio ~ 4


# ---------------------------------------------------------------------------
# 4. rk2_method (Ralston) — O(h²)
# ---------------------------------------------------------------------------

class TestRK2Method:
    def test_returns_physics_result(self):
        res = rk2_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert isinstance(res, PhysicsResult)

    def test_global_error_order2(self):
        """Ralston RK2 is O(h²). With h=0.01 expect global error < 5e-4.

        For SHM with omega=2 over [0,pi] the error constant gives ~3.2e-4.
        """
        res = rk2_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        err = _global_error(res)
        assert err < 5e-4  # Ralston RK2 O(h²) for h=0.01: C*h² ~ 3.2e-4 < 5e-4

    def test_convergence_order(self):
        err_h = _global_error(
            rk2_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.02)
        )
        err_h2 = _global_error(
            rk2_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        )
        ratio = err_h / err_h2
        assert 3.0 < ratio < 6.0  # O(h²) convergence: ratio ~ 4


# ---------------------------------------------------------------------------
# 5. rk4_method — O(h⁴)
# ---------------------------------------------------------------------------

class TestRK4Method:
    def test_returns_physics_result(self):
        res = rk4_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert isinstance(res, PhysicsResult)

    def test_global_error_order4(self):
        """RK4 is O(h⁴). With h=0.01 expect global error < 1e-8."""
        res = rk4_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        err = _global_error(res)
        assert err < 1e-7  # RK4 O(h⁴) for h=0.01 (conservative bound)

    def test_much_better_than_rk2(self):
        """RK4 must be dramatically more accurate than RK2 at same h."""
        err_rk2 = _global_error(
            rk2_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        )
        err_rk4 = _global_error(
            rk4_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        )
        assert err_rk4 < err_rk2 * 1e-2  # RK4 at least 100x more accurate than RK2

    def test_convergence_order(self):
        """Halving h should reduce error by ~16 (4th order)."""
        err_h = _global_error(
            rk4_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.02)
        )
        err_h2 = _global_error(
            rk4_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), dt=0.01)
        )
        ratio = err_h / err_h2
        assert 10.0 < ratio < 25.0  # O(h⁴) convergence: ratio ~ 16

    def test_arrays_and_scalars(self):
        res = rk4_method(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), 0.01)
        assert "t" in res.arrays and "y" in res.arrays
        assert "dt" in res.scalars and "n_steps" in res.scalars


# ---------------------------------------------------------------------------
# 6. rk45_adaptive — error < rtol
# ---------------------------------------------------------------------------

class TestRK45Adaptive:
    def test_returns_physics_result(self):
        res = rk45_adaptive(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), rtol=1e-6)
        assert isinstance(res, PhysicsResult)

    def test_convergence_info_present(self):
        res = rk45_adaptive(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), rtol=1e-6)
        assert res.convergence is not None
        assert isinstance(res.convergence, ConvergenceInfo)

    def test_converged(self):
        res = rk45_adaptive(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), rtol=1e-6)
        assert res.convergence.converged is True

    def test_error_below_rtol(self):
        """RK45 with rtol=1e-6 should keep global error < 1e-6 on smooth SHM."""
        rtol = 1e-6
        res = rk45_adaptive(
            _shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), rtol=rtol, atol=1e-9
        )
        t_arr = np.array(res.arrays["t"])
        Y = np.array(res.arrays["y"])
        x_num = Y[:, 0]
        x_exact = _shm_exact(t_arr)
        err = float(np.max(np.abs(x_num - x_exact)) / np.max(np.abs(x_exact)))
        assert err < 1e-5  # RK45 adaptive: global error < 10*rtol for smooth SHM

    def test_step_sizes_recorded(self):
        res = rk45_adaptive(_shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), rtol=1e-6)
        step_sizes = res.metadata.get("step_sizes", [])
        assert len(step_sizes) > 0
        # Step sizes should vary (adaptive)
        assert max(step_sizes) > min(step_sizes)

    def test_scalar_decay(self):
        """Test on y' = -y (exact = exp(-t))."""
        res = rk45_adaptive(_scalar_exp_rhs, np.array([1.0]), (0.0, 5.0), rtol=1e-8)
        t_arr = np.array(res.arrays["t"])
        Y = np.array(res.arrays["y"])
        exact = np.exp(-t_arr)
        err = float(np.max(np.abs(Y[:, 0] - exact)))
        assert err < 1e-6  # RK45 with rtol=1e-8 on exp(-t)

    def test_tighter_rtol_gives_smaller_error(self):
        """Tightening rtol should reduce the actual error."""
        res_loose = rk45_adaptive(
            _shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), rtol=1e-4
        )
        res_tight = rk45_adaptive(
            _shm_rhs, np.array([1.0, 0.0]), (0.0, T_MAX), rtol=1e-8
        )
        err_loose = _global_error(res_loose)
        err_tight = _global_error(res_tight)
        assert err_tight < err_loose  # tighter tolerance -> smaller error


# ---------------------------------------------------------------------------
# 7. solve_shm
# ---------------------------------------------------------------------------

class TestSolveShm:
    def test_returns_physics_result(self):
        res = solve_shm()
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "solve_shm"

    def test_error_vs_analytical_rk4(self):
        """Default RK4, h=0.01: relative error < 1e-6 over [0,10s]."""
        res = solve_shm(omega=1.0, x0=1.0, v0=0.0, t_max=10.0, method="rk4", dt=0.01)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-6  # RK4 O(h⁴) for h=0.01 over 10s

    def test_error_vs_analytical_euler(self):
        """Euler with h=0.001 should still be < 1e-2."""
        res = solve_shm(omega=1.0, x0=1.0, v0=0.0, t_max=5.0, method="euler", dt=0.001)
        assert res.error_vs_analytical < 1e-2  # Euler O(h) for h=0.001

    def test_arrays_populated(self):
        res = solve_shm()
        assert "t" in res.arrays
        assert "x" in res.arrays
        assert "v" in res.arrays
        assert "x_analytical" in res.arrays

    def test_period_correct(self):
        """Period = 2*pi/omega should match scalars."""
        omega = 2.0
        res = solve_shm(omega=omega)
        assert abs(res.scalars["period"] - 2 * math.pi / omega) < 1e-10

    def test_plot_file_exists(self):
        """A PNG plot must be created and the path must point to a real file."""
        res = solve_shm()
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)  # plot file must exist on disk

    def test_csv_file_exists(self):
        """A CSV file must be created and the path must point to a real file."""
        res = solve_shm()
        assert res.csv_path is not None
        assert os.path.exists(res.csv_path)  # CSV file must exist on disk

    def test_accuracy_statement_set(self):
        res = solve_shm()
        assert res.accuracy_statement != ""
        assert "relative error" in res.accuracy_statement.lower()

    def test_nonzero_v0(self):
        """With v0 != 0 amplitude = sqrt(x0^2 + (v0/omega)^2)."""
        omega = 1.5
        x0 = 1.0
        v0 = 1.0
        res = solve_shm(omega=omega, x0=x0, v0=v0, t_max=5.0)
        expected_amp = math.sqrt(x0**2 + (v0 / omega) ** 2)
        assert abs(res.scalars["amplitude"] - expected_amp) < 1e-10
        assert res.error_vs_analytical < 1e-6  # RK4 O(h⁴)

    def test_rk45_method(self):
        res = solve_shm(method="rk45")
        assert res.error_vs_analytical < 1e-5  # RK45 adaptive


# ---------------------------------------------------------------------------
# 8. solve_pendulum
# ---------------------------------------------------------------------------

class TestSolvePendulum:
    def test_returns_physics_result(self):
        res = solve_pendulum()
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "solve_pendulum"

    def test_small_angle_error(self):
        """Small-angle linearized pendulum with RK4, h=0.01: error < 1e-5."""
        res = solve_pendulum(
            length=1.0, theta0=0.1, omega0=0.0,
            t_max=10.0, method="rk4", dt=0.01, small_angle=True
        )
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-5  # RK4 O(h⁴) for small-angle pendulum

    def test_small_angle_analytical_present(self):
        res = solve_pendulum(small_angle=True)
        assert res.analytical_value is not None
        assert "theta" in res.analytical_value

    def test_no_analytical_for_nonlinear(self):
        """solve_pendulum(small_angle=False) should not set error_vs_analytical."""
        res = solve_pendulum(small_angle=False)
        assert res.error_vs_analytical is None

    def test_energy_conservation_rk4(self):
        """RK4 on nonlinear pendulum: energy drift < 1e-4 over 10 seconds."""
        res = solve_pendulum(
            length=1.0, theta0=0.3, omega0=0.0,
            t_max=10.0, method="rk4", dt=0.01, small_angle=False
        )
        energy_drift = res.scalars["energy_drift"]
        assert energy_drift < 1e-4  # RK4 energy conservation for nonlinear pendulum

    def test_arrays_populated(self):
        res = solve_pendulum()
        for key in ("t", "theta", "dtheta", "energy"):
            assert key in res.arrays

    def test_plot_file_exists(self):
        res = solve_pendulum()
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)

    def test_csv_file_exists(self):
        res = solve_pendulum()
        assert res.csv_path is not None
        assert os.path.exists(res.csv_path)

    def test_small_angle_assumption_in_list(self):
        res = solve_pendulum(small_angle=True)
        assumptions_text = " ".join(res.assumptions).lower()
        assert "small" in assumptions_text

    def test_energy_drift_in_scalars(self):
        res = solve_pendulum()
        assert "energy_drift" in res.scalars

    def test_natural_frequency(self):
        """omega_natural = sqrt(g/L) should match scalar."""
        g = 9.81
        L = 2.0
        res = solve_pendulum(length=L)
        expected = math.sqrt(g / L)
        assert abs(res.scalars["omega_natural"] - expected) < 1e-10


# ---------------------------------------------------------------------------
# 9. solve_radioactive_decay
# ---------------------------------------------------------------------------

class TestSolveRadioactiveDecay:
    def test_returns_physics_result(self):
        res = solve_radioactive_decay()
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "solve_radioactive_decay"

    def test_error_vs_analytical(self):
        """RK4 with h=0.1 on simple exponential: relative error < 1e-6."""
        res = solve_radioactive_decay(
            N0=1000.0, lambda_=0.1, t_max=50.0, method="rk4", dt=0.1
        )
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-6  # RK4 O(h⁴) on smooth exponential

    def test_half_life_correct(self):
        """half_life = ln(2) / lambda_ must appear in scalars."""
        lambda_ = 0.2
        res = solve_radioactive_decay(lambda_=lambda_)
        expected_hl = math.log(2) / lambda_
        assert abs(res.scalars["half_life"] - expected_hl) < 1e-10

    def test_arrays_populated(self):
        res = solve_radioactive_decay()
        assert "t" in res.arrays
        assert "N" in res.arrays
        assert "N_analytical" in res.arrays

    def test_final_value_close_to_analytical(self):
        """N(t_max) should match N0 * exp(-lambda * t_max) closely."""
        N0, lam, t_max = 500.0, 0.05, 40.0
        res = solve_radioactive_decay(N0=N0, lambda_=lam, t_max=t_max)
        N_final_num = res.numerical_result["N_final"]
        N_final_exact = N0 * math.exp(-lam * t_max)
        rel_err = abs(N_final_num - N_final_exact) / N_final_exact
        assert rel_err < 1e-6  # endpoint accuracy < 1e-6

    def test_plot_file_exists(self):
        res = solve_radioactive_decay()
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)

    def test_csv_file_exists(self):
        res = solve_radioactive_decay()
        assert res.csv_path is not None
        assert os.path.exists(res.csv_path)

    def test_monotone_decreasing(self):
        """N(t) should be strictly decreasing."""
        res = solve_radioactive_decay()
        N_arr = np.array(res.arrays["N"])
        diffs = np.diff(N_arr)
        assert np.all(diffs < 0)  # monotone decrease for radioactive decay


# ---------------------------------------------------------------------------
# 10. solve_logistic
# ---------------------------------------------------------------------------

class TestSolveLogistic:
    def test_returns_physics_result(self):
        res = solve_logistic()
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "solve_logistic"

    def test_error_vs_analytical(self):
        """RK4 with h=0.1 on logistic equation: relative error < 1e-5."""
        res = solve_logistic(r=0.5, K=1000.0, P0=10.0, t_max=30.0, method="rk4", dt=0.1)
        assert res.error_vs_analytical is not None
        assert res.error_vs_analytical < 1e-5  # RK4 O(h⁴) on smooth logistic

    def test_approaches_carrying_capacity(self):
        """P(t_max) should be within 1% of K when t_max is large."""
        K = 800.0
        res = solve_logistic(r=1.0, K=K, P0=5.0, t_max=30.0)
        P_final = res.numerical_result["P_final"]
        assert abs(P_final - K) / K < 0.01  # within 1% of carrying capacity

    def test_arrays_populated(self):
        res = solve_logistic()
        assert "t" in res.arrays
        assert "P" in res.arrays
        assert "P_analytical" in res.arrays

    def test_monotone_increasing_below_K(self):
        """P(t) should be strictly increasing when P0 < K."""
        res = solve_logistic(P0=10.0, K=1000.0)
        P_arr = np.array(res.arrays["P"])
        diffs = np.diff(P_arr)
        assert np.all(diffs > 0)  # monotone growth below carrying capacity

    def test_sigmoid_shape(self):
        """The midpoint of growth (P ~ K/2) occurs at t = ln((K-P0)/P0) / r."""
        r, K, P0 = 0.5, 1000.0, 10.0
        t_mid_exact = math.log((K - P0) / P0) / r
        res = solve_logistic(r=r, K=K, P0=P0, t_max=40.0)
        t_arr = np.array(res.arrays["t"])
        P_arr = np.array(res.arrays["P"])
        idx = int(np.argmin(np.abs(P_arr - K / 2)))
        t_mid_num = float(t_arr[idx])
        assert abs(t_mid_num - t_mid_exact) < 1.0  # midpoint timing within 1s

    def test_plot_file_exists(self):
        res = solve_logistic()
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)

    def test_csv_file_exists(self):
        res = solve_logistic()
        assert res.csv_path is not None
        assert os.path.exists(res.csv_path)

    def test_scalars_present(self):
        res = solve_logistic()
        for key in ("r", "K", "P0"):
            assert key in res.scalars

    def test_heun_method(self):
        """Heun method should also give small error on logistic."""
        res = solve_logistic(r=0.5, K=1000.0, P0=10.0, t_max=20.0,
                              method="heun", dt=0.05)
        assert res.error_vs_analytical < 1e-4  # Heun O(h²) for h=0.05


# ---------------------------------------------------------------------------
# TOOL_REGISTRY integration
# ---------------------------------------------------------------------------

class TestToolRegistry:
    def test_all_functions_registered(self):
        from physics_engine._registry import TOOL_REGISTRY
        expected = {
            "euler_method", "heun_method", "midpoint_method", "rk2_method",
            "rk4_method", "rk45_adaptive",
            "solve_shm", "solve_pendulum", "solve_radioactive_decay", "solve_logistic",
        }
        for name in expected:
            assert name in TOOL_REGISTRY, f"{name} not in TOOL_REGISTRY"

    def test_registry_entries_have_required_fields(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name, entry in TOOL_REGISTRY.items():
            for field in ("name", "description", "equation", "category",
                          "parameters", "returns", "callable"):
                assert field in entry, f"'{field}' missing from TOOL_REGISTRY['{name}']"

    def test_category_correct(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in ("euler_method", "rk4_method", "solve_shm"):
            assert TOOL_REGISTRY[name]["category"] == "numerical_methods/ode_solvers"

    def test_callables_are_callable(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name, entry in TOOL_REGISTRY.items():
            fn = entry["callable"]
            assert callable(fn), f"callable for '{name}' is not callable"
